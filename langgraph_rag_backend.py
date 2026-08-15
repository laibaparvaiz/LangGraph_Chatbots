from __future__ import annotations

import os
import sqlite3
import tempfile
from typing import Annotated, Any, Dict, Optional, TypedDict

import requests
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY is not set. Add it to your .env file."
    )

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0,
    google_api_key=GOOGLE_API_KEY,
)


embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY,
)


# ============================================================
# 2. PDF RETRIEVER STORE (PER THREAD)
# ============================================================

_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _get_retriever(thread_id: Optional[str]):
    """Fetch the retriever for a thread if available."""

    if thread_id and thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]

    return None


def ingest_pdf(
    file_bytes: bytes,
    thread_id: str,
    filename: Optional[str] = None,
) -> dict:
    """
    Build a FAISS retriever for the uploaded PDF
    and store it for the thread.

    Returns a summary dictionary.
    """

    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf",
    ) as temp_file:

        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        # Load PDF
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        # Split PDF into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""],
        )

        chunks = splitter.split_documents(docs)

        # Create FAISS vector store
        vector_store = FAISS.from_documents(
            chunks,
            embeddings,
        )

        # Create retriever
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )

        # Store retriever against thread ID
        _THREAD_RETRIEVERS[str(thread_id)] = retriever

        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

    finally:
        # FAISS contains the document text, so the temporary
        # PDF file can safely be deleted.
        try:
            os.remove(temp_path)
        except OSError:
            pass


# ============================================================
# 3. TOOLS
# ============================================================

# Web search
search_tool = DuckDuckGoSearchRun(
    region="us-en"
)


# ------------------------------------------------------------
# Calculator
# ------------------------------------------------------------

@tool
def calculator(
    first_num: float,
    second_num: float,
    operation: str,
) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.

    Supported operations:
    add
    sub
    mul
    div
    """

    try:

        if operation == "add":
            result = first_num + second_num

        elif operation == "sub":
            result = first_num - second_num

        elif operation == "mul":
            result = first_num * second_num

        elif operation == "div":

            if second_num == 0:
                return {
                    "error": "Division by zero is not allowed"
                }

            result = first_num / second_num

        else:
            return {
                "error": f"Unsupported operation '{operation}'"
            }

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }

    except Exception as e:

        return {
            "error": str(e)
        }


# ------------------------------------------------------------
# Stock price
# ------------------------------------------------------------

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price for a given symbol
    using Alpha Vantage.
    """

    api_key = os.getenv("alphavantage_api_key")

    if not api_key:
        return {
            "error": "alphavantage_api_key is not configured."
        }

    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE"
        f"&symbol={symbol}"
        f"&apikey={api_key}"
    )

    try:

        response = requests.get(
            url,
            timeout=10,
        )

        response.raise_for_status()

        return response.json()

    except Exception as e:

        return {
            "error": str(e)
        }


# ------------------------------------------------------------
# RAG tool
# ------------------------------------------------------------

@tool
def rag_tool(
    query: str,
    thread_id: Optional[str] = None,
) -> dict:
    """
    Retrieve relevant information from the uploaded PDF
    for this chat thread.

    Always include the thread_id when calling this tool.
    """

    retriever = _get_retriever(thread_id)

    if retriever is None:

        return {
            "error": (
                "No document indexed for this chat. "
                "Upload a PDF first."
            ),
            "query": query,
        }

    try:

        result = retriever.invoke(query)

        context = [
            doc.page_content
            for doc in result
        ]

        metadata = [
            doc.metadata
            for doc in result
        ]

        return {
            "query": query,
            "context": context,
            "metadata": metadata,
            "source_file": _THREAD_METADATA.get(
                str(thread_id),
                {},
            ).get("filename"),
        }

    except Exception as e:

        return {
            "error": str(e),
            "query": query,
        }


# ------------------------------------------------------------
# Register tools
# ------------------------------------------------------------

tools = [
    search_tool,
    get_stock_price,
    calculator,
    rag_tool,
]


# Bind tools to Gemini
llm_with_tools = llm.bind_tools(tools)


# ============================================================
# 4. STATE
# ============================================================

class ChatState(TypedDict):
    messages: Annotated[
        list[BaseMessage],
        add_messages,
    ]


# ============================================================
# 5. NODES
# ============================================================

def chat_node(
    state: ChatState,
    config=None,
):
    """
    Gemini LLM node that may answer directly
    or request a tool call.
    """

    thread_id = None

    if config and isinstance(config, dict):

        thread_id = (
            config
            .get("configurable", {})
            .get("thread_id")
        )

    system_message = SystemMessage(
        content=(
            "You are a helpful assistant.\n\n"

            "For questions about the uploaded PDF, "
            "you MUST call the `rag_tool` and include "
            f"the thread_id `{thread_id}`.\n\n"

            "You can use the web search tool for current "
            "or internet-based information.\n\n"

            "You can use the stock price tool when the user "
            "asks for stock prices.\n\n"

            "You can use the calculator tool for arithmetic.\n\n"

            "If the user asks about a PDF and no PDF has been "
            "uploaded, tell the user to upload a PDF first."
        )
    )

    messages = [
        system_message,
        *state["messages"],
    ]

    response = llm_with_tools.invoke(
        messages,
        config=config,
    )

    return {
        "messages": [response]
    }


# Tool execution node
tool_node = ToolNode(tools)


# ============================================================
# 6. CHECKPOINTER
# ============================================================

conn = sqlite3.connect(
    database="chatbot.db",
    check_same_thread=False,
)

checkpointer = SqliteSaver(
    conn=conn
)


# ============================================================
# 7. GRAPH
# ============================================================

graph = StateGraph(ChatState)


graph.add_node(
    "chat_node",
    chat_node,
)

graph.add_node(
    "tools",
    tool_node,
)


graph.add_edge(
    START,
    "chat_node",
)


graph.add_conditional_edges(
    "chat_node",
    tools_condition,
)


graph.add_edge(
    "tools",
    "chat_node",
)


chatbot = graph.compile(
    checkpointer=checkpointer
)


# ============================================================
# 8. HELPERS
# ============================================================

def retrieve_all_threads():

    all_threads = set()

    for checkpoint in checkpointer.list(None):

        thread_id = (
            checkpoint.config
            ["configurable"]
            ["thread_id"]
        )

        all_threads.add(thread_id)

    return list(all_threads)


def thread_has_document(
    thread_id: str,
) -> bool:

    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(
    thread_id: str,
) -> dict:

    return _THREAD_METADATA.get(
        str(thread_id),
        {},
    )
