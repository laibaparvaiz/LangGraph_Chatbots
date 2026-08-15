import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph_rag_backend import (
    chatbot,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
)


# ============================================================
# Utilities
# ============================================================

def generate_thread_id():
    """Generate a unique string thread ID."""
    return str(uuid.uuid4())


def add_thread(thread_id):
    """Add a thread to the Streamlit session thread list."""
    thread_id = str(thread_id)

    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():
    """Create a new conversation."""
    thread_id = generate_thread_id()

    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = []

    add_thread(thread_id)


def load_conversation(thread_id):
    """Load conversation messages from LangGraph checkpointer."""

    thread_id = str(thread_id)

    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return state.values.get("messages", [])


# ============================================================
# Session Initialization
# ============================================================

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()


if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()


if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}


# Make sure current thread exists
add_thread(st.session_state["thread_id"])


# Current thread
thread_key = str(
    st.session_state["thread_id"]
)


# Documents associated with current thread
thread_docs = st.session_state[
    "ingested_docs"
].setdefault(
    thread_key,
    {}
)


# Past threads
threads = [
    str(thread_id)
    for thread_id in st.session_state["chat_threads"]
][::-1]


selected_thread = None


# ============================================================
# Sidebar
# ============================================================

st.sidebar.title("LangGraph PDF Chatbot")

st.sidebar.markdown(
    f"**Thread ID:** `{thread_key}`"
)


# ------------------------------------------------------------
# New Chat
# ------------------------------------------------------------

if st.sidebar.button(
    "New Chat",
    use_container_width=True,
):
    reset_chat()
    st.rerun()


# ------------------------------------------------------------
# Current PDF
# ------------------------------------------------------------

if thread_docs:

    latest_doc = list(
        thread_docs.values()
    )[-1]

    st.sidebar.success(
        f"Using `{latest_doc.get('filename')}` "
        f"({latest_doc.get('chunks')} chunks "
        f"from {latest_doc.get('documents')} pages)"
    )

else:

    st.sidebar.info(
        "No PDF indexed yet."
    )


# ------------------------------------------------------------
# PDF Upload
# ------------------------------------------------------------

uploaded_pdf = st.sidebar.file_uploader(
    "Upload a PDF for this chat",
    type=["pdf"],
)


if uploaded_pdf:

    if uploaded_pdf.name in thread_docs:

        st.sidebar.info(
            f"`{uploaded_pdf.name}` "
            "already processed for this chat."
        )

    else:

        with st.sidebar.status(
            "Indexing PDF...",
            expanded=True,
        ) as status_box:

            try:

                summary = ingest_pdf(
                    uploaded_pdf.getvalue(),
                    thread_id=thread_key,
                    filename=uploaded_pdf.name,
                )

                thread_docs[
                    uploaded_pdf.name
                ] = summary

                status_box.update(
                    label="✅ PDF indexed",
                    state="complete",
                    expanded=False,
                )

            except Exception as e:

                status_box.update(
                    label="❌ PDF indexing failed",
                    state="error",
                    expanded=True,
                )

                st.sidebar.error(
                    str(e)
                )


# ------------------------------------------------------------
# Past Conversations
# ------------------------------------------------------------

st.sidebar.subheader(
    "Past conversations"
)


if not threads:

    st.sidebar.write(
        "No past conversations yet."
    )

else:

    for thread_id in threads:

        if st.sidebar.button(
            str(thread_id),
            key=f"side-thread-{thread_id}",
        ):

            selected_thread = str(
                thread_id
            )


# ============================================================
# Switch Conversation
# ============================================================

if selected_thread:

    st.session_state["thread_id"] = (
        selected_thread
    )

    messages = load_conversation(
        selected_thread
    )

    temp_messages = []

    for msg in messages:

        if isinstance(
            msg,
            HumanMessage,
        ):

            role = "user"

        elif isinstance(
            msg,
            AIMessage,
        ):

            role = "assistant"

        else:

            # Ignore tool messages in the visible
            # conversation history.
            continue

        
        content = msg.content

        if isinstance(content, list):

            content = "\n".join(
                str(item)
                for item in content
            )

        temp_messages.append(
            {
                "role": role,
                "content": content,
            }
        )

    st.session_state[
        "message_history"
    ] = temp_messages

    st.session_state[
        "ingested_docs"
    ].setdefault(
        selected_thread,
        {},
    )

    st.rerun()


# ============================================================
# Main Layout
# ============================================================

st.title(
    "Multi Utility Chatbot"
)


# ============================================================
# Chat History
# ============================================================

for message in st.session_state[
    "message_history"
]:

    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )


# ============================================================
# Chat Input
# ============================================================

user_input = st.chat_input(
    "Ask about your document or use tools"
)


if user_input:

    # --------------------------------------------------------
    # Display user message
    # --------------------------------------------------------

    st.session_state[
        "message_history"
    ].append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    with st.chat_message("user"):

        st.write(user_input)


    # --------------------------------------------------------
    # LangGraph configuration
    # --------------------------------------------------------

    CONFIG = {
        "configurable": {
            "thread_id": thread_key
        },
        "metadata": {
            "thread_id": thread_key
        },
        "run_name": "chat_turn",
    }


    # --------------------------------------------------------
    # Assistant response
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        status_holder = {
            "box": None
        }


        def ai_only_stream():

            for message_chunk, metadata in chatbot.stream(
                {
                    "messages": [
                        HumanMessage(
                            content=user_input
                        )
                    ]
                },
                config=CONFIG,
                stream_mode="messages",
            ):

                # --------------------------------------------
                # Tool message
                # --------------------------------------------

                if isinstance(
                    message_chunk,
                    ToolMessage,
                ):

                    tool_name = getattr(
                        message_chunk,
                        "name",
                        "tool",
                    )

                    if status_holder[
                        "box"
                    ] is None:

                        status_holder[
                            "box"
                        ] = st.status(
                            f"🔧 Using `{tool_name}`...",
                            expanded=True,
                        )

                    else:

                        status_holder[
                            "box"
                        ].update(
                            label=(
                                f"🔧 Using "
                                f"`{tool_name}`..."
                            ),
                            state="running",
                            expanded=True,
                        )


                # --------------------------------------------
                # Gemini AI message
                # --------------------------------------------

                if isinstance(
                    message_chunk,
                    AIMessage,
                ):

                    content = (
                        message_chunk.content
                    )

                    
                    if isinstance(
                        content,
                        list,
                    ):

                        text_parts = []

                        for item in content:

                            if isinstance(
                                item,
                                dict,
                            ):

                                text = item.get(
                                    "text"
                                )

                                if text:
                                    text_parts.append(
                                        text
                                    )

                            else:

                                text_parts.append(
                                    str(item)
                                )

                        content = "".join(
                            text_parts
                        )


                    if content:
                        yield content


        # Stream response
        ai_message = st.write_stream(
            ai_only_stream()
        )


        # Finish tool status
        if status_holder["box"] is not None:

            status_holder[
                "box"
            ].update(
                label="✅ Tool finished",
                state="complete",
                expanded=False,
            )


    # --------------------------------------------------------
    # Save assistant response to Streamlit history
    # --------------------------------------------------------

    st.session_state[
        "message_history"
    ].append(
        {
            "role": "assistant",
            "content": ai_message,
        }
    )


# ============================================================
# Document Information
# ============================================================

doc_meta = thread_document_metadata(
    thread_key
)


if doc_meta:

    st.caption(
        f"Document indexed: "
        f"{doc_meta.get('filename')} "
        f"(chunks: "
        f"{doc_meta.get('chunks')}, "
        f"pages: "
        f"{doc_meta.get('documents')})"
    )


# ============================================================
# Divider
# ============================================================

st.divider()
