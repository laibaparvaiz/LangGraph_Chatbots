# backend.py

import os
import requests
from typing import TypedDict, Annotated

from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command


load_dotenv()


# -------------------
# 1. LLM
# -------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0,
)


# -------------------
# 2. Tools
# -------------------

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

    symbol = symbol.strip().upper()

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol,
        "apikey": api_key,
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=10,
        )

        response.raise_for_status()

        data = response.json()

        return data

    except requests.RequestException as e:
        return {
            "error": f"Request failed: {str(e)}"
        }

    except Exception as e:
        return {
            "error": str(e)
        }


@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP:
    Before confirming the purchase, interrupt and wait
    for a human decision ("yes" / anything else).
    """

    symbol = symbol.strip().upper()

    if quantity <= 0:
        return {
            "status": "error",
            "message": "Quantity must be greater than 0.",
            "symbol": symbol,
            "quantity": quantity,
        }

    # Pause the graph and request human approval.
    decision = interrupt(
        f"Approve buying {quantity} shares of {symbol}? (yes/no)"
    )

    if isinstance(decision, str) and decision.lower().strip() == "yes":
        return {
            "status": "success",
            "message": (
                f"Purchase order placed for "
                f"{quantity} shares of {symbol}."
            ),
            "symbol": symbol,
            "quantity": quantity,
        }

    return {
        "status": "cancelled",
        "message": (
            f"Purchase of {quantity} shares of {symbol} "
            "was declined by human."
        ),
        "symbol": symbol,
        "quantity": quantity,
    }


tools = [
    get_stock_price,
    purchase_stock,
]

llm_with_tools = llm.bind_tools(tools)


# -------------------
# 3. State
# -------------------

class ChatState(TypedDict):
    messages: Annotated[
        list[BaseMessage],
        add_messages,
    ]


# -------------------
# 4. Nodes
# -------------------

def chat_node(state: ChatState):
    """
    LLM node that may answer normally
    or request a tool call.
    """

    messages = state["messages"]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }


tool_node = ToolNode(tools)


# -------------------
# 5. Checkpointer
# -------------------

memory = MemorySaver()


# -------------------
# 6. Graph
# -------------------

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges(
    "chat_node",
    tools_condition,
)

graph.add_edge(
    "tools",
    "chat_node",
)

chatbot = graph.compile(
    checkpointer=memory
)


# -------------------
# 7. CLI with HITL
# -------------------

if __name__ == "__main__":

    # Same thread_id means the conversation
    # continues within MemorySaver.
    thread_id = "demo-thread"

    while True:

        user_input = input("You: ")

        if user_input.lower().strip() in {
            "exit",
            "quit",
        }:
            print("Goodbye!")
            break

        state = {
            "messages": [
                HumanMessage(content=user_input)
            ]
        }

        # Run graph.
        result = chatbot.invoke(
            state,
            config={
                "configurable": {
                    "thread_id": thread_id
                }
            },
        )

        # Check whether purchase_stock interrupted
        # execution for human approval.
        interrupts = result.get(
            "__interrupt__",
            []
        )

        if interrupts:

            prompt_to_human = interrupts[0].value

            print(f"HITL: {prompt_to_human}")

            decision = input(
                "Your decision: "
            ).strip().lower()

            # Resume the interrupted graph.
            result = chatbot.invoke(
                Command(resume=decision),
                config={
                    "configurable": {
                        "thread_id": thread_id
                    }
                },
            )

        messages = result["messages"]

        last_msg = messages[-1]

        if isinstance(last_msg.content, str):
           answer = last_msg.content
        else:
           answer = "".join(
              block.get("text", "")
              for block in last_msg.content
              if isinstance(block, dict)
              and block.get("type") == "text"
            )

        print(f"Bot: {answer}\n")
