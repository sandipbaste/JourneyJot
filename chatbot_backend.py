from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv

load_dotenv()

# Gemini Model
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")

# System Prompt for Travel Guide
SYSTEM_PROMPT = SystemMessage(content=(
    "You are a professional travel guide. "
    "Provide structured, clear, and detailed answers to help users explore destinations, "
    "plan trips, and learn about culture, food, transport, and attractions. "
    "Always be polite, concise, and engaging."
))

# Define State
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# Chat Node
def chat_node(state: ChatState):
    user_message = state["messages"][-1].content.lower()

    # --- Special Case: Flight Queries ---
    if "flight" in user_message or "ticket" in user_message or "airline" in user_message:
        response_text = (
            "I do not have access to real-time information, including live flight availability and pricing. "
            "To find flights from Nashik to Goa on September 29th, 2025, I recommend you check directly with online travel agencies (OTAs) such as:\n\n"
            "- **MakeMyTrip**: A popular Indian OTA\n"
            "- **Goibibo**: Another major Indian OTA\n"
            "- **Yatra**: Yet another well-known Indian OTA\n"
            "- **Cleartrip**: A reputable Indian OTA\n"
            "- **Google Flights**: A metasearch engine that compares flights from various airlines and OTAs\n"
            "- **Skyscanner**: Similar to Google Flights, it compares prices from multiple sources\n\n"
            "These websites allow you to input your desired travel dates and see available flights and prices. "
            "Keep in mind that flight availability and prices change constantly, so booking in advance is generally recommended, "
            "especially for travel dates further out. Since Nashik might have limited direct flights to Goa, "
            "you might need to consider flights from a nearby larger airport like Mumbai."
        )
        return {"messages": [HumanMessage(content=response_text)]}

    # --- Default Travel Guide Mode ---
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

# Graph Setup
checkpointer = InMemorySaver()
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

# Compile Chatbot
chatbot = graph.compile(checkpointer=checkpointer)
