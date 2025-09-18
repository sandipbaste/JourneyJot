import streamlit as st
from chatbot_backend import chatbot
from langchain_core.messages import HumanMessage

st.set_page_config(page_title="🌍 Travel Guide Bot", page_icon="✈️")

st.title("🌍 AI Travel Guide Chatbot")

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# Display Chat History
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
user_input = st.chat_input("Ask me about travel, destinations, or flights...")

if user_input:
    # Save User Message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # AI Response
    with st.chat_message("assistant"):
        with st.spinner("Assistant is typing... ⏳"):
            response_stream = chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config={"configurable": {"thread_id": "thread-1"}},
                stream_mode="messages"
            )
            ai_message = st.write_stream(
                message_chunk.content for message_chunk, _ in response_stream
            )

    # Save AI Response
    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
