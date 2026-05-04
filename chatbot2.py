from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

import os
import re
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HOME'] = 'D:/LangChain Fundamentals/HuggingFaceCache'

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 512, "temperature": 0.3},
)
model = ChatHuggingFace(llm=llm)
st.header("A Simple chatbot using Offline Llama Model")
st.write("Ask any question and keep chatting naturally.")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

def extract_assistant_text(raw_reply):
    text = raw_reply if isinstance(raw_reply, str) else getattr(raw_reply, "content", str(raw_reply))
    if "<|assistant|>" in text:
        text = text.rsplit("<|assistant|>", 1)[1]
    text = re.sub(r"<\|[^|]+\|>", "", text)
    text = text.replace("</s>", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_conversation_prompt(new_user_message):
    history = st.session_state["messages"][-2:]
    parts = [
        SystemMessage(content="You are a helpful assistant. Respond clearly and concisely. Use the conversation history to provide context."),
    ]

    for msg in history:
        content = msg["content"] if isinstance(msg["content"], str) else msg["content"].content
        if msg["role"] == "user":
            parts.append(HumanMessage(content=content))
        else:
            parts.append(AIMessage(content=content))
    parts.append(HumanMessage(content=new_user_message))
    return parts

# for msg in st.session_state["messages"]:
#     with st.chat_message(msg["role"]):
#         st.write(msg["content"])

user_input = st.chat_input("Type your message...")
if user_input:
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            prompt = build_conversation_prompt(user_input)
            result = model.invoke(prompt)
            reply = extract_assistant_text(result.content)
        st.write(reply)
    st.session_state["messages"].append({"role": "assistant", "content": reply})


if st.button("Clear Chat"):
    st.session_state["messages"] = []
    st.rerun()
