from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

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

def clean_model_output(response_obj):
    raw_text = getattr(response_obj, "content", str(response_obj))
    if "<|assistant|>" in raw_text:
        raw_text = raw_text.split("<|assistant|>", 1)[1]
    raw_text = re.sub(r"<\|[^|]+\|>", "", raw_text)
    return raw_text.replace("</s>", "").strip()

def build_conversation_prompt(new_user_message):
    history = st.session_state["messages"][-8:]
    parts = [
        "You are a helpful assistant. Respond clearly and concisely.",
        "Conversation so far:"
    ]
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        parts.append(f"{role}: {msg['content']}")
    parts.append(f"User: {new_user_message}")
    parts.append("Assistant:")
    return "\n".join(parts)

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Type your message...")
if user_input:
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            prompt = build_conversation_prompt(user_input)
            result = model.invoke(prompt)
            reply = clean_model_output(result)
        st.write(reply)
    st.session_state["messages"].append({"role": "assistant", "content": reply})

if st.button("Clear Chat"):
    st.session_state["messages"] = []
    st.rerun()
