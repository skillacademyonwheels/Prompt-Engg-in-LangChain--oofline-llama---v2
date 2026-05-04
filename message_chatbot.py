from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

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

chat_template = ChatPromptTemplate([
    ('system', "You are a helpful assistant. Respond clearly and concisely. Use the conversation history to provide context."),
    MessagesPlaceholder(variable_name="history"),
    ('human', "{input}")
])

chat_history = []
chat_history_file = os.path.join(os.path.dirname(__file__), "chat_history.txt")


def extract_assistant_text(raw_reply):
    text = raw_reply if isinstance(raw_reply, str) else getattr(raw_reply, "content", str(raw_reply))
    if "<|assistant|>" in text:
        text = text.rsplit("<|assistant|>", 1)[1]
    text = re.sub(r"<\|[^|]+\|>", "", text)
    text = text.replace("</s>", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

if os.path.exists(chat_history_file):
    with open(chat_history_file, "r", encoding="utf-8") as f:
        chat_history.extend(f.readlines())
else:
    # Create the file on first run so future appends/read are safe.
    with open(chat_history_file, "w", encoding="utf-8"):
        pass

  

# for msg in st.session_state["messages"]:
#     with st.chat_message(msg["role"]):
#         st.write(msg["content"])

user_input = st.chat_input("Type your message...")
if user_input:
    chat_history.append(f"User: {user_input}\n")
    with open(chat_history_file, "a", encoding="utf-8") as f:
        f.write(f"User: {user_input}\n")
        
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            prompt = user_input
            prompt_value = chat_template.invoke({"input": prompt, "history": chat_history})
            result = model.invoke(prompt_value)
            reply = extract_assistant_text(result.content)
        st.write(reply)
    chat_history.append(f"Assistant: {reply}\n")
    with open(chat_history_file, "a", encoding="utf-8") as f:
        f.write(f"Assistant: {reply}\n")

if st.button("Chat history"):
    for msg in chat_history:
        st.write(msg)

if st.button("Clear Chat"):
    chat_history = []
    with open(chat_history_file, "w", encoding="utf-8") as f:
        f.write("")
    st.rerun()
