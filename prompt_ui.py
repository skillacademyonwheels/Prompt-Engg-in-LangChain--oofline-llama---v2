import streamlit as st
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate, load_prompt

import os
import re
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

st.header("Research Tool using Offline Llama Model")
st.write("Ask any research-related question and get a detailed answer!")

paper_input = st.selectbox("Select a research paper:",["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"])

style_input = st.selectbox("Select a response style:",["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"])

length_input = st.selectbox("Select Explanation Length:",["Short (1-3 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"])

template = load_prompt("research_summary_template.json")


def clean_model_output(response_obj):
    # ChatHuggingFace returns an AIMessage; extract plain content for display.
    raw_text = getattr(response_obj, "content", str(response_obj))

    if "<|assistant|>" in raw_text:
        raw_text = raw_text.split("<|assistant|>", 1)[1]

    raw_text = re.sub(r"<\|[^|]+\|>", "", raw_text)
    raw_text = raw_text.replace("</s>", "").strip()
    return raw_text

if st.button("Generate Explanation"):
    # prompt = template.invoke({"paper_input": paper_input, "style_input": style_input, "length_input": length_input})
    chain = template | model
    result = chain.invoke({"paper_input": paper_input, "style_input": style_input, "length_input": length_input})
    with st.spinner("Generating explanation..."):
        response = result.content
    st.subheader("Generated Explanation:")
    st.write(clean_model_output(response))