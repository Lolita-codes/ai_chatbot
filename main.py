import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, PromptTemplate
from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_chroma.vectorstores import Chroma

loader = PyPDFLoader("Medication Safety.pdf")
docs = loader.load()

token_splitter = TokenTextSplitter(chunk_size=300, chunk_overlap=40, encoding_name="cl100k_base")
chunks = token_splitter.split_documents(docs)

COHERE_API_KEY = st.secrets["COHERE_API_KEY"]
embeddings = CohereEmbeddings(model="embed-multilingual-v3.0")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="db"
)

retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 1, "lambda_multiselect": 0.7})

str_output_parser = StrOutputParser()

PROMPT_SYSTEM = """
You are a helpful assistant that can answer questions about the medication safety.
Answer the question using only the provided context.
"""
PROMPT_TEMPLATE_HUMAN = """
This is the question:
{question}

This is the context:    
{context}
"""

prompt_system = SystemMessage(content=PROMPT_SYSTEM)
prompt_template_human = HumanMessagePromptTemplate.from_template(PROMPT_TEMPLATE_HUMAN)
chat_prompt_template = ChatPromptTemplate([prompt_system, prompt_template_human])

llm = ChatCohere(model="command-r-plus")

chain = ({'context': retriever, 
        'question': RunnablePassthrough()} 
        | chat_prompt_template 
        | llm 
        | str_output_parser
        )

st.header("Simple AI Chatbot", divider="rainbow")

st.write("This is a simple AI chatbot.")

question = st.text_input("Type a question:")

if st.button("Ask"):
    if question:
        with st.spinner("Thinking..."):
            response_placeholder = st.empty()
            response_text = ""
            response = chain.stream(question)

            for chunk in response:
                response_text += chunk
                response_placeholder.markdown(response_text)
    else:
        st.warning("Please type a question.", icon="⚠️")
