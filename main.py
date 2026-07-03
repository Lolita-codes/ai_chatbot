import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, PromptTemplate
from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_chroma.vectorstores import Chroma

# Set up the page UI
st.set_page_config(page_title="AI Document Chatbot", layout="centered")
st.header("📄 Custom PDF AI Chatbot", divider="rainbow")
st.write("Upload any PDF document and ask questions about its content in any language.")

# Load API Key
COHERE_API_KEY = st.secrets["COHERE_API_KEY"]
os.environ["COHERE_API_KEY"] = COHERE_API_KEY

# Initialize Session State variables
if "chain" not in st.session_state:
    st.session_state.chain = None
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# 1. File Uploader Widget
uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

# 2. Process the PDF only if a new file is uploaded
if uploaded_file is not None:
    # Check if the user uploaded a new file to avoid reprocessing the same one
    if st.session_state.current_file != uploaded_file.name:
        st.session_state.current_file = uploaded_file.name
        
        with st.spinner("Processing your PDF and building the database..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name

            # Load and split the document
            loader = PyPDFLoader(tmp_file_path)
            docs = loader.load()

            token_splitter = TokenTextSplitter(chunk_size=300, chunk_overlap=40, encoding_name="cl100k_base")
            chunks = token_splitter.split_documents(docs)

            embeddings = CohereEmbeddings(model="embed-multilingual-v3.0")

            # Create an in-memory vector store 
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings
            )

            retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 3, "lambda_multiselect": 0.7})

            str_output_parser = StrOutputParser()

            PROMPT_SYSTEM = """
            You are a helpful AI assistant. Answer the user's question using ONLY the provided context.
            If the answer is not contained in the context, simply say that you do not know. 
            """
            PROMPT_TEMPLATE_HUMAN = """
            Question:
            {question}

            Context:    
            {context}
            """

            prompt_system = SystemMessage(content=PROMPT_SYSTEM)
            prompt_template_human = HumanMessagePromptTemplate.from_template(PROMPT_TEMPLATE_HUMAN)
            chat_prompt_template = ChatPromptTemplate([prompt_system, prompt_template_human])

            llm = ChatCohere(model="command-r-plus-08-2024")

            # Build the chain and save it to Streamlit's session state
            st.session_state.chain = (
                {'context': retriever, 'question': RunnablePassthrough()} 
                | chat_prompt_template 
                | llm 
                | str_output_parser
            )
            
            # Clean up the temporary file from the server
            os.remove(tmp_file_path)
            
        st.success(f"'{uploaded_file.name}' processed successfully! You can now ask questions.")

# 3. Chat Interface (Only shows up if a document has been successfully processed)
if st.session_state.chain is not None:
    st.markdown("---")
    question = st.text_input("Type a question about your document:")

    if st.button("Ask"):
        if question:
            with st.spinner("Thinking..."):
                response_placeholder = st.empty()
                response_text = ""
                
                # Use the chain saved in session_state
                response = st.session_state.chain.stream(question)

                for chunk in response:
                    response_text += chunk
                    response_placeholder.markdown(response_text)
        else:
            st.warning("Please type a question.", icon="⚠️")
elif uploaded_file is None:
    st.info("👆 Upload a PDF file above to get started.")