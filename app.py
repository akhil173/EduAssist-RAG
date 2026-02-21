import streamlit as st
from document_loaders.loaders import load_and_split_uploaded_docs
import os
from llm_provider.provider_factory import ProviderFactory
from langchain_huggingface import HuggingFaceEmbeddings
from utils.config import get_config
from langchain_community.vectorstores import FAISS
from chain_provider.chain import retrieval_chain, get_history_aware_retriever, get_documents_chain
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.retrievers import BaseRetriever

hf_token = st.secrets["HF_TOKEN"]
api_key = st.secrets["GROQ_API_KEY"]

st.title("Edu Assist RAG")
st.write("Get CBSE type answers from the uploaded Lesson")

st.session_state.groq_key_valid = False
st.session_state.embedding_key_valid = False

@st.cache_resource
def get_embedding_model(api_key: str):
    os.environ["HF_TOKEN"] = api_key
    return HuggingFaceEmbeddings(model_name=get_config().embedding_model, model_kwargs={"trust_remote_code": True})

@st.cache_resource
def get_style_retriever(embeddings):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    style_vector_store = os.path.join(BASE_DIR, "docs", "style_vector_store")
    style_vector_store = FAISS.load_local(style_vector_store, embeddings, allow_dangerous_deserialization=True)
    return style_vector_store

@st.cache_resource
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()
    return st.session_state.store[session_id]

@st.cache_resource
def get_runnable_with_history(_retriever_chain_runnable, _get_session_history):
    return RunnableWithMessageHistory(
        runnable=_retriever_chain_runnable,
        get_session_history=_get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="output"
    )

def get_style_examples(retriever: FAISS, marks: int, k: int = 5) -> str:
    style_examples = retriever.similarity_search(
        query="style examples",
        filter={"marks": marks}
    )

    return [doc.page_content for doc in style_examples[:k]]


if api_key:
    try:
        llm = ProviderFactory.get_provider("groq", api_key).get_llm()
        llm.invoke("Who are you ?")
        st.session_state.groq_key_valid = True
        st.success("API key validated successfully!")
    except Exception as e:
        st.error("Invalid API Key. Please enter again.")
        st.session_state.groq_key_valid = False

if hf_token:
    try:
        embeddings = get_embedding_model(hf_token)
        embeddings.embed_query("Sample Query")
        st.session_state.embedding_key_valid = True
        st.success("Embedding Model API key validated successfully!")
    except Exception as e:
        print(e)
        st.error("Invalid API Key for Embedding Model. Please enter again.")
        st.session_state.embedding_key_valid = False

if st.session_state.groq_key_valid and st.session_state.embedding_key_valid:
    session_id = st.text_input("Session ID", value="default_session")

    if session_id:
        if 'store' not in st.session_state:
            st.session_state.store = {}

    uploaded_files = st.file_uploader("Please upload the PDF of the Lesson", type="pdf", accept_multiple_files=True)

    if uploaded_files:
        split_docs = load_and_split_uploaded_docs(uploaded_files=uploaded_files)

        vector_store = FAISS.from_documents(documents=split_docs, embedding=embeddings)

        retriever = vector_store.as_retriever()

        question = st.text_input(label="Enter the Question you want answer to : ")
        marks = st.selectbox(
            label="Select marks : ",
            options=[1, 2, 3, 5]
        )

        if question and marks:
            history_aware_retriever = get_history_aware_retriever(llm, retriever)
            stuff_document_chain = get_documents_chain(llm)
            history_aware_retriever = retrieval_chain(history_aware_retriever, stuff_document_chain)
            style_retriever = get_style_retriever(embeddings)
            runnable_with_history = get_runnable_with_history(history_aware_retriever, get_session_history)

            # style examples
            session_config = {"configurable": {"session_id": session_id}}
            style_examples = get_style_examples(style_retriever, marks)

            answer = runnable_with_history.invoke({
                "input": question,
                "marks": marks,
                "style_examples_list": style_examples,
            }, config=session_config)

            st.write(answer)




