from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
import streamlit as st
from prompts.loader import PromptLoader

def get_history_aware_retriever(llm, retriever):
    question_reframe_prompt = PromptLoader.build("question_reframe")
    return create_history_aware_retriever(llm=llm, retriever=retriever, prompt=question_reframe_prompt)

def get_documents_chain(llm):
    stuff_documents_prompt = PromptLoader.build("stuff_documents")
    return create_stuff_documents_chain(llm=llm, prompt=stuff_documents_prompt)

def retrieval_chain(history_aware_retriever, combine_docs_chain):
    return create_retrieval_chain(retriever=history_aware_retriever, combine_docs_chain=combine_docs_chain)
