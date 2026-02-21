import yaml
import streamlit as st
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
config_path = os.path.join(BASE_DIR, "config.yaml")

class Settings:
    def __init__(self):
        self._config_file = config_path
        with open(self._config_file) as f:
            self._config = yaml.safe_load(f)

        self.llm_provider = self._config["llm_provider"]
        self.embedding_model = self._config["embedding_model"]
        self.groq_model_name = self._config["model"]["groq"]["name"]
        self.rag_chunk_size = self._config["rag"]["chunk_size"]
        self.rag_chunk_overlap = self._config["rag"]["chunk_overlap"]


@st.cache_resource
def get_config():
    return Settings()