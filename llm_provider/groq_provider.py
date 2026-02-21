from llm_provider.base_provider import BaseLLMProvider
from utils.config import Settings
from langchain.chat_models import BaseChatModel

class GroqLLMProvider(BaseLLMProvider):
    _cache = {}  # model + key → instance

    def __init__(self, api_key, model_name):
        self._model_name = model_name
        self._api_key = api_key

    def get_llm(self) -> BaseChatModel:
        key = (self._model_name, self._api_key)

        if key not in GroqLLMProvider._cache:
            from langchain_groq import ChatGroq
            GroqLLMProvider._cache[key] = ChatGroq(
                model=self._model_name,
                api_key=self._api_key
            )

        return GroqLLMProvider._cache[key]