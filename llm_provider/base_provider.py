from abc import ABC, abstractmethod
from langchain.chat_models import BaseChatModel

class BaseLLMProvider(ABC):
    @abstractmethod
    def get_llm(self) -> BaseChatModel:
        pass