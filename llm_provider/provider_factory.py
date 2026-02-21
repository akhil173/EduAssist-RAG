from utils.config import get_config
from .groq_provider import GroqLLMProvider
from .base_provider import BaseLLMProvider

class ProviderFactory:

    @staticmethod
    def get_provider(provider_name: str, api_key: str) -> BaseLLMProvider:
        provider_name = provider_name.lower()
        cfg = get_config()

        if provider_name == "groq":
            return GroqLLMProvider(api_key=api_key, model_name=cfg.groq_model_name)
        else:
            raise ValueError(f"Unknown LLM provider: {provider_name}")