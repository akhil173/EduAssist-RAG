from langchain_classic.prompts import ChatPromptTemplate, MessagesPlaceholder
import yaml
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "prompts.yaml")

class PromptLoader:
    _prompts = None

    @classmethod
    def load_prompts(cls):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Prompt file not found: {file_path}")
        if cls._prompts is None:
            with open(file_path, 'r') as f:
                cls._prompts = yaml.safe_load(f)
        return cls._prompts
    
    @classmethod
    def get_prompt_config(cls, name):
        cls.load_prompts()
        prompts = cls._prompts
        if name not in prompts:
            raise ValueError(f"{name} not found in prompts")
        return prompts[name]
    
    @classmethod
    def build(cls, name):
        cfg = cls.get_prompt_config(name)
        messages = []

        # System 
        if "system" in cfg:
            messages.append(("system", cfg["system"]))
        
        # Chat History
        if cfg.get("include_history", False):
            messages.append(MessagesPlaceholder(variable_name="chat_history"))

        # User
        if "user" in cfg:
            messages.append(("user", cfg["user"]))

        # Build Chat Prompt Template
        return ChatPromptTemplate.from_messages(messages)