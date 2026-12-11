import os
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()


def get_embedding_function(logger=None):
    provider = os.getenv("EMBEDDING_PROVIDER", "huggingface")
    if logger:
        logger.info(f"Embedding provider: {provider}")
        logger.info(f"Embedding model: {os.getenv('EMBEDDING_MODEL')}")

    if provider == "ollama":
        return OllamaEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"),
        )

    elif provider == "huggingface":
        return HuggingFaceEmbeddings(
            model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        )

    else:
        raise ValueError(f"Unknown embedding provider: {provider}")

