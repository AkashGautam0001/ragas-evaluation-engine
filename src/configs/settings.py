"""
src/configs/settings.py — Central config (Pydantic v2 compatible)
"""
from __future__ import annotations
import os
from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    openai_api_key: str = Field(default="sk-placeholder")
    embedding_model: str = Field(default="text-embedding-3-small")
    chat_model: str = Field(default="gpt-4o-mini")
    chroma_persist_dir: str = Field(default="./chroma_db")
    chroma_collection_name: str = Field(default="rag_collection")
    top_k: int = Field(default=5)
    default_chunk_size: int = 512
    default_chunk_overlap: int = 64
    semantic_breakpoint_threshold: float = 0.85

    model_config = {"env_file": ".env", "extra": "ignore"}

settings = Settings()