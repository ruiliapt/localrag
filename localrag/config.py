from __future__ import annotations
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

import yaml

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


@dataclass
class StorageConfig:
    data_dir: str = "./data"


@dataclass
class EmbeddingConfig:
    provider: str = "openai"
    model: str = "text-embedding-3-small"
    base_url: Optional[str] = None
    api_key: Optional[str] = None


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    base_url: Optional[str] = None
    api_key: Optional[str] = None


@dataclass
class ChunkingConfig:
    chunk_size: int = 500
    overlap: int = 50


@dataclass
class SearchConfig:
    top_k: int = 5


@dataclass
class Config:
    storage: StorageConfig = field(default_factory=StorageConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    search: SearchConfig = field(default_factory=SearchConfig)

    _config_path: Optional[str] = field(default=None, repr=False)

    def __init__(self, config_path: Optional[str] = None):
        self.storage = StorageConfig()
        self.embedding = EmbeddingConfig()
        self.llm = LLMConfig()
        self.chunking = ChunkingConfig()
        self.search = SearchConfig()
        self._config_path = config_path

        path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
        if path.exists():
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            self._apply_dict(data)

        self._apply_env_overrides()

    def _apply_dict(self, data: dict):
        section_map = {
            "storage": self.storage,
            "embedding": self.embedding,
            "llm": self.llm,
            "chunking": self.chunking,
            "search": self.search,
        }
        for section_name, section_obj in section_map.items():
            if section_name in data and isinstance(data[section_name], dict):
                for key, value in data[section_name].items():
                    if hasattr(section_obj, key):
                        current = getattr(section_obj, key)
                        if isinstance(current, int) and not isinstance(value, int):
                            value = int(value)
                        setattr(section_obj, key, value)

    def _apply_env_overrides(self):
        section_map = {
            "storage": self.storage,
            "embedding": self.embedding,
            "llm": self.llm,
            "chunking": self.chunking,
            "search": self.search,
        }
        for section_name, section_obj in section_map.items():
            for f in fields(section_obj):
                env_key = f"LOCALRAG_{section_name.upper()}_{f.name.upper()}"
                env_val = os.environ.get(env_key)
                if env_val is not None:
                    current = getattr(section_obj, f.name)
                    if isinstance(current, int):
                        env_val = int(env_val)
                    setattr(section_obj, f.name, env_val)

    def set(self, dotted_key: str, value):
        section_name, key = dotted_key.split(".", 1)
        section_map = {
            "storage": self.storage,
            "embedding": self.embedding,
            "llm": self.llm,
            "chunking": self.chunking,
            "search": self.search,
        }
        section = section_map[section_name]
        current = getattr(section, key)
        if isinstance(current, int) and not isinstance(value, int):
            value = int(value)
        setattr(section, key, value)

    def save(self, path: Optional[str] = None):
        path = Path(path or self._config_path or _DEFAULT_CONFIG_PATH)
        data = {
            "storage": {"data_dir": self.storage.data_dir},
            "embedding": {
                "provider": self.embedding.provider,
                "model": self.embedding.model,
                "base_url": self.embedding.base_url,
                "api_key": self.embedding.api_key,
            },
            "llm": {
                "provider": self.llm.provider,
                "model": self.llm.model,
                "base_url": self.llm.base_url,
                "api_key": self.llm.api_key,
            },
            "chunking": {
                "chunk_size": self.chunking.chunk_size,
                "overlap": self.chunking.overlap,
            },
            "search": {"top_k": self.search.top_k},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
