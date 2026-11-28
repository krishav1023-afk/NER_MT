"""
Configuration for the NER MT.
"""
from functools import lru_cache
from dataclasses import dataclass, field
from typing import Dict, List
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
import os
from dotenv import load_dotenv


ENV_PATH = Path(__file__).resolve().parent.parent.parent
load_dotenv(dotenv_path=ENV_PATH/ ".env")

class Settings(BaseSettings):

    # Languages
    SOURCE_LANGUAGE: str = "en"
    TARGET_LANGUAGE: str = "es"

    SUPPORTED_LANGUAGES: List[str] = [
                            SOURCE_LANGUAGE,
                            TARGET_LANGUAGE,
                        ]


    # Wikidata API
    WIKIDATA_API_URL: str = ""

    HEADERS: Dict = {"User-Agent": (
            "EntityTranslationResearch/1.0 "
            "(xyz@gmail.com)"
        )}

    # Congig settings

    BATCH_SIZE: int = 50
    REQUEST_TIMEOUT: int = 30
    MAX_RETRIES: int = 5
    RETRY_BACKOFF: int = 2
    REQUEST_DELAY: float = 0.1
    PERSIST_ROOT: str = ""
    CHROMA_PATH: str = ""

    EMBEDDING_MODEL:str = "bge-m3"
    OLLAMA_MODEL:str = "qwen3:8b"
    CONTEXT_COLLECTION:str = "entity_context_bge_m3_v1"

    DEFAULT_LANGUAGE:str = "en"

    DEFAULT_TOP_K:int = 20

    # Batch size for indexing
    DEFAULT_BATCH_SIZE:int = 64


    # Wikidata properties used for retrieval


    IMPORTANT_PROPERTIES: Dict = {

        "P31": "instance_of",

        "P279": "subclass_of",

        "P361": "part_of",

        "P527": "has_part",

        "P17": "country",

        "P27": "nationality",

        "P495": "country_of_origin",

        "P131": "located_in",

        "P159": "headquarters",

        "P1376": "capital_of",

        "P106": "occupation",

        "P101": "field_of_work",

        "P39": "position_held",

        "P641": "sport",

        "P50": "author",

        "P57": "director",

        "P58": "screenwriter",

        "P86": "composer",

        "P170": "creator",

        "P175": "performer",

        "P178": "developer",

        "P176": "manufacturer",

        "P123": "publisher",

        "P264": "record_label",

        "P136": "genre",

        "P407": "language",

        "P364": "original_language",

        "P400": "platform",

        "P449": "original_network",

        "P452": "industry",

        "P425": "field",

        "P921": "main_subject",

        "P828": "has_cause",

        "P737": "influenced_by",
    }


    # Retrieval Text Configuration

    TEXT_FIELDS: List = ["labels", "aliases", "descriptions", "claims"]

    # Recovery Configuration


    ENABLE_DESCRIPTION_RECOVERY:bool = True
    ENABLE_ALIAS_RECOVERY:bool = True
    ENABLE_TARGET_LABEL_RECOVERY:bool = True
    ENABLE_CLAIM_RECOVERY:bool = True

    # Embedding Configuration


    # EMBEDDING_MODEL: str = "intfloat/multilingual-e5-large"

    NORMALIZE_EMBEDDINGS: bool = True

 

    

    HF_NER_TOKEN: str 

    # if not HF_NER_TOKEN:
    #     raise RuntimeError("HF_NER_TOKEN is not configured")

    OLLAMA_BASE_URL: str= ""

    OLLAMA_EMBEDDING_MODEL: str = "bge-m3"

    OLLAMA_TRANSLATION_MODEL: str = "qwen3:8b"

    OLLAMA_VERIFIER_MODEL:str = "gemma4"

    CHROMA_PATH: str = ""

    model_config = SettingsConfigDict(env_file = str(ENV_PATH/ ".env"), extra='ignore')

@lru_cache
def get_settings() -> Settings:
    return Settings()