# HF_NER_TOKENS = userdata.get("HF_NE_TOKEN")
import os
import shutil

# Local persistent storage directory
PERSIST_ROOT = os.path.abspath("./SEMEVAL25_NER_T2")

os.makedirs(PERSIST_ROOT, exist_ok=True)

CHECKPOINT_DB = os.path.join(PERSIST_ROOT, "langgraph_checkpoints.sqlite")

RESULTS_FILE = os.path.join(PERSIST_ROOT, "workflow_results.json")

os.makedirs(PERSIST_ROOT, exist_ok=True)

CHECKPOINT_DB = os.path.join(PERSIST_ROOT, "langgraph_checkpoints.sqlite")

RESULTS_FILE = os.path.join(PERSIST_ROOT, "workflow_results.json")

# Entity database migration
_local_entity_db = os.path.abspath("Entity.db")
_drive_entity_db = os.path.join(PERSIST_ROOT, "Entity.db")

if os.path.isfile(_local_entity_db) and not os.path.exists(_drive_entity_db):
    shutil.copy2(_local_entity_db, _drive_entity_db)
    print(f"Copied existing entity database to {_drive_entity_db}")


# ChromaDB migration
_local_chroma_dir = os.path.abspath("./chroma_entity_db")
_drive_chroma_dir = os.path.join(PERSIST_ROOT, "chroma_entity_db")

if os.path.isdir(_local_chroma_dir) and not os.path.exists(_drive_chroma_dir):
    shutil.copytree(_local_chroma_dir, _drive_chroma_dir)
    print(f"Copied existing Chroma store to {_drive_chroma_dir}")