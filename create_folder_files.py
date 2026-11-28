from pathlib import Path
# current working dir
root = Path('.')

# Folders
folders = ["app/main.py",
           "app/pipeline/state.py",
           "app/pipeline/graph.py",
           "app/pipeline/retrieval.py",
           "app/pipeline/reranker.py",
           "app/pipeline/entity_selection.py",
           "app/pipeline/translation.py",
           "app/pipeline/verification.py",
           "app/entity_memory/models.py",
           "app/entity_memory/wikidata_client.py",
           "app/entity_memory/claims.py",
           "app/entity_memory/recovery.py",
           "app/config.py",
           "chroma_entity_db/",
           "logs/",
           "app/schemas.py"]

files = [".env",
         "requirements.txt"]

# create folder
for folder in folders:
    folder_path = root/folder
    folder_path.mkdir(parents=True, exist_ok=True)
    print(f"folder Created:{folder_path}")
# create files
for file in files:
    print(f"file Created:{(root/file).touch(exist_ok=True)}")

print("Project Structure Created Successfully")