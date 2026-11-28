# CONFIGURATION
import unicodedata
import re
import logs
import chromadb
from pathlib import Path
from typing import List, Optional
from app.entity_memory import EntityMemory
from app.config.config import get_settings
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


logger = logs.Logs()
settings = get_settings()

# NORMALIZATION

def normalize_surface(text: str) -> str:
    """
    Normalize an entity surface for lexical comparison.

    Example:
        "José Mourinho" -> "jose mourinho"
        "Edward-Cullen" -> "edward cullen"
    """
    if not text:
        return ""

    text = str(text).casefold()

    # Unicode decomposition
    text = unicodedata.normalize("NFKD", text)

    # Remove diacritics
    text = "".join(char for char in text if not unicodedata.combining(char))

    # Replace punctuation with spaces
    text = re.sub(r"[^\w\s]", " ", text)

    # whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# CHROMA ENTITY STORE

class EntityChromaStore:

  def __init__(self, persist_directory: str = settings.CHROMA_PATH, embedding_model: str = settings.EMBEDDING_MODEL):
    """
    Local persistent Chroma database.
    """

    Path(persist_directory).mkdir(parents=True,exist_ok=True)

    # Persistent Chroma client
    self.client = chromadb.PersistentClient(path=persist_directory)

    # LangChain embedding interface
    self.embeddings = OllamaEmbeddings(model=embedding_model)

    self.context_store = Chroma(client=self.client,
                        collection_name=settings.CONTEXT_COLLECTION,
                        embedding_function=self.embeddings,
                        collection_metadata={"hnsw:space": "cosine"})



  # ENTITY -> CONTEXT TEXT

  def _build_context_text(self, entity: EntityMemory) -> str:
    """
    Build the compact semantic representation.

    Spanish target label is deliberately NOT embedded.
    Retrieval should determine the source entity first.
    """

    parts: list[str] = []

    # English label
    en_label = entity.lexical.labels.get("en")

    if en_label:
      parts.append(f"label: {en_label}")

    # Entity types
    if entity.metadata.entity_types:
      parts.append("entity type: " + ", ".join(entity.metadata.entity_types))

    # English description
    en_description = entity.lexical.descriptions.get("en")
    if en_description: parts.append(f"description: {en_description}")

    # English aliases
    en_aliases = entity.lexical.aliases.get("en", [])
    if isinstance(en_aliases, str): en_aliases = [en_aliases]

    en_aliases = [str(x) for x in en_aliases if x]

    if en_aliases: parts.append("Aliases: " + ", ".join(en_aliases))

    # English Wikipedia title
    en_wikipedia_title = entity.lexical.wikipedia_titles.get("en")

    if en_wikipedia_title:

      if isinstance(en_wikipedia_title, str):

        parts.append(f"Wikipedia title: {en_wikipedia_title}")

      else:

        titles = [str(x) for x in en_wikipedia_title if x]

        if titles:

          parts.append("Wikipedia titles: " + ", ".join(titles))

    return "\n".join(parts)

  # DOCUMENT CREATION

  def _context_document(self, entity: EntityMemory) -> Document:

    metadata = {"qid": entity.metadata.qid,"language": settings.DEFAULT_LANGUAGE}

    if entity.metadata.entity_types:
      metadata["entity_type"] = entity.metadata.entity_types

    else:
      metadata["entity_type"] = "Unknown"

    return Document(page_content=self._build_context_text(entity), metadata=metadata,)


  # EXISTING ID CHECK

  # staticmethod
  # def _existing_ids(store: Chroma, ids: list[str]) -> set[str]:

  #   if not ids:
  #     return set()

  #   existing_docs = store.get_by_ids(ids)

  #   existing = set()

  #   for doc in existing_docs:
  #     if doc.id:
  #       existing.add(doc.id)

  #   return existing

  @staticmethod
  def _document_id(qid: str) -> str:

    return f"entity:{qid}"


  # def upsert_entity(self, entity: EntityMemory):

  #   document = self._context_document(entity)

  #   doc_id = self._document_id(entity.qid)

  #   existing = self.context_store.get(ids = [doc_id])

  #   if existing and existing.get("ids"):
  #     self.context_store.update_documents(ids = [doc_id], documents = [document])

  #   else:
  #     self.context_store.add_documents(documents=[document],ids=[doc_id])


  # BATCH UPSERT

  def upsert_entities(self, entities: List[EntityMemory]) -> None:

    if not entities:
      return

    existing = self.context_store.get(ids=[

                    self._document_id(entity.metadata.qid)

                    for entity in entities

                    if entity.metadata.qid
                    ])

    existing_ids = set(existing.get("ids", []))

    documents = []
    ids = []

    for entity in entities:

      if (self._document_id(entity.metadata.qid) in existing_ids):
        continue

      documents.append(self._context_document(entity))

      ids.append(self._document_id(entity.metadata.qid))

    if not documents:
      return

    self.context_store.add_documents(documents=documents,ids=ids)


  # GLOBAL SEMANTIC SEARCH

  def search(self, query: str, k: int = settings.DEFAULT_TOP_K):

    results = (self.context_store.similarity_search_with_score(query=query,k=k))

    output = []

    for document, distance in results:

      similarity = 1.0 - float(distance)

      output.append({"qid": document.metadata["qid"],
                      "entity_type": document.metadata.get("entity_type"),
                      "context": document.page_content,
                      "distance": float(distance),
                      "similarity": similarity,
                    })

    return output

  # CANDIDATE-RESTRICTED SEMANTIC SEARCH

  def search_candidates(self, mention: str, sentence: str,
                        candidate_qids: list[EntityMemory], k: Optional[int] = None):



      # return []
    logger.log("debug","MENTIONS: ",1,mention)
    logger.log("debug","MENTIONS TYPE: ",1,type(mention))
    logger.log("debug","QIDS: ",1,candidate_qids)

    if not candidate_qids:
      logger.log("warning",f"No candidates available for mention: {mention}")
      return {'mention': mention, 'candidates': []}

    candidate_qids = [entity.metadata.qid for entity in candidate_qids if entity.metadata.qid]

    candidate_qids = list(dict.fromkeys(candidate_qids))

    # Build semantic query

    query = (f"Entity mention: {mention}\n"
              f"Sentence context: {sentence}")

    # Number of results

    top_k = min(k or len(candidate_qids), len(candidate_qids))

    # Restrict Chroma to candidate QIDs

    where = {"qid": {"$in": candidate_qids}}

    results = (self.context_store.similarity_search_with_score(query=query,
                                                        k=top_k,
                                                        filter=where))

    output = []

    for rank, (document, distance) in enumerate(results,start=1):

        similarity = (1.0 - float(distance))

        output.append({
            "rank": rank,

            "qid": document.metadata["qid"],

            "context":document.page_content,

            "distance":float(distance),

            "similarity":similarity
            })

    return {'mention': mention, 'candidates': output}

  # if qid exits or not

  def contains_qid(self,qid: str) -> bool:

      doc_id = self._document_id(qid)

      result = self.context_store.get(ids=[doc_id])

      return bool(result and result.get("ids"))

  # Stats

  def count(self) -> int:

      return self.context_store._collection.count()