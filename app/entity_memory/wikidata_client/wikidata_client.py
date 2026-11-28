


"""
Data models for the Wikidata Knowledge Base.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
# from pathlib import Path
# Wikidata API Client

# from __future__ import annotations
from typing import Dict, Iterable, Iterator, List, Optional, Sequence
import time
import logs
from tqdm import tqdm
import requests
from app.config.config import get_settings 
from app.entity_memory import EntityMemory


# from settings import (
#     WIKIDATA_API_URL,
#     HEADERS,
#     BATCH_SIZE,
#     REQUEST_TIMEOUT,
#     MAX_RETRIES,
#     RETRY_BACKOFF,
#     REQUEST_DELAY,
# )

# logger = logging.getLogger(__name__)
logger = logs.Logs()
settings = get_settings()

class WikidataClient():

  def __init__(self, batch_size: int = settings.BATCH_SIZE, timeout: int = settings.REQUEST_TIMEOUT,
                retries: int = settings.MAX_RETRIES):

    self.batch_size = batch_size
    self.timeout = timeout
    self.retries = retries

    # Request throttling
    self.request_interval = 0.5
    self._last_request_time = 0.0 # time stamp for previous req

    # Reuse one HTTP connection
    self.session = requests.Session()
    self.session.headers.update(settings.HEADERS)


    # Caches

    # QID -> complete entity JSON
    self.entity_cache: Dict[str, dict] = {}

    # language -> {QID -> label}
    # self.label_cache: Dict[str, Dict[str, str]] = {}
    self.resolved_label_cache: Dict[str, Dict[str, str]] = {}

    # Statistics
    self.stats = {
        "api_requests": 0,
        "entities_downloaded": 0,
        "labels_resolved": 0,
        "cache_hits": 0,
    }

  # Private utilities


  @staticmethod
  def chunk(items: Sequence[str]| Iterator[List[str]], size: int) -> Iterator[List[str]]:
    for start in range(0, len(items), size):
      yield list(items[start:start + size])



  def _request(self, params: dict) -> dict:
    """
    Execute one request against Wikidata.
    """

    for attempt in range(self.retries):

      # Global request throttle
      elapsed = time.monotonic() - self._last_request_time

      # check for time elapsed since past req
      if elapsed < self.request_interval:

        time.sleep(self.request_interval - elapsed)

      self._last_request_time = time.monotonic()

      # Request
      response = self.session.get(
          settings.WIKIDATA_API_URL,
          params=params,
          timeout=self.timeout
      )

      self.stats["api_requests"] += 1

      # Rate limited
      if response.status_code == 429:
        # extracting waiting time from server before passing next req
        retry_after = response.headers.get("Retry-After")

        if retry_after is not None:
          try:
              wait = int(retry_after)
          except ValueError:
              wait = 5
        else:
          wait = min(60, 5 * (2 ** attempt))

        logger.log(
            "warning",
            f"429 Too Many Requests. "
            f"Waiting {wait}s before retry "
            f"({attempt + 1}/{self.retries})."
        )

        time.sleep(wait)
        continue

      # Temporary server errors
      if response.status_code in (500, 502, 503, 504):

        wait = min(60, 5 * (2 ** attempt))

        logger.log("warning",
                  f"HTTP {response.status_code}. "
                  f"Waiting {wait}s before retry "
                  f"({attempt + 1}/{self.retries}).")

        time.sleep(wait)
        continue

      # Other HTTP errors

      response.raise_for_status()

      # Success
      return response.json()

    raise RuntimeError(f"Maximum retries ({self.retries}) exceeded.")


  @staticmethod
  def _normalize_languages(languages: Sequence[str] | str) -> str:
    """
    Convert ["en","es"] into en|es
    """

    if isinstance(languages, str):
      return languages

    return "|".join(languages)


  @staticmethod
  def _normalize_props(props: Sequence[str] | str) -> str:
    """
    Convert ["labels","aliases"] into labels|aliases
    """

    if isinstance(props, str):
      return props

    return "|".join(props)


  def clear_cache(self):
    """
    Remove all cached entities and labels.
    """

    self.entity_cache.clear()
    self.resolved_label_cache.clear()


  def cache_statistics(self):

    return {

        "cached_entities":
            len(self.entity_cache),

        "cached_languages":
            len(self.resolved_label_cache),

        "statistics":
            self.stats.copy(),
    }

      # Entity Fetching

  def fetch_entities(self, qids: Sequence[str], languages: Sequence[str] = ("en","es"),
                      props: Sequence[str] = ("labels", "descriptions", "aliases",
                                              "claims", "sitelinks"),
                      use_cache: bool = True) -> Dict[str, dict]:
    # logger.log("info","Inside fetch_entities fn.",1,len(qids))
    if not qids:
      logger.log("warning","Didn't receive qids")
      return {}

    logger.log("Debug",f"Total QIDs for this sentence: {len(qids)}")
    # Remove duplicates while preserving order
    qids = list(dict.fromkeys(qids))

    logger.log("Debug",f"Total unique QIDs for this sentence: {len(qids)}")

    result = {}

    missing = []

    if use_cache:

      for qid in qids:

        if qid in self.entity_cache:

          self.stats["cache_hits"] += 1
          result[qid] = self.entity_cache[qid]

        else:

          missing.append(qid)

    else:

      missing = qids

    batches = self.chunk(missing, self.batch_size)
    # download only uncached entities

    for batch in tqdm(batches,
                      total = (len(missing)+self.batch_size - 1)//self.batch_size,
                      desc = "Fetching Entities",
                      unit = "batch",
                      colour = "green",
                      dynamic_ncols = True,
                      bar_format = (
                                      "{desc} "
                                      "{bar:40} "
                                      "{percentage:3.0f}% | "
                                      "{n_fmt}/{total_fmt} batches | "
                                      "⏱ {elapsed} | "
                                      "ETA {remaining} | "
                                      "{rate_fmt}"
                                  )):

      params = {

          "action": "wbgetentities",

          "format": "json",

          "ids": "|".join(batch),

          "languages": self._normalize_languages(languages),

          "props": self._normalize_props(props),
      }

      data = self._request(params)
      entities = data.get("entities", {})

      for qid, entity in entities.items():

        self.entity_cache[qid] = entity

        result[qid] = entity

        self.stats["entities_downloaded"] += 1

      time.sleep(settings.REQUEST_DELAY)

    return result


  def fetch_entity(self, qid: str, languages: Sequence[str] = ("en",),
                    props: Sequence[str] = ("labels", "descriptions", "aliases",
                                            "claims", "sitelinks"),
                    use_cache: bool = True) -> Optional[dict]:
    """
    Download one entity.

    Example
    entity = client.fetch_entity("Q30")
    """

    entities = self.fetch_entities([qid], languages=languages, props=props,
                                    use_cache=use_cache)

    return entities.get(qid)


  def entity_exists(self, qid: str) -> bool:
    """
    Check whether an entity exists on Wikidata.
    """

    entity = self.fetch_entity(qid, props=("labels"))

    if entity is None:
      print(f'ID: {qid} is not present on Wikidata')
      return False

    if entity.get("missing", False):
      print(f'ID: {qid} is missing on Wikidata')
      return False

    return True

  def search_by_labels(self, labels: Iterable[str]):
    """
    Search Wikidata for multiple labels and return unique QIDs.
    Parameters:

    labels: Label/name to search for.

    Returns: Set of unique Wikidata QIDs.
    """

    if not isinstance(labels, Iterable):
      raise TypeError("labels must be an iterable of strings.")

    language: str = "en"
    limit: int = 20

    unseen_labels = set() # deduplicated labels
    # tru_labels = [] # labels that exist without getting lowercased
    unseen_qids = set()

    # checks for duplicated labels
    for label in labels:

      if not isinstance(label, str):
        continue

      query = label.strip()

      label_key = label.strip().casefold() #converting it to lowercase

      if label_key in unseen_labels: continue

      unseen_labels.add(label_key)

    # for label in unseen_labels:
      params = {
                "action": "wbsearchentities",
                "format": "json",
                "search": query,
                "language": language,
                "uselang": language,
                "type": "item",
                "limit": min(limit, 50),
              }
      # print("REQ is READY")
      try:
        data = self._request(params)
      # logger.log("debug","DATA: ",1,data)
      except Exception as e:
        logger.log("warning", f"Wikidata search failed for '{query}': {e}")
        continue

      qids = [
          result["id"] for result in data.get("search",[])
          if result.get("id", "").startswith("Q")
          ]

      if not qids:
        logger.log("warning","Searched QIDs not identified! No qid retrieved")
        continue

      unseen_qids.update(qids)
    # qids_desc.update(qids_desc)

    return unseen_qids




  def search_by_label(self, label: str, language: str = "en", limit: int = 20,
                      entity_memory_builder=None) -> List[EntityMemory]:
    """
    Search Wikidata entities by label and return EntityMemory objects.
    Parameters:

    label: Label/name to search for.

    language: Language used by Wikidata's search engine.

    limit: Maximum number of search results.

    entity_memory_builder: Object that provides create_entity_memory(entity).

    Returns: List[EntityMemory]
    """

    if not label or not label.strip():
      raise ValueError("Found no label.")

    if limit < 1:
      raise ValueError("Function expects atleast one search limit.")

    # if entity_memory_builder is None:
    #   raise ValueError("entity_memory_builder is required. "
    #   "Pass your RecoveryEngine instance.")

    params = {
              "action": "wbsearchentities",
              "format": "json",
              "search": label.strip(),
              "language": language,
              "uselang": language,
              "type": "item",
              "limit": min(limit, 50),
            }

    data = self._request(params)
    logger.log("debug","DATA: ",1,data)

    search_results = data.get("search", [])
    logger.log("debug","RES: ",1,search_results)

    if not search_results:
      logger.log("warning",f"No Wikidata candidates found for: {label}")
      return []

    # Extract QIDs returned by wbsearchentities
    qids = [result["id"] for result in search_results if result.get("id", "").startswith("Q")]

    if not qids:
      logger.log("warning", f"No Wikidata QIDs found for: {label}")
      return []

    # Download complete Wikidata entities.
    # This also uses your existing entity cache.
    entities = self.fetch_entities(
        qids,
        languages=(language,),
        props=(
            "labels",
            "descriptions",
            "aliases",
            "claims",
            "sitelinks",
        ),
    )

    memories = []

    # Preserve Wikidata search ranking/order
    for qid in qids:
        entity = entities.get(qid)

        if entity is None:
            continue

        memory = entity_memory_builder.create_entity_memory(entity)

        memories.append(memory)

    return memories

  def fetch_missing_entities(self, qids: Sequence[str]) -> Dict[str, dict]:
    """
    Download only entities not already cached.
    """

    missing = [qid for qid in qids if qid not in self.entity_cache]

    return self.fetch_entities(missing, use_cache=False)



  def preload_entities(self, qids: Sequence[str]):
    """
    Convenience method.

    Downloads entities into cache without returning them.
    """

    self.fetch_entities(qids)



  def has_entity(self, qid: str) -> bool:
    """
    Returns True if entity already exists in cache.
    """

    return qid in self.entity_cache


  def get_cached_entity(self, qid: str) -> Optional[dict]:
    """
    Return entity directly from cache.
    """

    return self.entity_cache.get(qid)



  def number_of_cached_entities(self) -> int:

    return len(self.entity_cache)


  # Label Resolution
  # use
  def resolve_labels(self, qids: Sequence[str], language: str = "en",
                      use_cache: bool = True) -> Dict[str, Optional[str]]:

    if not qids:
      return {}

    qids = list(dict.fromkeys(qids))

    # logger.log("debug","Total qids in resolve_labels",1,len(qids))

    result = {}

    missing = []

    cache = self.resolved_label_cache.setdefault(language, {})

    if use_cache:

      for qid in qids:

        if qid in cache:

          result[qid] = cache[qid]
          self.stats["cache_hits"] += 1

        else:

          missing.append(qid)

    else:

      missing = qids

    if missing:
        # logger.log("debug","Total missing in resolve_labels",1,len(missing))

        entities = self.fetch_entities(missing, languages=[language],
                                        props=["labels"],
                                        use_cache=use_cache)

        for qid, entity in entities.items():

          label = None

          labels = entity.get("labels",{})

          if language in labels:

            label = labels[language]["value"]

          cache[qid] = label

          result[qid] = label

          self.stats["labels_resolved"] += 1

    return result


  def resolve_label(self,qid: str, language: str = "en") -> Optional[str]:
      # Resolve one label.

      labels = self.resolve_labels([qid], language=language)

      return labels.get(qid)



  def resolve_multilingual_labels(self, qids: Sequence[str],
                                  languages: Sequence[str]) -> Dict[str, Dict[str, Optional[str]]]:
    """
    Resolve labels in multiple languages.

    Returns

    {

        "Q30": {

            "en":"United States",

            "es":"Estados Unidos"

        }

    }
    """

    output = {qid: {} for qid in qids}

    for language in languages:

        labels = self.resolve_labels(qids, language=language)

        for qid in qids:

            output[qid][language] = labels.get(qid)

    return output



  def preload_labels(self, qids: Sequence[str], language: str = "en"):
    """
    Download labels into cache.
    """

    self.resolve_labels(qids, language=language)


  def has_label(self, qid: str, language: str = "en") -> bool:

      return (qid in self.resolved_label_cache.get(language,{}))



  def get_cached_label(self, qid: str, language: str = "en") -> Optional[str]:

      return self.resolved_label_cache.get(language, {}).get(qid)



  def number_of_cached_labels(self, language: Optional[str] = None) -> int:

    if language is None:

      return sum(len(cache) for cache in self.resolved_label_cache.values())

    return len(self.resolved_label_cache.get(language,{}))



  def clear_label_cache(self, language: Optional[str] = None):

    if language is None:

      self.resolved_label_cache.clear()

    else:

      self.resolved_label_cache.pop(language, None)


  def close(self):

    self.session.close()


  def __enter__(self):

    return self


  def __exit__(self, exc_type, exc_val, exc_tb):

    self.close()


  def __repr__(self):

    return (
        f"WikidataClient("
        f"cached_entities={len(self.entity_cache)}, "
        f"languages={len(self.resolved_label_cache)})"
    )