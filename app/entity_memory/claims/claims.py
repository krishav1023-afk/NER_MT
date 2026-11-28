# claims.py
"""
Utilities for extracting and resolving Wikidata claims.

Task:
1. Extract useful claims from Wikidata entities.
2. Resolve claim QIDs into human-readable labels.
3. Convert raw claims into structured Claim objects.

This module never communicates with Wikidata directly.
It always uses WikidataClient.
"""

from __future__ import annotations
import logs
from typing import Dict, List, Optional, Sequence, Set
from app.config.config import get_settings 
from app.entity_memory import Claim, ClaimValue
from app.entity_memory import WikidataClient


settings = get_settings()
logger = logs.Logs()

class ClaimExtractor():
  """
  Extracts and resolves Wikidata claims.

  Example

  > extractor = ClaimExtractor(client)

  > claims = extractor.extract(entity)

  > resolved = extractor.resolve(claims)
  """

  def __init__(self, client: WikidataClient):

    self.client = client


  # Internal utilities

  # use
  @staticmethod

  def _get_claims(entity: dict) -> Dict:
    """
    Return raw claims dictionary.
    Returns:

    {
        "P31":[...],
        "P17":[...]
    }"""

    return entity.get("claims", {})


  # use
  @staticmethod
  def _is_supported_property(property_id: str) -> bool:
    """
    Ignore properties that are not useful for retrieval.
    """

    return property_id in settings.IMPORTANT_PROPERTIES


  # use
  @staticmethod
  def _is_entity_claim(claim: dict) -> bool:
    """
    True if claim points to another Wikidata entity(mainsnak).

    datatype = wikibase-item
    """
    mainsnak = claim.get("mainsnak", {})
    # logger.log("info","This claim points to another Wikidata entity",1,claim)

    return (mainsnak.get("datatype") == "wikibase-item")


  # use
  @staticmethod
  def _extract_qid(claim: dict) -> Optional[str]:
    """
    Extract target QID.
    Example:
    P31 ->Q5
    """
    try:
      # logger.log("debug","claim_prop",1,claim["mainsnak"]["datavalue"]["value"]["id"])
      return (claim["mainsnak"]["datavalue"]["value"]["id"])

    except Exception:

      return None



  @staticmethod

  def _extract_string(claim: dict) -> Optional[str]:
    """
    Extract string-valued claims.
    Example:
    ISBN
    Official website
    etc.
    """

    try:

      return (claim["mainsnak"]["datavalue"]["value"])

    except Exception:

      return None


  # Public API

  # use
  def collect_claim_qids(self, entity: dict) -> Set[str]:
    """
    Collect every referenced QID.
    Returns:

    {Q5, Q30, Q33999}
    """

    qids: Set[str] = set()
    claims = self._get_claims(entity) # returns pid
    # logger.log("debug","Total claims:",1,claims)
    for pid, claim_list in claims.items():
      # logger.log("debug","PID:",1,pid)
      if not self._is_supported_property(pid):
        continue

      for claim in claim_list:

        if not self._is_entity_claim(claim):
          continue

        qid = self._extract_qid(claim)

        if qid:

          qids.add(qid)
    # logger.log("info","Exiting collect_claim_qids with",1, len(qids))
    return qids

  #use

  def collect_claim_qids_batch(self, entities: Sequence[dict]) -> Set[str]:
    """
    Collect QIDs from many entities.
    Returns one unique set.
    """

    output: Set[str] = set()

    for entity in entities.items():
      # logger.log("debug","entity",1,entity[1])
      output.update(self.collect_claim_qids(entity[1]))

    # logger.log("info","Exiting collect_claim_qids_batch",1, len(output))

    return output


  # Claim Resolution
  #use

  def resolve_claim_labels(self,entities: Sequence[dict],language: str = "en") -> Dict[str, str]:
    """
    Resolve every unique claim QID appearing in a list
    of entities.
    Returns:
    {
        "Q5": "human",
        "Q30": "United States",
        "Q33999": "actor"
    }
    """
    claim_qids = self.collect_claim_qids_batch(entities) # returns set of qids for all entity

    if not claim_qids:
      return {}
    # logger.log("info","Passing claim_qids to resolve_labels",1,len(claim_qids))
    return self.client.resolve_labels(sorted(claim_qids), language=language) # returns dict of qid and their readables

  #use

  def build_claims(self, entity: dict, resolved_labels: Dict[str, str]) -> Dict[str, Claim]:
    """
    Convert raw Wikidata claims into structured
    Claim objects.

    Parameters
    entity: Raw Wikidata entity.

    resolved_labels: Mapping from QID -> label.

    Returns: Dict[str, Claim]
    """

    output: Dict[str, Claim] = {}
    claims = self._get_claims(entity)

    for property_id, claim_list in claims.items():

      if not self._is_supported_property(property_id):
        continue

      values = []

      for claim in claim_list:

        mainsnak = claim.get("mainsnak",{})
        datatype = mainsnak.get("datatype")

        # Wikibase Item

        if datatype == "wikibase-item":

          qid = self._extract_qid(claim)

          if qid is None:
              continue

          values.append(ClaimValue(qid=qid, label=resolved_labels.get(qid,qid)))

        # String


        elif datatype == "string":

          text = self._extract_string(claim)

          if text is None:
              continue

          values.append(ClaimValue(qid=None,label=text))

        if not values:
            continue

        output[property_id] = Claim(property_id=property_id,
                                    property_label=settings.IMPORTANT_PROPERTIES[property_id],
                                    values=values)

    return output

  # use

  def build_claims_batch(self, entities: Sequence[dict], language: str = "en") -> Dict[str, Dict[str, Claim]]:
    """
    Build Claim objects for multiple entities.
    Returns
    {
        "Q30": {...}, "Q42": {...}
    }
    """

    resolved = self.resolve_claim_labels(entities, language=language) # return human readable qids
    output = {}
    # logger.log("debug","RESOLVED_LABELS: ",1,len(resolved))

    for entity in entities:

        qid = entity.get("id")

        if qid is None:
            continue

        output[qid] = self.build_claims(entity, resolved)

    return output


  # Knowledge Construction
  # use

  def build_structured_description(self, claims: Dict[str, Claim], separator: str = " | ") -> str:
    """
    Build a deterministic textual description from claims.
    Example:
    Instance Of: Human |
    Occupation: Actor |
    Country: United States
    """

    parts = []

    for claim in claims.values():

        if not claim.values:
            continue

        values = ", ".join(value.label for value in claim.values if value.label)

        if not values:
            continue

        property_name = (claim.property_label.replace("_", " ").title())

        parts.append(f"{property_name}: {values}")

    return separator.join(parts)

  # use

  def build_structured_claim_dict(self, claims: Dict[str, Claim]) -> Dict[str, List[str]]:
    """
    Convert Claim objects into a simplified dictionary.
    Returns:
    {
        "Instance Of": [ "Human"],
        "Country": ["United States", "America"]
    }
    """

    output = {}

    for claim in claims.values():

      values = []

      for value in claim.values:

        if value.label:

            values.append(value.label)

      if values:

        output[claim.property_label] = values

    return output

  #use

  def build_embedding_text(self, claims: Dict[str, Claim]) -> str:
    """
    Convert claims into embedding-friendly text.
    Example:
    Instance Of:
    Human

    Country:
    United States

    Occupation:
    Actor
    """

    sections = []

    for claim in claims.values():

      if not claim.values:
        continue

      property_name = (claim.property_label.replace("_", " ").title())

      values = "\n".join(value.label for value in claim.values if value.label)

      if values:

        sections.append(f"{property_name}:\n{values}")

    return "\n\n".join(sections)

  # use

  def extract_entity_types(self, claims: Dict[str, Claim]) -> List[str]:
    """
    Extract entity types from P31 and P279.
    Returns:
    [
        "Human",
        "Writer"
    ]
    """

    entity_types = []

    for pid in ("P31", "P279"):

      if pid not in claims:
        continue

      for value in claims[pid].values:

        if value.label:

          entity_types.append(value.label)

    # Remove duplicates while preserving order

    entity_types = list(dict.fromkeys(entity_types))

    return entity_types



  def has_claim(self, claims: Dict[str, Claim], property_id: str) -> bool:

    return property_id in claims



  def get_claim(self, claims: Dict[str, Claim], property_id: str) -> Optional[Claim]:

    return claims.get(property_id)



  def get_claim_values(self, claims: Dict[str, Claim], property_id: str) -> List[str]:

    if property_id not in claims:

      return []

    return [value.label for value in claims[property_id].values if value.label]



  def statistics(self, claims: Dict[str, Claim]) -> Dict[str, int]:
    """
    Claim statistics.
    """
    num_properties = len(claims)
    num_values = sum(len(claim.values) for claim in claims.values())

    return {"properties": num_properties, "values": num_values}


  # High-Level Processing API


  def process_entity(self, entity: dict, language: str = "en") -> Dict:
    """
    Process a single Wikidata entity.
    Returns:
    {
        "claims": Dict[str, Claim],
        "claim_dict": Dict[str, List[str]],
        "description": str,
        "embedding_text": str,
        "entity_types": List[str]
    }
    """

    # Resolve labels only for this entity
    claim_qids = self.collect_claim_qids(entity)

    resolved_labels = self.client.resolve_labels(sorted(claim_qids),language=language)

    claims = self.build_claims(entity, resolved_labels)

    return {
      "claims": claims,

      "claim_dict": self.build_structured_claim_dict(claims),

      "description": self.build_structured_description(claims),

      "embedding_text": self.build_embedding_text(claims),

      "entity_types": self.extract_entity_types(claims),
    }

  # use

  def process_entities(self, entities: Dict[str, dict], language: str = "en") -> Dict[str, Dict]:
    """
    Process multiple entities efficiently.

    Only ONE batch label resolution
    is performed for all entities.
    """
    logger.log("info","Inside process_entities!",1)

    resolved = self.resolve_claim_labels(entities, language=language) # set of entites returned from claim's qids

    output = {}

    # logger.log("info","Proceeding with resovel claims!",1)
    for entity in entities.items():

      qid = entity[1].get("id")

      if qid is None:
        continue

      claims = self.build_claims(entity[1], resolved)

      output[qid] = {

        "claims": claims,

        "claim_dict":
          self.build_structured_claim_dict(claims),

        "description":
          self.build_structured_description(claims),

        "embedding_text":
          self.build_embedding_text(claims),

        "entity_types":
          self.extract_entity_types(claims),
      }

    return output



  def update_entity_memory(self, memory, processed_claims: Dict):
    """
    Populate an EntityMemory object with
    processed claim information.

    Parameters
    ----------
    memory:
        EntityMemory instance.

    processed_claims:
        Output of process_entity().
    """

    memory.claims = processed_claims["claims"]

    # Update entity types only if missing
    if not memory.metadata.entity_types:

      memory.metadata.entity_types = (processed_claims["entity_types"])

    # Recover English description only
    # if it is currently missing.
    if not memory.lexical.descriptions.get("en"):

      description = processed_claims["description"]

      if description:

        memory.lexical.descriptions["en"] = description

        memory.recovery.descriptions["en"] = "claims"

    return memory


  def validate_claims(self, claims: Dict[str, Claim]) -> bool:
    """
    Check whether extracted claims
    contain useful information.
    """

    if not claims:
      return False

    for claim in claims.values():

      if claim.values:
        return True

    return False



  def number_of_claims(self, claims: Dict[str, Claim]) -> int:

    return sum(len(claim.values) for claim in claims.values())



  def available_properties(self, claims: Dict[str, Claim],) -> List[str]:

    return list(claims.keys())


  def __repr__(self):

      return (
          f"{self.__class__.__name__}"
          f"(supported_properties="
          f"{len(settings.IMPORTANT_PROPERTIES)})"
      )


