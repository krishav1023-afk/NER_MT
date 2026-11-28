
# recovery.py
"""
Recover missing lexical information from Wikidata entities.
This module never performs HTTP requests.
It only operates on already-downloaded entities.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Iterable
from app.config.config import get_settings
# SOURCE_LANGUAGE,TARGET_LANGUAGE
from app.entity_memory import Metadata, EntityMemory, LexicalMemory
from app.entity_memory import WikidataClient
from app.entity_memory import ClaimExtractor
from app.entity_memory import RecoveryRecord
import logs
logger = logs.Logs()

settings = get_settings()
class RecoveryEngine():
  """
  Responsible for recovering missing fields.
  Recovery order is deterministic.

  Source Label:
    English label > English Wikipedia title > English alias > Any available label

  Target Label:
    Target language label > Target Wikipedia title > Target alias > Copy source label

  Description:
    Wikidata description > Structured claims

  Aliases:
    Wikidata aliases > Wikipedia titles
  """

  def __init__(self, client_requester: WikidataClient,
                claim_extractor: ClaimExtractor,
                source_language: str = settings.SOURCE_LANGUAGE,
                target_language: str = settings.TARGET_LANGUAGE):

    self.client_requester = client_requester

    self.claim_extractor = claim_extractor

    self.source_language = source_language

    self.target_language = target_language

  #use
  @staticmethod
  def _build_record(was_missing: bool, recovered: bool, strategy: str):


    return RecoveryRecord(was_missing = was_missing,
                          recovered = recovered,
                          strategy = strategy)


  # Internal utilities

  #use
  @staticmethod
  def _get_label(entity: dict, language: str) -> Optional[str]:
    """
    Return one label.
    Returns:
    "United States"
    """

    labels = entity.get("labels",{})

    if language in labels:

      return labels[language]["value"]

    return None


  #use
  @staticmethod
  def _get_description(entity: dict, language: str) -> Optional[str]:

      descriptions = entity.get("descriptions",{})

      if language in descriptions:

        return descriptions[language]["value"]

      return None


  #use
  @staticmethod
  def _get_aliases(entity: dict, language: str) -> List[str]:

    aliases = entity.get("aliases",{})

    if language not in aliases:

      return []

    return [alias["value"] for alias in aliases[language] if "value" in alias]


  # use
  @staticmethod
  def _get_wikipedia_title(entity: dict, language: str) -> Optional[str]:

    sitelinks = entity.get("sitelinks",{})

    wiki = f"{language}wiki"

    if wiki not in sitelinks:

      return None

    return sitelinks[wiki]["title"]


  @staticmethod
  def _available_languages(entity: dict) -> List[str]:

    return list(entity.get("labels",{}).keys())


  #use
  @staticmethod
  def _first_available_label(entity: dict) -> Optional[str]:

    labels = entity.get("labels",{})

    if not labels:

      return None

    first = next(iter(labels.values()))

    return first["value"]


  @staticmethod
  # def _remove_duplicate_aliases(aliases: Sequence[str]) -> List[str]:

  #   return list(dict.fromkeys(alias.strip()for alias in aliases if alias))

  # Validation
  #use
  @staticmethod
  def has_source_label(memory: EntityMemory, language: str = settings.SOURCE_LANGUAGE) -> bool:

    return (language in memory.lexical.labels)

  # use
  @staticmethod
  def has_target_label(memory: EntityMemory, language: str = settings.TARGET_LANGUAGE) -> bool:

    return (language in memory.lexical.labels)

  # use
  @staticmethod
  def has_description(memory: EntityMemory, language: str) -> bool:

      return (language in memory.lexical.descriptions)

  # use
  @staticmethod
  def has_aliases(memory: EntityMemory, language: str) -> bool:

    aliases = memory.lexical.aliases.get(language,[])

    return len(aliases) > 0



  # Source Label Recovery
  #use

  def recover_source_label(self, entity: dict) -> tuple[Optional[str], str]:
    """
    Recovery order
    English Label > English Wikipedia > English Alias > Any Label > Missing
    """
    #1  English label
    label = self._get_label(entity, self.source_language)

    if label:
      return label, "wikidata_label"

    #2 English Wikipedia
    title = self._get_wikipedia_title(entity, self.source_language)

    if title:
      return title, "wikipedia"

    #3 English Alias
    aliases = self._get_aliases(entity, self.source_language)

    if aliases:
      return aliases[0], "alias"

    #4 Any available label
    label = self._first_available_label(entity)

    if label:
      return label, "other_language"

    return None, "missing"

  # Target Label Recovery
  # use

  def recover_target_label(self, entity: dict, source_label: Optional[str]) -> tuple[Optional[str], str]:
    """
    Recovery order

    Target Label > Target Wikipedia > Target Alias > Copy Source Label
    """

    # 1. Native label
    label = self._get_label(entity, self.target_language)

    if label:
      return label, "wikidata_label"

    # 2. Wikipedia
    title = self._get_wikipedia_title(entity, self.target_language)

    if title:
      return title, "wikipedia"

    # 3. Alias
    aliases = self._get_aliases(entity, self.target_language)

    if aliases:
      return aliases[0], "alias"

    # 4. Copy source
    if source_label:
      return source_label, "copied_source"

    return None, "missing"


  # Description Recovery


  def recover_description(self, entity: dict, processed_claims: Dict,
                          language: str = settings.SOURCE_LANGUAGE) -> tuple[Optional[str], str]:
    """
    Recovery order

    Wikidata Description > Claim Description > Missing
    """

    description = self._get_description(entity, language)

    if description:
      return description, "wikidata"

    description = processed_claims.get("description")

    if description:
      return description, "claims"

    return None, "missing"


  # Alias Recovery


  def recover_aliases(self, entity: dict, language: str = settings.SOURCE_LANGUAGE) -> tuple[List[str], str]:
    """
    Recovery order

    Wikidata Alias > Wikipedia Title > Empty
    """

    aliases = self._get_aliases(entity, language)

    if aliases:

      aliases = self._remove_duplicate_aliases(aliases)

      return aliases, "wikidata"

    title = self._get_wikipedia_title(entity, language)

    if title:

      return [title], "wikipedia"

    return [], "missing"


  # EntityMemory Update
  # use

  def update_entity_memory(self, memory: EntityMemory, entity: dict,
                            processed_claims: Dict) -> EntityMemory:
    """
    Recover all missing lexical information and
    populate the EntityMemory object.

    Parameters
    memory:
        EntityMemory instance.

    entity:
        Raw Wikidata entity.

    processed_claims:
        Output of ClaimExtractor.process_entity()

    Returns:
    Updated EntityMemory
    """

    # Source Label


    if self.has_source_label(memory, self.source_language):

      memory.recovery.labels[self.source_language] = self._build_record(
          was_missing=False,
          recovered=False,
          strategy="wikidata"
      )

    else:

      label, source = self.recover_source_label(entity)

      if label:

        memory.lexical.labels[self.source_language] = label
        memory.recovery.labels[self.source_language] = self._build_record(
            was_missing=True,
            recovered=True,
            strategy=source
        )

      else:

        memory.recovery.labels[self.source_language] = self._build_record(
            was_missing=True,
            recovered=False,
            strategy="missing"
        )


    # Target Label

    if self.has_target_label(memory, self.target_language):

      memory.recovery.labels[self.target_language] = self._build_record(
          was_missing=False,
          recovered=False,
          strategy="wikidata"
      )

    else:

      source_label = memory.lexical.labels.get(self.source_language)
      label, source = self.recover_target_label(entity, source_label)

      if label:

        memory.lexical.labels[self.target_language] = label
        memory.recovery.labels[self.target_language] = self._build_record(
            was_missing=True,
            recovered=True,
            strategy=source
            )

      else:

        memory.recovery.labels[self.target_language] = self._build_record(
            was_missing=True,
            recovered=False,
            strategy="missing"
        )



    # Description


    if self.has_description(memory, self.source_language):

      memory.recovery.descriptions[self.source_language] = self._build_record(
          was_missing=False,
          recovered=False,
          strategy="wikidata"
      )

    else:

      description, source = self.recover_description(entity, processed_claims,
                                                      self.source_language)

      if description:

        memory.lexical.descriptions[self.source_language] = description
        memory.recovery.descriptions[self.source_language] = self._build_record(
            was_missing=True,
            recovered=True,
            strategy=source
            )
      else:

        memory.recovery.descriptions[self.source_language] = self._build_record(
            was_missing=True,
            recovered=False,
            strategy="missing"
        )



    # Aliases


    if self.has_aliases(memory,self.source_language):

      memory.recovery.aliases[self.source_language] = self._build_record(
          was_missing=False,
          recovered=False,
          strategy="wikidata"
      )

    else:

      aliases, source = self.recover_aliases(entity, self.source_language)

      if aliases:

        memory.lexical.aliases[self.source_language] = aliases

        memory.recovery.aliases[self.source_language] = self._build_record(
            was_missing=True,
            recovered=True,
            strategy=source
            )
      else:

        memory.recovery.aliases[self.source_language] = self._build_record(
            was_missing=True,
            recovered=False,
            strategy="missing"
        )


    # Claims


    if not memory.claims:

      memory.claims = processed_claims["claims"]

      memory.recovery.claims = self._build_record(
          was_missing=True,
          recovered=True,
          strategy="wikidata",
      )

    else:

      memory.recovery.claims = self._build_record(
          was_missing=False,
          recovered=False,
          strategy="wikidata",
      )


    # Entity Types


    if not memory.metadata.entity_types:

      memory.metadata.entity_types.extend(processed_claims["entity_types"])
      memory.metadata.entity_types = list(dict.fromkeys(memory.metadata.entity_types))

    return memory


  # Batch Update
  # use

  def update_entity_memories(self, memories: Dict[str, EntityMemory],
                              entities: Sequence[dict],
                              processed: Dict[str, Dict]) -> Dict[str, EntityMemory]:
    """
    Update multiple EntityMemory objects.
    """
    for qid, entity in entities.items():

      if qid not in memories:
        continue

      if qid not in processed:
        continue

      memories[qid] = self.update_entity_memory(memories[qid], entity, processed[qid])

    return memories


  # High-Level Recovery API


  def recover_entity(self,memory: EntityMemory,entity: dict,
      language: str = settings.SOURCE_LANGUAGE) -> EntityMemory:
    """
    Recover a single EntityMemory.
    Parameters
    ----------
    memory:
        Existing EntityMemory object.

    entity:
        Raw Wikidata entity JSON.

    language:
        Language used for claim processing.

    Returns
    -------
    Updated EntityMemory.
    """

    processed = self.claim_extractor.process_entity(entity, language=language)

    return self.update_entity_memory(memory, entity, processed)



  def recover_entities(self, memories: Dict[str, EntityMemory],
                        entities: Sequence[dict],
                        language: str = settings.SOURCE_LANGUAGE,
                        ) -> Dict[str, EntityMemory]:
    """
    Recover multiple EntityMemory objects.

    Claims are processed only once
    for the entire batch.
    """

    processed = self.claim_extractor.process_entities(entities, language=language)

    return self.update_entity_memories(
        memories,
        entities,
        processed,
    )


  # Validation


  @staticmethod

  def validate_entity_memory(memory: EntityMemory) -> bool:
    """
    Validate that the recovered EntityMemory
    contains the minimum information required
    for retrieval.
    """

    if not memory.metadata.qid:
      return False

    if not memory.lexical.labels:
      return False

    return True



  def validate_entity_memories(self, memories: Dict[str, EntityMemory]) -> Dict[str, bool]:
    """
    Validate an entire collection of entities.
    """

    results = {}

    for qid, memory in memories.items():

      results[qid] = self.validate_entity_memory(memory)

    return results


  # Summary

  @staticmethod

  def summary(memories: Sequence[EntityMemory]) -> Dict[str, int]:
    """
    Produce a summary of the completed
    knowledge base.
    """

    summary = {

        "entities": len(memories),

        "labels": 0,

        "descriptions": 0,

        "aliases": 0,

        "claims": 0,

        "typed_entities": 0,
    }

    for memory in memories:

      if memory.lexical.labels:
          summary["labels"] += 1

      if memory.lexical.descriptions:
          summary["descriptions"] += 1

      if memory.lexical.aliases:
          summary["aliases"] += 1

      if memory.claims:
          summary["claims"] += 1

      if memory.metadata.entity_types:
          summary["typed_entities"] += 1

    return summary


  # Export Helpers


  @staticmethod

  def to_dict(memory: EntityMemory) -> Dict:
    """
    Convert EntityMemory to dictionary.
    """

    return memory.to_dict()


  @staticmethod

  def to_dict_batch(memories: Sequence[EntityMemory]) -> List[Dict]:
    """
    Convert many EntityMemory objects
    into dictionaries.
    """

    return [memory.to_dict() for memory in memories]


  # API
  # use

  def create_entity_memory(self, entity: dict) -> EntityMemory:
    """
    Convert one raw Wikidata API entity into an EntityMemory object.
    """
    # logger.log("info","Inside create_entity_memory fn.",1)

    qid = entity.get('id')

    # print('debug', f'QID: {qid}')
    if not qid:
      raise ValueError("Wikidata entity is missing 'id'")


    # Metadata info

    metadata = Metadata(qid=qid, entity_types=[], wikipedia_id=None, popularity=None,
                        statement_count=None, sitelink_count=None, language_count=None,)
    # logger.log("debug","METADATA",1,metadata)

    # Lexical info

    labels = {}
    descriptions = {}
    aliases = {}
    wikipedia_titles = {}

    for lang, value in entity.get("labels", {}).items():

      if isinstance(value, dict): text = value.get("value")

      else: text = value

      if text: labels[lang] = text

    # logger.log("debug","LABLE: ",1,labels)

    for lang, value in entity.get("descriptions", {}).items():

      if isinstance(value, dict): text = value.get("value")

      else: text = value

      if text: descriptions[lang] = text

    # logger.log("debug","DESCRIPTIONS: ",1,descriptions)

    for lang, values in entity.get("aliases", {}).items():

      aliases[lang] = []

      for value in values:

        if isinstance(value, dict): text = value.get("value")

        else: text = value

        if text: aliases[lang].append(text)

    # logger.log("debug","ALIASES: ",1,aliases)

    # Wikidata API normally stores wikipedia pages under sitelinks.
    for site, value in entity.get("sitelinks", {}).items():

        # Example: enwiki -> English Wikipedia
      if site.endswith("wiki"):

        language = site[:-4]

        if isinstance(value, dict): title = value.get("title")

        else: title = value

        if title: wikipedia_titles[language] = title

    # logger.log("debug","WIKITITLES: ",1,wikipedia_titles)

    lexical = LexicalMemory(labels=labels, descriptions=descriptions,
                            aliases=aliases, wikipedia_titles=wikipedia_titles,)

    # logger.log("debug","LEXICALS: ",1,lexical)

    # Claims

    # claims = {}

    # for property_id, statements in entity.get("claims", {}).items():

    #   if not statements:
    #       continue

    #   claim_values = []

    #   for statement in statements:

    #     mainsnak = statement.get("mainsnak", {})

    #     if mainsnak.get("snaktype") != "value": continue

    #     datavalue = mainsnak.get("datavalue")

    #     if not datavalue: continue

    #     value = datavalue.get("value")

    #     qid_value = None
    #     label = ""

    #     # Wikibase item value
    #     if isinstance(value, dict):

    #       qid_value = value.get("id")

    #       # We donot have the target label here it will normally be resolved later by ClaimExtractor / RecoveryEngine.
    #       label = qid_value or ""

    #     # Normal string/external id/URL etc.

    #     elif isinstance(value, str): label = value

    #     # Numbers
    #     elif isinstance(value, (int, float)): label = str(value)

    #     # Other Wikidata values
    #     elif value is not None: label = str(value)

    #     # Don't create an empty ClaimValue
    #     if qid_value is not None or label:

    #       claim_values.append(ClaimValue(qid=qid_value,label=label))

    #   if claim_values:

    #     # We don't have the human readable property label in the raw entity itself.
    #     # ClaimExtractor can resolve this later.
    #     property_label = property_id

    #     claims[property_id] = Claim(property_id=property_id,
    #                                 property_label=property_label,
    #                                 values=claim_values)

    # # Recovery metadata
    # recovery = RecoveryMetadata()

    # Final EntityMemory
    memory = EntityMemory(metadata=metadata, lexical=lexical)
                          # , claims=claims,
                          # recovery=recovery,)

    return memory
  # use

  def build_from_entities(self, entities: Dict[str, dict], validate: bool = True) -> Dict[str, EntityMemory]:
    """
    builds a Knowledge Base from already
    downloaded Wikidata entities.
    """

    # logger.log("info", "Inside build_from_entities")

    if not entities:
      return {}

    # create an EntityMemory for every entity

    memories = {}

    for qid, entity in entities.items():

      memory = self.create_entity_memory(entity) # returns unpolished EntityMemory

      memories[qid] = memory

      # logger.log("debug","ENT MEMORY:",1,memory)

    # process claims for the entire batch

    processed = self.claim_extractor.process_entities(entities,language=settings.SOURCE_LANGUAGE)

    # logger.log("debug","ClaimExtractor:",1,processed)

    # recover/update all EntityMemory objects

    memories = self.update_entity_memories(memories,entities,processed)

    # if validate:
    #   memories = self.validate_entity_memories(memories)

    logger.log("info","Inside build_from_entities",0,memories)
    # print(memories["Q65"].lexical.labels)
    return memories
  # use

  def build(self, labels:Iterable[str], validate: bool = False) -> Dict[str, EntityMemory]:
    """
    Build a complete knowledge base.

    Parameters
    labels:
        Iterable of Wikidata labels.

    validate:
        Remove invalid EntityMemory objects.

    Returns
    Dict[str, EntityMemory]
    """
    # print("QID ",qids)
    qids = self.client_requester.search_by_labels(labels)

    if not qids:
      return {}
    # print(len(qids))

    # if not isinstance(qids, str): #we donot want to pass qid as a string

    entites = self.client_requester.fetch_entities(qids) #returns qids and their related info

    logger.log("debug","build",0,type(entites))
    # print("Type: ",type(entites))
    # print("Length: ",len(entites))
    # print(list(memories.items())[:3])

    entites = self.build_from_entities(entities = entites, validate = False)

    # if validate:

    #     entites = self.validate_memories(entites)

    return entites



  def build_single(self, qid: str, validate: bool = True) -> EntityMemory | None:
    """
    Build one EntityMemory.
    """
    kb = self.build([qid], validate=validate)

    return kb.get(qid)



  # def build_statistics(self, qids: Sequence[str]) -> Dict[str, int]:
  #   """
  #   Build a KB and immediately return
  #   summary statistics.
  #   """

  #   memories = self.build(qids)

  #   return self.statistics(memories)



  @staticmethod

  def to_list(memories: Dict[str, EntityMemory]) -> List[EntityMemory]:
    """
    Convert dictionary to list.
    """

    return list(memories.values())



  @staticmethod

  def to_dict(memories: Dict[str, EntityMemory]) -> Dict[str, dict]:
    """
    Serialize EntityMemory objects.
    """

    return {qid: memory.to_dict() for qid, memory in memories.items()}



  @staticmethod

  def qids(memories: Dict[str, EntityMemory]) -> List[str]:
    """
    Return every QID.
    """

    return list(memories.keys())

  # Recovery Statistics


  @staticmethod

  # def recovery_statistics(memories: Sequence[EntityMemory]) -> Dict[str, int]:
  #   """
  #   Compute recovery statistics.
  #   """

  #   stats = {

  #       "entities": len(memories),

  #       "source_labels": 0,

  #       "target_labels": 0,

  #       "descriptions": 0,

  #       "aliases": 0,
  #   }

  #   for memory in memories:

  #     record_sc = memory.recovery.labels.get(self.source_language)

  #     if record_sc and record_sc.recovered:

  #         stats["source_labels"] += 1

  #     record_tg = memory.recovery.labels.get(self.target_language)
  #     if record_tg and record_tg.recovered:

  #         stats["target_labels"] += 1

  #     record_des = memory.recovery.descriptions.get(self.source_language)
  #     if record_des and record_des.recovered:

  #         stats["descriptions"] += 1

  #     record_alias = memory.recovery.aliases.get(self.source_language)
  #     if record_alias and record_alias.recovered:

  #         stats["aliases"] += 1

  #   return stats

  def __repr__(self):

    return (
        f"RecoveryEngine("
        f"source={self.source_language}, "
        f"target={self.target_language})"
        )
 