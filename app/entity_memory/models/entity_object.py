

# Metadata
from __future__ import annotations
from typing import Dict, List
import json
from typing import Dict, List, Optional, Sequence, Set
from dataclasses import dataclass, field, asdict
@dataclass(slots=True)

class Metadata():
  """
  Metadata describing the entity itself.
  """
  # __slots__ = ('qid','entity_types','wikipedia_id','popularity',
  #              'statement_count','sitelink_count','language_count')
  qid: str
  entity_types: List[str] = field(default_factory=list)
  wikipedia_id: Optional[str] = None
  popularity: Optional[int] = None
  statement_count: Optional[int] = None
  sitelink_count: Optional[int] = None
  language_count: Optional[int] = None


# Recovery Information

@dataclass(slots=True)
class RecoveryRecord():
    """
    Stores recovery information for one field.
    """
    # __slots__ = ('was_missing','recovered','strategy')
    was_missing: bool
    recovered: bool
    strategy: str


@dataclass(slots=True)
class RecoveryMetadata():
  """
  Stores how every field was obtained.
  """
  # __slots__ = ('labels','descriptions','aliases','claims')
  labels: Dict[str, RecoveryRecord] = field(default_factory=dict)
  descriptions: Dict[str, RecoveryRecord] = field(default_factory=dict)
  aliases: Dict[str, RecoveryRecord] = field(default_factory=dict)
  claims: RecoveryRecord = field(default_factory=lambda: RecoveryRecord(
      was_missing=False,
      recovered=True,
      strategy="wikidata"))


# Claim

@dataclass(slots=True)
class ClaimValue():
  """
  One resolved claim value.
  """
  # __slots__ = ('qid','label')
  qid: Optional[str]
  label: str


@dataclass(slots=True)
class Claim():
  """
  One Wikidata property.
  """
  # __slots__ = ('property_id','property_label','values')
  property_id: str
  property_label: str
  values: List[ClaimValue] = field(default_factory=list)


# Lexical Information


@dataclass(slots=True)
class LexicalMemory():
  """
  Language-dependent information.
  """
  # __slots__ = ('labels','descriptions','aliases','wikipedia_titles')
  labels: Dict[str, str] = field(default_factory=dict)
  descriptions: Dict[str, str] = field(default_factory=dict)
  aliases: Dict[str, List[str]] = field(default_factory=dict)
  wikipedia_titles: Dict[str, str] = field(default_factory=dict)



# Complete Entity


@dataclass(slots=True)
class EntityMemory:

  # __slots__ = ('metadata','lexical','claims','recovery')
  metadata: Metadata
  lexical: LexicalMemory
  claims: Dict[str, Claim] = field(default_factory=dict)
  recovery: RecoveryMetadata = field(default_factory=RecoveryMetadata)

  def to_dict(self):

    return asdict(self)


  @classmethod
  def from_dict(cls, data):

    if isinstance(data, str):
      data = json.loads(data)

    metadata = Metadata(**data["metadata"])

    lexical = LexicalMemory(**data["lexical"])

    claims = {}

    for pid, claim_data in data.get("claims", {}).items():

      values = [
          ClaimValue(qid=value.get("qid"),label=value.get("label", ""))
          for value in claim_data.get("values", [])
          ]

      claims[pid] = Claim(property_id=claim_data["property_id"],
                          property_label=claim_data["property_label"],
                          values=values
                          )

    # Recovery information
    recovery_data = data.get("recovery", {})

    # labels: Dict[str, RecoveryRecord]
    labels = {}

    for language, record in recovery_data.get("labels", {}).items():

      labels[language] = RecoveryRecord(
                            was_missing=record.get("was_missing", False),
                            recovered=record.get("recovered", False),
                            strategy=record.get("strategy", "")
                          )

    # descriptions: Dict[str, RecoveryRecord]
    descriptions = {}

    for language, record in recovery_data.get("descriptions", {}).items():

      descriptions[language] = RecoveryRecord(
                            was_missing=record.get("was_missing", False),
                            recovered=record.get("recovered", False),
                            strategy=record.get("strategy", "")
                          )

    # aliases: Dict[str, RecoveryRecord]
    aliases = {}

    for language, record in recovery_data.get("aliases", {}).items():

      aliases[language] = RecoveryRecord(
                          was_missing=record.get("was_missing", False),
                          recovered=record.get("recovered", False),
                          strategy=record.get("strategy", "")
                        )

    # claims: RecoveryRecord
    claim_record_data = recovery_data.get("claims")

    if claim_record_data is not None:

        claim_record = RecoveryRecord(
                  was_missing=claim_record_data.get("was_missing", False),
                  recovered=claim_record_data.get("recovered", False),
                  strategy=claim_record_data.get("strategy", "")
                )

    else:

      claim_record = RecoveryRecord(was_missing=False,recovered=True,strategy="wikidata")

    recovery = RecoveryMetadata(labels=labels,descriptions=descriptions,
                                aliases=aliases,claims=claim_record)

    return cls(metadata=metadata,lexical=lexical,claims=claims,recovery=recovery)


  def source_label(self, language="en"):

    return self.lexical.labels.get(language)


  def target_label(self, language="es"):

    return self.lexical.labels.get(language)


  def aliases(self, language="en"):

    return self.lexical.aliases.get(language, [])


  def description(self, language="en"):

    return self.lexical.descriptions.get(language)


  def validate(self):

    if not self.metadata.qid:

      return False

    if len(self.lexical.labels) == 0:

      return False

    return True

  def __repr__(self):

    label = self.source_label() or "Unknown"

    return (
        f"EntityMemory("
        f"{self.metadata.qid}, "
        f"{label})"
    )
