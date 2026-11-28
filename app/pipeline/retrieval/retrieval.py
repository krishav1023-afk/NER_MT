import logs
import time
import numpy as np
from flair.data import Sentence
from chroma_entity_db import EntityChromaStore
from flair.models import SequenceTagger
from app.config.config import get_settings 
from app.entity_memory import WikidataClient, ClaimExtractor, RecoveryEngine, EntityMemory
from app.pipeline import EntityDatabase


logger = logs.Logs()
settings = get_settings()

class Entity_Retriever():
  def __init__(self):

    # self.config = config

    self.client = WikidataClient(50,30,5)
    # ff = client.search_by_labels(labels)
    self.claim = ClaimExtractor(self.client)

    self.Res = RecoveryEngine(self.client, self.claim)

    self.dbs = EntityDatabase()
    self.dbs.create_table()

    self.tagger = SequenceTagger.load("flair/ner-english-ontonotes-large")

    self.vstore = EntityChromaStore()

  def get_candidates(self,input):

    sen_labels = []
    # sentence = Sentence("Has there ever been a Christian U.S. senator?")
    if not input:
      raise ValueError("Expected a textual sentence as input")

    sentence = Sentence(input)

    self.tagger.predict(sentence)

    for span in sentence.get_spans("ner"):

        if span.text.isdigit():
          continue

        label = span.get_label("ner")

        if label.value == 'DATE':
           continue

        sen_labels.append(span.text)

        print(
            f"Entity: {span.text} | "
            f"Type: {label.value} | "
            f"Score: {label.score:.4f}"
        )
    # return qids of the labels and their dopelganger labels

    labels = self.client.search_by_labels(sen_labels)

    EM = self.Res.build(labels,False)



    List_EM_values = list(EM.values())
    List_EM_keys = list(EM.keys())

    # checking for available qids in db
    qid_flags = self.dbs.check_entity_qid(List_EM_keys) # returns an arr consisting of 1/0 eg: [0,1,0,1]
    count = int(np.sum(qid_flags))

    # CASE 1: If every labels from Wiki are present inside the DB
    if len(List_EM_keys) == count:
      print("All the labels are present inside Database")

    else:

      # CASE 2: If every labels from Wiki aren't present inside the DB
      if count == 0:

        self.dbs.insert_entities(List_EM_values,2)

        # print(self.dbs.view_table())

      # CASE 3: If few labels from Wiki are present inside the DB
      elif count < len(List_EM_keys):

        indices = np.where(qid_flags == 0)[0] # finding indices in arr where value is 0

        self.dbs.insert_entities([List_EM_values[idx] for idx in indices],2)


      else:
        raise ValueError("EM Indices out of bound")

    candid_labels = self.dbs.search_by_label(sen_labels) # returns {entity_label: [(entity_json),(..)]}

    logger.log("debug","candid_labels",1,candid_labels)

    entities = {
        entity_label : [EntityMemory.from_dict(ent_label[0])
        for ent_label in items]
        for entity_label, items in candid_labels.items()
                } # returns {entity_label:[EntityMemory object1, EntityMemory object2,.. ],}

    logger.log("debug","Entities",1,entities)
    logger.log("debug","Entities ITEMS",1,entities.items())

    self.vstore.upsert_entities([entity for entites in entities.values() for entity in entites])

  # def extract(self, input):
    start = time.monotonic()
    candidate_mentions = [self.vstore.search_candidates(mention = mention,
                                                         sentence = input,
                                                         candidate_qids = candidate_qids,
                                                         k = 20)
                          for mention, candidate_qids in entities.items()]
    end = time.monotonic()
    # print(f"Time elasped in Candidates retrieval: {end-start} sec")
    print(
        f"[TIMING] Retriever: "
        f"{end - start:.4f} seconds"
    )
    return candidate_mentions

  def target_entity(self,qid,language):

    return {"qid":qid,
            "label_es": self.dbs.target_label_extractor(qid, language)}
