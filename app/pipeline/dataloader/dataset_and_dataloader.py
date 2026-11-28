import os
import sqlite3 as sql
import numpy as np
import json
import logs
from typing import List, Optional
from prettytable import PrettyTable
from app.entity_memory import EntityMemory
from app.config.config import get_settings


logger = logs.Logs()
settings = get_settings()

class EntityDatabase():
  def __init__(self, db_path: str = os.path.join(settings.PERSIST_ROOT, "Entity.db")):
    self.con = sql.connect(db_path,check_same_thread=False)
    print(f"------------- Database {db_path[:-3]} created successfully! -------------")
    self.con.execute("PRAGMA foreign_keys = ON")
    self.cur = self.con.cursor()

  @staticmethod
  def _entity_to_json(entity: EntityMemory) -> str:
    """
    Convert the COMPLETE EntityMemory object into JSON.
    """
    return json.dump(entity.to_dict(), ensure_ascii = False)

  @staticmethod
  def _valid_col_checker(col_name):

    valid_columns = {
      "qid",
      "entity_type",
      "description",
      "en_lang",
      "es_lang",
      "aliases",
      "entity_json"
  }
    for column in col_name:
      if column not in valid_columns: raise ValueError \
        (f'Invalid column: "{column}"! Enter the correct column name.')

  def create_table(self):

    self.cur.execute("""
    CREATE TABLE IF NOT EXISTS entity(
    qid TEXT PRIMARY KEY,
    entity_type TEXT,
    en_lang TEXT,
    es_lang TEXT,
    description TEXT,
    aliases TEXT,
    entity_json TEXT
    )""")

    self.cur.execute("""
    CREATE TABLE IF NOT EXISTS entity_alias(
    qid TEXT NOT NULL,
    language TEXT NOT NULL,
    alias TEXT NOT NULL,

    FOREIGN KEY(qid)
    REFERENCES entity(qid)
    ON DELETE CASCADE
    )""")

    self.cur.execute("""
    CREATE INDEX IF NOT EXISTS idx_entity_en_lang
    ON entity(en_lang)
    """)

    self.cur.execute("""
    CREATE INDEX IF NOT EXISTS idx_entity_es_lang
    ON entity(es_lang)
    """)

    self.cur.execute("""
    CREATE INDEX IF NOT EXISTS idx_entity_alias
    ON entity_alias(alias)
    """)

    self.cur.execute("""
    CREATE INDEX IF NOT EXISTS idx_entity_alias_qid
    ON entity_alias(qid)
    """)

    self.con.commit()

  @staticmethod
  def _entity_to_row(entity: EntityMemory):
    # print(entity)

    qid = entity.metadata.qid

    entity_types = json.dumps(entity.metadata.entity_types, ensure_ascii=False)

    en_lang = entity.lexical.labels.get("en")

    es_lang = entity.lexical.labels.get("es")

    description = entity.lexical.descriptions.get("en")

    aliases = json.dumps(entity.lexical.aliases, ensure_ascii=False)

    entity_json = entity.to_dict()

    entity_json = json.dumps(entity.to_dict(), ensure_ascii=False)

    return(qid, entity_types, en_lang, es_lang, description, aliases, entity_json)


  # inserting entity
  def insert_entity(self, entity: EntityMemory):

    row = self._entity_to_row(entity)
    print(row)

    self.cur.execute("""
    INSERT OR REPLACE INTO entity(
    qid,
    entity_type,
    en_lang,
    es_lang,
    description,
    aliases,
    entity_json) VALUES (?,?,?,?,?,?,?)""", row)

    self.con.commit()
    # self.cur.execute("""
    # DELETE FROM entity_alias
    # WHERE qid = ? """,entity.metadata.qid)

    alias_rows = []

    for languages,aliases in entity.lexical.aliases.items():

      for alias in aliases:

        if alias:
          alias_rows.append((entity.metadata.qid, languages, alias))
    logger.log("DEBUG","ALIAS:",1,alias_rows)
    # print("ALIAS_ROW "alias_rows)
    if alias_rows:

      self.cur.executemany("""
      INSERT INTO entity_alias (
      qid,
      language,
      alias)

      VALUES(?,?,?)""",alias_rows)



  # inserting entities
  def insert_entities(self, entities: List[EntityMemory], batch_size: int = 1000):

    if not entities:
      logger.log('warning','Entites not available!')
      return

    for start in range(0,len(entities),batch_size):

      batch = entities[start : start + batch_size]
      # logger.log("info","batches formed successfully..")
      rows = [self._entity_to_row(entity) for entity in batch]
      # logger.log("info","rows extracted..")
      self.cur.executemany("""
      INSERT OR REPLACE INTO entity (
      qid,
      entity_type,
      en_lang,
      es_lang,
      description,
      aliases,
      entity_json)

      VALUES (?,?,?,?,?,?,?)""", rows)

      # logger.log("info","row executed..")
      aliases = []
      qids = [entity.metadata.qid for entity in batch]
      placeholders = ",".join("?" for _ in qids)

      # self.cur.execute(f"DELETE FROM entity_alias WHERE qid IN ({placeholders})",qids)

      for entity in batch:

        qid = entity.metadata.qid

        for language, entity_aliases in entity.lexical.aliases.items():

          for alias in entity_aliases:

            if alias:
              aliases.append((qid, language, alias))

        if aliases:

          self.cur.executemany("INSERT INTO entity_alias (qid, language, alias) VALUES (?, ?, ?)",
                               aliases)

        self.con.commit()

  # extract complete raw entity
  def get_entity_raw(self, qid: str) -> Optional[EntityMemory]:

    self.cur.execute("SELECT entity_json FROM entity WHERE qid = ?", qid)
    row = self.cur.fetchone()

    if row is None:
      logger.log('warning', f'Row {qid} is empty!')
      return None

    return EntityMemory().from_dict(row[0])

  # check if entity is present or not
  def check_entity_qid(self, qid_list: List[str]):

    placeholder = ", ".join("?"*len(qid_list))

    self.cur.execute(f"SELECT qid FROM entity WHERE qid IN ({placeholder})",qid_list)

    existing_qids = {row[0] for row in self.cur.fetchall()}

    result = np.array([qid in existing_qids for qid in qid_list],dtype=np.int8)
    return result

  # search by label
  def search_by_label(self,labels: str):

    entity_result = {}

      # placeholders = ",".join("?"*len(labels))

    query = f"""
    SELECT entity_json FROM entity
    WHERE lower(en_lang) = LOWER(?)
    """

      # value = [label.lower()]
    for label in labels:
      self.cur.execute(query, (label,))

      entity_result[label] = self.cur.fetchall()

    return entity_result

  def target_label_extractor(self, qid: str, lang: str = "en"):
    valid_languages = {"en", "es"}

    if lang not in valid_languages:
      raise ValueError(
          f"Unsupported language '{lang}'. "
          f"Supported languages: {sorted(valid_languages)}"
      )

    self.cur.execute(f"SELECT {lang}_lang FROM entity WHERE qid = ?",(qid,))

    row = self.cur.fetchone()

    if row is None:
      return None

    return row[0]

  def update_entity(self, qid, **inp_col):

    columns = []
    values = []

    if not inp_col:
        raise ValueError("Input column is absent.")

    for key, value in inp_col.items():
        EntityDatabase._valid_col_checker([key])

        if key == "aliases":
            value = json.dumps(value)

        columns.append(f"{key} = ?")
        values.append(value)

    values.append(qid)

    self.cur.execute(f"UPDATE entity SET {', '.join(columns)} WHERE qid = ?",values)
    self.con.commit()


  def delete_entity(self, qid: str):

    self.cur.execute("""
    DELETE FROM entity
    WHERE qid = ?""", qid)

  def delete_table(self):

    self.cur.execute("""
    DROP TABLE entity
    """)

    self.con.commit()

  def view_table(self):

    self.cur.execute("""
    SELECT qid,
    entity_type,
    en_lang,
    es_lang,
    description,
    aliases,
    entity_json
    FROM entity
    """)

    table = PrettyTable()
    table.field_names = [description[0] for description in self.cur.description]

    for row in self.cur.fetchall():
      table.add_row(row)

    print(table)

  def count(self) -> int:

    self.cur.execute("""
    SELECT COUNT(*) FROM entity""")

    return self.cur.fetchone[0]

  def close_db(self):

    self.con.commit()
    self.con.close()
