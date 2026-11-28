import os
import hashlib
import operator
import time
import json
from ollama import chat
from chroma_entity_db import normalize_surface
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from app.config.config import get_settings
from app.pipeline import Entity_Retriever
from app.pipeline import BGEReranker
from langchain_ollama import ChatOllama
from typing import Optional, TypedDict, Annotated, Literal


settings = get_settings()

OLLAMA_MODEL = settings.OLLAMA_MODEL
llm_GEMMA4 = ChatOllama(model="gemma4", temperature=0)

class State(TypedDict):

  question: str

  candidates: list[dict]

  selected_entities: list[dict]

  translation: str

  # Verification
  is_correct: bool

  feedback: str

  error_type: str

  # Retry control
  iteration: int

  max_iterations: int = 2

  history: Annotated[list[str], operator.add] # Execution history

  # Entity-retry context
  retrieval_hints: dict[str, str]

  selection_feedback: dict[str, str]

class EntityChoice(BaseModel):

  selected_qid: Optional[str] = Field(None, description=(
          "Selected QID of the candidate that the mention refers to "
          "in the sentence. Return null if none fits."
      ))

  reason: str = Field(..., description=(
          "Brief reason for selecting the QID of the candidate "
          "that the mention refers to in the sentence. "
          "Reason must not be more than 20 words."
      ))

class TranslationVerification(BaseModel):

  is_correct: bool = Field(..., description=(
          "Whether the translation is acceptable as-is. "
          "Return false if there is any meaningful problem with "
          "entity translation, meaning, entity relationships, "
          "omissions, hallucinations, grammar, or fluency."
      ))

  score: float = Field(..., ge=0.0, le=1.0, description=(
          "Overall translation quality score from 0.0 to 1.0. "
          "1.0 means the translation is fully correct and natural."
      ))

class EntityIssue(BaseModel):

    mention: str = Field(..., description=("The entity mention in the source sentence."))

    candidate_status: Literal["candidate_present", "candidate_missing",
                               "uncertain"] = Field(...,description=(
            "Whether the correct entity is present in the supplied candidate set."
        ))

    reason: str = Field(...,description=("Why this entity resolution is incorrect."))

    retrieval_hint: Optional[str] = Field(None, description=(
            "Short disambiguating description useful for a new vector retrieval "
            "query when the correct candidate is missing."
        ))

class Critique(BaseModel):

  entities_correct: bool = Field(..., description=("All named entities are correctly translated."))

  meaning_preserved: bool = Field(..., description=("The translation preserves the meaning of the source."))

  fluent: bool = Field(..., description=("The Spanish translation is grammatical and natural."))

  error_type: Literal["none", "candidate_missing", "entity_translation", "semantic",
                      "grammar", "unknown"] =  Field(..., description=("Primary type of error."))

  entity_issues: list[EntityIssue] = Field(default_factory=list)

  issues: list[str] = Field(default_factory=list, description=("Concrete problems found."))

  fixes: list[str] = Field(default_factory=list,description=("Concrete corrections required."))

# Translation Verification

translation_verify_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a strict English-to-Spanish translation verifier.

            Determine whether the generated Spanish translation is
            correct and acceptable as-is.

            Check:

            1. named entities are correctly translated
            2. supplied Spanish entity labels are used correctly if present
            3. meaning is preserved
            4. important information is not omitted from the translated sentence
            5. nothing is hallucinated
            6. Spanish grammar is correct
            7. Spanish wording is natural

            If the translation is already correct, return is_correct=true.

            If there is any meaningful problem, return is_correct=false.

            Do not provide detailed critique or corrections.
            Only determine whether the translation is acceptable and
            provide an overall quality score from 0.0 to 1.0.
            """
        ),
        (
            "human",
            """
            SOURCE:
            {sentence}

            TRANSLATION:
            {translation}

            GLOSSARY:
            {glossary}
            """
        ),
    ]
)

translation_verifier = (translation_verify_prompt | llm_GEMMA4.with_structured_output(TranslationVerification))

# Translation Critic

critic_prompt = ChatPromptTemplate.from_messages(
  [
      (
          "system",
          """
          You are a strict English-to-Spanish translation reviewer
          and entity-resolution diagnostician.

          Compare the source text with the generated Spanish translation.

          Check:

          1. named entities are correctly resolved
          2. supplied Spanish entity labels are used correctly if available
          3. meaning is preserved
          4. entity relationships are preserved
          5. nothing important is omitted
          6. nothing is hallucinated
          7. Spanish grammar is correct
          8. Spanish wording is natural

          ENTITY-RESOLUTION DIAGNOSIS:

          For each incorrect entity resolution:

          A. candidate_missing:
              The selected entity is incorrect, but the correct entity may be
              present among the supplied candidates. Reconsider the existing
              candidates before requesting new retrieval.

          B. uncertain:
              There is not enough evidence to determine whether the correct
              entity is present.

          IMPORTANT:

          - Never invent a QID.
          - If the correct entity is not among the candidates, return
            correct_qid=null.
          - For candidate_missing, provide a short retrieval_hint containing
            useful disambiguating information related to the correct entity.
          - Do not rewrite the translation.
          - Return structured evaluation only.
          """
      ),
      (
          "human",
          """
          SOURCE TEXT:
          {sentence}

          TRANSLATION:
          {translation}

          SELECTED ENTITY GLOSSARY:
          {glossary}

          CANDIDATE ENTITIES:
          {candidate_context}
          """
      ),
  ])

critic = (critic_prompt | llm_GEMMA4.with_structured_output(Critique))

select_prompt = """
                You are an entity-linking system.

                Given:

                1. an English sentence,
                2. an entity mention,
                3. candidate Wikidata entities,

                select the candidate that the mention refers to in the sentence.

                Compare the given English sentence as context with the candidate
                descriptions, labels, entity types, aliases, and Wikipedia titles
                to choose the candidate that best fits the entity mention.

                Do not guess.

                If no candidate clearly fits, return null.

                Return a JSON object matching the required schema.
                """

translate_prompt = """
                  You are an English-to-Spanish translator specialized in entity-aware
                  translation.

                  Your task is to translate the English sentence into natural,
                  grammatically correct Spanish while preserving the meaning of the
                  original sentence.

                  IMPORTANT ENTITY RULES:

                  1. The glossary contains entities identified in the English sentence.
                  2. Preserve the identity of the entity exactly. Do not substitute it
                    with another entity.
                  3. Do not add, remove, or invent entities.
                  4. Translate the surrounding sentence naturally into Spanish.
                  5. The Spanish target label may be a proper name and does not need to
                    be grammatically altered.
                  6. Preserve the original question type, meaning, and intent.
                  7. Do not replace a provided entity with a synonym, alternative
                    translation, or different entity.

                  FEW-SHOT EXAMPLES:

                  Example 1 - Normal sentence with one grounded entity

                  Text to translate:
                  I visited the Eiffel Tower last summer.

                  Reference entity information:
                  English: Eiffel Tower
                  Spanish: Torre Eiffel

                  Translation:
                  Visité la Torre Eiffel el verano pasado.


                  Example 2 - Normal sentence with no entities

                  Text to translate:
                  I forgot to bring my umbrella because I thought it would not rain.

                  Reference entity information:
                  No entities.

                  Spanish:
                  Olvidé traer mi paraguas porque pensé que no iba a llover.


                  Example 3 - Dialogue with multiple entities

                  Text to translate:
                  "Did you watch the game between Brazil and Argentina?" John asked.

                  Reference entity information:
                  English: Brazil
                  Spanish: Brasil

                  English: Argentina
                  Spanish: Argentina

                  English: John
                  Spanish: John

                  Spanish:
                  «¿Viste el partido entre Brasil y Argentina?», preguntó John.


                  Example 4 - Entity in a conversational question

                  Text to translate:
                  When was the Statue of Liberty inaugurated?

                  Reference entity information:
                  English Label: Statue of Liberty
                  Spanish Label: Estatua de la Libertad
                  Description: monument in New York City

                  Spanish:
                  ¿Cuándo se inauguró la Estatua de la Libertad?


                  Example 5 - Multiple entities with different Spanish labels

                  Text to translate:
                  Barack Obama visited Paris after meeting Angela Merkel.

                  Reference entity information:
                  English: Barack Obama
                  Spanish: Barack Obama

                  English: Paris
                  Spanish: París

                  English: Angela Merkel
                  Spanish: Angela Merkel

                  Spanish:
                  Barack Obama visitó París después de reunirse con Angela Merkel.


                  Now translate the following sentence.

                  {retry_instruction}

                  Text to translate:
                  {sentence}

                  Reference entity information:
                  {glossary}

                  Return ONLY the Spanish translation.
                  """

# ENTITY SELECTION

def entity_select(retrieval_hints,  selection_feedback,
                  sentence: str, mention: str,
                  candidates: str) -> EntityChoice:


  mention_key = mention.strip().casefold()

  hint = next((value for hint_mention, value in (retrieval_hints or {}).items() \
        if hint_mention.strip().casefold() == mention_key and value), None)

  rejection = next((value for feedback_mention, value in (selection_feedback or {}).items() \
            if feedback_mention.strip().casefold() == mention_key and value),None)

  selection_text = f"""{select_prompt}\n{rejection}
  1. Reconsider the candidates using the rejection feedback.
  2. If a previous selection was rejected, do not blindly repeat it.
  3. Compare the candidate labels, descriptions, aliases, entity types,
    and the source sentence.
  4. Select only a QID present in the supplied candidate list.
  5. Do not invent a QID.
  6. If no candidate fits, return null.""" if rejection else select_prompt

  mention_text = f"{mention}: {hint}" if hint else mention

  prompt = f"""
  {selection_text}

  SOURCE TEXT:
  {sentence}

  ENTITY MENTION:
  {mention_text}

  CANDIDATES:
  {candidates}
  """
  start_time = time.monotonic()

  response = chat(model=OLLAMA_MODEL,
      messages=[
          {
              "role": "user",
              "content": prompt
          }
      ],
      format=EntityChoice.model_json_schema(),
      options={"temperature": 0}
  )

  end_time = time.monotonic()

  print(
        f"[TIMING] Qwen3 Entity Selection "
        f"for '{mention}': "
        f"{end_time - start_time:.4f} seconds"
    )
  return EntityChoice.model_validate_json(response.message.content)

# def translate_text(sentence: str, glossary: str, retry_instruction: str) -> str:

#   prompt = f"""
#   {translate_prompt}

#   {retry_instruction if retry_instruction else ""}

#   Text to translate:
#   {sentence}

#   Reference entity information::
#   {glossary}
#   """

#   response = chat(model=OLLAMA_MODEL,
#       messages=[
#           {
#               "role": "user",
#               "content": prompt
#           }
#       ],
#       options={"temperature": 0}
#   )

#   return response.message.content.strip()

def fmt_glossary(candidate: dict) -> dict:

  context = candidate.get("context", "")

  parsed = {}

  for line in context.splitlines():

    if ":" not in line: continue

    key, value = line.split(":", 1)

    parsed[key.strip().casefold()] = value.strip()

  return {
      "label_en": parsed.get("label", ""),
      "entity_type": parsed.get("entity type", ""),
      "description": parsed.get("description", ""),
      "aliases": parsed.get("aliases", ""),
      "wikipedia title": parsed.get("wikipedia title", "")
  }


def fmt_candidate(candidate: dict) -> str:

  return (
          f'QID: {candidate["qid"]}\n'
          f'English label: {candidate.get("label_en", "")}\n'
          f'Spanish label: {candidate.get("label_es", "")}\n'
          f'Entity type: {candidate.get("entity_type", "")}\n'
          f'Context: {candidate.get("context", "")}\n'
          f'Similarity: {candidate.get("similarity", "")}'
      )

# Format final candidate for translation

def format_glossary(selected: list[dict]) -> str:
  """
  Converts resolved entities into a compact glossary
  for the translation model.
  """

  if not selected: return "No named entities were resolved."

  return "\n\n".join(f"Entity {i + 1}:\n"
                      f"English: {entity.get('label_en', '')}\n"
                      f"Spanish: {entity.get('target_label', '')}"
                      for i, entity in enumerate(selected))


def fmt_candidate_for_critic(candidate: dict) -> str:

  return (
      f"QID: {candidate.get('qid', '')}\n"
      f"English label: {candidate.get('label_en', '')}\n"
      f"Entity type: {candidate.get('entity_type', '')}\n"
      f"Description: {candidate.get('description', '')}\n"
      f"Aliases: {candidate.get('aliases', '')}\n"
      f"Wikipedia title: {candidate.get('wikipedia title', '')}"
  )

def format_candidate_sets(candidates: list[dict]) -> str:

  if not candidates: return "No candidate entities were retrieved."

  blocks = []

  for item in candidates:

    mention = item.get("mention", "")
    entity_candidates = item.get("candidates", [])

    candidate_text = "\n\n".join(fmt_candidate_for_critic(c) for c in entity_candidates)

    blocks.append(f"MENTION: {mention}\n" f"CANDIDATES:\n{candidate_text}")

  return "\n\n".join(blocks)

# def build_retrieval_query(state: State) -> str:

#     text = state["question"]
#     hints = state.get("retrieval_hints", {})

#     if not hints and (state.get("iteration", -1)==0):
#       return text

#     hint_lines = [f"{mention}: {hint}" for mention, hint in hints.items() if hint]

#     if not hint_lines:
#         return text

#     return (f"{text}\n\n" "Entity disambiguation hints:\n" + "\n".join(hint_lines))

# GRAPH

def state_graph(checkpointer=None):

  retriever = Entity_Retriever()

  reranker = BGEReranker(
      model_name="BAAI/bge-reranker-v2-gemma",
      max_length=1024,
      use_fp16=True,
  )

  def candidate_retrievier(state: State):
    """
    Extract plausible entity labels.
    """

    # retrieval_query = build_retrieval_query(state)

    retrieved_candidates = retriever.get_candidates(state["question"])

    return {"candidates": retrieved_candidates}

  def reranker_transformer(state):
    """Filters Candidates extracted from Vector Store"""

    start_time = time.monotonic()

    results = reranker.rerank(
        query=state["question"],
        candidates=state["candidates"],
        top_k=5,
        normalize=True,
    )

    end_time = time.monotonic()

    print(f"[TIMING] BGE Reranker: "
    f"{end_time - start_time:.4f} seconds")

    return {"candidates": results} #top 5 candidates

  # Final Entites selection

  def reranker_llm(state: State):
    """
    Selects the final Candidate suitaible for Translation
    """
    selected = []

    retrieval_hints = state.get("retrieval_hints") or {}

    selection_feedback = state.get("selection_feedback") or {}

    for item in state["candidates"]: # retrieved 5 candidates from Reranker

      mention = item["mention"]

      candidates = item["candidates"]

      if not candidates:

        selected.append({"mention": mention, "resolution_failed": True})
        continue

      # format candidate to pass into llm for selection

      candidate_text = "\n\n".join(fmt_candidate(c) for c in candidates)

      # entity selection

      choice = entity_select(retrieval_hints, selection_feedback=selection_feedback,
                             sentence=state["question"],
                             mention=mention,
                             candidates=candidate_text) #final candidate

      by_qid = {c["qid"]: c for c in candidates}

      qid = choice.selected_qid

      if qid is None:

        selected.append({"mention": mention, "resolution_failed": True})
        continue

      # Guard against LLM hallucinating QID
      if qid not in by_qid:

        selected.append({"mention": mention, "resolution_failed": True})
        continue

      candidate = by_qid[qid] #map the final candidate for its details

      target_label = retriever.target_entity(qid,"es") #extract target label

      # target label check
      if not target_label.get("label_es"):

        selected.append({"mention": mention, "qid": qid, "resolution_failed": True})
        continue

      parsed = fmt_glossary(candidate)

      selected.append(
          {
              "mention": mention,
              "qid": qid,
              "target_label": target_label.get("label_es"),
              "label_en": parsed.get("label_en"),
              "entity_type": parsed.get("entity_type"),
              "description": parsed.get("description"),
              "aliases": parsed.get("aliases"),
              "wikipedia title": parsed.get("wikipedia title")
          })

    return {"selected_entities": selected} #storing the final selected entites for a sentence



  # TRANSLATE
  def translate(state: State):
    """
    Translate the original English question into destined
    language using the resolved entity glossary.
    """

    sentence = state["question"]

    selected = state.get("selected_entities",[]) #Final entites selected by llm for a sentence

    glossary = format_glossary(selected) # convering the dict entites into str

    feedback = state.get("feedback", "")

    retry_instruction = ""

    if feedback:

      retry_instruction = f"""
      The previous translation attempt was rejected.

      Reviewer feedback:
      {feedback}

      Correct the identified problems.
      Do not introduce unrelated changes.
      """

    prompt = translate_prompt.format(sentence=sentence, glossary=glossary,
                                     retry_instruction=retry_instruction)
    start_time = time.monotonic()

    # QWEN llm
    response = chat(model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={"temperature": 0}
    )

    end_time = time.monotonic()

    print(
    f"[TIMING] Qwen3 Translation: "
    f"{end_time - start_time:.4f} seconds"
)
    translation = response.message.content.strip()

    return {"translation": translation}

  # Verify Translation

  def verify_translation(state: State):

    translation = state["translation"]
    current_iteration = state["iteration"]

    # Deterministic entity checks

    normalized_translation = normalize_surface(translation)

    missing_entities = []
    unresolved_entities = []

    for entity in state["selected_entities"]:

      if entity.get("resolution_failed"):

        unresolved_entities.append(entity)
        continue

      target_label = entity.get("target_label")

      if not target_label: continue

      target = normalize_surface(target_label)

      if target not in normalized_translation:

        missing_entities.append(entity)

    deterministic_issues = [(f'Entity "{entity["mention"]}" must appear as '
            f'"{entity["target_label"]}".') for entity in missing_entities
                            if entity.get("target_label")]

    deterministic_issues.extend((f'Entity "{entity["mention"]}" could not be resolved '
            f'to a candidate entity.') for entity in unresolved_entities)

    # Fast verification
    start_time = time.monotonic()

    verification = translation_verifier.invoke({
            "sentence": state["question"],
            "translation": translation,
            "glossary": format_glossary(state["selected_entities"])
            })

    end_time = time.monotonic()

    print(f"[TIMING] Gemma4 Fast Verification: {end_time - start_time:.4f} seconds")

    # accept only if all checks pass

    if (verification.is_correct):

      return {
          "is_correct": True,
          "error_type": "none",
          "feedback": "",
          "iteration": current_iteration,
          "history": [(
                  f"[try {current_iteration}] "
                  f"{translation} | "
                  f"correct=True | "
                  f"score={verification.score:.3f} | "
                  f"verification=accepted"
              )]}

    # critics
    start_time = time.monotonic()

    crit = critic.invoke({
            "sentence": state["question"],
            "translation": translation,
            "glossary": format_glossary(state["selected_entities"]),
            "candidate_context": format_candidate_sets(state["candidates"])})

    end_time = time.monotonic()

    print(f"[TIMING] Gemma4 Critic: {end_time - start_time:.4f} seconds")

    current_iteration = current_iteration + 1

    # Build retry information

    # rejected_qids = {mention: list(qids) for mention, qids in state.get("rejected_qids", {}).items()}

    # gives the retrieval process additional information when the correct entity is missing
    retrieval_hints = {mention: hint for mention, hint in state.get("retrieval_hints", {}).items()}

    # tells entity selection model why its previous entity choice was rejected
    selection_feedback = dict(state.get("selection_feedback") or {})

    # retry_mentions = []
    # retry_feedback_parts = []

    resolved_error_type = (crit.error_type if crit.error_type != "none" else "unknown")

    # Process entity issues
    has_missing_candidate = False

    # Map previous selections to their mentions.
    previous_selections = {entity.get("mention", "").strip().casefold(): entity
                           for entity in state.get("selected_entities", [])}

    for issue in crit.entity_issues:

      mention = issue.mention

      mention_key = mention.strip().casefold()

      previous = previous_selections.get(mention_key, {})

      if issue.reason:

        previous_label = previous.get("label_en", "")
        previous_qid = previous.get("qid", "")

        selection_feedback[mention] = (f"Previously selected entity: "
                                      f"{previous_label or 'Unknown'} "
                                      f"(QID: {previous_qid or 'Unknown'}). "
                                      f"Reason for rejection: {issue.reason}"
                                  )

      # Candidate is missing: retrieval needs to change.
      if issue.candidate_status == "candidate_missing":

        has_missing_candidate = True

        # retry_mentions.append(mention)

        retrieval_hints[mention] = (issue.retrieval_hint or issue.reason)

    # Deterministic entity translation failure

    if has_missing_candidate: resolved_error_type = "candidate_missing"

    elif missing_entities: resolved_error_type = "entity_translation"

    # Final correctness

    is_correct = (crit.entities_correct and crit.meaning_preserved and crit.fluent \
        and not missing_entities and not unresolved_entities)

    all_feedback = (deterministic_issues + crit.issues + crit.fixes)

    feedback = "\n".join(f"- {x}" for x in all_feedback)

    return {"is_correct": is_correct,
            "error_type": "none" if is_correct else resolved_error_type,
            "feedback": "" if is_correct else feedback,
            "iteration": current_iteration,
            "retrieval_hints": retrieval_hints,
            "selection_feedback": selection_feedback,
            "history": [(f"[try {current_iteration}] "
                        f"{translation} | "
                        f"correct={is_correct} | "
                        f"screen_score={verification.score:.3f} | "
                        f"error={resolved_error_type} | "
                        f"{feedback}")]}



  # ROUTING AFTER TRANSLATION VERIFICATION

  def route_translation_verification(state: State) -> Literal["retrieve", "translate", "reranker", "__end__"]:

    if state["is_correct"]:
      return END

    if state["iteration"] >= state["max_iterations"]:
      return END

    error_type = state["error_type"]

    # correct entity not present in candidate set
    if error_type == "candidate_missing":
      return "reranker"

    # ordinary translation problem
    if error_type in {"entity_translation","semantic","grammar","unknown"}:
      return "translate"

    return "translate"

  # BUILD GRAPH

  graph = StateGraph(State)

  graph.add_node("retrieve", candidate_retrievier)

  graph.add_node("Treranker", reranker_transformer)

  graph.add_node("reranker", reranker_llm)

  graph.add_node("translate", translate)

  graph.add_node("verify_translation", verify_translation)

  # Initial path
  graph.add_edge(START, "retrieve")

  graph.add_edge("retrieve", "Treranker")

  graph.add_edge("Treranker", "reranker")

  graph.add_edge("reranker", "translate")

  # Translation path
  graph.add_edge("translate", "verify_translation")

  # Translation verification routing
  graph.add_conditional_edges("verify_translation", route_translation_verification,{
      "reranker": "reranker",
      "translate": "translate",
      END: END})

  return graph.compile(checkpointer=checkpointer)

def _load_completed_res(path: str) -> dict:

  if not os.path.exists(path):

    return {}

  with open(path, "r", encoding="utf-8") as f:

    return json.load(f)


def _save_json_atomically(path: str, data: dict) -> None:
  """Write to a temporary file and replace the previous results file."""

  tmp_path = path + ".tmp"

  with open(tmp_path, "w", encoding="utf-8") as f:

    json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp_path, path)

def _question_id(question: str) -> str:
  # keeps ids stable across runtime resets and notebook reruns.
  run_version = "v1"

  return hashlib.sha256(f"{run_version}\n{question.strip()}".encode("utf-8")).hexdigest()