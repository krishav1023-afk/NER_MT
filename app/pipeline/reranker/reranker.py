import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import logs

logger = logs.Logs()

class BGEReranker():
  """
  Second-stage cross-encoder reranker using:

      BAAI/bge-reranker-v2-gemma

  The model is a causal LM reranker.

  For each (query, passage) pair, the model predicts
  relevance through the logit of the "Yes" token.

  Pipeline:

      query + candidate passage
              v
      BGE Gemma
              v
      "Yes" token logit
              v
      reranker score
              v
      candidates sorted by score
  """

  def __init__(self, model_name: str = "BAAI/bge-reranker-v2-gemma",
                max_length: int = 1024, query_max_length: int = 256,
                batch_size: int = 8, use_fp16: bool | None = None,
                device: str | None = None):

    print(f"Device: {device} and MPS is {torch.backends.mps.is_available()}")


    if device is None:
      if torch.cuda.is_available():
        device = "cuda"

      elif torch.backends.mps.is_available():
        device = "mps"

      else:
        device = "cpu"

    self.device = torch.device(device)

    supported_fp16_devices = ("cuda", "mps")

    if use_fp16 is None:
      use_fp16 = self.device.type in supported_fp16_devices

    if use_fp16 and self.device.type not in supported_fp16_devices:
      print("Warning: FP16 requested on non-CUDA device. Using FP32.")
      use_fp16 = False

    self.use_fp16 = use_fp16
    self.max_length = max_length
    self.query_max_length = query_max_length
    self.batch_size = batch_size

    print(f"Loading reranker: {model_name}")
    print(f"Device: {self.device}")
    print(f"FP16: {self.use_fp16}")
    print(f"Max length: {self.max_length}")
    print(f"Query max length: {self.query_max_length}")
    print(f"Batch size: {self.batch_size}")

    # load Tokenizer
    self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Some causal LM tokenizers do not define a pad token.
    # Use EOS as padding token when necessary.
    if self.tokenizer.pad_token_id is None:
      if self.tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id.")

      self.tokenizer.pad_token = self.tokenizer.eos_token

    # Model

    torch_dtype = (torch.float16 if self.use_fp16 and self.device.type in supported_fp16_devices else torch.float32)

    self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype,)

    self.model.to(self.device)
    self.model.eval()

    # extract Yes token ID
    yes_tokens = self.tokenizer("Yes", add_special_tokens=False)["input_ids"]

    if not yes_tokens:
      raise ValueError("Could not tokenize 'Yes'.")

    self.yes_loc = yes_tokens[0]

    print(f"'Yes' token ID: {self.yes_loc}")

  # Input construction

  def _get_inputs(self, pairs: list[list[str]], prompt: str | None = None):
    """
    Build BGE Gemma reranker inputs.

    Each pair becomes approximately:

        A: <query>

        B: <candidate>

        <instruction>

    Returns a padded PyTorch batch.
    """

    if not pairs:
      return None

    supported_fp16_devices = ("cuda","mps")
    if prompt is None:
      prompt = (
          """Task: Determine whether the candidate entity is the entity
          referred to by the mention in the sentence.
          Answer with either 'Yes' or 'No'."""
      )

    # Tokenize fixed components

    sep_tokens = self.tokenizer("\n", add_special_tokens=False)["input_ids"]

    prompt_tokens = self.tokenizer(prompt, add_special_tokens=False,)["input_ids"]

    inputs = []

    # Process every query / passage pair

    for query, passage in pairs:

      query_tokens = self.tokenizer(
          f"A: {query}",
          add_special_tokens=False,
          max_length=self.query_max_length,
          truncation=True,
      )["input_ids"]

      passage_tokens = self.tokenizer(
          f"B: {passage}",
          add_special_tokens=False,
          max_length=self.max_length,
          truncation=True,
      )["input_ids"]

      # Construct the pair.
      #
      # Reserve space for:separator prompt
      #
      # The final sequence must not exceed max_length.

      fixed_length = (len(sep_tokens) + len(prompt_tokens))

      available_length = self.max_length - fixed_length

      if available_length <= 0:
          raise ValueError("max_length is too small for the prompt and separator.")

      query_len = min(len(query_tokens),self.query_max_length,)

      remaining_for_passage = available_length - query_len

      # if query is too large
      if remaining_for_passage < 1:
          query_len = min(query_len, max(1, available_length // 2))

          remaining_for_passage = (available_length - query_len) # allcate space for passage

      query_tokens = query_tokens[:query_len]

      passage_tokens = passage_tokens[:max(1, remaining_for_passage)]

      # Construct final input

      input_ids = ([self.tokenizer.bos_token_id] if self.tokenizer.bos_token_id is not None else [])

      input_ids.extend(query_tokens)
      input_ids.extend(sep_tokens)
      input_ids.extend(passage_tokens)
      input_ids.extend(sep_tokens)
      input_ids.extend(prompt_tokens)

      attention_mask = [1] * len(input_ids)

      inputs.append({"input_ids": input_ids, "attention_mask": attention_mask,})

    # Pad batch

    return self.tokenizer.pad(inputs, padding=True,
                              pad_to_multiple_of=8 if self.device.type in supported_fp16_devices else None,
                              return_tensors="pt")

  # Candidate conversion

  @staticmethod
  def _candidate_to_text(query: str, candidate_list: list[dict]) -> list[list[str]]:
    """
    Convert candidates into:

        [[query, candidate_context], ...]
    """

    if not candidate_list:
      logger.log("warning","Empty candidate_list!")
      return []

    pairs = []

    for candidate in candidate_list:

      context = candidate.get("context", "")

      if not context:
          context = candidate.get("description", "")

      pairs.append([query,context,])

    return pairs

  # Score query / passage pairs

  @torch.no_grad()
  def _score_pairs(self, pairs: list[list[str]],batch_size: int | None = None) -> list[float]:
    """
    Score query/passage pairs in batches.

    Returns raw "Yes" logits.

    Higher score = more relevant.
    """

    if not pairs:
      return []

    if batch_size is None:
      batch_size = self.batch_size

    all_scores = []

    # Batch inference

    for start in range(0, len(pairs), batch_size):

      batch_pairs = pairs[start:start + batch_size]

      inputs = self._get_inputs(batch_pairs)

      if inputs is None:
        continue

      # Move tensors to device
      inputs = {key: value.to(self.device) for key, value in inputs.items()}

      # Forward pass
      outputs = self.model(**inputs, return_dict=True)

      # Get "Yes" token logit at final position
      #
      # Shape:
      #   logits:
      #       [batch, sequence_length, vocab_size]
      #
      # We reuire:
      #   logits[:, -1, yes_loc]


      scores = (outputs.logits[:, -1, self.yes_loc].float().cpu().tolist())

      all_scores.extend(scores)

      # Explicitly release references before next batch.
      del outputs
      del inputs
      supported_fp16_devices = ("cuda","mps")
      if self.device.type in supported_fp16_devices: torch.cuda.empty_cache()

    return all_scores

  # Reranking

  def rerank(self,query: str,candidates: list[dict],top_k: int = 5,normalize: bool = False) -> list[dict]:

    if not candidates: return []

    if not query or not query.strip(): raise ValueError("Query cannot be empty.")

    if top_k <= 0: raise ValueError("top_k must be greater than 0.")

    reranked_results = []

    # Process one entity mention at a time

    for mention_result in candidates:

      mention = mention_result.get("mention", "")

      candidate_list = mention_result.get("candidates",[])

      if not candidate_list:

        reranked_results.append(
            {
                "mention": mention,
                "candidates": []
            })

        continue

      # Build reranker query

      mention_query = (f"Entity mention: {mention}\n" f"Sentence: {query}")

      # Convert candidates to query/passage pairs

      pairs = self._candidate_to_text(mention_query, candidate_list)

      # Score candidates

      scores = self._score_pairs(pairs, batch_size=self.batch_size)

      if len(scores) != len(candidate_list):
        raise RuntimeError(
            "Number of reranker scores does not match "
            "number of candidates.")

      # Optional sigmoid transformation

      if normalize:

        scores_tensor = torch.tensor(scores, dtype=torch.float32)

        scores = torch.sigmoid(scores_tensor).tolist()

      # Attach scores

      scored_candidates = []

      for candidate, score in zip(candidate_list,scores):

        scored_candidates.append({**candidate,"rerank_score": float(score)})

      # Sort highest score first

      scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

      # Keep top K

      scored_candidates = scored_candidates[:top_k]

      # Assign reranking ranks

      for rank, candidate in enumerate(scored_candidates, start=1):
        candidate["rerank_rank"] = rank

      reranked_results.append(
          {
              "mention": mention,
              "candidates": scored_candidates,
          }
      )

    return reranked_results