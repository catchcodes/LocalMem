"""
LoComo10 Dataset Test for LocalMem System
Tests retrieval time, token usage, and answer quality
"""

import sys

import argparse
import json
import os
import statistics
import string
import time
import random
import numpy as np
from collections import defaultdict, Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Allow ``python scripts/test_locomo10.py`` from the repository root without
# requiring users to set PYTHONPATH first. Imports below intentionally follow
# the path bootstrap, hence the E402 markers.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sys.stdout.reconfigure(line_buffering=True)

import regex  # noqa: E402

try:
    from nltk.stem import PorterStemmer
except ImportError:  # pragma: no cover - only hit without requirements-eval.txt
    PorterStemmer = None

import config  # noqa: E402
from main import LocalMemSystem  # noqa: E402
from models.memory_entry import Dialogue  # noqa: E402


def set_seed(seed):
    # Torch is only needed for the CUDA RNG used by downstream sampling; keep
    # the import local so the script can at least be imported/inspected in a
    # CPU-only evaluation environment.
    try:
        import torch
    except ImportError:
        np.random.seed(seed)
        random.seed(seed)
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_id_list(raw: Optional[str]) -> Optional[List[int]]:
    """Parse comma-separated id string like '0,3,5' into a list of ints."""
    if not raw:
        return None
    ids = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.append(int(part))
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid id: {part!r}")
    return ids


# ============================================================================
# Data Structures for LoComo10 Dataset
# ============================================================================


@dataclass
class QA:
    question: str
    answer: Optional[str]
    evidence: List[str]
    category: Optional[int] = None
    adversarial_answer: Optional[str] = None

    @property
    def final_answer(self) -> Optional[str]:
        """Get the appropriate answer based on category."""
        if self.category == 5:
            return self.adversarial_answer
        return self.answer


@dataclass
class Turn:
    speaker: str
    dia_id: str
    text: str


@dataclass
class Session:
    session_id: int
    date_time: str
    turns: List[Turn]


@dataclass
class Conversation:
    speaker_a: str
    speaker_b: str
    sessions: Dict[int, Session]


@dataclass
class EventSummary:
    events: Dict[str, Dict[str, List[str]]]  # session -> speaker -> events


@dataclass
class Observation:
    observations: Dict[str, Dict[str, List[List[str]]]]  # session -> speaker -> [observation, evidence]


@dataclass
class LoCoMoSample:
    """A single sample from the LoComo dataset"""

    sample_id: str
    qa: List[QA]
    conversation: Conversation
    event_summary: EventSummary
    observation: Observation
    session_summary: Dict[str, str]


# ============================================================================
# Dataset Loading Functions
# ============================================================================


def parse_session(session_data: List[dict], session_id: int, date_time: str) -> Session:
    """Parse a single session's data, including turns with images by using their captions."""
    turns = []
    for turn in session_data:
        # For turns with images, combine caption and text
        text = turn.get("text", "")
        if "img_url" in turn and "blip_caption" in turn:
            caption_text = f"[Image: {turn['blip_caption']}]"
            if text:
                text = f"{caption_text} {text}"
            else:
                text = caption_text

        turns.append(Turn(speaker=turn["speaker"], dia_id=turn["dia_id"], text=text))
    return Session(session_id=session_id, date_time=date_time, turns=turns)


def parse_conversation(conv_data: dict) -> Conversation:
    """Parse conversation data."""
    sessions = {}
    for key, value in conv_data.items():
        if key.startswith("session_") and isinstance(value, list):
            session_id = int(key.split("_")[1])
            date_time = conv_data.get(f"{key}_date_time")
            if date_time:
                session = parse_session(value, session_id, date_time)
                # Only add sessions that have turns after filtering
                if session.turns:
                    sessions[session_id] = session

    return Conversation(
        speaker_a=conv_data["speaker_a"],
        speaker_b=conv_data["speaker_b"],
        sessions=sessions,
    )


def load_locomo_dataset(file_path: Union[str, Path]) -> List[LoCoMoSample]:
    """
    Load the LoComo dataset from a JSON file, including image-based content by using captions.

    Args:
        file_path: Path to the JSON file containing the dataset

    Returns:
        List of LoCoMoSample objects containing the parsed data
    """
    if isinstance(file_path, str):
        file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found at {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    total_qa = 0
    total_image_qa = 0
    qa_counts_per_sample = []

    for sample_idx, sample in enumerate(data):
        try:
            # Parse QA data
            qa_list = []
            sample_qa_count = 0
            sample_image_qa_count = 0

            for qa_idx, qa in enumerate(sample["qa"]):
                try:
                    # Check if QA has image evidence
                    has_image_evidence = False
                    for evidence_id in qa.get("evidence", []):
                        if ":" not in evidence_id:
                            continue
                        turn_id = evidence_id.split(":")[1]
                        for session in sample["conversation"].values():
                            if isinstance(session, list):
                                for turn in session:
                                    if turn.get("dia_id", "").endswith(turn_id):
                                        if "img_url" in turn or "blip_caption" in turn:
                                            has_image_evidence = True
                                            break

                    if has_image_evidence:
                        sample_image_qa_count += 1

                    qa_obj = QA(
                        question=qa["question"],
                        answer=qa.get("answer"),
                        evidence=qa.get("evidence", []),
                        category=qa.get("category"),
                        adversarial_answer=qa.get("adversarial_answer"),
                    )
                    qa_list.append(qa_obj)
                    sample_qa_count += 1

                except KeyError as e:
                    print(f"Error in sample {sample_idx}, QA pair {qa_idx}:")
                    print(f"QA data: {qa}")
                    raise e
                except Exception as e:
                    print(f"Unexpected error in sample {sample_idx}, QA pair {qa_idx}:")
                    print(f"QA data: {qa}")
                    raise e

            # Parse conversation
            conversation = parse_conversation(sample["conversation"])

            # Parse event summary
            event_summary = EventSummary(events=sample["event_summary"])

            # Parse observation
            observation = Observation(observations=sample["observation"])

            # Get session summary
            session_summary = sample.get("session_summary", {})

            # Create sample object
            sample_obj = LoCoMoSample(
                sample_id=str(sample_idx),
                qa=qa_list,
                conversation=conversation,
                event_summary=event_summary,
                observation=observation,
                session_summary=session_summary,
            )
            samples.append(sample_obj)

            total_qa += sample_qa_count
            total_image_qa += sample_image_qa_count
            qa_counts_per_sample.append(sample_qa_count)

            # Print statistics for this sample
            print(f"\nSample {sample_idx}:")
            print(f"  Total QAs: {sample_qa_count}")
            print(f"  QAs with image evidence: {sample_image_qa_count}")

        except Exception as e:
            print(f"Error processing sample {sample_idx}:")
            print(str(e))
            raise e

    # Print overall statistics
    print("\nOverall Statistics:")
    print(f"Total QAs: {total_qa}")
    print(f"Total QAs with image evidence: {total_image_qa}")
    print(f"Average QAs per sample: {total_qa / len(samples):.2f}")
    print(f"Min QAs in a sample: {min(qa_counts_per_sample)}")
    print(f"Max QAs in a sample: {max(qa_counts_per_sample)}")

    return samples


# ============================================================================
# Evaluation Metrics Functions
# ============================================================================

# https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/evaluation.py#L75
def locomo_tokenize(s):
    s = s.replace(",", "")

    def remove_articles(text):
        # return regex.sub(r'\b(a|an|the)\b', ' ', text)
        return regex.sub(r"\b(a|an|the|and)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    norm_text = white_space_fix(remove_articles(remove_punc(lower(s))))
    return norm_text.split()


def create_judge_llm_client(external_client=None):
    """Create a dedicated LLM client for judge evaluation"""
    if external_client is not None:
        print("LLM-as-judge: reusing external LLM client")
        return external_client

    from utils.llm_client import LLMClient

    # Use judge-specific settings, fall back to main settings if not specified
    judge_api_key = getattr(config, "JUDGE_API_KEY", None) or config.OPENAI_API_KEY
    judge_base_url = getattr(config, "JUDGE_BASE_URL", None)
    if judge_base_url is None:
        judge_base_url = getattr(config, "OPENAI_BASE_URL", None)
    judge_model = getattr(config, "JUDGE_MODEL", None) or config.LLM_MODEL
    judge_thinking = getattr(config, "JUDGE_ENABLE_THINKING", False)
    judge_streaming = getattr(config, "JUDGE_USE_STREAMING", False)

    print(f"Initializing LLM-as-judge with model: {judge_model}")
    if judge_base_url and judge_base_url != getattr(config, "OPENAI_BASE_URL", None):
        print(f"Using separate judge endpoint: {judge_base_url}")

    # For OpenAI API, disable thinking mode to avoid parameter errors
    is_openai_api = not judge_base_url or "openai" in judge_base_url.lower()
    if is_openai_api and judge_thinking:
        print("Note: Disabling thinking mode for OpenAI API compatibility")
        judge_thinking = False

    return LLMClient(
        config=config,
        api_key=judge_api_key,
        model=judge_model,
        base_url=judge_base_url,
        enable_thinking=judge_thinking,
        use_streaming=judge_streaming,
    )


def llm_judge_answers(prediction: str, reference: str, question: str, judge_client) -> Dict[str, Union[float, str]]:
    """Use LLM to judge if prediction is semantically equivalent to reference."""
    # Handle empty or None values
    if not prediction or not reference:
        return {
            "llm_judge_score": 0.0,
            "llm_reasoning": "Empty prediction or reference",
        }

    prediction = str(prediction).strip()
    reference = str(reference).strip()

    prompt = f"""You are an expert Relevance & Accuracy Evaluator. Your task is to determine if the Predicted Answer successfully retrieves the necessary information to answer the Question, based on the Reference Answer.

Question: {question}
Reference Answer: {reference}
Predicted Answer: {prediction}

Evaluation Criteria:

1. **Responsiveness to Query**: 
   The predicted answer must directly address the specific question asked. It must contain highly relevant information that is topically aligned with the user's intent.

2. **Core Fact Preservation**: 
   The prediction must capture the "Key Signal" or "Core Entity" from the reference. The primary subject (Who), event (What), or outcome must be factually grounded in the reference text.

3. **Informational Utility**: 
   The answer must provide actionable or meaningful value. Even if brief, it must convey the essential message required by the question context.

4. **Acceptable Representational Variances (Robustness Protocol)**:
   To ensure fair evaluation of semantic meaning over syntactic rigidity, you must accept the following variations as **Valid Matches**:
   - **Temporal & Numerical Margins**: Accept timestamps within a reasonable proximity (e.g., +/- 1-2 days due to timezone/reporting differences) and rounded numerical approximations.
   - **Granularity Independence**: Accept answers at different levels of abstraction (e.g., "Afternoon" vs. "14:05", "Late October" vs. "Oct 25th") provided they encompass the truth.
   - **Information Subsetting**: A valid subset of the reference (e.g., mentioning 1 out of 3 reasons) is acceptable if it answers the core of the question.
   - **Synonymy**: Recognize domain-specific synonyms and different formats as equivalent.

Grading Logic:
- Score 1.0 (Pass): The prediction contains relevant core information, answers the question with sufficient utility, OR falls within the acceptable representational variances defined in criterion #4.
- Score 0.0 (Fail): The prediction contains NO relevant information, fails to identify the core subject/event, or provides no key info that matches the question's intent.

Output your evaluation in JSON format:
{{
  "score": 1.0, 
  "reasoning": "Brief assessment focusing on information relevance and core match."
}}

Return ONLY the JSON, no other text.
"""

    try:
        messages = [
            {
                "role": "system",
                "content": "You are an expert evaluator. Always output valid JSON format.",
            },
            {"role": "user", "content": prompt},
        ]

        # Use JSON format if configured
        response_format = None
        if hasattr(config, "USE_JSON_FORMAT") and config.USE_JSON_FORMAT:
            response_format = {"type": "json_object"}

        # Use judge-specific temperature setting
        judge_temperature = getattr(config, "JUDGE_TEMPERATURE", 0.3)

        response, usage = judge_client.chat_completion(
            messages,
            temperature=judge_temperature,
            response_format=response_format,
            max_retries=3,  # Ensure robust evaluation with retries
        )

        # Parse JSON response
        result = judge_client.extract_json(response)
        score = float(result.get("score", 0.0))
        reasoning = result.get("reasoning", "No reasoning provided")

        return {"llm_judge_score": score, "llm_reasoning": reasoning}

    except Exception as e:
        print(f"Warning: LLM judge evaluation failed: {e}")
        return {"llm_judge_score": 0.0, "llm_reasoning": f"Evaluation failed: {e}"}


def calculate_metrics(
    prediction: str,
    reference: str,
    question: str = None,
    judge_client=None,
    use_llm_judge: bool = False,
) -> Dict[str, float]:
    """Calculate comprehensive evaluation metrics for a prediction."""
    # Handle empty or None values
    if not prediction or not reference:
        return {
            "exact_match": 0,
            "f1": 0.0,
            "llm_judge_score": 0.0,
        }

    # Convert to strings if they're not already
    prediction = str(prediction).strip()
    reference = str(reference).strip()

    # Calculate exact match
    exact_match = int(prediction.lower() == reference.lower())

    # Use the official LoCoMo processing logic.
    if PorterStemmer is None:
        raise RuntimeError(
            "nltk is required for LoCoMo F1 scoring; install requirements-eval.txt."
        )
    ps = PorterStemmer()
    pred_tokens = [ps.stem(w) for w in locomo_tokenize(prediction)]
    ref_tokens = [ps.stem(w) for w in locomo_tokenize(reference)]
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        f1 = 0.0
    else:
        precision = num_same / len(pred_tokens)
        recall = num_same / len(ref_tokens)
        f1 = 2 * precision * recall / (precision + recall)

    # Combine all metrics
    metrics = {
        "exact_match": exact_match,
        "f1": f1,
        "llm_judge_score": 0.0,  # Default value
    }

    # Add LLM judge evaluation if enabled
    if use_llm_judge and question and judge_client:
        llm_result = llm_judge_answers(prediction, reference, question, judge_client)
        metrics["llm_judge_score"] = llm_result["llm_judge_score"]
        metrics["llm_reasoning"] = llm_result["llm_reasoning"]

    return metrics


def aggregate_metrics(
    all_metrics: List[Dict[str, float]], all_categories: List[int]
) -> Dict[str, Dict[str, Union[float, Dict[str, float]]]]:
    """Calculate aggregate statistics for all metrics, split by category."""
    if not all_metrics:
        return {}

    # Initialize aggregates for overall and per-category metrics
    aggregates = defaultdict(list)
    category_aggregates = defaultdict(lambda: defaultdict(list))

    # Collect all values for each metric, both overall and per category
    for metrics, category in zip(all_metrics, all_categories):
        for metric_name, value in metrics.items():
            # Skip non-numeric values like llm_reasoning
            if isinstance(value, (int, float)):
                aggregates[metric_name].append(value)
                category_aggregates[category][metric_name].append(value)

    # Calculate statistics for overall metrics
    results = {"overall": {}}

    for metric_name, values in aggregates.items():
        if values:  # Only calculate if we have numeric values
            results["overall"][metric_name] = {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
                "count": len(values),
            }

    # Calculate statistics for each category
    for category in sorted(category_aggregates.keys()):
        results[f"category_{category}"] = {}
        for metric_name, values in category_aggregates[category].items():
            if values:  # Only calculate if we have values for this category
                results[f"category_{category}"][metric_name] = {
                    "mean": statistics.mean(values),
                    "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                    "median": statistics.median(values),
                    "min": min(values),
                    "max": max(values),
                    "count": len(values),
                }

    return results


# ============================================================================
# Testing Classes
# ============================================================================


class LoCoMoTester:
    """Test LocalMem system on LoComo10 dataset"""

    def __init__(
        self,
        system: LocalMemSystem,
        dataset_path: str,
        use_llm_judge: bool = False,
        test_workers: int = None,
        base_lancedb_path: str = None,
        sample_ids: List[int] = None,
        question_ids: List[int] = None,
    ):
        self.system = system
        self.dataset_path = Path(dataset_path)
        self.use_llm_judge = use_llm_judge
        self.test_workers = test_workers
        self.base_lancedb_path = base_lancedb_path
        self.sample_ids = set(sample_ids) if sample_ids is not None else None
        self.question_ids = set(question_ids) if question_ids is not None else None

        # Initialize judge client if needed
        self.judge_client = None
        if self.use_llm_judge:
            self.judge_client = create_judge_llm_client(external_client=None)

        # Statistics
        self.retrieval_times = []
        self.retrieval_without_judge_times = []
        self.sufficiency_judge_times = []
        self.answer_times = []
        self.total_times = []
        self.metrics_list = []
        self.categories = []

        # Tier-level F1 statistics (V5+ only). Accumulated tester-side so
        # they survive sample_system swap in retrieval_only mode where the
        # per-sample retriever instance is destroyed.
        self.tier_history: List[Dict[str, Any]] = []
        self.tier_f1_buckets: Dict[str, List[float]] = {
            "TIER1": [],
            "TIER2": [],
            "TIER3": [],
            "TIER4": [],
            "TIER5": [],
            "NO_INFO": [],
        }

    def _get_sample_db_path(self, sample_idx: int) -> str:
        """Get per-sample LanceDB directory path."""
        base = self.base_lancedb_path or config.LANCEDB_PATH
        return os.path.join(base, f"sample_{sample_idx}")

    def _compute_tier_stats(self) -> Dict[str, Any]:
        """Compute per-tier F1 averages, distribution, and overall mean."""
        tier_names = ("TIER1", "TIER2", "TIER3", "TIER4", "TIER5", "NO_INFO")
        per_tier: Dict[str, Dict[str, float]] = {}
        all_values: List[float] = []
        distribution: Dict[str, int] = {}
        for name in tier_names:
            values = self.tier_f1_buckets.get(name, [])
            distribution[name] = len(values)
            if values:
                per_tier[name] = {
                    "count": len(values),
                    "mean_f1": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                }
                all_values.extend(values)
            else:
                per_tier[name] = {
                    "count": 0,
                    "mean_f1": 0.0,
                    "min": 0.0,
                    "max": 0.0,
                }
        overall = {
            "count": len(all_values),
            "mean_f1": (sum(all_values) / len(all_values)) if all_values else 0.0,
        }
        return {
            "per_tier": per_tier,
            "overall": overall,
            "tier_distribution": distribution,
        }

    def _save_tier_stats(self, path: str) -> None:
        """Write {history, stats} JSON to path (creates parents)."""
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "history": self.tier_history,
            "stats": self._compute_tier_stats(),
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def build_all_memories(self, num_samples: int = None):
        """Build memories for all samples and persist to per-sample LanceDB directories."""
        print("\n" + "=" * 80)
        print(" Memory Building Phase".center(80))
        print("=" * 80 + "\n")

        samples = self.load_dataset(limit=num_samples)

        # Reuse the embedding model already loaded on self.system across all
        # per-sample LocalMemSystem instances below. Each sample gets its own
        # LanceDB directory/system, but the (GPU-resident, flash-attention)
        # Qwen3 embedding model is identical fixed weights for every sample,
        # so sharing the instance only skips redundant reloads - it does not
        # change any embedding, retrieval, or answer output.
        shared_embedding_model = getattr(self.system, "embedding_model", None)

        for sample_idx, sample in self._iter_samples(samples):
            print(f"\n{'=' * 80}")
            print(f"Building memories for Sample {sample_idx}")
            print(f"{'=' * 80}")

            sample_db_path = self._get_sample_db_path(sample_idx)
            dialogues = self.convert_to_dialogues(sample)
            print(f"Adding {len(dialogues)} dialogues to memory (db_path={sample_db_path})...")

            sample_system = LocalMemSystem(
                config,
                db_path=sample_db_path,
                clear_db=True,
                enable_parallel_processing=getattr(config, "ENABLE_PARALLEL_PROCESSING", True),
                enable_parallel_retrieval=getattr(config, "ENABLE_PARALLEL_RETRIEVAL", True),
                embedding_model=shared_embedding_model,
            )

            add_start = time.time()
            sample_system.add_dialogues(sample_idx, dialogues)
            sample_system.finalize()
            add_time = time.time() - add_start
            print(f"Sample {sample_idx} memory building time: {add_time:.2f}s")

            del sample_system

        print("\n" + "=" * 80)
        print(f" Memory building complete! {len(samples)} samples persisted.".center(80))
        print("=" * 80 + "\n")

    def _load_checkpoint(self, checkpoint_file: str) -> dict:
        """Load checkpoint from file"""
        if os.path.exists(checkpoint_file):
            with open(checkpoint_file) as f:
                return json.load(f)
        return {"completed_indices": [], "results": []}

    def _save_checkpoint(self, checkpoint_file: str, completed_indices: list, results: list):
        """Save checkpoint to file"""
        os.makedirs(os.path.dirname(checkpoint_file) or ".", exist_ok=True)
        with open(checkpoint_file, "w") as f:
            json.dump(
                {"completed_indices": completed_indices, "results": results},
                f,
                indent=2,
            )

    def generate_category5_answer(self, question: str, contexts: List, adversarial_answer: str) -> str:
        """
        Special answer generation for category 5 (adversarial questions).
        Ask model to choose between "Not mentioned in the conversation" and the adversarial answer.
        """
        import random

        # Randomly shuffle the order of two options
        options = ["Not mentioned in the conversation", adversarial_answer]
        if random.random() < 0.5:
            options = [options[1], options[0]]

        # Build context string
        context_str = self.system.answer_generator._format_contexts(contexts)

        # Build special prompt for category 5
        prompt = f"""
Based on the context below, answer the following question.

Context:
{context_str}

Question: {question}

Select the correct answer from the following two options. If the given answer is wrong or not answerable based on the context, you should choose "Not mentioned in the conversation".

Option A: {options[0]}
Option B: {options[1]}

Requirements:
1. Choose the option that best matches the context
2. If neither answer is supported by the context, or if the provided specific answer is incorrect, choose "Not mentioned in the conversation"
3. Return your response in JSON format

Output Format:
```json
{{
  "reasoning": "Brief explanation of your choice",
  "answer": "Your selected answer (either '{options[0]}' or '{options[1]}')"
}}
```

Return ONLY the JSON, no other text.
"""

        messages = [
            {
                "role": "system",
                "content": "You are a professional Q&A assistant. You must output valid JSON format.",
            },
            {"role": "user", "content": prompt},
        ]

        # Retry up to 3 times
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Use JSON format if configured
                response_format = None
                if hasattr(config, "USE_JSON_FORMAT") and config.USE_JSON_FORMAT:
                    response_format = {"type": "json_object"}

                response, usage = self.system.llm_client.chat_completion(
                    messages,
                    temperature=0.5,  # Higher temperature for category 5
                    response_format=response_format,
                    max_retries=3,  # Ensure robust category 5 evaluation with retries
                )

                # Parse JSON response
                result = self.system.llm_client.extract_json(response)
                return result.get("answer", response.strip())

            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Category 5 answer generation attempt {attempt + 1}/{max_retries} failed: {e}. Retrying...")
                else:
                    print(f"Warning: Failed to generate category 5 answer after {max_retries} attempts: {e}")
                    return "Not mentioned in the conversation"  # Default to safe answer

    def load_dataset(self, limit: int = None) -> List[LoCoMoSample]:
        """Load LoComo10 dataset"""
        print(f"Loading dataset from {self.dataset_path}...")
        samples = load_locomo_dataset(self.dataset_path)

        if limit:
            samples = samples[:limit]
            print(f"Limited to {limit} samples")

        return samples

    def _iter_samples(self, samples: List[LoCoMoSample]):
        """Yield (original_index, sample) pairs, optionally filtered by sample_ids."""
        for idx, sample in enumerate(samples):
            if self.sample_ids is not None and idx not in self.sample_ids:
                continue
            yield idx, sample

    def convert_to_dialogues(self, sample: LoCoMoSample) -> List[Dialogue]:
        """Convert LoComo sample to Dialogue objects"""
        dialogues = []
        dialogue_id = 1

        # Process all sessions in order
        for session_id in sorted(sample.conversation.sessions.keys()):
            session = sample.conversation.sessions[session_id]

            for turn in session.turns:
                dialogue = Dialogue(
                    dialogue_id=dialogue_id,
                    speaker=turn.speaker,
                    content=turn.text,
                    timestamp=session.date_time,  # Use session datetime
                )
                dialogues.append(dialogue)
                dialogue_id += 1

        return dialogues

    @staticmethod
    def _split_retrieval_timing(retriever: Any, retrieval_time: float) -> tuple[float, float, Dict[str, float]]:
        """Split retriever wall time into non-judge and sufficiency-judge time.

        TierRetriever v8 exposes per-stage timings through ``last_timing``;
        standard retrievers do not have a sufficiency judge, so their judge
        time is zero.
        """
        raw_timing = getattr(retriever, "last_timing", {})
        timing: Dict[str, float] = {}
        if isinstance(raw_timing, dict):
            for name, value in raw_timing.items():
                if isinstance(value, (int, float)):
                    timing[name] = float(value)

        judge_time = sum(value for name, value in timing.items() if name.endswith("_judge"))
        # Keep the two components consistent with the wall-clock measurement
        # if a retriever reports stale or overlapping timing data.
        judge_time = min(max(judge_time, 0.0), retrieval_time)
        retrieval_without_judge = max(retrieval_time - judge_time, 0.0)
        return retrieval_without_judge, judge_time, timing

    def test_sample(
        self,
        sample: LoCoMoSample,
        sample_idx: int,
        enable_parallel_questions: bool = False,
        retrieval_only: bool = False,
    ):
        """Test a single sample from the dataset"""
        print(f"\n{'=' * 80}")
        print(f"Testing Sample {sample_idx}")
        print(f"{'=' * 80}")

        if not retrieval_only:
            # Convert and add dialogues
            dialogues = self.convert_to_dialogues(sample)
            print(f"Adding {len(dialogues)} dialogues to memory...")

            add_start = time.time()
            self.system.add_dialogues(sample_idx, dialogues)
            self.system.finalize()
            add_time = time.time() - add_start
            print(f"Memory building time: {add_time:.2f}s")
        else:
            print("Skipping memory building (retrieval_only mode)")

        # Test each question (parallel or sequential)
        qa_list = sample.qa
        if self.question_ids is not None:
            qa_list = [qa for i, qa in enumerate(qa_list) if i in self.question_ids]
            print(f"Filtered to {len(qa_list)} questions by --question-ids")

        if enable_parallel_questions and len(qa_list) > 1:
            sample_results = self._test_questions_parallel(qa_list)
        else:
            sample_results = self._test_questions_sequential(qa_list)

        return sample_results

    def _test_questions_sequential(self, qa_list: List):
        """Test questions sequentially (original method)"""
        sample_results = []

        for qa_idx, qa in enumerate(qa_list):
            result = self._process_single_question(qa, qa_idx)
            sample_results.append(result)

        return sample_results

    def _test_questions_parallel(self, qa_list: List):
        """Test questions in parallel using ThreadPoolExecutor"""
        import concurrent.futures

        print(f"\n[Parallel Testing] Processing {len(qa_list)} questions in parallel")
        sample_results = []

        # Use ThreadPoolExecutor for parallel question processing
        # Use explicit test_workers parameter, or config, or reasonable default

        if self.test_workers is not None:
            max_workers = self.test_workers
        else:
            max_workers = getattr(config, "MAX_RETRIEVAL_WORKERS", 16)

        # Apply reasonable limits
        max_workers = min(
            max_workers,
            len(qa_list),  # Don't create more workers than questions
            32,  # Higher limit for better parallelism, but watch API rate limits
        )
        max_workers = max(max_workers, 1)  # At least 1 worker

        print(f"[Parallel Testing] Using {max_workers} parallel workers for {len(qa_list)} questions")

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all question processing tasks
            future_to_qa = {}
            for qa_idx, qa in enumerate(qa_list):
                future = executor.submit(self._process_single_question, qa, qa_idx)
                future_to_qa[future] = (qa, qa_idx)

            # Collect results as they complete, maintain order
            results_dict = {}
            for future in concurrent.futures.as_completed(future_to_qa):
                qa, qa_idx = future_to_qa[future]
                try:
                    result = future.result()
                    results_dict[qa_idx] = result
                    print(f"[Parallel Testing] Question {qa_idx + 1} completed")
                except Exception as e:
                    print(f"[Parallel Testing] Question {qa_idx + 1} failed: {e}")
                    # Create a default result for failed questions
                    results_dict[qa_idx] = {
                        "question": qa.question,
                        "answer": "Error during processing",
                        "reference": qa.final_answer,
                        "category": qa.category if qa.category is not None else 0,
                        "retrieval_time": 0,
                        "retrieval_without_judge_time": 0,
                        "sufficiency_judge_time": 0,
                        "retrieval_timing": {},
                        "answer_time": 0,
                        "total_time": 0,
                        "num_retrieved": 0,
                        "metrics": {},
                    }

            # Sort results by qa_idx to maintain original order
            for qa_idx in sorted(results_dict.keys()):
                sample_results.append(results_dict[qa_idx])

        return sample_results

    def _process_single_question(self, qa, qa_idx: int):
        """Process a single question and return result"""
        question = qa.question
        category = qa.category if qa.category is not None else 0

        # For category 5, the ground truth is always "Not mentioned in the conversation"
        # For other categories, use qa.final_answer

        if category == 5:
            reference_answer = "Not mentioned in the conversation"
        else:
            reference_answer = qa.final_answer

        print(f"\n[Q{qa_idx + 1}] Category {category}: {question}")

        # Measure retrieval time
        # For category 5 (adversarial), disable reflection since "no answer means no answer"
        retrieval_start = time.time()
        if category == 5:
            contexts = self.system.hybrid_retriever.retrieve(question, enable_reflection=False)
        else:
            contexts = self.system.hybrid_retriever.retrieve(question)
        retrieval_time = time.time() - retrieval_start
        retrieval_without_judge_time, sufficiency_judge_time, retrieval_timing = self._split_retrieval_timing(
            self.system.hybrid_retriever,
            retrieval_time,
        )

        # Measure answer generation time
        answer_start = time.time()

        # Use special answer generation for category 5
        if category == 5:
            adversarial_answer = qa.adversarial_answer if qa.adversarial_answer else "Unknown answer"
            answer = self.generate_category5_answer(question, contexts, adversarial_answer)
        else:
            allow_no_context = (
                hasattr(self.system.hybrid_retriever, "last_route")
                and self.system.hybrid_retriever.last_route == "SKIP"
            )
            last_answer = getattr(self.system.hybrid_retriever, "last_answer", None)
            if last_answer is not None:
                answer = last_answer
            else:
                answer = self.system.answer_generator.generate_answer(
                    question, contexts, allow_no_context=allow_no_context
                )

        answer_time = time.time() - answer_start

        total_time = retrieval_time + answer_time

        # Calculate metrics
        if reference_answer:
            metrics = calculate_metrics(
                answer,
                reference_answer,
                question=question,
                judge_client=self.judge_client,
                use_llm_judge=self.use_llm_judge,
            )
        else:
            metrics = {}

        # Store statistics
        self.retrieval_times.append(retrieval_time)
        self.retrieval_without_judge_times.append(retrieval_without_judge_time)
        self.sufficiency_judge_times.append(sufficiency_judge_time)
        self.answer_times.append(answer_time)
        self.total_times.append(total_time)
        if metrics:
            self.metrics_list.append(metrics)
            self.categories.append(category)
            retriever_for_tier = getattr(self.system, "hybrid_retriever", None)
            last_tier = getattr(retriever_for_tier, "last_tier", "")
            if last_tier in self.tier_f1_buckets:
                try:
                    f1_val = float(metrics.get("f1", 0.0))
                except (TypeError, ValueError):
                    f1_val = 0.0
                self.tier_f1_buckets[last_tier].append(f1_val)
                self.tier_history.append(
                    {
                        "query": question,
                        "category": category,
                        "tier": last_tier,
                        "route": getattr(retriever_for_tier, "last_route", ""),
                        "status": getattr(retriever_for_tier, "last_status", ""),
                        "f1": f1_val,
                    }
                )

        # Print results
        print(f"  Retrieved: {len(contexts)} memory entries")
        print(f"  Retrieval time (excluding Sufficiency Judge): {retrieval_without_judge_time:.3f}s")
        print(f"  Sufficiency Judge time: {sufficiency_judge_time:.3f}s")
        print(f"  Retriever pipeline time (including Judge): {retrieval_time:.3f}s")
        print(f"  Answer time: {answer_time:.3f}s")
        print(f"  Total time: {total_time:.3f}s")
        print(f"  Answer: {answer}")
        if reference_answer:
            print(f"  Reference: {reference_answer}")
            if metrics:
                print(
                    f"  F1: {metrics.get('f1', 0):.3f}, "
                    f"ROUGE-L: {metrics.get('rougeL_f', 0):.3f}, "
                    f"BERTScore: {metrics.get('bert_f1', 0):.3f}"
                )
                if self.use_llm_judge and "llm_judge_score" in metrics:
                    print(f"  LLM Judge: {metrics.get('llm_judge_score', 0):.3f}")
                    if "llm_reasoning" in metrics:
                        print(f"  LLM Reasoning: {metrics.get('llm_reasoning', '')}")

        return {
            "question": question,
            "answer": answer,
            "reference": reference_answer,
            "category": category,
            "retrieval_time": retrieval_time,
            "retrieval_without_judge_time": retrieval_without_judge_time,
            "sufficiency_judge_time": sufficiency_judge_time,
            "retrieval_timing": retrieval_timing,
            "answer_time": answer_time,
            "total_time": total_time,
            "num_retrieved": len(contexts),
            "metrics": metrics,
        }

    def run_test(
        self,
        model: str = "Qwen3.5",
        api_key: Optional[str] = None,
        num_samples: int = None,
        save_results: bool = True,
        result_file: str = "locomo10_test_results.json",
        enable_parallel_questions: bool = False,
        resume: bool = False,
        checkpoint_file: str = "locomo10_checkpoint.json",
        retrieval_only: bool = False,
    ):
        """Run full test on dataset"""
        print("\n" + "=" * 80)
        mode_label = "Retrieval-Only" if retrieval_only else "Full Pipeline"
        print(f" LocalMem LoComo10 Dataset Test ({mode_label})".center(80))
        print("=" * 80 + "\n")

        # Load checkpoint if resume
        checkpoint = {"completed_indices": [], "results": []}
        if resume:
            checkpoint = self._load_checkpoint(checkpoint_file)
            print(f"Resuming from checkpoint: {len(checkpoint['completed_indices'])} samples already completed")

        completed_indices = set(checkpoint["completed_indices"])
        all_results = list(checkpoint["results"])

        # Load dataset
        samples = self.load_dataset(limit=num_samples)
        total_samples = len(samples)

        # Reuse the embedding model already loaded on self.system across all
        # per-sample LocalMemSystem instances created below in retrieval_only
        # mode (see build_all_memories for rationale: identical fixed weights,
        # no effect on output, avoids reloading the model once per sample).
        shared_embedding_model = getattr(self.system, "embedding_model", None)

        # Test each sample
        for sample_idx, sample in self._iter_samples(samples):
            if sample_idx in completed_indices:
                print(f"Skipping sample {sample_idx} (already completed)")
                continue

            if retrieval_only:
                sample_db_path = self._get_sample_db_path(sample_idx)
                if not os.path.exists(sample_db_path):
                    print(f"WARNING: LanceDB not found for sample {sample_idx} at {sample_db_path}, skipping")
                    continue

                sample_system = LocalMemSystem(
                    config,
                    model=model,
                    api_key=api_key,
                    base_url=config.OPENAI_BASE_URL,
                    db_path=sample_db_path,
                    clear_db=False,
                    enable_parallel_processing=False,
                    enable_parallel_retrieval=getattr(config, "ENABLE_PARALLEL_RETRIEVAL", True),
                    embedding_model=shared_embedding_model,
                )
                original_system = self.system
                self.system = sample_system
                try:
                    sample_results = self.test_sample(
                        sample,
                        sample_idx,
                        enable_parallel_questions=enable_parallel_questions,
                        retrieval_only=True,
                    )
                finally:
                    self.system = original_system
                    del sample_system
            else:
                # Clear system for each sample (original behavior)
                self.system.vector_store.clear()

                # Test sample
                sample_results = self.test_sample(
                    sample,
                    sample_idx,
                    enable_parallel_questions=enable_parallel_questions,
                )

            all_results.extend(sample_results)
            completed_indices.add(sample_idx)

            # Save checkpoint after each sample
            self._save_checkpoint(checkpoint_file, list(completed_indices), all_results)

        # Calculate aggregate metrics
        print("\n" + "=" * 80)
        print(" Test Summary".center(80))
        print("=" * 80 + "\n")

        # Timing statistics
        if self.retrieval_times:
            print("Timing Statistics:")
            print(
                f"  Average retrieval time (excluding Sufficiency Judge): "
                f"{sum(self.retrieval_without_judge_times) / len(self.retrieval_without_judge_times):.3f}s"
            )
            print(
                f"  Average Sufficiency Judge time: "
                f"{sum(self.sufficiency_judge_times) / len(self.sufficiency_judge_times):.3f}s"
            )
            print(
                f"  Average retriever pipeline time (including Judge): "
                f"{sum(self.retrieval_times) / len(self.retrieval_times):.3f}s"
            )
            print(f"  Average answer time: {sum(self.answer_times) / len(self.answer_times):.3f}s")
            print(f"  Average total time: {sum(self.total_times) / len(self.total_times):.3f}s")
            print(
                f"  Total retrieval time (excluding Sufficiency Judge): {sum(self.retrieval_without_judge_times):.2f}s"
            )
            print(f"  Total Sufficiency Judge time: {sum(self.sufficiency_judge_times):.2f}s")
            print(f"  Total retriever pipeline time: {sum(self.retrieval_times):.2f}s")
            print(f"  Total answer time: {sum(self.answer_times):.2f}s")
        else:
            print("Timing Statistics: No questions were processed.")

        # Answer quality metrics
        if self.metrics_list:
            print("\nAnswer Quality Metrics:")
            aggregated = aggregate_metrics(self.metrics_list, self.categories)

            # Overall metrics
            overall = aggregated.get("overall", {})
            print("\nOverall Performance:")
            metrics_to_show = ["f1", "rougeL_f", "bert_f1", "sbert_similarity"]
            if self.use_llm_judge:
                metrics_to_show.append("llm_judge_score")

            for metric_name in metrics_to_show:
                if metric_name in overall:
                    stats = overall[metric_name]
                    print(f"  {metric_name:20s}: {stats['mean']:.4f} (±{stats['std']:.4f})")

            # Per-category metrics
            print("\nPer-Category Performance:")
            for key in sorted(aggregated.keys()):
                if key.startswith("category_"):
                    category_num = key.split("_")[1]
                    category_data = aggregated[key]
                    if "f1" in category_data:
                        f1_mean = category_data["f1"]["mean"]
                        count = category_data["f1"]["count"]
                        print(f"  Category {category_num}: F1={f1_mean:.4f} (n={count})")

        if any(self.tier_f1_buckets.values()) or self.tier_history:
            tier_stats = self._compute_tier_stats()
            print("\nPer-Tier Performance:")
            for tier_name in ["TIER1", "TIER2", "TIER3", "TIER4", "TIER5", "NO_INFO"]:
                bucket = tier_stats["per_tier"].get(tier_name, {"count": 0, "mean_f1": 0.0})
                if bucket["count"] > 0:
                    print(f"  {tier_name}: F1={bucket['mean_f1']:.4f} (n={bucket['count']})")
            print(f"  Overall:  F1={tier_stats['overall']['mean_f1']:.4f} (n={tier_stats['overall']['count']})")
            tier_stats_path = os.path.join(os.path.dirname(checkpoint_file) or ".", "tier_stats.json")
            try:
                self._save_tier_stats(tier_stats_path)
                print(f"Tier stats saved to {tier_stats_path}")
            except Exception as e:
                print(f"Failed to save tier stats to {tier_stats_path}: {e}")

        # Save results
        if save_results:
            # Save checkpoint as result file (merged approach)
            self._save_checkpoint(checkpoint_file, list(completed_indices), all_results)
            print(f"\nResults saved to {checkpoint_file}")

            # Also save to result_file for compatibility
            if result_file != checkpoint_file:
                os.makedirs(os.path.dirname(result_file) or ".", exist_ok=True)
                with open(result_file, "w") as f:
                    json.dump(
                        {
                            "summary": {
                                "num_samples": total_samples,
                                "num_questions": len(all_results),
                                "avg_retrieval_time": sum(self.retrieval_times) / len(self.retrieval_times)
                                if self.retrieval_times
                                else 0,
                                "avg_retrieval_without_judge_time": sum(self.retrieval_without_judge_times)
                                / len(self.retrieval_without_judge_times)
                                if self.retrieval_without_judge_times
                                else 0,
                                "avg_sufficiency_judge_time": sum(self.sufficiency_judge_times)
                                / len(self.sufficiency_judge_times)
                                if self.sufficiency_judge_times
                                else 0,
                                "avg_answer_time": sum(self.answer_times) / len(self.answer_times)
                                if self.answer_times
                                else 0,
                                "avg_total_time": sum(self.total_times) / len(self.total_times)
                                if self.total_times
                                else 0,
                            },
                            "aggregated_metrics": aggregate_metrics(self.metrics_list, self.categories)
                            if self.metrics_list
                            else {},
                            "detailed_results": all_results,
                        },
                        f,
                        indent=2,
                    )
                print(f"Results also saved to {result_file}")

        print("\n" + "=" * 80)
        print(" Test Complete!".center(80))
        print("=" * 80 + "\n")

        return all_results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Test LocalMem on LoComo10 dataset")
    parser.add_argument(
        "--dataset",
        type=str,
        default="datasets/locomo/data/locomo10.json",
        help="Path to LoComo10 dataset",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of samples to test (default: all)",
    )
    parser.add_argument(
        "--sample-ids",
        type=str,
        default=None,
        help="Comma-separated sample indices to test, e.g. '0,3,5' (0-based, default: all)",
    )
    parser.add_argument(
        "--question-ids",
        type=str,
        default=None,
        help="Comma-separated question indices within each sample, e.g. '0,2' (0-based, default: all)",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not save results to file")
    parser.add_argument(
        "--result-file",
        type=str,
        default="locomo10_test_results.json",
        help="Path to the result file",
    )
    parser.add_argument(
        "--parallel-questions",
        action="store_true",
        help="Enable parallel processing of questions within each sample",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Enable LLM-as-judge evaluation for semantic answer comparison",
    )
    parser.add_argument(
        "--test-workers",
        type=int,
        default=None,
        help="Number of parallel workers for question testing (default: use config MAX_RETRIEVAL_WORKERS)",
    )
    # OPENAI_BASE_URL
    parser.add_argument(
        "--openai-base-url",
        type=str,
        default=None,
        help="Base URL for OpenAI API calls (default: use environment variable OPENAI_API_BASE)",
    )
    # LANCEDB_PATH
    parser.add_argument(
        "--lancedb-path",
        type=str,
        default=None,
        help="Path to LanceDB database (default: use environment variable LANCEDB_PATH)",
    )
    # SAVE_DIR
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory to save intermediate files (default: use environment variable SAVE_DIR)",
    )

    # LLM Judge
    parser.add_argument(
        "--same-llm-judge",
        action="store_true",
        help="LLM Judge Model same as Base URL?",
    )

    # syn prompt
    parser.add_argument(
        "--syn-prompt",
        type=str,
        default="default",
        help="Synthesis Prompt",
    )

    # Resume checkpoint
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint",
    )
    parser.add_argument(
        "--checkpoint-file",
        type=str,
        default="locomo10_checkpoint.json",
        help="Checkpoint file for resume",
    )

    parser.add_argument(
        "--memory-builder-openai-base-url",
        type=str,
        default=None,
        help="Base URL of Memory Builder",
    )
    parser.add_argument(
        "--retrieval-openai-base-url",
        type=str,
        default=None,
        help="Base URL of Retriever",
    )
    parser.add_argument(
        "--judge-openai-base-url",
        type=str,
        default=None,
        help="Base URL of Judge",
    )
    parser.add_argument(
        "--retrieval-judge-openai-base-url",
        type=str,
        default=None,
        help="Base URL of Judge",
    )

    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Only build memories (Stage 1+2) and persist to LanceDB, skip retrieval & answering",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only run retrieval+answering (Stage 3) using existing LanceDB, skip memory building",
    )

    parser.add_argument(
        "--route-mode",
        type=str,
        default=None,
        choices=("standard", "tier"),
        help="Override ROUTE_MODE config (standard/tier)",
    )

    parser.add_argument(
        "--max-tier",
        type=int,
        default=None,
        choices=range(1, 6),
        help="Override MAX_TIER (default 4, 5 enables fallback)",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="Qwen3.5",
    )

    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    if not Path(args.dataset).is_file():
        parser.error(f"LoCoMo dataset not found: {args.dataset}. Pass --dataset /path/to/locomo10.json.")

    config.USE_TOKEN_WINDOW = False
    config.synthesis_prompt = args.syn_prompt
    if args.memory_builder_openai_base_url:
        config.MEMORY_BUILDER_BASE_URL = args.memory_builder_openai_base_url

    # Support multiple retrieval URLs for load balancing (comma-separated)
    if args.retrieval_openai_base_url and "," in args.retrieval_openai_base_url:
        urls = [url.strip() for url in args.retrieval_openai_base_url.split(",")]
        config.RETRIEVAL_BASE_URL = urls[0]  # Primary URL (fallback)
        config.RETRIEVAL_URLS = urls  # All URLs for round-robin load balancing
    else:
        if args.retrieval_openai_base_url:
            config.RETRIEVAL_BASE_URL = args.retrieval_openai_base_url

    if args.retrieval_judge_openai_base_url:
        config.RETRIEVAL_JUDGE_BASE_URL = args.retrieval_judge_openai_base_url
    if args.judge_openai_base_url:
        config.JUDGE_BASE_URL = args.judge_openai_base_url

    if args.route_mode:
        config.ROUTE_MODE = args.route_mode

    if args.max_tier is not None:
        config.MAX_TIER = args.max_tier

    if args.openai_base_url:
        config.OPENAI_BASE_URL = args.openai_base_url
        if args.same_llm_judge:
            config.JUDGE_BASE_URL = args.openai_base_url

    if args.lancedb_path:
        config.LANCEDB_PATH = args.lancedb_path

    result_file = args.result_file
    checkpoint_file = args.checkpoint_file
    if args.save_dir:
        config.SAVE_DIR = args.save_dir
        os.makedirs(args.save_dir, exist_ok=True)
        result_file = os.path.join(config.SAVE_DIR, args.result_file)
        checkpoint_file = os.path.join(config.SAVE_DIR, args.checkpoint_file)

    build_only = args.build_only
    retrieval_only = args.retrieval_only

    if build_only and retrieval_only:
        print("ERROR: --build-only cannot be used with --retrieval-only")
        return

    def _make_system(clear_db, enable_parallel_processing, enable_parallel_retrieval, model=None, api_key=None):
        return LocalMemSystem(
            config,
            model=model,
            api_key=api_key,
            clear_db=clear_db,
            enable_parallel_processing=enable_parallel_processing,
            enable_parallel_retrieval=enable_parallel_retrieval,
        )

    def _make_tester(system):
        return LoCoMoTester(
            system,
            args.dataset,
            use_llm_judge=args.llm_judge,
            test_workers=args.test_workers,
            base_lancedb_path=config.LANCEDB_PATH,
            sample_ids=parse_id_list(args.sample_ids),
            question_ids=parse_id_list(args.question_ids),
        )

    if build_only:
        # Build-only mode: create a minimal system, build_all_memories handles per-sample systems
        print("Initializing LocalMem system (build-only mode)...")
        system = _make_system(clear_db=False, enable_parallel_processing=True, enable_parallel_retrieval=True)
        tester = _make_tester(system)
        tester.build_all_memories(num_samples=args.num_samples)
        return

    if retrieval_only:
        # Retrieval-only mode: system is created per-sample in run_test, no clear
        print("Initializing LocalMem system (retrieval-only mode)...")
        system = _make_system(
            clear_db=False,
            enable_parallel_processing=False,
            enable_parallel_retrieval=True,
            model=args.model,
            api_key=args.api_key,
        )
    else:
        # Default full pipeline mode (original behavior)
        print("Initializing LocalMem system...")
        system = _make_system(clear_db=True, enable_parallel_processing=True, enable_parallel_retrieval=True)

    # Create tester
    tester = _make_tester(system)

    if args.llm_judge:
        print("LLM-as-judge evaluation enabled")
    if args.test_workers:
        print(f"Using {args.test_workers} test workers for parallel question processing")

    # Run test
    tester.run_test(
        model=args.model,
        api_key=args.api_key,
        num_samples=args.num_samples,
        save_results=not args.no_save,
        result_file=result_file,
        enable_parallel_questions=args.parallel_questions,
        resume=args.resume,
        checkpoint_file=checkpoint_file,
        retrieval_only=retrieval_only,
    )


if __name__ == "__main__":
    set_seed(42)
    main()
