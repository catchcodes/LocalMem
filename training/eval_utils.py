import re
import string
from collections import Counter

_PUNCT_TO_REMOVE = {ch for ch in string.punctuation if ch not in {".", "-"}}


def normalize_answer(s: str) -> str:
    """Normalize SQuAD-style: lowercase, strip punctuation except . and -, remove articles, and collapse whitespace."""
    if not s:
        return ""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT_TO_REMOVE)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())
    return s


def tokenize(s: str):
    s = normalize_answer(s)
    return s.split() if s else []


def compute_em(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def compute_f1(pred: str, gold: str) -> float:
    pred_tokens = tokenize(pred)
    gold_tokens = tokenize(gold)

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)

    common = pred_counter & gold_counter
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_score(data_source, predicted_answer, gold_answer):
    if data_source == "booksum":
        if not isinstance(gold_answer, list):
            gold_answer = str(gold_answer).split(", ")
        hit = 0
        for keyword in gold_answer:
            if keyword.lower() in predicted_answer.lower():
                hit += 1
        return hit / len(gold_answer) if gold_answer else 0.0

    elif data_source == "pubmed-rct":
        from scripts.memagent_eval import _extract_answer_from_response

        extracted_answer = _extract_answer_from_response(predicted_answer)
        extracted_answer = extracted_answer.strip("\"'").strip()
        single_digit_pattern = r"^\d+$"
        if not re.match(single_digit_pattern, extracted_answer):
            return 0.0
        gold_num = str(gold_answer).strip("\"'").strip()
        return 1.0 if extracted_answer == gold_num else 0.0

    elif data_source == "perltqa":
        gold_str = str(gold_answer)
        if ";" in gold_str:
            gold_answer = gold_str.split(";")
            total_hit = 0
            for answer in gold_answer:
                if answer.lower().strip() in predicted_answer.lower():
                    total_hit += 1
            return total_hit / len(gold_answer) if gold_answer else 0.0
        else:
            return compute_f1(predicted_answer, gold_str)

    elif data_source == "lme_train":
        return compute_f1(predicted_answer, gold_answer)

    elif data_source in ("squad", "hotpotqa"):
        if isinstance(gold_answer, list):
            answer_text = str(gold_answer[0]) if gold_answer else ""
        else:
            answer_text = gold_answer.get("text", gold_answer) if isinstance(gold_answer, dict) else str(gold_answer)

        return compute_f1(predicted_answer, answer_text)

    else:
        from scripts.memagent_eval import evaluate_wrt_source

        return evaluate_wrt_source({"output": predicted_answer}, gold_answer, data_source)
