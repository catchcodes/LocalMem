"""Build Slime RL JSONL records from memory-builder output and Memalpha.

The source training repository contains several one-off versions of this
script. This version exposes the paths and filtering options on the command
line so the generated dataset is reproducible outside the original cluster.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_EXCLUDE_SOURCES = {
    "icl_trec_coarse_6600shot_balance",
    "icl_nlu_8296shot_balance",
    "pubmed-rct",
}


def _parse_questions(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        raise ValueError("questions_and_answers must be a JSON string or list")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        # Older exported datasets used Python literal syntax. literal_eval is
        # safe for data files and avoids the unsafe eval() used by the source.
        parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise ValueError("questions_and_answers did not contain a list")
    if any(not isinstance(question, dict) for question in parsed):
        raise ValueError("questions_and_answers must contain objects")
    return parsed


def _load_dataset(dataset_path: str, split: str) -> Iterable[dict[str, Any]]:
    path = Path(dataset_path)
    if path.is_file():
        with path.open("r", encoding="utf-8") as data_file:
            for line in data_file:
                if line.strip():
                    yield json.loads(line)
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("datasets is required for a Hugging Face dataset; install requirements.txt first") from exc

    yield from load_dataset(dataset_path, split=split)


def _normalise_key(value: Any) -> str | None:
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _read_builder_instances(path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as builder_file:
        for line_number, line in enumerate(builder_file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc

            sample_idx = _normalise_key(item.get("sample_idx"))
            instance_id = _normalise_key(item.get("instance_id"))
            if sample_idx is None and instance_id is None:
                raise ValueError(f"Builder record at {path}:{line_number} has neither sample_idx nor instance_id")
            user_content = next(
                (
                    message.get("content", "")
                    for message in item.get("messages", [])
                    if isinstance(message, dict) and message.get("role") == "user"
                ),
                "",
            )
            record = next((grouped[key] for key in (sample_idx, instance_id) if key in grouped), None)
            if record is None:
                record = {
                    "chunks": [],
                    "label_entries": [],
                    "sample_idx": sample_idx,
                    "instance_id": instance_id,
                }
                ordered.append(record)

            record["chunks"].append(user_content)
            record["label_entries"].append(item.get("entries", []))
            for key in (sample_idx, instance_id):
                if key is not None:
                    existing = grouped.get(key)
                    if existing is not None and existing is not record:
                        raise ValueError(f"Builder key {key!r} maps to multiple instances")
                    grouped[key] = record

    def sort_key(record: dict[str, Any]) -> tuple[int, Any]:
        sample_idx = record.get("sample_idx")
        if sample_idx is not None:
            try:
                return (0, int(sample_idx))
            except (TypeError, ValueError):
                return (1, str(sample_idx))
        return (2, ordered.index(record))

    ordered.sort(key=sort_key)
    return grouped, ordered


def _dataset_keys(item: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for field in ("instance_id", "sample_idx", "id", "idx"):
        key = _normalise_key(item.get(field))
        if key is not None and key not in keys:
            keys.append(key)
    return keys


def _dataset_prompt(item: dict[str, Any]) -> Any:
    for field in ("prompt", "messages", "conversation", "dialogue", "text"):
        value = item.get(field)
        if value:
            return value
    return None


def build_records(
    builder_path: Path,
    dataset_path: str,
    split: str,
    chunk_size: int,
    use_remain: bool,
    allow_positional_alignment: bool,
    include_sources: set[str] | None,
    exclude_sources: set[str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    keyed_instances, ordered_instances = _read_builder_instances(builder_path)
    dataset = list(_load_dataset(dataset_path, split))
    # Process every dataset row. Without an explicit match, the loop below
    # fails loudly instead of truncating the dataset or emitting an empty
    # prompt.
    max_samples = len(dataset)
    records: list[dict[str, Any]] = []
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"kept": 0, "skipped": 0, "qas": 0})

    for index, item in enumerate(dataset[:max_samples]):
        data_source = str(item.get("data_source", "unknown"))
        if include_sources is not None:
            keep = data_source in include_sources
        else:
            keep = data_source not in exclude_sources
        if not keep:
            stats[data_source]["skipped"] += 1
            continue

        stats[data_source]["kept"] += 1
        qa_list = _parse_questions(item.get("questions_and_answers", []))
        candidate_keys = _dataset_keys(item)
        builder_key = next((key for key in candidate_keys if key in keyed_instances), None)
        instance = keyed_instances.get(builder_key) if builder_key is not None else None
        if instance is None and allow_positional_alignment and index < len(ordered_instances):
            instance = ordered_instances[index]
        if instance is None:
            if not use_remain:
                raise ValueError(
                    f"No builder record matches dataset row {index} (keys={candidate_keys!r}). "
                    "Provide matching instance_id/sample_idx fields or use "
                    "--allow-positional-alignment for a verified legacy dataset."
                )
            prompt = _dataset_prompt(item)
            if prompt is None:
                raise ValueError(
                    f"Dataset row {index} has no builder match and no prompt/messages field for --use-remain"
                )
            instance = {"chunks": prompt, "label_entries": []}
        qa_chunks = [qa_list[pos : pos + chunk_size] for pos in range(0, len(qa_list), chunk_size)] or [[]]

        for qa_chunk in qa_chunks:
            stats[data_source]["qas"] += len(qa_chunk)
            records.append(
                {
                    "prompt": instance["chunks"],
                    "metadata": {
                        "instance_id": item.get("instance_id", item.get("sample_idx", index)),
                        "data_source": data_source,
                        "qa_list": qa_chunk,
                        "label_entries": instance["label_entries"],
                    },
                }
            )

    return records, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--builder-path", type=Path, default=Path("./outputs/memory_builder.jsonl"))
    parser.add_argument("--dataset-path", default="./datasets/Memalpha")
    parser.add_argument("--split", default="train")
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--use-remain", action="store_true")
    parser.add_argument(
        "--allow-positional-alignment",
        action="store_true",
        help="Allow row-order matching when the two input files have no shared ID field.",
    )
    parser.add_argument("--include-sources", nargs="*", default=None)
    parser.add_argument("--exclude-sources", nargs="*", default=sorted(DEFAULT_EXCLUDE_SOURCES))
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("./datasets/LocalMem-Training-Data/simplemem_rl_122b_qa_chunk10_filtered.jsonl"),
    )
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")

    records, stats = build_records(
        builder_path=args.builder_path,
        dataset_path=args.dataset_path,
        split=args.split,
        chunk_size=args.chunk_size,
        use_remain=args.use_remain,
        allow_positional_alignment=args.allow_positional_alignment,
        include_sources=set(args.include_sources) if args.include_sources is not None else None,
        exclude_sources=set(args.exclude_sources),
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved {len(records)} RL records to {args.output_path}")
    for data_source in sorted(stats):
        print(f"{data_source}: {stats[data_source]}")


if __name__ == "__main__":
    main()
