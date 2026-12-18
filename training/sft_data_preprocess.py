"""Convert memory-builder JSONL records into a Slime SFT parquet file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_records(input_path: Path) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    skipped = 0

    with input_path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {input_path}:{line_number}") from exc

            messages = item.get("messages")
            response = item.get("response")
            if not isinstance(messages, list) or not response:
                skipped += 1
                continue

            normalized_messages = [dict(message) for message in messages if isinstance(message, dict)]
            if not normalized_messages:
                skipped += 1
                continue
            normalized_messages.append({"role": "assistant", "content": str(response)})
            records.append({"messages": normalized_messages})

    return records, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-path",
        type=Path,
        default=Path("./datasets/memory_builder_dsv4pro_all.jsonl"),
        help="Memory-builder JSONL produced by the extraction rollout.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("./datasets/LocalMem-Training-Data/simplemem_memory_builder_sft_dsv4pro_all_clean.parquet"),
        help="Output parquet path consumed by localmem_sft.sh.",
    )
    args = parser.parse_args()

    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit("pandas is required; install requirements.txt first") from exc

    records, skipped = build_records(args.input_path)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(args.output_path, index=False)
    print(f"Saved {len(records)} SFT records to {args.output_path}; skipped {skipped}")


if __name__ == "__main__":
    main()
