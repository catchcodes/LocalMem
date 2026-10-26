import json
import re
from typing import Any, List

from models.memory_entry import MemoryEntry


def clean_json_string(json_str: str) -> str:
    """
    Clean common issues in JSON strings from LLM output
    """
    # Remove trailing commas before } or ]
    json_str = re.sub(r",(\s*[}\]])", r"\1", json_str)

    # Remove comments (// and /* */)
    json_str = re.sub(r"//.*?$", "", json_str, flags=re.MULTILINE)
    json_str = re.sub(r"/\*.*?\*/", "", json_str, flags=re.DOTALL)

    return json_str.strip()


class JSONParseError(ValueError):
    """Raised when no valid JSON structure can be extracted from the text."""


def extract_json_strict(text: str) -> Any:
    """
    Like extract_json, but distinguishes a valid JSON result (including a
    legitimate empty array) from an extraction failure: on failure it raises
    JSONParseError instead of silently returning [].
    """
    value, ok = _extract_json_with_status(text)
    if not ok:
        raise JSONParseError("Failed to extract valid JSON from response")
    return value


def _extract_json_with_status(text: str) -> tuple[Any, bool]:
    """
    Same extraction logic as extract_json, but reports whether the returned
    [] denotes a successfully parsed empty array (True) or a failure to find
    any JSON structure (False).
    """
    if not text or not text.strip():
        return [], False

    text = text.strip()

    common_prefixes = [
        "Here's the JSON:",
        "Here is the JSON:",
        "The JSON is:",
        "JSON:",
        "Result:",
        "Output:",
        "Answer:",
    ]
    for prefix in common_prefixes:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix) :].strip()

    # Try direct parsing first
    try:
        return json.loads(text), True
    except json.JSONDecodeError:
        pass

    # Try extracting JSON from ```json ... ``` block
    if "```json" in text.lower():
        start_marker = "```json"
        start_idx = text.lower().find(start_marker)
        if start_idx != -1:
            start = start_idx + len(start_marker)
            end = text.find("```", start)
            if end != -1:
                json_str = text[start:end].strip()
                try:
                    return json.loads(json_str), True
                except json.JSONDecodeError:
                    json_str = clean_json_string(json_str)
                    try:
                        return json.loads(json_str), True
                    except json.JSONDecodeError:
                        pass

    # Try extracting from generic ``` ... ``` code block
    if "```" in text:
        start = text.find("```") + 3
        newline = text.find("\n", start)
        if newline != -1 and newline - start < 20:
            start = newline + 1
        end = text.find("```", start)
        if end != -1:
            json_str = text[start:end].strip()
            try:
                return json.loads(json_str), True
            except json.JSONDecodeError:
                json_str = clean_json_string(json_str)
                try:
                    return json.loads(json_str), True
                except json.JSONDecodeError:
                    pass

    # Try finding balanced JSON object/array by scanning for { or [
    for start_char in ["{", "["]:
        result = extract_balanced_json(text, start_char)
        if result is not None:
            return result, True

    # Last resort: try to find any JSON-like structure and clean it
    for start_char in ["{", "["]:
        start_idx = text.find(start_char)
        if start_idx != -1:
            chunk = text[start_idx:]
            cleaned = clean_json_string(chunk)
            try:
                return json.loads(cleaned), True
            except json.JSONDecodeError:
                pass

    return [], False


def extract_balanced_json(text: str, start_char: str) -> Any:
    """
    Extract a balanced JSON object or array starting with start_char
    """
    end_char = "}" if start_char == "{" else "]"
    start_idx = text.find(start_char)

    if start_idx == -1:
        return None

    # Track depth to find matching closing bracket
    depth = 0
    in_string = False
    escape_next = False

    for i in range(start_idx, len(text)):
        char = text[i]

        # Handle string escaping
        if escape_next:
            escape_next = False
            continue

        if char == "\\":
            escape_next = True
            continue

        # Handle strings (don't count brackets inside strings)
        if char == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        # Count depth
        if char == start_char:
            depth += 1
        elif char == end_char:
            depth -= 1
            if depth == 0:
                json_str = text[start_idx : i + 1]
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    # Try cleaning and parsing again
                    cleaned = clean_json_string(json_str)
                    try:
                        return json.loads(cleaned)
                    except json.JSONDecodeError:
                        # Continue searching for next occurrence
                        break

    return None


def extract_json(text: str) -> Any:
    """
    Extract JSON from LLM response with robust parsing
    Supports multiple formats:
    1. Pure JSON
    2. ```json ... ```
    3. ``` ... ``` (generic code block)
    4. JSON embedded in text with common prefixes
    5. Multiple JSON objects (returns first valid one)
    """
    if not text or not text.strip():
        raise ValueError("Empty response received")

    text = text.strip()

    # Remove common LLM prefixes/suffixes
    common_prefixes = [
        "Here's the JSON:",
        "Here is the JSON:",
        "The JSON is:",
        "JSON:",
        "Result:",
        "Output:",
        "Answer:",
    ]
    for prefix in common_prefixes:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix) :].strip()

    # Try direct parsing first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting JSON from ```json ... ``` block
    if "```json" in text.lower():
        # Case insensitive search for ```json
        start_marker = "```json"
        start_idx = text.lower().find(start_marker)
        if start_idx != -1:
            start = start_idx + len(start_marker)
            # Find the closing ```
            end = text.find("```", start)
            if end != -1:
                json_str = text[start:end].strip()
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    # Try to clean up common issues
                    json_str = clean_json_string(json_str)
                    try:
                        return json.loads(json_str)
                    except json.JSONDecodeError:
                        pass

    # Try extracting from generic ``` ... ``` code block
    if "```" in text:
        start = text.find("```") + 3
        # Skip language identifier if present
        newline = text.find("\n", start)
        if newline != -1 and newline - start < 20:
            start = newline + 1
        end = text.find("```", start)
        if end != -1:
            json_str = text[start:end].strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                # Try to clean up
                json_str = clean_json_string(json_str)
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    pass

    # Try finding balanced JSON object/array by scanning for { or [
    for start_char in ["{", "["]:
        result = extract_balanced_json(text, start_char)
        if result is not None:
            return result

    # Last resort: try to find any JSON-like structure and clean it
    for start_char in ["{", "["]:
        start_idx = text.find(start_char)
        if start_idx != -1:
            # Extract a large chunk and try to parse
            chunk = text[start_idx:]
            cleaned = clean_json_string(chunk)
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                pass

    print(f"Failed to extract valid JSON from response. text: {text}")
    return []


def parse_llm_response(
    response: str,
    strict: bool = False,
) -> List[MemoryEntry]:
    if strict:
        data = extract_json_strict(response)
        if not isinstance(data, list):
            raise JSONParseError("Response JSON is not a list of entries")
    else:
        data = extract_json(response)
        if not isinstance(data, list):
            # Return an empty list so training can continue.
            print("Failed to extract valid JSON from response, data is not a list")
            return []

    entries = []
    for item in data:
        if not isinstance(item, dict):
            continue

        if "lossless_restatement" not in item or not item["lossless_restatement"]:
            continue

        if not isinstance(item["lossless_restatement"], str):
            item["lossless_restatement"] = str(item["lossless_restatement"])

        # Validate types and convert values safely.

        # Handle List[str] fields.
        keywords = item.get("keywords", [])
        if not isinstance(keywords, list):
            keywords = [str(keywords)] if keywords else []
        keywords = [str(k) for k in keywords if k is not None]

        persons = item.get("persons", [])
        if not isinstance(persons, list):
            persons = [str(persons)] if persons else []
        persons = [str(p) for p in persons if p is not None]

        entities = item.get("entities", [])
        if not isinstance(entities, list):
            entities = [str(entities)] if entities else []
        entities = [str(e) for e in entities if e is not None]

        # Handle Optional[str] fields.
        timestamp = item.get("timestamp")
        if timestamp is not None and not isinstance(timestamp, str):
            timestamp = str(timestamp)

        location = item.get("location")
        if location is not None and not isinstance(location, str):
            location = str(location)

        topic = item.get("topic")
        if topic is not None and not isinstance(topic, str):
            topic = str(topic)

        # Create a MemoryEntry.
        try:
            entry = MemoryEntry(
                lossless_restatement=item["lossless_restatement"],
                keywords=keywords,
                timestamp=timestamp,
                location=location,
                persons=persons,
                entities=entities,
                topic=topic,
            )
            entries.append(entry)
        except Exception as e:
            # Catch Pydantic validation errors so one invalid entry does not interrupt processing.
            print(f"Failed to parse entry: {e}")
            continue

    return entries
