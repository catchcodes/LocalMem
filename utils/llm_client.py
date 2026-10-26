"""
LLM Client - Handles all LLM interactions
"""

import asyncio
import json
import re
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI


class LLMClient:
    """
    Unified LLM client interface
    """

    def __init__(
        self,
        config,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        use_streaming: Optional[bool] = None,
    ):
        # OpenAI-compatible local servers still require a non-empty SDK value
        # even when they do not authenticate requests. This placeholder is not
        # a credential; use OPENAI_API_KEY for hosted services.
        self.api_key = api_key or config.OPENAI_API_KEY or "not-required"
        self.model = model or config.LLM_MODEL
        if base_url is not None:
            self.base_url = base_url
        else:
            self.base_url = config.OPENAI_BASE_URL
        self.enable_thinking = enable_thinking if enable_thinking is not None else config.ENABLE_THINKING
        self.use_streaming = use_streaming if use_streaming is not None else config.USE_STREAMING

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=3600,
        )

        self._input_tokens: int = 0
        self._output_tokens: int = 0
        self._counter_lock = threading.Lock()

    def reset_token_counters(self):
        with self._counter_lock:
            self._input_tokens = 0
            self._output_tokens = 0

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        response_format: Optional[Dict[str, str]] = None,
        max_retries: int = 3,
        role: str = "default",
    ) -> Tuple[str, Any]:
        """
        Standard chat completion with optional thinking mode and retry mechanism

        role: Label identifying the caller for token-usage logging.
        """
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": 1,
            "seed": 42,
        }

        # Provider-specific fields are accepted by local vLLM/SGLang servers
        # but rejected by the hosted OpenAI API. Keep the portable request
        # body clean whenever the configured endpoint is a hosted OpenAI URL.
        hosted_openai = self.base_url and "api.openai.com" in self.base_url.lower()
        if not hosted_openai:
            kwargs["extra_body"] = {"top_k": 1, "use_beam_search": False}

        if response_format:
            kwargs["response_format"] = response_format

        if self.base_url and "deepseek" in self.base_url:
            kwargs.setdefault("extra_body", {})["thinking"] = {"type": "disabled"}
        elif self.base_url and "rcouyi" in self.base_url:
            kwargs["extra_body"] = {}
        else:
            if self.use_streaming and self.enable_thinking and not response_format:
                kwargs.setdefault("extra_body", {})["enable_thinking"] = True
            else:
                kwargs.setdefault("extra_body", {})["enable_thinking"] = False
        # Retry mechanism
        last_exception = None
        for attempt in range(max_retries):
            try:
                # Use streaming if configured
                if self.use_streaming:
                    kwargs["stream"] = True
                    return self._handle_streaming_response(**kwargs), self._empty_usage()
                else:
                    response = self.client.chat.completions.create(**kwargs)
                    # time.sleep(1)
                    usage = response.usage or self._empty_usage()
                    if usage:
                        with self._counter_lock:
                            self._input_tokens += getattr(usage, "prompt_tokens", 0) or 0
                            self._output_tokens += getattr(usage, "completion_tokens", 0) or 0
                    return response.choices[0].message.content, usage

                # kwargs["stream"] = True

            except Exception as e:
                last_exception = e
                if attempt < max_retries - 1:
                    import time

                    wait_time = 2**attempt  # Exponential backoff: 1s, 2s, 4s
                    print(f"LLM API call failed (attempt {attempt + 1}/{max_retries}): {e}")
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"LLM API call failed after {max_retries} attempts: {e}")
                    print(f"LLM call role={role} failed; request content was omitted from logs")

        # If all retries failed, raise the last exception
        if last_exception is not None:
            raise last_exception
        raise RuntimeError("LLM completion failed without an exception")

    @staticmethod
    def _empty_usage() -> Any:
        return SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0)

    def _handle_streaming_response(self, **kwargs) -> str:
        """
        Handle streaming response and collect full content
        """
        full_content = []
        stream = self.client.chat.completions.create(**kwargs)

        # for chunk in stream:
        #     if chunk.choices is not None:
        #         print(chunk.choices[0].delta.content)

        for chunk in stream:
            # fix list index out of range
            if len(chunk.choices) > 0 and chunk.choices[0].delta.content is not None:
                content = chunk.choices[0].delta.content
                full_content.append(content)
                # Optional: print streaming content in real-time
        print()
        return "".join(full_content)

    def extract_json(self, text: str) -> Any:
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
                        json_str = self._clean_json_string(json_str)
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
                    json_str = self._clean_json_string(json_str)
                    try:
                        return json.loads(json_str)
                    except json.JSONDecodeError:
                        pass

        # Try finding balanced JSON object/array by scanning for { or [
        for start_char in ["{", "["]:
            result = self._extract_balanced_json(text, start_char)
            if result is not None:
                return result

        # Last resort: try to find any JSON-like structure and clean it
        for start_char in ["{", "["]:
            start_idx = text.find(start_char)
            if start_idx != -1:
                # Extract a large chunk and try to parse
                chunk = text[start_idx:]
                cleaned = self._clean_json_string(chunk)
                try:
                    return json.loads(cleaned)
                except json.JSONDecodeError:
                    pass

        raise ValueError(f"Failed to extract valid JSON from response. text: {text}...")

    def extract_json_v2(self, text: str) -> Any:
        """
        Extract JSON with nested-block support, incomplete-block filtering, and reverse search.
        """
        if not text or not text.strip():
            raise ValueError("Empty response received")

        text = text.strip()

        # 1. Remove common LLM response prefixes.
        common_prefixes = [
            "Here's the JSON:",
            "Here is the JSON:",
            "The JSON is:",
            "JSON:",
            "Result:",
            "Output:",
            "Answer:",
        ]
        temp_text = text
        for prefix in common_prefixes:
            if temp_text.lower().startswith(prefix.lower()):
                temp_text = temp_text[len(prefix) :].strip()

        # 2. Try parsing the response directly.
        try:
            return json.loads(temp_text)
        except json.JSONDecodeError:
            pass

        # 3. Extract Markdown code blocks, with or without a JSON language tag.
        # Try blocks in reverse order; the final answer is usually last.
        blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        for block in reversed(blocks):
            result = self._try_parse(block)
            if result is not None:
                return result

        # 4. Search for balanced braces or brackets.
        # Prefer the last matching pair.
        for start_char in ["{", "["]:
            # Search for opening delimiters in reverse order.
            last_idx = text.rfind(start_char)
            while last_idx != -1:
                result = self._extract_balanced_json(text[last_idx:], start_char)
                if result is not None:
                    return result
                # If this delimiter fails, try the preceding opening delimiter.
                last_idx = text.rfind(start_char, 0, last_idx)

        raise ValueError(f"Failed to extract valid JSON from response. text length: {len(text)}")

    def _try_parse(self, json_str: str) -> Optional[Any]:
        """Clean the candidate and attempt to parse it."""
        json_str = json_str.strip()
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            cleaned = self._clean_json_string(json_str)
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                return None

    async def generate_async(
        self,
        system: str,
        user: str,
        temperature: float = 0,
        max_tokens: int = 4096,
    ) -> str:
        """Async text generation."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        for attempt in range(3):
            try:
                response = await asyncio.to_thread(self.client.chat.completions.create, **kwargs)
                content = response.choices[0].message.content
                if content is None:
                    return ""
                return content.strip()
            except Exception as e:
                if attempt < 2:
                    await asyncio.sleep(2**attempt)
                else:
                    raise e
        return ""

    async def judge_yes_no_async(self, prompt: str) -> Tuple[bool, str]:
        """Async yes/no judge. Returns (correct, raw_response)."""
        raw = await self.generate_async(system="", user=prompt, temperature=0)
        return self._parse_yes_no_judgment(raw), raw

    def _parse_yes_no_judgment(self, text: str) -> bool:
        """Extract the final yes/no verdict from judge output."""
        text = text.strip()
        if not text:
            return False

        after_cot = re.split(r"</judge_thinking>|</thinking>", text, flags=re.IGNORECASE)
        verdict_region = after_cot[-1].strip() if after_cot else text
        verdict_lines = [line.strip().lower() for line in verdict_region.splitlines() if line.strip()]

        for line in reversed(verdict_lines):
            if line == "yes":
                return True
            if line == "no":
                return False

        token_matches = re.findall(r"\b(yes|no)\b", verdict_region.lower())
        if token_matches:
            return token_matches[-1] == "yes"

        return text.lower().startswith("yes")

    def _clean_json_string(self, json_str: str) -> str:
        """
        Clean common issues in JSON strings from LLM output
        """
        # Remove trailing commas before } or ]
        import re

        json_str = re.sub(r",(\s*[}\]])", r"\1", json_str)

        # Remove comments (// and /* */)
        json_str = re.sub(r"//.*?$", "", json_str, flags=re.MULTILINE)
        json_str = re.sub(r"/\*.*?\*/", "", json_str, flags=re.DOTALL)

        json_str = re.sub(r"[\x00-\x1F\x7F]", "", json_str)

        return json_str.strip()

    def _extract_balanced_json(self, text: str, start_char: str) -> Any:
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
                        cleaned = self._clean_json_string(json_str)
                        try:
                            return json.loads(cleaned)
                        except json.JSONDecodeError:
                            # Continue searching for next occurrence
                            break

        return None
