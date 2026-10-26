"""
Answer Generator - Final synthesis from retrieved contexts

Section 3.3: Intent-Aware Retrieval Planning
Generates answers from the merged context C_q after multi-view retrieval
"""

from typing import List

from models.memory_entry import MemoryEntry
from utils.llm_client import LLMClient


class AnswerGenerator:
    """
    Answer Generator - Synthesis from retrieved memory units (Section 3.3)

    Generates answers from C_q = R_sem ∪ R_lex ∪ R_sym
    """

    def __init__(self, config, llm_client: LLMClient):
        self.config = config
        self.llm_client = llm_client

    def generate_answer(
        self,
        query: str,
        contexts: List[MemoryEntry],
        system_prompt: str = None,
        allow_no_context: bool = False,
    ) -> str:
        """
        Generate answer

        Args:
        - query: User question
        - contexts: List of retrieved relevant MemoryEntry
        - system_prompt: Optional system prompt override
        - allow_no_context: If True, generate answer from LLM knowledge alone
                           (used for SKIP route where memory is not needed)

        Returns:
        - Generated answer (concise phrase)
        """

        if not contexts:
            if allow_no_context:
                return self._generate_without_context(query, system_prompt)
            return "No relevant information found"

        default_system_prompt = "You are a professional Q&A assistant. Extract concise answers from context. You must output valid JSON format."
        if system_prompt is None:
            system_prompt = default_system_prompt

        context_str = self._format_contexts(contexts)

        # Build prompt
        prompt = self._build_answer_prompt(query, context_str)

        # Call LLM to generate answer
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        # Retry up to 3 times
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Use JSON format if configured
                response_format = None
                if hasattr(self.config, "USE_JSON_FORMAT") and self.config.USE_JSON_FORMAT:
                    response_format = {"type": "json_object"}

                response, usage = self.llm_client.chat_completion(
                    messages, temperature=0.1, response_format=response_format
                )
                print(f"Answer cost: {usage.prompt_tokens}input tokens, {usage.completion_tokens}output tokens.")

                # Parse JSON response
                result = self.llm_client.extract_json_v2(response)
                # Return the answer from JSON
                return result.get("answer", response.strip())

            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Answer generation attempt {attempt + 1}/{max_retries} failed: {e}. Retrying...")
                else:
                    print(f"Warning: Failed to parse JSON response after {max_retries} attempts: {e}")
                    # Fallback to raw response
                    if "response" in locals():
                        return response.strip()
                    else:
                        return "Failed to generate answer"

    def _format_contexts(self, contexts: List[MemoryEntry]) -> str:
        """
        Format contexts to readable text, plus any on-demand visual
        observations appended as separately-labeled, sourced evidence
        (Plan_v3.md Phase 2 §2⑤: "Answer receives question + relevant
        memories + necessary captions + visual observations for the
        question + source IDs").
        """
        formatted = []
        for i, entry in enumerate(contexts, 1):
            parts = [f"[Context {i}]"]
            parts.append(f"Content: {entry.lossless_restatement}")

            if entry.timestamp:
                parts.append(f"Time: {entry.timestamp}")

            if entry.location:
                parts.append(f"Location: {entry.location}")

            if entry.persons:
                parts.append(f"Persons: {', '.join(entry.persons)}")

            if entry.entities:
                parts.append(f"Related Entities: {', '.join(entry.entities)}")

            if entry.topic:
                parts.append(f"Topic: {entry.topic}")

            formatted.append("\n".join(parts))

        return "\n\n".join(formatted)

    def _build_answer_prompt(self, query: str, context_str: str) -> str:
        """
        Build answer generation prompt
        """
        return f"""
Answer the user's question based on the provided context.

User Question: {query}

Relevant Context:
{context_str}

Requirements:
1. First, think through the reasoning process
2. Then provide a very CONCISE answer (short phrase about core information)
3. Answer must be based ONLY on the provided context
4. All dates in the response must be formatted as 'DD Month YYYY' but you can output more or less details if needed
5. Return your response in JSON format

Output Format:
```json
{{
  "reasoning": "Brief explanation of your thought process",
  "answer": "Concise answer in a short phrase"
}}
```

Example:
Question: "When will they meet?"
Context: "Alice suggested meeting Bob at 2025-11-16T14:00:00..."

Output:
```json
{{
  "reasoning": "The context explicitly states the meeting time as 2025-11-16T14:00:00",
  "answer": "16 November 2025 at 2:00 PM"
}}
```

Now answer the question. Return ONLY the JSON, no other text.
"""

    def _generate_without_context(self, query: str, system_prompt: str = None) -> str:
        """
        Generate answer using LLM knowledge alone (SKIP route).

        No memory context is provided; the LLM answers from its own knowledge.
        """
        if system_prompt is None:
            system_prompt = "You are a professional Q&A assistant. Answer questions concisely using your own knowledge. You must output valid JSON format."

        prompt = f"""Answer the following question using your own knowledge.

Question: {query}

Requirements:
1. Provide a very CONCISE answer (short phrase about core information)
2. If you are unsure, state so honestly
3. Return your response in JSON format

Output Format:
```json
{{
  "reasoning": "Brief explanation of your thought process",
  "answer": "Concise answer in a short phrase"
}}
```

Now answer the question. Return ONLY the JSON, no other text."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response_format = None
                if hasattr(self.config, "USE_JSON_FORMAT") and self.config.USE_JSON_FORMAT:
                    response_format = {"type": "json_object"}

                response, usage = self.llm_client.chat_completion(
                    messages, temperature=0.1, response_format=response_format
                )
                print(
                    f"Answer (no-context) cost: {usage.prompt_tokens}input tokens, {usage.completion_tokens}output tokens."
                )

                result = self.llm_client.extract_json(response)
                return result.get("answer", response.strip())

            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Answer (no-context) attempt {attempt + 1}/{max_retries} failed: {e}. Retrying...")
                else:
                    print(f"Warning: Failed to parse JSON response after {max_retries} attempts: {e}")
                    if "response" in locals():
                        return response.strip()
                    else:
                        return "Failed to generate answer"
