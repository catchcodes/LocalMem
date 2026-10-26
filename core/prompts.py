MINIMAL_JUDGE_PROMPT = """You are a strict information sufficiency evaluator.

Determine whether the retrieved memory contains sufficient information to answer the question correctly and with the level of detail requested.

# Question:
{query}

# Retrieved Memory Entries ({result_count}):
{context_str}

# Evaluation process:

1. Identify the essential information required by the question.
2. Check whether each required information element is explicitly supported by the retrieved entries.
3. Determine whether a correct answer can be produced using only the retrieved entries.

# Decision rules:

Return "complete" ONLY if:

* All essential information required by the question is present in the retrieved entries.
* The answer can be derived directly from the retrieved entries.
* No key entity, attribute, relationship, time, quantity, explanation, or other required detail is missing.

Return "incomplete" if:

* Any essential information is missing.
* The retrieved entries provide only partial coverage of the question.
* Important details are ambiguous, vague, or unsupported.
* Answering would require assumptions, inference beyond the evidence, or filling information gaps.

# Guidelines:

* Judge information sufficiency, not relevance.
* Partial answers are incomplete.
* Evidence must cover the scope requested by the question.
* Do not assume missing facts are true.
* Do NOT require more detail than the question asks for.
* Minor missing details that would not affect the correctness of the answer may be ignored.
* When uncertain, choose "incomplete".

# Return ONLY valid JSON:
```json
{{
    "assessment": "complete" | "incomplete",
    "reasoning": "<brief explanation>"
}}
```
"""


PLAN_ONLY_PROMPT = """You are a retrieval planner.

Analyze the user's question and produce a retrieval plan. Do NOT answer the question.

The plan drives a three-layer memory retriever. The memory store contains
self-contained statements in which every pronoun is resolved to an explicit name
and every time is an absolute date. Your outputs are consumed as follows:
- required_info -> dense semantic queries (matched against those statements)
- keywords      -> BM25 lexical search over the statement text
- persons / locations / entities / time_expression -> exact metadata filters

Question:
{query}

Think step by step:
1. Identify the minimal information required to answer the question correctly.
2. Decompose the question into independent information requirements.
3. Extract the retrieval signals for the semantic, keyword, and structured layers.

Guidelines

### required_info

- List only the information explicitly required by the question.
- Each item is ONE independent information requirement.
- Make each item self-contained: use the explicit entity/person names from the
  question and NEVER use pronouns (he, she, it, they, this). The item is embedded
  and matched against fully disambiguated memory statements, so it must carry its
  own context.
- Describe the information need as the fact you expect to find, not a keyword list.
- Keep each item to one short phrase; produce at most 4 items.
- Do NOT include information that is merely helpful but unnecessary.
- Do NOT infer facts not mentioned in the question.

Examples:

Question:
When and why did Alice move to London?

required_info:
- The date when Alice moved to London
- The reason why Alice moved to London

----------------------------

Question:
Did Tom graduate after transferring universities?

required_info:
- Whether Tom transferred universities
- Whether Tom graduated
- The time order between Tom's university transfer and Tom's graduation

### keywords

Lexical terms for BM25 search over the memory statements.

- Include the important nouns, verbs, and domain terms from the question.
- Prefer the original wording likely to appear verbatim in the memory.
- Do NOT include stop words.
- Do NOT generate synonyms or rephrasings.

### persons

All person names explicitly mentioned, written as they appear in the question
(used for exact substring metadata matching). Empty list if none.

### locations

All locations explicitly mentioned. Empty list if none.
Note: only the first location is applied as a filter, so list the most relevant
location first.

### time_expression

A single natural-language temporal expression from the question (a downstream
parser converts it to an absolute date range). Return null if none exists.

Examples: "last summer", "in 2022", "March 15", "two weeks ago".

### entities

All explicitly mentioned named entities (organizations, products, events, etc.),
written as they appear in the question. Do NOT infer entities that are not
explicitly mentioned. Empty list if none.

Return ONLY valid JSON:

```json
{{
  "required_info": [
    "..."
  ],
  "keywords": [
    "..."
  ],
  "persons": [
    "..."
  ],
  "locations": [
    "..."
  ],
  "time_expression": null,
  "entities": [
    "..."
  ]
}}
```
"""


GAP_PLAN_PROMPT = """You are a retrieval gap planner.

The previous retrieval did NOT fully answer the user's question. Your job is to
identify ONLY the information that is still missing, so it can be re-queried.

Each missing item you output is embedded as a dense semantic query against a
memory store of self-contained statements (pronouns resolved, absolute dates).

Question:
{query}

Do NOT answer the question.
Do NOT repeat information already supported by the retrieved memory.
Do NOT use external knowledge.

All information requirements for this question:
{required_info}

Information needs already attempted in earlier retrieval:
{searched_required_info}

Retrieved Memory ({result_count} entries):
{context_str}

Your task:

Determine which required information is NOT sufficiently supported by the
retrieved memory.

Guidelines:

- Compare each required information item against the retrieved memory.
- Include an item ONLY if it is still missing or unsupported by the memory.
- Do NOT include information that is already sufficiently supported.
- Make each item self-contained: use explicit entity/person names and NO pronouns,
  so it works as a standalone semantic query.
- Each item is ONE independent information requirement, phrased as the fact you
  expect to find (a short phrase, not a keyword list).
- Do NOT output synonyms or rephrasings of the already-attempted needs listed
  above; if a need was already searched and still has no support, the memory does
  not contain it.
- Do NOT infer facts beyond the retrieved memory.
- If all required information is already supported, return an empty list.

Return ONLY valid JSON:
```json
{{
  "missing_information": [
    "..."
  ]
}}
```
"""
