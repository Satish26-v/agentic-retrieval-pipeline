"""The retrieval agent: a bounded tool-calling loop.

The agent never answers from memory. Its loop is:

    decide -> (tool call -> observe)* -> final answer

with two tools:

* ``search_corpus(query, k)`` — similarity search over the corpus;
* ``get_document(doc_id)`` — pull every chunk of one document when a
  search hit needs more context.

The loop is bounded (``max_steps``) and every step is recorded in a
trace, because an agent you cannot inspect is an agent you cannot
debug. ``RuleBasedDecider`` drives the loop deterministically offline;
``OpenAIDecider`` is the production driver, using the model's native
tool calling with the same tool definitions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

from .embeddings import Embedder, tokenize
from .store import SearchResult, VectorStore

ABSTAIN_ANSWER = (
    "I don't have enough information in the documentation to answer that."
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict


@dataclass(frozen=True)
class FinalAnswer:
    text: str


class Decider(Protocol):
    def decide(self, question: str, observations: list[str]) -> ToolCall | FinalAnswer: ...


@dataclass
class Tool:
    name: str
    description: str
    run: Callable[[dict], str]


@dataclass
class AgentResult:
    answer: str
    sources: list[str]  # doc ids the answer is grounded in
    trace: list[dict] = field(default_factory=list)
    tool_calls: int = 0


class RetrievalAgent:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        decider: Decider,
        max_steps: int = 5,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.decider = decider
        self.max_steps = max_steps
        self.last_results: list[SearchResult] = []
        self.tools: dict[str, Tool] = {
            "search_corpus": Tool(
                name="search_corpus",
                description="Search the document corpus by similarity. "
                "Args: query (string), k (int, default 4).",
                run=self._search_corpus,
            ),
            "get_document": Tool(
                name="get_document",
                description="Fetch all chunks of one document by doc_id.",
                run=self._get_document,
            ),
        }

    # -- tools ---------------------------------------------------------
    def _search_corpus(self, args: dict) -> str:
        results = self.store.search(
            str(args["query"]), self.embedder, k=int(args.get("k", 4))
        )
        self.last_results = results
        if not results:
            return "No results."
        return "\n".join(
            f"[{r.chunk.doc_id}] (score {r.score:.2f}) {r.chunk.text}" for r in results
        )

    def _get_document(self, args: dict) -> str:
        chunks = self.store.get_document_chunks(str(args["doc_id"]))
        if not chunks:
            return f"No document with id {args['doc_id']}."
        return "\n".join(c.text for c in chunks)

    # -- loop ----------------------------------------------------------
    def run(self, question: str) -> AgentResult:
        observations: list[str] = []
        trace: list[dict] = []
        sources: list[str] = []
        calls = 0
        for _ in range(self.max_steps):
            decision = self.decider.decide(question, observations)
            if isinstance(decision, FinalAnswer):
                trace.append({"step": "final", "answer": decision.text[:200]})
                return AgentResult(decision.text, sources, trace, calls)
            tool = self.tools.get(decision.name)
            if tool is None:
                observations.append(f"Unknown tool: {decision.name}")
                trace.append({"step": "error", "detail": f"unknown tool {decision.name}"})
                continue
            calls += 1
            output = tool.run(decision.arguments)
            observations.append(f"{decision.name}: {output}")
            trace.append(
                {"step": "tool", "tool": decision.name, "arguments": decision.arguments}
            )
            if decision.name == "search_corpus":
                sources = [r.chunk.doc_id for r in self.last_results]
        # Step budget exhausted: answer from whatever was observed, or abstain.
        text = _compose_answer(question, observations) if observations else ABSTAIN_ANSWER
        trace.append({"step": "final", "answer": text[:200], "note": "step budget"})
        return AgentResult(text, sources, trace, calls)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


def _compose_answer(question: str, observations: list[str]) -> str:
    """Deterministic extractive composition from tool observations.

    The production agent's LLM writes the final answer over the same
    observations; this composer is the offline stand-in: pick the
    observed sentences most relevant to the question, abstain if none
    are.
    """
    q_tokens = set(tokenize(question))
    best: list[tuple[int, str]] = []
    for obs in observations:
        # Remove tool-call framing: the "tool_name:" lead-in and the
        # "[doc-id] (score ..)" markers search results carry.
        text = re.sub(r"^\w+:\s*", "", obs)
        text = re.sub(r"\[[^\]]+\]\s*\(score [^)]+\)\s*", "", text)
        for sentence in _sentences(text):
            overlap = len(q_tokens & set(tokenize(sentence)))
            if overlap >= 2:
                best.append((overlap, sentence))
    if not best:
        return ABSTAIN_ANSWER
    best.sort(key=lambda item: -item[0])
    chosen: list[str] = []
    for _, sentence in best:
        if sentence not in chosen:
            chosen.append(sentence)
        if len(chosen) >= 3:
            break
    return " ".join(chosen)


class RuleBasedDecider:
    """Offline driver: search once with the question, then answer."""

    def decide(self, question: str, observations: list[str]) -> ToolCall | FinalAnswer:
        if not observations:
            return ToolCall("search_corpus", {"query": question, "k": 4})
        return FinalAnswer(_compose_answer(question, observations))


class OpenAIDecider:  # pragma: no cover - needs API key at runtime
    """Production driver: OpenAI tool calling over the same two tools."""

    SYSTEM = (
        "You are a support agent. You must search the corpus before "
        "answering, and answer only from what the tools return. If the "
        "tools return nothing relevant, say you don't have enough "
        "information."
    )

    def __init__(self, tools_schema: list[dict], model: str = "gpt-4o-mini") -> None:
        try:
            import openai  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "OpenAIDecider needs the 'openai' package: pip install openai"
            ) from exc
        import os

        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = openai.OpenAI()
        self._tools = tools_schema
        self.model = model
        self._messages: list[dict] = []

    def decide(self, question: str, observations: list[str]) -> ToolCall | FinalAnswer:
        if not self._messages:
            self._messages = [
                {"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": question},
            ]
        elif observations:
            self._messages.append({"role": "user", "content": observations[-1]})
        resp = self._client.chat.completions.create(
            model=self.model, messages=self._messages, tools=self._tools
        )
        msg = resp.choices[0].message
        if msg.tool_calls:
            call = msg.tool_calls[0]
            import json

            return ToolCall(call.function.name, json.loads(call.function.arguments))
        return FinalAnswer(msg.content or ABSTAIN_ANSWER)


def openai_tools_schema() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "search_corpus",
                "description": "Search the document corpus by similarity.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "default": 4},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_document",
                "description": "Fetch all chunks of one document by doc_id.",
                "parameters": {
                    "type": "object",
                    "properties": {"doc_id": {"type": "string"}},
                    "required": ["doc_id"],
                },
            },
        },
    ]
