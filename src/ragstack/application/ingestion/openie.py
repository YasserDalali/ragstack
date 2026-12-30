"""OpenIE as HippoRAG 2 does it: one LLM call lists the named entities of a passage, a second writes
RDF-style triples that use them. Prompts follow the reference implementation; the one-shot example is ours."""

from __future__ import annotations

import json
import logging
from typing import Any

from ragstack.application.observer import Observer, usage
from ragstack.domain.ports import LLM, ChatMessage, Triple
from ragstack.domain.services.graph import normalize_phrase

log = logging.getLogger(__name__)

_PARAGRAPH = (
    "Radio City is India's first private FM radio station and was started on 3 July 2001. "
    "It plays Hindi, English and regional songs."
)
_ENTITIES = {"named_entities": ["Radio City", "India", "3 July 2001", "Hindi", "English"]}
_TRIPLES = {
    "triples": [
        ["Radio City", "is", "private FM radio station"],
        ["Radio City", "located in", "India"],
        ["Radio City", "started on", "3 July 2001"],
        ["Radio City", "plays songs in", "Hindi"],
        ["Radio City", "plays songs in", "English"],
    ]
}
_NER_SYSTEM = (
    "Your task is to extract named entities from the given paragraph. Respond with a JSON list of entities."
)
_TRIPLE_SYSTEM = (
    "Your task is to construct an RDF (Resource Description Framework) graph from the given passages and "
    "named entity lists. Respond with a JSON list of triples, with each triple representing a relationship "
    "in the RDF graph. Each triple should contain at least one, but preferably two, of the named entities "
    "in the list. Clearly resolve pronouns to their specific names."
)


def json_object(text: str) -> dict[str, Any]:
    """Every top-level JSON object in a reply, merged. Models add prose, wrap in code fences, or answer with
    two objects in a row (the entity list, then the triples); all of those parse."""
    decoder = json.JSONDecoder()
    merged: dict[str, Any] = {}
    i = text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            merged.update(obj)
        i = text.find("{", end)
    return merged


def _entities(text: str) -> list[str]:
    """The entity list: under its key, or bare, since the prompt asks for "a JSON list"."""
    found = json_object(text).get("named_entities")
    if found is None and "[" in text:
        try:
            found, _ = json.JSONDecoder().raw_decode(text, text.index("["))
        except ValueError:
            return []
    return [str(e) for e in found if isinstance(e, str)] if isinstance(found, list) else []


def _triple_rows(text: str) -> list[Any] | None:
    """The list of triples. Of a reply that was cut off, the rows that arrived whole; None without any."""
    rows = json_object(text).get("triples")
    if isinstance(rows, list):
        return rows
    decoder, whole = json.JSONDecoder(), []
    at = text.find("[", text.find('"triples"')) + 1 if '"triples"' in text else 0
    while at > 0 and (at := text.find("[", at)) != -1:
        try:
            row, at = decoder.raw_decode(text, at)
        except ValueError:
            break
        whole.append(row)
    return whole or None


def _clean(text: str) -> str:
    """Without what Postgres cannot store: NUL and lone surrogates, both legal in JSON strings."""
    return text.replace("\0", "").encode("utf-8", "ignore").decode().strip()


def _ner_messages(passage: str) -> list[ChatMessage]:
    return [
        ChatMessage("system", _NER_SYSTEM),
        ChatMessage("user", _PARAGRAPH),
        ChatMessage("assistant", json.dumps(_ENTITIES)),
        ChatMessage("user", passage),
    ]


def _triple_messages(passage: str, entities: list[str]) -> list[ChatMessage]:
    def frame(paragraph: str, ents: object) -> str:
        return (
            "Convert the paragraph into a JSON dict, it has a named entity list and a triple list.\n"
            f"Paragraph:\n```\n{paragraph}\n```\n\n{json.dumps({'named_entities': ents})}"
        )

    return [
        ChatMessage("system", _TRIPLE_SYSTEM),
        ChatMessage("user", frame(_PARAGRAPH, _ENTITIES["named_entities"])),
        ChatMessage("assistant", json.dumps(_TRIPLES)),
        ChatMessage("user", frame(passage, entities)),
    ]


class OpenIE:
    def __init__(self, llm: LLM, max_tokens: int = 4096, observer: Observer | None = None) -> None:
        self.llm = llm
        self.max_tokens = max_tokens
        self.observer = observer

    async def extract(self, passage: str) -> list[Triple] | None:
        """Triples of one passage, or None when the reply holds no list of triples. None means "ask again
        later", which an empty list does not: some passages state no fact."""
        ner = await self.llm.complete(_ner_messages(passage), max_tokens=self.max_tokens)
        entities = _entities(ner.text)
        if self.observer:
            self.observer("ner", {"passage": passage[:120], "entities": entities, **usage(ner)})
        messages = _triple_messages(passage, entities)
        out = await self.llm.complete(messages, max_tokens=self.max_tokens)
        rows = _triple_rows(out.text)
        if rows is None:
            log.warning("a reply of %d chars held no list of triples", len(out.text))
            return None
        triples = []
        for row in rows:
            if isinstance(row, list) and len(row) == 3 and all(isinstance(x, str) for x in row):
                s, p, o = (_clean(x) for x in row)
                if normalize_phrase(s) and p and normalize_phrase(o):  # "$" and "-" would all be one node
                    triples.append(Triple(s, p, o))
        if self.observer:
            rows = [[t.subject, t.predicate, t.object] for t in triples]
            self.observer("triples", {"passage": passage[:120], "triples": rows, **usage(out)})
        return triples
