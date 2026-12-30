"""The sample the lab indexes: passages with their access rules, users with groups, and example questions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from ragstack.domain.models import AccessGrant, PrincipalType


@dataclass(frozen=True)
class SampleDoc:
    path: Path
    name: str  # source name once ingested, e.g. orion-lead.md
    text: str
    everyone: bool = False
    groups: tuple[str, ...] = ()
    users: tuple[str, ...] = ()
    alias: str = ""  # set when two documents share a title, so they can be told apart

    @property
    def title(self) -> str:
        if self.alias:
            return self.alias
        first = self.text.splitlines()[0] if self.text else ""
        return first.lstrip("# ").strip() if first.startswith("#") else self.name

    def readable_by(self, user_id: str, groups: tuple[str, ...]) -> bool:
        return self.everyone or user_id in self.users or bool(set(groups) & set(self.groups))

    @property
    def acl(self) -> str:
        parts = (["everyone"] if self.everyone else []) + [f"group:{g}" for g in self.groups]
        return ", ".join(parts + [f"user:{u}" for u in self.users]) or "nobody"

    def grants(self) -> list[AccessGrant]:
        grants = [
            AccessGrant(document_id="", principal_type=PrincipalType.GROUP, principal_id=g)
            for g in self.groups
        ]
        grants += [
            AccessGrant(document_id="", principal_type=PrincipalType.USER, principal_id=u) for u in self.users
        ]
        if self.everyone:
            grants.append(AccessGrant(document_id="", principal_type=PrincipalType.EVERYONE))
        return grants


@dataclass(frozen=True)
class SampleUser:
    id: str
    groups: tuple[str, ...]
    label: str


@dataclass(frozen=True)
class Sample:
    tenant: str
    users: list[SampleUser]
    docs: list[SampleDoc]
    questions: list[dict[str, str]] = field(default_factory=list)

    def public(self) -> dict[str, object]:
        return {
            "tenant": self.tenant,
            "users": [
                {
                    "id": u.id,
                    "groups": list(u.groups),
                    "label": u.label,
                    "direct": sum(1 for d in self.docs if u.id in d.users),
                }
                for u in self.users
            ],
            "docs": [
                {"name": d.name, "title": d.title, "text": d.text, "acl": d.acl, "everyone": d.everyone}
                for d in self.docs
            ],
            "questions": self.questions,
        }


def load_sample(root: Path) -> Sample:
    data = json.loads((root / "manifest.json").read_text())
    docs = []
    for d in data["docs"]:
        path = root / d["file"]
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"{d['file']} is outside {root}")
        docs.append(
            SampleDoc(
                path=path,
                name=path.name,
                text=path.read_text().strip(),
                everyone=bool(d.get("everyone")),
                groups=tuple(d.get("groups", [])),
                users=tuple(d.get("users", [])),
            )
        )
    names = [d.name for d in docs]
    if twice := sorted({n for n in names if names.count(n) > 1}):  # the name is what tells documents apart
        raise ValueError(f"two documents are called {', '.join(twice)}")
    seen: dict[str, int] = {}
    for d in docs:
        seen[d.title] = seen.get(d.title, 0) + 1
    for i, d in enumerate(docs):
        if seen[d.title] > 1:
            body = d.text.splitlines()[1:] if d.text.startswith("#") else d.text.splitlines()
            lead = " ".join(" ".join(body).split()[:3])
            docs[i] = replace(d, alias=f"{d.title} · {lead}…")
    users = [SampleUser(u["id"], tuple(u.get("groups", [])), u.get("label", u["id"])) for u in data["users"]]
    return Sample(data["tenant"], users, docs, data.get("questions", []))
