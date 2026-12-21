"""Projects are tenants. A project is bundled with the repo, a folder you point at, or already in Postgres."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ragstack.infrastructure.di.container import Container

from .hybrid import HybridLab, Placed
from .lab import Lab
from .sample import Sample, SampleDoc, SampleUser, load_sample

_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")
_TENANTS = "SELECT tenant_id AS t FROM documents WHERE deleted_at IS NULL UNION SELECT tenant_id FROM users"
_DB_DOCS = """
SELECT d.source_name AS name,
  coalesce(bool_or(g.principal_type = 'everyone'), false) AS everyone,
  coalesce(array_agg(DISTINCT g.principal_id) FILTER (WHERE g.principal_type = 'group'), '{}') AS groups,
  coalesce(array_agg(DISTINCT g.principal_id) FILTER (WHERE g.principal_type = 'user'), '{}') AS users,
  coalesce((SELECT c.text FROM chunks c WHERE c.document_id = d.id ORDER BY c.idx LIMIT 1), '') AS text
FROM documents d LEFT JOIN access_grants g ON g.document_id = d.id
WHERE d.tenant_id = %(t)s AND d.deleted_at IS NULL GROUP BY d.id, d.source_name ORDER BY d.source_name"""
_DB_USERS = (
    "SELECT u.id, coalesce(array_agg(g.group_id) FILTER (WHERE g.group_id IS NOT NULL), '{}') AS groups "
    "FROM users u LEFT JOIN group_members g ON g.tenant_id = u.tenant_id AND g.user_id = u.id "
    "WHERE u.tenant_id = %(t)s GROUP BY u.id ORDER BY u.id"
)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]


class Projects:
    def __init__(self, container: Container, bundled: Path) -> None:
        self.c = container
        self._samples: dict[str, Sample] = {}
        self._titles: dict[str, str] = {}
        self._kinds: dict[str, str] = {}
        self._maps: dict[str, tuple[frozenset[str], Placed]] = {}
        base = load_sample(bundled)
        self.default = base.tenant
        self._register(base, "Multi-hop sample", "sample")

    def _register(self, sample: Sample, title: str, kind: str) -> None:
        self._samples[sample.tenant] = sample
        self._titles[sample.tenant] = title
        self._kinds[sample.tenant] = kind

    async def _rows(self, sql: str, tenant: str) -> list[dict[str, Any]]:
        return await Lab(self.c, Sample(tenant, [], [])).rows(sql, {"t": tenant})

    async def _from_database(self, tenant: str) -> Sample:
        users = [
            SampleUser(r["id"], tuple(r["groups"]), r["id"]) for r in await self._rows(_DB_USERS, tenant)
        ]
        docs = [
            SampleDoc(
                path=Path(r["name"]),
                name=r["name"],
                text=r["text"],
                everyone=r["everyone"],
                groups=tuple(r["groups"]),
                users=tuple(r["users"]),
            )
            for r in await self._rows(_DB_DOCS, tenant)
        ]
        return Sample(tenant, users, docs)

    async def lab(self, project: str | None) -> Lab:
        tenant = project or self.default
        sample = self._samples.get(tenant) or await self._from_database(tenant)
        return Lab(self.c, sample)

    async def hybrid(self, project: str | None) -> HybridLab:
        return HybridLab(await self.lab(project), self._maps)

    def add_folder(self, folder: str, title: str = "") -> str:
        """Register a folder of .md or .txt files, everyone may read them. A manifest.json gives groups."""
        path = Path(folder).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"{path} is not a folder")
        if (path / "manifest.json").exists():
            sample = load_sample(path)
        else:
            name = slug(title or path.name)
            suffixes = self.c.ingestion.supported_suffixes
            docs = [
                SampleDoc(path=f, name=f.name, text=f.read_text(errors="ignore")[:4000], everyone=True)
                for f in sorted(path.iterdir())
                if f.is_file() and f.suffix.lower() in suffixes and f.suffix.lower() in {".md", ".txt"}
            ]
            if not docs:
                raise ValueError("no .md or .txt files in that folder")
            sample = Sample(name, [SampleUser("everyone", (), "everyone")], docs)
        if not _SLUG.match(sample.tenant):
            raise ValueError("project names use lowercase letters, digits and dashes")
        self._register(sample, title or path.name, "folder")
        return sample.tenant

    async def listing(self) -> list[dict[str, Any]]:
        tenants = {r["t"] for r in await self._rows(_TENANTS, "")} | set(self._samples)
        out = []
        for t in sorted(tenants):
            lab = await self.lab(t)
            st = await lab.state()
            out.append(
                {
                    "id": t,
                    "title": self._titles.get(t, t),
                    "kind": self._kinds.get(t, "database"),
                    "documents": len(lab.sample.docs),
                    "indexed": sum(1 for d in st["docs"] if d["indexed"]),
                    "chunks": st["chunks"],
                    "facts": st["facts"],
                    "users": st["users"],
                    "hybrid_ready": st["chunks"] > 0,
                    "graph_ready": st["facts"] > 0,
                }
            )
        return out
