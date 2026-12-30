"""Projects are tenants, and each one is built for one method. A project is the bundled sample, a folder you
point at, or a tenant already in Postgres. What you added is remembered in a small JSON file."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from ragstack.infrastructure.di.container import Container

from . import datasets
from .hybrid import HybridLab, Placed
from .lab import Lab
from .sample import Sample, SampleDoc, SampleUser, load_sample

METHODS = ("hybrid", "graph")
HYBRID_EXAMPLE = "hybrid-example"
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
        self._bundle_dir = bundled
        self._state_file = bundled / ".viz-projects.json"
        self._samples: dict[str, Sample] = {}
        self._meta: dict[str, dict[str, str]] = {}  # tenant -> title, method, source, folder
        self._unbuilt: dict[str, dict[str, str]] = {}
        self._locks: dict[str, asyncio.Lock] = {}  # one writing job per tenant
        self._maps: dict[str, tuple[frozenset[str], Placed]] = {}
        self._bundled = load_sample(bundled)
        self.default = self._bundled.tenant
        meta = {"source": "dataset", "dataset": datasets.BUNDLED}
        self._register(self._bundled, {**meta, "title": "HippoRAG 2 example", "method": "graph"})
        self.examples = {self.default, HYBRID_EXAMPLE}
        mixed = datasets.mixed_acl(self._bundled, HYBRID_EXAMPLE)
        self._register(mixed, {**meta, "title": "Hybrid example", "method": "hybrid"})
        self._restore()

    # ---- remembered projects ---------------------------------------------------------------------
    def _register(self, sample: Sample, meta: dict[str, str]) -> None:
        self._samples[sample.tenant] = sample
        self._meta[sample.tenant] = meta

    def _restore(self) -> None:
        if not self._state_file.exists():
            return
        for tenant, meta in json.loads(self._state_file.read_text()).items():
            if tenant in self.examples:
                continue
            try:
                self._build(
                    tenant,
                    meta["title"],
                    meta["method"],
                    meta["source"],
                    meta.get("folder", ""),
                    meta.get("dataset", ""),
                )
            except (ValueError, OSError, KeyError):
                self._unbuilt[tenant] = meta  # a folder that is away for now: kept, for when it is back

    def _save(self) -> None:
        keep = self._unbuilt | {t: m for t, m in self._meta.items() if t not in self.examples}
        self._state_file.write_text(json.dumps(keep, indent=2))

    # ---- reading a project -----------------------------------------------------------------------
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
        return Lab(self.c, sample, self._locks.setdefault(tenant, asyncio.Lock()))

    async def hybrid(self, project: str | None) -> HybridLab:
        return HybridLab(await self.lab(project), self._maps)

    # ---- adding a project ------------------------------------------------------------------------
    def datasets(self) -> list[dict[str, Any]]:
        return datasets.catalog(self._bundle_dir)

    def _build(
        self, tenant: str, title: str, method: str, source: str, folder: str, dataset: str = ""
    ) -> str:
        if source in {"dataset", "sample"}:
            dataset = dataset or datasets.BUNDLED
            source = "dataset"
            sample = replace(datasets.build(self._bundle_dir, dataset), tenant=tenant)
        else:
            path = Path(folder).expanduser().resolve()
            if not path.is_dir():
                raise ValueError(f"{path} is not a folder")
            if (path / "manifest.json").exists():
                sample = replace(load_sample(path), tenant=tenant)
            else:
                suffixes = self.c.ingestion.supported_suffixes & {".md", ".txt"}
                docs = [
                    SampleDoc(path=f, name=f.name, text=f.read_text(errors="ignore")[:4000], everyone=True)
                    for f in sorted(path.iterdir())
                    if f.is_file() and f.suffix.lower() in suffixes and f.resolve().parent == path
                ]
                if not docs:
                    raise ValueError("no .md or .txt files in that folder")
                sample = Sample(tenant, [SampleUser("everyone", (), "everyone")], docs)
            folder = str(path)
        self._register(
            sample, {"title": title, "method": method, "source": source, "folder": folder, "dataset": dataset}
        )
        return tenant

    async def add(self, source: str, method: str, title: str, folder: str = "", dataset: str = "") -> str:
        """Create a project. `source` is "dataset" (one of the catalog) or "folder"."""
        if method not in METHODS:
            raise ValueError("method must be hybrid or graph")
        if source == "sample":
            source = "dataset"
        if source not in {"dataset", "folder"}:
            raise ValueError("source must be dataset or folder")
        title = title.strip() or (Path(folder).name if folder else dataset)
        tenant = slug(title)
        if not _SLUG.match(tenant):
            raise ValueError("give the project a name of at least two letters or digits")
        taken = {r["t"] for r in await self._rows(_TENANTS, "")} | set(self._samples)
        if tenant in taken:
            raise ValueError(f"a project called {tenant} already exists")
        self._build(tenant, title, method, source, folder, dataset)
        self._save()
        return tenant

    async def _clearable(self, project: str) -> Lab:
        """The lab lists every tenant in the database, but removes only what it stored itself."""
        lab = await self.lab(project)
        if project not in self._meta and (await lab.state())["documents"] == 0:
            raise PermissionError(f"{project} was not created in the lab")
        if project not in self._samples:  # read from the database, so not every group came from the lab
            lab.sample = replace(lab.sample, users=[replace(u, groups=()) for u in lab.sample.users])
        return lab

    async def reset(self, project: str) -> dict[str, Any]:
        """Empty a project, so that it can be indexed again."""
        lab = await self._clearable(project)
        async with lab.lock:
            await lab.clear()
            self._forget_maps(project)
            return await lab.state()

    def _forget_maps(self, project: str) -> None:
        for key in [k for k in self._maps if k.startswith(f"{project}/")]:
            del self._maps[key]

    async def delete(self, project: str) -> None:
        """Remove a project and everything indexed for it. The two examples stay."""
        if project in self.examples:
            raise PermissionError("the examples cannot be deleted")
        lab = await self._clearable(project)
        async with lab.lock:
            await lab.clear()
            for known in (self._samples, self._meta, self._unbuilt):
                known.pop(project, None)
            self._forget_maps(project)
            self._save()

    async def readers(self, project: str, name: str) -> dict[str, Any]:
        """Who may read one document: the access rule applied to every user of the project."""
        lab = await self.lab(project)
        doc = next((d for d in lab.sample.docs if d.name == name), None)
        if doc is None:
            raise KeyError(name)
        who = [u.id for u in lab.sample.users if doc.readable_by(u.id, u.groups)]
        return {"name": name, "acl": doc.acl, "readers": who, "users": [u.id for u in lab.sample.users]}

    async def delete_document(self, project: str, name: str) -> bool:
        """The delete use case: the document is tombstoned and drops out of every search."""
        if project in self.examples:
            raise PermissionError("documents of the examples are fixed")
        lab = await self.lab(project)
        rows = await lab.rows(
            "SELECT id, metadata @> '{\"lab\": true}' AS ours FROM documents "
            "WHERE tenant_id = %(t)s AND source_name = %(n)s AND deleted_at IS NULL",
            {"t": lab.sample.tenant, "n": name},
        )
        if not all(r["ours"] for r in rows):
            raise PermissionError(f"{name} was not added in the lab, so it is left alone")
        done = False
        for r in rows:
            done = await self.c.documents.soft_delete(lab.sample.tenant, r["id"]) or done
        self._forget_maps(project)
        return done

    async def listing(self) -> list[dict[str, Any]]:
        tenants = {r["t"] for r in await self._rows(_TENANTS, "")} | set(self._samples)
        out = []
        for t in sorted(tenants):
            lab = await self.lab(t)
            st = await lab.state()
            meta = self._meta.get(t, {})
            method = meta.get("method") or ("graph" if st["facts"] > 0 else "hybrid")
            indexed = sum(1 for d in st["docs"] if d["indexed"])
            whole = indexed == len(st["docs"])
            ready = st["facts"] > 0 if method == "graph" else st["chunks"] > 0 and whole
            out.append(
                {
                    "id": t,
                    "title": meta.get("title", t),
                    "method": method,
                    "source": meta.get("source", "database"),
                    "documents": len(st["docs"]),
                    "indexed": indexed,
                    "chunks": st["chunks"],
                    "facts": st["facts"],
                    "users": st["users"],
                    "ready": ready,
                    "example": t in self.examples,
                    "needs_graph": method == "graph" and st["chunks"] > 0 and st["facts"] == 0,
                }
            )
        return out
