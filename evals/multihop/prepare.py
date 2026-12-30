"""Build a benchmark folder: corpus by audience, golden set, seed script.

    python3 -m evals.multihop.prepare musique --size smoke      # -> .data/multihop/musique-smoke/

Run from the repository root. Needs no packages beyond the standard library.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from . import acl, sources


def _seed_script(out: Path, tenant: str, audiences: set[str]) -> str:
    corpus = (out / "corpus").resolve()
    lines = [
        "#!/usr/bin/env bash",
        "# Run from the repository root. Creates the users, then ingests each audience folder.",
        "set -euo pipefail",
        'R="uv run ragstack"',
        f"T={tenant}",
        '$R user all-access --tenant "$T" ' + " ".join(f"--group {g}" for g in acl.GROUPS),
    ]
    lines += [f'$R user user-{g} --tenant "$T" --group {g}' for g in acl.GROUPS]
    lines.append('$R user user-public --tenant "$T"')

    def ingest(audience: str, grant: str) -> str:
        folder = shlex.quote(str(corpus / audience))
        return f"find {folder} -name '*.md' -print0 | xargs -0 -r -n 500 $R ingest --tenant \"$T\" {grant} > /dev/null"

    if acl.EVERYONE in audiences:
        lines.append(ingest(acl.EVERYONE, "--everyone"))
    lines += [ingest(g, f"--group {g}") for g in acl.GROUPS if g in audiences]
    return "\n".join(lines) + "\n"


def build(
    dataset: str,
    size: str,
    *,
    seed: int = 7,
    public_share: float = 0.4,
    raw_dir: Path = Path(".data/multihop/raw"),
    out_root: Path = Path(".data/multihop"),
) -> Path:
    if not 0 <= public_share <= 1:
        raise ValueError(f"public share must be between 0 and 1, got {public_share}")
    questions, passages = sources.load(dataset, raw_dir)
    # One tenant per build: a second size, seed or share in the same tenant would mix corpora and grants.
    tenant = f"mh-{dataset}-{size}-s{seed}-p{public_share:g}"
    by_title: dict[str, list[str]] = defaultdict(list)
    by_passage: dict[tuple[str, str], list[str]] = defaultdict(list)
    for p in passages:
        by_title[p.title].append(p.id)
        by_passage[p.title, p.text].append(p.id)

    keep = set(acl.pick_questions([q.id for q in questions], size, seed))
    usable = []
    dropped = 0
    for q in questions:
        if q.id not in keep:
            continue
        if q.support_passages:
            found = [by_passage.get(p, []) for p in q.support_passages]
        else:
            found = [by_title.get(t, []) for t in q.support_titles]
        if not found or not all(found):
            dropped += 1  # a supporting passage is missing from the corpus: cannot be scored
            continue
        usable.append((q, [pid for ids in found for pid in ids]))

    if size == "full":
        corpus = passages
    else:
        wanted = {t for q, _ in usable for t in (*q.context_titles, *q.support_titles)}
        corpus = [p for p in passages if p.title in wanted]
    audiences = {p.id: acl.audience(p.id, seed, public_share) for p in corpus}
    texts = {p.id: f"{p.title}\n{p.text}" for p in corpus}  # what a reader of the stored file sees

    out = out_root / f"{dataset}-{size}"
    if out.exists():
        shutil.rmtree(out)
    for p in corpus:
        folder = out / "corpus" / audiences[p.id]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{p.id}.md").write_text(f"# {p.title}\n\n{p.text}\n", encoding="utf-8")

    cases: list[dict[str, object]] = []
    for q, support in usable:
        cases += acl.make_cases(
            dataset=dataset,
            tenant=tenant,
            question_id=q.id,
            question=q.text,
            answers=q.answers,
            support_ids=support,
            context_ids=[pid for t in dict.fromkeys(q.context_titles) for pid in by_title.get(t, [])],
            texts=texts,
            audiences=audiences,
            user=acl.restricted_user(q.id, seed),
        )
    (out / "golden.jsonl").write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")
    (out / "seed.sh").write_text(_seed_script(out, tenant, set(audiences.values())), encoding="utf-8")
    meta = {
        "dataset": dataset,
        "size": size,
        "seed": seed,
        "public_share": public_share,
        "questions_used": len(usable),
        "questions_dropped": dropped,
        "passages": len(corpus),
        "cases": len(cases),
        "audiences": dict(Counter(audiences.values())),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"{dataset}-{size}: {len(usable)} questions ({dropped} dropped), {len(corpus)} passages, "
        f"{len(cases)} cases -> {out}"
    )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=sources.DATASETS)
    ap.add_argument("--size", choices=sorted(acl.SIZES), default="sample")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--public-share", type=float, default=0.4)
    ap.add_argument("--raw-dir", type=Path, default=Path(".data/multihop/raw"))
    ap.add_argument("--out", type=Path, default=Path(".data/multihop"))
    ap.add_argument("--inspect", action="store_true", help="print record counts and field names, then exit")
    args = ap.parse_args(argv)
    if args.inspect:
        print(sources.inspect(args.dataset, args.raw_dir))
        return
    build(
        args.dataset,
        args.size,
        seed=args.seed,
        public_share=args.public_share,
        raw_dir=args.raw_dir,
        out_root=args.out,
    )


if __name__ == "__main__":
    main()
