"""Load BEIR-format datasets: corpus.jsonl, queries.jsonl and qrels/<split>.tsv."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


@dataclass(frozen=True)
class BeirDataset:
    name: str
    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    sha256: str

    @property
    def doc_ids(self) -> list[str]:
        return list(self.corpus)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_beir(path: str | Path, split: str = "test", max_queries: int | None = None) -> BeirDataset:
    root = Path(path)
    corpus = {}
    for row in _read_jsonl(root / "corpus.jsonl"):
        text = " ".join(part for part in (row.get("title", ""), row.get("text", "")) if part).strip()
        if text:
            corpus[str(row["_id"])] = text

    qrels: dict[str, dict[str, int]] = {}
    with (root / "qrels" / f"{split}.tsv").open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if not row or row[0] == "query-id":
                continue
            query_id, doc_id, score = row[0], row[1], int(row[2])
            if score > 0 and doc_id in corpus:
                qrels.setdefault(query_id, {})[doc_id] = score

    all_queries = {str(row["_id"]): row["text"] for row in _read_jsonl(root / "queries.jsonl")}
    query_ids = sorted(qid for qid in qrels if qid in all_queries)
    if max_queries is not None:
        query_ids = query_ids[:max_queries]
    if not query_ids:
        raise ValueError(f"No labeled queries found for split {split!r} in {root}")
    queries = {qid: all_queries[qid] for qid in query_ids}
    qrels = {qid: qrels[qid] for qid in query_ids}

    digest = hashlib.sha256()
    for name in ("corpus.jsonl", "queries.jsonl", f"qrels/{split}.tsv"):
        digest.update((root / name).read_bytes())
    return BeirDataset(root.name, corpus, queries, qrels, digest.hexdigest())


def download_beir(name: str, dest: str | Path) -> Path:
    """Download and unzip a BEIR dataset once; return its folder."""
    if not name.replace("-", "").isalnum():
        raise ValueError("Dataset name must be alphanumeric")
    dest = Path(dest)
    target = dest / name
    if (target / "corpus.jsonl").exists():
        return target
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / f"{name}.zip"
    with urllib.request.urlopen(BEIR_URL.format(name=name), timeout=120) as response, archive.open("wb") as out:
        shutil.copyfileobj(response, out)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.namelist():
            resolved = (dest / member).resolve()
            if not resolved.is_relative_to(dest.resolve()):
                raise ValueError(f"Unsafe path in archive: {member}")
        bundle.extractall(dest)
    archive.unlink()
    return target
