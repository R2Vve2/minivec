"""A collection = an index + string ids + metadata + documents, with filtering and persistence."""

from __future__ import annotations

import json
import operator
from pathlib import Path
from typing import Any

import numpy as np

from .indexes import BaseIndex, HNSWIndex, make_index

_OPS = {"$eq": operator.eq, "$ne": operator.ne, "$gt": operator.gt, "$gte": operator.ge,
        "$lt": operator.lt, "$lte": operator.le,
        "$in": lambda a, b: a in b, "$nin": lambda a, b: a not in b}


def match_filter(meta: dict, flt: dict | None) -> bool:
    """Mongo-style filters: {"lang": "en", "year": {"$gte": 2020}, "tag": {"$in": ["a", "b"]}}.
    Top-level keys are ANDed; "$or": [filter, ...] is supported."""
    if not flt:
        return True
    for key, cond in flt.items():
        if key == "$or":
            if not any(match_filter(meta, sub) for sub in cond):
                return False
            continue
        if key not in meta:
            return False
        value = meta[key]
        if isinstance(cond, dict):
            for op, arg in cond.items():
                if op not in _OPS:
                    raise ValueError(f"unknown operator {op}")
                try:
                    if not _OPS[op](value, arg):
                        return False
                except TypeError:
                    return False
        elif value != cond:
            return False
    return True


class Collection:
    def __init__(self, name: str, dim: int, metric: str = "cosine", index: str = "hnsw",
                 index_params: dict | None = None):
        self.name, self.dim, self.metric = name, dim, metric
        self.index_kind, self.index_params = index, dict(index_params or {})
        self.index: BaseIndex = make_index(index, dim, metric, **self.index_params)
        self.ids: list[str] = []          # internal int -> external string id
        self.lookup: dict[str, int] = {}  # external id -> internal int
        self.metadata: list[dict] = []
        self.documents: list[str | None] = []

    def upsert(self, ids: list[str], vectors, metadatas: list[dict] | None = None,
               documents: list[str | None] | None = None) -> int:
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids in one upsert")
        metadatas = metadatas or [{} for _ in ids]
        documents = documents or [None for _ in ids]
        for ext in ids:  # an update = tombstone the old version, append the new one
            if ext in self.lookup:
                self.index.remove(self.lookup.pop(ext))
        internal = self.index.add(vectors)
        for ext, i, meta, doc in zip(ids, internal, metadatas, documents, strict=True):
            self.lookup[ext] = int(i)
            self.ids.append(ext)
            self.metadata.append(dict(meta))
            self.documents.append(doc)
        return len(ids)

    def delete(self, ids: list[str]) -> int:
        n = 0
        for ext in ids:
            if ext in self.lookup:
                self.index.remove(self.lookup.pop(ext))
                n += 1
        return n

    def get(self, ext_id: str) -> dict | None:
        i = self.lookup.get(ext_id)
        if i is None:
            return None
        return {"id": ext_id, "metadata": self.metadata[i], "document": self.documents[i]}

    def query(self, vector, k: int = 10, where: dict | None = None, **search_kw) -> list[dict[str, Any]]:
        allowed = None
        if where:
            allowed = lambda i: match_filter(self.metadata[i], where)  # noqa: E731
        hits = self.index.search(vector, k, allowed=allowed, **search_kw)
        return [{"id": self.ids[i], "score": round(s, 6), "metadata": self.metadata[i],
                 "document": self.documents[i]} for i, s in hits]

    def __len__(self) -> int:
        return len(self.lookup)

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        cfg = {"name": self.name, "dim": self.dim, "metric": self.metric, "index": self.index_kind,
               "index_params": self.index_params, "deleted": sorted(self.index.deleted)}
        (d / "config.json").write_text(json.dumps(cfg, indent=2))
        np.save(d / "vectors.npy", self.index.vectors)
        with open(d / "records.jsonl", "w", encoding="utf-8") as f:
            for ext, meta, doc in zip(self.ids, self.metadata, self.documents, strict=True):
                f.write(json.dumps({"id": ext, "metadata": meta, "document": doc}, ensure_ascii=False) + "\n")
        if isinstance(self.index, HNSWIndex):
            self.index.save_graph(d / "hnsw_graph.json")

    @classmethod
    def load(cls, directory: str | Path) -> Collection:
        d = Path(directory)
        cfg = json.loads((d / "config.json").read_text())
        col = cls(cfg["name"], cfg["dim"], cfg["metric"], cfg["index"], cfg["index_params"])
        vectors = np.load(d / "vectors.npy")
        records = [json.loads(line) for line in (d / "records.jsonl").read_text(encoding="utf-8").splitlines()]
        idx = col.index
        if isinstance(idx, HNSWIndex) and (d / "hnsw_graph.json").exists():
            idx._append(vectors)  # vectors are already normalised; graph is restored, not rebuilt
            idx.load_graph(d / "hnsw_graph.json")
        elif len(vectors):
            idx.add(vectors)
        idx.deleted = set(cfg["deleted"])
        for i, rec in enumerate(records):
            col.ids.append(rec["id"])
            col.metadata.append(rec["metadata"])
            col.documents.append(rec["document"])
            if i not in idx.deleted:
                col.lookup[rec["id"]] = i
        return col
