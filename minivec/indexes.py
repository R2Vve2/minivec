"""Vector indexes written from scratch with NumPy.

All indexes share one interface and one convention: internally they work with a
*distance* (lower = closer); `search` returns (internal_id, score) pairs where the
score is a similarity (higher = closer):
    cosine -> cosine similarity, ip -> dot product, l2 -> negative squared distance.

- FlatIndex  : exact brute force. Ground truth for benchmarks; fine up to ~100k vectors.
- HNSWIndex  : Hierarchical Navigable Small World graph (Malkov & Yashunin, 2016).
- IVFIndex   : inverted file. k-means splits space into cells; search scans nprobe cells.
- PQIndex    : product quantization. Each vector is compressed to m bytes; distances are
               computed from per-query lookup tables (asymmetric distance computation).
"""

from __future__ import annotations

import heapq
import json
import math
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np

Allowed = Callable[[int], bool] | None
METRICS = ("cosine", "ip", "l2")


def _as2d(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x[None, :] if x.ndim == 1 else x


def normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def pairwise_distance(q: np.ndarray, X: np.ndarray, metric: str) -> np.ndarray:
    """Distance from one query (d,) to many vectors (n, d). Vectors are pre-normalised for cosine."""
    if metric == "l2":
        diff = X - q
        return np.einsum("ij,ij->i", diff, diff)
    sims = X @ q
    return 1.0 - sims if metric == "cosine" else -sims


def to_score(dist: float, metric: str) -> float:
    return float(1.0 - dist if metric == "cosine" else -dist)


class BaseIndex:
    kind = "base"

    def __init__(self, dim: int, metric: str = "cosine"):
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        self.dim, self.metric = dim, metric
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self._n = 0
        self.deleted: set[int] = set()

    # vectors are stored in a growing buffer (amortised O(1) append, like a Python list)
    @property
    def vectors(self) -> np.ndarray:
        return self._vecs[: self._n]

    def _append(self, X: np.ndarray) -> np.ndarray:
        X = _as2d(X)
        if X.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {X.shape[1]}")
        if self.metric == "cosine":
            X = normalize(X)
        need = self._n + len(X)
        if need > len(self._vecs):
            grown = np.zeros((max(need, 2 * len(self._vecs), 64), self.dim), dtype=np.float32)
            grown[: self._n] = self._vecs[: self._n]
            self._vecs = grown
        self._vecs[self._n:need] = X
        ids = np.arange(self._n, need)
        self._n = need
        return ids

    def _prep_query(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        return normalize(q) if self.metric == "cosine" else q

    def add(self, X) -> np.ndarray:
        raise NotImplementedError

    def search(self, q, k: int = 10, allowed: Allowed = None) -> list[tuple[int, float]]:
        raise NotImplementedError

    def remove(self, idx: int) -> None:
        self.deleted.add(int(idx))  # tombstone; the slot is skipped at query time

    def __len__(self) -> int:
        return self._n - len(self.deleted)

    def _ok(self, allowed: Allowed) -> Callable[[int], bool]:
        dead = self.deleted
        if allowed is None:
            return lambda i: i not in dead
        return lambda i: i not in dead and allowed(i)


# ------------------------------------------------------------------------------------- flat
class FlatIndex(BaseIndex):
    kind = "flat"

    def add(self, X) -> np.ndarray:
        return self._append(X)

    def search(self, q, k=10, allowed: Allowed = None):
        if self._n == 0:
            return []
        d = pairwise_distance(self._prep_query(q), self.vectors, self.metric)
        ok = self._ok(allowed)
        if self.deleted or allowed is not None:
            mask = np.fromiter((ok(i) for i in range(self._n)), dtype=bool, count=self._n)
            d = np.where(mask, d, np.inf)
        k = min(k, self._n)
        top = np.argpartition(d, k - 1)[:k]
        top = top[np.argsort(d[top])]
        return [(int(i), to_score(d[i], self.metric)) for i in top if np.isfinite(d[i])]


# ------------------------------------------------------------------------------------- HNSW
class HNSWIndex(BaseIndex):
    """Multi-layer proximity graph. Upper layers are sparse "highways"; layer 0 holds every node.

    A node's top layer is drawn from an exponential distribution (floor(-ln U * mL)), so each
    layer has ~1/M as many nodes as the one below. Search greedily descends the layers,
    then runs a best-first beam search of width `ef` on layer 0. Cost is ~O(log n).
    """

    kind = "hnsw"

    def __init__(self, dim, metric="cosine", M: int = 16, ef_construction: int = 200, ef_search: int = 64,
                 seed: int = 42):
        super().__init__(dim, metric)
        self.M, self.M0 = M, 2 * M  # layer 0 is allowed twice as many links
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self.mL = 1.0 / math.log(M)
        self.rng = random.Random(seed)
        self.graph: list[list[list[int]]] = []  # graph[node][layer] -> neighbour ids
        self.entry, self.max_level = -1, -1

    def _dist(self, q, ids) -> np.ndarray:
        return pairwise_distance(q, self._vecs[ids], self.metric)

    def _search_layer(self, q, entry_points, ef, layer, ok=None):
        visited = {n for _, n in entry_points}
        candidates = list(entry_points)
        heapq.heapify(candidates)
        results = [(-d, n) for d, n in entry_points if ok is None or ok(n)]
        heapq.heapify(results)
        while candidates:
            d, c = heapq.heappop(candidates)
            if len(results) >= ef and d > -results[0][0]:
                break  # closest unexplored candidate is worse than our worst result
            neigh = [n for n in self.graph[c][layer] if n not in visited]
            if not neigh:
                continue
            visited.update(neigh)
            for dn, n in zip(self._dist(q, neigh).tolist(), neigh, strict=True):
                if len(results) < ef or dn < -results[0][0]:
                    heapq.heappush(candidates, (dn, n))
                    if ok is None or ok(n):
                        heapq.heappush(results, (-dn, n))
                        if len(results) > ef:
                            heapq.heappop(results)
        return sorted((-nd, n) for nd, n in results)

    def _select_neighbors(self, base_vec, candidates, m) -> list[int]:
        """Heuristic from the paper: keep a candidate only if it is closer to the base node
        than to every neighbour already kept. This spreads links in different directions,
        which keeps the graph navigable on clustered data."""
        selected: list[int] = []
        pruned: list[int] = []
        for d, c in candidates:
            if len(selected) >= m:
                break
            if not selected or np.all(self._dist(self._vecs[c], selected) > d):
                selected.append(c)
            else:
                pruned.append(c)
        for c in pruned:  # keepPrunedConnections: fill up to m with the closest leftovers
            if len(selected) >= m:
                break
            selected.append(c)
        return selected

    def _insert(self, node: int) -> None:
        level = int(-math.log(1.0 - self.rng.random()) * self.mL)
        self.graph.append([[] for _ in range(level + 1)])
        if self.entry == -1:
            self.entry, self.max_level = node, level
            return
        q = self._vecs[node]
        ep = [(float(self._dist(q, [self.entry])[0]), self.entry)]
        for layer in range(self.max_level, level, -1):  # greedy descent through upper layers
            ep = self._search_layer(q, ep, 1, layer)[:1]
        for layer in range(min(level, self.max_level), -1, -1):
            cands = self._search_layer(q, ep, self.ef_construction, layer)
            neighbours = self._select_neighbors(q, cands, self.M)
            self.graph[node][layer] = neighbours
            m_max = self.M0 if layer == 0 else self.M
            for n in neighbours:  # links are bidirectional; shrink lists that overflow
                links = self.graph[n][layer]
                links.append(node)
                if len(links) > m_max:
                    vn = self._vecs[n]
                    ranked = sorted(zip(self._dist(vn, links).tolist(), links, strict=True))
                    self.graph[n][layer] = self._select_neighbors(vn, ranked, m_max)
            ep = cands
        if level > self.max_level:
            self.entry, self.max_level = node, level

    def add(self, X) -> np.ndarray:
        ids = self._append(X)
        for i in ids:
            self._insert(int(i))
        return ids

    def search(self, q, k=10, allowed: Allowed = None, ef: int | None = None):
        if self.entry == -1:
            return []
        q = self._prep_query(q)
        ep = [(float(self._dist(q, [self.entry])[0]), self.entry)]
        for layer in range(self.max_level, 0, -1):
            ep = self._search_layer(q, ep, 1, layer)[:1]
        res = self._search_layer(q, ep, max(ef or self.ef_search, k), 0, self._ok(allowed))
        return [(n, to_score(d, self.metric)) for d, n in res[:k]]

    def save_graph(self, path: Path) -> None:
        state = {"M": self.M, "ef_construction": self.ef_construction, "ef_search": self.ef_search,
                 "entry": self.entry, "max_level": self.max_level, "graph": self.graph}
        Path(path).write_text(json.dumps(state))

    def load_graph(self, path: Path) -> None:
        state = json.loads(Path(path).read_text())
        self.graph, self.entry, self.max_level = state["graph"], state["entry"], state["max_level"]


# ------------------------------------------------------------------------------------- k-means
def kmeans(X: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> np.ndarray:
    """Lloyd's algorithm with k-means++ initialisation."""
    rng = np.random.default_rng(seed)
    X = X.astype(np.float32)
    k = min(k, len(X))
    centroids = [X[rng.integers(len(X))]]
    d2 = ((X - centroids[0]) ** 2).sum(1)
    for _ in range(1, k):  # k-means++: pick far-away points with probability ~ d^2
        probs = d2 / d2.sum() if d2.sum() > 0 else None
        centroids.append(X[rng.choice(len(X), p=probs)])
        d2 = np.minimum(d2, ((X - centroids[-1]) ** 2).sum(1))
    C = np.stack(centroids)
    for _ in range(iters):
        assign = assign_nearest(X, C)
        for j in range(k):
            members = X[assign == j]
            if len(members):
                C[j] = members.mean(0)
    return C


def assign_nearest(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    d = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
    return d.argmin(1)


# ------------------------------------------------------------------------------------- IVF
class IVFIndex(BaseIndex):
    kind = "ivf"

    def __init__(self, dim, metric="cosine", nlist: int = 64, nprobe: int = 8, seed: int = 0):
        super().__init__(dim, metric)
        self.nlist, self.nprobe, self.seed = nlist, nprobe, seed
        self.centroids: np.ndarray | None = None
        self.lists: list[list[int]] = []

    def train(self, X) -> None:
        X = _as2d(X)
        if self.metric == "cosine":
            X = normalize(X)
        self.centroids = kmeans(X, self.nlist, seed=self.seed)
        self.lists = [[] for _ in range(len(self.centroids))]

    def add(self, X) -> np.ndarray:
        if self.centroids is None:
            self.train(X)  # train on the first batch if not trained explicitly
        ids = self._append(X)
        for i, c in zip(ids, assign_nearest(self._vecs[ids], self.centroids), strict=True):
            self.lists[int(c)].append(int(i))
        return ids

    def search(self, q, k=10, allowed: Allowed = None, nprobe: int | None = None):
        if self.centroids is None or self._n == 0:
            return []
        q = self._prep_query(q)
        cd = ((self.centroids - q) ** 2).sum(1)
        probe = np.argsort(cd)[: nprobe or self.nprobe]
        ok = self._ok(allowed)
        cand = [i for c in probe for i in self.lists[c] if ok(i)]
        if not cand:
            return []
        d = pairwise_distance(q, self._vecs[cand], self.metric)
        order = np.argsort(d)[:k]
        return [(cand[i], to_score(d[i], self.metric)) for i in order]


# ------------------------------------------------------------------------------------- PQ
class PQIndex(BaseIndex):
    """Split each vector into m sub-vectors and replace each by the id of its nearest of 256
    sub-centroids: a 768-dim float32 vector (3 KB) becomes m bytes. Query distance is the sum
    of m table lookups. Optional re-ranking re-scores the top candidates exactly."""

    kind = "pq"

    def __init__(self, dim, metric="cosine", m: int = 8, ksub: int = 256, rerank: int = 0, seed: int = 0):
        super().__init__(dim, metric)
        if dim % m:
            raise ValueError("dim must be divisible by m")
        self.m, self.ksub, self.dsub, self.rerank, self.seed = m, ksub, dim // m, rerank, seed
        self.codebooks: np.ndarray | None = None  # (m, ksub, dsub)
        self.codes = np.zeros((0, m), dtype=np.uint8)

    def train(self, X) -> None:
        X = _as2d(X)
        if self.metric == "cosine":
            X = normalize(X)
        subs = X.reshape(len(X), self.m, self.dsub)
        self.codebooks = np.stack([kmeans(subs[:, j], self.ksub, iters=15, seed=self.seed + j)
                                   for j in range(self.m)])

    def encode(self, X: np.ndarray) -> np.ndarray:
        subs = X.reshape(len(X), self.m, self.dsub)
        return np.stack([assign_nearest(subs[:, j], self.codebooks[j]) for j in range(self.m)],
                        axis=1).astype(np.uint8)

    def add(self, X) -> np.ndarray:
        if self.codebooks is None:
            self.train(X)
        ids = self._append(X)
        self.codes = np.concatenate([self.codes, self.encode(self._vecs[ids])])
        return ids

    def search(self, q, k=10, allowed: Allowed = None):
        if self.codebooks is None or self._n == 0:
            return []
        q = self._prep_query(q)
        qs = q.reshape(self.m, self.dsub)
        if self.metric == "l2":
            tables = ((self.codebooks - qs[:, None, :]) ** 2).sum(-1)  # (m, ksub)
        else:
            tables = -(self.codebooks * qs[:, None, :]).sum(-1)
        d = tables[np.arange(self.m), self.codes.astype(np.int64)].sum(1)  # ADC
        if self.metric == "cosine":
            d = 1.0 + d
        ok = self._ok(allowed)
        if self.deleted or allowed is not None:
            d = np.where([ok(i) for i in range(self._n)], d, np.inf)
        n_cand = max(k, self.rerank)
        top = np.argsort(d)[:n_cand]
        top = [int(i) for i in top if np.isfinite(d[i])]
        if self.rerank and top:
            exact = pairwise_distance(q, self._vecs[top], self.metric)
            order = np.argsort(exact)[:k]
            return [(top[i], to_score(exact[i], self.metric)) for i in order]
        return [(i, to_score(d[i], self.metric)) for i in top[:k]]

    def bytes_per_vector(self) -> int:
        return self.m


def make_index(kind: str, dim: int, metric: str = "cosine", **params) -> BaseIndex:
    classes = {"flat": FlatIndex, "hnsw": HNSWIndex, "ivf": IVFIndex, "pq": PQIndex}
    if kind not in classes:
        raise ValueError(f"unknown index {kind!r}; choose from {sorted(classes)}")
    return classes[kind](dim, metric, **params)
