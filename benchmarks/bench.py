"""Recall / latency / memory benchmark of every index against exact search.

    python benchmarks/bench.py --n 20000 --dim 64

Data: a Gaussian mixture (clustered, like real embeddings), queries drawn from the
same distribution. Ground truth = FlatIndex top-k. recall@k = |approx ∩ exact| / k.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from minivec.indexes import FlatIndex, HNSWIndex, IVFIndex, PQIndex  # noqa: E402


def make_data(n, dim, n_queries, clusters=50, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(clusters, dim)) * 3
    X = centers[rng.integers(clusters, size=n)] + rng.normal(size=(n, dim))
    Q = centers[rng.integers(clusters, size=n_queries)] + rng.normal(size=(n_queries, dim))
    return X.astype(np.float32), Q.astype(np.float32)


def evaluate(index, Q, truth, k, **kw):
    t0 = time.perf_counter()
    results = [index.search(q, k, **kw) for q in Q]
    dt = time.perf_counter() - t0
    recall = np.mean([len({i for i, _ in r} & t) / k for r, t in zip(results, truth, strict=True)])
    return recall, len(Q) / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="benchmarks/results.json")
    a = ap.parse_args()
    X, Q = make_data(a.n, a.dim, a.queries)
    rows = []

    flat = FlatIndex(a.dim, "l2")
    flat.add(X)
    truth = [{i for i, _ in flat.search(q, a.k)} for q in Q]
    r, qps = evaluate(flat, Q, truth, a.k)
    rows.append({"index": "Flat (exact)", "params": "-", "recall": r, "qps": qps, "build_s": 0.0,
                 "bytes_per_vec": a.dim * 4})

    t0 = time.perf_counter()
    hnsw = HNSWIndex(a.dim, "l2", M=16, ef_construction=100)
    hnsw.add(X)
    build = time.perf_counter() - t0
    for ef in (16, 32, 64, 128):
        r, qps = evaluate(hnsw, Q, truth, a.k, ef=ef)
        rows.append({"index": "HNSW", "params": f"M=16, ef={ef}", "recall": r, "qps": qps, "build_s": build,
                     "bytes_per_vec": a.dim * 4 + 8 * 2 * 16})

    t0 = time.perf_counter()
    ivf = IVFIndex(a.dim, "l2", nlist=128)
    ivf.add(X)
    build = time.perf_counter() - t0
    for nprobe in (1, 4, 16):
        r, qps = evaluate(ivf, Q, truth, a.k, nprobe=nprobe)
        rows.append({"index": "IVF", "params": f"nlist=128, nprobe={nprobe}", "recall": r, "qps": qps,
                     "build_s": build, "bytes_per_vec": a.dim * 4})

    for m, rerank in ((8, 0), (16, 0), (16, 100)):
        t0 = time.perf_counter()
        pq = PQIndex(a.dim, "l2", m=m, rerank=rerank)
        pq.add(X)
        build = time.perf_counter() - t0
        r, qps = evaluate(pq, Q, truth, a.k)
        rows.append({"index": "PQ" + (" + rerank" if rerank else ""), "params": f"m={m}" + (
            f", rerank={rerank}" if rerank else ""), "recall": r, "qps": qps, "build_s": build,
            "bytes_per_vec": m})

    print(f"\n{a.n:,} vectors x {a.dim} dims, {a.queries} queries, recall@{a.k}\n")
    print("| Index | Params | Recall@10 | Queries/s | Build (s) | Bytes/vector (codes) |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['index']} | {row['params']} | {row['recall']:.3f} | {row['qps']:,.0f} | "
              f"{row['build_s']:.1f} | {row['bytes_per_vec']} |")
    Path(a.out).write_text(json.dumps({"n": a.n, "dim": a.dim, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
