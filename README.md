# minivec

[![CI](https://github.com/R2Vve2/minivec/actions/workflows/ci.yml/badge.svg)](https://github.com/R2Vve2/minivec/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![NumPy](https://img.shields.io/badge/NumPy-only-013243) ![License](https://img.shields.io/badge/license-MIT-green)

**A vector database built from scratch: HNSW, IVF and product quantization in pure NumPy, with metadata filtering, persistence and a REST API.**

Vector databases (Pinecone, Weaviate, Qdrant, pgvector, FAISS) sit under every RAG system and recommender. This project implements the algorithms they use, measures the recall/speed/memory trade-offs honestly, and wraps them in a small server you can actually run.

## Features

- **4 index types** behind one interface
  - `FlatIndex`: exact search, the ground truth
  - `HNSWIndex`: hierarchical navigable small-world graph (Malkov & Yashunin) with the neighbour-selection heuristic, bidirectional links and degree pruning
  - `IVFIndex`: k-means (k-means++ init) inverted file with `nprobe`
  - `PQIndex`: product quantization with asymmetric distance computation (ADC) lookup tables and optional exact re-ranking
- **cosine, inner product and L2** metrics
- **Metadata filters**, Mongo-style: `{"lang": "en", "year": {"$gte": 2020}, "$or": [...]}`, applied *during* graph search (not after), so filtered queries still return k results
- **Upserts and deletes** (tombstones), **persistence** (the HNSW graph is saved, not rebuilt)
- **REST API** (FastAPI) with server-side embedding of text: offline hashing embedder by default, `sentence-transformers` or `fastembed` optional
- Docker image and CI smoke test

## Benchmark

`python benchmarks/bench.py --n 20000 --dim 64` (clustered Gaussian data, 200 queries, recall@10 against exact search, laptop CPU, pure Python/NumPy):

| Index | Params | Recall@10 | Queries/s | Build (s) | Bytes/vector |
|---|---|---|---|---|---|
| Flat (exact) | - | 1.000 | 219 | 0.0 | 256 |
| HNSW | M=16, ef=16 | 0.952 | 1,496 | 182.9 | 512 |
| HNSW | M=16, ef=32 | 0.985 | 799 | 182.9 | 512 |
| HNSW | M=16, ef=64 | 0.995 | 531 | 182.9 | 512 |
| HNSW | M=16, ef=128 | 1.000 | 407 | 182.9 | 512 |
| IVF | nlist=128, nprobe=1 | 0.629 | 5,955 | 1.9 | 256 |
| IVF | nlist=128, nprobe=4 | 0.994 | 2,146 | 1.9 | 256 |
| IVF | nlist=128, nprobe=16 | 1.000 | 369 | 1.9 | 256 |
| PQ | m=8 | 0.145 | 291 | 11.9 | **8** |
| PQ | m=16 | 0.291 | 161 | 23.2 | **16** |
| PQ + rerank | m=16, rerank=100 | 0.888 | 177 | 21.8 | 16 (+ originals) |

How to read it:
- **HNSW** gives 95% recall at 7x the speed of brute force; `ef` trades speed for recall at query time. Its cost is build time (pure-Python inserts) and memory for the links.
- **IVF** builds in 2 seconds and is the fastest at 99% recall here because the data is clustered; `nprobe=1` shows what happens when a neighbour sits in an adjacent cell.
- **PQ** compresses each vector 16-32x. Alone its recall is low on 64-dim data; re-ranking the top 100 with exact distances recovers most of it. This is the IVF-PQ / re-ranking pattern FAISS uses at billion scale.
- Absolute speeds are far below C++ libraries (this is NumPy and Python loops); the *relative* behaviour is the point.

## Quickstart

```bash
pip install -e ".[dev]"
uvicorn minivec.server:create_app --factory --port 8030
```

```bash
curl -X POST localhost:8030/collections -H 'Content-Type: application/json' -d '{"name": "notes"}'
curl -X POST localhost:8030/collections/notes/upsert -H 'Content-Type: application/json' -d '{"records": [
  {"id": "1", "text": "HNSW is a graph index for nearest neighbour search", "metadata": {"topic": "ml"}},
  {"id": "2", "text": "Koshari is an Egyptian dish of rice, lentils and pasta", "metadata": {"topic": "food"}}]}'
curl -X POST localhost:8030/collections/notes/query -H 'Content-Type: application/json' \
  -d '{"text": "graph based vector search", "k": 1, "where": {"topic": "ml"}}'
```

Or in Python:

```python
from minivec import Collection
col = Collection("docs", dim=384, metric="cosine", index="hnsw", index_params={"M": 16})
col.upsert(ids, vectors, metadatas, documents)
col.query(query_vector, k=5, where={"lang": "ar"})
col.save("data/docs")
```

Docker: `docker build -t minivec . && docker run -p 8030:8030 -v $PWD/data:/data minivec`

### Real (semantic) embeddings

The default `hashing` embedder needs no download but only matches shared words and character trigrams. For search by meaning:

```bash
pip install -e ".[st]"
MINIVEC_EMBEDDER=st:sentence-transformers/all-MiniLM-L6-v2 uvicorn minivec.server:create_app --factory --port 8030
```

A real run with the six example notes above plus four more (gym hours, backpropagation, product quantization, molokhia), querying questions that share no words with the answer:

| Query | `hashing` (default) top hit | `all-MiniLM-L6-v2` top hit |
|---|---|---|
| "when can I work out" | HNSW note (0.18), wrong | "The gym opens at 6 am..." (0.40) |
| "how do neural networks learn" | HNSW note (0.11), wrong | "Backpropagation computes gradients..." (0.41) |
| "traditional food from Egypt" | Koshari (0.27) | Molokhia (0.54), then Koshari (0.50) |

Notes from running it:
- `all-MiniLM-L6-v2` is English-only: Arabic queries return unrelated documents. For Arabic or mixed-language data use `st:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (also 384-dim). Measured on the same notes plus Arabic copies: "أكل مصري تقليدي" returned the Arabic koshari note (0.74) and then the *English* one (0.57), so it also searches across languages; "الشبكات العصبية بتتعلم ازاي" returned the backpropagation notes. It is weaker on Egyptian dialect: "امتى أقدر اتمرن" ranked the gym note second (0.27 vs 0.30). Test larger multilingual models on your own queries before relying on one.
- Every vector in a collection must come from the same model. Switching `MINIVEC_EMBEDDER` needs a new collection (or a new `MINIVEC_DATA` directory).
- On Windows, send non-ASCII JSON (Arabic, accents) from a file with `curl --data-binary @body.json`; text typed inline in a `curl` command line can reach the server as `?????`.

## How HNSW works (short version)

Every vector becomes a node. Its top layer is drawn from an exponential distribution, so layer 1 has ~1/M of the nodes, layer 2 ~1/M², and so on: the upper layers are sparse "highways". A query starts at the top entry point, walks greedily toward the query on each layer, and on layer 0 runs a best-first beam search keeping the `ef` best candidates. Inserting a node runs the same search and links it to up to M neighbours chosen with a diversity heuristic (keep a candidate only if it is closer to the new node than to any neighbour already kept), which keeps the graph navigable on clustered data.

## Tests

`pytest -q` runs 15 tests: flat search is exact for all metrics, HNSW recall is at least 0.95 and grows with `ef`, node degrees respect M/2M, layer sizes shrink exponentially, IVF recall grows with `nprobe`, PQ compresses 16x and re-ranking improves recall, k-means finds known clusters, deletes and filters work for every index, upserts replace old versions, persistence returns identical results, and the REST API works across a server restart (including Arabic text).

## License

MIT
