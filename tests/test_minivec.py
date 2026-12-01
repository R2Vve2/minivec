import numpy as np
import pytest
from fastapi.testclient import TestClient

from minivec.collection import Collection, match_filter
from minivec.embed import HashingEmbedder
from minivec.indexes import FlatIndex, HNSWIndex, IVFIndex, PQIndex, kmeans, make_index
from minivec.server import create_app


def data(n=2000, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(20, dim)) * 3
    X = centers[rng.integers(20, size=n)] + rng.normal(size=(n, dim))
    Q = centers[rng.integers(20, size=50)] + rng.normal(size=(50, dim))
    return X.astype(np.float32), Q.astype(np.float32)


def recall(index, truth_index, Q, k=10, **kw):
    hits = 0
    for q in Q:
        truth = {i for i, _ in truth_index.search(q, k)}
        hits += len(truth & {i for i, _ in index.search(q, k, **kw)})
    return hits / (k * len(Q))


@pytest.mark.parametrize("metric", ["cosine", "ip", "l2"])
def test_flat_is_exact(metric):
    X, Q = data(300)
    idx = FlatIndex(32, metric)
    idx.add(X)
    q = Q[0]
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    qn = q / np.linalg.norm(q)
    ref = {"cosine": Xn @ qn, "ip": X @ q, "l2": -((X - q) ** 2).sum(1)}[metric]
    assert [i for i, _ in idx.search(q, 5)] == list(np.argsort(-ref)[:5])


@pytest.mark.parametrize("metric", ["cosine", "l2"])
def test_hnsw_high_recall(metric):
    X, Q = data()
    flat, hnsw = FlatIndex(32, metric), HNSWIndex(32, metric, M=12, ef_construction=100)
    flat.add(X)
    hnsw.add(X)
    assert recall(hnsw, flat, Q, ef=64) >= 0.95
    assert recall(hnsw, flat, Q, ef=64) >= recall(hnsw, flat, Q, ef=10) - 1e-9  # bigger beam, better recall


def test_hnsw_graph_degree_bounded_and_layers_shrink():
    X, _ = data(1500)
    h = HNSWIndex(32, "l2", M=8, ef_construction=50)
    h.add(X)
    assert all(len(node[0]) <= 16 for node in h.graph)
    assert all(len(lst) <= 8 for node in h.graph for lst in node[1:])
    layer1 = sum(1 for node in h.graph if len(node) > 1)
    assert layer1 < len(h.graph) / 3  # exponential level distribution


def test_ivf_recall_grows_with_nprobe():
    X, Q = data()
    flat, ivf = FlatIndex(32, "l2"), IVFIndex(32, "l2", nlist=32)
    flat.add(X)
    ivf.add(X)
    r1, r8 = recall(ivf, flat, Q, nprobe=1), recall(ivf, flat, Q, nprobe=8)
    assert r8 > r1 and r8 >= 0.9


def test_pq_compresses_and_rerank_helps():
    X, Q = data(dim=32)
    flat = FlatIndex(32, "l2")
    flat.add(X)
    pq = PQIndex(32, "l2", m=8, ksub=64)
    pq.add(X)
    pq_rr = PQIndex(32, "l2", m=8, ksub=64, rerank=50)
    pq_rr.add(X)
    assert pq.codes.shape == (len(X), 8) and pq.codes.dtype == np.uint8
    assert pq.bytes_per_vector() * 16 == 32 * 4  # 16x compression
    assert recall(pq_rr, flat, Q) > recall(pq, flat, Q)
    assert recall(pq_rr, flat, Q) >= 0.8


def test_kmeans_finds_clusters():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(loc=c, size=(100, 2)) for c in (-10, 0, 10)]).astype(np.float32)
    C = np.sort(kmeans(X, 3, seed=1)[:, 0])
    assert np.allclose(C, [-10, 0, 10], atol=0.5)


@pytest.mark.parametrize("kind", ["flat", "hnsw", "ivf"])
def test_delete_and_filter(kind):
    X, Q = data(500)
    idx = make_index(kind, 32, "l2", **({"nlist": 8, "nprobe": 8} if kind == "ivf" else {}))
    idx.add(X)
    top = idx.search(Q[0], 1)[0][0]
    idx.remove(top)
    assert top not in {i for i, _ in idx.search(Q[0], 20)}
    even = idx.search(Q[0], 10, allowed=lambda i: i % 2 == 0)
    assert even and all(i % 2 == 0 for i, _ in even)


def test_match_filter_operators():
    m = {"lang": "en", "year": 2021, "tags": "ml"}
    assert match_filter(m, {"lang": "en", "year": {"$gte": 2020, "$lt": 2022}})
    assert not match_filter(m, {"lang": "ar"})
    assert match_filter(m, {"tags": {"$in": ["ml", "cv"]}})
    assert match_filter(m, {"$or": [{"lang": "ar"}, {"year": 2021}]})
    assert not match_filter(m, {"missing": 1})
    with pytest.raises(ValueError):
        match_filter(m, {"year": {"$regex": "x"}})


def test_collection_upsert_update_persist(tmp_path):
    emb = HashingEmbedder(64)
    docs = {"a": "cats are small furry pets", "b": "the stock market fell today",
            "c": "dogs are loyal pets", "d": "interest rates and inflation"}
    col = Collection("t", 64, index="hnsw")
    col.upsert(list(docs), emb.embed(list(docs.values())),
               [{"topic": "pets"}, {"topic": "finance"}, {"topic": "pets"}, {"topic": "finance"}],
               list(docs.values()))
    res = col.query(emb.embed(["pets like cats"])[0], k=2)
    assert res[0]["id"] == "a"
    assert {r["id"] for r in col.query(emb.embed(["market"])[0], k=4, where={"topic": "pets"})} == {"a", "c"}
    col.upsert(["a"], emb.embed(["banking regulation news"]), [{"topic": "finance"}], ["banking news"])
    assert len(col) == 4 and col.get("a")["document"] == "banking news"
    col.delete(["b"])
    col.save(tmp_path / "t")
    loaded = Collection.load(tmp_path / "t")
    assert len(loaded) == 3 and loaded.get("b") is None
    q = emb.embed(["dogs"])[0]
    assert loaded.query(q, 3) == col.query(q, 3)


def test_rest_api(tmp_path):
    client = TestClient(create_app(tmp_path, HashingEmbedder(64)))
    assert client.post("/collections", json={"name": "docs"}).status_code == 201
    assert client.post("/collections", json={"name": "docs"}).status_code == 409
    assert client.post("/collections", json={"name": "bad name!"}).status_code == 422
    recs = [{"id": "1", "text": "python is a programming language", "metadata": {"lang": "en"}},
            {"id": "2", "text": "القاهرة عاصمة مصر", "metadata": {"lang": "ar"}},
            {"id": "3", "text": "rust is a systems programming language", "metadata": {"lang": "en"}}]
    r = client.post("/collections/docs/upsert", json={"records": recs})
    assert r.json() == {"upserted": 3, "count": 3}
    hits = client.post("/collections/docs/query", json={"text": "programming language", "k": 2}).json()
    assert {h["id"] for h in hits["results"]} == {"1", "3"}
    hits = client.post("/collections/docs/query", json={"text": "مصر", "k": 1, "where": {"lang": "ar"}}).json()
    assert hits["results"][0]["id"] == "2"
    assert client.post("/collections/docs/query", json={"k": 1}).status_code == 422
    assert client.post("/collections/docs/delete", json=["1"]).json()["count"] == 2
    # a fresh server process sees the persisted data
    client2 = TestClient(create_app(tmp_path, HashingEmbedder(64)))
    assert client2.get("/collections").json()[0]["count"] == 2
    assert client2.get("/collections/nope/records/1").status_code == 404
