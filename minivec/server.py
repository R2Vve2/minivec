"""REST API: a tiny self-hosted vector database server.

    uvicorn minivec.server:create_app --factory --port 8030    (data in $MINIVEC_DATA or ./minivec_data)
"""

from __future__ import annotations

import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .collection import Collection
from .embed import Embedder, get_embedder

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class CreateCollection(BaseModel):
    name: str
    dim: int | None = Field(None, description="omit to use the server embedder's dimension")
    metric: str = "cosine"
    index: str = "hnsw"
    index_params: dict[str, Any] = {}


class Record(BaseModel):
    id: str
    vector: list[float] | None = None
    text: str | None = Field(None, description="embedded server-side when no vector is given")
    metadata: dict[str, Any] = {}


class Upsert(BaseModel):
    records: list[Record]


class Query(BaseModel):
    vector: list[float] | None = None
    text: str | None = None
    k: int = Field(10, ge=1, le=1000)
    where: dict[str, Any] | None = None


def create_app(data_dir: str | Path | None = None, embedder: Embedder | None = None) -> FastAPI:
    data = Path(data_dir or os.environ.get("MINIVEC_DATA", "minivec_data"))
    data.mkdir(parents=True, exist_ok=True)
    emb = embedder or get_embedder(os.environ.get("MINIVEC_EMBEDDER", "hashing"))
    collections: dict[str, Collection] = {}
    lock = threading.Lock()
    for sub in data.iterdir():
        if (sub / "config.json").exists():
            collections[sub.name] = Collection.load(sub)

    app = FastAPI(title="minivec", description="A vector database built from scratch (HNSW, IVF, PQ)")

    def get(name: str) -> Collection:
        if name not in collections:
            raise HTTPException(404, f"collection {name!r} not found")
        return collections[name]

    def vector_for(vec, text):
        if vec is not None:
            return vec
        if text is None:
            raise HTTPException(422, "provide either 'vector' or 'text'")
        return emb.embed([text])[0]

    @app.get("/health")
    def health():
        return {"status": "ok", "collections": len(collections)}

    @app.get("/collections")
    def list_collections():
        return [{"name": c.name, "count": len(c), "dim": c.dim, "metric": c.metric, "index": c.index_kind}
                for c in collections.values()]

    @app.post("/collections", status_code=201)
    def create(req: CreateCollection):
        if not NAME_RE.match(req.name):
            raise HTTPException(422, "name must be 1-64 chars of letters, digits, _ or -")
        if req.name in collections:
            raise HTTPException(409, "collection exists")
        try:
            col = Collection(req.name, req.dim or emb.dim, req.metric, req.index, req.index_params)
        except (ValueError, TypeError) as e:
            raise HTTPException(422, str(e)) from e
        with lock:
            collections[req.name] = col
            col.save(data / req.name)
        return {"name": col.name, "dim": col.dim}

    @app.delete("/collections/{name}")
    def drop(name: str):
        get(name)
        with lock:
            del collections[name]
            shutil.rmtree(data / name, ignore_errors=True)
        return {"deleted": name}

    @app.post("/collections/{name}/upsert")
    def upsert(name: str, req: Upsert):
        col = get(name)
        vectors = [vector_for(r.vector, r.text) for r in req.records]
        try:
            with lock:
                n = col.upsert([r.id for r in req.records], vectors, [r.metadata for r in req.records],
                               [r.text for r in req.records])
                col.save(data / name)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return {"upserted": n, "count": len(col)}

    @app.post("/collections/{name}/query")
    def query(name: str, req: Query):
        col = get(name)
        try:
            return {"results": col.query(vector_for(req.vector, req.text), req.k, req.where)}
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/collections/{name}/records/{rid}")
    def get_record(name: str, rid: str):
        rec = get(name).get(rid)
        if rec is None:
            raise HTTPException(404, "record not found")
        return rec

    @app.post("/collections/{name}/delete")
    def delete(name: str, ids: list[str]):
        col = get(name)
        with lock:
            n = col.delete(ids)
            col.save(data / name)
        return {"deleted": n, "count": len(col)}

    return app

