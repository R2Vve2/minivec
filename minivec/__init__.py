"""minivec: a vector database built from scratch (Flat, HNSW, IVF, PQ) with filtering, persistence and a
REST API."""

from .collection import Collection
from .indexes import FlatIndex, HNSWIndex, IVFIndex, PQIndex, make_index

__all__ = ["Collection", "FlatIndex", "HNSWIndex", "IVFIndex", "PQIndex", "make_index"]
__version__ = "0.1.0"
