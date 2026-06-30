"""
RAG layer: ingests the support knowledge base into a local Chroma vector
store and exposes a simple retrieval interface used by the answer agent.

Embedding strategy: Chroma's default embedding function requires
downloading ONNX model weights at runtime, which is brittle in locked-down
or offline environments (corporate proxies, CI runners, air-gapped client
infra -- exactly where a B2B support tool is often deployed). Instead this
uses a custom TF-IDF embedding function (scikit-learn), which is fully
local, deterministic, and has zero external download dependency. For a
knowledge base of this size, TF-IDF retrieval quality is comparable to a
small neural embedder; at production scale this is the one component
designed to be swapped for Voyage/OpenAI/Anthropic embeddings plus a
managed store such as Pinecone, without changing any calling code, since
both speak the same KnowledgeBase.search() interface.
"""
from __future__ import annotations

import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb import EmbeddingFunction, Documents, Embeddings
from sklearn.feature_extraction.text import TfidfVectorizer

from app.models.schemas import RetrievedPassage

KB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "knowledge_base" / "articles.json"
COLLECTION_NAME = "support_kb"


class TfidfEmbeddingFunction(EmbeddingFunction):
    """
    Local, dependency-light embedding function. Fits a TF-IDF vectorizer
    over the corpus at ingest time and reuses it for query-time embedding,
    so corpus and query vectors live in the same feature space.
    """

    def __init__(self):
        self._vectorizer: TfidfVectorizer | None = None
        self._dim = 0

    def fit(self, corpus: list[str]) -> None:
        self._vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
        self._vectorizer.fit(corpus)
        self._dim = len(self._vectorizer.get_feature_names_out())

    @staticmethod
    def name() -> str:
        return "tfidf_local"

    def get_config(self) -> dict:
        # No persisted config needed: the vectorizer is refit from the
        # source articles.json on each process start via ingest().
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "TfidfEmbeddingFunction":
        return TfidfEmbeddingFunction()

    def __call__(self, input: Documents) -> Embeddings:
        if self._vectorizer is None:
            # Queries can arrive before fit() in edge cases (e.g. empty KB);
            # fail loudly rather than silently returning zero vectors.
            raise RuntimeError("TfidfEmbeddingFunction used before fit(); ingest the KB first.")
        matrix = self._vectorizer.transform(input)
        return matrix.toarray().tolist()


class KnowledgeBase:
    """Thin wrapper around a Chroma collection for the support KB."""

    def __init__(self, persist_directory: str | None = None):
        self._embedder = TfidfEmbeddingFunction()
        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
        else:
            self._client = chromadb.Client(Settings(anonymized_telemetry=False))
        self._collection = self._client.get_or_create_collection(
            COLLECTION_NAME, embedding_function=self._embedder
        )

    def ingest(self, force: bool = False) -> int:
        """Load articles.json into the vector store. Returns count ingested."""
        if force:
            self._client.delete_collection(COLLECTION_NAME)
            self._collection = self._client.get_or_create_collection(
                COLLECTION_NAME, embedding_function=self._embedder
            )

        if self._collection.count() > 0 and not force:
            return self._collection.count()

        with open(KB_PATH) as f:
            articles = json.load(f)

        documents = [f"{a['title']}\n\n{a['content']}" for a in articles]
        self._embedder.fit(documents)

        self._collection.add(
            ids=[a["id"] for a in articles],
            documents=documents,
            metadatas=[
                {"title": a["title"], "escalation_required": a.get("metadata", {}).get("escalation_required", False)}
                for a in articles
            ],
        )
        return len(articles)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedPassage]:
        """Return the top_k most relevant KB passages for a query."""
        results = self._collection.query(query_texts=[query], n_results=top_k)

        passages = []
        docs = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        for doc, dist, meta in zip(docs, distances, metadatas):
            # Chroma returns squared L2 distance by default; convert to a
            # rough 0-1 relevance score for readability in the UI/logs.
            relevance = max(0.0, 1.0 - dist / 2)
            passages.append(
                RetrievedPassage(
                    source=meta.get("title", "Unknown"),
                    content=doc,
                    relevance_score=round(relevance, 3),
                )
            )
        return passages

    def requires_escalation_flag(self, source_title: str) -> bool:
        """Check whether a given KB article is flagged as escalation-only."""
        result = self._collection.get(where={"title": source_title})
        metadatas = result.get("metadatas", [])
        return bool(metadatas and metadatas[0].get("escalation_required"))


_kb_singleton: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    """Lazily initialize and return a process-wide KnowledgeBase instance."""
    global _kb_singleton
    if _kb_singleton is None:
        _kb_singleton = KnowledgeBase()
        _kb_singleton.ingest()
    return _kb_singleton
