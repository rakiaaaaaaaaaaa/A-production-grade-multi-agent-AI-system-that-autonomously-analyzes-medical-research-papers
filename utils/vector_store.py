import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from config import CHROMA_DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL, TOP_K_RESULTS
import os


class VectorStore:
    """
    Manages ChromaDB vector store with sentence-transformer embeddings.
    Handles document storage and semantic similarity search.
    """

    def __init__(self):
        os.makedirs(CHROMA_DB_PATH, exist_ok=True)
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"🔌 Loading embedding model: {EMBEDDING_MODEL}")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        print(f"✅ Embedding model loaded")

    # ── Embedding ─────────────────────────────────────────────────────
    def embed(self, texts):
        """Generate embeddings for a list of texts."""
        embeddings = self.embedder.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        return embeddings.tolist()

    # ── Indexing ──────────────────────────────────────────────────────
    def add_chunks(self, chunks):
        """Add document chunks to ChromaDB."""
        if not chunks:
            print("⚠️ No chunks to add")
            return

        texts = [c["text"] for c in chunks]
        ids = [c["chunk_id"] for c in chunks]
        metadatas = [{
            "page": c["page"],
            "source": c["source"],
            "title": c["title"],
            "author": c["author"],
            "filepath": c["filepath"]
        } for c in chunks]

        print(f"🔢 Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embed(texts)

        # Add in batches of 100
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            self.collection.add(
                embeddings=embeddings[i:i + batch_size],
                documents=texts[i:i + batch_size],
                ids=ids[i:i + batch_size],
                metadatas=metadatas[i:i + batch_size]
            )

        print(f"✅ Added {len(chunks)} chunks to ChromaDB")
        print(f"📊 Total documents in store: {self.collection.count()}")

    # ── Search ────────────────────────────────────────────────────────
    def search(self, query, top_k=None):
        """Semantic similarity search."""
        top_k = top_k or TOP_K_RESULTS

        if self.collection.count() == 0:
            return []

        query_embedding = self.embed([query])[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        formatted = []
        for i in range(len(results["documents"][0])):
            formatted.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i]
            })

        return formatted

    # ── Utils ─────────────────────────────────────────────────────────
    def get_stats(self):
        """Return store statistics."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": COLLECTION_NAME,
            "embedding_model": EMBEDDING_MODEL
        }

    def clear(self):
        """Clear all documents from the store."""
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        print("🗑️ Vector store cleared")