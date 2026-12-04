"""
Ingestion script — run this to load PDFs or PubMed papers
into the ChromaDB vector store.
"""
import os
import argparse
from utils.pdf_processor import PDFProcessor
from utils.vector_store import VectorStore
from utils.pubmed_fetcher import PubMedFetcher
from config import PAPERS_DIR


def ingest_pdfs():
    """Ingest all PDFs from the data/papers directory."""
    processor = PDFProcessor()
    store = VectorStore()

    chunks, metadata = processor.process_directory(PAPERS_DIR)

    if not chunks:
        print("⚠️ No chunks to ingest. Add PDF files to data/papers/")
        return

    store.add_chunks(chunks)

    stats = store.get_stats()
    print(f"\n📊 Vector store stats:")
    print(f"   Total chunks: {stats['total_chunks']}")
    print(f"   Collection: {stats['collection_name']}")


def ingest_pubmed(query, max_results=10):
    """Fetch papers from PubMed and ingest abstracts."""
    fetcher = PubMedFetcher()
    store = VectorStore()

    papers = fetcher.search_and_fetch(query, max_results)

    if not papers:
        print("⚠️ No papers found.")
        return

    # Convert abstracts to chunks format
    chunks = []
    for paper in papers:
        if not paper["abstract"]:
            continue
        chunks.append({
            "chunk_id": f"pubmed_{paper['pmid']}_abstract",
            "text": f"Title: {paper['title']}\n\nAbstract: {paper['abstract']}",
            "page": 1,
            "total_pages": 1,
            "source": paper["source"],
            "title": paper["title"],
            "author": ", ".join(paper["authors"][:3]),
            "filepath": paper["url"]
        })

    store.add_chunks(chunks)
    print(f"\n✅ Ingested {len(chunks)} PubMed abstracts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedGenAI Ingestion Script")
    parser.add_argument("--source", choices=["pdf", "pubmed"], default="pubmed")
    parser.add_argument("--query", type=str, default="endometriosis diagnosis machine learning")
    parser.add_argument("--max", type=int, default=10)
    args = parser.parse_args()

    if args.source == "pdf":
        print("📄 Ingesting PDFs...")
        ingest_pdfs()
    else:
        print(f"🔬 Fetching from PubMed: '{args.query}'")
        ingest_pubmed(args.query, args.max)