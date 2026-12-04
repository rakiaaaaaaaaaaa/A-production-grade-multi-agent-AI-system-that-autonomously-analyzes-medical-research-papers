import fitz  # PyMuPDF
import os
import re
from config import CHUNK_SIZE, CHUNK_OVERLAP, PAPERS_DIR


class PDFProcessor:
    """
    Handles PDF loading, text extraction and chunking
    for medical research papers.
    """

    def __init__(self):
        self.chunk_size = CHUNK_SIZE
        self.chunk_overlap = CHUNK_OVERLAP

    # ── Text extraction ───────────────────────────────────────────────
    def extract_text(self, pdf_path):
        """Extract text from PDF with page tracking and metadata."""
        doc = fitz.open(pdf_path)
        pages = []

        for page_num, page in enumerate(doc, start=1):
            text = page.get_text()
            text = re.sub(r'\n+', '\n', text).strip()
            text = re.sub(r'\s+', ' ', text)

            if text:
                pages.append({
                    "page": page_num,
                    "text": text,
                    "total_pages": len(doc)
                })

        doc.close()
        return pages

    def extract_metadata(self, pdf_path):
        """Extract PDF metadata — title, author, subject."""
        doc = fitz.open(pdf_path)
        metadata = doc.metadata
        doc.close()

        return {
            "title": metadata.get("title", os.path.basename(pdf_path)),
            "author": metadata.get("author", "Unknown"),
            "subject": metadata.get("subject", ""),
            "filename": os.path.basename(pdf_path),
            "filepath": pdf_path
        }

    # ── Chunking ──────────────────────────────────────────────────────
    def chunk_text(self, pages, metadata):
        """
        Split text into overlapping chunks.
        Each chunk carries full traceability metadata.
        """
        chunks = []

        for page_data in pages:
            text = page_data["text"]
            page_num = page_data["page"]
            words = text.split()

            if not words:
                continue

            start = 0
            while start < len(words):
                end = min(start + self.chunk_size, len(words))
                chunk_text = " ".join(words[start:end])

                chunks.append({
                    "chunk_id": f"{metadata['filename']}_p{page_num}_c{len(chunks)}",
                    "text": chunk_text,
                    "page": page_num,
                    "total_pages": page_data["total_pages"],
                    "source": metadata["filename"],
                    "title": metadata["title"],
                    "author": metadata["author"],
                    "filepath": metadata["filepath"]
                })

                start += self.chunk_size - self.chunk_overlap

        return chunks

    # ── Full pipeline ─────────────────────────────────────────────────
    def process(self, pdf_path):
        """Full pipeline: extract, chunk, return with metadata."""
        metadata = self.extract_metadata(pdf_path)
        pages = self.extract_text(pdf_path)
        chunks = self.chunk_text(pages, metadata)

        print(f"✅ Processed: {metadata['filename']}")
        print(f"   Pages: {len(pages)} | Chunks: {len(chunks)}")

        return chunks, metadata

    def process_directory(self, directory=None):
        """Process all PDFs in a directory."""
        directory = directory or PAPERS_DIR
        os.makedirs(directory, exist_ok=True)

        all_chunks = []
        all_metadata = []
        pdf_files = [f for f in os.listdir(directory) if f.endswith(".pdf")]

        if not pdf_files:
            print(f"⚠️ No PDF files found in {directory}")
            return [], []

        print(f"📄 Found {len(pdf_files)} PDF(s) to process...")

        for filename in pdf_files:
            pdf_path = os.path.join(directory, filename)
            try:
                chunks, metadata = self.process(pdf_path)
                all_chunks.extend(chunks)
                all_metadata.append(metadata)
            except Exception as e:
                print(f"❌ Error processing {filename}: {e}")

        print(f"\n✅ Total chunks created: {len(all_chunks)}")
        return all_chunks, all_metadata