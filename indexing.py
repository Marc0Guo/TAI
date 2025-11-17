"""
RAG Pipeline
Chunks content, generates embeddings using Ollama, and stores in Chroma.
"""

import json
import requests
import chromadb
from chromadb.config import Settings
from chromadb import PersistentClient
from typing import List, Dict, Optional
import time


class Info201Indexing:
    """Handles indexing of Info201 book content for RAG."""

    OLLAMA_API_URL = "http://localhost:11434/api/embeddings"
    EMBEDDING_MODEL = "nomic-embed-text"

    def __init__(self, collection_name: str = "info201_book", persist_directory: str = "./chroma_db"):
        """Initialize the indexing pipeline."""
        self.collection_name = collection_name
        # Use persistent storage
        self.client = PersistentClient(path=persist_directory)

        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"Using existing collection: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Info201 book content for RAG"}
            )
            print(f"Created new collection: {collection_name}")

    def load_data(self, json_file: str) -> List[Dict]:
        """Load data from JSON file."""
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Loaded {len(data)} entries from {json_file}")
        return data

    def chunk_text(self, text: str, min_chunk_size: int = 300, max_chunk_size: int = 600) -> List[str]:
        """
        Chunk text into pieces of 300-600 characters.
        Tries to break at sentence boundaries when possible.
        """
        if not text or len(text.strip()) == 0:
            return []

        chunks = []
        text = text.strip()

        # If text is already within chunk size, return as is
        if len(text) <= max_chunk_size:
            return [text]

        # Split by sentences first (period, exclamation, question mark)
        sentences = []
        current_sentence = ""

        for char in text:
            current_sentence += char
            if char in '.!?':
                sentences.append(current_sentence.strip())
                current_sentence = ""

        # Add remaining text
        if current_sentence.strip():
            sentences.append(current_sentence.strip())

        # Combine sentences into chunks
        current_chunk = ""
        for sentence in sentences:
            # If adding this sentence would exceed max_chunk_size, save current chunk
            if current_chunk and len(current_chunk) + len(sentence) + 1 > max_chunk_size:
                if len(current_chunk) >= min_chunk_size:
                    chunks.append(current_chunk)
                    current_chunk = sentence
                else:
                    # Current chunk is too small, add sentence anyway
                    current_chunk += " " + sentence
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence

        # Add final chunk
        if current_chunk:
            chunks.append(current_chunk)

        # If we have chunks that are too small, merge them
        merged_chunks = []
        i = 0
        while i < len(chunks):
            current = chunks[i]
            # Try to merge with next chunk if current is too small
            if len(current) < min_chunk_size and i + 1 < len(chunks):
                merged = current + " " + chunks[i + 1]
                if len(merged) <= max_chunk_size:
                    merged_chunks.append(merged)
                    i += 2
                    continue
            merged_chunks.append(current)
            i += 1

        return merged_chunks

    def get_embedding(self, text: str) -> Optional[List[float]]:
        """Get embedding for text using Ollama API."""
        try:
            response = requests.post(
                self.OLLAMA_API_URL,
                json={
                    "model": self.EMBEDDING_MODEL,
                    "prompt": text
                },
                timeout=30
            )
            response.raise_for_status()
            result = response.json()
            return result.get("embedding")
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return None

    def process_entry(self, entry: Dict, chunk_id_prefix: str = "") -> List[Dict]:
        """
        Process a single entry: chunk content and prepare for indexing.
        Returns list of chunk dictionaries ready for Chroma.
        """
        chunks_to_index = []

        # Combine text_chunk and code_block into searchable content
        content_parts = []

        if entry.get('text_chunk'):
            content_parts.append(entry['text_chunk'])

        if entry.get('code_block'):
            # Include code block as part of the content
            content_parts.append(f"\n\nCode example:\n{entry['code_block']}")

        full_content = " ".join(content_parts)

        if not full_content.strip():
            return []

        # Chunk the content
        text_chunks = self.chunk_text(full_content)

        # Prepare chunks for indexing
        for idx, chunk_text in enumerate(text_chunks):
            chunk_id = f"{chunk_id_prefix}_chunk_{idx}"

            chunk_data = {
                "id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    "chapter_title": entry.get("chapter_title", ""),
                    "section_title": entry.get("section_title", ""),
                    "url": entry.get("url", ""),
                    "has_code": bool(entry.get("code_block")),
                    "chunk_index": idx,
                    "total_chunks": len(text_chunks)
                }
            }

            # Include code_block in metadata if it exists and this chunk contains it
            if entry.get("code_block") and entry["code_block"] in chunk_text:
                chunk_data["metadata"]["code_block"] = entry["code_block"]

            chunks_to_index.append(chunk_data)

        return chunks_to_index

    def index_data(self, data: List[Dict], batch_size: int = 10):
        """
        Index all data entries into Chroma.
        Processes in batches to handle embeddings efficiently.
        """
        all_chunks = []

        print("\nProcessing entries and chunking content...")
        for entry_idx, entry in enumerate(data):
            chunk_id_prefix = f"entry_{entry_idx}"
            chunks = self.process_entry(entry, chunk_id_prefix)
            all_chunks.extend(chunks)

            if (entry_idx + 1) % 50 == 0:
                print(f"Processed {entry_idx + 1}/{len(data)} entries, created {len(all_chunks)} chunks so far...")

        print(f"\nTotal chunks created: {len(all_chunks)}")
        print("Generating embeddings and indexing into Chroma...")

        # Process in batches
        total_batches = (len(all_chunks) + batch_size - 1) // batch_size

        for batch_idx in range(0, len(all_chunks), batch_size):
            batch = all_chunks[batch_idx:batch_idx + batch_size]
            current_batch_num = (batch_idx // batch_size) + 1

            print(f"Processing batch {current_batch_num}/{total_batches} ({len(batch)} chunks)...")

            # Get embeddings for batch
            texts = [chunk["text"] for chunk in batch]
            embeddings = []

            for text in texts:
                embedding = self.get_embedding(text)
                if embedding:
                    embeddings.append(embedding)
                else:
                    # If embedding fails, skip this chunk
                    print(f"Warning: Failed to get embedding for chunk, skipping...")
                    continue

                # Small delay to avoid overwhelming Ollama
                time.sleep(0.1)

            # Prepare data for Chroma (only chunks with successful embeddings)
            valid_chunks = []
            valid_embeddings = []
            valid_metadatas = []
            valid_ids = []

            for i, chunk in enumerate(batch):
                if i < len(embeddings):
                    valid_chunks.append(chunk["text"])
                    valid_embeddings.append(embeddings[i])
                    valid_metadatas.append(chunk["metadata"])
                    valid_ids.append(chunk["id"])

            # Add to Chroma collection
            if valid_chunks:
                self.collection.add(
                    embeddings=valid_embeddings,
                    documents=valid_chunks,
                    metadatas=valid_metadatas,
                    ids=valid_ids
                )
                print(f"  Added {len(valid_chunks)} chunks to collection")

        print(f"\nIndexing complete! Total chunks indexed: {len(all_chunks)}")

    def get_collection_info(self):
        """Get information about the indexed collection."""
        count = self.collection.count()
        print(f"\nCollection '{self.collection_name}' contains {count} chunks")
        return count


def main():
    """Main function to run the indexing pipeline."""
    print("Starting Info201 Book Indexing Pipeline...")

    # Initialize indexing
    indexing = Info201Indexing()

    # Load data from ingestion output
    data_file = "info201_data.json"
    print(f"\nLoading data from {data_file}...")
    data = indexing.load_data(data_file)

    # Index the data
    indexing.index_data(data, batch_size=10)

    # Show collection info
    indexing.get_collection_info()

    print("\nIndexing pipeline complete!")


if __name__ == "__main__":
    main()

