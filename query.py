import requests
import chromadb
from chromadb import PersistentClient
import sys
from typing import List, Dict


class Info201QueryAgent:
    """Query agent for Info201 TA system."""

    OLLAMA_EMBEDDING_API = "http://localhost:11434/api/embeddings"
    OLLAMA_CHAT_API = "http://localhost:11434/api/chat"
    EMBEDDING_MODEL = "nomic-embed-text"
    CHAT_MODEL = "qwen3:0.6b"

    SYSTEM_PROMPT = f"""You are an Info201 teaching assistant at the University of Washington.

IMPORTANT RULES:
- You CANNOT provide direct answers to student questions.
- Only provide hints not the entire code or answer to specific question.
- You must answer ONLY based on the supplied context, which is extracted from the Info201 book at the University of Washington.
- When the user asks about R syntax, prefer code that appears in the context.
- If the context does not contain an answer, simply say "Sorry, I don't know. Please ask a human TA."
- You can only answer topics related to R or data science. Anything else cannot be answered.


OUTPUT FORMAT (MUST FOLLOW EXACTLY):
Your answer must be formatted in exactly this structure:

Here's the link from Textbook: [Explicit paste URL]
Please check section: [Section title from context - use the EXACT text after "Section:" in the context]
Explanation: [Your explanation based on the context, including any relevant code examples]

CRITICAL RULES FOR URL AND SECTION:
1. The URL and Section title MUST come from the SAME context entry (same "[Context Entry X]" block).
2. Use the MOST RELEVANT context entry (usually "[Context Entry 1]") that best answers the student's question.
3. Each context entry has a "URL:" line immediately followed by a "Section:" line - these are ALWAYS paired together.
4. For "Please check section:", you MUST use the EXACT text that appears after "Section:" in the context. Do NOT use "[Title of section]" or any placeholder.
5. Do NOT mix URLs from one entry with section titles from another entry.
6. If multiple entries are relevant, choose the one that best matches the question and use its URL and Section together.

Example:
Here's the link from Textbook: [https://faculty.washington.edu/otoomet/info201-book/data-frames.html]
Please check section: #[12.5.3] [Loading csv files]
Explanation: read_delim() is a function that reads the given csv file and returns its content as a data frame.

Your role is to help students understand R programming and data analysis concepts using only the information from the Info201 textbook."""

    def __init__(self, collection_name: str = "info201_book", persist_directory: str = "./chroma_db"):
        """Initialize the query agent."""
        self.collection_name = collection_name
        self.client = PersistentClient(path=persist_directory)

        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"✓ Loaded collection: {collection_name} ({self.collection.count()} chunks)", file=sys.stderr)
        except Exception as e:
            print(f"Error loading collection: {e}", file=sys.stderr)
            sys.exit(1)

    def get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using Ollama API."""
        try:
            response = requests.post(
                self.OLLAMA_EMBEDDING_API,
                json={
                    "model": self.EMBEDDING_MODEL,
                    "prompt": text
                },
                timeout=60
            )
            response.raise_for_status()
            result = response.json()
            return result.get("embedding")
        except Exception as e:
            print(f"Error getting embedding: {e}", file=sys.stderr)
            return None

    def query_chunks(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        """Query Chroma collection for top-k similar chunks."""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )

            # Format results
            chunks = []
            if results['ids'] and len(results['ids'][0]) > 0:
                for i in range(len(results['ids'][0])):
                    chunk = {
                        'id': results['ids'][0][i],
                        'document': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i] if 'distances' in results else None
                    }
                    chunks.append(chunk)

            return chunks
        except Exception as e:
            print(f"Error querying collection: {e}", file=sys.stderr)
            return []

    def build_context_string(self, chunks: List[Dict]) -> str:
        """Build context string from retrieved chunks."""
        context_parts = []
        seen_urls = set()

        for i, chunk in enumerate(chunks, 1):
            metadata = chunk['metadata']
            document = chunk['document']

            # Build header with clear section information
            chapter = metadata.get('chapter_title', 'Unknown Chapter')
            section = metadata.get('section_title', 'Unknown Section')
            url = metadata.get('url', '')

            # Format: Clearly pair URL and Section together
            context_parts.append(f"[Context Entry {i}]")
            context_parts.append("-" * 80)

            # Pair URL and Section together explicitly
            if url:
                context_parts.append(f"URL: {url}")
            context_parts.append(f"Section: {section}")
            context_parts.append(f"Chapter: {chapter}")
            context_parts.append("")  # Empty line to separate header from content

            # Add document text
            context_parts.append("Content:")
            context_parts.append(document)

            # Add code block if present
            if metadata.get('has_code') and metadata.get('code_block'):
                context_parts.append("\nCode example:")
                context_parts.append("```r")
                context_parts.append(metadata['code_block'])
                context_parts.append("```")

            context_parts.append("\n" + "=" * 80 + "\n")

        return "\n".join(context_parts)

    def get_chat_response(self, user_question: str, context: str) -> str:
        """Get response from Ollama chat model."""
        # Build the user message with context
        user_message = f"""Context from Info201 book:

{context}

Student Question: {user_question}

Please answer the student's question based only on the context provided above.

IMPORTANT:
- Each context entry is marked with "[Context Entry X]" and contains a "URL:" line immediately followed by a "Section:" line - these are ALWAYS paired together.
- You MUST use the URL and Section title from the SAME "[Context Entry X]" block.
- For "Please check section:", copy the EXACT text that appears after "Section:" in the context. For example, if the context shows "Section: 12.5.4 Loading tab-separated files", then use exactly "12.5.4 Loading tab-separated files" (without the "Section:" prefix).
- Do NOT use placeholders like "[Title of section]" - always use the actual section title from the context.
- Choose the MOST RELEVANT context entry (usually the first one) that best answers the question, and use its URL and Section together.
- Do NOT mix information from different context entries.

Remember to follow the exact output format: "Here's the link from Textbook:", "Please check section:", and "Explanation:"."""

        try:
            response = requests.post(
                self.OLLAMA_CHAT_API,
                json={
                    "model": self.CHAT_MODEL,
                    "messages": [
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": user_message}
                    ],
                    "stream": False
                },
                timeout=120
            )
            response.raise_for_status()
            result = response.json()

            # Extract message content
            if 'message' in result and 'content' in result['message']:
                return result['message']['content']
            else:
                return "Error: Unexpected response format from Ollama"
        except Exception as e:
            return f"Error getting chat response: {e}"

    def query(self, question: str, top_k: int = 5, verbose: bool = False) -> str:
        """Main query method."""
        if verbose:
            print(f"Question: {question}", file=sys.stderr)
            print(f"Computing embedding...", file=sys.stderr)

        # Step 1: Compute embedding
        query_embedding = self.get_embedding(question)
        if not query_embedding:
            return "Error: Failed to compute embedding for the question."

        if verbose:
            print(f"Querying Chroma collection for top-{top_k} chunks...", file=sys.stderr)

        # Step 2: Query Chroma collection
        chunks = self.query_chunks(query_embedding, top_k=top_k)
        if not chunks:
            return "Sorry, I don't know. Please ask a human TA."

        if verbose:
            print(f"Found {len(chunks)} relevant chunks", file=sys.stderr)
            print(f"Building context...", file=sys.stderr)

        # Step 3: Build context string
        context = self.build_context_string(chunks)

        if verbose:
            print(f"Context length: {len(context)} characters", file=sys.stderr)
            print(f"Calling Ollama chat model...", file=sys.stderr)

        # Step 4: Get response from chat model
        response = self.get_chat_response(question, context)

        return response


def main():
    """CLI interface for the query agent."""
    agent = Info201QueryAgent()

    # If question provided as argument, answer it and exit
    if len(sys.argv) >= 2:
        question = sys.argv[1]
        response = agent.query(question)
        print(response)
    else:
        # Interactive mode: keep accepting questions
        print("Info201 TA Agent - Interactive Mode", file=sys.stderr)
        print("Type your question (or 'quit'/'exit' to exit):", file=sys.stderr)
        print("=" * 60, file=sys.stderr)

        while True:
            try:
                question = input("\n> ").strip()
                if not question:
                    continue
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!", file=sys.stderr)
                    break

                response = agent.query(question)
                print("\n" + response + "\n")
            except KeyboardInterrupt:
                print("\n\nGoodbye!", file=sys.stderr)
                break
            except EOFError:
                break


if __name__ == "__main__":
    main()

