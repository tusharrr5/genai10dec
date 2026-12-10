import os
import re
import fitz  # PyMuPDF for reading PDF files
import chromadb
from google import genai

# System instruction for Gemini
SYSTEM_INSTRUCTION = """You are a compassionate life guidance assistant inspired by the Bhagavad Gita. Based only on the provided context, identify the most relevant teaching for the user's problem.

Provide:
1. Relevant Bhagavad Gita passage.
2. Chapter and verse number, only if present in the retrieved context.
3. Meaning in simple English.
4. How this teaching relates to the user's problem.
5. One practical action the user can take today.

Be supportive, respectful and easy to understand. Never invent a verse, quotation or reference. Clearly distinguish original passages from commentary. If the context is insufficient, admit it.

Do not present spiritual guidance as a replacement for professional medical or mental health support."""


def load_pdf(pdf_path="The Bhagavad Gita.pdf"):
    # Open the PDF and extract readable English text with page numbers
    doc = fitz.open(pdf_path)
    pages = []
    for page_num in range(len(doc)):
        text = doc[page_num].get_text("text")
        # Keep only non-empty lines and remove extra whitespace
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        clean_text = " ".join(lines)
        clean_text = re.sub(r"\s+", " ", clean_text)
        if len(clean_text) > 50:  # Skip nearly empty pages
            pages.append({"page": page_num + 1, "text": clean_text})
    doc.close()
    return pages


def create_chunks(pages):
    # Split each page into sentences and group every 3 sentences into a chunk
    chunks = []
    chunk_id = 0
    for page in pages:
        sentences = re.split(r"(?<=[.!?])\s+", page["text"])
        for i in range(0, len(sentences), 3):
            chunk_text = " ".join(sentences[i : i + 3]).strip()
            if len(chunk_text) > 30:
                chunks.append({
                    "id": f"chunk_{chunk_id}",
                    "text": chunk_text,
                    "page": page["page"],
                })
                chunk_id += 1
    return chunks


def store_embeddings(chunks):
    # Connect to local ChromaDB and create/load the collection
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(
        name="bhagavad_gita",
        metadata={"hnsw:space": "cosine"},
    )

    # Only index the PDF if the database is empty
    if collection.count() == 0:
        print("Indexing Bhagavad Gita into ChromaDB...")
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            collection.add(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[{"page": c["page"]} for c in batch],
            )
        print(f"Stored {collection.count()} chunks in ChromaDB.")
    else:
        print(f"Loaded existing database with {collection.count()} chunks.")
    return collection


def retrieve_context(collection, question):
    # Search ChromaDB for the 3 most relevant chunks
    results = collection.query(query_texts=[question], n_results=3)
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    print("\n--- Retrieved Passages ---")
    context_parts = []
    for doc, meta in zip(documents, metadatas):
        page_num = meta["page"]
        print(f"[Page {page_num}] {doc}\n")
        context_parts.append(f"(Page {page_num}) {doc}")
    return "\n\n".join(context_parts)


def generate_answer(question, context):
    # Use Gemini API if GEMINI_API_KEY is available; otherwise use retrieval-only mode
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("\n[Retrieval-Only Mode: GEMINI_API_KEY not found]")
        print("Please review the retrieved passages above for guidance.")
        return

    try:
        client = genai.Client(api_key=api_key)
        prompt = f"{SYSTEM_INSTRUCTION}\n\nContext:\n{context}\n\nUser Problem: {question}"
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        print("\n--- Gita Guide ---")
        print(response.text)
    except Exception as e:
        print(f"\n[Retrieval-Only Mode: Gemini API error ({e})]")
        print("Please review the retrieved passages above for guidance.")


def main():
    print("Welcome to Gita Guide - Life Guidance Using RAG")
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(
        name="bhagavad_gita",
        metadata={"hnsw:space": "cosine"},
    )

    # Index PDF only if collection is empty
    if collection.count() == 0:
        pages = load_pdf()
        chunks = create_chunks(pages)
        collection = store_embeddings(chunks)
    else:
        print(f"Loaded existing database with {collection.count()} chunks.")

    # Interactive loop for user questions
    while True:
        question = input("\nTell me about your problem (or type 'exit'): ").strip()
        if question.lower() == "exit":
            print("Goodbye! Wishing you peace and clarity.")
            break
        if not question:
            continue
        context = retrieve_context(collection, question)
        generate_answer(question, context)


if __name__ == "__main__":
    main()
