import re
import json
import os
from datetime import datetime
import PyPDF2
import docx
import ollama
from sentence_transformers import SentenceTransformer, util
import tkinter as tk
from tkinter import filedialog

MEMORY_FILE = "memory.txt"

def pick_files():
    root = tk.Tk()
    root.withdraw()
    filepaths = filedialog.askopenfilenames(
        title="Select documents (hold Ctrl for multiple)",
        filetypes=[("Documents", "*.pdf *.docx *.txt")]
    )
    return list(filepaths)

def extract_pdf(filepath):
    text = ""
    with open(filepath, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()

def extract_docx(filepath):
    doc = docx.Document(filepath)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)

def extract_txt(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def extract_text(filepath):
    ext = filepath.rsplit(".", 1)[1].lower()
    if ext == "pdf":
        return extract_pdf(filepath)
    elif ext == "docx":
        return extract_docx(filepath)
    elif ext == "txt":
        return extract_txt(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def clean_text(text):
    text = re.sub(r'-\s*\n\s*', '', text)
    text = re.sub(r'\b([a-zA-Z] )+[a-zA-Z]\b', lambda m: m.group().replace(' ', ''), text)
    text = re.sub(r'([a-z]{2,})([A-Z][a-z])', r'\1 \2', text)
    text = re.sub(r'  +', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def chunk_text(text):
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"])', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

    if len(sentences) < 10:
        lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 15]
        chunks = []
        for i in range(0, len(lines), 3):
            group = " ".join(lines[i:i+3]).strip()
            if group:
                chunks.append(group)
        return chunks

    chunks = []
    for i in range(0, len(sentences), 1):
        group = " ".join(sentences[i:i+3]).strip()
        if len(group) > 30:
            chunks.append(group)
    return chunks

def load_retriever():
    print("Loading retrieval model...")
    retriever = SentenceTransformer('all-MiniLM-L6-v2')
    return retriever

def embed_chunks(retriever, chunks):
    embeddings = retriever.encode(chunks, show_progress_bar=False)
    return embeddings

def load_documents(filepaths, retriever):
    all_chunks = []
    all_sources = []

    actual_files = list(filepaths)

    if os.path.exists(MEMORY_FILE):
        memory_abs = os.path.abspath(MEMORY_FILE)
        existing_abs = [os.path.abspath(f) for f in actual_files]
        if memory_abs not in existing_abs:
            actual_files.append(MEMORY_FILE)

    for filepath in actual_files:
        if not os.path.exists(filepath):
            print(f"Skipping missing file: {filepath}")
            continue
        filename = os.path.basename(filepath)
        print(f"Processing {filename}...")
        raw = extract_text(filepath)
        clean = clean_text(raw)
        chunks = chunk_text(clean)
        all_chunks.extend(chunks)
        all_sources.extend([filename] * len(chunks))
        print(f"  → {len(chunks)} chunks")

    print(f"\nTotal: {len(all_chunks)} chunks across {len(actual_files)} file(s)")
    print("Embedding chunks...")
    embeddings = embed_chunks(retriever, all_chunks)
    return all_chunks, all_sources, embeddings

def normalize_question(question):
    filler = [
        "what is", "what are", "tell me about", "tell me",
        "can you", "could you", "please", "who is", "who are",
        "how many", "how much", "do you know", "i want to know"
    ]
    q = question.lower().strip("? ")
    for f in filler:
        q = q.replace(f, "").strip()
    return q if len(q) > 3 else question

def retrieve(question, chunks, sources, embeddings, retriever, top_k=5):
    normalized = normalize_question(question)
    variants = [
        question,
        normalized,
        "Tell me about " + normalized,
        "What is " + normalized,
        "List all " + normalized,
    ]
    best_indices = None
    best_score = -1

    for variant in variants:
        q_embedding = retriever.encode(variant)
        scores = util.cos_sim(q_embedding, embeddings)
        score = scores[0].max().item()
        if score > best_score:
            best_score = score
            top_k_safe = min(top_k, len(chunks))
            best_indices = scores[0].topk(top_k_safe).indices

    context_parts = []
    for idx in best_indices:
        context_parts.append(f"[From: {sources[idx]}]\n{chunks[idx]}")

    context = "\n\n".join(context_parts)
    return context, best_score

def save_session(chat_history, filepaths):
    if not chat_history:
        return
    os.makedirs("sessions", exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    filepath = f"sessions/session_{timestamp}.json"
    session_data = {
        "files": [os.path.abspath(f) for f in filepaths],
        "history": chat_history
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(session_data, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Session saved to {filepath}")

def load_session_file():
    if not os.path.exists("sessions"):
        print("No saved sessions found.")
        return None, None

    files = sorted(
        [f for f in os.listdir("sessions") if f.endswith(".json")],
        reverse=True
    )

    if not files:
        print("No saved sessions found.")
        return None, None

    print("\nAvailable sessions:")
    for i, f in enumerate(files):
        print(f"  [{i+1}] {f}")
    print("  [0] Start fresh\n")

    while True:
        choice = input("Select session number: ").strip()
        if choice == "0":
            return [], []
        if choice.isdigit() and 1 <= int(choice) <= len(files):
            filepath = f"sessions/{files[int(choice)-1]}"
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            history = data.get("history", [])
            filepaths = data.get("files", [])
            print(f"✓ Loaded session with {len(filepaths)} file(s) and {len(history)//2} exchanges.")
            return history, filepaths
        print("Invalid choice. Try again.")

def generate_answer(question, context, chat_history):
    system_message = {
        "role": "system",
        "content": (
            "You are a strict document Q&A assistant. "
            "Answer using ONLY the context provided in each message. "
            "You may use previous messages to resolve follow-up questions like 'him', 'it', 'that'. "
            "If the answer is not in the context, say exactly: "
            "'I could not find that in the document.' "
            "Never use outside knowledge. Never add extra information. Never make anything up. "
            "Keep answers concise and factual."
        )
    }

    current_message = {
        "role": "user",
        "content": f"Context from documents:\n{context}\n\nQuestion: {question}"
    }

    messages = [system_message] + chat_history + [current_message]

    response = ollama.chat(
        model="llama3.2",
        messages=messages,
        options={"temperature": 0.1}
    )

    return response["message"]["content"].strip()

def chat_loop(chunks, sources, embeddings, retriever, filepaths, chat_history):
    filenames = [os.path.basename(fp) for fp in filepaths]
    print(f"\n✓ Ready. Knowledge Base: {', '.join(filenames)}")
    print(f"  Total chunks: {len(chunks)}")
    print("─" * 50)
    print("\nAsk questions about your documents.")
    print("Type 'remember \"your text\"' to save a memory.")
    print("Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            save_session(chat_history, filepaths)
            print("Goodbye.")
            break

        mem_match = re.search(r'remember\s+"(.*?)"', question, re.IGNORECASE)
        if mem_match:
            memory_content = mem_match.group(1).strip()
            with open(MEMORY_FILE, "a", encoding="utf-8") as f:
                f.write(memory_content + ".\n")
            print(f'\n✓ Saved to memory: "{memory_content}"')
            print("(Restart the app to activate this memory in search)")
            print("─" * 50)
            continue

        context, confidence = retrieve(
            question, chunks, sources, embeddings, retriever, top_k=5
        )

        if confidence < 0.15:
            print("\nAnswer: I could not find relevant information about that in the document.")
            print(f"[Retrieval confidence: {confidence:.2f}]")
            print("─" * 50)
            continue

        print("\nThinking...", end="\r")

        chat_history = chat_history[-10:]

        answer = generate_answer(question, context, chat_history)

        chat_history.append({"role": "user", "content": question})
        chat_history.append({"role": "assistant", "content": answer})

        print(f"\nAnswer: {answer}")
        print(f"[Retrieval confidence: {confidence:.2f}]")
        print("─" * 50)

def main():
    print("=" * 50)
    print("  DoChat — Document Q&A (Local NLP + LLM)")
    print("=" * 50)

    chat_history = []
    filepaths = []

    load_prev = input("Load a previous session? (y/n): ").strip().lower()
    if load_prev == "y":
        chat_history, filepaths = load_session_file()
        if chat_history is None:
            chat_history = []
            filepaths = []

    if not filepaths:
        print("\nPlease select your knowledge base...")
        filepaths = pick_files()

    if not filepaths and not os.path.exists(MEMORY_FILE):
        print("No files selected. Exiting.")
        return

    retriever = load_retriever()
    chunks, sources, embeddings = load_documents(filepaths, retriever)

    if len(chunks) == 0:
        print("Could not extract any text.")
        return

    chat_loop(chunks, sources, embeddings, retriever, filepaths, chat_history)

if __name__ == "__main__":
    main()
