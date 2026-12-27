import os
import uuid
import time
import requests
import chromadb

from flask import Flask, request, jsonify, render_template
from pypdf import PdfReader
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from google import genai


# ============================================================
# 1. ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY missing. Check your .env file."
    )

gemini_client = genai.Client(api_key=GEMINI_API_KEY)


# ============================================================
# 2. APPLICATION CONFIGURATION
# ============================================================

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = "data"
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# Embedding model: converts PDF chunks and questions into vectors.
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Gemini is the primary answer-generation model.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# Ollama is used automatically if Gemini is unavailable.
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:0.5b")

# Keep the local request timeout generous because the local model
# may need more time when running on CPU.
OLLAMA_CHAT_TIMEOUT = 600

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


# ============================================================
# 3. CHROMADB CONFIGURATION
# ============================================================

chroma_client = chromadb.PersistentClient(path="chroma_db")

collection = chroma_client.get_or_create_collection(
    name="testing_documents",
    metadata={"hnsw:space": "cosine"}
)


# ============================================================
# 4. OLLAMA EMBEDDINGS
# ============================================================

def generate_embedding(text):
    """Generate an embedding using the local Ollama embedding model."""

    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": text
        },
        timeout=(10, 120)
    )

    response.raise_for_status()

    data = response.json()
    embeddings = data.get("embeddings")

    if not embeddings:
        raise ValueError("Ollama returned no embedding.")

    return embeddings[0]


# ============================================================
# 5. PDF TEXT EXTRACTION
# ============================================================

def extract_pdf(file_path):
    """Extract readable text from each PDF page."""

    reader = PdfReader(file_path)
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append({
                "text": text,
                "page": page_number
            })

    return documents


# ============================================================
# 6. TEXT CHUNKING
# ============================================================

def create_chunks(text, chunk_size=800, overlap=150):
    """Split page text into overlapping word-based chunks."""

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ============================================================
# 7. PROCESS AND STORE UPLOADED PDF
# ============================================================

def process_pdf(file_path, filename):
    """Extract, chunk, embed, and store PDF content in ChromaDB."""

    pages = extract_pdf(file_path)

    ids = []
    embeddings = []
    texts = []
    metadatas = []

    for page in pages:
        chunks = create_chunks(page["text"])

        for chunk in chunks:
            ids.append(str(uuid.uuid4()))
            embeddings.append(generate_embedding(chunk))
            texts.append(chunk)

            metadatas.append({
                "source": filename,
                "page": page["page"]
            })

    if not ids:
        raise ValueError(
            "No readable text found in this PDF. "
            "If it is a scanned PDF, OCR is required."
        )

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas
    )

    return len(ids)


# ============================================================
# 8. RETRIEVE RELEVANT DOCUMENT CHUNKS
# ============================================================

def retrieve_documents(question):
    """Find the three most relevant chunks for the user's question."""

    total_chunks = collection.count()

    if total_chunks == 0:
        raise ValueError("Please upload an SRS PDF first.")

    question_embedding = generate_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(3, total_chunks)
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    context_parts = []
    sources = []

    for document, metadata in zip(documents, metadatas):
        if not document or not metadata:
            continue

        # Limit each retrieved chunk so the small local model
        # does not receive an excessively large prompt.
        context_parts.append(document[:1500])

        source = {
            "document": metadata.get("source", "Unknown"),
            "page": metadata.get("page", "Unknown")
        }

        if source not in sources:
            sources.append(source)

    # Final safety limit for both Gemini and Ollama.
    context = "\n\n".join(context_parts)[:4500]

    print("Retrieved chunks:", len(context_parts))
    print("Retrieved context characters:", len(context))

    return context, sources


# ============================================================
# 9. BUILD PROMPT
# ============================================================

def create_prompt(question, context):
    """Create a concise prompt for either Gemini or Ollama."""

    return f"""
You are an AI Software Testing Assistant.

Answer the user's question using the document context below.
Treat the document as the primary source. Do not invent requirements.
If the document does not contain the requested information, say so.
Clearly label any additional testing suggestions as suggestions.

For test cases, include:
- Test Case ID
- Test Scenario
- Test Steps
- Test Data
- Expected Result
- Test Type (Positive or Negative)

Use simple, professional English and a clear structure.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
""".strip()


# ============================================================
# 10. GEMINI ANSWER GENERATION WITH RETRIES
# ============================================================

def generate_gemini_answer(prompt):
    """Try Gemini twice for temporary rate-limit/server errors."""

    max_attempts = 2

    for attempt in range(max_attempts):
        try:
            print(
                f"Trying Gemini model {GEMINI_MODEL} "
                f"(attempt {attempt + 1}/{max_attempts})"
            )

            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )

            answer = response.text

            if answer and answer.strip():
                print("Gemini generated the answer.")
                return answer.strip()

            raise RuntimeError("Gemini returned an empty response.")

        except Exception as error:
            error_code = getattr(error, "code", None)
            print("Gemini error:", str(error))

            # Retry only temporary API errors.
            if error_code in (429, 500, 502, 503, 504):
                if attempt < max_attempts - 1:
                    wait_seconds = 2 ** (attempt + 1)
                    print(f"Retrying Gemini in {wait_seconds} seconds...")
                    time.sleep(wait_seconds)
                    continue

            raise RuntimeError(f"Gemini unavailable: {error}") from error

    raise RuntimeError("Gemini request failed after retries.")


# ============================================================
# 11. LOCAL OLLAMA ANSWER GENERATION
# ============================================================

def generate_ollama_answer(prompt):
    """Generate an answer locally when Gemini cannot respond."""

    print(f"Using local Ollama model: {OLLAMA_CHAT_MODEL}")

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_CHAT_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False,
                "keep_alive": "10m",
                "options": {
                    "temperature": 0.2,
                    "num_ctx": 2048,
                    "num_predict": 256
                }
            },
            timeout=(10, OLLAMA_CHAT_TIMEOUT)
        )

        response.raise_for_status()

        data = response.json()
        answer = data.get("message", {}).get("content", "")

        if not answer or not answer.strip():
            raise RuntimeError("Ollama returned an empty response.")

        print("Ollama generated the answer.")
        return answer.strip()

    except requests.Timeout as error:
        raise RuntimeError(
            f"Ollama did not respond within {OLLAMA_CHAT_TIMEOUT} seconds."
        ) from error

    except requests.RequestException as error:
        raise RuntimeError(
            f"Could not call the Ollama chat API: {error}"
        ) from error


# ============================================================
# 12. GEMINI-FIRST, OLLAMA-FALLBACK ORCHESTRATION
# ============================================================

def generate_answer(question, context):
    """Try Gemini first; use local Ollama if Gemini fails."""

    prompt = create_prompt(question, context)

    try:
        answer = generate_gemini_answer(prompt)
        return answer, "Gemini"

    except Exception as gemini_error:
        print("Gemini failed. Switching to local Ollama.")
        print("Gemini failure reason:", str(gemini_error))

    try:
        answer = generate_ollama_answer(prompt)
        return answer, "Ollama Local"

    except Exception as ollama_error:
        print("Ollama fallback failed:", str(ollama_error))

        raise RuntimeError(
            "Gemini could not generate an answer and the local "
            f"Ollama model also failed: {ollama_error}"
        ) from ollama_error


# ============================================================
# 13. HOME ROUTE
# ============================================================

@app.route("/")
def home():
    return render_template("index.html")


# ============================================================
# 14. PDF UPLOAD API
# ============================================================

@app.route("/upload", methods=["POST"])
def upload_pdf():

    if "file" not in request.files:
        return jsonify({"error": "No file selected."}), 400

    file = request.files["file"]

    if not file.filename:
        return jsonify({"error": "Select a PDF file."}), 400

    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are allowed."}), 400

    filename = secure_filename(file.filename)

    if not filename:
        return jsonify({"error": "Invalid filename."}), 400

    file_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        f"{uuid.uuid4().hex}_{filename}"
    )

    try:
        file.save(file_path)

        total_chunks = process_pdf(file_path, filename)

        return jsonify({
            "message": "PDF uploaded and processed successfully!",
            "chunks": total_chunks
        }), 200

    except requests.RequestException as error:
        print("Ollama embedding error:", str(error))

        return jsonify({
            "error": f"Ollama embedding error: {error}"
        }), 503

    except Exception as error:
        print("PDF processing error:", str(error))

        return jsonify({"error": str(error)}), 500


# ============================================================
# 15. CHAT API
# ============================================================

@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Enter a question."}), 400

    if collection.count() == 0:
        return jsonify({
            "error": "Please upload an SRS PDF first."
        }), 400

    try:
        context, sources = retrieve_documents(question)

        answer, used_model = generate_answer(
            question,
            context
        )

        return jsonify({
            "answer": answer,
            "sources": sources,
            "model": used_model
        }), 200

    except requests.RequestException as error:
        print("Ollama connection error:", str(error))

        return jsonify({
            "error": f"Ollama connection failed: {error}"
        }), 503

    except Exception as error:
        print("AI chat error:", str(error))

        return jsonify({
            "error": f"AI response generation failed: {error}"
        }), 502


# ============================================================
# 16. RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
