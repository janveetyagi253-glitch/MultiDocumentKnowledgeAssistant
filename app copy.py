
import os
import re
import json
import uuid
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables from .env
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf"}
MAX_FILE_SIZE = 25 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

# Document storage
documents = []
document_files = {}


# Extract text from PDF
def extract_pdf_text(file_path):
    reader = PdfReader(str(file_path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append((page_number, text.strip()))

    return pages


# Split text into smaller chunks
def split_into_chunks(text, chunk_size=180, overlap=35):
    words = text.split()
    chunks = []

    step = max(1, chunk_size - overlap)

    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size]).strip()

        if chunk:
            chunks.append(chunk)

    return chunks


# Index uploaded PDF
def index_pdf(file_path, display_name=None):
    display_name = display_name or file_path.name

    pages = extract_pdf_text(file_path)

    if not pages:
        raise ValueError(
            "No selectable text found. This may be a scanned PDF; OCR is not enabled."
        )

    doc_id = file_path.stem

    document_files[doc_id] = {
        "id": doc_id,
        "filename": display_name,
        "path": str(file_path),
        "pages": len(pages)
    }

    documents[:] = [
        d for d in documents
        if d["document_id"] != doc_id
    ]

    for page_number, page_text in pages:

        for chunk_number, chunk in enumerate(
            split_into_chunks(page_text), start=1
        ):

            documents.append({
                "document_id": doc_id,
                "source": display_name,
                "page": page_number,
                "chunk": chunk_number,
                "text": chunk
            })

    return document_files[doc_id]


# Rebuild index after restart
def rebuild_index():

    for path in sorted(UPLOAD_FOLDER.glob("*.pdf")):

        try:
            index_pdf(
                path,
                path.name.split("__", 1)[-1]
            )

        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")


# Gemini AI integration
def gemini_text(prompt):

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        return None

    import urllib.request

    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.0-flash"
    ).strip()

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 1800
        }
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=45) as response:

        result = json.loads(
            response.read().decode("utf-8")
        )

    return result["candidates"][0]["content"]["parts"][0]["text"]


# Find document ID
def get_doc_id(filename):

    for doc_id, item in document_files.items():

        if item["filename"] == filename:
            return doc_id

    return None


# Select document chunks
def selected_chunks(filename=None):

    if not filename or filename == "__all__":
        return documents

    doc_id = get_doc_id(filename)

    return [
        d for d in documents
        if d["document_id"] == doc_id
    ]


# Build AI context
def get_context(items, limit=22000):

    blocks = []
    used = 0

    for item in items:

        block = (
            f"Source: {item['source']} | "
            f"Page: {item['page']}\n{item['text']}"
        )

        if used + len(block) > limit:
            break

        blocks.append(block)
        used += len(block)

    return "\n\n".join(blocks)


# Search relevant chunks
def retrieve(question, filename=None, top_k=5):

    pool = selected_chunks(filename)

    if not pool:
        return []

    corpus = [
        item["text"]
        for item in pool
    ]

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=25000
        )

        matrix = vectorizer.fit_transform(
            corpus + [question]
        )

        scores = cosine_similarity(
            matrix[-1],
            matrix[:-1]
        ).flatten()

    except ValueError:
        return []

    indices = scores.argsort()[::-1][:top_k]

    results = []

    for idx in indices:

        if scores[idx] > 0:

            item = pool[int(idx)]

            results.append({
                **item,
                "score": round(float(scores[idx]), 3)
            })

    return results


# File size error
@app.errorhandler(413)
def too_large(_error):

    return jsonify({
        "error": "File is too large. Maximum allowed size is 25 MB per request."
    }), 413


# Home page
@app.route("/")
def home():

    return render_template("index.html")


# Dashboard statistics
@app.get("/api/stats")
def stats():

    unique_pages = {
        (d["document_id"], d["page"])
        for d in documents
    }

    return jsonify({

        "total_documents": len(document_files),

        "total_pages": len(unique_pages),

        "total_chunks": len(documents),

        "documents": [
            {
                "id": d["id"],
                "filename": d["filename"],
                "pages": d["pages"]
            }
            for d in sorted(
                document_files.values(),
                key=lambda x: x["filename"].lower()
            )
        ],

        "ai_enabled": bool(
            os.getenv("GEMINI_API_KEY", "").strip()
        )
    })


# Upload PDFs
@app.post("/api/upload")
def upload():

    incoming = request.files.getlist("files")

    if not incoming or all(not f.filename for f in incoming):

        return jsonify({
            "error": "Select at least one PDF first."
        }), 400

    added = []
    errors = []

    for file in incoming:

        if not file.filename:
            continue

        if Path(file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:

            errors.append(
                f"{file.filename}: only PDF files are supported."
            )

            continue

        original = secure_filename(
            Path(file.filename).name
        )

        if not original:

            errors.append(
                "A selected file has an invalid filename."
            )

            continue

        unique_name = (
            f"{uuid.uuid4().hex[:10]}__{original}"
        )

        destination = UPLOAD_FOLDER / unique_name

        try:

            file.save(destination)

            metadata = index_pdf(
                destination,
                original
            )

            added.append(metadata)

        except Exception as exc:

            destination.unlink(missing_ok=True)

            errors.append(
                f"{original}: {exc}"
            )

    return jsonify({

        "message": f"Indexed {len(added)} PDF document(s).",

        "files": added,

        "errors": errors

    }), (200 if added else 400)


# Ask questions from PDFs
@app.post("/api/ask")
def ask():

    data = request.get_json(silent=True) or {}

    question = (
        data.get("question") or ""
    ).strip()

    filename = data.get("file") or "__all__"

    if not question:

        return jsonify({
            "error": "Type a question first."
        }), 400

    matches = retrieve(
        question,
        filename,
        top_k=5
    )

    if not matches:

        return jsonify({

            "answer": (
                "I couldn't find relevant information in the selected PDF documents. "
                "Try a more specific question or upload a text-based PDF."
            ),

            "sources": []

        })

    context = get_context(
        matches,
        14000
    )

    answer = None

    try:

        answer = gemini_text(

            "You are a careful academic document assistant. "
            "Answer using ONLY the context. "
            "If the context does not contain the answer, clearly say so. "
            "Do not add outside facts. "
            "Use clear language and cite source filename and page when useful.\n\n"

            f"CONTEXT:\n{context}\n\n"

            f"QUESTION: {question}"
        )

    except Exception as exc:

        print("Gemini ask error:", exc)

    if not answer:

        answer = (
            "I found these relevant passages in your uploaded documents:\n\n"
            + "\n\n".join(
                f"• {m['text']}"
                for m in matches[:3]
            )
            + "\n\nFor generated natural-language answers, "
            "add a valid Gemini API key in the .env file."
        )

    sources = [

        {
            "file": m["source"],
            "page": m["page"],
            "relevance": m["score"],
            "excerpt": m["text"][:240]
        }

        for m in matches
    ]

    return jsonify({

        "answer": answer,

        "sources": sources,

        "mode": (
            "Gemini AI"
            if os.getenv("GEMINI_API_KEY", "").strip()
            else "Extractive search"
        )

    })


# Smart summary
@app.post("/api/summary")
def summary():

    data = request.get_json(silent=True) or {}

    filename = data.get("file") or "__all__"

    items = selected_chunks(filename)

    if not items:

        return jsonify({
            "error": "Upload or select a PDF first."
        }), 400

    try:

        result = gemini_text(

            "Create a student-friendly structured summary of the document. "
            "Include overview, key concepts, important facts, definitions "
            "and revision points. Use only the content.\n\n"

            + get_context(items, 26000)
        )

        if not result:

            result = (
                "Gemini is not configured. "
                "Here are the first relevant passages:\n\n"

                + "\n\n".join(
                    f"Page {x['page']}: {x['text']}"
                    for x in items[:8]
                )
            )

        return jsonify({
            "result": result
        })

    except Exception as exc:

        return jsonify({
            "error": f"Summary failed: {exc}"
        }), 502


# Quiz generator
@app.post("/api/quiz")
def quiz():

    data = request.get_json(silent=True) or {}

    items = selected_chunks(
        data.get("file") or "__all__"
    )

    if not items:

        return jsonify({
            "error": "Upload or select a PDF first."
        }), 400

    try:

        result = gemini_text(

            "Create 8 multiple-choice questions from the supplied document. "
            "For each provide question, four options A-D, correct answer "
            "and one-sentence explanation. "
            "Only use the document. Format clearly with numbered questions.\n\n"

            + get_context(items, 26000)
        )

        if not result:

            result = (
                "AI quiz generation needs a Gemini API key. "
                "Add it to .env and restart the app."
            )

        return jsonify({
            "result": result
        })

    except Exception as exc:

        return jsonify({
            "error": f"Quiz generation failed: {exc}"
        }), 502


# Multi-agent workflow
@app.post("/api/agents")
def agents():

    data = request.get_json(silent=True) or {}

    items = selected_chunks(
        data.get("file") or "__all__"
    )

    if not items:

        return jsonify({
            "error": "Upload or select a PDF first."
        }), 400

    source = get_context(
        items,
        18000
    )

    stages = [

        (
            "Research Agent",
            "Extract main topics, facts and key concepts."
        ),

        (
            "Learning Agent",
            "Turn the extracted concepts into simple student-friendly notes."
        ),

        (
            "Assessment Agent",
            "Create five exam questions with short answers."
        ),

        (
            "Verification Agent",
            "Review the notes against the source and identify unsupported statements."
        )

    ]

    results = []

    try:

        previous = source

        for name, instruction in stages:

            output = gemini_text(

                f"You are the {name}. {instruction} "
                "Use only supplied source information. "
                "If uncertain, say so.\n\n"
                "SOURCE / PREVIOUS STAGE:\n"
                + previous
            )

            if not output:

                return jsonify({

                    "error": (
                        "Multi-agent workflow needs a Gemini API key. "
                        "Add it to .env and restart."
                    )

                }), 400

            results.append({

                "name": name,

                "result": output,

                "status": "Completed"

            })

            if name != "Verification Agent":
                previous = output

        return jsonify({
            "agents": results
        })

    except Exception as exc:

        return jsonify({
            "error": f"Agent workflow failed: {exc}"
        }), 502


# Compare two PDFs
@app.post("/api/compare")
def compare():

    data = request.get_json(silent=True) or {}

    first = data.get("file1")
    second = data.get("file2")

    if not first or not second or first == second:

        return jsonify({
            "error": "Choose two different uploaded PDFs."
        }), 400

    a = selected_chunks(first)
    b = selected_chunks(second)

    if not a or not b:

        return jsonify({
            "error": "Both PDFs must be uploaded."
        }), 400

    try:

        result = gemini_text(

            "Compare the two documents. Explain shared topics, "
            "unique topics in each, important differences "
            "and a concise conclusion. Only use supplied text.\n\n"

            "DOCUMENT A:\n"
            + get_context(a, 12000)

            + "\n\nDOCUMENT B:\n"
            + get_context(b, 12000)
        )

        if not result:

            result = (
                "Document A has "
                + str(len(a))
                + " text chunks and Document B has "
                + str(len(b))
                + " text chunks. "
                "Add a Gemini API key to generate a semantic comparison."
            )

        return jsonify({
            "result": result
        })

    except Exception as exc:

        return jsonify({
            "error": f"Comparison failed: {exc}"
        }), 502


# PDF preview
@app.get("/api/pdf/<doc_id>")
def preview_pdf(doc_id):

    metadata = document_files.get(doc_id)

    if not metadata:

        return jsonify({
            "error": "Document not found."
        }), 404

    path = Path(metadata["path"])

    if not path.exists():

        return jsonify({
            "error": "PDF file is missing."
        }), 404

    return send_file(
        path,
        mimetype="application/pdf",
        as_attachment=False
    )


# Delete one document
@app.delete("/api/documents/<doc_id>")
def delete_document(doc_id):

    metadata = document_files.get(doc_id)

    if not metadata:

        return jsonify({
            "error": "Document not found."
        }), 404

    Path(metadata["path"]).unlink(
        missing_ok=True
    )

    documents[:] = [
        d for d in documents
        if d["document_id"] != doc_id
    ]

    document_files.pop(
        doc_id,
        None
    )

    return jsonify({
        "message": f"{metadata['filename']} deleted."
    })


# Clear all documents
@app.post("/api/clear")
def clear_all():

    documents.clear()
    document_files.clear()

    for path in UPLOAD_FOLDER.glob("*.pdf"):

        path.unlink(
            missing_ok=True
        )

    return jsonify({
        "message": "All uploaded documents and index cleared."
    })


# Rebuild PDF index
rebuild_index()


# Run application
if __name__ == "__main__":

    app.run(
        debug=True,
        port=5000
    )
