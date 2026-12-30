
import os
import re
import json
import uuid
import urllib.request
import urllib.error

from pathlib import Path
from collections import Counter

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from pypdf import PdfReader

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf"}
MAX_FILE_SIZE = 25 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

documents = []
document_files = {}


# ==========================================
# GEMINI AI
# ==========================================

def gemini_text(prompt):

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError("Gemini API key is missing.")

    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    ).strip()

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )

    payload = {
        "contents": [
            {
                "parts": [{"text": prompt}]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 2500
        }
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(
                response.read().decode("utf-8")
            )

        candidates = result.get("candidates", [])

        if not candidates:
            raise RuntimeError("Gemini returned no answer.")

        parts = candidates[0].get(
            "content", {}
        ).get("parts", [])

        answer = "\n".join(
            part.get("text", "")
            for part in parts
            if part.get("text")
        ).strip()

        if not answer:
            raise RuntimeError("Gemini returned empty text.")

        return answer

    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"Gemini API error ({exc.code}): {detail[:500]}"
        )

    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Gemini connection error: {exc.reason}"
        )


def try_gemini(prompt):

    try:
        result = gemini_text(prompt)

        return result, "Gemini AI"

    except Exception as exc:
        print("GEMINI FALLBACK:", str(exc))

        return None, "Local Processing"


# ==========================================
# PDF EXTRACTION
# ==========================================

def extract_pdf_text(file_path):

    reader = PdfReader(str(file_path))

    pages = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text() or ""

        if text.strip():
            pages.append((page_number, text.strip()))

    return pages


# ==========================================
# TEXT CHUNKING
# ==========================================

def split_into_chunks(
    text,
    chunk_size=180,
    overlap=35
):

    words = text.split()
    chunks = []

    step = max(1, chunk_size - overlap)

    for start in range(0, len(words), step):

        chunk = " ".join(
            words[start:start + chunk_size]
        ).strip()

        if chunk:
            chunks.append(chunk)

    return chunks


# ==========================================
# DOCUMENT INDEXING
# ==========================================

def index_pdf(file_path, display_name=None):

    display_name = display_name or file_path.name

    pages = extract_pdf_text(file_path)

    if not pages:
        raise ValueError(
            "No selectable text found. Scanned PDFs need OCR."
        )

    doc_id = file_path.stem

    document_files[doc_id] = {
        "id": doc_id,
        "filename": display_name,
        "path": str(file_path),
        "pages": len(pages)
    }

    documents[:] = [
        item for item in documents
        if item["document_id"] != doc_id
    ]

    for page_number, page_text in pages:

        for chunk_number, chunk in enumerate(
            split_into_chunks(page_text),
            start=1
        ):

            documents.append({
                "document_id": doc_id,
                "source": display_name,
                "page": page_number,
                "chunk": chunk_number,
                "text": chunk
            })

    return document_files[doc_id]


def rebuild_index():

    for path in sorted(UPLOAD_FOLDER.glob("*.pdf")):

        try:
            index_pdf(
                path,
                path.name.split("__", 1)[-1]
            )

        except Exception as exc:
            print(
                f"Skipping {path.name}: {exc}"
            )


# ==========================================
# DOCUMENT SELECTION
# ==========================================

def get_doc_id(filename):

    for doc_id, item in document_files.items():

        if item["filename"] == filename:
            return doc_id

        if doc_id == filename:
            return doc_id

    return None


def selected_chunks(filename=None):

    if not filename or filename == "__all__":
        return documents

    doc_id = get_doc_id(filename)

    if not doc_id:
        return []

    return [
        item for item in documents
        if item["document_id"] == doc_id
    ]


# ==========================================
# CONTEXT BUILDER
# ==========================================

def get_context(items, limit=22000):

    blocks = []
    used = 0

    for item in items:

        block = (
            f"Source: {item['source']} | "
            f"Page: {item['page']}\n"
            f"{item['text']}"
        )

        remaining = limit - used

        if remaining <= 0:
            break

        blocks.append(block[:remaining])
        used += min(len(block), remaining)

    return "\n\n".join(blocks)


# ==========================================
# DOCUMENT SEARCH
# ==========================================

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


# ==========================================
# LOCAL SUMMARY
# ==========================================

def local_summary(text, max_sentences=15):

    if not text.strip():
        return "No readable text found."

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text
    )

    sentences = [
        s.strip()
        for s in sentences
        if len(s.strip().split()) >= 5
    ]

    if not sentences:
        return text[:2000]

    stop_words = {
        "the", "and", "for", "are", "was", "were",
        "this", "that", "with", "from", "have",
        "has", "had", "but", "not", "you", "your",
        "can", "will", "its", "into", "also", "been",
        "they", "their", "them", "then", "than",
        "there", "these", "those", "which", "while",
        "when", "where", "what", "who", "how", "why",
        "all", "any", "our", "out", "about", "more",
        "some", "such", "each", "other", "only"
    }

    words = re.findall(
        r'\b[a-zA-Z]{3,}\b',
        text.lower()
    )

    frequency = Counter(
        word for word in words
        if word not in stop_words
    )

    scored = []

    for index, sentence in enumerate(sentences):

        sentence_words = re.findall(
            r'\b[a-zA-Z]{3,}\b',
            sentence.lower()
        )

        sentence_words = [
            word for word in sentence_words
            if word not in stop_words
        ]

        if not sentence_words:
            continue

        score = sum(
            frequency[word]
            for word in sentence_words
        ) / len(sentence_words)

        scored.append(
            (score, index, sentence)
        )

    if not scored:
        return text[:2000]

    selected = sorted(
        scored,
        key=lambda item: item[0],
        reverse=True
    )[:max_sentences]

    selected.sort(
        key=lambda item: item[1]
    )

    return "\n\n".join(
        "• " + sentence
        for score, index, sentence in selected
    )


# ==========================================
# LOCAL QUESTION ANSWERING
# ==========================================

def local_answer(question, context):

    sentences = re.split(
        r'(?<=[.!?])\s+',
        context
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip()) > 20
    ]

    if not sentences:
        return "No relevant information found."

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform(
            sentences + [question]
        )

        scores = cosine_similarity(
            matrix[-1],
            matrix[:-1]
        ).flatten()

        ranked = scores.argsort()[::-1]

        answers = []

        for index in ranked[:5]:

            if scores[index] > 0:
                answers.append(sentences[index])

        if not answers:
            return (
                "The answer could not be found in "
                "the selected document."
            )

        return "\n\n".join(
            "• " + answer
            for answer in answers
        )

    except ValueError:

        return "No matching document information found."


# ==========================================
# LOCAL QUIZ GENERATION
# ==========================================

def local_quiz(context):

    sentences = re.split(
        r'(?<=[.!?])\s+',
        context
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if 7 <= len(sentence.split()) <= 35
    ]

    questions = []

    for sentence in sentences:

        words = re.findall(
            r'\b[A-Za-z]{4,}\b',
            sentence
        )

        if len(words) < 2:
            continue

        answer = max(
            set(words),
            key=words.count
        )

        question = re.sub(
            re.escape(answer),
            "________",
            sentence,
            count=1,
            flags=re.IGNORECASE
        )

        options = [answer]

        for candidate in words:

            if candidate.lower() != answer.lower():

                if candidate not in options:
                    options.append(candidate)

            if len(options) == 4:
                break

        while len(options) < 4:

            options.append(
                f"Option {len(options) + 1}"
            )

        questions.append({
            "question": question,
            "options": options,
            "answer": answer,
            "explanation": (
                "The answer is based on the uploaded document."
            )
        })

        if len(questions) == 5:
            break

    return questions


def format_local_quiz(context):

    questions = local_quiz(context)

    if not questions:
        return "Not enough readable content to generate a quiz."

    output = []

    for index, question in enumerate(
        questions,
        start=1
    ):

        output.append(
            f"{index}. {question['question']}\n"
            + "\n".join(
                f"{chr(65 + i)}. {option}"
                for i, option in enumerate(
                    question["options"]
                )
            )
            + f"\nCorrect Answer: {question['answer']}"
            + f"\nExplanation: {question['explanation']}"
        )

    return "\n\n".join(output)


# ==========================================
# LOCAL DOCUMENT COMPARISON
# ==========================================

def compare_locally(text_a, text_b):

    words_a = re.findall(
        r'\b[a-zA-Z]{3,}\b',
        text_a.lower()
    )

    words_b = re.findall(
        r'\b[a-zA-Z]{3,}\b',
        text_b.lower()
    )

    stop_words = {
        "the", "and", "for", "are", "was", "were",
        "this", "that", "with", "from", "have",
        "has", "had", "but", "not", "you", "your",
        "can", "will", "its", "into", "also", "been",
        "they", "their", "them", "then", "than",
        "there", "these", "those", "which", "while",
        "when", "where", "what", "who", "how", "why",
        "all", "any", "our", "out", "about", "more",
        "some", "such", "each", "other", "only"
    }

    freq_a = Counter(
        word for word in words_a
        if word not in stop_words
    )

    freq_b = Counter(
        word for word in words_b
        if word not in stop_words
    )

    set_a = set(freq_a)
    set_b = set(freq_b)

    common = set_a & set_b
    unique_a = set_a - set_b
    unique_b = set_b - set_a

    common_sorted = sorted(
        common,
        key=lambda word: freq_a[word] + freq_b[word],
        reverse=True
    )

    unique_a_sorted = sorted(
        unique_a,
        key=lambda word: freq_a[word],
        reverse=True
    )

    unique_b_sorted = sorted(
        unique_b,
        key=lambda word: freq_b[word],
        reverse=True
    )

    similarity = (
        len(common) / len(set_a | set_b) * 100
        if set_a | set_b
        else 0
    )

    return (
        "DOCUMENT COMPARISON REPORT\n\n"

        "1. SHARED IDEAS\n"
        + (
            ", ".join(common_sorted[:25])
            if common_sorted
            else "No significant shared keywords found."
        )

        + "\n\n2. UNIQUE IDEAS IN DOCUMENT A\n"
        + (
            ", ".join(unique_a_sorted[:25])
            if unique_a_sorted
            else "No unique keywords found."
        )

        + "\n\n3. UNIQUE IDEAS IN DOCUMENT B\n"
        + (
            ", ".join(unique_b_sorted[:25])
            if unique_b_sorted
            else "No unique keywords found."
        )

        + "\n\n4. KEYWORD SIMILARITY\n"
        + f"{similarity:.2f}%"

        + "\n\n5. CONCLUSION\n"
        + (
            "Both documents share several important keywords."
            if common
            else "The documents have few shared keywords."
        )

        + "\n\nNote: This is a local keyword-based comparison. "
        "It identifies shared vocabulary, not guaranteed "
        "semantic similarity."
    )


# ==========================================
# LOCAL AGENT WORKFLOW
# ==========================================

def local_agents(context):

    return [
        {
            "name": "Research Agent",
            "result": local_summary(context, 5),
            "status": "Completed"
        },
        {
            "name": "Learning Agent",
            "result": (
                "Important learning points:\n\n"
                + local_summary(context, 7)
            ),
            "status": "Completed"
        },
        {
            "name": "Assessment Agent",
            "result": format_local_quiz(context),
            "status": "Completed"
        },
        {
            "name": "Verification Agent",
            "result": (
                "The extracted information is based on the uploaded "
                "document. External verification has not been performed."
            ),
            "status": "Completed"
        }
    ]


# ==========================================
# ERROR HANDLERS
# ==========================================

@app.errorhandler(413)
def too_large(error):

    return jsonify({
        "error": (
            "File is too large. Maximum allowed size "
            "is 25 MB per request."
        )
    }), 413


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# DASHBOARD STATISTICS
# ==========================================

@app.get("/api/stats")
def stats():

    unique_pages = {
        (item["document_id"], item["page"])
        for item in documents
    }

    return jsonify({

        "total_documents": len(document_files),

        "total_pages": len(unique_pages),

        "total_chunks": len(documents),

        "documents": [
            {
                "id": item["id"],
                "filename": item["filename"],
                "pages": item["pages"]
            }
            for item in sorted(
                document_files.values(),
                key=lambda x: x["filename"].lower()
            )
        ],

        "ai_enabled": bool(
            os.getenv("GEMINI_API_KEY", "").strip()
        )

    })


# ==========================================
# UPLOAD PDFS
# ==========================================

@app.post("/api/upload")
def upload():

    incoming = request.files.getlist("files")

    if not incoming or all(
        not file.filename for file in incoming
    ):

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
            errors.append("Invalid filename.")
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

        "message": (
            f"Indexed {len(added)} PDF document(s)."
        ),

        "files": added,

        "errors": errors

    }), (200 if added else 400)


# ==========================================
# ASK QUESTIONS
# ==========================================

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
                "I couldn't find relevant information in "
                "the selected PDF documents. Try a more "
                "specific question."
            ),

            "sources": [],
            "mode": "Local Search"

        })

    context = get_context(
        matches,
        14000
    )

    prompt = (
        "You are a careful academic document assistant. "
        "Answer using ONLY the context. "
        "If the context does not contain the answer, say so. "
        "Do not add outside facts. Cite source filename and page.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}"
    )

    answer, method = try_gemini(prompt)

    if not answer:

        answer = local_answer(
            question,
            context
        )

        method = "Local Search"

    sources = [

        {
            "file": item["source"],
            "page": item["page"],
            "relevance": item["score"],
            "excerpt": item["text"][:240]
        }

        for item in matches
    ]

    return jsonify({

        "answer": answer,

        "sources": sources,

        "mode": method

    })


# ==========================================
# SMART SUMMARY
# ==========================================

@app.post("/api/summary")
def summary():

    data = request.get_json(silent=True) or {}

    filename = data.get("file") or "__all__"

    items = selected_chunks(filename)

    if not items:

        return jsonify({
            "error": "Upload or select a PDF first."
        }), 400

    context = get_context(
        items,
        26000
    )

    prompt = (
        "Create a student-friendly structured summary. "
        "Include overview, key concepts, important facts, "
        "definitions and revision points. "
        "Use only the document content.\n\n"
        + context
    )

    result, method = try_gemini(prompt)

    if not result:

        result = local_summary(
            context,
            max_sentences=15
        )

        method = "Local Summary"

    return jsonify({

        "result": result,

        "method": method

    })


# ==========================================
# QUIZ GENERATOR
# ==========================================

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

    context = get_context(
        items,
        26000
    )

    prompt = (
        "Create 5 multiple-choice questions from this document. "
        "Provide four options, the correct answer and a short "
        "explanation for each. Use only the document.\n\n"
        + context
    )

    result, method = try_gemini(prompt)

    if not result:

        result = format_local_quiz(context)
        method = "Local Quiz"

    return jsonify({

        "result": result,

        "method": method

    })


# ==========================================
# MULTI-AGENT WORKFLOW
# ==========================================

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
            "Create simple student-friendly learning notes."
        ),
        (
            "Assessment Agent",
            "Create five exam questions with answers."
        ),
        (
            "Verification Agent",
            "Identify unsupported claims. Do not claim external verification."
        )
    ]

    results = []
    previous = source
    all_ai_successful = True

    for name, instruction in stages:

        prompt = (
            f"You are the {name}. {instruction} "
            "Use only supplied document information.\n\n"
            f"SOURCE:\n{previous}"
        )

        try:

            output = gemini_text(prompt)

            results.append({
                "name": name,
                "result": output,
                "status": "Completed"
            })

            previous = output

        except Exception as exc:

            print(
                f"{name} fallback:",
                str(exc)
            )

            all_ai_successful = False
            break

    if not all_ai_successful:

        results = local_agents(source)
        method = "Local Agents"

    else:

        method = "Gemini AI"

    return jsonify({

        "agents": results,

        "method": method

    })


# ==========================================
# COMPARE TWO PDF DOCUMENTS
# ==========================================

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

    context_a = get_context(a, 12000)
    context_b = get_context(b, 12000)

    prompt = (
        "Compare the two documents. Explain shared ideas, "
        "unique topics in each, important differences, "
        "similarities and a concise conclusion. "
        "Only use supplied text.\n\n"
        "DOCUMENT A:\n"
        + context_a
        + "\n\nDOCUMENT B:\n"
        + context_b
    )

    result, method = try_gemini(prompt)

    if not result:

        result = compare_locally(
            context_a,
            context_b
        )

        method = "Local Comparison"

    return jsonify({

        "result": result,

        "method": method

    })


# ==========================================
# PDF PREVIEW
# ==========================================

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


# ==========================================
# DELETE ONE DOCUMENT
# ==========================================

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
        item for item in documents
        if item["document_id"] != doc_id
    ]

    document_files.pop(
        doc_id,
        None
    )

    return jsonify({
        "message": f"{metadata['filename']} deleted."
    })


# ==========================================
# CLEAR ALL DOCUMENTS
# ==========================================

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


# ==========================================
# RUN APPLICATION
# ==========================================

rebuild_index()


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        debug=True,
        port=5000
    )
