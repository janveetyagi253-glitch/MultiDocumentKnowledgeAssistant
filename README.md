# Multi Document Knowledge Assistant — Advanced

A Flask-based PDF knowledge assistant with multi-PDF upload, searchable document chunks, source citations, Gemini-powered Q&A, summaries, quizzes, a four-stage agent workflow, document comparison, PDF preview and dashboard statistics.

## Requirements
- Python 3.10 or newer
- Windows, macOS or Linux
- Optional Gemini API key for generated answers, summaries, quiz, agents and semantic comparison

## Windows quick start
1. Extract the ZIP.
2. Open PowerShell in the extracted `Multi_Document_Knowledge_Assistant_Advanced` folder.
3. Run:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

4. Optional: open `.env` and paste your Gemini API key after `GEMINI_API_KEY=`.
5. Start the app:

```powershell
python app.py
```

6. Open http://127.0.0.1:5000

If PowerShell blocks activation, run:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
then activate again.

## Features
- Upload multiple text-based PDFs (25 MB request limit)
- Persistent uploads and automatic re-indexing after restart
- TF-IDF retrieval over PDF text chunks
- Q&A with filename/page source excerpts
- Gemini-generated answers when configured; transparent passage fallback without key
- PDF preview in browser
- AI summary and 8-question quiz
- Sequential four-role agent workflow: Research, Learning, Assessment, Verification
- Compare two PDFs
- Dashboard document/page/chunk statistics
- Delete one PDF or clear the library

## Important limitations
- Scanned/image-only PDFs need OCR; this version reports when no selectable text is found.
- Without a Gemini API key, document search and source excerpts work, but generative features are limited.
- The agent workflow is a sequential prototype using separate model calls, not an autonomous framework such as LangGraph.
- This is a local demo app. It does not include user authentication or production-grade multi-user isolation.
- Do not upload confidential or sensitive documents to an external AI provider unless you have permission.

## Gemini API key
Create a key in Google AI Studio, then add it to `.env`:
`GEMINI_API_KEY=your_key_here`
The default model is `gemini-2.0-flash`. If unavailable for your account, change `GEMINI_MODEL` to a model currently enabled for your API key.

## Demo flow
1. Upload two course PDFs.
2. Ask a question and show the source filename/page citations.
3. Generate a summary and quiz.
4. Run the four-role agent workflow.
5. Compare the two documents.
6. Open the original PDF preview.

## Troubleshooting
- `ModuleNotFoundError`: activate the virtual environment and run `pip install -r requirements.txt`.
- `GEMINI_API_KEY missing`: search-only mode still works; add the key to `.env` for generation.
- `429`: Gemini quota/rate limit reached; retry later or use a shorter prompt.
- PDF has no readable text: it is likely scanned; use a text-based PDF for this demo.
