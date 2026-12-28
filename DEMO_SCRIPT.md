# Demo video script (3–4 minutes)

## 0:00–0:30 — Project and corpus

Show the folder and `resumes/` (30 synthetic resumes) plus `job_descriptions/` (five example roles). Say: “This project chunks resumes by section, stores chunks and extracted metadata in ChromaDB, then searches semantically and with critical-skill filters.”

## 0:30–1:15 — Ingestion and vector index

Run:

```powershell
.\.venv\Scripts\python.exe -c "from resume_rag import ResumeRAG; print(ResumeRAG().ingest_directory('resumes'))"
```

Explain that the output counts indexed resumes/chunks and that the local MiniLM ONNX embedder is used to create vectors. Show one extracted metadata record and section-aware chunks in the notebook.

## 1:15–2:20 — Semantic + hybrid job search

Run:

```powershell
.\.venv\Scripts\python.exe job_matcher.py "Must have Python and Machine Learning with 5+ years experience; AWS preferred"
```

Show top matches, score, required-skill filter, matched sections, and excerpts. Explain that semantic similarity finds related text while skill and years checks enforce hard requirements.

## 2:20–3:10 — Notebook and metrics

Open the experiment notebook. Show the five labelled JDs, run evaluation, and point out Hit@10, Recall@10, MRR, and mean retrieval latency. Clarify that the labels are a small demo benchmark.

## 3:10–3:35 — Tests and close

Run `.\.venv\Scripts\python.exe -m pytest -q`, then summarize: ingestion, section-preserving chunks, persistent vector search, filtering, scoring, explainable excerpts, and measured retrieval performance. Avoid showing API keys or real candidate data.
