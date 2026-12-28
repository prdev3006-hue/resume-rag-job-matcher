# Resume RAG and Job Matcher

Standalone assessment project for section-aware resume chunking, local embeddings, ChromaDB retrieval, metadata extraction, and hybrid job matching. The sample corpus has 30 synthetic resumes and five sample job descriptions.

## Setup (Windows PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The default embedding model is Chroma's local `all-MiniLM-L6-v2` ONNX model. On its first run, Chroma downloads the model (about 80 MB); later runs use its local cache. To use OpenAI embeddings instead, set `OPENAI_API_KEY` and construct `ResumeRAG(provider="openai")` in Python.

## Build the index and match a JD

```powershell
.\.venv\Scripts\python.exe -c "from resume_rag import ResumeRAG; print(ResumeRAG().ingest_directory('resumes'))"
.\.venv\Scripts\python.exe job_matcher.py "Must have Python and Machine Learning with 5+ years experience; AWS preferred"
```

The JSON output includes top matches, evidence excerpts, matched sections, a 0–100 score, eligibility, and retrieval latency. Critical must-have skills and minimum experience are hard filters. Chunks and metadata persist in `.chroma_db/`.

## Notebook and evaluation

Start Jupyter with:

```powershell
.\.venv\Scripts\python.exe -m jupyter lab
```

Open `notebooks/resume_rag_experiments.ipynb` and run all cells. It ingests the 30 resumes, compares different top-K values on the five labelled job descriptions, and reports Hit@K, Recall@K, MRR, and latency. Run the same benchmark from a terminal with:

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

Ground-truth labels are a small illustrative benchmark in `ground_truth.json`, not a statistically representative hiring dataset. Latest local output is saved in `evaluation_results.json`. Query latency varies with warm-up, CPU, and embedding model state; report the hardware and warm/cold status with the metric.

Run tests with `.\.venv\Scripts\python.exe -m pytest -q`.

See `DEMO_SCRIPT.md` for a 3–4 minute recording plan.
