"""Resume ingestion, section-aware chunking, metadata extraction and Chroma RAG."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from fs_tools import list_files, read_file

HEADERS = {
    "experience": r"^(?:work\s+)?experience|employment|professional\s+history|career\s+history",
    "education": r"^education|academic\s+background|qualifications",
    "skills": r"^skills|technical\s+skills|technologies|core\s+competencies",
    "projects": r"^projects|selected\s+projects|personal\s+projects",
    "certifications": r"^certifications|licenses",
}


def extract_metadata(text: str, filepath: str = "") -> dict[str, Any]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    name = next((line for line in lines[:8] if re.match(r"^[A-Z][A-Za-z.' -]{2,50}$", line) and not re.search(r"engineer|developer|manager|analyst|experience|resume|curriculum", line, re.I)), Path(filepath).stem.replace("resume_", "").replace("_", " ").title() if filepath else "Unknown")
    years = [int(n) for n in re.findall(r"(\d+)\s*\+?\s*years?", text, re.I)]
    skills_vocab = ["Python", "Java", "JavaScript", "TypeScript", "React", "Node.js", "SQL", "PostgreSQL", "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "NLP", "Spark", "Tableau", "Power BI", "Excel", "Communication", "Agile", "C++", "C#", "Figma", "Salesforce", "Pandas", "FastAPI", "Django", "Git"]
    skills = [skill for skill in skills_vocab if re.search(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", text, re.I)]
    education = next((line for line in lines if re.search(r"\b(BSc|BA|BEng|Bachelor|MSc|MA|MBA|Master|PhD|Doctorate|Diploma)\b", line, re.I)), "Not stated")
    return {"candidate_name": name, "skills": skills, "experience_years": max(years, default=0), "education": education, "resume_path": str(Path(filepath))}


def chunk_document(text: str, max_chars: int = 1000, overlap: int = 120) -> list[dict[str, str]]:
    """Chunk within sections so section context remains attached to each chunk."""
    chunks: list[dict[str, str]] = []
    section = "Summary"
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        joined = "\n".join(buffer).strip()
        if not joined:
            return
        while len(joined) > max_chars:
            split_at = joined.rfind("\n", 0, max_chars)
            if split_at < max_chars // 2:
                split_at = max_chars
            piece = joined[:split_at].strip()
            if piece:
                chunks.append({"section": section, "text": f"[{section}]\n{piece}"})
            joined = joined[max(1, split_at - overlap):].strip()
        chunks.append({"section": section, "text": f"[{section}]\n{joined}"})
        buffer = []

    for line in text.splitlines():
        heading = next((key for key, pattern in HEADERS.items() if re.match(pattern + r"\s*:?(?:\s|$)", line.strip(), re.I)), None)
        if heading:
            flush()
            section = heading.title()
        else:
            buffer.append(line)
    flush()
    return chunks


def _embedding_function(provider: str = "local"):
    import chromadb.utils.embedding_functions as ef
    if provider == "openai":
        return ef.OpenAIEmbeddingFunction(api_key_env_var="OPENAI_API_KEY", model_name="text-embedding-3-small")
    return ef.DefaultEmbeddingFunction()


class ResumeRAG:
    def __init__(self, persist_directory: str = ".chroma_db", collection_name: str = "resume_chunks", provider: str = "local"):
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("Install dependencies with: python -m pip install -r requirements.txt") from exc
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name, embedding_function=_embedding_function(provider), metadata={"hnsw:space": "cosine"})

    def ingest_directory(self, directory: str = "resumes") -> dict[str, int]:
        resume_count = chunk_count = 0
        for file in list_files(directory):
            if not file.get("success") or file.get("extension") not in {".txt", ".pdf", ".docx"}:
                continue
            result = read_file(file["path"])
            if not result.get("success") or not result.get("content", "").strip():
                continue
            meta = extract_metadata(result["content"], file["path"])
            meta["skills_csv"] = ",".join(meta["skills"])
            meta["experience_years"] = int(meta["experience_years"])
            chunks = chunk_document(result["content"])
            # Re-ingestion replaces prior chunks for this source, making it idempotent.
            self.collection.delete(where={"resume_path": str(Path(file["path"]))})
            ids, docs, metadatas = [], [], []
            for index, chunk in enumerate(chunks):
                raw_id = f"{file['path']}::{index}"
                ids.append(hashlib.sha1(raw_id.encode()).hexdigest())
                docs.append(chunk["text"])
                metadatas.append({**meta, "section": chunk["section"], "chunk_index": index})
            if ids:
                self.collection.add(ids=ids, documents=docs, metadatas=metadatas)
                resume_count += 1
                chunk_count += len(ids)
        return {"resumes_indexed": resume_count, "chunks_indexed": chunk_count}

    def search(self, query: str, top_k: int = 10, where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if self.collection.count() == 0:
            return []
        result = self.collection.query(query_texts=[query], n_results=min(top_k, self.collection.count()), where=where, include=["documents", "metadatas", "distances"])
        rows = []
        for doc, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
            rows.append({"text": doc, "metadata": meta, "distance": float(distance), "similarity": max(0.0, 1.0 - float(distance))})
        return rows

