"""Hybrid semantic/keyword job matching over indexed resume chunks."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from resume_rag import ResumeRAG

SKILL_ALIASES = {"python": ["python"], "react": ["react"], "sql": ["sql", "postgres", "mysql"], "machine learning": ["machine learning", "ml"], "deep learning": ["deep learning"], "aws": ["aws", "amazon web services"], "docker": ["docker"], "kubernetes": ["kubernetes", "k8s"], "java": ["java"], "typescript": ["typescript"], "javascript": ["javascript"], "nlp": ["nlp", "natural language processing"], "communication": ["communication"], "pytorch": ["pytorch"], "tensorflow": ["tensorflow"]}


def parse_job_description(jd: str) -> dict[str, Any]:
    low = jd.lower()
    years = max([int(n) for n in re.findall(r"(\d+)\s*\+?\s*years?", low)] or [0])
    critical = []
    must = []
    segments = re.split(r"[.;\n]+", low)
    for skill, aliases in SKILL_ALIASES.items():
        if any(re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", low) for alias in aliases):
            critical.append(skill)
        for segment in segments:
            mentions_skill = any(re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", segment) for alias in aliases)
            explicit_required = re.search(r"\b(must\s+have|required|must-have|mandatory)\b", segment)
            experience_skill_requirement = re.search(r"\b\d+\s*\+?\s*years?\b", segment)
            if mentions_skill and (explicit_required or experience_skill_requirement):
                must.append(skill)
    return {"must_have": sorted(set(must)), "skills": critical, "min_years": years}


def match_job(jd: str, rag: ResumeRAG | None = None, top_k: int = 10, persist_directory: str = ".chroma_db", resume_directory: str = "resumes") -> dict[str, Any]:
    start = time.perf_counter()
    rag = rag or ResumeRAG(persist_directory=persist_directory)
    if rag.collection.count() == 0:
        rag.ingest_directory(resume_directory)
    parsed = parse_job_description(jd)
    # Retrieve more chunks than candidates, then aggregate evidence by resume.
    chunks = rag.search(jd, top_k=max(top_k * 8, 40))
    grouped: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        meta = chunk["metadata"]
        path = meta["resume_path"]
        candidate = grouped.setdefault(path, {"candidate_name": meta["candidate_name"], "resume_path": path, "skills": [x for x in meta.get("skills_csv", "").split(",") if x], "experience_years": int(meta.get("experience_years", 0)), "education": meta.get("education", "Not stated"), "sections": [], "relevant_excerpts": [], "semantic": 0.0})
        candidate["semantic"] = max(candidate["semantic"], chunk["similarity"])
        candidate["sections"].append(meta["section"])
        candidate["relevant_excerpts"].append(chunk["text"])
    results = []
    for candidate in grouped.values():
        lower_text = " ".join(candidate["relevant_excerpts"]).lower()
        matched = [skill for skill in parsed["skills"] if any(a in lower_text or a in ",".join(candidate["skills"]).lower() for a in SKILL_ALIASES[skill])]
        missing = [skill for skill in parsed["must_have"] if skill not in matched]
        years_ok = candidate["experience_years"] >= parsed["min_years"]
        coverage = len(matched) / max(1, len(parsed["skills"]))
        score = round(100 * (0.65 * candidate["semantic"] + 0.25 * coverage + 0.10 * (years_ok if parsed["min_years"] else 1)))
        if missing or (parsed["min_years"] and not years_ok):
            score = min(score, 49)
        sections = sorted(set(candidate["sections"]))
        candidate.update(match_score=score, matched_skills=matched, missing_must_haves=missing, matched_sections=sections, reasoning=f"Semantic similarity {candidate['semantic']:.2f}; matched {len(matched)}/{len(parsed['skills'])} requested skills in {', '.join(sections) or 'resume'} sections; {candidate['experience_years']} years stated.")
        candidate["eligible"] = not missing and (not parsed["min_years"] or years_ok)
        candidate["relevant_excerpts"] = candidate["relevant_excerpts"][:3]
        results.append(candidate)
    # Hard must-have filter: non-eligible profiles do not appear in top_matches.
    results = [c for c in results if c["eligible"]]
    results.sort(key=lambda c: c["match_score"], reverse=True)
    output = {"job_description": jd, "top_matches": results[:top_k], "metrics": {"retrieval_latency_ms": round((time.perf_counter() - start) * 1000, 2), "chunks_retrieved": len(chunks), "candidates_ranked": len(grouped)}}
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic and hybrid resume/job matcher")
    parser.add_argument("job_description", nargs="+", help="Job description text")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--rebuild", action="store_true", help="Clear the vector collection and rebuild it")
    args = parser.parse_args()
    rag = ResumeRAG()
    if args.rebuild:
        rag.client.delete_collection(rag.collection.name)
        rag = ResumeRAG()
    print(json.dumps(match_job(" ".join(args.job_description), rag=rag, top_k=args.top_k), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
