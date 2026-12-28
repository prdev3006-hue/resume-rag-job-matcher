"""Evaluate retrieval against the small human-labelled benchmark."""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from job_matcher import match_job
from resume_rag import ResumeRAG


def evaluate(ground_truth_path: str = "ground_truth.json", top_k: int = 10, rag: ResumeRAG | None = None, resume_directory: str = "resumes") -> dict:
    benchmark = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    rag = rag or ResumeRAG()
    if rag.collection.count() == 0:
        rag.ingest_directory(resume_directory)
    hits, recalls, reciprocals, latencies = [], [], [], []
    per_job = {}
    for job_id, item in benchmark.items():
        start = time.perf_counter()
        result = match_job(item["description"], rag=rag, top_k=top_k)
        latency = (time.perf_counter() - start) * 1000
        names = [x["candidate_name"] for x in result["top_matches"]]
        relevant = set(item["relevant"])
        found = relevant.intersection(names)
        hit = bool(found)
        recall = len(found) / len(relevant) if relevant else 0.0
        reciprocal = next((1 / (i + 1) for i, name in enumerate(names) if name in relevant), 0.0)
        hits.append(float(hit)); recalls.append(recall); reciprocals.append(reciprocal); latencies.append(latency)
        per_job[job_id] = {"hit_at_k": hit, "recall_at_k": round(recall, 3), "reciprocal_rank": round(reciprocal, 3), "latency_ms": round(latency, 2), "retrieved": names}
    return {"k": top_k, "job_count": len(benchmark), "hit_rate_at_k": round(statistics.mean(hits), 3), "mean_recall_at_k": round(statistics.mean(recalls), 3), "mean_reciprocal_rank": round(statistics.mean(reciprocals), 3), "mean_latency_ms": round(statistics.mean(latencies), 2), "per_job": per_job}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
