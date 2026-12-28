from pathlib import Path

from job_matcher import match_job, parse_job_description
from resume_rag import chunk_document, extract_metadata


def test_chunking_preserves_sections():
    chunks = chunk_document("Taylor Doe\n\nEXPERIENCE\n5 years Python\n\nEDUCATION\nMSc Computer Science")
    assert {c["section"] for c in chunks} == {"Summary", "Experience", "Education"}
    assert any("[Education]" in c["text"] for c in chunks)


def test_metadata_extraction():
    data = extract_metadata("Taylor Doe\nExperience: 5 years building Python services\nSkills\nPython, AWS\nEducation\nMSc Computer Science", "resumes/taylor.txt")
    assert data["candidate_name"] == "Taylor Doe"
    assert data["experience_years"] == 5
    assert "Python" in data["skills"]
    assert "MSc Computer Science" in data["education"]


def test_job_requirement_parsing():
    parsed = parse_job_description("Must have Python and SQL with 5+ years experience")
    assert parsed["must_have"] == ["python", "sql"]
    assert parsed["min_years"] == 5
    years_as_requirement = parse_job_description("5+ years Python experience")
    assert "python" in years_as_requirement["must_have"]


class FakeCollection:
    def count(self):
        return 2


class FakeRag:
    collection = FakeCollection()
    def search(self, query, top_k=10):
        rows = []
        for name, skills, years, distance in [("Taylor Doe", "Python,SQL", 7, .1), ("Jamie Roe", "Python", 2, .05)]:
            rows.append({"text": f"[Experience]\n{years} years {skills}", "distance": distance, "similarity": 1-distance, "metadata": {"candidate_name": name, "resume_path": f"resumes/{name}.pdf", "skills_csv": skills, "experience_years": years, "education": "MSc CS", "section": "Experience"}})
        return rows


def test_hybrid_match_filters_must_haves():
    result = match_job("Must have Python and SQL with 5+ years experience", rag=FakeRag(), top_k=10)
    assert len(result["top_matches"]) == 1
    candidate = result["top_matches"][0]
    assert candidate["candidate_name"] == "Taylor Doe"
    assert candidate["match_score"] <= 100
    assert candidate["matched_skills"] == ["python", "sql"]
    assert "Experience" in candidate["matched_sections"]
    assert result["metrics"]["retrieval_latency_ms"] >= 0
