from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

app = FastAPI(title="ResumeSense AI Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TECH_SKILLS_DB = {
    "python", "java", "c++", "javascript", "typescript", "react", "node.js",
    "fastapi", "flask", "django", "sql", "mongodb", "postgresql", "docker",
    "kubernetes", "aws", "git", "machine learning", "deep learning", "nlp",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy", "data structures",
    "algorithms", "rest api", "ci/cd", "linux"
}

class AnalysisRequest(BaseModel):
    resume_text: str
    job_description: str

def extract_skills(text: str) -> set:
    cleaned = text.lower()
    found = set()
    for skill in TECH_SKILLS_DB:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, cleaned):
            found.add(skill)
    return found

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "ResumeSense AI"}

@app.post("/api/v1/analyze")
def analyze_resume(payload: AnalysisRequest):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([payload.resume_text, payload.job_description])
    semantic_similarity = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])

    resume_skills = extract_skills(payload.resume_text)
    jd_skills = extract_skills(payload.job_description)

    matched_skills = sorted(list(resume_skills.intersection(jd_skills)))
    missing_skills = sorted(list(jd_skills.difference(resume_skills)))

    skill_coverage = (len(matched_skills) / len(jd_skills)) if jd_skills else semantic_similarity
    ats_score = round((0.6 * skill_coverage + 0.4 * semantic_similarity) * 100, 1)

    return {
        "ats_score": min(ats_score, 100.0),
        "semantic_match_percent": round(semantic_similarity * 100, 1),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "recommendation": (
            "Strong match! Ready to apply." if ats_score >= 75
            else "Moderate match. Add missing core skills and measurable project metrics."
            if ats_score >= 50
            else "Low match. Tailor your resume keywords to align closely with the job description."
        )
    }
