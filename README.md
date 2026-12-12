# ResumeSense AI — Enterprise ATS & Skill-Gap Analyzer

An end-to-end NLP & Full-Stack web application that evaluates candidate resumes against job descriptions using **TF-IDF Vectorization**, **Cosine Similarity**, and **Regex-based Technical Entity Extraction**.

## System Architecture
- **AI/NLP Backend (`backend/app.py`):** Built with FastAPI and Scikit-Learn. Computes weighted ATS compatibility scores combining semantic similarity (40%) and hard-skill coverage (60%).
- **Analytics Frontend (`frontend/index.html`):** Responsive dark-mode SaaS dashboard with real-time API integration and automatic client-side fallback.

## Tech Stack
- **Machine Learning / NLP:** Python, Scikit-Learn (TF-IDF, Cosine Similarity), Regex NER
- **Backend API:** FastAPI, Uvicorn, Pydantic
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (Fetch API)

## How to Run Locally
1. Navigate to `backend/` and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the FastAPI server:
   ```bash
   uvicorn app:app --reload
   ```
3. Open `frontend/index.html` in any web browser.
