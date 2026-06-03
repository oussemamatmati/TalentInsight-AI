"""
TalentInsight AI — FastAPI Backend
Serves all CV parsing, ML prediction, explainability, and assistant endpoints.
No database — all processing is in-memory.
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
import os
import pathlib

from cv_parser import parse_cv
import ml_engine as ml

# ─── app setup ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="TalentInsight AI",
    description="Enterprise Employee Lifecycle Prediction Platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── startup ────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    print("[TalentInsight] Initializing ML models...")
    ml.initialize()
    print("[TalentInsight] Ready.")


# ─── schemas ────────────────────────────────────────────────────────────────

class SimulateRequest(BaseModel):
    features: dict
    modifications: dict

class TwinRequest(BaseModel):
    features: dict

class AskRequest(BaseModel):
    question: str
    predictions: dict
    explanations: dict

class FeaturesRequest(BaseModel):
    features: dict


# ─── routes ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "models_ready": ml._initialized}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    """
    Upload a CV (PDF, DOCX, TXT).
    Returns: candidate profile, feature vector, predictions, SHAP explanations, survival curve.
    """
    allowed = {"pdf", "docx", "doc", "txt"}
    ext = file.filename.lower().rsplit(".", 1)[-1]
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}. Use PDF, DOCX, or TXT.")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(400, "Empty file uploaded.")

    # Parse CV
    parsed = parse_cv(file_bytes, file.filename)
    features = parsed["features"]

    # Predictions
    predictions = ml.predict(features)

    # SHAP explanations
    explanations = ml.explain(features)

    # Survival analysis
    survival = ml.survival_analysis(features)

    return {
        "profile":      parsed["profile"],
        "features":     features,
        "predictions":  predictions,
        "explanations": explanations,
        "survival":     survival,
    }


@app.post("/api/predict")
def predict_from_features(req: FeaturesRequest):
    """Predict directly from a feature vector (for testing)."""
    return ml.predict(req.features)


@app.post("/api/simulate")
def simulate(req: SimulateRequest):
    """What-If simulation — returns base vs modified predictions."""
    return ml.simulate_scenario(req.features, req.modifications)


@app.post("/api/twin")
def twin(req: TwinRequest):
    """Digital Twin — 1/3/5/10 year career forecast."""
    return ml.digital_twin(req.features)


@app.post("/api/ask")
def ask(req: AskRequest):
    """AI assistant — answers HR analytics questions using SHAP."""
    answer = ml.answer_question(req.question, req.predictions, req.explanations)
    return {"answer": answer}


@app.post("/api/explain")
def explain(req: FeaturesRequest):
    """Return SHAP explanation for a given feature vector."""
    return ml.explain(req.features)


# ─── serve frontend ─────────────────────────────────────────────────────────

FRONTEND_DIR = pathlib.Path(__file__).parent.parent / "frontend"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))

    @app.get("/{page}.html")
    def serve_page(page: str):
        filepath = FRONTEND_DIR / f"{page}.html"
        if filepath.exists():
            return FileResponse(str(filepath))
        raise HTTPException(404, "Page not found")
