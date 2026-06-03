# TalentInsight AI

Enterprise Employee Lifecycle Prediction Platform — pure HTML/CSS/JS frontend + FastAPI backend.

## Quick Start (without Docker)

### 1. Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Backend starts on http://localhost:8000  
Models train on first startup (~15-30 seconds). Watch the console.

### 2. Frontend

Open `frontend/index.html` directly in your browser **OR** serve it:

```bash
cd frontend
python -m http.server 3000
```

Then visit http://localhost:3000

---

## Quick Start (with Docker)

```bash
docker-compose up --build
```

- Frontend: http://localhost:3000  
- Backend API: http://localhost:8000  
- API docs: http://localhost:8000/docs

---

## How to Use

1. Go to the landing page and upload a PDF, DOCX, or TXT CV
2. Wait ~3 seconds for analysis
3. Explore the **Dashboard** — 9 KPI cards
4. Click any card → **Detailed Analytics** with SHAP charts
5. Use the **What-If Simulator** to test HR interventions
6. Visit the **Digital Twin** for 1/3/5/10 year forecasts
7. Chat with the **AI Assistant** for SHAP-backed explanations

---

## Project Structure

```
talent/
├── backend/
│   ├── main.py           # FastAPI app
│   ├── cv_parser.py      # PDF/DOCX/TXT extraction
│   ├── ml_engine.py      # XGBoost + SHAP + Lifelines
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── index.html        # Landing + CV upload
│   ├── dashboard.html    # KPI cards
│   ├── analytics.html    # SHAP charts + detailed view
│   ├── simulator.html    # What-If scenarios
│   ├── twin.html         # Digital Twin timeline
│   ├── assistant.html    # AI chat assistant
│   └── style.css         # Global dark glassmorphism styles
├── docker-compose.yml
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/analyze` | Upload CV file → all predictions |
| POST | `/api/simulate` | What-If scenario simulation |
| POST | `/api/twin` | Digital Twin 1/3/5/10Y forecasts |
| POST | `/api/ask` | AI assistant Q&A |
| POST | `/api/explain` | SHAP explanations |
| GET  | `/health` | Health check |
| GET  | `/docs` | Swagger UI |

## Predictions Generated

- **Retention**: tenure years, attrition risk, survival at 6m/1y/2y/5y
- **Salary**: raise probability, raise %, time to raise
- **Performance**: performance, productivity, KPI, team contribution scores
- **Career**: promotion probability, time to promotion, leadership, executive potential, learning speed
- **Behavioral**: burnout risk, loyalty, job hopping risk, culture fit, engagement

All predictions come with SHAP explanations showing which CV features drove each outcome.
