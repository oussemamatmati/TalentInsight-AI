"""
ML Engine — trains ensemble models on synthetic HR data at startup.
All models are held in process memory (no database or pickle files).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
import shap
from lifelines import KaplanMeierFitter, CoxPHFitter
import warnings
import random

warnings.filterwarnings("ignore")

# ─── constants ──────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    "years_experience", "num_jobs", "avg_tenure_months",
    "education_level", "skill_count", "has_certifications",
    "num_languages", "career_velocity", "tech_stack_richness", "job_gap_months",
]

TARGET_NAMES = [
    "tenure_years", "attrition_risk", "raise_probability", "raise_percentage",
    "time_to_raise_months", "performance_score", "productivity_score", "kpi_score",
    "team_contribution", "promotion_probability", "time_to_promotion_months",
    "leadership_score", "executive_potential", "learning_speed",
    "burnout_risk", "loyalty_score", "job_hopping_risk", "culture_fit", "engagement_score",
]

# ─── synthetic data generation ──────────────────────────────────────────────

def _generate_synthetic_data(n: int = 4000, seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)

    yrs_exp    = rng.uniform(0, 30, n)
    num_jobs   = rng.integers(1, 12, n).astype(float)
    avg_tenure = rng.uniform(6, 72, n)        # months
    edu_level  = rng.integers(1, 6, n).astype(float)
    skill_cnt  = rng.integers(2, 50, n).astype(float)
    has_cert   = rng.integers(0, 2, n).astype(float)
    num_lang   = rng.integers(1, 6, n).astype(float)
    career_vel = rng.uniform(-0.5, 1.0, n)
    tech_rich  = rng.uniform(0, 1, n)
    job_gap    = rng.uniform(0, 24, n)

    X = np.column_stack([
        yrs_exp, num_jobs, avg_tenure, edu_level, skill_cnt,
        has_cert, num_lang, career_vel, tech_rich, job_gap,
    ])

    # --- domain-informed target generation ---
    def clip01(v):    return np.clip(v, 0.0, 1.0)
    def clip0100(v):  return np.clip(v, 0.0, 100.0)

    tenure_years = (
        avg_tenure / 12 * 1.2 +
        edu_level * 0.5 +
        has_cert * 0.4 -
        (num_jobs / 12) * 2 +
        yrs_exp * 0.1 +
        rng.normal(0, 0.5, n)
    )
    tenure_years = np.clip(tenure_years, 0.3, 20.0)

    attrition_risk = clip01(
        0.7 - avg_tenure / 100 +
        (num_jobs / 12) * 0.5 -
        career_vel * 0.2 +
        job_gap / 50 +
        rng.normal(0, 0.1, n)
    )

    performance_score = clip0100(
        40 + skill_cnt * 0.8 + edu_level * 4 +
        yrs_exp * 0.5 + career_vel * 10 + has_cert * 5 +
        rng.normal(0, 5, n)
    )

    productivity_score = clip0100(
        performance_score * 0.85 + tech_rich * 15 +
        num_lang * 1.5 + rng.normal(0, 4, n)
    )

    kpi_score = clip0100(
        performance_score * 0.7 + career_vel * 15 +
        yrs_exp * 0.8 + rng.normal(0, 6, n)
    )

    team_contribution = clip0100(
        50 + career_vel * 20 + num_lang * 3 +
        edu_level * 3 + rng.normal(0, 8, n)
    )

    leadership_score = clip0100(
        20 + yrs_exp * 1.5 + edu_level * 6 +
        career_vel * 15 + num_lang * 4 +
        has_cert * 5 + rng.normal(0, 6, n)
    )

    executive_potential = clip01(
        (leadership_score / 100) * 0.6 +
        (edu_level / 5) * 0.3 +
        career_vel * 0.1 +
        rng.normal(0, 0.05, n)
    )

    learning_speed = clip01(
        0.3 + (skill_cnt / 50) * 0.4 +
        tech_rich * 0.2 + (5 - edu_level) / 20 +
        rng.normal(0, 0.05, n)
    )

    raise_probability = clip01(
        0.3 + (performance_score / 100) * 0.4 +
        (yrs_exp / 30) * 0.2 + career_vel * 0.1 +
        rng.normal(0, 0.08, n)
    )

    raise_percentage = np.clip(
        5 + (performance_score - 50) * 0.3 +
        career_vel * 5 + edu_level * 0.5 +
        rng.normal(0, 2, n),
        0, 40
    )

    time_to_raise_months = np.clip(
        24 - (performance_score - 50) * 0.3 +
        rng.normal(0, 3, n),
        3, 36
    )

    promotion_probability = clip01(
        0.1 + career_vel * 0.3 +
        (performance_score / 100) * 0.4 +
        (edu_level / 5) * 0.2 +
        rng.normal(0, 0.07, n)
    )

    time_to_promotion_months = np.clip(
        36 - career_vel * 12 - (performance_score - 50) * 0.2 +
        rng.normal(0, 5, n),
        6, 72
    )

    burnout_risk = clip01(
        0.5 + (num_jobs / 12) * 0.3 +
        job_gap * 0.01 - career_vel * 0.2 -
        (avg_tenure / 72) * 0.2 +
        rng.normal(0, 0.08, n)
    )

    loyalty_score = clip0100(
        80 - attrition_risk * 50 +
        avg_tenure / 5 - job_gap * 0.5 +
        rng.normal(0, 5, n)
    )

    job_hopping_risk = clip01(
        (num_jobs / 12) * 0.6 +
        attrition_risk * 0.3 -
        avg_tenure / 150 +
        rng.normal(0, 0.05, n)
    )

    culture_fit = clip0100(
        60 + career_vel * 15 + num_lang * 3 -
        job_gap * 0.5 + edu_level * 2 +
        rng.normal(0, 8, n)
    )

    engagement_score = clip0100(
        (1 - burnout_risk) * 60 + career_vel * 20 +
        (performance_score - 50) * 0.3 +
        rng.normal(0, 5, n)
    )

    y = np.column_stack([
        tenure_years, attrition_risk, raise_probability, raise_percentage,
        time_to_raise_months, performance_score, productivity_score, kpi_score,
        team_contribution, promotion_probability, time_to_promotion_months,
        leadership_score, executive_potential, learning_speed,
        burnout_risk, loyalty_score, job_hopping_risk, culture_fit, engagement_score,
    ])

    return X, y


# ─── model registry ─────────────────────────────────────────────────────────

_models: dict = {}
_explainers: dict = {}
_scaler: MinMaxScaler | None = None
_X_train: np.ndarray | None = None
_initialized: bool = False


def initialize():
    """Train all models. Called once at FastAPI startup."""
    global _models, _explainers, _scaler, _X_train, _initialized

    print("[ML] Generating synthetic training data...")
    X, y = _generate_synthetic_data(4000)
    _X_train = X

    _scaler = MinMaxScaler()
    X_scaled = _scaler.fit_transform(X)

    print("[ML] Training models...")
    for i, target in enumerate(TARGET_NAMES):
        model = xgb.XGBRegressor(
            n_estimators=80,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
        model.fit(X_scaled, y[:, i])
        _models[target] = model
        _explainers[target] = shap.TreeExplainer(model)
        print(f"  ✓ {target}")

    _initialized = True
    print("[ML] All models ready.")


def _ensure_initialized():
    if not _initialized:
        initialize()


# ─── prediction ─────────────────────────────────────────────────────────────

def _features_to_array(features: dict) -> np.ndarray:
    return np.array([[features.get(f, 0.0) for f in FEATURE_NAMES]])


def predict(features: dict) -> dict:
    _ensure_initialized()
    X = _features_to_array(features)
    X_scaled = _scaler.transform(X)

    raw = {}
    for target in TARGET_NAMES:
        val = float(_models[target].predict(X_scaled)[0])
        raw[target] = val

    # Clamp + round values
    def p(v, lo=0, hi=1, decimals=3):
        return round(float(np.clip(v, lo, hi)), decimals)

    # Survival probabilities (derived from tenure + attrition_risk)
    # Using exponential decay as a simple approximation
    base_tenure = raw["tenure_years"]
    attrition   = raw["attrition_risk"]
    hazard_rate = attrition / max(base_tenure, 0.5)

    def survival(months):
        return p(np.exp(-hazard_rate * months / 12))

    surv_curve = {
        str(m): round(float(np.exp(-hazard_rate * m / 12)), 4)
        for m in range(0, 61, 3)
    }

    return {
        "retention": {
            "tenure_years":        round(p(base_tenure, 0.1, 25) , 2),
            "attrition_risk":      p(attrition),
            "survival_6m":         survival(6),
            "survival_1y":         survival(12),
            "survival_2y":         survival(24),
            "survival_5y":         survival(60),
            "survival_curve":      surv_curve,
        },
        "salary": {
            "raise_probability":   p(raw["raise_probability"]),
            "raise_percentage":    p(raw["raise_percentage"], 0, 50, 1),
            "time_to_raise_months": p(raw["time_to_raise_months"], 1, 48, 1),
        },
        "performance": {
            "performance_score":   p(raw["performance_score"], 0, 100, 1),
            "productivity_score":  p(raw["productivity_score"], 0, 100, 1),
            "kpi_score":           p(raw["kpi_score"], 0, 100, 1),
            "team_contribution":   p(raw["team_contribution"], 0, 100, 1),
        },
        "career": {
            "promotion_probability":      p(raw["promotion_probability"]),
            "time_to_promotion_months":   p(raw["time_to_promotion_months"], 1, 84, 1),
            "leadership_score":           p(raw["leadership_score"], 0, 100, 1),
            "executive_potential":        p(raw["executive_potential"]),
            "learning_speed":             p(raw["learning_speed"]),
        },
        "behavioral": {
            "burnout_risk":    p(raw["burnout_risk"]),
            "loyalty_score":   p(raw["loyalty_score"], 0, 100, 1),
            "job_hopping_risk": p(raw["job_hopping_risk"]),
            "culture_fit":     p(raw["culture_fit"], 0, 100, 1),
            "engagement_score": p(raw["engagement_score"], 0, 100, 1),
        },
    }


# ─── explainability ──────────────────────────────────────────────────────────

def explain(features: dict, top_k: int = 5) -> dict:
    """Return SHAP-based explanations for all key targets."""
    _ensure_initialized()
    X = _features_to_array(features)
    X_scaled = _scaler.transform(X)

    key_targets = [
        "tenure_years", "attrition_risk", "performance_score",
        "promotion_probability", "leadership_score", "burnout_risk",
        "loyalty_score", "raise_probability",
    ]

    explanations = {}
    for target in key_targets:
        shap_vals = _explainers[target].shap_values(X_scaled)
        sv = shap_vals[0] if hasattr(shap_vals, "__len__") else shap_vals

        contrib = {FEATURE_NAMES[i]: float(sv[i]) for i in range(len(FEATURE_NAMES))}
        sorted_contrib = sorted(contrib.items(), key=lambda x: abs(x[1]), reverse=True)

        positives = [(k, round(v, 4)) for k, v in sorted_contrib if v > 0][:top_k]
        negatives = [(k, round(v, 4)) for k, v in sorted_contrib if v < 0][:top_k]

        explanations[target] = {
            "feature_contributions": {k: round(v, 4) for k, v in sorted_contrib},
            "top_positive": [{"feature": k, "value": v, "label": _feature_label(k)} for k, v in positives],
            "top_negative": [{"feature": k, "value": v, "label": _feature_label(k)} for k, v in negatives],
            "base_value": float(_explainers[target].expected_value
                                if not isinstance(_explainers[target].expected_value, np.ndarray)
                                else _explainers[target].expected_value[0]),
        }

    return explanations


def _feature_label(name: str) -> str:
    labels = {
        "years_experience":    "Years of Experience",
        "num_jobs":            "Number of Past Jobs",
        "avg_tenure_months":   "Avg Tenure per Job",
        "education_level":     "Education Level",
        "skill_count":         "Number of Skills",
        "has_certifications":  "Professional Certifications",
        "num_languages":       "Languages Spoken",
        "career_velocity":     "Career Progression Speed",
        "tech_stack_richness": "Tech Stack Depth",
        "job_gap_months":      "Employment Gaps",
    }
    return labels.get(name, name.replace("_", " ").title())


# ─── survival analysis ───────────────────────────────────────────────────────

def survival_analysis(features: dict) -> dict:
    """Run Kaplan-Meier and return survival curve + median tenure."""
    _ensure_initialized()
    preds = predict(features)
    tenure   = preds["retention"]["tenure_years"]
    attrition = preds["retention"]["attrition_risk"]

    # Simulate a small cohort around this candidate's profile
    rng = np.random.default_rng(int(features.get("years_experience", 5) * 100))
    n = 200
    durations = rng.exponential(scale=tenure, size=n)
    event_observed = rng.binomial(1, attrition, size=n)

    kmf = KaplanMeierFitter()
    kmf.fit(durations, event_observed=event_observed, label="Retention")

    timeline = [0, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10]
    km_probs = [
        float(kmf.survival_function_at_times([t]).values[0]) for t in timeline
    ]

    return {
        "timeline_years": timeline,
        "km_probabilities": km_probs,
        "median_tenure_years": float(kmf.median_survival_time_),
    }


# ─── scenario simulation ─────────────────────────────────────────────────────

def simulate_scenario(base_features: dict, modifications: dict) -> dict:
    """
    Recompute predictions with modified HR interventions.
    Modifications example: {salary_increase_pct: 20, remote_work: True, ...}
    """
    modified = base_features.copy()

    # Map HR interventions to feature deltas
    salary_increase = modifications.get("salary_increase_pct", 0)
    if salary_increase > 0:
        modified["career_velocity"]  = min(1.0, base_features.get("career_velocity", 0.5) + salary_increase / 100)
        modified["avg_tenure_months"] = base_features.get("avg_tenure_months", 12) * (1 + salary_increase / 200)

    if modifications.get("remote_work", False):
        modified["engagement_score_boost"] = 5   # conceptual — captured in loyalty proxy
        modified["job_gap_months"] = max(0, base_features.get("job_gap_months", 0) - 3)

    if modifications.get("training_program", False):
        modified["skill_count"]          = min(60, base_features.get("skill_count", 10) + 5)
        modified["has_certifications"]   = 1

    workload_reduction = modifications.get("workload_reduction_pct", 0)
    if workload_reduction > 0:
        modified["avg_tenure_months"] = base_features.get("avg_tenure_months", 12) * (1 + workload_reduction / 150)

    level_up = modifications.get("level_promotion", False)
    if level_up:
        modified["career_velocity"] = min(1.0, base_features.get("career_velocity", 0.5) + 0.2)

    base_preds     = predict(base_features)
    modified_preds = predict(modified)

    return {
        "base":     base_preds,
        "modified": modified_preds,
        "delta":    _compute_delta(base_preds, modified_preds),
    }


def _compute_delta(base: dict, modified: dict) -> dict:
    delta = {}
    for category, vals in base.items():
        delta[category] = {}
        for key, bval in vals.items():
            if key in ("survival_curve",):
                continue
            mval = modified.get(category, {}).get(key, bval)
            if isinstance(bval, (int, float)) and isinstance(mval, (int, float)):
                delta[category][key] = round(mval - bval, 4)
    return delta


# ─── digital twin ────────────────────────────────────────────────────────────

def digital_twin(features: dict) -> dict:
    """Project candidate metrics over 1, 3, 5, 10 years."""
    _ensure_initialized()

    base = predict(features)

    def project(horizon_years: int) -> dict:
        f = features.copy()
        f["years_experience"] = min(40, features.get("years_experience", 0) + horizon_years)
        f["avg_tenure_months"] = min(120, features.get("avg_tenure_months", 12) + horizon_years * 6)
        f["skill_count"]      = min(60, features.get("skill_count", 10) + horizon_years * 2)
        f["career_velocity"]  = min(1.0, features.get("career_velocity", 0.3) + horizon_years * 0.05)
        p = predict(f)
        return {
            "performance_score":      p["performance"]["performance_score"],
            "leadership_score":       p["career"]["leadership_score"],
            "promotion_probability":  p["career"]["promotion_probability"],
            "executive_potential":    p["career"]["executive_potential"],
            "attrition_risk":         p["retention"]["attrition_risk"],
            "loyalty_score":          p["behavioral"]["loyalty_score"],
            "burnout_risk":           p["behavioral"]["burnout_risk"],
            "engagement_score":       p["behavioral"]["engagement_score"],
        }

    return {
        "current":  {
            "performance_score":     base["performance"]["performance_score"],
            "leadership_score":      base["career"]["leadership_score"],
            "promotion_probability": base["career"]["promotion_probability"],
            "executive_potential":   base["career"]["executive_potential"],
            "attrition_risk":        base["retention"]["attrition_risk"],
            "loyalty_score":         base["behavioral"]["loyalty_score"],
            "burnout_risk":          base["behavioral"]["burnout_risk"],
            "engagement_score":      base["behavioral"]["engagement_score"],
        },
        "year_1":  project(1),
        "year_3":  project(3),
        "year_5":  project(5),
        "year_10": project(10),
    }


# ─── AI assistant ────────────────────────────────────────────────────────────

def answer_question(question: str, predictions: dict, explanations: dict) -> str:
    """Simple rule-based NLG assistant powered by SHAP values."""
    q = question.lower()

    def fmt_factors(target_key: str, direction: str = "positive") -> str:
        expl = explanations.get(target_key, {})
        factors = expl.get(f"top_{direction}", [])
        if not factors:
            return "various factors"
        return ", ".join(f['label'] for f in factors[:3])

    if any(kw in q for kw in ["retention", "tenure", "stay", "leave"]):
        tenure = predictions["retention"]["tenure_years"]
        attrition = predictions["retention"]["attrition_risk"]
        pos = fmt_factors("tenure_years", "positive")
        neg = fmt_factors("attrition_risk", "positive")
        return (
            f"The predicted tenure is {tenure:.1f} years with an attrition risk of "
            f"{attrition*100:.0f}%. Key factors supporting retention include: {pos}. "
            f"Risk factors include: {neg}. The survival curve shows when the candidate "
            f"is most likely to consider leaving."
        )

    if any(kw in q for kw in ["burnout", "stress", "exhausted", "fatigue"]):
        risk = predictions["behavioral"]["burnout_risk"]
        neg = fmt_factors("burnout_risk", "positive")
        return (
            f"The burnout risk is {risk*100:.0f}%. The main contributing factors are: {neg}. "
            f"Consider workload reduction, flexible working arrangements, or enrichment opportunities "
            f"to mitigate this risk."
        )

    if any(kw in q for kw in ["salary", "raise", "compensation", "pay"]):
        prob  = predictions["salary"]["raise_probability"]
        pct   = predictions["salary"]["raise_percentage"]
        months = predictions["salary"]["time_to_raise_months"]
        pos = fmt_factors("raise_probability", "positive")
        return (
            f"There is a {prob*100:.0f}% probability of a raise request within "
            f"{months:.0f} months, with an expected raise of {pct:.1f}%. "
            f"Key drivers: {pos}. Proactive salary reviews can reduce turnover risk."
        )

    if any(kw in q for kw in ["promotion", "advance", "grow", "career"]):
        prob  = predictions["career"]["promotion_probability"]
        months = predictions["career"]["time_to_promotion_months"]
        pos = fmt_factors("promotion_probability", "positive")
        return (
            f"Promotion probability stands at {prob*100:.0f}% with an expected timeline "
            f"of {months:.0f} months. Top influencing factors: {pos}. "
            f"Creating a structured development plan can accelerate this timeline."
        )

    if any(kw in q for kw in ["performance", "productivity", "kpi"]):
        perf = predictions["performance"]["performance_score"]
        prod = predictions["performance"]["productivity_score"]
        pos  = fmt_factors("performance_score", "positive")
        return (
            f"Predicted performance score is {perf:.0f}/100, productivity at {prod:.0f}/100. "
            f"Strongest contributors: {pos}. Regular feedback cycles and clear OKRs "
            f"will sustain high performance."
        )

    if any(kw in q for kw in ["leadership", "executive", "management", "lead"]):
        ls = predictions["career"]["leadership_score"]
        ep = predictions["career"]["executive_potential"]
        pos = fmt_factors("leadership_score", "positive")
        return (
            f"Leadership score: {ls:.0f}/100. Executive potential: {ep*100:.0f}%. "
            f"Key factors: {pos}. Assigning stretch assignments and cross-functional "
            f"projects can accelerate leadership development."
        )

    if any(kw in q for kw in ["loyal", "loyalty", "commitment", "dedicated"]):
        ls   = predictions["behavioral"]["loyalty_score"]
        eng  = predictions["behavioral"]["engagement_score"]
        pos  = fmt_factors("loyalty_score", "positive")
        return (
            f"Loyalty score: {ls:.0f}/100. Engagement: {eng:.0f}/100. "
            f"This candidate shows {('strong' if ls >= 70 else 'moderate')} commitment signals. "
            f"Key loyalty drivers: {pos}."
        )

    # generic fallback
    return (
        "I can answer questions about retention, burnout risk, salary, promotions, "
        "performance, and leadership. Try asking: 'Why is the retention high?' or "
        "'What are the main burnout factors?'"
    )
