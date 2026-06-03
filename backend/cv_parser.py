"""
CV Parser — extracts structured data from PDF, DOCX, or TXT files.
All processing is done in-memory (no disk writes).
"""

import re
import io
from typing import Optional


# ─── helpers ───────────────────────────────────────────────────────────────

EDUCATION_KEYWORDS = {
    "phd": 5, "ph.d": 5, "doctorate": 5, "doctoral": 5,
    "master": 4, "msc": 4, "m.sc": 4, "mba": 4, "m.b.a": 4, "m.eng": 4,
    "bachelor": 3, "bsc": 3, "b.sc": 3, "b.eng": 3, "licence": 3, "licencié": 3,
    "associate": 2, "bts": 2, "dut": 2, "hnd": 2,
    "high school": 1, "baccalauréat": 1, "baccalaureat": 1, "lycée": 1,
}

TECH_SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "react", "angular", "vue", "node", "django", "flask", "fastapi", "spring",
    "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "docker", "kubernetes", "aws", "azure", "gcp", "terraform", "ansible",
    "machine learning", "deep learning", "tensorflow", "pytorch", "scikit-learn",
    "pandas", "numpy", "spark", "hadoop", "kafka", "airflow",
    "git", "linux", "bash", "powershell", "ci/cd", "jenkins", "github actions",
    "html", "css", "sass", "tailwind", "graphql", "rest", "microservices",
]

SOFT_SKILLS = [
    "leadership", "communication", "teamwork", "problem solving", "analytical",
    "project management", "agile", "scrum", "kanban", "jira", "confluence",
    "stakeholder management", "strategic thinking", "negotiation", "mentoring",
]

LANGUAGE_KEYWORDS = [
    "english", "french", "arabic", "spanish", "german", "italian", "portuguese",
    "chinese", "mandarin", "japanese", "korean", "russian", "dutch",
    "anglais", "français", "arabe", "espagnol", "allemand",
]

CERT_KEYWORDS = [
    "certified", "certification", "certificate", "aws certified", "pmp", "cissp",
    "cfa", "cpa", "ccna", "ccnp", "azure certified", "google certified",
    "tensorflow developer", "scrum master", "safe", "itil", "comptia",
]

JOB_TITLES = [
    "engineer", "developer", "manager", "analyst", "consultant", "architect",
    "director", "lead", "senior", "junior", "intern", "head of", "chief",
    "officer", "specialist", "coordinator", "scientist", "researcher",
    "ingénieur", "développeur", "responsable", "analyste", "chef de projet",
]


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    """Try pdfplumber first, fallback to PyPDF2."""
    text = ""
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception:
        pass

    if not text.strip():
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(io.BytesIO(file_bytes))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception:
            pass

    return text


def _extract_text_from_docx(file_bytes: bytes) -> str:
    from docx import Document
    doc = Document(io.BytesIO(file_bytes))
    return "\n".join(para.text for para in doc.paragraphs)


def _extract_text(file_bytes: bytes, filename: str) -> str:
    ext = filename.lower().split(".")[-1]
    if ext == "pdf":
        return _extract_text_from_pdf(file_bytes)
    elif ext in ("docx", "doc"):
        return _extract_text_from_docx(file_bytes)
    else:
        return file_bytes.decode("utf-8", errors="ignore")


# ─── extraction helpers ─────────────────────────────────────────────────────

def _extract_email(text: str) -> str:
    match = re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", text, re.IGNORECASE)
    return match.group(0) if match else ""


def _extract_phone(text: str) -> str:
    match = re.search(r"(\+?\d[\d\s\-().]{7,15}\d)", text)
    return match.group(0).strip() if match else ""


def _extract_name(text: str) -> str:
    """Heuristic: first non-empty line that looks like a proper name."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for line in lines[:8]:
        # Skip lines that are clearly contact info or long descriptions
        if len(line) > 60:
            continue
        if re.search(r"[@\d/\\|<>]", line):
            continue
        words = line.split()
        if 1 < len(words) <= 5 and all(w[0].isupper() or w[0].isalpha() for w in words if w):
            return line
    return lines[0] if lines else "Unknown"


def _extract_education(text: str) -> list[dict]:
    """Extract education entries with institution, degree, year."""
    education = []
    lines = text.split("\n")
    for i, line in enumerate(lines):
        line_lower = line.lower()
        for kw, level in EDUCATION_KEYWORDS.items():
            if kw in line_lower:
                year_match = re.search(r"(19|20)\d{2}", line)
                entry = {
                    "text": line.strip(),
                    "level": level,
                    "year": int(year_match.group(0)) if year_match else None,
                }
                if entry not in education:
                    education.append(entry)
                break
    return education[:5]  # cap at 5


def _extract_experience(text: str) -> list[dict]:
    """Extract work experience blocks."""
    experience = []

    # Find year ranges like 2019-2022, 2019 – 2022, Jan 2019 - Dec 2022
    year_pattern = re.compile(
        r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s*)?"
        r"(20\d{2}|19\d{2})"
        r"\s*[-–—to]+\s*"
        r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s*)?"
        r"(20\d{2}|19\d{2}|[Pp]resent|[Cc]urrent|[Aa]ujourd'hui|[Cc]e jour)",
        re.IGNORECASE,
    )

    lines = text.split("\n")
    for i, line in enumerate(lines):
        match = year_pattern.search(line)
        if match:
            start_year = int(match.group(2))
            end_raw = match.group(4)
            if re.match(r"(present|current|aujourd|ce jour)", end_raw, re.IGNORECASE):
                import datetime
                end_year = datetime.datetime.now().year
                is_current = True
            else:
                end_year = int(end_raw)
                is_current = False

            # Look for job title in surrounding lines
            context = " ".join(lines[max(0, i-1):i+2])
            title = ""
            for jt in JOB_TITLES:
                if jt in context.lower():
                    title = jt.title()
                    break

            experience.append({
                "start_year": start_year,
                "end_year": end_year,
                "duration_months": (end_year - start_year) * 12,
                "is_current": is_current,
                "title": title,
                "text": line.strip(),
            })

    return experience


def _extract_skills(text: str) -> dict:
    text_lower = text.lower()
    tech = [s for s in TECH_SKILLS if s in text_lower]
    soft = [s for s in SOFT_SKILLS if s in text_lower]
    return {"technical": tech, "soft": soft}


def _extract_certifications(text: str) -> list[str]:
    text_lower = text.lower()
    found = []
    lines = text.split("\n")
    for line in lines:
        ll = line.lower()
        if any(kw in ll for kw in CERT_KEYWORDS):
            found.append(line.strip())
    return list(dict.fromkeys(found))[:10]  # unique, max 10


def _extract_languages(text: str) -> list[str]:
    text_lower = text.lower()
    return [lang.capitalize() for lang in LANGUAGE_KEYWORDS if lang in text_lower]


# ─── feature engineering ────────────────────────────────────────────────────

def _compute_features(education: list, experience: list, skills: dict, certifications: list, languages: list) -> dict:
    """Convert extracted CV data into ML feature vector."""

    # Education level (highest)
    education_level = max((e["level"] for e in education), default=1)

    # Experience stats
    num_jobs = max(len(experience), 1)
    if experience:
        tenures = [e["duration_months"] for e in experience if e["duration_months"] > 0]
        avg_tenure_months = sum(tenures) / len(tenures) if tenures else 12
        years_experience = sum(tenures) / 12
        # Career velocity: did titles trend upward?
        has_senior = any("senior" in (e.get("title") or "").lower() or "lead" in (e.get("title") or "").lower()
                         or "head" in (e.get("title") or "").lower() or "director" in (e.get("title") or "").lower()
                         for e in experience)
        has_junior = any("junior" in (e.get("title") or "").lower() or "intern" in (e.get("title") or "").lower()
                         for e in experience)
        if has_senior and has_junior:
            career_velocity = 1.0  # clear progression
        elif has_senior:
            career_velocity = 0.6
        elif has_junior:
            career_velocity = 0.2
        else:
            career_velocity = 0.5

        # Gap detection (years with no job)
        sorted_exp = sorted(experience, key=lambda x: x["start_year"])
        job_gap_months = 0.0
        for i in range(1, len(sorted_exp)):
            gap = (sorted_exp[i]["start_year"] - sorted_exp[i - 1]["end_year"]) * 12
            if gap > 0:
                job_gap_months += gap
    else:
        avg_tenure_months = 12.0
        years_experience = 0.0
        career_velocity = 0.3
        job_gap_months = 0.0

    skill_count = len(skills["technical"]) + len(skills["soft"])
    has_certifications = 1 if certifications else 0
    num_languages = max(len(languages), 1)

    tech_stack_richness = min(len(skills["technical"]) / 20.0, 1.0)  # normalize to 0-1

    return {
        "years_experience": round(min(years_experience, 40.0), 2),
        "num_jobs": min(num_jobs, 15),
        "avg_tenure_months": round(min(avg_tenure_months, 120.0), 2),
        "education_level": education_level,
        "skill_count": min(skill_count, 60),
        "has_certifications": has_certifications,
        "num_languages": min(num_languages, 6),
        "career_velocity": round(career_velocity, 2),
        "tech_stack_richness": round(tech_stack_richness, 3),
        "job_gap_months": round(min(job_gap_months, 36.0), 2),
    }


# ─── public API ─────────────────────────────────────────────────────────────

def parse_cv(file_bytes: bytes, filename: str) -> dict:
    """
    Parse a CV file and return a structured candidate profile + feature vector.

    Returns:
        {
            "profile": { name, email, phone, education, experience, skills, certifications, languages },
            "features": { years_experience, num_jobs, avg_tenure_months, ... },
            "raw_text_length": int
        }
    """
    text = _extract_text(file_bytes, filename)

    name = _extract_name(text)
    email = _extract_email(text)
    phone = _extract_phone(text)
    education = _extract_education(text)
    experience = _extract_experience(text)
    skills = _extract_skills(text)
    certifications = _extract_certifications(text)
    languages = _extract_languages(text)

    features = _compute_features(education, experience, skills, certifications, languages)

    return {
        "profile": {
            "name": name,
            "email": email,
            "phone": phone,
            "education": education,
            "experience": experience,
            "skills": skills,
            "certifications": certifications,
            "languages": languages,
        },
        "features": features,
        "raw_text_length": len(text),
    }
