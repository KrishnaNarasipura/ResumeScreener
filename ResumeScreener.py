import os
import re
import json
import argparse
import math
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

# PDF & DOCX parsing libs per environment guidance
from PyPDF2 import PdfReader
#from docx import Document
import docx2txt

def read_txt(path: str) -> str:
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()

def read_pdf(path: str) -> str:
    try:
        reader = PdfReader(path)
        text = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text.append(t)
        return "\n".join(text)
    except Exception as e:
        return ""

def read_docx_text(path):
    try:
        text = docx2txt.process(path)
        return text or ""
    except Exception as e:
        print(f"docx2txt error: {e}")


def load_resume_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return read_pdf(path)
    elif ext == ".docx":
        return read_docx_text(path)
    elif ext == ".txt":
        return read_txt(path)
    else:
        return ""

def clean_text(t: str) -> str:
    t = t.replace('\x0c', ' ')
    return re.sub(r'\s+', ' ', t).strip()

def tokenize(text: str) -> List[str]:
    # simple word tokenizer
    return re.findall(r"[A-Za-z0-9\+\#\.]+", text.lower())

def guess_name(text: str, filename: str) -> str:
    # Try from header lines or "Name:" patterns
    lines = [l.strip() for l in text.split("\n")[:10] if l.strip()]
    name_line = None
    for l in lines:
        if re.search(r'\b(name)\b[:\-]\s*', l.lower()):
            name_line = re.sub(r'(?i)name[:\-]\s*', '', l).strip()
            break
        # Heuristic: line with 2-3 capitalized words
        tokens = l.split()
        caps = [w for w in tokens if re.match(r'^[A-Z][a-z]+$', w)]
        if 2 <= len(caps) <= 3 and len(tokens) <= 6:
            name_line = " ".join(caps)
            break
    if name_line:
        return name_line
    # fallback: filename base
    return os.path.splitext(os.path.basename(filename))[0]

def extract_years_experience(text: str) -> Optional[float]:
    """
    Naive extractor:
    - Looks for patterns like 'X years of experience' or 'X+ years'
    - Returns the max found if multiple
    """
    patterns = [
        r'(\d+(?:\.\d+)?)\s*\+?\s*years?\s+of\s+experience',
        r'(\d+(?:\.\d+)?)\s*\+?\s*years?\b',
    ]
    candidates = []
    for p in patterns:
        for m in re.finditer(p, text.lower()):
            try:
                candidates.append(float(m.group(1)))
            except:
                pass
    return max(candidates) if candidates else None

def normalize_skills(skills: List[str], synonyms: Dict[str, List[str]]) -> Dict[str, List[str]]:
    # Lowercase everything for matching
    norm = {}
    for k in skills:
        variants = [k.lower()]
        for s in synonyms.get(k, []):
            variants.append(s.lower())
        norm[k] = list(set(variants))
    return norm

def match_skills(text: str, normalized: Dict[str, List[str]]) -> Tuple[List[str], List[str]]:
    text_low = text.lower()
    matched = []
    missing = []
    for canonical, variants in normalized.items():
        hit = False
        for v in variants:
            # word boundary-ish: allow symbols like .NET, C#
            if re.search(rf'(?<!\w){re.escape(v)}(?!\w)', text_low):
                hit = True
                break
        if hit:
            matched.append(canonical)
        else:
            missing.append(canonical)
    return matched, missing

def jaccard_similarity(a_tokens: List[str], b_tokens: List[str]) -> float:
    a_set = set(a_tokens)
    b_set = set(b_tokens)
    if not a_set or not b_set:
        return 0.0
    inter = len(a_set & b_set)
    union = len(a_set | b_set)
    return inter / union

def compute_score(
    matched_required: List[str],
    matched_optional: List[str],
    years: Optional[float],
    jd_tokens: List[str],
    resume_tokens: List[str],
    weights: Dict[str, float]
) -> float:
    score = 0.0
    score += len(matched_required) * weights.get("required_skill", 12)
    score += len(matched_optional) * weights.get("optional_skill", 5)
    sim = jaccard_similarity(jd_tokens, resume_tokens)
    score += sim * weights.get("text_similarity", 20)
    if years is not None:
        score += min(years, 40) * weights.get("years_experience_per_year", 4)
    return round(score, 2)

def decision_and_reasons(
    matched_required: List[str],
    missing_required: List[str],
    years: Optional[float],
    cfg_thresholds: Dict[str, float],
    total_score: float
) -> Tuple[str, List[str]]:
    reasons = []
    req_cov = len(matched_required) / (len(matched_required) + len(missing_required) or 1)
    if req_cov < cfg_thresholds.get("min_required_coverage", 0.6):
        reasons.append(f"Insufficient required skill coverage ({req_cov:.0%}). Missing: {', '.join(missing_required) or 'None'}")
    if years is None or years < cfg_thresholds.get("min_years_experience", 0):
        reasons.append(f"Insufficient years of experience (found: {years if years is not None else 'unknown'}, required: {cfg_thresholds.get('min_years_experience', 0)})")
    if total_score < cfg_thresholds.get("min_total_score", 60):
        reasons.append(f"Total score below threshold ({total_score} < {cfg_thresholds.get('min_total_score', 60)})")
    decision = "SELECTED" if not reasons else "REJECTED"
    return decision, reasons

def process_folder(resumes_dir: str, jd_path: str, config_path: str, output_csv: str = "screening_results.csv"):
    # Load config
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    required = cfg.get("required_skills", [])
    optional = cfg.get("optional_skills", [])
    synonyms = cfg.get("synonyms", {})
    thresholds = cfg.get("thresholds", {})
    weights = cfg.get("weights", {})

    # Load JD
    jd_text = read_txt(jd_path) if jd_path.lower().endswith(".txt") else read_docx_text(jd_path)
    jd_text = clean_text(jd_text)
    jd_tokens = tokenize(jd_text)

    # Normalize skill maps
    req_norm = normalize_skills(required, synonyms)
    opt_norm = normalize_skills(optional, synonyms)

    rows = []
    files = [os.path.join(resumes_dir, f) for f in os.listdir(resumes_dir)
             if os.path.splitext(f)[1].lower() in {".pdf", ".docx", ".txt"}]

    for fp in files:
        raw = load_resume_text(fp)
        text = clean_text(raw)
        name = guess_name(text, fp)
        years = extract_years_experience(text)

        matched_required, missing_required = match_skills(text, req_norm)
        matched_optional, _ = match_skills(text, opt_norm)

        resume_tokens = tokenize(text)
        score = compute_score(matched_required, matched_optional, years, jd_tokens, resume_tokens, weights)
        decision, reasons = decision_and_reasons(matched_required, missing_required, years, thresholds, score)

        rows.append({
            "candidate_name": name,
            "file": os.path.basename(fp),
            "score": score,
            "decision": decision,
            "matched_required_skills": ", ".join(matched_required),
            "missing_required_skills": ", ".join(missing_required),
            "matched_optional_skills": ", ".join(matched_optional),
            "years_experience": years if years is not None else "",
            "reasons": "; ".join(reasons)
        })

    # Write CSV
    import csv
    headers = ["candidate_name", "file", "score", "decision",
               "matched_required_skills", "missing_required_skills",
               "matched_optional_skills", "years_experience", "reasons"]

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Summary printout
    selected = [r for r in rows if r["decision"] == "SELECTED"]
    rejected = [r for r in rows if r["decision"] == "REJECTED"]

    print(f"\nRole: {cfg.get('role_title', 'N/A')}")
    print(f"Processed {len(rows)} resumes → SELECTED: {len(selected)}, REJECTED: {len(rejected)}")
    print(f"Results saved to: {output_csv}\n")

    print("Top selected candidates:")
    for r in sorted(selected, key=lambda x: -x["score"])[:10]:
        print(f"  - {r['candidate_name']} (Score: {r['score']}) | Required: {r['matched_required_skills']} | Optional: {r['matched_optional_skills']}")

    print("\nSample rejection reasons:")
    for r in sorted(rejected, key=lambda x: -x["score"])[:3]:
        print(f"  - {r['candidate_name']} → {r['reasons']}")

def main():
    parser = argparse.ArgumentParser(description="Resume screening against job requirements.")
    parser.add_argument("--resumes_dir", required=True, help="Path to folder with resumes (.pdf/.docx/.txt)")
    parser.add_argument("--jd_path", required=True, help="Path to JD file (.txt or .docx)")
    parser.add_argument("--config_path", required=True, help="Path to config.json")
    parser.add_argument("--output_csv", default="screening_results.csv", help="Output CSV path")
    args = parser.parse_args()
    process_folder(args.resumes_dir, args.jd_path, args.config_path, args.output_csv)


if __name__ == "__main__":
    main()
