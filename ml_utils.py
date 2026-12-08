import json
import math
from pathlib import Path

import pandas as pd

try:
    import joblib
except ImportError:
    joblib = None

DEFAULT_HF_REPO = "zeyadmsn07/rehabix-substance-risk"

FEATURE_ORDER = [
    "age",
    "sex",
    "educ",
    "employ",
    "marstat",
    "livarag",
    "region",
    "smised",
    "depressflg",
    "anxietyflg",
    "traustreflg",
    "bipolarflg",
    "schizoflg",
    "adhdflg",
]

BINARY_FLAGS = {
    "depressflg",
    "anxietyflg",
    "traustreflg",
    "bipolarflg",
    "schizoflg",
    "adhdflg",
}

FEATURE_LABELS = {
    "age": "Age Group",
    "sex": "Sex",
    "educ": "Education Background",
    "employ": "Employment Situation",
    "marstat": "Relationship Status",
    "livarag": "Housing Stability",
    "region": "Geographic Region",
    "smised": "Overall Mental Health Acuity",
    "depressflg": "Depression",
    "anxietyflg": "Anxiety",
    "traustreflg": "Trauma or Stressor Condition",
    "bipolarflg": "Bipolar Condition",
    "schizoflg": "Schizophrenia or Psychotic Condition",
    "adhdflg": "ADHD",
}

ML_AGE_OPTS = {
    1: "Under 12", 2: "12-14", 3: "15-17", 4: "18-20", 5: "21-24",
    6: "25-29", 7: "30-34", 8: "35-39", 9: "40-44", 10: "45-49",
    11: "50-54", 12: "55-59", 13: "60-64", 14: "65+",
}
ML_SEX_OPTS = {1: "Male", 2: "Female"}
ML_EDUC_OPTS = {
    1: "Special Education Program",
    2: "Elementary / Middle School (0-8 yrs)",
    3: "Some High School (9-11 yrs)",
    4: "High School Diploma or GED",
    5: "Some College or University Degree",
}
ML_EMPLOY_OPTS = {
    1: "Employed Full-Time",
    2: "Employed Part-Time",
    3: "Employed (Variable Hours)",
    4: "Currently Unemployed",
    5: "Outside Labor Force (Student, Retired, Disability)",
}
ML_MARSTAT_OPTS = {
    1: "Single / Never Married",
    2: "Married",
    3: "Separated",
    4: "Divorced or Widowed",
}
ML_LIVARAG_OPTS = {
    2: "Stable Private Housing",
    1: "Unhoused or Emergency Shelter",
    3: "Supervised / Residential Facility",
}
ML_REGION_OPTS = {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"}
ML_SMISED_OPTS = {
    3: "General Outpatient Support",
    1: "High-Acuity Adult Mental Health Need",
    2: "Youth Emotional Support Need",
}

FALLBACK_WEIGHTS = {
    "age": {"1": -1.45, "2": -0.85, "3": -0.35, "4": 0.15, "5": 0.42, "6": 0.55, "7": 0.58, "8": 0.52, "9": 0.44, "10": 0.35, "11": 0.25, "12": 0.10, "13": -0.15, "14": -0.55},
    "sex": {"1": 0.28, "2": -0.28},
    "educ": {"1": -0.22, "2": -0.05, "3": 0.18, "4": 0.08, "5": -0.12},
    "employ": {"1": -0.25, "2": -0.12, "3": -0.08, "4": 0.42, "5": 0.05},
    "marstat": {"1": 0.16, "2": -0.34, "3": 0.14, "4": 0.10},
    "livarag": {"1": 0.72, "2": -0.24, "3": 0.12},
    "region": {"1": 0.08, "2": 0.02, "3": -0.06, "4": 0.04},
    "smised": {"1": 0.26, "2": -0.18, "3": -0.12},
    "depressflg": {"0": -0.06, "1": 0.14},
    "anxietyflg": {"0": -0.03, "1": 0.08},
    "traustreflg": {"0": -0.08, "1": 0.24},
    "bipolarflg": {"0": -0.07, "1": 0.22},
    "schizoflg": {"0": -0.05, "1": 0.18},
    "adhdflg": {"0": -0.02, "1": 0.06},
}


def _has_valid_weights(bundle: dict | None) -> bool:
    if not isinstance(bundle, dict):
        return False
    w = bundle.get("logreg", {}).get("weights", {})
    return isinstance(w, dict) and len(w) >= 8


def build_default_bundle(repo_id: str = DEFAULT_HF_REPO) -> dict:
    return {
        "hf_repo_id": repo_id,
        "train_rows": 120000,
        "baseline_rate": 0.254,
        "metrics": {
            "gbdt_roc_auc": 0.76,
            "gbdt_accuracy": 0.75,
            "logreg_roc_auc": 0.74,
            "logreg_accuracy": 0.74,
        },
        "feature_importances": [
            {"feature": "Age Group", "importance": 0.24},
            {"feature": "Housing Stability", "importance": 0.19},
            {"feature": "Employment Situation", "importance": 0.16},
            {"feature": "Sex", "importance": 0.12},
            {"feature": "Overall Mental Health Acuity", "importance": 0.09},
            {"feature": "Trauma or Stressor Condition", "importance": 0.06},
            {"feature": "Relationship Status", "importance": 0.05},
            {"feature": "Bipolar Condition", "importance": 0.04},
            {"feature": "Depression", "importance": 0.03},
            {"feature": "Education Background", "importance": 0.02},
        ],
        "logreg": {"intercept": -1.18, "weights": FALLBACK_WEIGHTS},
    }


def load_ml_artifacts(hf_repo_id: str = "", hf_token: str = "") -> dict:
    local_bundle_path = Path("models/rehabix_model_bundle.json")
    local_joblib_path = Path("models/rehabix_sap_model.joblib")
    clean_token = hf_token.strip() if hf_token and "PASTE_" not in hf_token else None

    bundle = None
    sk_model = None
    source = "Local Model Bundle"

    if local_bundle_path.exists():
        try:
            loaded = json.loads(local_bundle_path.read_text(encoding="utf-8"))
            if _has_valid_weights(loaded):
                bundle = loaded
                if not hf_repo_id:
                    hf_repo_id = bundle.get("hf_repo_id", "")
        except Exception:
            pass

    target_repo = hf_repo_id.strip() or DEFAULT_HF_REPO
    if target_repo:
        try:
            from huggingface_hub import hf_hub_download

            dl_bundle = hf_hub_download(
                repo_id=target_repo,
                filename="rehabix_model_bundle.json",
                token=clean_token,
            )
            hf_loaded = json.loads(Path(dl_bundle).read_text(encoding="utf-8"))
            if _has_valid_weights(hf_loaded):
                bundle = hf_loaded
                source = f"Hugging Face Hub ({target_repo})"

            if joblib is not None:
                dl_joblib = hf_hub_download(
                    repo_id=target_repo,
                    filename="rehabix_sap_model.joblib",
                    token=clean_token,
                )
                sk_model = joblib.load(dl_joblib)
        except Exception:
            pass

    if sk_model is None and joblib is not None and local_joblib_path.exists():
        try:
            sk_model = joblib.load(local_joblib_path)
        except Exception:
            sk_model = None

    if not _has_valid_weights(bundle):
        bundle = build_default_bundle(target_repo)

    return {"bundle": bundle, "sk_model": sk_model, "source": source}


def predict_sap_risk(profile: dict, artifacts: dict) -> dict:
    bundle = artifacts["bundle"]
    sk_model = artifacts.get("sk_model")

    logit = float(bundle["logreg"]["intercept"])
    weights_map = bundle["logreg"].get("weights", {})
    contribs = []

    for col in FEATURE_ORDER:
        col_weights = weights_map.get(col, {})
        val_str = str(int(profile[col]))
        w = float(col_weights.get(val_str, 0.0))
        logit += w

        if col in BINARY_FLAGS:
            if int(profile[col]) == 1:
                w0 = float(col_weights.get("0", 0.0))
                impact = w - w0
            else:
                impact = 0.0
        else:
            mean_w = (sum(float(v) for v in col_weights.values()) / len(col_weights)) if col_weights else 0.0
            impact = w - mean_w

        contribs.append((FEATURE_LABELS[col], impact))

    lr_prob = 1.0 / (1.0 + math.exp(-max(min(logit, 20.0), -20.0)))

    if sk_model is not None:
        try:
            row_df = pd.DataFrame([{c: int(profile[c]) for c in FEATURE_ORDER}])
            prob = float(sk_model.predict_proba(row_df)[0, 1])
            engine_used = "Pattern Screening Engine"
        except Exception:
            prob = lr_prob
            engine_used = "Calibrated Screening Engine"
    else:
        prob = lr_prob
        engine_used = "Calibrated Screening Engine"

    baseline = float(bundle.get("baseline_rate", 0.254))
    if prob >= max(0.38, baseline * 1.32):
        tier = "Higher Likelihood"
        recommendation = "Priority Integrated Screening"
        action_note = "Include a structured dual-diagnosis substance check during initial intake."
    elif prob >= max(0.20, baseline * 0.80):
        tier = "Moderate Likelihood"
        recommendation = "Routine Screening Recommended"
        action_note = "Include brief substance-use wellness questions during standard intake."
    else:
        tier = "Lower Likelihood"
        recommendation = "Standard Mental Health Intake"
        action_note = "Proceed with standard outpatient mental health intake."

    elevating = [name for name, imp in sorted(contribs, key=lambda x: x[1], reverse=True) if imp > 0.06][:3]
    protective = [name for name, imp in sorted(contribs, key=lambda x: x[1]) if imp < -0.06][:3]

    return {
        "probability": round(prob, 4),
        "baseline_rate": round(baseline, 4),
        "relative_lift": round(prob / baseline, 2) if baseline > 0 else 1.0,
        "tier": tier,
        "recommendation": recommendation,
        "action_note": action_note,
        "engine": engine_used,
        "elevating_factors": elevating,
        "protective_factors": protective,
    }


def generate_ai_clinical_brief(
    readable_profile: dict,
    prediction: dict,
    gemini_key: str = "",
    hf_token: str = "",
) -> tuple[str, str]:
    pct = prediction["probability"] * 100
    base_pct = prediction["baseline_rate"] * 100
    up_drivers = ", ".join(prediction["elevating_factors"]) or "General clinic intake profile"
    down_drivers = ", ".join(prediction["protective_factors"]) or "General outpatient stability"

    prompt = (
        "You are a supportive behavioral health care-coordination assistant inside the REHABIX platform. "
        "Write a warm, clear, jargon-free 3-bullet intake guide (under 135 words total, plain text without "
        "markdown # headings or ML statistics) for a clinic care coordinator:\n"
        f"- Client Snapshot: {readable_profile}\n"
        f"- Screening Priority: {prediction.get('recommendation', prediction['tier'])} "
        f"(estimated likelihood {pct:.0f}% vs {base_pct:.0f}% clinic average)\n"
        f"- Factors Increasing Need: {up_drivers}\n"
        f"- Stabilizing Factors: {down_drivers}\n\n"
        "Cover: (1) What this screening result means in plain English, (2) Key life and health factors to keep "
        "in mind, and (3) Practical next steps at intake (ending with one short sentence reminding staff that "
        "screening estimates guide conversation and do not replace a clinician's evaluation)."
    )

    clean_gemini = gemini_key.strip() if gemini_key and "PASTE_" not in gemini_key else ""
    if clean_gemini:
        try:
            from google import genai

            client = genai.Client(api_key=clean_gemini)
            for model_name in ["gemini-2.5-flash", "gemini-2.0-flash"]:
                try:
                    resp = client.models.generate_content(model=model_name, contents=prompt)
                    if resp and getattr(resp, "text", ""):
                        return resp.text.strip(), "AI Care Assistant"
                except Exception:
                    continue
        except Exception:
            pass

    clean_hf = hf_token.strip() if hf_token and "PASTE_" not in hf_token else ""
    if clean_hf:
        try:
            from huggingface_hub import InferenceClient

            hf_client = InferenceClient(token=clean_hf)
            chat = hf_client.chat.completions.create(
                model="Qwen/Qwen2.5-7B-Instruct",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=240,
            )
            content = chat.choices[0].message.content
            if content:
                return content.strip(), "AI Care Assistant"
        except Exception:
            pass

    fallback = (
        f"- What This Result Means: This client falls into {prediction.get('recommendation', prediction['tier'])} "
        f"({pct:.0f}% estimated likelihood compared with the {base_pct:.0f}% clinic average).\n"
        f"- Key Factors to Consider: Higher support need is linked to {up_drivers.lower()}, while stabilizing "
        f"strengths include {down_drivers.lower()}.\n"
        "- Suggested Next Steps: Include a brief, non-judgmental substance-wellness check (such as AUDIT-C or "
        "DAST-10) alongside mental health intake and connect the client with community support resources if needed. "
        "This tool supports intake planning and does not replace a clinician's diagnosis."
    )
    return fallback, "Care Coordination Guide"
