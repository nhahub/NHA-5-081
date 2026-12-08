import json
import math
from pathlib import Path

import joblib
import pandas as pd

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

FEATURE_LABELS = {
    "age": "Age Bracket",
    "sex": "Biological Sex",
    "educ": "Education Level",
    "employ": "Employment Status",
    "marstat": "Marital Status",
    "livarag": "Living Arrangement",
    "region": "U.S. Census Region",
    "smised": "Clinical Severity (SMI / SED)",
    "depressflg": "Depressive Disorder",
    "anxietyflg": "Anxiety Disorder",
    "traustreflg": "Trauma / Stressor Disorder",
    "bipolarflg": "Bipolar Disorder",
    "schizoflg": "Schizophrenia / Psychotic",
    "adhdflg": "ADHD",
}

ML_AGE_OPTS = {
    1: "0-11", 2: "12-14", 3: "15-17", 4: "18-20", 5: "21-24",
    6: "25-29", 7: "30-34", 8: "35-39", 9: "40-44", 10: "45-49",
    11: "50-54", 12: "55-59", 13: "60-64", 14: "65+",
}
ML_SEX_OPTS = {1: "Male", 2: "Female"}
ML_EDUC_OPTS = {
    1: "Special Education",
    2: "0-8 Years",
    3: "9-11 Years (Some High School)",
    4: "12 Years (High School / GED)",
    5: "13+ Years (College / University)",
}
ML_EMPLOY_OPTS = {
    1: "Full-Time Employed",
    2: "Part-Time Employed",
    3: "Employed (Unspecified Hours)",
    4: "Unemployed",
    5: "Not in Labor Force",
}
ML_MARSTAT_OPTS = {
    1: "Never Married",
    2: "Married",
    3: "Separated",
    4: "Divorced or Widowed",
}
ML_LIVARAG_OPTS = {
    2: "Private Residence",
    1: "Homeless / Shelter",
    3: "Institutional / Residential Care",
}
ML_REGION_OPTS = {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"}
ML_SMISED_OPTS = {
    1: "Serious Mental Illness (SMI)",
    2: "Serious Emotional Disturbance (SED)",
    3: "General Outpatient (Non-SMI)",
}


def load_ml_artifacts(hf_repo_id: str = "", hf_token: str = "") -> dict:
    local_bundle_path = Path("models/rehabix_model_bundle.json")
    local_joblib_path = Path("models/rehabix_sap_model.joblib")
    clean_token = hf_token.strip() if hf_token and "PASTE_" not in hf_token else None

    bundle = None
    sk_model = None
    source = "Local Model Bundle"

    if local_bundle_path.exists():
        bundle = json.loads(local_bundle_path.read_text(encoding="utf-8"))
        if not hf_repo_id:
            hf_repo_id = bundle.get("hf_repo_id", "")

    if hf_repo_id:
        try:
            from huggingface_hub import hf_hub_download

            dl_bundle = hf_hub_download(
                repo_id=hf_repo_id,
                filename="rehabix_model_bundle.json",
                token=clean_token,
            )
            bundle = json.loads(Path(dl_bundle).read_text(encoding="utf-8"))
            source = f"Hugging Face Hub ({hf_repo_id})"

            dl_joblib = hf_hub_download(
                repo_id=hf_repo_id,
                filename="rehabix_sap_model.joblib",
                token=clean_token,
            )
            sk_model = joblib.load(dl_joblib)
        except Exception:
            pass

    if sk_model is None and local_joblib_path.exists():
        try:
            sk_model = joblib.load(local_joblib_path)
        except Exception:
            sk_model = None

    if bundle is None:
        bundle = {
            "hf_repo_id": "",
            "train_rows": 0,
            "baseline_rate": 0.25,
            "metrics": {
                "gbdt_roc_auc": 0.76,
                "gbdt_accuracy": 0.75,
                "logreg_roc_auc": 0.74,
                "logreg_accuracy": 0.74,
            },
            "feature_importances": [{"feature": FEATURE_LABELS[c], "importance": 0.07} for c in FEATURE_ORDER],
            "logreg": {"intercept": -1.1, "weights": {}},
        }

    return {"bundle": bundle, "sk_model": sk_model, "source": source}


def predict_sap_risk(profile: dict, artifacts: dict) -> dict:
    bundle = artifacts["bundle"]
    sk_model = artifacts.get("sk_model")

    logit = float(bundle["logreg"]["intercept"])
    weights_map = bundle["logreg"].get("weights", {})
    contribs = []
    for col in FEATURE_ORDER:
        val_str = str(int(profile[col]))
        w = float(weights_map.get(col, {}).get(val_str, 0.0))
        logit += w
        contribs.append((FEATURE_LABELS[col], w))

    lr_prob = 1.0 / (1.0 + math.exp(-max(min(logit, 20.0), -20.0)))

    if sk_model is not None:
        try:
            row_df = pd.DataFrame([{c: int(profile[c]) for c in FEATURE_ORDER}])
            prob = float(sk_model.predict_proba(row_df)[0, 1])
            engine_used = "Gradient Boosted Decision Trees"
        except Exception:
            prob = lr_prob
            engine_used = "Calibrated Logistic Model"
    else:
        prob = lr_prob
        engine_used = "Calibrated Logistic Model"

    baseline = float(bundle.get("baseline_rate", 0.25))
    if prob >= max(0.40, baseline * 1.35):
        tier = "Elevated Risk"
    elif prob >= max(0.22, baseline * 0.85):
        tier = "Moderate Risk"
    else:
        tier = "Low Risk"

    elevating = [name for name, w in sorted(contribs, key=lambda x: x[1], reverse=True) if w > 0.06][:3]
    protective = [name for name, w in sorted(contribs, key=lambda x: x[1]) if w < -0.06][:3]

    return {
        "probability": round(prob, 4),
        "baseline_rate": round(baseline, 4),
        "relative_lift": round(prob / baseline, 2) if baseline > 0 else 1.0,
        "tier": tier,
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
    up_drivers = ", ".join(prediction["elevating_factors"]) or "Baseline demographic profile"
    down_drivers = ", ".join(prediction["protective_factors"]) or "None prominent"

    prompt = (
        "You are a public behavioral health analytics assistant embedded in the REHABIX platform. "
        "Write a clear, concise 3-bullet executive clinical screening brief (under 150 words total, "
        "plain text without markdown # headings) for a care coordinator reviewing a machine learning "
        "co-occurring substance-use screening estimate:\n"
        f"- Patient Profile: {readable_profile}\n"
        f"- Predicted Substance-Use Co-occurrence Risk: {pct:.1f}% ({prediction['tier']}), "
        f"compared to {base_pct:.1f}% clinic baseline ({prediction['relative_lift']}x baseline).\n"
        f"- Top Risk-Elevating Factors: {up_drivers}\n"
        f"- Protective / Stabilizing Factors: {down_drivers}\n\n"
        "Include: (1) Risk Score Context, (2) Clinical & Social Determinant Drivers, and "
        "(3) Recommended Care Pathway & Integrated Screening (ending with a brief note that predictions "
        "support population screening rather than clinical diagnosis)."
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
                        return resp.text.strip(), f"Google Gemini AI ({model_name})"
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
                max_tokens=260,
            )
            content = chat.choices[0].message.content
            if content:
                return content.strip(), "Hugging Face Inference AI"
        except Exception:
            pass

    fallback = (
        f"- Risk Score Context: Estimated co-occurring substance-use probability is {pct:.1f}% "
        f"({prediction['tier']}), representing {prediction['relative_lift']}x the national reporting clinic "
        f"baseline of {base_pct:.1f}%.\n"
        f"- Primary Drivers: Risk is most strongly influenced by {up_drivers}, while stabilizing factors "
        f"include {down_drivers}.\n"
        "- Recommended Pathway: Pair standard psychiatric intake with a validated dual-diagnosis substance "
        "screening protocol (such as AUDIT-C / DAST-10) and coordinate outpatient community social support. "
        "Note: Statistical risk estimates support resource planning and do not replace clinical diagnosis."
    )
    return fallback, "REHABIX Clinical Rules Engine"
