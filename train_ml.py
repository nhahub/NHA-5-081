import os
import inspect
import json
import time
from pathlib import Path
try:
    import tomllib
except ImportError:
    import tomli as tomllib

import joblib
import pandas as pd
import pyarrow as pa
from deltalake import DeltaTable
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from ml_utils import FEATURE_LABELS, FEATURE_ORDER

Path("models").mkdir(exist_ok=True)
joblib_path = Path("models/rehabix_sap_model.joblib")
bundle_path = Path("models/rehabix_model_bundle.json")

with open(".streamlit/secrets.toml", "rb") as f:
    raw_secrets = tomllib.load(f)

hf_token = os.environ.get("HF_TOKEN", "").strip() or raw_secrets.get("huggingface", {}).get("hf_token", "").strip()
hf_repo_id = "zeyadmsn07/rehabix-substance-risk"

if not joblib_path.exists() or not bundle_path.exists():
    t0 = time.time()
    az = raw_secrets["azure"]
    storage_options = {"account_name": az["account_name"], "account_key": az["account_key"]}
    mh_path = "mh_client/mhcld_puf_20132023"

    print("1. Streaming sample from Azure Silver Delta table for ML training...", flush=True)
    try:
        dt = DeltaTable(f"abfss://silver@{az['account_name']}.dfs.core.windows.net/{mh_path}", storage_options=storage_options)
    except Exception:
        dt = DeltaTable(f"az://silver/{mh_path}", storage_options=storage_options)

    cols_needed = ["sap"] + FEATURE_ORDER
    scan_params = inspect.signature(dt.scan).parameters
    reader = dt.scan(columns=cols_needed) if "columns" in scan_params else dt.scan()

    target_rows = 120_000
    chunks = []
    collected = 0
    for raw_batch in reader:
        df = pa.record_batch(raw_batch).to_pandas()
        if len(df.columns) > len(cols_needed):
            df = df[cols_needed]
        df = df[df["sap"].isin([1, 2])].copy()
        if df.empty:
            continue
        if len(df) > 30000:
            df = df.sample(n=30000, random_state=42)
        for c in FEATURE_ORDER:
            df[c] = df[c].fillna(-9).astype("int32")
        df["target"] = (df["sap"] == 1).astype("int32")
        chunks.append(df[FEATURE_ORDER + ["target"]])
        collected += len(df)
        if collected >= target_rows:
            break

    train_data = pd.concat(chunks, ignore_index=True)
    if len(train_data) > target_rows:
        train_data = train_data.sample(n=target_rows, random_state=42).reset_index(drop=True)

    X = train_data[FEATURE_ORDER]
    y = train_data["target"]
    baseline_rate = float(y.mean())

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    print("2. Fitting Gradient Boosted Trees & Logistic Regression...", flush=True)
    gbdt = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_depth=6, random_state=42)
    gbdt.fit(X_train, y_train)
    gbdt_probs = gbdt.predict_proba(X_test)[:, 1]
    gbdt_auc = float(roc_auc_score(y_test, gbdt_probs))
    gbdt_acc = float(accuracy_score(y_test, (gbdt_probs >= 0.5).astype(int)))

    perm_n = min(6000, len(X_test))
    perm = permutation_importance(gbdt, X_test.iloc[:perm_n], y_test.iloc[:perm_n], n_repeats=3, random_state=42, scoring="roc_auc")
    importances = sorted(
        [{"feature": FEATURE_LABELS[col], "importance": round(max(0.0, float(imp)), 5)} for col, imp in zip(FEATURE_ORDER, perm.importances_mean)],
        key=lambda d: d["importance"],
        reverse=True,
    )

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_tr_ohe = ohe.fit_transform(X_train)
    X_te_ohe = ohe.transform(X_test)
    logreg = LogisticRegression(max_iter=500, C=1.0)
    logreg.fit(X_tr_ohe, y_train)
    lr_probs = logreg.predict_proba(X_te_ohe)[:, 1]
    lr_auc = float(roc_auc_score(y_test, lr_probs))
    lr_acc = float(accuracy_score(y_test, (lr_probs >= 0.5).astype(int)))

    weights_by_feature = {}
    idx = 0
    for col, cats in zip(FEATURE_ORDER, ohe.categories_):
        col_map = {}
        for c in cats:
            col_map[str(int(c))] = round(float(logreg.coef_[0][idx]), 6)
            idx += 1
        weights_by_feature[col] = col_map

    joblib.dump(gbdt, joblib_path, compress=3)
    bundle = {
        "hf_repo_id": hf_repo_id,
        "train_rows": int(len(train_data)),
        "baseline_rate": round(baseline_rate, 5),
        "metrics": {
            "gbdt_roc_auc": round(gbdt_auc, 4),
            "gbdt_accuracy": round(gbdt_acc, 4),
            "logreg_roc_auc": round(lr_auc, 4),
            "logreg_accuracy": round(lr_acc, 4),
        },
        "feature_importances": importances,
        "logreg": {"intercept": round(float(logreg.intercept_[0]), 6), "weights": weights_by_feature},
    }
    bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"   Trained in {time.time() - t0:.1f}s (GBDT ROC-AUC: {gbdt_auc:.4f})", flush=True)

try:
    from huggingface_hub import HfApi
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=hf_repo_id, repo_type="model", exist_ok=True)
    for fname in ["rehabix_sap_model.joblib", "rehabix_model_bundle.json"]:
        api.upload_file(path_or_fileobj=f"models/{fname}", path_in_repo=fname, repo_id=hf_repo_id, repo_type="model")
    print(f"3. Synced ML artifacts to Hugging Face Hub: https://huggingface.co/{hf_repo_id}", flush=True)
except Exception as exc:
    print(f"   HF upload note: {exc}", flush=True)
