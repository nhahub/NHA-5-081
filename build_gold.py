import inspect
import io
import time
try:
    import tomllib
except ImportError:
    import tomli as tomllib

import pandas as pd
import pyarrow as pa
from azure.core.exceptions import ResourceExistsError
from azure.storage.blob import BlobServiceClient
from deltalake import DeltaTable

t0 = time.time()

with open(".streamlit/secrets.toml", "rb") as f:
    secrets = tomllib.load(f)["azure"]

account_name = secrets["account_name"]
account_key = secrets["account_key"]
storage_options = {"account_name": account_name, "account_key": account_key}

blob_service = BlobServiceClient(
    account_url=f"https://{account_name}.blob.core.windows.net",
    credential=account_key,
)
silver_client = blob_service.get_container_client("silver")
gold_client = blob_service.get_container_client("gold")
try:
    gold_client.create_container()
    print("Created 'gold' container in Azure Storage.", flush=True)
except ResourceExistsError:
    print("Using existing 'gold' container in Azure Storage.", flush=True)

def open_delta(path):
    try:
        return DeltaTable(f"abfss://silver@{account_name}.dfs.core.windows.net/{path}", storage_options=storage_options)
    except Exception:
        return DeltaTable(f"az://silver/{path}", storage_options=storage_options)

def upload_parquet(df, blob_name):
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    size_kb = buf.tell() / 1024
    buf.seek(0)
    gold_client.upload_blob(name=blob_name, data=buf, overwrite=True)
    print(f"  -> Uploaded gold/{blob_name} ({len(df):,} rows, {size_kb:.1f} KB)", flush=True)

# Pre-calculate approx sizes from silver blobs
silver_blobs = list(silver_client.list_blobs())
def get_size_mb(prefix):
    return round(sum(
        b.size for b in silver_blobs
        if b.name.startswith(f"{prefix}/") and "/_delta_log/" not in b.name
    ) / (1024 * 1024), 2)

dq_tables = []
dq_columns = []

# ==========================================================
# 1. HEALTHCARE (TRAIN + TEST)
# ==========================================================
print("\n[1/3] Processing healthcare/train & healthcare/test...", flush=True)
hc_frames = []
for split_name in ["train", "test"]:
    path = f"healthcare/{split_name}"
    df_part = open_delta(path).to_pandas(engine="datafusion")
    dq_tables.append({
        "table_name": path,
        "row_count": int(len(df_part)),
        "column_count": int(df_part.shape[1]),
        "size_mb": get_size_mb(path),
        "duplicate_rows": int(df_part.duplicated().sum()),
        "last_processed": str(df_part["silver_processed_date"].max()),
    })
    for col in df_part.columns:
        nulls = int(df_part[col].isna().sum())
        dq_columns.append({
            "table_name": path,
            "column_name": col,
            "missing_count": nulls,
            "missing_pct": round(nulls / len(df_part) * 100, 3) if len(df_part) else 0.0,
        })
    df_part["split"] = split_name
    df_part["silver_processed_date"] = df_part["silver_processed_date"].astype(str)
    hc_frames.append(df_part)

hc_all = pd.concat(hc_frames, ignore_index=True)
upload_parquet(hc_all, "healthcare_patients.parquet")

# ==========================================================
# 2. DRUG UTILIZATION (SDUD 2025)
# ==========================================================
print("\n[2/3] Processing drug_utilization/sdud2025_updatedjuly2026...", flush=True)
drug_path = "drug_utilization/sdud2025_updatedjuly2026"
drug_df = open_delta(drug_path).to_pandas(engine="datafusion")

dq_tables.append({
    "table_name": drug_path,
    "row_count": int(len(drug_df)),
    "column_count": int(drug_df.shape[1]),
    "size_mb": get_size_mb(drug_path),
    "duplicate_rows": int(drug_df.duplicated(subset=["state", "ndc", "year", "quarter", "utilization_type"]).sum()),
    "last_processed": str(drug_df["silver_processed_date"].max()),
})
for col in drug_df.columns:
    nulls = int(drug_df[col].isna().sum())
    dq_columns.append({
        "table_name": drug_path,
        "column_name": col,
        "missing_count": nulls,
        "missing_pct": round(nulls / len(drug_df) * 100, 3) if len(drug_df) else 0.0,
    })

drug_df["state"] = drug_df["state"].fillna("Unknown").astype(str).str.strip()
drug_df["product_name"] = drug_df["product_name"].fillna("Unknown").astype(str).str.strip()
drug_df["utilization_type"] = drug_df["utilization_type"].fillna("Unknown").astype(str).str.strip()
drug_df["suppression_int"] = drug_df["suppression_used"].fillna(False).astype(int)

drug_state_q = drug_df.groupby(["state", "year", "quarter", "utilization_type"], as_index=False).agg(
    records=("ndc", "count"),
    unique_products=("product_name", "nunique"),
    suppressed_records=("suppression_int", "sum"),
    prescriptions=("number_of_prescriptions", "sum"),
    units_reimbursed=("units_reimbursed", "sum"),
    total_reimbursed=("total_amount_reimbursed", "sum"),
    medicaid_reimbursed=("medicaid_amount_reimbursed", "sum"),
    non_medicaid_reimbursed=("non_medicaid_amount_reimbursed", "sum"),
)
upload_parquet(drug_state_q, "drug_state_quarter.parquet")

drug_explorer = drug_df.groupby(["state", "quarter", "utilization_type", "product_name"], as_index=False).agg(
    records=("ndc", "count"),
    suppressed_records=("suppression_int", "sum"),
    prescriptions=("number_of_prescriptions", "sum"),
    units_reimbursed=("units_reimbursed", "sum"),
    total_reimbursed=("total_amount_reimbursed", "sum"),
    medicaid_reimbursed=("medicaid_amount_reimbursed", "sum"),
)
upload_parquet(drug_explorer, "drug_explorer.parquet")
del drug_df

# ==========================================================
# 3. MH CLIENT (68.7M ROWS - STREAMING AGGREGATION)
# ==========================================================
print("\n[3/3] Streaming mh_client/mhcld_puf_20132023 (68.7M rows)...", flush=True)
mh_path = "mh_client/mhcld_puf_20132023"
dt_mh = open_delta(mh_path)
total_mh_rows = dt_mh.count()
total_mh_cols = len(pa.schema(dt_mh.schema().to_arrow()))

needed_cols = [
    "year", "region", "statefip", "sex", "age",
    "sphservice", "cmpservice", "opiservice", "rtcservice", "ijsservice",
    "smised", "sap",
    "depressflg", "anxietyflg", "bipolarflg", "schizoflg",
    "traustreflg", "adhdflg", "alcsubflg", "personflg", "otherdisflg",
]

scan_params = inspect.signature(dt_mh.scan).parameters
if "columns" in scan_params:
    reader = dt_mh.scan(columns=needed_cols)
else:
    reader = dt_mh.scan()

state_acc = None
demo_acc = None
mh_missing_counts = {c: 0 for c in needed_cols}
rows_seen = 0
last_print = 0

for raw_batch in reader:
    batch = pa.record_batch(raw_batch)
    df = batch.to_pandas()
    if len(df.columns) > len(needed_cols):
        df = df[needed_cols]

    rows_seen += len(df)
    for c in needed_cols:
        mh_missing_counts[c] += int((df[c].isna() | (df[c] == -9)).sum())

    # Prepare clean indicator flags (1 = Yes)
    work = pd.DataFrame({
        "year": df["year"].fillna(-9).astype("int32"),
        "region": df["region"].fillna(-9).astype("int32"),
        "statefip": df["statefip"].fillna(-9).astype("int32"),
        "sex": df["sex"].fillna(-9).astype("int32"),
        "age": df["age"].fillna(-9).astype("int32"),
        "clients": 1,
        "depress": (df["depressflg"] == 1).astype("int64"),
        "anxiety": (df["anxietyflg"] == 1).astype("int64"),
        "bipolar": (df["bipolarflg"] == 1).astype("int64"),
        "schizo": (df["schizoflg"] == 1).astype("int64"),
        "trauma": (df["traustreflg"] == 1).astype("int64"),
        "adhd": (df["adhdflg"] == 1).astype("int64"),
        "alcsub": (df["alcsubflg"] == 1).astype("int64"),
        "person": (df["personflg"] == 1).astype("int64"),
        "otherdis": (df["otherdisflg"] == 1).astype("int64"),
        "smi": (df["smised"] == 1).astype("int64"),
        "sed": (df["smised"] == 2).astype("int64"),
        "sap_yes": (df["sap"] == 1).astype("int64"),
        "svc_sph": (df["sphservice"] == 1).astype("int64"),
        "svc_cmp": (df["cmpservice"] == 1).astype("int64"),
        "svc_opi": (df["opiservice"] == 1).astype("int64"),
        "svc_rtc": (df["rtcservice"] == 1).astype("int64"),
        "svc_ijs": (df["ijsservice"] == 1).astype("int64"),
    })

    g_state = work.groupby(["year", "region", "statefip"]).sum(numeric_only=True).drop(columns=["sex", "age"])
    state_acc = g_state if state_acc is None else state_acc.add(g_state, fill_value=0)

    g_demo = work.groupby(["year", "sex", "age"]).sum(numeric_only=True).drop(columns=["region", "statefip"])
    demo_acc = g_demo if demo_acc is None else demo_acc.add(g_demo, fill_value=0)

    if rows_seen - last_print >= 3_000_000 or rows_seen >= total_mh_rows:
        pct = (rows_seen / total_mh_rows * 100) if total_mh_rows else 0
        print(f"  Processed {rows_seen:,} / {total_mh_rows:,} rows ({pct:.1f}%) - {time.time() - t0:.0f}s elapsed", flush=True)
        last_print = rows_seen

mh_state_df = state_acc.astype("int64").reset_index()
mh_demo_df = demo_acc.astype("int64").reset_index()
upload_parquet(mh_state_df, "mh_yearly_state.parquet")
upload_parquet(mh_demo_df, "mh_demographics.parquet")

dq_tables.append({
    "table_name": mh_path,
    "row_count": int(rows_seen),
    "column_count": int(total_mh_cols),
    "size_mb": get_size_mb(mh_path),
    "duplicate_rows": 0,
    "last_processed": "2013-2023 PUF",
})
for col, miss in mh_missing_counts.items():
    dq_columns.append({
        "table_name": mh_path,
        "column_name": col,
        "missing_count": int(miss),
        "missing_pct": round(miss / rows_seen * 100, 3) if rows_seen else 0.0,
    })

upload_parquet(pd.DataFrame(dq_tables), "dq_tables.parquet")
upload_parquet(pd.DataFrame(dq_columns), "dq_columns.parquet")

print(f"\nALL GOLD TABLES BUILT & UPLOADED IN {time.time() - t0:.1f} SECONDS!", flush=True)
