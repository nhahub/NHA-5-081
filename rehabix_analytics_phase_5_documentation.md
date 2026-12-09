# REHABIX Analytics: Phase 5 — AI Integration, Frontend Architecture & Cloud Deployment

**Author / Lead Contributor:** Phase 5 Engineering (MLOps, AI Integration, Interactive UI & Cloud Deployment)  
**Tech Stack:** Python, Streamlit, Plotly, Scikit-Learn, Joblib, Hugging Face Hub, Azure Blob Storage, PyArrow, SQLite, Google Gemini API, Posit Connect Cloud

---

## 1. Executive Summary

**REHABIX Analytics** is an end-to-end behavioral health and substance-use intelligence platform built on top of national healthcare datasets (including **SAMHSA MH-CLD** clinical intake records and **CMS Medicaid** utilization metrics). 

While earlier pipeline stages (Phases 1–4) ingested raw records into **Azure Data Lake Storage Gen2 (ADLS Gen2)** and transformed **69.2 million Silver-layer rows** into clean, pre-aggregated **Gold-layer Parquet** analytics tables, **Phase 5** operationalizes this data for clinical coordinators, researchers, and policymakers. Phase 5 encompasses:

1. **Cloud Data Lake Integration:** Streaming Gold-layer Parquet datasets directly from Azure Blob Storage into server memory using `azure-storage-blob` and `pyarrow`.
2. **Machine Learning Pipeline (MLOps):** Training a leak-free **Histogram-Based Gradient Boosted Decision Tree (`HistGradientBoostingClassifier`)** on **120,000 clinical intake records** to predict co-occurring **Substance Abuse Problems (`SAP`)**, serializing artifacts via `joblib`, and hosting them on **Hugging Face Hub**.
3. **Generative AI Clinical Decision Support:** Pairing quantitative ML risk scores with the **Google Gemini API (`google-genai`)** to translate statistical probabilities into actionable, plain-English clinical intake summaries.
4. **Interactive Multi-Tab UI & In-Memory SQL:** Designing a responsive **Streamlit** and **Plotly** dashboard complete with an embedded, read-only **in-memory SQLite** explorer and data governance auditing.
5. **Production Deployment:** Publishing the application to **Posit Connect Cloud** via CLI with pinned dependencies (`requirements.txt`) and encrypted environment variables.

---

## 2. System Architecture & Data Flow

```text
+-------------------------------------------------------------------------+
|                    AZURE DATA LAKE STORAGE GEN2                         |
|           Storage Account: dlmentalhealth2026fc (Gold Container)        |
|        [ Standalone .parquet Tables + Synapse CETAS Subfolders ]        |
+------------------------------------+------------------------------------+
                                     |
                                     | 1. Authenticated Stream (BlobServiceClient / adlfs)
                                     | 2. Binary Unpacking (PyArrow -> Pandas DataFrames)
                                     | 3. RAM Caching (@st.cache_data + Local Fallback)
                                     v
+-------------------------------------------------------------------------+
|                 STREAMLIT APPLICATION SERVER (app.py)                   |
|                      Hosted on Posit Connect Cloud                      |
|                                                                         |
|  +-----------------------+  +--------------------+  +----------------+  |
|  | Interactive Dashboards|  | In-Memory SQL      |  | Data Quality   |  |
|  | (Plotly Charts & KPIs)|  | (sqlite3 :memory:) |  | & HIPAA Audit  |  |
|  +-----------------------+  +--------------------+  +----------------+  |
|                                                                         |
|  +-------------------------------------------------------------------+  |
|  |            CARE & RISK SCREENING ENGINE (ml_utils.py)             |  |
|  |   Patient Intake Form -> Real-Time Inference (.predict_proba())   |  |
|  +-----------------+-----------------------------------+-------------+  |
+--------------------|-----------------------------------|----------------+
                     |                                   |
     Startup Pull    | (@st.cache_resource)              | REST API Prompt
   (hf_hub_download) |                                   | (google-genai)
                     v                                   v
+----------------------------------------+   +----------------------------+
|           HUGGING FACE HUB             |   |     GOOGLE GEMINI API      |
|  - rehabix_sap_model.joblib (Binary)   |   |  Plain-English Clinical    |
|  - rehabix_model_bundle.json (Schema)  |   |  Intake Brief Generation   |
+----------------------------------------+   +----------------------------+
```

---

## 3. Cloud Data Ingestion & Storage Optimization

Rather than querying 69.2 million raw Silver records live—which would introduce severe latency and compute costs—the Streamlit frontend connects exclusively to the **`gold` container** inside Azure Data Lake Storage Gen2 (`dlmentalhealth2026fc`).

### 3.1 Secure Azure Authentication
* **Credential Isolation:** Storage credentials (`AZURE_ACCOUNT_NAME` and `AZURE_ACCOUNT_KEY`) are never hardcoded in source files. Locally, they reside in `.streamlit/secrets.toml` (excluded via `.gitignore`); in production, they are injected via **Posit Connect Cloud Environment Variables**.
* **SDK Connection:** Python's `azure-storage-blob` (`BlobServiceClient`) and `adlfs` open an authenticated HTTPS connection directly to the `gold` container.

### 3.2 Parquet Streaming via PyArrow & Pandas
* **Why Parquet:** Unlike row-based plain-text CSVs, **Apache Parquet** uses columnar binary compression. It reduces cloud egress size, preserves strict column data types, and enables fast column projection.
* **Handling Synapse CETAS Partitioning:** In Azure Synapse pipelines, `CREATE EXTERNAL TABLE AS SELECT` (CETAS) operations frequently output a logical table as a folder containing multiple `.parquet` part-files alongside metadata logs. The custom loader scans for both standalone `.parquet` blobs and partitioned folder structures, streams binary payloads into `io.BytesIO` buffers, and decodes them into **Pandas DataFrames** using **PyArrow** (Apache Arrow's C++ engine) and `deltalake`.
* **Resilience & Caching:**
  * **`@st.cache_data`:** Caches loaded Pandas DataFrames in server RAM so user interactions (filtering, tab switching, sorting) execute instantaneously without re-downloading blobs from Azure.
  * **Azure-First Local Fallback:** If Azure containers are undergoing live maintenance or network disruption, the loader automatically falls back to local backup artifacts so the dashboard maintains 100% uptime.

---

## 4. Machine Learning Pipeline & MLOps (`train_ml.py` & `ml_utils.py`)

### 4.1 Clinical Problem Definition (`SAP` Target)
The predictive model estimates the probability (**0% to 100%**) that an incoming mental health patient has a co-occurring **Substance Abuse Problem (`SAP`)**—enabling clinical intake coordinators to prioritize dual-diagnosis screening and early intervention.
* **Dataset:** 120,000 clean clinical records derived from SAMHSA MH-CLD data.
* **Target Encoding:** Raw survey responses (`1` = Yes, `2` = No, `-9` = Missing) are filtered and mapped to a clean binary target (`1` = Co-occurring Substance Abuse Problem, `0` = None).

### 4.2 Strict Data Leakage Prevention
Two distinct forms of data leakage were identified and systematically eliminated:
1. **Feature / Target-Proxy Leakage:** The raw clinical dataset contains direct substance-use indicators such as `alcsubflg` (alcohol/substance flag) and substance-specific diagnosis columns. Including these during training would allow the classifier to "cheat" by reading existing confirmation flags unavailable during an initial screening. All target proxies were stripped, restricting `FEATURE_ORDER` strictly to intake-available variables:
   * **Demographics & Socioeconomics:** Age group, sex, education level, employment status, marital status, living arrangement, and geographic region.
   * **Clinical Mental Health Acuity:** Serious Mental Illness (`SMI`) / Serious Emotional Disturbance (`SED`) indicators, plus diagnostic flags for depression, anxiety, trauma/stressor disorders, bipolar disorder, schizophrenia, and ADHD.
2. **Preprocessing Leakage:** Continuous/skewed numerical distributions are normalized using **Yeo-Johnson Power Transformation (`PowerTransformer`)**. To prevent test-set distribution statistics from leaking into training, the dataset is split **first** using a **stratified 80/20 train-test split** (`train_test_split(..., stratify=y)`). The transformer runs `.fit_transform()` strictly on `X_train` and applies `.transform()` blindly to `X_test`.

### 4.3 Model Selection: `HistGradientBoostingClassifier`
We selected `scikit-learn`'s **Histogram-Based Gradient Boosted Decision Trees (`HistGradientBoostingClassifier`)**, inspired by LightGBM, for four engineering reasons:
1. **Sequential Error Correction (Gradient Boosting):** Builds an ensemble of shallow decision trees sequentially, where each tree minimizes the residual loss gradient of the preceding ensemble controlled by a conservative `learning_rate` to prevent overfitting.
2. **Histogram Binning (`Hist`):** Discretizes continuous features into at most **255 integer bins** prior to tree construction—reducing split-finding complexity from $O(N_{\text{samples}})$ to $O(255)$ and accelerating training on 120,000 rows by over an order of magnitude.
3. **Native Missing-Value Handling:** Allocates a dedicated categorical bin for missing survey values (`NaN`), learning optimal split routing automatically without artificial mean/median imputation distortion.
4. **Zero Extra Deployment Bloat:** Ships natively inside `scikit-learn`, eliminating C++ compiler issues or heavy third-party dependencies on Posit Connect Cloud.

### 4.4 Validation Metrics: ROC-AUC & PR-AUC
Because co-occurring substance abuse cases represent an imbalanced minority class relative to general intakes, overall accuracy can be misleading. Model performance was validated on held-out test records using two threshold-independent metrics:
* **ROC-AUC (Receiver Operating Characteristic – Area Under Curve):** Evaluates global ranking separation between True Positive Rate and False Positive Rate across all decision thresholds.
* **PR-AUC (Precision-Recall – Area Under Curve):** Focuses exclusively on the minority positive class (`SAP = 1`), measuring the trade-off between **Recall** (sensitivity in catching high-risk patients) and **Precision** (avoiding false alarms that cause clinician alert fatigue).

### 4.5 Binary Serialization (`joblib`) & Decoupled Hosting (Hugging Face Hub)
Training on 120,000 records is computationally heavy and unsuitable for execution inside a live web server, while storing large binary model artifacts inside Git bloats repository history. We separated **offline training** from **online inference**:
1. **Artifact Serialization:**
   * `rehabix_sap_model.joblib`: Created via `joblib.dump()`, which efficiently compresses `scikit-learn` decision tree structures and NumPy arrays into a portable binary file.
   * `rehabix_model_bundle.json`: Stores exact `FEATURE_ORDER`, category encoders, classification thresholds, and validation scores to guarantee schema parity between training and production UI inputs.
2. **Cloud Model Registry (`HfApi`):** Uploaded programmatically to **Hugging Face Hub** using `HfApi().create_repo()` and `upload_file()` authenticated via `HF_TOKEN`.
3. **Cached Startup Deserialization:** At server boot, `ml_utils.py` invokes `hf_hub_download()`, unpacks the binary into RAM via `joblib.load()`, and pins the singleton object across user sessions with **`@st.cache_resource`**, delivering sub-10ms `.predict_proba()` inference.

---

## 5. Generative AI Integration (Google Gemini API)

Raw numerical probabilities (e.g., *"Predicted SAP Risk: 74.2%"*) lack narrative context for non-technical intake staff. Inside the **Care & Risk Screening** module:
1. After `.predict_proba()` computes the patient's quantitative risk score and risk tier, Python constructs a structured clinical prompt combining the patient's intake profile with the model's risk probability.
2. Using the `google-genai` SDK authenticated via `GEMINI_API_KEY`, the app sends the prompt to **Google Gemini**.
3. Gemini returns a concise, plain-English **Clinical Intake Brief** highlighting key risk factors, recommended dual-diagnosis screening precautions, and suggested care coordination steps.

---

## 6. Frontend Application Architecture (`app.py`)

Built in Python with **Streamlit (`st`)** and **Plotly**, the interface organizes complex national behavioral health data into intuitive sidebar navigation (`st.sidebar`) and hierarchical tabs (`st.tabs`):

| Module / Tab | Key Capabilities & Technical Implementation |
| :--- | :--- |
| **1. Overview** | High-level executive KPI cards (`st.metric`) displaying national episode totals, prevalence benchmarks, and interactive Plotly summary distributions. |
| **2. Mental Health & Substance-Use Insights** | Multi-dimensional interactive **Plotly** visualizations exploring demographic correlations (age, employment, living status) and co-occurring diagnostic trends with dynamic sidebar filtering. |
| **3. Treatment Accessibility** | Regional and state-level visual analytics tracking **CMS Medicaid** utilization, prescription access, and geographic care gaps. |
| **4. Care & Risk Screening** | Interactive clinical intake form (`st.form`, `st.selectbox`, `st.slider`) connected to the cached **Hugging Face GBDT model** for real-time `SAP` risk scoring + **Google Gemini** plain-English care summaries. |
| **5. Resource Explorer (In-Memory SQLite)** | Instantiates a serverless RAM database (`sqlite3.connect(":memory:")`), registers cached Gold DataFrames via `df.to_sql()`, and enforces read-only query validation (`SELECT`-only guardrails) so analysts can execute live SQL queries in the browser with zero external database cost or data-mutation risk. |
| **6. Data Quality & Governance** | Audits Silver-layer table integrity—reporting row counts, memory footprint, duplicate checks, column-level missing survey codes (`-9`), and **HIPAA privacy-suppressed** CMS Medicaid cells so analysts interpret aggregates responsibly. |

---

## 7. Production Deployment & Security (`Posit Connect Cloud`)

The application is deployed publicly on **Posit Connect Cloud** following production security and reproducibility practices:

* **Dependency Pinning (`requirements.txt`):** Explicitly locks versions for `streamlit`, `plotly`, `pandas`, `pyarrow`, `azure-storage-blob`, `adlfs`, `deltalake`, `scikit-learn`, `joblib`, `huggingface-hub`, and `google-genai` to guarantee identical runtime behavior between local development and cloud containers.
* **CLI Deployment:** Published directly from the repository workflow via Posit deployment tooling targeting `app.py` as the entrypoint.
* **Zero-Secret Source Code (Encrypted Environment Variables):** All credentials are isolated inside Posit Connect Cloud's encrypted environment store and read dynamically at runtime via `os.getenv()` / `st.secrets`:
  * `AZURE_ACCOUNT_NAME` & `AZURE_ACCOUNT_KEY` — Read-only access to ADLS Gen2 Gold Parquet blobs.
  * `HF_REPO_ID` & `HF_TOKEN` — Authenticated pull access for `.joblib` and `.json` model artifacts.
  * `GEMINI_API_KEY` — Authenticated access to Google Gemini for clinical summary generation.

---

## 8. Repository File Structure (Phase 5 Scope)

```text
rehabix-analytics/
├── app.py                        # Main Streamlit UI, Azure Parquet loader, SQLite engine & Plotly tabs
├── ml_utils.py                   # Hugging Face downloader (@st.cache_resource), joblib loader & inference helper
├── train_ml.py                   # Offline GBDT training, leakage filtering, Yeo-Johnson scaling & HfApi upload
├── requirements.txt              # Pinned Python package dependencies for Posit Connect Cloud
├── .streamlit/
│   └── secrets.toml              # Local-only credentials (excluded via .gitignore)
└── README.md                     # Project overview and setup instructions
```

---

## 9. Technical Design Justifications (Quick Reference)

* **Why Gold Parquet + PyArrow instead of live SQL queries on 69M rows?** Columnar Parquet summaries decode into RAM in milliseconds via PyArrow and `@st.cache_data`, eliminating cloud warehouse compute fees and UI lag.
* **Why `HistGradientBoostingClassifier` over Logistic Regression or Deep Learning?** Captures complex non-linear interactions across tabular clinical features, handles missing survey values natively, trains rapidly via 255-bin histograms, and outperforms neural networks on structured tabular data without requiring GPUs.
* **Why Hugging Face Hub + `joblib` instead of storing models in GitHub?** Decouples binary ML artifacts from application source code, keeps Git lightweight, and allows retraining/updating models independently of UI redeployments.
* **Why In-Memory SQLite (`:memory:`) instead of PostgreSQL/Azure SQL?** Zero infrastructure cost, zero network latency on cached Gold DataFrames, seamless Posit deployment without ODBC drivers, and complete immutability protecting underlying Azure storage.