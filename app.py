import html
import io
import sqlite3
import pandas as pd
import plotly.express as px
import streamlit as st
from azure.storage.blob import BlobServiceClient

from utils import (
    AGE_MAP,
    DISORDER_COLS,
    SERVICE_COLS,
    US_50_DC,
    enrich_mh_demo,
    enrich_mh_state,
)

st.set_page_config(
    page_title="REHABIX | Behavioral Health & Medicaid Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

fragment = getattr(st, "fragment", lambda f: f)

PAGES = [
    "Overview",
    "Population Insights",
    "Treatment & Utilization",
    "Formulary & SQL Workbench",
    "Data Governance",
]

if "active_view" not in st.session_state:
    st.session_state["active_view"] = "Overview"


def navigate_to(target: str):
    st.session_state["active_view"] = target


PASTELS = [
    "#8FB8ED",  # pastel blue
    "#95D5B2",  # pastel mint
    "#C3B1E1",  # pastel lavender
    "#F6BD92",  # pastel peach
    "#F4A6B8",  # pastel rose
    "#9AD1D4",  # pastel aqua
    "#D6CDEA",  # soft lilac
    "#B8C4D0",  # soft slate
    "#C7DFB8",  # pastel sage
]

MAP_PASTEL_BLUE = [[0.0, "#F5F9FF"], [0.5, "#BDD5F4"], [1.0, "#6E9ECF"]]
MAP_PASTEL_MINT = [[0.0, "#F4FBF7"], [0.5, "#B7E4C7"], [1.0, "#64A983"]]

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        color: #0F172A;
    }
    .stApp {
        background-color: #FFFFFF;
    }
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(4px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Hero & Workspace Headers */
    .hero-wrap {
        padding: 0.25rem 0 1.35rem 0;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 1.5rem;
        animation: fadeIn 0.22s ease-out;
    }
    .eyebrow {
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.025em;
        line-height: 1.15;
        margin: 0 0 0.45rem 0;
    }
    .hero-desc {
        font-size: 0.98rem;
        color: #475569;
        max-width: 760px;
        line-height: 1.55;
        margin: 0;
    }

    .page-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0 0 0.2rem 0;
    }
    .page-sub {
        font-size: 0.92rem;
        color: #64748B;
        margin-bottom: 1.2rem;
    }
    .section-heading {
        font-size: 1.05rem;
        font-weight: 600;
        color: #0F172A;
        margin: 1.5rem 0 0.75rem 0;
    }

    /* Uniform single-color semi-glass blocks (no colored border accents) */
    .glass-panel {
        background: rgba(244, 247, 251, 0.72);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(226, 232, 240, 0.95);
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
        animation: fadeIn 0.2s ease-out;
    }
    .glass-card {
        background: rgba(244, 247, 251, 0.72);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(226, 232, 240, 0.95);
        border-radius: 12px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 0.6rem;
        min-height: 132px;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
        animation: fadeIn 0.22s ease-out;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
    }
    .card-tag {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
    .card-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.35rem;
    }
    .card-body {
        font-size: 0.88rem;
        line-height: 1.5;
        color: #475569;
        margin: 0;
    }

    .glass-metric {
        background: rgba(244, 247, 251, 0.72);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(226, 232, 240, 0.95);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
        animation: fadeIn 0.2s ease-out;
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 500;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
    .metric-val {
        font-size: 1.48rem;
        font-weight: 700;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.77rem;
        color: #64748B;
        margin-top: 0.32rem;
    }

    .summary-strip {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        font-size: 0.86rem;
        color: #475569;
    }
    .summary-strong {
        font-weight: 600;
        color: #0F172A;
    }

    /* Clean tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: rgba(244, 247, 251, 0.72);
        padding: 0.3rem;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        margin-top: 0.9rem;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.3rem;
        border-radius: 8px;
        padding: 0 1rem;
        font-size: 0.85rem;
        font-weight: 500;
        color: #475569;
        border: none;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        font-weight: 600;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 9px;
        border: 1px solid #CBD5E1;
        background-color: #FFFFFF;
        color: #0F172A;
        font-size: 0.84rem;
        font-weight: 600;
        padding: 0.42rem 0.95rem;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: #F8FAFC;
        border-color: #94A3B8;
        color: #0F172A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_CONFIG = {"displayModeBar": False}


def metric_window(label: str, value: str, helper: str):
    st.markdown(
        f"""
        <div class="glass-metric">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-val">{html.escape(value)}</div>
            <div class="metric-sub">{html.escape(helper)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def summary_bar(left_label: str, left_val: str, right_text: str):
    st.markdown(
        f"""
        <div class="glass-panel">
            <div class="summary-strip">
                <div><span class="summary-strong">{html.escape(left_label)}:</span> {html.escape(left_val)}</div>
                <div>{html.escape(right_text)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def workspace_card(tag: str, title: str, desc: str):
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="card-tag">{html.escape(tag)}</div>
            <div class="card-title">{html.escape(title)}</div>
            <p class="card-body">{html.escape(desc)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def clean_chart(fig, height: int = 410):
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#334155", size=12),
        title=dict(font=dict(size=15, color="#0F172A"), x=0, xanchor="left"),
        margin=dict(l=10, r=10, t=46, b=16),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#0F172A", size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0")
    return fig


def clean_map(fig, height: int = 420):
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        geo=dict(bgcolor="#FFFFFF", lakecolor="#FFFFFF", landcolor="#F8FAFC"),
        font=dict(color="#334155", size=12),
        title=dict(font=dict(size=15, color="#0F172A"), x=0, xanchor="left"),
        margin=dict(l=0, r=0, t=46, b=0),
        coloraxis_colorbar=dict(thickness=10, len=0.6),
    )
    return fig


@st.cache_data(ttl=3600, show_spinner="Syncing Azure Gold layer...")
def load_gold_data():
    account_name = st.secrets["azure"]["account_name"]
    account_key = st.secrets["azure"]["account_key"]
    service = BlobServiceClient(
        account_url=f"https://{account_name}.blob.core.windows.net",
        credential=account_key,
    )
    gold = service.get_container_client("gold")

    def read_pq(blob_name: str) -> pd.DataFrame:
        raw = gold.download_blob(blob_name).readall()
        return pd.read_parquet(io.BytesIO(raw))

    de = read_pq("drug_explorer.parquet").sort_values("prescriptions", ascending=False).reset_index(drop=True)
    de["_search"] = de["product_name"].astype(str).str.upper()

    return {
        "mh_state": enrich_mh_state(read_pq("mh_yearly_state.parquet")),
        "mh_demo": enrich_mh_demo(read_pq("mh_demographics.parquet")),
        "drug_state": read_pq("drug_state_quarter.parquet"),
        "drug_explorer": de,
        "healthcare": read_pq("healthcare_patients.parquet"),
        "dq_tables": read_pq("dq_tables.parquet"),
        "dq_columns": read_pq("dq_columns.parquet"),
    }


@st.cache_resource(show_spinner=False)
def get_cached_sqlite():
    d = load_gold_data()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    d["mh_state"].to_sql("mh_yearly_state", conn, index=False, if_exists="replace")
    d["mh_demo"].to_sql("mh_demographics", conn, index=False, if_exists="replace")
    d["drug_state"].to_sql("drug_state_quarter", conn, index=False, if_exists="replace")
    d["drug_explorer"].drop(columns=["_search"]).to_sql("drug_explorer", conn, index=False, if_exists="replace")
    d["healthcare"].to_sql("healthcare_patients", conn, index=False, if_exists="replace")
    conn.execute("PRAGMA query_only = ON;")
    return conn


try:
    data = load_gold_data()
except Exception as exc:
    st.error(f"Unable to connect to Azure Data Lake Storage: {exc}")
    st.stop()

mh_state = data["mh_state"]
mh_demo = data["mh_demo"]
drug_state = data["drug_state"]
drug_explorer = data["drug_explorer"]
hc_df = data["healthcare"]
dq_tables = data["dq_tables"]
dq_columns = data["dq_columns"]

valid_years = sorted([int(y) for y in mh_state["year"].unique() if int(y) > 0])
min_yr, max_yr = (valid_years[0], valid_years[-1]) if valid_years else (2013, 2023)

# =====================================================================
# SIDEBAR NAVIGATION
# =====================================================================
st.sidebar.markdown("### REHABIX")
st.sidebar.caption("Behavioral Health & Medicaid Analytics")

section = st.sidebar.radio("Workspace", PAGES, key="active_view")
st.sidebar.divider()

# =====================================================================
# LANDING PAGE: OVERVIEW (DEFAULT FIRST VIEW)
# =====================================================================
if section == "Overview":
    st.sidebar.caption("Platform Summary")
    st.sidebar.markdown(
        "Storage: `dlmentalhealth2026fc`\n\n"
        "Architecture: `Bronze -> Silver -> Gold`\n\n"
        "Coverage: `2013-2025 U.S. Public Health`"
    )

    st.markdown(
        """
        <div class="hero-wrap">
            <div class="eyebrow">Healthcare Data Platform &bull; Azure Lakehouse</div>
            <h1 class="hero-title">REHABIX Analytics</h1>
            <p class="hero-desc">
                Unified behavioral health intelligence across 68.7M SAMHSA clinical episodes,
                2025 CMS Medicaid drug utilization claims, and multi-condition patient cohorts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_episodes = int(mh_state["clients"].sum())
    all_rx = int(drug_state["prescriptions"].sum())
    all_spend = float(drug_state["total_reimbursed"].sum())
    states_covered = int(mh_state[mh_state["state_code"] != "OTHER"]["state_code"].nunique())

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_window("MH-CLD Client Episodes", f"{all_episodes:,}", f"SAMHSA {min_yr}-{max_yr} surveillance")
    with m2:
        metric_window("2025 Medicaid Claims", f"{all_rx:,}", "Dispensed SDUD prescriptions")
    with m3:
        metric_window("Medicaid Rx Volume", f"${all_spend / 1e9:.2f}B", "2025 FFSU & Managed Care spend")
    with m4:
        metric_window("Jurisdictions Tracked", f"{states_covered}", "U.S. states, DC & territories")

    st.markdown('<div class="section-heading">Analytics Workspaces</div>', unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        workspace_card(
            "Epidemiology & Cohorts",
            "Population Insights",
            "Longitudinal disorder trajectories (2013-2023), state-normalized prevalence maps, "
            "age-sex stratification, and clinical patient comorbidity.",
        )
        st.button("Open Population Insights ->", on_click=navigate_to, args=("Population Insights",))

    with r1c2:
        workspace_card(
            "Care Delivery & Claims",
            "Treatment & Utilization",
            "Outpatient community vs. inpatient psychiatric capacity paired with 2025 state Medicaid "
            "prescription volume and FFSU/MCOU reimbursement splits.",
        )
        st.button("Open Treatment & Utilization ->", on_click=navigate_to, args=("Treatment & Utilization",))

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        workspace_card(
            "Self-Service BI",
            "Formulary & SQL Workbench",
            "Indexed lookup across 475K+ state Medicaid drug records with CSV export and an "
            "in-memory read-only SQL console over curated Gold tables.",
        )
        st.button("Open Formulary & SQL Workbench ->", on_click=navigate_to, args=("Formulary & SQL Workbench",))

    with r2c2:
        workspace_card(
            "Pipeline Reliability",
            "Data Governance",
            "Automated Silver Delta Lake schema inventory, column-level missingness profiling, "
            "composite key uniqueness checks, and CMS privacy suppression audits.",
        )
        st.button("Open Data Governance ->", on_click=navigate_to, args=("Data Governance",))

    st.markdown('<div class="section-heading">Lakehouse Pipeline Summary</div>', unsafe_allow_html=True)
    summary_bar(
        "Medallion Flow",
        "Azure Storage (Bronze) -> Databricks Delta Lake (Silver, 69.2M rows) -> Aggregated Parquet (Gold)",
        "Low-latency BI serving with automated GitHub Actions CI checks",
    )

# =====================================================================
# WORKSPACE 1: POPULATION INSIGHTS
# =====================================================================
elif section == "Population Insights":
    st.sidebar.caption("Filters")
    yr_range = st.sidebar.slider("Reporting Window", min_yr, max_yr, (min_yr, max_yr))
    regions = sorted([r for r in mh_state["region_name"].unique() if r != "Unknown"])
    sel_regions = st.sidebar.multiselect("Census Regions", regions, default=regions)
    sel_disorder = st.sidebar.selectbox(
        "Primary Indicator",
        options=list(DISORDER_COLS.keys()),
        format_func=lambda k: DISORDER_COLS[k],
    )

    st.markdown('<h1 class="page-title">Population Insights</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Diagnostic prevalence, geographic distribution, and demographic stratification (SAMHSA MH-CLD & Clinical Cohort).</div>',
        unsafe_allow_html=True,
    )

    f_mh = mh_state[
        (mh_state["year"] >= yr_range[0])
        & (mh_state["year"] <= yr_range[1])
        & (mh_state["region_name"].isin(sel_regions if sel_regions else regions))
    ]

    if f_mh.empty:
        st.info("Select at least one Census region in the sidebar.")
    else:
        total_clients = int(f_mh["clients"].sum())
        total_sap = int(f_mh["sap_yes"].sum())
        total_smi = int(f_mh["smi"].sum())
        focus_cases = int(f_mh[sel_disorder].sum())

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_window("Client Episodes", f"{total_clients:,}", f"Window: {yr_range[0]}-{yr_range[1]}")
        with c2:
            pct_sap = (total_sap / total_clients * 100) if total_clients else 0
            metric_window("Substance-Use Flagged", f"{total_sap:,}", f"{pct_sap:.1f}% co-occurring share")
        with c3:
            pct_smi = (total_smi / total_clients * 100) if total_clients else 0
            metric_window("Serious Mental Illness", f"{total_smi:,}", f"{pct_smi:.1f}% of episodes")
        with c4:
            pct_foc = (focus_cases / total_clients * 100) if total_clients else 0
            metric_window(DISORDER_COLS[sel_disorder], f"{focus_cases:,}", f"{pct_foc:.1f}% prevalence rate")

        t1, t2, t3, t4 = st.tabs(
            ["Longitudinal Trends", "Geographic Prevalence", "Age & Sex Stratification", "Cohort Comorbidity"]
        )

        with t1:
            yearly = f_mh.groupby("year", as_index=False)[list(DISORDER_COLS.keys())].sum()
            peak_row = yearly.sort_values(sel_disorder, ascending=False).iloc[0]
            summary_bar(
                f"Peak {DISORDER_COLS[sel_disorder]} Volume",
                f"{int(peak_row[sel_disorder]):,} episodes in {int(peak_row['year'])}",
                "Source: SAMHSA MH-CLD Silver/Gold Pipeline",
            )
            yearly_melt = yearly.melt(id_vars="year", var_name="Condition", value_name="Episodes")
            yearly_melt["Condition"] = yearly_melt["Condition"].map(DISORDER_COLS)
            fig_trend = px.line(
                yearly_melt,
                x="year",
                y="Episodes",
                color="Condition",
                markers=True,
                color_discrete_sequence=PASTELS,
                title="Annual Diagnostic Volume Across Reporting Facilities",
            )
            fig_trend.update_traces(line=dict(width=2.3))
            st.plotly_chart(clean_chart(fig_trend), width="stretch", config=PLOTLY_CONFIG)

        with t2:
            valid_postal = set(US_50_DC.values())
            st_agg = f_mh[f_mh["state_code"].isin(valid_postal)].groupby("state_code", as_index=False).agg(
                clients=("clients", "sum"),
                cases=(sel_disorder, "sum"),
            )
            st_agg["share_pct"] = (st_agg["cases"] / st_agg["clients"] * 100).round(2)
            top_st = st_agg.sort_values("share_pct", ascending=False).iloc[0] if not st_agg.empty else None
            lead_txt = f"{top_st['state_code']} ({top_st['share_pct']:.1f}%)" if top_st is not None else "N/A"
            summary_bar(
                "Highest State Share",
                lead_txt,
                "Normalized per 100 state episodes for cross-jurisdiction comparability",
            )
            fig_map = px.choropleth(
                st_agg,
                locations="state_code",
                locationmode="USA-states",
                color="share_pct",
                scope="usa",
                color_continuous_scale=MAP_PASTEL_BLUE,
                hover_data={"clients": ":,", "cases": ":,"},
                labels={"share_pct": "Prevalence (%)"},
                title=f"{DISORDER_COLS[sel_disorder]} Prevalence (%) by State",
            )
            st.plotly_chart(clean_map(fig_map), width="stretch", config=PLOTLY_CONFIG)

        with t3:
            f_demo = mh_demo[
                (mh_demo["year"] >= yr_range[0])
                & (mh_demo["year"] <= yr_range[1])
                & (mh_demo["age"] > 0)
                & (mh_demo["sex"].isin([1, 2]))
            ]
            age_order = [AGE_MAP[k] for k in sorted(k for k in AGE_MAP if k > 0)]
            demo_grp = f_demo.groupby(["age_group", "sex_label"], as_index=False)[sel_disorder].sum()
            top_age = (
                demo_grp.groupby("age_group", as_index=False)[sel_disorder]
                .sum()
                .sort_values(sel_disorder, ascending=False)
            )
            lead_age = f"Ages {top_age.iloc[0]['age_group']}" if not top_age.empty else "N/A"
            summary_bar(
                "Primary Age Concentration",
                lead_age,
                f"Filtered window: {yr_range[0]}-{yr_range[1]} (excludes unreported age/sex codes)",
            )
            fig_demo = px.bar(
                demo_grp,
                x="age_group",
                y=sel_disorder,
                color="sex_label",
                barmode="group",
                color_discrete_sequence=["#8FB8ED", "#F6BD92"],
                category_orders={"age_group": age_order},
                labels={"age_group": "Age Group", sel_disorder: "Episodes", "sex_label": "Sex"},
                title=f"{DISORDER_COLS[sel_disorder]} Distribution by Age & Sex",
            )
            st.plotly_chart(clean_chart(fig_demo), width="stretch", config=PLOTLY_CONFIG)

        with t4:
            multi_cnt = int(((hc_df["depression"] + hc_df["schizophrenia"] + hc_df["alcohol_drug"]) >= 2).sum())
            summary_bar(
                "Multi-Condition Rate",
                f"{multi_cnt:,} of {len(hc_df):,} patients ({multi_cnt / len(hc_df) * 100:.1f}%)",
                "Combined clinical train/test cohort from Silver healthcare tables",
            )
            hc_summary = pd.DataFrame({
                "Indicator": ["Depression", "Schizophrenia", "Alcohol / Drug Use", "2+ Co-occurring"],
                "Patients": [
                    int((hc_df["depression"] == 1).sum()),
                    int((hc_df["schizophrenia"] == 1).sum()),
                    int((hc_df["alcohol_drug"] == 1).sum()),
                    multi_cnt,
                ],
            })
            fig_hc = px.bar(
                hc_summary,
                x="Indicator",
                y="Patients",
                text_auto=True,
                color="Indicator",
                color_discrete_sequence=PASTELS,
                title=f"Clinical Cohort Diagnostic Overlap (n = {len(hc_df):,})",
            )
            fig_hc.update_layout(showlegend=False)
            st.plotly_chart(clean_chart(fig_hc, 380), width="stretch", config=PLOTLY_CONFIG)

# =====================================================================
# WORKSPACE 2: TREATMENT & UTILIZATION
# =====================================================================
elif section == "Treatment & Utilization":
    st.sidebar.caption("Filters")
    svc_yr = st.sidebar.slider("Facility Window", min_yr, max_yr, (max(min_yr, 2019), max_yr))
    util_types = sorted(drug_state["utilization_type"].unique())
    sel_util = st.sidebar.multiselect("Medicaid Program", util_types, default=util_types)
    quarters = sorted([int(q) for q in drug_state["quarter"].unique()])
    sel_q = st.sidebar.multiselect("2025 Quarters", quarters, default=quarters)

    st.markdown('<h1 class="page-title">Treatment & Utilization</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Psychiatric care delivery settings paired with 2025 CMS Medicaid prescription volume and reimbursement.</div>',
        unsafe_allow_html=True,
    )

    f_svc = mh_state[(mh_state["year"] >= svc_yr[0]) & (mh_state["year"] <= svc_yr[1])]
    f_drug = drug_state[
        drug_state["utilization_type"].isin(sel_util if sel_util else util_types)
        & drug_state["quarter"].isin(sel_q if sel_q else quarters)
    ]

    cmp_total = int(f_svc["svc_cmp"].sum())
    inp_total = int((f_svc["svc_sph"] + f_svc["svc_opi"] + f_svc["svc_rtc"]).sum())
    rx_total = int(f_drug["prescriptions"].sum())
    reimb_total = float(f_drug["total_reimbursed"].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_window("Community MH Programs", f"{cmp_total:,}", "Outpatient episodes served")
    with c2:
        metric_window("Inpatient & Residential", f"{inp_total:,}", "Hospital & RTC admissions")
    with c3:
        metric_window("2025 Medicaid Claims", f"{rx_total:,}", "Dispensed prescriptions")
    with c4:
        metric_window("Total Reimbursed", f"${reimb_total:,.0f}", "Medicaid + non-Medicaid amount")

    at1, at2, at3 = st.tabs(["Care Setting Capacity", "State Prescription Volume", "Program Channel Mix"])

    with at1:
        svc_totals = pd.DataFrame([
            {"Setting": label, "Clients": int(f_svc[col].sum())}
            for col, label in SERVICE_COLS.items()
        ]).sort_values("Clients", ascending=True)
        all_svc = int(svc_totals["Clients"].sum())
        cmp_share = (cmp_total / all_svc * 100) if all_svc else 0
        summary_bar(
            "Outpatient Share",
            f"{cmp_share:.1f}% delivered via Community MH Programs",
            f"Observation window: {svc_yr[0]}-{svc_yr[1]}",
        )
        fig_svc = px.bar(
            svc_totals,
            x="Clients",
            y="Setting",
            orientation="h",
            text_auto=",.0f",
            color_discrete_sequence=["#8FB8ED"],
            title=f"Client Volume by Psychiatric Facility Type ({svc_yr[0]}-{svc_yr[1]})",
        )
        st.plotly_chart(clean_chart(fig_svc, 380), width="stretch", config=PLOTLY_CONFIG)

    with at2:
        valid_postal = set(US_50_DC.values())
        drug_map = f_drug[f_drug["state"].isin(valid_postal)].groupby("state", as_index=False).agg(
            prescriptions=("prescriptions", "sum"),
            total_reimbursed=("total_reimbursed", "sum"),
            unique_products=("unique_products", "max"),
        )
        lead_rx = drug_map.sort_values("prescriptions", ascending=False).iloc[0] if not drug_map.empty else None
        lead_rx_txt = f"{lead_rx['state']} ({int(lead_rx['prescriptions']):,} Rx)" if lead_rx is not None else "N/A"
        summary_bar(
            "Top Prescribing State",
            lead_rx_txt,
            "Source: CMS State Drug Utilization Data (SDUD 2025)",
        )
        fig_dmap = px.choropleth(
            drug_map,
            locations="state",
            locationmode="USA-states",
            color="prescriptions",
            scope="usa",
            color_continuous_scale=MAP_PASTEL_MINT,
            hover_data={"total_reimbursed": ":$,.0f", "unique_products": True},
            title="2025 Medicaid Prescription Volume by State",
        )
        st.plotly_chart(clean_map(fig_dmap), width="stretch", config=PLOTLY_CONFIG)

    with at3:
        q_trend = f_drug.groupby(["quarter", "utilization_type"], as_index=False).agg(
            prescriptions=("prescriptions", "sum"),
            total_reimbursed=("total_reimbursed", "sum"),
        )
        q_trend["Quarter"] = "Q" + q_trend["quarter"].astype(str) + " 2025"
        avg_cost = (reimb_total / rx_total) if rx_total else 0.0
        summary_bar(
            "Mean Reimbursement per Claim",
            f"${avg_cost:,.2f}",
            "FFSU: Fee-for-Service | MCOU: Managed Care Organization",
        )
        fig_q = px.bar(
            q_trend,
            x="Quarter",
            y="prescriptions",
            color="utilization_type",
            barmode="group",
            color_discrete_sequence=["#8FB8ED", "#95D5B2"],
            labels={"prescriptions": "Prescriptions", "utilization_type": "Channel"},
            title="Quarterly Prescription Volume by Medicaid Delivery Channel",
        )
        st.plotly_chart(clean_chart(fig_q, 370), width="stretch", config=PLOTLY_CONFIG)

# =====================================================================
# WORKSPACE 3: FORMULARY & SQL WORKBENCH
# =====================================================================
elif section == "Formulary & SQL Workbench":
    st.sidebar.caption("Workbench Mode")
    st.sidebar.markdown("Pre-indexed formulary lookup and cached in-memory SQLite engine.")

    st.markdown('<h1 class="page-title">Formulary & SQL Workbench</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Query 2025 state Medicaid product records, export filtered CSV extracts, or execute custom SQL against Gold tables.</div>',
        unsafe_allow_html=True,
    )

    lt1, lt2 = st.tabs(["Formulary Explorer", "SQL Query Console"])

    with lt1:
        @fragment
        def render_formulary():
            f1, f2, f3 = st.columns([2, 1, 1])
            term = f1.text_input("Product / Generic Filter", placeholder="Search product (e.g. FLUOXETINE, SERTRALINE)")
            states_list = ["All States"] + sorted([s for s in drug_explorer["state"].unique() if s != "Unknown"])
            st_choice = f2.selectbox("Jurisdiction", states_list)
            q_choice = f3.selectbox("Quarter (2025)", ["All Quarters", 1, 2, 3, 4])

            mask = pd.Series(True, index=drug_explorer.index)
            if term.strip():
                mask &= drug_explorer["_search"].str.contains(term.strip().upper(), regex=False, na=False)
            if st_choice != "All States":
                mask &= drug_explorer["state"] == st_choice
            if q_choice != "All Quarters":
                mask &= drug_explorer["quarter"] == int(q_choice)

            sub = drug_explorer.loc[mask].drop(columns=["_search"])
            summary_bar(
                "Matched Formulary Groups",
                f"{len(sub):,} records ({int(sub['prescriptions'].sum()):,} total prescriptions)",
                "Preview capped at top 200 rows by volume for UI responsiveness",
            )

            top10 = (
                sub.groupby("product_name", as_index=False)["prescriptions"]
                .sum()
                .sort_values("prescriptions", ascending=False)
                .head(10)
            )
            if not top10.empty:
                fig_top = px.bar(
                    top10.sort_values("prescriptions", ascending=True),
                    x="prescriptions",
                    y="product_name",
                    orientation="h",
                    color_discrete_sequence=["#C3B1E1"],
                    labels={"product_name": "", "prescriptions": "Prescriptions"},
                    title="Top 10 Products by Dispensed Claims",
                )
                st.plotly_chart(clean_chart(fig_top, 320), width="stretch", config=PLOTLY_CONFIG)

            st.dataframe(sub.head(200), width="stretch")
            st.download_button(
                "Export Filtered Extract (CSV)",
                data=sub.head(2000).to_csv(index=False).encode("utf-8"),
                file_name="rehabix_formulary_extract.csv",
                mime="text/csv",
            )

        render_formulary()

    with lt2:
        @fragment
        def render_sql_console():
            summary_bar(
                "Registered Gold Tables",
                "mh_yearly_state, mh_demographics, drug_state_quarter, drug_explorer, healthcare_patients",
                "Read-only SQLite engine (SELECT / CTE queries)",
            )
            presets = {
                "Top 10 states by 2025 Medicaid Rx & spend": (
                    "SELECT state, SUM(prescriptions) AS total_prescriptions,\n"
                    "       ROUND(SUM(total_reimbursed), 2) AS total_usd\n"
                    "FROM drug_state_quarter\n"
                    "WHERE state != 'XX'\n"
                    "GROUP BY state\n"
                    "ORDER BY total_prescriptions DESC\n"
                    "LIMIT 10;"
                ),
                "Annual depression vs. anxiety trajectory (2013-2023)": (
                    "SELECT year, SUM(clients) AS total_episodes,\n"
                    "       SUM(depress) AS depression_cases,\n"
                    "       SUM(anxiety) AS anxiety_cases\n"
                    "FROM mh_yearly_state\n"
                    "WHERE year > 0\n"
                    "GROUP BY year\n"
                    "ORDER BY year;"
                ),
                "Clinical patient cohort comorbidity breakdown": (
                    "SELECT split, COUNT(*) AS patients,\n"
                    "       SUM(depression) AS depression,\n"
                    "       SUM(schizophrenia) AS schizophrenia,\n"
                    "       SUM(alcohol_drug) AS alcohol_or_drug\n"
                    "FROM healthcare_patients\n"
                    "GROUP BY split;"
                ),
            }
            chosen = st.selectbox("Query Template", list(presets.keys()))
            query_text = st.text_area("SQL Statement", value=presets[chosen], height=135)

            if st.button("Execute SQL"):
                cleaned = query_text.strip().lstrip("(").upper()
                if not (cleaned.startswith("SELECT") or cleaned.startswith("WITH")):
                    st.error("Only read-only SELECT or WITH statements are permitted.")
                else:
                    try:
                        conn = get_cached_sqlite()
                        res = pd.read_sql_query(query_text, conn)
                        st.dataframe(res.head(500), width="stretch")
                    except Exception as err:
                        st.error(f"SQL Execution Error: {err}")

        render_sql_console()

# =====================================================================
# WORKSPACE 4: DATA GOVERNANCE
# =====================================================================
elif section == "Data Governance":
    st.sidebar.caption("Audit Scope")
    sel_tbl = st.sidebar.selectbox("Silver Delta Table", dq_columns["table_name"].unique())

    st.markdown('<h1 class="page-title">Data Governance</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Schema inventory, completeness profiling, key uniqueness, and CMS/HIPAA suppression telemetry across Silver tables.</div>',
        unsafe_allow_html=True,
    )

    total_rows = int(dq_tables["row_count"].sum())
    total_mb = float(dq_tables["size_mb"].sum())
    total_dups = int(dq_tables["duplicate_rows"].sum())
    supp_pct = (
        drug_state["suppressed_records"].sum() / drug_state["records"].sum() * 100
        if drug_state["records"].sum()
        else 0.0
    )

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        metric_window("Silver Layer Volume", f"{total_rows:,}", "4 validated Delta Lake tables")
    with d2:
        metric_window("Storage Footprint", f"{total_mb:,.2f} MB", "ADLS Gen2 Delta Parquet")
    with d3:
        metric_window("Duplicate Keys", f"{total_dups:,}", "Composite primary-key check")
    with d4:
        metric_window("CMS Suppressed Cells", f"{supp_pct:.1f}%", "Low-volume HIPAA masking rate")

    dt1, dt2 = st.tabs(["Column Completeness", "Silver Table Registry"])

    with dt1:
        tbl_cols = dq_columns[dq_columns["table_name"] == sel_tbl].sort_values("missing_pct", ascending=False)
        complete_cols = int((tbl_cols["missing_pct"] == 0).sum())
        summary_bar(
            "Completeness Audit",
            f"{complete_cols} of {len(tbl_cols)} columns at 100% completeness in {sel_tbl}",
            "Includes NULLs and SAMHSA '-9' unreported attribute codes",
        )
        fig_dq = px.bar(
            tbl_cols,
            x="column_name",
            y="missing_pct",
            text_auto=".1f",
            color_discrete_sequence=["#F6BD92"],
            labels={"column_name": "Column", "missing_pct": "Missing / Coded -9 (%)"},
            title=f"Null & Unreported (-9) Rate by Column: {sel_tbl}",
        )
        st.plotly_chart(clean_chart(fig_dq, 370), width="stretch", config=PLOTLY_CONFIG)

    with dt2:
        summary_bar(
            "Privacy & Suppression Compliance",
            "CMS SDUD cells with suppression_used = True are preserved as zero volume without synthetic imputation",
            "Storage Account: dlmentalhealth2026fc (France Central)",
        )
        st.dataframe(dq_tables, width="stretch")
