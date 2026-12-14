import io
import math
import sqlite3
import hashlib
import requests
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageChops, ImageStat, ImageFilter

# ============================================================
# MPLADS INTELLIGENCE - KARNATAKA
# Single-file Streamlit application. Optional images and CSVs.
# ============================================================

st.set_page_config(
    page_title="MPLADS Intelligence | Karnataka",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "mplads_feedback.db"

DATA_FILES = {
    "recommended": BASE / "mplads_recommended.csv",
    "sanctioned": BASE / "mplads_sanctioned.csv",
    "completed": BASE / "mplads_completed.csv",
}

# ---------- Theme ----------
IVORY = "#F7F5EE"
PAPER = "#FFFEFA"
GREEN = "#173D32"
DARK_GREEN = "#102D25"
MID_GREEN = "#245744"
GOLD = "#C6A15B"
MUTED = "#68766E"
RED = "#B7473E"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
    .stApp {{ background:{IVORY}; color:#20332B; font-family:'DM Sans',sans-serif; }}
    [data-testid="stSidebar"] {{ background:{DARK_GREEN}; }}
    [data-testid="stSidebar"] * {{ color:#F7F5EE !important; }}
    .hero {{
      background:linear-gradient(115deg,{DARK_GREEN},{MID_GREEN});
      color:white; padding:30px 34px; border-radius:16px; margin-bottom:20px;
      border:1px solid rgba(198,161,91,.55);
    }}
    .hero h1 {{font-family:'Playfair Display',serif; font-size:36px; margin:5px 0;}}
    .hero p {{color:#E7E9E2; margin:0;}}
    .section-kicker {{color:{GOLD}; text-transform:uppercase; letter-spacing:2px;
      font-size:11px; font-weight:700; margin:16px 0 8px;}}
    .leader-name {{font-weight:700; color:{GREEN}; margin-top:7px;}}
    .leader-role {{font-size:12px; color:{MUTED};}}
    .info-strip {{background:{PAPER}; padding:22px; border-left:4px solid {GOLD};
      border-radius:10px; min-height:110px;}}
    div[data-testid="stMetric"] {{background:{PAPER}; border:1px solid #E6E1D5;
      padding:14px; border-radius:12px;}}
    .stButton>button, .stDownloadButton>button {{background:{GREEN}; color:white;
      border:0; border-radius:8px; font-weight:600;}}
    h1,h2,h3 {{color:{GREEN};}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- General utilities ----------
def find_asset(filename):
    folders = [BASE / "assets", BASE / "assest", BASE / "images", BASE / "image", BASE]
    for folder in folders:
        candidate = folder / filename
        if candidate.is_file():
            return candidate
    try:
        for candidate in BASE.rglob("*"):
            if candidate.is_file() and candidate.name.lower() == filename.lower():
                return candidate
    except Exception:
        pass
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def commons_image_url(search_term, width=900):
    """Find a relevant Wikimedia Commons photograph at runtime; no asset upload needed."""
    api = "https://commons.wikimedia.org/w/api.php"
    headers = {"User-Agent": "KarnatakaMPLADSStudentProject/1.0 (Streamlit app)"}
    try:
        search = requests.get(
            api,
            params={
                "action": "query", "format": "json", "list": "search",
                "srnamespace": 6, "srlimit": 12,
                "srsearch": f'filetype:bitmap "{search_term}"',
            },
            headers=headers, timeout=12,
        )
        search.raise_for_status()
        results = search.json().get("query", {}).get("search", [])
        titles = [item.get("title") for item in results if item.get("title")]
        if not titles:
            return None
        details = requests.get(
            api,
            params={
                "action": "query", "format": "json", "prop": "imageinfo",
                "iiprop": "url", "iiurlwidth": width,
                "titles": "|".join(titles[:8]),
            },
            headers=headers, timeout=12,
        )
        details.raise_for_status()
        pages = details.json().get("query", {}).get("pages", {})
        for item in pages.values():
            info = (item.get("imageinfo") or [{}])[0]
            url = info.get("thumburl") or info.get("url")
            if url and url.startswith("https://"):
                return url
    except Exception:
        return None
    return None


def show_photo(local_filename, search_term, caption=None, height=None):
    """Prefer a user-provided local image, otherwise fetch a Commons image."""
    local = find_asset(local_filename)
    if local:
        st.image(str(local), caption=caption, use_container_width=True)
        return True
    url = commons_image_url(search_term)
    if url:
        st.image(url, caption=caption, use_container_width=True)
        return True
    st.info(f"Image unavailable right now: {caption or search_term}. The app will retry automatically.")
    return False


def safe_read_csv(path):
    try:
        return pd.read_csv(path, low_memory=False) if path.exists() else pd.DataFrame()
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return pd.DataFrame()


def normalise_id(series):
    return series.astype("string").fillna("").str.strip().replace({"nan": "", "None": ""})


def numeric(series):
    return pd.to_numeric(series, errors="coerce").fillna(0)


def getcol(frame, name, default=None):
    if name in frame.columns:
        return frame[name]
    return pd.Series(default, index=frame.index)


def project_id_col(frame):
    for col in ("WORK_RECOMMENDATION_DTL_ID", "WORK_ID", "Sno", "PROJECT_ID", "Project_ID"):
        if col in frame.columns:
            return col
    return None


def money_cr(value):
    return f"₹{float(value or 0) / 1e7:,.2f} Cr"


def safe_bool(series):
    return series.fillna(False).astype(bool)


# ---------- Lifecycle data loading ----------
@st.cache_data(show_spinner=False)
def load_lifecycle_data(uploaded_bytes):
    frames = {}
    for name, content in uploaded_bytes.items():
        if content:
            try:
                frames[name] = pd.read_csv(io.BytesIO(content), low_memory=False)
            except Exception:
                frames[name] = pd.DataFrame()

    for name, path in DATA_FILES.items():
        if name not in frames:
            frames[name] = safe_read_csv(path)

    rec = frames.get("recommended", pd.DataFrame()).copy()
    san = frames.get("sanctioned", pd.DataFrame()).copy()
    com = frames.get("completed", pd.DataFrame()).copy()
    key = "WORK_RECOMMENDATION_DTL_ID"

    if all(x.empty for x in (rec, san, com)):
        fallback = safe_read_csv(BASE / "MPLADS_Dashboard_Data.csv")
        if not fallback.empty:
            fallback = fallback.copy()
            if "PROJECT_STAGE" not in fallback:
                fallback["PROJECT_STAGE"] = "Unknown"
            return fallback, frames
        return pd.DataFrame(), frames

    for frame in (rec, san, com):
        if key in frame.columns:
            frame[key] = normalise_id(frame[key])
            frame.drop(frame[frame[key].eq("")].index, inplace=True)

    id_frames = [f[[key]].drop_duplicates() for f in (rec, san, com) if key in f.columns]
    if not id_frames:
        base = next((f.copy() for f in (rec, san, com) if not f.empty), pd.DataFrame())
        base["_ROW_ID"] = range(len(base))
        base["PROJECT_STAGE"] = "Unknown"
        return base, frames

    all_ids = pd.concat(id_frames, ignore_index=True).drop_duplicates(key)
    base = rec.drop_duplicates(key, keep="last").copy() if key in rec.columns else all_ids.copy()
    missing = all_ids[~all_ids[key].isin(base[key])]
    if not missing.empty:
        base = pd.concat([base, missing], ignore_index=True, sort=False)

    def attach(frame, suffix):
        nonlocal base
        if frame.empty or key not in frame.columns:
            return
        source = frame.drop_duplicates(key, keep="last").copy()
        rename = {c: f"{c}_{suffix}" for c in source.columns if c != key and c in base.columns}
        base = base.merge(source.rename(columns=rename), on=key, how="left")

    attach(san, "SANCTIONED")
    attach(com, "COMPLETED")

    rec_ids = set(rec[key]) if key in rec.columns else set()
    san_ids = set(san[key]) if key in san.columns else set()
    com_ids = set(com[key]) if key in com.columns else set()
    base["IS_RECOMMENDED"] = base[key].isin(rec_ids)
    base["IS_SANCTIONED"] = base[key].isin(san_ids)
    base["IS_COMPLETED"] = base[key].isin(com_ids)

    base["PROJECT_STAGE"] = "Not found in lifecycle exports"
    base.loc[base["IS_RECOMMENDED"], "PROJECT_STAGE"] = "Recommended"
    base.loc[base["IS_SANCTIONED"], "PROJECT_STAGE"] = "Sanctioned"
    base.loc[base["IS_COMPLETED"], "PROJECT_STAGE"] = "Completed"

    for source_col, target_col in (
        ("SANCTION_AMOUNT_SANCTIONED", "SANCTION_AMOUNT"),
        ("ACTUAL_AMOUNT_COMPLETED", "ACTUAL_AMOUNT"),
    ):
        if source_col in base.columns:
            base[target_col] = pd.to_numeric(base[source_col], errors="coerce")

    for col in ("RECOMMENDED_AMOUNT", "SANCTION_AMOUNT", "ACTUAL_AMOUNT", "Total_Amt"):
        if col in base.columns:
            base[col] = numeric(base[col])
    return base, frames


# ---------- Explainable review rules ----------
def add_risk_flags(data):
    d = data.copy()
    d["RISK_REASON"] = ""
    stage = getcol(d, "PROJECT_STAGE", "Recommended").astype(str)
    today = pd.Timestamp.today().normalize()

    for date_col, allowed_stages, message in (
        ("RECOMMENDATION_DATE", stage != "Completed", "Recommendation older than 12 months; "),
        ("SANCTION_DATE", stage == "Sanctioned", "Sanction older than 12 months; "),
    ):
        if date_col in d.columns:
            dates = pd.to_datetime(d[date_col], errors="coerce", dayfirst=True)
            mask = allowed_stages & dates.notna() & ((today - dates).dt.days > 365)
            d.loc[mask, "RISK_REASON"] += message

    d["DELAY_RISK"] = d["RISK_REASON"].ne("")
    return d


def anomaly_screen(data):
    d = data.copy()
    d["ANOMALY_FLAG"] = False
    d["ANOMALY_REASON"] = ""
    amount_col = "SANCTION_AMOUNT" if "SANCTION_AMOUNT" in d else (
        "RECOMMENDED_AMOUNT" if "RECOMMENDED_AMOUNT" in d else None
    )
    if amount_col:
        values = pd.to_numeric(d[amount_col], errors="coerce")
        valid = values[values > 0]
        if len(valid) >= 8:
            q1, q3 = valid.quantile(.25), valid.quantile(.75)
            upper = q3 + 1.5 * (q3 - q1)
            mask = values > upper
            d.loc[mask, "ANOMALY_FLAG"] = True
            d.loc[mask, "ANOMALY_REASON"] = f"{amount_col} above IQR review threshold"

    idc = project_id_col(d)
    if idc:
        duplicate = d[idc].astype(str).duplicated(keep=False)
        d.loc[duplicate, "ANOMALY_FLAG"] = True
        d.loc[duplicate, "ANOMALY_REASON"] = (
            d.loc[duplicate, "ANOMALY_REASON"].astype(str)
            .apply(lambda x: (x + "; " if x else "") + "Duplicate project identifier")
        )
    return d


def built_in_risk_engine(data):
    d = data.copy()
    score = pd.Series(0, index=d.index, dtype=float)
    evidence = []

    def add(mask, points, label):
        nonlocal score
        mask = pd.Series(mask, index=d.index).fillna(False)
        score.loc[mask] += points
        evidence.append((mask, label))

    add(d["DELAY_RISK"], 30, "Age/delay rule triggered")
    add(d["ANOMALY_FLAG"], 25, "Amount/duplicate review rule triggered")
    if {"SANCTION_AMOUNT", "ACTUAL_AMOUNT"}.issubset(d.columns):
        sanction, actual = numeric(d["SANCTION_AMOUNT"]), numeric(d["ACTUAL_AMOUNT"])
        add((sanction > 0) & (actual > sanction * 1.10), 20,
            "Actual amount exceeds sanction by more than 10%")

    d["RISK_SCORE"] = score.clip(0, 100).astype(int)
    d["RISK_LEVEL"] = pd.cut(
        d["RISK_SCORE"], [-1, 24, 49, 100], labels=["Low", "Medium", "High"]
    ).astype(str)
    d["RISK_EVIDENCE"] = ""
    for mask, label in evidence:
        d.loc[mask, "RISK_EVIDENCE"] = d.loc[mask, "RISK_EVIDENCE"].apply(
            lambda x: (x + "; " if x else "") + label
        )
    return d


def project_table(data, id_col, max_rows=500):
    wanted = [
        id_col, "WORK_DESCRIPTION", "CONSTITUENCY", "MP_NAME", "PROJECT_STAGE",
        "RECOMMENDED_AMOUNT", "SANCTION_AMOUNT", "ACTUAL_AMOUNT", "RISK_REASON",
    ]
    return data[[c for c in wanted if c and c in data.columns]].head(max_rows)


# ---------- Local SQLite database ----------
def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, project_id TEXT,
            constituency TEXT, category TEXT, description TEXT, contact TEXT,
            status TEXT DEFAULT 'Submitted')""")
        con.execute("""CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, project_id TEXT,
            progress REAL, notes TEXT, photo_hash TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, project_id TEXT,
            alert_type TEXT, severity TEXT, message TEXT,
            acknowledged INTEGER DEFAULT 0)""")


def save_alert(project, alert_type, severity, message):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO alerts (created_at,project_id,alert_type,severity,message) VALUES (?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), str(project), alert_type, severity, message),
        )


def read_table(query, params=()):
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query(query, con, params=params)


init_db()


# ---------- PDF report ----------
def make_pdf_report(title, summary, table_df):
    try:
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=landscape(A4),
                                rightMargin=22, leftMargin=22, topMargin=24, bottomMargin=24)
        styles = getSampleStyleSheet()
        story = [Paragraph(title, styles["Title"]), Spacer(1, 10)]
        story.extend(Paragraph(str(line), styles["BodyText"]) for line in summary)
        story.append(Spacer(1, 10))
        small = table_df.head(35).copy().fillna("")
        rows = [list(map(str, small.columns))] + small.astype(str).values.tolist()
        table = Table(rows, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(GREEN)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), .25, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(table)
        doc.build(story)
        buffer.seek(0)
        return buffer
    except Exception:
        return None


# ---------- Sidebar and dataset loading ----------
st.sidebar.markdown("## 🏛️ MPLADS\n### INTELLIGENCE")
st.sidebar.caption("Karnataka · Public Development Monitoring")
st.sidebar.divider()

with st.sidebar.expander("Load / replace datasets"):
    st.caption("Upload lifecycle CSVs, or commit them beside app.py in GitHub.")
    up_rec = st.file_uploader("Recommended CSV", type="csv", key="up_rec")
    up_san = st.file_uploader("Sanctioned CSV", type="csv", key="up_san")
    up_com = st.file_uploader("Completed CSV", type="csv", key="up_com")

uploads = {
    "recommended": up_rec.getvalue() if up_rec else None,
    "sanctioned": up_san.getvalue() if up_san else None,
    "completed": up_com.getvalue() if up_com else None,
}
df, raw = load_lifecycle_data(uploads)

if df.empty:
    st.markdown("# 🏛️ MPLADS INTELLIGENCE\n### Karnataka public development monitoring")
    st.error(
        "No project data found. Add mplads_recommended.csv, mplads_sanctioned.csv "
        "and mplads_completed.csv beside app.py, or upload them in the sidebar. "
        "A single MPLADS_Dashboard_Data.csv is also accepted as fallback."
    )
    st.stop()

for col, default in (
    ("PROJECT_STAGE", "Unknown"),
    ("IS_RECOMMENDED", False),
    ("IS_SANCTIONED", False),
    ("IS_COMPLETED", False),
):
    if col not in df.columns:
        df[col] = default

df = add_risk_flags(df)
df = anomaly_screen(df)
df = built_in_risk_engine(df)
id_col = project_id_col(df)
if id_col is None:
    df["PROJECT_ID_DISPLAY"] = df.index.astype(str)
    id_col = "PROJECT_ID_DISPLAY"

for col in ("RECOMMENDED_AMOUNT", "SANCTION_AMOUNT", "ACTUAL_AMOUNT"):
    if col not in df.columns:
        df[col] = 0
    df[col] = numeric(df[col])

recommended_amount = df["RECOMMENDED_AMOUNT"].sum()
sanctioned_amount = df["SANCTION_AMOUNT"].sum()
actual_amount = df["ACTUAL_AMOUNT"].sum()
completed_count = int(safe_bool(df["IS_COMPLETED"]).sum())
sanctioned_count = int(safe_bool(df["IS_SANCTIONED"]).sum())
constituency_count = df["CONSTITUENCY"].nunique() if "CONSTITUENCY" in df else 0
priority = df[df["DELAY_RISK"] | df["ANOMALY_FLAG"]].copy()


# ---------- Navigation ----------
pages = [
    "Overview", "Project Explorer", "Financial Intelligence", "AI Investigation",
    "Karnataka Insights", "Reports Centre", "1. AI Progress Detection",
    "2. Image Comparison", "3. Quality Screening", "4. GPS Verification",
    "5. GIS Project Map", "6. Delay Risk Prediction", "7. Budget Utilization",
    "8. AI Data Assistant", "9. Automated Reports", "10. Fraud & Anomaly Screening",
    "11. Citizen Feedback", "12. Smart Alerts", "13. Explainable AI Risk Engine",
]
page = st.sidebar.radio("NAVIGATION", pages)
st.sidebar.divider()
st.sidebar.caption(f"Project records loaded: {len(df):,}")
st.sidebar.caption("Automated flags are screening signals and require human verification.")


# ---------- Header, leadership and gallery ----------
def render_header(subtitle="Project lifecycle · financial intelligence · field monitoring"):
    left, right = st.columns([4.5, 1.5], vertical_alignment="center")
    with left:
        st.markdown(
            f"""<div class="hero"><div class="section-kicker" style="color:#D9BD82">
            Government development monitoring · Karnataka</div>
            <h1>🏛️ MPLADS INTELLIGENCE</h1><p>{subtitle}</p></div>""",
            unsafe_allow_html=True,
        )
    with right:
        if not show_photo("hero.jpg", "Vidhana Soudha Bengaluru Karnataka", "Vidhana Soudha · Karnataka"):
            st.markdown(
                "<div class='info-strip'><b>KARNATAKA</b><br>Public infrastructure monitoring</div>",
                unsafe_allow_html=True,
            )


def render_leadership():
    st.markdown("<div class='section-kicker'>Leadership & public administration</div>", unsafe_allow_html=True)
    a, b, c = st.columns([1, 1, 2.8])
    with a:
        show_photo("cm.jpg", "D K Shivakumar Deputy Chief Minister Karnataka", "D. K. Shivakumar")
        st.markdown("<div class='leader-name'>D. K. Shivakumar</div><div class='leader-role'>Deputy Chief Minister of Karnataka</div>", unsafe_allow_html=True)
    with b:
        show_photo("minister.jpg", "Satish Jarkiholi Karnataka minister", "Satish Jarkiholi")
        st.markdown("<div class='leader-name'>Satish Jarkiholi</div><div class='leader-role'>Minister for Public Works Department</div>", unsafe_allow_html=True)
    with c:
        st.markdown("""<div class="info-strip"><b>Public infrastructure monitoring</b><br>
        Track recommendations, sanctions, completion records, financial indicators
        and field-review signals.</div>""", unsafe_allow_html=True)


def render_gallery():
    st.markdown("<div class='section-kicker'>Infrastructure development gallery</div>", unsafe_allow_html=True)
    items = [
        ("National and state highways", "g1.jpg", "India national highway aerial road"),
        ("Rural road development", "g2.jpg", "rural road construction India"),
        ("Bridges and connectivity", "g3.jpg", "bridge infrastructure India"),
        ("Government school buildings", "g4.jpg", "government school building India"),
        ("Healthcare infrastructure", "g5.jpg", "public hospital building India"),
        ("Road construction activity", "g6.jpg", "road construction workers India"),
        ("Bridge construction", "g7.jpg", "bridge construction infrastructure"),
        ("Road widening projects", "g8.jpg", "road widening highway construction India"),
        ("Infrastructure site inspection", "g9.jpg", "civil engineering infrastructure site inspection"),
    ]
    for start in range(0, len(items), 3):
        cols = st.columns(3)
        for col, (caption, filename, search_term) in zip(cols, items[start:start + 3]):
            with col:
                show_photo(filename, search_term, caption)
    st.caption("Representative infrastructure photographs; not project-specific completion evidence.")


# ---------- Page: Overview ----------
if page == "Overview":
    render_header()
    render_leadership()
    st.markdown("<div class='section-kicker'>At a glance</div>", unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Project records", f"{len(df):,}")
    b.metric("Constituencies", f"{constituency_count:,}")
    c.metric("Sanctioned records", f"{sanctioned_count:,}")
    d.metric("Completed records", f"{completed_count:,}")
    st.subheader("Financial overview")
    a, b, c = st.columns(3)
    a.metric("Recommended amount", money_cr(recommended_amount))
    b.metric("Sanction amount", money_cr(sanctioned_amount))
    c.metric("Actual expenditure", money_cr(actual_amount))
    left, right = st.columns(2)
    with left:
        st.subheader("Project lifecycle distribution")
        st.bar_chart(df["PROJECT_STAGE"].value_counts().rename_axis("Stage").to_frame("Records"))
    with right:
        st.subheader("Top constituencies")
        if "CONSTITUENCY" in df:
            st.bar_chart(df["CONSTITUENCY"].fillna("Unknown").value_counts().head(12).rename_axis("Constituency").to_frame("Records"))
        else:
            st.info("Constituency field is not present in the dataset.")
    st.subheader("Priority review queue")
    st.dataframe(project_table(priority, id_col), use_container_width=True, hide_index=True)
    st.caption("Delay and anomaly flags are rule-based screening signals, not proof of wrongdoing.")
    render_gallery()


# ---------- Page: Project Explorer ----------
elif page == "Project Explorer":
    st.title("Project Explorer")
    st.caption("Search, filter and export project lifecycle records.")
    query = st.text_input("Search project ID, description, MP or constituency")
    a, b, c = st.columns(3)
    constituencies = ["All"] + sorted(df["CONSTITUENCY"].dropna().astype(str).unique().tolist()) if "CONSTITUENCY" in df else ["All"]
    con_sel = a.selectbox("Constituency", constituencies)
    stage_sel = b.selectbox("Stage", ["All"] + sorted(df["PROJECT_STAGE"].dropna().astype(str).unique()))
    review_sel = c.selectbox("Review status", ["All", "Delay risk", "Anomaly flag", "High risk", "No flags"])
    filtered = df.copy()
    if query:
        search_cols = [c for c in (id_col, "WORK_DESCRIPTION", "MP_NAME", "CONSTITUENCY") if c in filtered]
        mask = pd.Series(False, index=filtered.index)
        for col in search_cols:
            mask |= filtered[col].astype(str).str.contains(query, case=False, na=False)
        filtered = filtered[mask]
    if con_sel != "All" and "CONSTITUENCY" in filtered:
        filtered = filtered[filtered["CONSTITUENCY"].astype(str) == con_sel]
    if stage_sel != "All":
        filtered = filtered[filtered["PROJECT_STAGE"].astype(str) == stage_sel]
    if review_sel == "Delay risk":
        filtered = filtered[filtered["DELAY_RISK"]]
    elif review_sel == "Anomaly flag":
        filtered = filtered[filtered["ANOMALY_FLAG"]]
    elif review_sel == "High risk":
        filtered = filtered[filtered["RISK_LEVEL"] == "High"]
    elif review_sel == "No flags":
        filtered = filtered[~(filtered["DELAY_RISK"] | filtered["ANOMALY_FLAG"])]
    st.metric("Matching records", f"{len(filtered):,}")
    st.dataframe(project_table(filtered, id_col), use_container_width=True, hide_index=True)
    st.download_button("Download filtered projects CSV", filtered.to_csv(index=False).encode("utf-8"), "mplads_filtered_projects.csv", "text/csv")


# ---------- Page: Financial Intelligence ----------
elif page == "Financial Intelligence":
    st.title("Financial Intelligence")
    a, b, c = st.columns(3)
    a.metric("Recommended", money_cr(recommended_amount))
    b.metric("Sanctioned", money_cr(sanctioned_amount))
    c.metric("Actual expenditure", money_cr(actual_amount))
    amounts = {"Recommended": recommended_amount / 1e7, "Sanctioned": sanctioned_amount / 1e7, "Actual": actual_amount / 1e7}
    st.subheader("Recorded financial amounts (₹ crore)")
    st.bar_chart(pd.DataFrame.from_dict(amounts, orient="index", columns=["Amount"]))
    if "WORK_CATEGORY" in df:
        st.subheader("Sanction amount by work category")
        st.bar_chart((df.groupby("WORK_CATEGORY")["SANCTION_AMOUNT"].sum().sort_values(ascending=False).head(15) / 1e7))
    st.info("Totals reflect values in loaded records. Review duplicate IDs and source exports before treating totals as unique-project expenditure.")


# ---------- Page: AI Investigation ----------
elif page == "AI Investigation":
    st.title("AI Investigation & Review")
    a, b, c = st.columns(3)
    a.metric("Anomaly flags", int(df["ANOMALY_FLAG"].sum()))
    b.metric("Delay screening flags", int(df["DELAY_RISK"].sum()))
    c.metric("Records for review", len(priority))
    st.warning("These are explainable screening rules, not a trained fraud model or a finding of misconduct.")
    review = df[df["ANOMALY_FLAG"] | df["DELAY_RISK"]]
    cols = [c for c in (id_col, "WORK_DESCRIPTION", "CONSTITUENCY", "SANCTION_AMOUNT", "RISK_REASON", "ANOMALY_REASON") if c in review]
    st.dataframe(review[cols], use_container_width=True, hide_index=True)


# ---------- Page: Karnataka Insights ----------
elif page == "Karnataka Insights":
    st.title("Karnataka Development Insights")
    if "CONSTITUENCY" in df:
        stats = df.groupby("CONSTITUENCY", dropna=False).size().reset_index(name="Records").sort_values("Records", ascending=False)
        st.dataframe(stats, use_container_width=True, hide_index=True)
        st.subheader("Constituency-wise project records")
        st.bar_chart(stats.head(20).set_index("CONSTITUENCY"))
    else:
        st.warning("Constituency column is not available.")
    st.info("A district-level map requires verified district attribution. Constituency names are not converted into guessed coordinates.")


# ---------- Page: Reports Centre ----------
elif page == "Reports Centre":
    st.title("Reports Centre")
    st.download_button("Download full monitoring dataset", df.to_csv(index=False).encode(), "mplads_monitoring_dataset.csv", "text/csv")
    st.download_button("Download review queue", priority.to_csv(index=False).encode(), "mplads_review_queue.csv", "text/csv")
    pdf = make_pdf_report("MPLADS Monitoring Summary", [
        f"Generated: {datetime.now():%d %b %Y %H:%M}", f"Project records: {len(df):,}",
        f"Sanctioned records: {sanctioned_count:,}", f"Completed records: {completed_count:,}",
        f"Delay screening flags: {int(df.DELAY_RISK.sum()):,}", f"Anomaly screening flags: {int(df.ANOMALY_FLAG.sum()):,}",
    ], project_table(df, id_col, 35))
    if pdf:
        st.download_button("Download PDF summary", pdf.getvalue(), "mplads_summary.pdf", "application/pdf")
    else:
        st.warning("PDF library unavailable. CSV exports remain available.")


# ---------- Page: AI Progress Detection ----------
elif page == "1. AI Progress Detection":
    st.title("AI Progress Detection")
    st.info("Physical progress is recorded from dated field inspections. This version does not invent progress percentages from images.")
    choices = df[id_col].astype(str).drop_duplicates().head(3000).tolist()
    pid = st.selectbox("Select project ID", choices)
    progress = st.slider("Verified physical progress (%)", 0, 100, 0, 5)
    notes = st.text_area("Inspection notes / evidence")
    photo = st.file_uploader("Optional inspection photograph", type=["jpg", "jpeg", "png"], key="progress_photo")
    if st.button("Save progress inspection"):
        photo_hash = hashlib.sha256(photo.getvalue()).hexdigest() if photo else ""
        with sqlite3.connect(DB_PATH) as con:
            con.execute("INSERT INTO inspections (created_at,project_id,progress,notes,photo_hash) VALUES (?,?,?,?,?)",
                        (datetime.now().isoformat(timespec="seconds"), pid, progress, notes, photo_hash))
        st.success("Inspection saved in the application database.")
    history = read_table("SELECT * FROM inspections WHERE project_id=? ORDER BY created_at", (pid,))
    if not history.empty:
        st.line_chart(history.set_index("created_at")["progress"])
        st.dataframe(history, use_container_width=True, hide_index=True)
    else:
        st.caption("No inspection history recorded for this project yet.")


# ---------- Page: Image Comparison ----------
elif page == "2. Image Comparison":
    st.title("Before / After Image Comparison")
    before = st.file_uploader("Earlier site photograph", type=["jpg", "jpeg", "png"], key="before")
    after = st.file_uploader("Later site photograph", type=["jpg", "jpeg", "png"], key="after")
    if before and after:
        try:
            image1 = Image.open(before).convert("RGB")
            image2 = Image.open(after).convert("RGB")
            a, b = st.columns(2)
            a.image(image1, caption="Earlier image", use_container_width=True)
            b.image(image2, caption="Later image", use_container_width=True)
            st.caption("Images are resized for pixel-level comparison. This does not establish construction progress.")
            image1 = image1.resize((256, 256))
            image2 = image2.resize((256, 256))
            diff = ImageChops.difference(image1, image2)
            score = sum(ImageStat.Stat(diff).mean) / 3
            st.metric("Average pixel difference (0–255)", f"{score:.1f}")
            st.image(diff, caption="Visual difference map", use_container_width=True)
            st.info("Lighting, camera angle and weather affect this score. Human review is required.")
        except Exception as exc:
            st.error(f"Could not compare these images: {exc}")


# ---------- Page: Quality Screening ----------
elif page == "3. Quality Screening":
    st.title("Construction Image Quality Screening")
    st.warning("This checks image sharpness only. It is not a trained crack or structural-defect detector.")
    img = st.file_uploader("Upload construction photograph", type=["jpg", "jpeg", "png"], key="quality_img")
    if img:
        try:
            image = Image.open(img).convert("L")
            st.image(img, caption="Uploaded inspection image", use_container_width=True)
            edges = image.filter(ImageFilter.FIND_EDGES)
            sharpness = ImageStat.Stat(edges).mean[0]
            st.metric("Image edge-detail indicator", f"{sharpness:.2f}")
            if sharpness < 12:
                st.warning("The image may lack detail. Capture a clearer photograph.")
            else:
                st.success("The image contains measurable edge detail. This does not certify construction quality.")
            st.text_area("Reviewer defect observations", placeholder="Record visible cracks, damage or incomplete work.")
        except Exception as exc:
            st.error(f"Could not process image: {exc}")


# ---------- Page: GPS Verification ----------
elif page == "4. GPS Verification":
    st.title("GPS Location Verification")
    st.caption("Compare registered project coordinates with field/photo coordinates.")
    a, b = st.columns(2)
    with a:
        st.subheader("Registered project location")
        lat1 = st.number_input("Project latitude", -90.0, 90.0, 12.9716, format="%.6f")
        lon1 = st.number_input("Project longitude", -180.0, 180.0, 77.5946, format="%.6f")
    with b:
        st.subheader("Field/photo location")
        lat2 = st.number_input("Photo latitude", -90.0, 90.0, 12.9716, format="%.6f")
        lon2 = st.number_input("Photo longitude", -180.0, 180.0, 77.5946, format="%.6f")
    threshold = st.slider("Allowed distance (metres)", 25, 2000, 250)
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    aa = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    distance = 2 * 6371000 * math.asin(math.sqrt(min(1, aa)))
    st.metric("Distance between coordinates", f"{distance:.1f} m")
    if distance <= threshold:
        st.success("Within configured distance threshold.")
    else:
        st.error("Outside configured distance threshold. Manual verification required.")
    st.caption("This checks only the coordinates entered, not their authenticity.")


# ---------- Page: GIS Project Map ----------
elif page == "5. GIS Project Map":
    st.title("GIS Project Map")
    st.info("The map uses actual latitude and longitude columns if they exist. It will not invent project coordinates from constituency names.")
    lat_col = next((c for c in ("LATITUDE", "Latitude", "latitude", "PROJECT_LATITUDE") if c in df), None)
    lon_col = next((c for c in ("LONGITUDE", "Longitude", "longitude", "PROJECT_LONGITUDE") if c in df), None)
    if lat_col and lon_col:
        map_df = df[[lat_col, lon_col]].copy()
        map_df[lat_col] = pd.to_numeric(map_df[lat_col], errors="coerce")
        map_df[lon_col] = pd.to_numeric(map_df[lon_col], errors="coerce")
        map_df = map_df.dropna().rename(columns={lat_col: "latitude", lon_col: "longitude"})
        map_df = map_df[map_df["latitude"].between(-90, 90) & map_df["longitude"].between(-180, 180)]
        if not map_df.empty:
            st.metric("Projects with coordinates", len(map_df))
            st.map(map_df)
        else:
            st.warning("Coordinate columns exist, but contain no valid locations.")
    else:
        st.warning("Your lifecycle CSVs do not provide project latitude and longitude columns. Upload verified project coordinates to display pins.")
    if "CONSTITUENCY" in df:
        st.subheader("Available constituency records")
        st.dataframe(df["CONSTITUENCY"].value_counts().rename_axis("Constituency").reset_index(name="Project records"), use_container_width=True, hide_index=True)


# ---------- Page: Delay Risk Prediction ----------
elif page == "6. Delay Risk Prediction":
    st.title("Delay Risk Screening")
    st.info("Transparent rule-based screening. Reliable prediction requires planned completion dates and historical progress data.")
    st.metric("Records flagged by current rules", int(df["DELAY_RISK"].sum()))
    risk = df[df["DELAY_RISK"]]
    st.dataframe(project_table(risk, id_col), use_container_width=True, hide_index=True)
    st.download_button("Download delay review queue", risk.to_csv(index=False).encode(), "mplads_delay_review.csv", "text/csv")


# ---------- Page: Budget Utilization ----------
elif page == "7. Budget Utilization":
    st.title("Budget Utilization Monitoring")
    a, b, c = st.columns(3)
    a.metric("Recommended", money_cr(recommended_amount))
    b.metric("Sanctioned", money_cr(sanctioned_amount))
    c.metric("Actual", money_cr(actual_amount))
    budget = df.copy()
    budget["UTILIZATION_PCT"] = budget.apply(
        lambda row: row["ACTUAL_AMOUNT"] / row["SANCTION_AMOUNT"] * 100 if row["SANCTION_AMOUNT"] > 0 else None,
        axis=1,
    )
    st.subheader("Actual amount / sanction amount (%)")
    valid = budget.dropna(subset=["UTILIZATION_PCT"])
    if not valid.empty:
        st.bar_chart(valid["UTILIZATION_PCT"].clip(upper=200).reset_index(drop=True))
    st.dataframe(budget.sort_values("UTILIZATION_PCT", ascending=False, na_position="last")[
        [c for c in (id_col, "WORK_DESCRIPTION", "CONSTITUENCY", "SANCTION_AMOUNT", "ACTUAL_AMOUNT", "UTILIZATION_PCT") if c in budget]
    ], use_container_width=True, hide_index=True)
    st.caption("Utilization is calculated where both amounts are present and sanction is positive. It is not proof of payment.")


# ---------- Page: AI Data Assistant ----------
elif page == "8. AI Data Assistant":
    st.title("MPLADS Data Assistant")
    question = st.text_input("Ask about the loaded dataset", placeholder="Example: Which constituency has the most projects?")
    if question:
        q = question.lower()
        if "delay" in q or "risk" in q:
            st.write(f"Current delay screening flags: **{int(df.DELAY_RISK.sum()):,}**")
            st.dataframe(project_table(df[df.DELAY_RISK].head(20), id_col), use_container_width=True, hide_index=True)
        elif "anomal" in q or "fraud" in q:
            st.write(f"Records flagged for anomaly review: **{int(df.ANOMALY_FLAG.sum()):,}**")
            st.dataframe(project_table(df[df.ANOMALY_FLAG].head(20), id_col), use_container_width=True, hide_index=True)
        elif "complete" in q:
            st.write(f"Completed records: **{completed_count:,}**")
        elif "sanction" in q:
            st.write(f"Sanctioned records: **{sanctioned_count:,}** · Amount: **{money_cr(sanctioned_amount)}**")
        elif any(x in q for x in ("budget", "amount", "fund")):
            st.write(f"Recommended: {money_cr(recommended_amount)} · Sanctioned: {money_cr(sanctioned_amount)} · Actual: {money_cr(actual_amount)}")
        elif "constituency" in q and "CONSTITUENCY" in df:
            st.dataframe(df["CONSTITUENCY"].value_counts().head(10).rename_axis("Constituency").reset_index(name="Records"), use_container_width=True, hide_index=True)
        elif any(x in q for x in ("how many", "total", "project")):
            st.write(f"Loaded project records: **{len(df):,}**")
        else:
            st.info("This local assistant answers dataset questions about counts, completion, sanctions, budget, constituencies, delay flags and anomaly flags. It does not call an external generative AI service.")


# ---------- Page: Automated Reports ----------
elif page == "9. Automated Reports":
    st.title("Automated Project Reports")
    selected = df.copy()
    if "CONSTITUENCY" in df:
        constituency = st.selectbox("Report constituency", ["All"] + sorted(df["CONSTITUENCY"].dropna().astype(str).unique()))
        if constituency != "All":
            selected = selected[selected["CONSTITUENCY"].astype(str) == constituency]
    st.write(f"Report scope: **{len(selected):,} records**")
    columns = [c for c in (id_col, "WORK_DESCRIPTION", "CONSTITUENCY", "MP_NAME", "PROJECT_STAGE", "SANCTION_AMOUNT", "ACTUAL_AMOUNT", "RISK_REASON") if c in selected]
    st.download_button("Generate project CSV report", selected[columns].to_csv(index=False).encode(), "mplads_project_report.csv", "text/csv")
    pdf = make_pdf_report("MPLADS Project Report", [
        f"Generated: {datetime.now()}", f"Records in scope: {len(selected)}",
        f"Completed records in full dataset: {completed_count}",
    ], selected[columns])
    if pdf:
        st.download_button("Generate PDF report", pdf.getvalue(), "mplads_project_report.pdf", "application/pdf")


# ---------- Page: Fraud and Anomaly Screening ----------
elif page == "10. Fraud & Anomaly Screening":
    st.title("Fraud & Anomaly Screening")
    st.warning("Automated flags identify records for human review only. They do not establish fraud, corruption or misconduct.")
    flagged = df[df["ANOMALY_FLAG"]]
    st.metric("Anomaly-screened records", len(flagged))
    show = [c for c in (id_col, "WORK_DESCRIPTION", "CONSTITUENCY", "SANCTION_AMOUNT", "ANOMALY_REASON") if c in flagged]
    st.dataframe(flagged[show], use_container_width=True, hide_index=True)
    st.download_button("Export anomaly review queue", flagged.to_csv(index=False).encode(), "mplads_anomaly_review.csv", "text/csv")


# ---------- Page: Citizen Feedback ----------
elif page == "11. Citizen Feedback":
    st.title("Citizen Feedback & Complaints")
    st.caption("Demonstration feedback module. Public deployment requires authentication, privacy notice and secure hosting.")
    with st.form("feedback_form"):
        pid = st.text_input("Project ID / recommendation ID")
        constituency = st.text_input("Constituency")
        category = st.selectbox("Issue category", ["Incomplete work", "Quality concern", "Project not found", "Safety concern", "Other"])
        description = st.text_area("Describe the issue", max_chars=2000)
        contact = st.text_input("Contact (optional)")
        submitted = st.form_submit_button("Submit feedback")
    if submitted:
        if not pid.strip() or not description.strip():
            st.error("Project ID and issue description are required.")
        else:
            with sqlite3.connect(DB_PATH) as con:
                con.execute("INSERT INTO feedback (created_at,project_id,constituency,category,description,contact) VALUES (?,?,?,?,?,?)",
                            (datetime.now().isoformat(timespec="seconds"), pid.strip(), constituency.strip(), category, description.strip(), contact.strip()))
            st.success("Feedback recorded in the local application database.")
    feedback = read_table("SELECT id,created_at,project_id,constituency,category,description,status FROM feedback ORDER BY id DESC")
    st.subheader("Submitted feedback")
    st.dataframe(feedback, use_container_width=True, hide_index=True)
    if not feedback.empty:
        chosen = st.selectbox("Update complaint status", feedback["id"].tolist())
        new_status = st.selectbox("New status", ["Submitted", "Under Review", "Resolved", "Closed"])
        if st.button("Update status"):
            with sqlite3.connect(DB_PATH) as con:
                con.execute("UPDATE feedback SET status=? WHERE id=?", (new_status, int(chosen)))
            st.success("Status updated.")
            st.rerun()


# ---------- Page: Smart Alerts ----------
elif page == "12. Smart Alerts":
    st.title("Smart Alerts & Notifications")
    st.caption("Creates local review alerts. External email/SMS delivery is not configured.")
    candidates = df[df["DELAY_RISK"] | df["ANOMALY_FLAG"]]
    st.metric("Potential alert candidates", len(candidates))
    if st.button("Create alerts for current review queue"):
        created = 0
        for _, row in candidates.head(500).iterrows():
            reasons = "; ".join(x for x in (
                str(row.get("RISK_REASON", "")).strip(),
                str(row.get("ANOMALY_REASON", "")).strip(),
            ) if x and x.lower() != "nan")
            save_alert(row[id_col], "Automated review", "Medium", reasons or "Requires manual review")
            created += 1
        st.success(f"Created {created} local review alerts.")
    alerts = read_table("SELECT * FROM alerts ORDER BY id DESC LIMIT 500")
    st.dataframe(alerts, use_container_width=True, hide_index=True)
    if not alerts.empty:
        alert_id = st.selectbox("Acknowledge alert ID", alerts["id"].tolist())
        if st.button("Acknowledge selected alert"):
            with sqlite3.connect(DB_PATH) as con:
                con.execute("UPDATE alerts SET acknowledged=1 WHERE id=?", (int(alert_id),))
            st.success("Alert acknowledged.")
            st.rerun()


# ---------- Page: Explainable Risk Engine ----------
elif page == "13. Explainable AI Risk Engine":
    st.title("Explainable AI Risk Engine")
    st.caption("Built-in transparent scoring from delay, duplicate and financial review indicators.")
    st.info("This score prioritises human review. It is not a trained fraud predictor or a finding of misconduct.")
    high = int((df["RISK_LEVEL"] == "High").sum())
    medium = int((df["RISK_LEVEL"] == "Medium").sum())
    low = int((df["RISK_LEVEL"] == "Low").sum())
    a, b, c, d = st.columns(4)
    a.metric("High risk", f"{high:,}")
    b.metric("Medium risk", f"{medium:,}")
    c.metric("Low risk", f"{low:,}")
    d.metric("ML model", "Not used")
    st.subheader("Risk score distribution")
    st.bar_chart(df["RISK_SCORE"].value_counts().sort_index())
    risk_filter = st.selectbox("Risk level", ["All", "High", "Medium", "Low"])
    view = df if risk_filter == "All" else df[df["RISK_LEVEL"] == risk_filter]
    show = [c for c in (id_col, "WORK_DESCRIPTION", "CONSTITUENCY", "PROJECT_STAGE", "RISK_SCORE", "RISK_LEVEL", "RISK_EVIDENCE") if c in view]
    view = view.sort_values("RISK_SCORE", ascending=False)
    st.dataframe(view[show], use_container_width=True, hide_index=True)
    st.download_button("Download risk-ranked review CSV", view.to_csv(index=False).encode(), "mplads_risk_ranked_review.csv", "text/csv")


# ---------- Footer ----------
st.sidebar.divider()
st.sidebar.caption("MPLADS Intelligence · Karnataka")
st.sidebar.caption("Verify automated flags using official records and field inspection.")
st.caption("MPLADS Intelligence · Karnataka | Academic demonstration system")
