import io
import re
import math
import sqlite3
import hashlib
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
from PIL import Image, ImageChops, ImageStat, ImageFilter

# ============================================================
# MPLADS INTELLIGENCE - KARNATAKA
# Self-contained Streamlit application
# No Plotly, NumPy or external risk_engine.py required.
# ============================================================

st.set_page_config(
    page_title="MPLADS Intelligence | Karnataka",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)
BASE = Path(__file__).resolve().parent

# Automatically find photos in assets, assest, images,
# or nested folders extracted from the ZIP.
def find_asset(filename):
    possible_folders = [
        BASE / "assets",
        BASE / "assest",
        BASE / "images",
        BASE / "image",
        BASE
    ]

    for folder in possible_folders:
        candidate = folder / filename
        if candidate.is_file():
            return candidate

    # Search nested folders too; case-insensitive filename match.
    try:
        for candidate in BASE.rglob("*"):
            if (
                candidate.is_file()
                and candidate.name.lower() == filename.lower()
            ):
                return candidate
    except Exception:
        pass

    return None

DB_PATH = BASE / "mplads_feedback.db"

DATA_FILES = {
    "recommended": BASE / "mplads_recommended.csv",
    "sanctioned": BASE / "mplads_sanctioned.csv",
    "completed": BASE / "mplads_completed.csv"
}

# ---------------- DESIGN ----------------

IVORY = "#F7F5EE"
PAPER = "#FFFEFA"
GREEN = "#173D32"
DARK_GREEN = "#102D25"
MID_GREEN = "#245744"
GOLD = "#C6A15B"
MUTED = "#68766E"
RED = "#B7473E"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

.stApp {{
    background: linear-gradient(180deg,#F7F5EE 0%,#F1F0E8 100%);
    color: {GREEN};
    font-family: 'DM Sans', sans-serif;
}}

.block-container {{
    max-width: 1580px;
    padding-top: 1.2rem;
    padding-bottom: 2.5rem;
}}

h1,h2,h3,h4 {{
    color: {GREEN} !important;
    font-family: 'DM Sans', sans-serif !important;
}}

h1 {{ font-weight: 800 !important; }}

[data-testid="stSidebar"] {{
    background: linear-gradient(180deg,{DARK_GREEN},{GREEN},#214C3D);
    border-right: 3px solid {GOLD};
}}

[data-testid="stSidebar"] * {{
    color: {IVORY} !important;
}}

[data-testid="stSidebar"] [role="radiogroup"] label {{
    background: rgba(255,255,255,.06);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 9px;
    padding: 7px 10px;
    margin: 3px 0;
}}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {{
    background: rgba(198,161,91,.20);
    border-color: {GOLD};
}}

[data-testid="stMetric"] {{
    background: linear-gradient(145deg,#FFFEFA,#F1F0E7);
    border: 1px solid #E2DDCE;
    border-left: 4px solid {GOLD};
    padding: 15px 17px;
    border-radius: 13px;
    box-shadow: 0 5px 18px rgba(23,61,50,.055);
}}

[data-testid="stMetricLabel"] {{
    color: {MUTED} !important;
    font-weight: 600;
}}

[data-testid="stMetricValue"] {{
    color: {GREEN} !important;
    font-weight: 800;
}}

.stButton>button,
.stDownloadButton>button {{
    background: linear-gradient(110deg,{GREEN},{MID_GREEN});
    color: white;
    border: 1px solid {GOLD};
    border-radius: 9px;
    font-weight: 700;
}}

.stButton>button:hover,
.stDownloadButton>button:hover {{
    background: {DARK_GREEN};
    color: white;
    border-color: {GOLD};
}}

[data-testid="stDataFrame"] {{
    border: 1px solid #DED9CA;
    border-radius: 11px;
    overflow: hidden;
}}

.hero {{
    background: linear-gradient(110deg,rgba(16,45,37,.97),rgba(36,87,68,.93));
    border: 1px solid {GOLD};
    border-bottom: 5px solid {GOLD};
    border-radius: 17px;
    padding: 22px 25px;
    color: white;
    margin-bottom: 18px;
    box-shadow: 0 12px 28px rgba(16,45,37,.15);
}}

.hero h1,.hero p {{
    color: #FFFDF5 !important;
}}

.hero h1 {{
    font-family: 'Playfair Display',serif !important;
    font-size: clamp(1.6rem,3vw,2.5rem);
    margin-bottom: 5px;
}}

.hero p {{
    margin: 0;
    color: #E8E2D3 !important;
}}

.section-kicker {{
    color: #92713A;
    font-size: .73rem;
    font-weight: 800;
    letter-spacing: 1.7px;
    text-transform: uppercase;
    margin-bottom: 5px;
}}

.info-strip {{
    background: #E9EDE5;
    border-left: 4px solid {GOLD};
    padding: 12px 15px;
    border-radius: 8px;
    margin: 8px 0 15px;
}}

.leader-card {{
    background: {PAPER};
    border: 1px solid #E4DECE;
    border-radius: 12px;
    padding: 10px;
    text-align: center;
    box-shadow: 0 4px 14px rgba(23,61,50,.06);
}}

.leader-name {{
    font-weight: 800;
    color: {GREEN};
    margin-top: 7px;
}}

.leader-role {{
    color: {MUTED};
    font-size: .78rem;
}}

.small-note {{
    color: {MUTED};
    font-size: .78rem;
}}

hr {{ border-color: #DDD8C9; }}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 1. DATA UTILITIES
# ============================================================

def safe_read_csv(path):
    try:
        if path.exists():
            return pd.read_csv(path, low_memory=False)
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
    return pd.DataFrame()


def normalise_id(series):
    return (
        series.astype(str)
        .str.strip()
        .replace({"nan": "", "None": ""})
    )


def to_num(series):
    return pd.to_numeric(series, errors="coerce").fillna(0)


def getcol(df, name, default=None):
    if name in df.columns:
        return df[name]
    return pd.Series(default, index=df.index)


def project_id_col(df):
    for col in [
        "WORK_RECOMMENDATION_DTL_ID",
        "WORK_ID",
        "Sno"
    ]:
        if col in df.columns:
            return col
    return None


@st.cache_data(show_spinner=False)
def load_lifecycle_data(uploaded_bytes=None):

    frames = {}
    uploaded_bytes = uploaded_bytes or {}

    for name, content in uploaded_bytes.items():
        if content:
            try:
                frames[name] = pd.read_csv(
                    io.BytesIO(content),
                    low_memory=False
                )
            except Exception:
                pass

    for name, path in DATA_FILES.items():
        if name not in frames:
            frames[name] = safe_read_csv(path)

    rec = frames.get("recommended", pd.DataFrame()).copy()
    san = frames.get("sanctioned", pd.DataFrame()).copy()
    com = frames.get("completed", pd.DataFrame()).copy()

    key = "WORK_RECOMMENDATION_DTL_ID"

    if all(x.empty for x in [rec, san, com]):
        combined = safe_read_csv(BASE / "MPLADS_Dashboard_Data.csv")
        return combined, frames

    # Normalise project identifiers.
    for frame in [rec, san, com]:
        if key in frame.columns:
            frame[key] = normalise_id(frame[key])
            frame.drop(
                frame[frame[key].eq("")].index,
                inplace=True
            )

    id_frames = [
        frame[[key]].drop_duplicates()
        for frame in [rec, san, com]
        if key in frame.columns
    ]

    if not id_frames:
        base = next(
            (x.copy() for x in [rec, san, com] if not x.empty),
            pd.DataFrame()
        )
        base["_ROW_ID"] = range(len(base))
        return base, frames

    all_ids = pd.concat(
        id_frames,
        ignore_index=True
    ).drop_duplicates(key)

    if key in rec.columns:
        base = rec.drop_duplicates(key, keep="last").copy()
    else:
        base = all_ids.copy()

    missing = all_ids[~all_ids[key].isin(base[key])]
    if not missing.empty:
        base = pd.concat(
            [base, missing],
            ignore_index=True,
            sort=False
        )

    def attach(frame, label):
        nonlocal base

        if frame.empty or key not in frame.columns:
            return

        src = frame.drop_duplicates(key, keep="last").copy()

        rename = {
            col: f"{col}_{label}"
            for col in src.columns
            if col != key and col in base.columns
        }

        base = base.merge(
            src.rename(columns=rename),
            on=key,
            how="left"
        )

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

    # Prefer the sanctioned/completed export values where present.
    if "SANCTION_AMOUNT_SANCTIONED" in base.columns:
        base["SANCTION_AMOUNT"] = pd.to_numeric(
            base["SANCTION_AMOUNT_SANCTIONED"],
            errors="coerce"
        )

    if "ACTUAL_AMOUNT_COMPLETED" in base.columns:
        base["ACTUAL_AMOUNT"] = pd.to_numeric(
            base["ACTUAL_AMOUNT_COMPLETED"],
            errors="coerce"
        )

    for col in [
        "RECOMMENDED_AMOUNT",
        "SANCTION_AMOUNT",
        "ACTUAL_AMOUNT",
        "Total_Amt"
    ]:
        if col in base.columns:
            base[col] = pd.to_numeric(
                base[col],
                errors="coerce"
            ).fillna(0)

    return base, frames


# ============================================================
# 2. EXPLAINABLE RISK SCREENING
# ============================================================

def add_risk_flags(data):

    d = data.copy()
    d["RISK_REASON"] = ""

    stage = getcol(
        d,
        "PROJECT_STAGE",
        "Recommended"
    ).astype(str)

    today = pd.Timestamp.today().normalize()

    if "RECOMMENDATION_DATE" in d.columns:
        rd = pd.to_datetime(
            d["RECOMMENDATION_DATE"],
            errors="coerce",
            dayfirst=True
        )

        mask = (
            (stage != "Completed")
            & rd.notna()
            & ((today - rd).dt.days > 365)
        )

        d.loc[mask, "RISK_REASON"] += (
            "Recommendation older than 12 months; "
        )

    if "SANCTION_DATE" in d.columns:
        sd = pd.to_datetime(
            d["SANCTION_DATE"],
            errors="coerce",
            dayfirst=True
        )

        mask = (
            (stage == "Sanctioned")
            & sd.notna()
            & ((today - sd).dt.days > 365)
        )

        d.loc[mask, "RISK_REASON"] += (
            "Sanction older than 12 months; "
        )

    d["DELAY_RISK"] = d["RISK_REASON"].ne("")
    return d


def anomaly_screen(data):

    d = data.copy()
    d["ANOMALY_FLAG"] = False
    d["ANOMALY_REASON"] = ""

    amount_col = (
        "SANCTION_AMOUNT"
        if "SANCTION_AMOUNT" in d.columns
        else "RECOMMENDED_AMOUNT"
        if "RECOMMENDED_AMOUNT" in d.columns
        else None
    )

    if amount_col:
        values = pd.to_numeric(
            d[amount_col],
            errors="coerce"
        )

        valid = values[values > 0]

        if len(valid) >= 8:
            q1 = valid.quantile(.25)
            q3 = valid.quantile(.75)
            upper = q3 + 1.5 * (q3 - q1)

            mask = values > upper

            d.loc[mask, "ANOMALY_FLAG"] = True
            d.loc[mask, "ANOMALY_REASON"] = (
                f"{amount_col} above IQR review threshold"
            )

    idc = project_id_col(d)

    if idc:
        duplicate = d[idc].astype(str).duplicated(keep=False)
        d.loc[duplicate, "ANOMALY_FLAG"] = True
        d.loc[duplicate, "ANOMALY_REASON"] += (
            " Duplicate project identifier"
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

    add(
        d["DELAY_RISK"],
        30,
        "Age/delay rule triggered"
    )

    add(
        d["ANOMALY_FLAG"],
        25,
        "Amount/duplicate review rule triggered"
    )

    if (
        "SANCTION_AMOUNT" in d.columns
        and "ACTUAL_AMOUNT" in d.columns
    ):
        sanction = to_num(d["SANCTION_AMOUNT"])
        actual = to_num(d["ACTUAL_AMOUNT"])

        add(
            (sanction > 0) & (actual > sanction * 1.10),
            20,
            "Actual amount exceeds sanction by more than 10%"
        )

    d["RISK_SCORE"] = score.clip(0, 100).astype(int)

    d["RISK_LEVEL"] = pd.cut(
        d["RISK_SCORE"],
        [-1, 24, 49, 100],
        labels=["Low", "Medium", "High"]
    ).astype(str)

    d["RISK_EVIDENCE"] = ""

    for mask, label in evidence:
        d.loc[mask, "RISK_EVIDENCE"] = (
            d.loc[mask, "RISK_EVIDENCE"]
            .apply(lambda x: (x + "; " if x else "") + label)
        )

    return d


def money_cr(value):
    return f"₹{float(value or 0) / 1e7:,.2f} Cr"


def project_table(data, id_col, max_rows=500):

    wanted = [
        id_col,
        "WORK_DESCRIPTION",
        "CONSTITUENCY",
        "MP_NAME",
        "PROJECT_STAGE",
        "RECOMMENDED_AMOUNT",
        "SANCTION_AMOUNT",
        "ACTUAL_AMOUNT",
        "RISK_REASON"
    ]

    wanted = [
        col for col in wanted
        if col and col in data.columns
    ]

    return data[wanted].head(max_rows)


# ============================================================
# 3. LOCAL DATABASE
# ============================================================

def init_db():

    with sqlite3.connect(DB_PATH) as con:

        con.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            project_id TEXT,
            constituency TEXT,
            category TEXT,
            description TEXT,
            contact TEXT,
            status TEXT DEFAULT 'Submitted'
        )
        """)

        con.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            project_id TEXT,
            progress REAL,
            notes TEXT,
            photo_hash TEXT
        )
        """)

        con.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            project_id TEXT,
            alert_type TEXT,
            severity TEXT,
            message TEXT,
            acknowledged INTEGER DEFAULT 0
        )
        """)


def save_alert(project, alert_type, severity, message):

    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """
            INSERT INTO alerts
            (created_at,project_id,alert_type,severity,message)
            VALUES (?,?,?,?,?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                str(project),
                alert_type,
                severity,
                message
            )
        )


init_db()


# ============================================================
# 4. REPORT UTILITIES
# ============================================================

def make_pdf_report(title, summary, table_df):

    try:
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle
        )
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet

        buffer = io.BytesIO()

        doc = SimpleDocTemplate(
            buffer,
            pagesize=landscape(A4),
            rightMargin=22,
            leftMargin=22,
            topMargin=24,
            bottomMargin=24
        )

        styles = getSampleStyleSheet()
        story = [
            Paragraph(title, styles["Title"]),
            Spacer(1, 10)
        ]

        for line in summary:
            story.append(
                Paragraph(str(line), styles["BodyText"])
            )

        story.append(Spacer(1, 10))

        small = table_df.head(35).copy().fillna("")

        table = Table(
            [list(map(str, small.columns))]
            + small.astype(str).values.tolist(),
            repeatRows=1
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(GREEN)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), .25, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "TOP")
        ]))

        story.append(table)
        doc.build(story)
        buffer.seek(0)
        return buffer

    except Exception:
        return None


# ============================================================
# 5. LOAD DATA
# ============================================================

st.sidebar.markdown(
    "<div style='font-family:Playfair Display,serif;"
    "font-size:1.5rem;font-weight:800'>🏛️ MPLADS<br>INTELLIGENCE</div>",
    unsafe_allow_html=True
)

st.sidebar.caption("Karnataka · Public Development Monitoring")
st.sidebar.divider()

with st.sidebar.expander("Load / replace datasets"):

    st.caption(
        "Upload lifecycle CSVs for this session, "
        "or keep the files beside app.py in GitHub."
    )

    up_rec = st.file_uploader(
        "Recommended CSV",
        type="csv",
        key="up_rec"
    )

    up_san = st.file_uploader(
        "Sanctioned CSV",
        type="csv",
        key="up_san"
    )

    up_com = st.file_uploader(
        "Completed CSV",
        type="csv",
        key="up_com"
    )

uploads = {
    "recommended": up_rec.getvalue() if up_rec else None,
    "sanctioned": up_san.getvalue() if up_san else None,
    "completed": up_com.getvalue() if up_com else None
}

df, raw = load_lifecycle_data(uploads)

if df.empty:
    st.markdown("""
    <div class="hero">
        <h1>MPLADS INTELLIGENCE</h1>
        <p>Karnataka public development project monitoring</p>
    </div>
    """, unsafe_allow_html=True)

    st.error(
        "No project data found. Add the three lifecycle CSV files "
        "beside app.py or upload them in the sidebar."
    )
    st.stop()

if "PROJECT_STAGE" not in df.columns:
    df["PROJECT_STAGE"] = "Unknown"

if "IS_RECOMMENDED" not in df.columns:
    df["IS_RECOMMENDED"] = False

if "IS_SANCTIONED" not in df.columns:
    df["IS_SANCTIONED"] = False

if "IS_COMPLETED" not in df.columns:
    df["IS_COMPLETED"] = False

df = add_risk_flags(df)
df = anomaly_screen(df)
df = built_in_risk_engine(df)

id_col = project_id_col(df)

if id_col is None:
    df["PROJECT_ID_DISPLAY"] = df.index.astype(str)
    id_col = "PROJECT_ID_DISPLAY"

for col in [
    "RECOMMENDED_AMOUNT",
    "SANCTION_AMOUNT",
    "ACTUAL_AMOUNT"
]:
    if col in df.columns:
        df[col] = to_num(df[col])


# ============================================================
# 6. GLOBAL METRICS AND NAVIGATION
# ============================================================

pages = [
    "Overview",
    "Project Explorer",
    "Financial Intelligence",
    "AI Investigation",
    "Karnataka Insights",
    "Reports Centre",
    "1. AI Progress Detection",
    "2. Image Comparison",
    "3. Quality Screening",
    "4. GPS Verification",
    "5. GIS Project Map",
    "6. Delay Risk Prediction",
    "7. Budget Utilization",
    "8. AI Data Assistant",
    "9. Automated Reports",
    "10. Fraud & Anomaly Screening",
    "11. Citizen Feedback",
    "12. Smart Alerts",
    "13. Explainable AI Risk Engine"
]

page = st.sidebar.radio("NAVIGATION", pages)

st.sidebar.divider()
st.sidebar.caption(f"Project records loaded: {len(df):,}")
st.sidebar.caption("All automated flags require human verification.")

recommended_amount = to_num(
    getcol(df, "RECOMMENDED_AMOUNT")
).sum()

sanctioned_amount = to_num(
    getcol(df, "SANCTION_AMOUNT")
).sum()

actual_amount = to_num(
    getcol(df, "ACTUAL_AMOUNT")
).sum()

completed_count = int(
    getcol(df, "IS_COMPLETED", False)
    .fillna(False)
    .astype(bool)
    .sum()
)

sanctioned_count = int(
    getcol(df, "IS_SANCTIONED", False)
    .fillna(False)
    .astype(bool)
    .sum()
)

constituency_count = (
    df["CONSTITUENCY"].nunique()
    if "CONSTITUENCY" in df.columns
    else 0
)

priority = df[
    df["DELAY_RISK"] | df["ANOMALY_FLAG"]
]


# ============================================================
# 7. HEADER, LEADERSHIP AND GALLERY
# ============================================================

def render_header(subtitle="Project lifecycle · financial intelligence · field monitoring"):

    a, b = st.columns([4.5, 1.5], vertical_alignment="center")

    with a:
        st.markdown("""
        <div class="hero">
            <div class="section-kicker" style="color:#D9BD82">
                Government development monitoring · Karnataka
            </div>
            <h1>🏛️ MPLADS INTELLIGENCE</h1>
            <p>""" + subtitle + """</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        hero = find_asset("hero.jpg")
        if hero:
            st.image(str(hero), use_container_width=True)
        else:
            st.warning("Vidhana Soudha image not found. Check hero.jpg.")


def render_leadership():

    st.markdown(
        "<div class='section-kicker'>Leadership & public administration</div>",
        unsafe_allow_html=True
    )

    a, b, c = st.columns([1, 1, 2.8])

    with a:
        photo = find_asset("cm.jpg")
        if photo:
            st.image(str(photo), use_container_width=True)
        else:
            st.warning("Missing cm.jpg")

        st.markdown(
            "<div class='leader-name'>D. K. Shivakumar</div>"
            "<div class='leader-role'>Chief Minister of Karnataka</div>",
            unsafe_allow_html=True
        )

    with b:
        photo = find_asset("minister.jpg")
        if photo:
            st.image(str(photo), use_container_width=True)
        else:
            st.warning("Missing minister.jpg")

        st.markdown(
            "<div class='leader-name'>Satish Jarkiholi</div>"
            "<div class='leader-role'>Minister for Public Works Department</div>",
            unsafe_allow_html=True
        )

    with c:
        st.markdown("""
        <div class="info-strip">
            <b>Public infrastructure monitoring</b><br>
            Track recommendations, sanctions, completion records,
            financial indicators and field-review signals.
        </div>
        """, unsafe_allow_html=True)


def render_gallery():

    st.markdown(
        "<div class='section-kicker'>Infrastructure development gallery</div>",
        unsafe_allow_html=True
    )

    items = [
        ("National and state highways", "g1.jpg"),
        ("Rural road development", "g2.jpg"),
        ("Bridges and connectivity", "g3.jpg"),
        ("Government school buildings", "g4.jpg"),
        ("Healthcare infrastructure", "g5.jpg"),
        ("Road construction activity", "g6.jpg"),
        ("Bridge construction", "g7.jpg"),
        ("Road widening projects", "g8.jpg"),
        ("Infrastructure site inspection", "g9.jpg")
    ]

    for start in range(0, len(items), 3):
        cols = st.columns(3)

        for col, (title, filename) in zip(
            cols, items[start:start + 3]
        ):
            with col:
                photo = find_asset(filename)

                if photo:
                    st.image(
                        str(photo),
                        caption=title,
                        use_container_width=True
                    )
                else:
                    st.error(
                        f"Image not found: {filename}. "
                        "Upload it into your GitHub repository."
                    )

    st.caption(
        "Representative infrastructure photographs; "
        "not project-specific completion evidence."
    )

# ============================================================
# 8. MODULE: OVERVIEW
# ============================================================

if page == "Overview":

    render_header()
    render_leadership()

    st.markdown(
        "<div class='section-kicker'>At a glance</div>",
        unsafe_allow_html=True
    )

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

        counts = (
            df["PROJECT_STAGE"]
            .value_counts()
            .rename_axis("Stage")
            .to_frame("Records")
        )

        st.bar_chart(counts)

    with right:
        st.subheader("Top constituencies")

        if "CONSTITUENCY" in df.columns:

            counts = (
                df["CONSTITUENCY"]
                .fillna("Unknown")
                .value_counts()
                .head(12)
                .rename_axis("Constituency")
                .to_frame("Records")
            )

            st.bar_chart(counts)

    st.subheader("Priority review queue")
    st.dataframe(
        project_table(priority, id_col),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Delay and anomaly flags are rule-based screening signals, "
        "not proof of wrongdoing."
    )

    render_gallery()


# ============================================================
# 9. MODULE: PROJECT EXPLORER
# ============================================================

elif page == "Project Explorer":

    st.title("Project Explorer")
    st.caption("Search, filter and export project lifecycle records.")

    query = st.text_input(
        "Search project ID, description, MP or constituency"
    )

    a, b, c = st.columns(3)

    constituencies = (
        ["All"] + sorted(
            df["CONSTITUENCY"].dropna().astype(str).unique()
        )
        if "CONSTITUENCY" in df.columns
        else ["All"]
    )

    con_sel = a.selectbox("Constituency", constituencies)

    stage_sel = b.selectbox(
        "Stage",
        ["All"] + sorted(df["PROJECT_STAGE"].dropna().astype(str).unique())
    )

    review_sel = c.selectbox(
        "Review status",
        [
            "All",
            "Delay risk",
            "Anomaly flag",
            "High risk",
            "No flags"
        ]
    )

    filtered = df.copy()

    if query:
        search_cols = [
            col for col in [
                id_col,
                "WORK_DESCRIPTION",
                "MP_NAME",
                "CONSTITUENCY"
            ]
            if col in filtered.columns
        ]

        mask = pd.Series(False, index=filtered.index)

        for col in search_cols:
            mask |= filtered[col].astype(str).str.contains(
                query,
                case=False,
                na=False
            )

        filtered = filtered[mask]

    if con_sel != "All":
        filtered = filtered[
            filtered["CONSTITUENCY"].astype(str) == con_sel
        ]

    if stage_sel != "All":
        filtered = filtered[
            filtered["PROJECT_STAGE"].astype(str) == stage_sel
        ]

    if review_sel == "Delay risk":
        filtered = filtered[filtered["DELAY_RISK"]]

    elif review_sel == "Anomaly flag":
        filtered = filtered[filtered["ANOMALY_FLAG"]]

    elif review_sel == "High risk":
        filtered = filtered[filtered["RISK_LEVEL"] == "High"]

    elif review_sel == "No flags":
        filtered = filtered[
            ~(filtered["DELAY_RISK"] | filtered["ANOMALY_FLAG"])
        ]

    st.metric("Matching records", f"{len(filtered):,}")

    st.dataframe(
        project_table(filtered, id_col),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download filtered projects CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        "mplads_filtered_projects.csv",
        "text/csv"
    )


# ============================================================
# 10. MODULE: FINANCIAL INTELLIGENCE
# ============================================================

elif page == "Financial Intelligence":

    st.title("Financial Intelligence")

    a, b, c = st.columns(3)

    a.metric("Recommended", money_cr(recommended_amount))
    b.metric("Sanctioned", money_cr(sanctioned_amount))
    c.metric("Actual expenditure", money_cr(actual_amount))

    amounts = {
        "Recommended": recommended_amount / 1e7,
        "Sanctioned": sanctioned_amount / 1e7,
        "Actual": actual_amount / 1e7
    }

    st.subheader("Recorded financial amounts (₹ crore)")
    st.bar_chart(
        pd.DataFrame.from_dict(
            amounts,
            orient="index",
            columns=["Amount"]
        )
    )

    if (
        "WORK_CATEGORY" in df.columns
        and "SANCTION_AMOUNT" in df.columns
    ):

        st.subheader("Sanction amount by work category")

        cat = (
            df.groupby("WORK_CATEGORY")["SANCTION_AMOUNT"]
            .sum()
            .sort_values(ascending=False)
            .head(15)
            / 1e7
        )

        st.bar_chart(cat)

    st.info(
        "Totals reflect values in the loaded lifecycle records. "
        "Review duplicate IDs and source exports before treating "
        "totals as unique-project expenditure."
    )


# ============================================================
# 11. MODULE: AI INVESTIGATION
# ============================================================

elif page == "AI Investigation":

    st.title("AI Investigation & Review")

    a, b, c = st.columns(3)

    a.metric("Anomaly flags", int(df["ANOMALY_FLAG"].sum()))
    b.metric("Delay screening flags", int(df["DELAY_RISK"].sum()))
    c.metric("Records for review", len(priority))

    st.warning(
        "These are explainable screening rules, not a trained "
        "fraud model or a finding of misconduct."
    )

    review = df[
        df["ANOMALY_FLAG"] | df["DELAY_RISK"]
    ]

    st.dataframe(
        review[
            [
                col for col in [
                    id_col,
                    "WORK_DESCRIPTION",
                    "CONSTITUENCY",
                    "SANCTION_AMOUNT",
                    "RISK_REASON",
                    "ANOMALY_REASON"
                ]
                if col in review.columns
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 12. MODULE: KARNATAKA INSIGHTS
# ============================================================

elif page == "Karnataka Insights":

    st.title("Karnataka Development Insights")

    if "CONSTITUENCY" in df.columns:

        stats = (
            df.groupby("CONSTITUENCY", dropna=False)
            .size()
            .reset_index(name="Records")
            .sort_values("Records", ascending=False)
        )

        st.dataframe(
            stats,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Constituency-wise project records")
        st.bar_chart(
            stats.head(20).set_index("CONSTITUENCY")
        )

    else:
        st.warning("Constituency column is not available.")

    st.info(
        "A district-level map requires verified district attribution. "
        "Constituency names are not converted into guessed coordinates."
    )


# ============================================================
# 13. MODULE: REPORTS CENTRE
# ============================================================

elif page == "Reports Centre":

    st.title("Reports Centre")

    st.download_button(
        "Download full monitoring dataset",
        df.to_csv(index=False).encode(),
        "mplads_monitoring_dataset.csv",
        "text/csv"
    )

    st.download_button(
        "Download review queue",
        priority.to_csv(index=False).encode(),
        "mplads_review_queue.csv",
        "text/csv"
    )

    pdf = make_pdf_report(
        "MPLADS Monitoring Summary",
        [
            f"Generated: {datetime.now():%d %b %Y %H:%M}",
            f"Project records: {len(df):,}",
            f"Sanctioned records: {sanctioned_count:,}",
            f"Completed records: {completed_count:,}",
            f"Delay screening flags: {int(df.DELAY_RISK.sum()):,}",
            f"Anomaly screening flags: {int(df.ANOMALY_FLAG.sum()):,}"
        ],
        project_table(df, id_col, 35)
    )

    if pdf:
        st.download_button(
            "Download PDF summary",
            pdf.getvalue(),
            "mplads_summary.pdf",
            "application/pdf"
        )
    else:
        st.warning("PDF library unavailable. CSV exports remain available.")


# ============================================================
# 14. MODULE: AI PROGRESS DETECTION
# ============================================================

elif page == "1. AI Progress Detection":

    st.title("AI Progress Detection")

    st.info(
        "Physical progress is recorded from dated field inspections. "
        "This version does not invent progress percentages from images."
    )

    choices = (
        df[id_col]
        .astype(str)
        .drop_duplicates()
        .head(3000)
        .tolist()
    )

    pid = st.selectbox("Select project ID", choices)

    progress = st.slider(
        "Verified physical progress (%)",
        0,
        100,
        0,
        5
    )

    notes = st.text_area("Inspection notes / evidence")

    photo = st.file_uploader(
        "Optional inspection photograph",
        type=["jpg", "jpeg", "png"],
        key="progress_photo"
    )

    if st.button("Save progress inspection"):

        photo_hash = (
            hashlib.sha256(photo.getvalue()).hexdigest()
            if photo else ""
        )

        with sqlite3.connect(DB_PATH) as con:
            con.execute(
                """
                INSERT INTO inspections
                (created_at,project_id,progress,notes,photo_hash)
                VALUES (?,?,?,?,?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    pid,
                    progress,
                    notes,
                    photo_hash
                )
            )

        st.success("Inspection saved in the application database.")

    with sqlite3.connect(DB_PATH) as con:
        history = pd.read_sql_query(
            """
            SELECT * FROM inspections
            WHERE project_id=?
            ORDER BY created_at
            """,
            con,
            params=(pid,)
        )

    if not history.empty:

        st.line_chart(
            history.set_index("created_at")["progress"]
        )

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.caption("No inspection history recorded for this project yet.")


# ============================================================
# 15. MODULE: IMAGE COMPARISON
# ============================================================

elif page == "2. Image Comparison":

    st.title("Before / After Image Comparison")

    before = st.file_uploader(
        "Earlier site photograph",
        type=["jpg", "jpeg", "png"],
        key="before"
    )

    after = st.file_uploader(
        "Later site photograph",
        type=["jpg", "jpeg", "png"],
        key="after"
    )

    if before and after:

        image1 = Image.open(before).convert("RGB")
        image2 = Image.open(after).convert("RGB")

        a, b = st.columns(2)

        a.image(
            image1,
            caption="Earlier image",
            use_container_width=True
        )

        b.image(
            image2,
            caption="Later image",
            use_container_width=True
        )

        st.caption(
            "Images are resized for pixel-level comparison. "
            "This does not establish construction progress."
        )

        image1 = image1.resize((256, 256))
        image2 = image2.resize((256, 256))

        diff = ImageChops.difference(image1, image2)

        score = sum(
            ImageStat.Stat(diff).mean
        ) / 3

        st.metric(
            "Average pixel difference (0–255)",
            f"{score:.1f}"
        )

        st.image(
            diff,
            caption="Visual difference map",
            use_container_width=True
        )

        st.info(
            "Lighting, camera angle and weather affect this score. "
            "Human review is required."
        )


# ============================================================
# 16. MODULE: QUALITY SCREENING
# ============================================================

elif page == "3. Quality Screening":

    st.title("Construction Image Quality Screening")

    st.warning(
        "This checks image sharpness only. It is not a trained "
        "crack or structural-defect detector."
    )

    img = st.file_uploader(
        "Upload construction photograph",
        type=["jpg", "jpeg", "png"],
        key="quality_img"
    )

    if img:

        image = Image.open(img).convert("L")

        st.image(
            img,
            caption="Uploaded inspection image",
            use_container_width=True
        )

        edges = image.filter(ImageFilter.FIND_EDGES)
        sharpness = ImageStat.Stat(edges).mean[0]

        st.metric(
            "Image edge-detail indicator",
            f"{sharpness:.2f}"
        )

        if sharpness < 12:
            st.warning(
                "The image may lack detail. Capture a clearer photograph."
            )
        else:
            st.success(
                "The image contains measurable edge detail. "
                "This does not certify construction quality."
            )

        st.text_area(
            "Reviewer defect observations",
            placeholder="Record visible cracks, damage or incomplete work."
        )


# ============================================================
# 17. MODULE: GPS VERIFICATION
# ============================================================

elif page == "4. GPS Verification":

    st.title("GPS Location Verification")

    st.caption(
        "Compare registered project coordinates with field/photo coordinates."
    )

    a, b = st.columns(2)

    with a:
        st.subheader("Registered project location")

        lat1 = st.number_input(
            "Project latitude",
            -90.0, 90.0, 12.9716,
            format="%.6f"
        )

        lon1 = st.number_input(
            "Project longitude",
            -180.0, 180.0, 77.5946,
            format="%.6f"
        )

    with b:
        st.subheader("Field/photo location")

        lat2 = st.number_input(
            "Photo latitude",
            -90.0, 90.0, 12.9716,
            format="%.6f"
        )

        lon2 = st.number_input(
            "Photo longitude",
            -180.0, 180.0, 77.5946,
            format="%.6f"
        )

    threshold = st.slider(
        "Allowed distance (metres)",
        25, 2000, 250
    )

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    aa = (
        math.sin(dp / 2) ** 2
        + math.cos(p1)
        * math.cos(p2)
        * math.sin(dl / 2) ** 2
    )

    distance = (
        2 * 6371000 * math.asin(math.sqrt(aa))
    )

    st.metric(
        "Distance between coordinates",
        f"{distance:.1f} m"
    )

    if distance <= threshold:
        st.success("Within configured distance threshold.")
    else:
        st.error(
            "Outside configured distance threshold. "
            "Manual verification required."
        )

    st.caption(
        "This checks only the coordinates entered, not their authenticity."
    )


# ============================================================
# 18. MODULE: GIS PROJECT MAP
# ============================================================

elif page == "5. GIS Project Map":

    st.title("GIS Project Map")

    st.info(
        "The map uses actual latitude and longitude columns if they exist. "
        "It will not invent project coordinates from constituency names."
    )

    lat_col = next(
        (
            c for c in [
                "LATITUDE",
                "Latitude",
                "latitude",
                "PROJECT_LATITUDE"
            ]
            if c in df.columns
        ),
        None
    )

    lon_col = next(
        (
            c for c in [
                "LONGITUDE",
                "Longitude",
                "longitude",
                "PROJECT_LONGITUDE"
            ]
            if c in df.columns
        ),
        None
    )

    if lat_col and lon_col:

        map_df = df[[lat_col, lon_col]].copy()

        map_df[lat_col] = pd.to_numeric(
            map_df[lat_col],
            errors="coerce"
        )

        map_df[lon_col] = pd.to_numeric(
            map_df[lon_col],
            errors="coerce"
        )

        map_df = map_df.dropna()

        map_df = map_df.rename(
            columns={
                lat_col: "latitude",
                lon_col: "longitude"
            }
        )

        map_df = map_df[
            map_df["latitude"].between(-90, 90)
            & map_df["longitude"].between(-180, 180)
        ]

        if not map_df.empty:
            st.metric("Projects with coordinates", len(map_df))
            st.map(map_df)
        else:
            st.warning("Coordinate columns exist, but contain no valid locations.")

    else:

        st.warning(
            "Your current lifecycle CSVs do not provide project latitude "
            "and longitude columns. Upload a verified project-coordinate "
            "CSV before displaying project pins."
        )

    if "CONSTITUENCY" in df.columns:

        st.subheader("Available constituency records")

        st.dataframe(
            df["CONSTITUENCY"]
            .value_counts()
            .rename_axis("Constituency")
            .reset_index(name="Project records"),
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 19. MODULE: DELAY RISK PREDICTION
# ============================================================

elif page == "6. Delay Risk Prediction":

    st.title("Delay Risk Screening")

    st.info(
        "Transparent rule-based screening. Reliable prediction requires "
        "planned completion dates and historical progress data."
    )

    st.metric(
        "Records flagged by current rules",
        int(df["DELAY_RISK"].sum())
    )

    risk = df[df["DELAY_RISK"]]

    st.dataframe(
        project_table(risk, id_col),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download delay review queue",
        risk.to_csv(index=False).encode(),
        "mplads_delay_review.csv",
        "text/csv"
    )


# ============================================================
# 20. MODULE: BUDGET UTILIZATION
# ============================================================

elif page == "7. Budget Utilization":

    st.title("Budget Utilization Monitoring")

    a, b, c = st.columns(3)

    a.metric("Recommended", money_cr(recommended_amount))
    b.metric("Sanctioned", money_cr(sanctioned_amount))
    c.metric("Actual", money_cr(actual_amount))

    if (
        "SANCTION_AMOUNT" in df.columns
        and "ACTUAL_AMOUNT" in df.columns
    ):

        budget = df.copy()

        budget["UTILIZATION_PCT"] = budget.apply(
            lambda row: (
                row["ACTUAL_AMOUNT"]
                / row["SANCTION_AMOUNT"] * 100
            )
            if row["SANCTION_AMOUNT"] > 0
            else None,
            axis=1
        )

        st.subheader("Actual amount / sanction amount (%)")

        valid = budget.dropna(
            subset=["UTILIZATION_PCT"]
        )

        if not valid.empty:
            st.bar_chart(
                valid["UTILIZATION_PCT"]
                .clip(upper=200)
                .reset_index(drop=True)
            )

        st.dataframe(
            project_table(
                budget.sort_values(
                    "UTILIZATION_PCT",
                    ascending=False
                ),
                id_col
            ),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Utilization is calculated where both amounts are present "
        "and sanction is positive. It is not proof of payment."
    )


# ============================================================
# 21. MODULE: DATA ASSISTANT
# ============================================================

elif page == "8. AI Data Assistant":

    st.title("MPLADS Data Assistant")

    question = st.text_input(
        "Ask about the loaded dataset",
        placeholder="Example: Which constituency has the most projects?"
    )

    if question:

        q = question.lower()

        if "delay" in q or "risk" in q:

            st.write(
                f"Current delay screening flags: "
                f"**{int(df.DELAY_RISK.sum()):,}**"
            )

            st.dataframe(
                project_table(
                    df[df.DELAY_RISK].head(20),
                    id_col
                ),
                use_container_width=True,
                hide_index=True
            )

        elif "anomal" in q or "fraud" in q:

            st.write(
                f"Records flagged for anomaly review: "
                f"**{int(df.ANOMALY_FLAG.sum()):,}**"
            )

            st.dataframe(
                project_table(
                    df[df.ANOMALY_FLAG].head(20),
                    id_col
                ),
                use_container_width=True,
                hide_index=True
            )

        elif "complete" in q:

            st.write(
                f"Completed records: **{completed_count:,}**"
            )

        elif "sanction" in q:

            st.write(
                f"Sanctioned records: **{sanctioned_count:,}**"
                f" · Amount: **{money_cr(sanctioned_amount)}**"
            )

        elif any(x in q for x in ["budget", "amount", "fund"]):

            st.write(
                f"Recommended: {money_cr(recommended_amount)} · "
                f"Sanctioned: {money_cr(sanctioned_amount)} · "
                f"Actual: {money_cr(actual_amount)}"
            )

        elif "constituency" in q and "CONSTITUENCY" in df.columns:

            top = (
                df["CONSTITUENCY"]
                .value_counts()
                .head(10)
                .rename_axis("Constituency")
                .reset_index(name="Records")
            )

            st.dataframe(
                top,
                use_container_width=True,
                hide_index=True
            )

        elif any(x in q for x in ["how many", "total", "project"]):

            st.write(
                f"Loaded project records: **{len(df):,}**"
            )

        else:

            st.info(
                "This local assistant answers dataset questions about "
                "counts, completion, sanctions, budget, constituencies, "
                "delay flags and anomaly flags. It does not call an "
                "external generative AI service."
            )


# ============================================================
# 22. MODULE: AUTOMATED REPORTS
# ============================================================

elif page == "9. Automated Reports":

    st.title("Automated Project Reports")

    selected = df.copy()

    if "CONSTITUENCY" in df.columns:

        constituency = st.selectbox(
            "Report constituency",
            ["All"] + sorted(
                df["CONSTITUENCY"].dropna().astype(str).unique()
            )
        )

        if constituency != "All":
            selected = selected[
                selected["CONSTITUENCY"].astype(str) == constituency
            ]

    st.write(f"Report scope: **{len(selected):,} records**")

    columns = [
        col for col in [
            id_col,
            "WORK_DESCRIPTION",
            "CONSTITUENCY",
            "MP_NAME",
            "PROJECT_STAGE",
            "SANCTION_AMOUNT",
            "ACTUAL_AMOUNT",
            "RISK_REASON"
        ]
        if col in selected.columns
    ]

    st.download_button(
        "Generate project CSV report",
        selected[columns].to_csv(index=False).encode(),
        "mplads_project_report.csv",
        "text/csv"
    )

    pdf = make_pdf_report(
        "MPLADS Project Report",
        [
            f"Generated: {datetime.now()}",
            f"Records in scope: {len(selected)}",
            f"Completed records: {completed_count}"
        ],
        selected[columns]
    )

    if pdf:
        st.download_button(
            "Generate PDF report",
            pdf.getvalue(),
            "mplads_project_report.pdf",
            "application/pdf"
        )


# ============================================================
# 23. MODULE: FRAUD & ANOMALY SCREENING
# ============================================================

elif page == "10. Fraud & Anomaly Screening":

    st.title("Fraud & Anomaly Screening")

    st.warning(
        "Automated flags identify records for human review only. "
        "They do not establish fraud, corruption or misconduct."
    )

    flagged = df[df["ANOMALY_FLAG"]]

    st.metric("Anomaly-screened records", len(flagged))

    show = [
        col for col in [
            id_col,
            "WORK_DESCRIPTION",
            "CONSTITUENCY",
            "SANCTION_AMOUNT",
            "ANOMALY_REASON"
        ]
        if col in flagged.columns
    ]

    st.dataframe(
        flagged[show],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Export anomaly review queue",
        flagged.to_csv(index=False).encode(),
        "mplads_anomaly_review.csv",
        "text/csv"
    )


# ============================================================
# 24. MODULE: CITIZEN FEEDBACK
# ============================================================

elif page == "11. Citizen Feedback":

    st.title("Citizen Feedback & Complaints")

    st.caption(
        "Demonstration feedback module. Public deployment requires "
        "authentication, privacy notice and secure hosting."
    )

    with st.form("feedback_form"):

        pid = st.text_input("Project ID / recommendation ID")
        constituency = st.text_input("Constituency")

        category = st.selectbox(
            "Issue category",
            [
                "Incomplete work",
                "Quality concern",
                "Project not found",
                "Safety concern",
                "Other"
            ]
        )

        description = st.text_area(
            "Describe the issue",
            max_chars=2000
        )

        contact = st.text_input("Contact (optional)")

        submitted = st.form_submit_button("Submit feedback")

    if submitted:

        if not pid.strip() or not description.strip():

            st.error(
                "Project ID and issue description are required."
            )

        else:

            with sqlite3.connect(DB_PATH) as con:

                con.execute(
                    """
                    INSERT INTO feedback
                    (created_at,project_id,constituency,category,description,contact)
                    VALUES (?,?,?,?,?,?)
                    """,
                    (
                        datetime.now().isoformat(timespec="seconds"),
                        pid,
                        constituency,
                        category,
                        description,
                        contact
                    )
                )

            st.success(
                "Feedback recorded in the local application database."
            )

    with sqlite3.connect(DB_PATH) as con:

        feedback = pd.read_sql_query(
            """
            SELECT id,created_at,project_id,constituency,
                   category,description,status
            FROM feedback
            ORDER BY id DESC
            """,
            con
        )

    st.subheader("Submitted feedback")

    st.dataframe(
        feedback,
        use_container_width=True,
        hide_index=True
    )

    if not feedback.empty:

        chosen = st.selectbox(
            "Update complaint status",
            feedback["id"].tolist()
        )

        new_status = st.selectbox(
            "New status",
            ["Submitted", "Under Review", "Resolved", "Closed"]
        )

        if st.button("Update status"):

            with sqlite3.connect(DB_PATH) as con:

                con.execute(
                    "UPDATE feedback SET status=? WHERE id=?",
                    (new_status, int(chosen))
                )

            st.success("Status updated.")


# ============================================================
# 25. MODULE: SMART ALERTS
# ============================================================

elif page == "12. Smart Alerts":

    st.title("Smart Alerts & Notifications")

    st.caption(
        "Creates local review alerts. External email/SMS delivery "
        "is not configured."
    )

    candidates = df[
        df["DELAY_RISK"] | df["ANOMALY_FLAG"]
    ]

    st.metric("Potential alert candidates", len(candidates))

    if st.button("Create alerts for current review queue"):

        created = 0

        for _, row in candidates.head(500).iterrows():

            reasons = "; ".join(
                x for x in [
                    str(row.get("RISK_REASON", "")).strip(),
                    str(row.get("ANOMALY_REASON", "")).strip()
                ]
                if x
            )

            save_alert(
                row[id_col],
                "Automated review",
                "Medium",
                reasons or "Requires manual review"
            )

            created += 1

        st.success(f"Created {created} local review alerts.")

    with sqlite3.connect(DB_PATH) as con:

        alerts = pd.read_sql_query(
            "SELECT * FROM alerts ORDER BY id DESC LIMIT 500",
            con
        )

    st.dataframe(
        alerts,
        use_container_width=True,
        hide_index=True
    )

    if not alerts.empty:

        alert_id = st.selectbox(
            "Acknowledge alert ID",
            alerts["id"].tolist()
        )

        if st.button("Acknowledge selected alert"):

            with sqlite3.connect(DB_PATH) as con:

                con.execute(
                    "UPDATE alerts SET acknowledged=1 WHERE id=?",
                    (int(alert_id),)
                )

            st.success("Alert acknowledged.")


# ============================================================
# 26. MODULE: EXPLAINABLE AI RISK ENGINE
# ============================================================

elif page == "13. Explainable AI Risk Engine":

    st.title("Explainable AI Risk Engine")

    st.caption(
        "Built-in transparent scoring from delay, duplicate "
        "and financial review indicators."
    )

    st.info(
        "This score prioritises human review. It is not a trained "
        "fraud predictor or a finding of misconduct."
    )

    high = int((df["RISK_LEVEL"] == "High").sum())
    medium = int((df["RISK_LEVEL"] == "Medium").sum())
    low = int((df["RISK_LEVEL"] == "Low").sum())

    a, b, c, d = st.columns(4)

    a.metric("High risk", f"{high:,}")
    b.metric("Medium risk", f"{medium:,}")
    c.metric("Low risk", f"{low:,}")
    d.metric("ML model", "Not used")

    st.subheader("Risk score distribution")

    st.bar_chart(
        df["RISK_SCORE"].value_counts().sort_index()
    )

    risk_filter = st.selectbox(
        "Risk level",
        ["All", "High", "Medium", "Low"]
    )

    view = (
        df
        if risk_filter == "All"
        else df[df["RISK_LEVEL"] == risk_filter]
    )

    show = [
        col for col in [
            id_col,
            "WORK_DESCRIPTION",
            "CONSTITUENCY",
            "PROJECT_STAGE",
            "RISK_SCORE",
            "RISK_LEVEL",
            "RISK_EVIDENCE"
        ]
        if col in view.columns
    ]

    view = view.sort_values(
        "RISK_SCORE",
        ascending=False
    )

    st.dataframe(
        view[show],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download risk-ranked review CSV",
        view.to_csv(index=False).encode(),
        "mplads_risk_ranked_review.csv",
        "text/csv"
    )


# ============================================================
# FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "MPLADS Intelligence · Karnataka"
)

st.sidebar.caption(
    "Verify automated flags using official records and field inspection."
)
