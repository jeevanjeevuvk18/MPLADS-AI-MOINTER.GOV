import os, io, re, sqlite3, math, hashlib
from datetime import datetime, date
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image, ImageChops, ImageStat, ExifTags
from risk_engine import run_risk_engine

# ============================================================
# MPLADS AI MONITOR - upgraded demonstration build
# Works with the three uploaded lifecycle CSVs or a combined CSV.
# AI outputs are screening/decision-support signals, not proof.
# ============================================================

st.set_page_config(page_title="MPLADS AI Monitoring Platform", page_icon="🏛️", layout="wide")

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "mplads_feedback.db"
DATA_FILES = {
    "recommended": BASE / "mplads_recommended.csv",
    "sanctioned": BASE / "mplads_sanctioned.csv",
    "completed": BASE / "mplads_completed.csv",
}
STATUS_COLORS = {"Recommended": "#64748b", "Sanctioned": "#2563eb", "Completed": "#16a34a"}

st.markdown("""
<style>
.stApp {
  background: radial-gradient(circle at 8% 8%, rgba(0,190,255,.16), transparent 28%),
              radial-gradient(circle at 92% 82%, rgba(0,220,190,.12), transparent 30%),
              linear-gradient(135deg,#061426 0%,#0a1d34 55%,#102944 100%);
  color:#eaf5ff;
}
.block-container {padding-top:1.4rem;padding-bottom:2.4rem;max-width:1550px}
h1,h2,h3,h4,p,label,[data-testid="stMarkdownContainer"] {color:#eaf5ff}
[data-testid="stMetric"] {background:linear-gradient(145deg,rgba(28,64,96,.88),rgba(10,30,52,.94));border:1px solid rgba(70,190,255,.28);padding:18px;border-radius:17px;box-shadow:0 12px 28px rgba(0,0,0,.22),inset 0 1px 1px rgba(255,255,255,.10)}
[data-testid="stMetricLabel"] {color:#a9c9e3 !important}
[data-testid="stMetricValue"] {color:#49dcff !important;font-weight:800}
section[data-testid="stSidebar"] {background:linear-gradient(180deg,#061528,#102d4b 58%,#07182b);border-right:1px solid rgba(60,190,255,.25)}
section[data-testid="stSidebar"] * {color:#edf7ff}
section[data-testid="stSidebar"] [role="radiogroup"] label {background:rgba(255,255,255,.045);border:1px solid rgba(90,190,255,.12);border-radius:10px;padding:7px;margin:3px 0}
div[data-testid="stDataFrame"] {border:1px solid rgba(70,180,255,.28);border-radius:12px;overflow:hidden}
.stButton>button,.stDownloadButton>button {background:linear-gradient(110deg,#087fc5,#05b9d5);color:white;border:1px solid rgba(100,220,255,.45);border-radius:10px;font-weight:700}
.hero {padding:22px 24px;border:1px solid rgba(95,205,255,.32);border-radius:18px;background:linear-gradient(110deg,rgba(8,34,60,.96),rgba(17,83,112,.88));box-shadow:0 16px 36px rgba(0,0,0,.28),inset 0 1px 1px rgba(255,255,255,.12);color:white;margin-bottom:18px}
.hero h1,.hero p {color:#f4fbff !important}
[data-testid="stVerticalBlockBorderWrapper"] {background:rgba(18,44,72,.45);border:1px solid rgba(75,180,235,.18);border-radius:16px}
hr {border-color:rgba(80,180,255,.22)}
@media(max-width:768px){.block-container{padding-left:1rem;padding-right:1rem}}
</style>
""", unsafe_allow_html=True)

def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()

def normalise_id(s):
    return s.astype(str).str.strip().replace({"nan": "", "None": ""})

def to_num(s):
    return pd.to_numeric(s, errors="coerce").fillna(0)

def parse_dates(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", dayfirst=True)
    return df

@st.cache_data(show_spinner=False)
def load_lifecycle_data(uploaded_files=None):
    """Load three lifecycle CSVs and join them by the official recommendation ID.

    Stage membership is derived from presence in each source file, not from
    amount fields (the recommendation export can contain a sanction amount
    even when a project is still pending).
    """
    frames = {}
    if uploaded_files:
        for name, f in uploaded_files.items():
            if f is not None:
                try:
                    f.seek(0)
                    frames[name] = pd.read_csv(f)
                except Exception:
                    pass
    for name, path in DATA_FILES.items():
        if name not in frames and path.exists():
            frames[name] = safe_read_csv(path)

    rec = frames.get("recommended", pd.DataFrame()).copy()
    san = frames.get("sanctioned", pd.DataFrame()).copy()
    com = frames.get("completed", pd.DataFrame()).copy()
    key = "WORK_RECOMMENDATION_DTL_ID"

    if all(x.empty for x in (rec, san, com)):
        combined = safe_read_csv(BASE / "MPLADS_Dashboard_Data.csv")
        if combined.empty:
            return pd.DataFrame(), {"recommended": rec, "sanctioned": san, "completed": com}
        return combined, {"recommended": rec, "sanctioned": san, "completed": com}

    for d in (rec, san, com):
        if key in d:
            d[key] = normalise_id(d[key])
            d.drop(d[d[key].eq("")].index, inplace=True)

    # Construct the union of IDs so records found in only one lifecycle export remain visible.
    id_frames = [d[[key]].drop_duplicates() for d in (rec, san, com) if key in d]
    if id_frames:
        base = pd.concat(id_frames, ignore_index=True).drop_duplicates(key)
    else:
        # Fallback for malformed files without the lifecycle key.
        base = rec.copy() if not rec.empty else (san.copy() if not san.empty else com.copy())
        base["_ROW_ID"] = range(len(base))
        return base, {"recommended": rec, "sanctioned": san, "completed": com}

    def attach_source(base_df, source_df, label):
        if source_df.empty or key not in source_df:
            return base_df
        source = source_df.drop_duplicates(key, keep="last").copy()
        # Keep common descriptive columns from recommended first; retain source-specific
        # values for amounts and dates with explicit suffixes.
        rename = {}
        for col in source.columns:
            if col == key:
                continue
            if col in base_df.columns:
                rename[col] = f"{col}_{label}"
        source = source.rename(columns=rename)
        return base_df.merge(source, on=key, how="left")

    # Recommended export is the descriptive base; enrich with other source files.
    if not rec.empty and key in rec:
        base = rec.drop_duplicates(key, keep="last").copy()
        # Add IDs that exist only in sanctioned/completed exports.
        all_ids = pd.concat(id_frames, ignore_index=True).drop_duplicates(key)
        missing = all_ids[~all_ids[key].isin(base[key])]
        if not missing.empty:
            base = pd.concat([base, missing], ignore_index=True, sort=False)
    base = attach_source(base, san, "SANCTIONED")
    base = attach_source(base, com, "COMPLETED")

    rec_ids = set(rec[key]) if key in rec else set()
    san_ids = set(san[key]) if key in san else set()
    com_ids = set(com[key]) if key in com else set()
    base["IS_RECOMMENDED"] = base[key].isin(rec_ids)
    base["IS_SANCTIONED"] = base[key].isin(san_ids)
    base["IS_COMPLETED"] = base[key].isin(com_ids)
    base["PROJECT_STAGE"] = "Not found in lifecycle exports"
    base.loc[base["IS_RECOMMENDED"], "PROJECT_STAGE"] = "Recommended"
    base.loc[base["IS_SANCTIONED"], "PROJECT_STAGE"] = "Sanctioned"
    base.loc[base["IS_COMPLETED"], "PROJECT_STAGE"] = "Completed"

    # Source-of-truth amounts: use each stage's own export, not duplicated columns
    # carried forward in another export.
    for col, source_col in [("SANCTION_AMOUNT", "SANCTION_AMOUNT_SANCTIONED"),
                            ("ACTUAL_AMOUNT", "ACTUAL_AMOUNT_COMPLETED")]:
        if source_col in base:
            base[col] = pd.to_numeric(base[source_col], errors="coerce")
    if "RECOMMENDED_AMOUNT" in base:
        base["RECOMMENDED_AMOUNT"] = pd.to_numeric(base["RECOMMENDED_AMOUNT"], errors="coerce")

    date_cols = [c for c in base.columns if c.endswith("DATE") or c in ["ACTUAL_END_DATE", "TENURE_START_DATE", "TENURE_END_DATE"]]
    for c in date_cols:
        base[c] = pd.to_datetime(base[c], errors="coerce", dayfirst=True)
    for c in ["RECOMMENDED_AMOUNT", "SANCTION_AMOUNT", "ACTUAL_AMOUNT", "Total_Amt"]:
        if c in base:
            base[c] = pd.to_numeric(base[c], errors="coerce").fillna(0)
    return base, {"recommended": rec, "sanctioned": san, "completed": com}

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, project_id TEXT,
            constituency TEXT, category TEXT, description TEXT, contact TEXT,
            status TEXT DEFAULT 'Submitted'
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, project_id TEXT,
            progress REAL, notes TEXT, photo_hash TEXT
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, project_id TEXT,
            alert_type TEXT, severity TEXT, message TEXT, acknowledged INTEGER DEFAULT 0
        )""")
init_db()

def money_cr(value):
    return f"₹{value/1e7:,.2f} Cr"

def getcol(df, name, default=None):
    return df[name] if name in df else pd.Series(default, index=df.index)

def project_id_col(df):
    for c in ["WORK_RECOMMENDATION_DTL_ID", "WORK_ID", "Sno"]:
        if c in df: return c
    return None

def add_risk_flags(df):
    d = df.copy()
    d["RISK_REASON"] = ""
    # Transparent rule-based screening, not trained prediction.
    stage = getcol(d, "PROJECT_STAGE", "Recommended").astype(str)
    if "RECOMMENDATION_DATE" in d:
        recdate = pd.to_datetime(d["RECOMMENDATION_DATE"], errors="coerce")
        age = (pd.Timestamp.today().normalize() - recdate).dt.days
        risk = (stage != "Completed") & recdate.notna() & (age > 365)
        d.loc[risk, "RISK_REASON"] += "Recommended over 12 months ago; "
    if "SANCTION_DATE" in d:
        sd = pd.to_datetime(d["SANCTION_DATE"], errors="coerce")
        age2 = (pd.Timestamp.today().normalize() - sd).dt.days
        risk2 = (stage == "Sanctioned") & sd.notna() & (age2 > 365)
        d.loc[risk2, "RISK_REASON"] += "Sanctioned over 12 months ago; "
    d["DELAY_RISK"] = d["RISK_REASON"].ne("")
    return d

def anomaly_screen(df):
    d = df.copy()
    amount_col = "SANCTION_AMOUNT" if "SANCTION_AMOUNT" in d else ("RECOMMENDED_AMOUNT" if "RECOMMENDED_AMOUNT" in d else None)
    d["ANOMALY_FLAG"] = False
    d["ANOMALY_REASON"] = ""
    if amount_col:
        vals = pd.to_numeric(d[amount_col], errors="coerce")
        valid = vals[vals > 0]
        if len(valid) >= 8:
            q1, q3 = valid.quantile(.25), valid.quantile(.75)
            upper = q3 + 1.5 * (q3-q1)
            mask = vals > upper
            d.loc[mask, "ANOMALY_FLAG"] = True
            d.loc[mask, "ANOMALY_REASON"] = f"{amount_col} above IQR screening threshold"
    idc = project_id_col(d)
    if idc:
        dup = d[idc].astype(str).duplicated(keep=False) & d[idc].notna()
        d.loc[dup, "ANOMALY_FLAG"] = True
        d.loc[dup, "ANOMALY_REASON"] += " Duplicate project identifier"
    return d

def make_pdf_report(title, summary, table_df):
    try:
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=landscape(A4), rightMargin=24, leftMargin=24, topMargin=24, bottomMargin=24)
        styles = getSampleStyleSheet()
        story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
        for line in summary: story.append(Paragraph(str(line), styles["BodyText"]))
        story.append(Spacer(1, 12))
        small = table_df.head(35).copy().fillna("")
        data = [list(map(str, small.columns))] + small.astype(str).values.tolist()
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#173b5e")),
                               ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                               ("GRID",(0,0),(-1,-1),.25,colors.grey),
                               ("FONTSIZE",(0,0),(-1,-1),7),
                               ("VALIGN",(0,0),(-1,-1),"TOP")]))
        story.append(t); doc.build(story); buf.seek(0); return buf
    except Exception as e:
        return None

# ---------------- Data loading ----------------
st.sidebar.title("🏛️ MPLADS AI Monitor")
st.sidebar.caption("Karnataka Public Development Monitoring")
st.sidebar.divider()
with st.sidebar.expander("Load / replace datasets", expanded=False):
    st.caption("Upload any of the lifecycle CSVs. Uploaded files are used for this session.")
    up_rec = st.file_uploader("Recommended CSV", type="csv", key="up_rec")
    up_san = st.file_uploader("Sanctioned CSV", type="csv", key="up_san")
    up_com = st.file_uploader("Completed CSV", type="csv", key="up_com")
uploads = {"recommended": up_rec, "sanctioned": up_san, "completed": up_com}
df, raw = load_lifecycle_data(uploads)
if df.empty:
    st.error("No project data found. Upload the recommended, sanctioned and completed CSV files in the sidebar.")
    st.stop()

df = add_risk_flags(df)
df = anomaly_screen(df)
df = run_risk_engine(df)
id_col = project_id_col(df)
if id_col is None:
    df["PROJECT_ID_DISPLAY"] = df.index.astype(str)
    id_col = "PROJECT_ID_DISPLAY"

for c in ["RECOMMENDED_AMOUNT", "SANCTION_AMOUNT", "ACTUAL_AMOUNT"]:
    if c in df: df[c] = to_num(df[c])

# Sidebar navigation: original six modules plus all 12 requested additions.
pages = [
    "Overview", "Project Explorer", "Financial Intelligence", "AI Investigation",
    "Karnataka Insights", "Reports Centre",
    "1. AI Progress Detection", "2. Image Comparison", "3. Quality Screening",
    "4. GPS Verification", "5. GIS Project Map", "6. Delay Risk Prediction",
    "7. Budget Utilization", "8. AI Data Assistant", "9. Automated Reports",
    "10. Fraud & Anomaly Screening", "11. Citizen Feedback", "12. Smart Alerts",
    "13. Explainable AI Risk Engine"
]
page = st.sidebar.radio("NAVIGATION", pages)
st.sidebar.divider()
st.sidebar.caption(f"Loaded project records: {len(df):,}")
st.sidebar.caption("AI flags are screening signals, not proof of wrongdoing.")

# Global helper columns
stage_counts = df.get("PROJECT_STAGE", pd.Series("Unknown", index=df.index)).value_counts()
recommended_amount = to_num(getcol(df, "RECOMMENDED_AMOUNT")).sum()
sanctioned_amount = to_num(getcol(df, "SANCTION_AMOUNT")).sum()
actual_amount = to_num(getcol(df, "ACTUAL_AMOUNT")).sum()
completed_count = int(getcol(df, "IS_COMPLETED", False).fillna(False).astype(bool).sum())
sanctioned_count = int(getcol(df, "IS_SANCTIONED", False).fillna(False).astype(bool).sum())
constituency_count = getcol(df, "CONSTITUENCY").nunique()

def project_table(data, max_rows=500):
    wanted = [c for c in [id_col, "WORK_DESCRIPTION", "CONSTITUENCY", "MP_NAME", "PROJECT_STAGE",
                          "RECOMMENDED_AMOUNT", "SANCTION_AMOUNT", "ACTUAL_AMOUNT", "RISK_REASON"] if c in data]
    return data[wanted].head(max_rows)

def save_alert(project, typ, severity, message):
    with sqlite3.connect(DB_PATH) as con:
        con.execute("INSERT INTO alerts(created_at,project_id,alert_type,severity,message) VALUES(?,?,?,?,?)",
                    (datetime.now().isoformat(timespec="seconds"), str(project), typ, severity, message))

# ---------------- Original module 1: Overview ----------------
if page == "Overview":
    st.markdown('<div class="hero"><h1>🏛️ Karnataka Public Development Portal</h1><p>MPLADS AI Monitor · Project lifecycle, financial intelligence and field monitoring</p></div>', unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    a.metric("Project records", f"{len(df):,}")
    b.metric("Constituencies", f"{constituency_count:,}")
    c.metric("Sanctioned", f"{sanctioned_count:,}")
    d.metric("Completed", f"{completed_count:,}")
    st.subheader("Financial overview")
    x,y,z = st.columns(3)
    x.metric("Recommended amount", money_cr(recommended_amount))
    y.metric("Sanction amount", money_cr(sanctioned_amount))
    z.metric("Actual expenditure", money_cr(actual_amount))
    left,right = st.columns(2)
    with left:
        counts = df.get("PROJECT_STAGE", pd.Series("Unknown", index=df.index)).value_counts().rename_axis("Stage").reset_index(name="Records")
        st.plotly_chart(px.pie(counts, names="Stage", values="Records", hole=.5, title="Project lifecycle distribution"), use_container_width=True)
    with right:
        if "CONSTITUENCY" in df:
            cc = df["CONSTITUENCY"].fillna("Unknown").value_counts().head(12).reset_index()
            cc.columns=["Constituency","Records"]
            st.plotly_chart(px.bar(cc, x="Records", y="Constituency", orientation="h", title="Top constituencies by records"), use_container_width=True)
    st.subheader("Priority review queue")
    priority = df[df["DELAY_RISK"] | df["ANOMALY_FLAG"]]
    st.dataframe(project_table(priority), use_container_width=True, hide_index=True)
    st.caption("Risk and anomaly indicators are transparent rules-based screening; verify source records before action.")

# ---------------- Original module 2: Project Explorer ----------------
elif page == "Project Explorer":
    st.title("Project Explorer")
    q = st.text_input("Search project ID, description, MP or constituency")
    col1,col2,col3 = st.columns(3)
    constituencies = ["All"] + sorted(df["CONSTITUENCY"].dropna().astype(str).unique()) if "CONSTITUENCY" in df else ["All"]
    con_sel = col1.selectbox("Constituency", constituencies)
    stage_sel = col2.selectbox("Stage", ["All","Recommended","Sanctioned","Completed"])
    risk_sel = col3.selectbox("Review", ["All","Delay risk","Anomaly flag","No flags"])
    f = df.copy()
    if q:
        cols = [c for c in [id_col,"WORK_DESCRIPTION","MP_NAME","CONSTITUENCY"] if c in f]
        mask = pd.Series(False,index=f.index)
        for c in cols: mask |= f[c].astype(str).str.contains(q,case=False,na=False)
        f=f[mask]
    if con_sel != "All": f=f[f["CONSTITUENCY"].astype(str)==con_sel]
    if stage_sel != "All": f=f[f["PROJECT_STAGE"]==stage_sel]
    if risk_sel=="Delay risk": f=f[f["DELAY_RISK"]]
    elif risk_sel=="Anomaly flag": f=f[f["ANOMALY_FLAG"]]
    elif risk_sel=="No flags": f=f[~(f["DELAY_RISK"]|f["ANOMALY_FLAG"])]
    st.metric("Matching records", f"{len(f):,}")
    st.dataframe(project_table(f), use_container_width=True, hide_index=True)
    st.download_button("Download filtered projects CSV", f.to_csv(index=False).encode(), "mplads_filtered_projects.csv","text/csv")

# ---------------- Original module 3: Financial Intelligence ----------------
elif page == "Financial Intelligence":
    st.title("Financial Intelligence")
    k1,k2,k3 = st.columns(3)
    k1.metric("Recommended",money_cr(recommended_amount))
    k2.metric("Sanctioned",money_cr(sanctioned_amount))
    k3.metric("Actual expenditure",money_cr(actual_amount))
    amount_cols=[c for c in ["RECOMMENDED_AMOUNT","SANCTION_AMOUNT","ACTUAL_AMOUNT"] if c in df]
    if amount_cols:
        sums=pd.DataFrame({"Financial measure":amount_cols,"Amount (₹ Cr)":[to_num(df[c]).sum()/1e7 for c in amount_cols]})
        st.plotly_chart(px.bar(sums,x="Financial measure",y="Amount (₹ Cr)",text_auto=".2f",title="Recorded financial amounts"),use_container_width=True)
    if "WORK_CATEGORY" in df and "SANCTION_AMOUNT" in df:
        cat=df.groupby("WORK_CATEGORY",dropna=False)["SANCTION_AMOUNT"].sum().reset_index()
        cat["Sanction (₹ Cr)"]=cat["SANCTION_AMOUNT"]/1e7
        st.plotly_chart(px.bar(cat.sort_values("Sanction (₹ Cr)",ascending=False).head(15),x="WORK_CATEGORY",y="Sanction (₹ Cr)",title="Sanction amount by work category"),use_container_width=True)
    st.info("Financial totals are sums of the available lifecycle records. Check for duplicate IDs and overlapping lifecycle records before treating totals as unique-project expenditure.")

# ---------------- Original module 4: AI Investigation ----------------
elif page == "AI Investigation":
    st.title("AI Investigation & Review")
    c1,c2,c3=st.columns(3)
    c1.metric("IQR anomaly flags",int(df["ANOMALY_FLAG"].sum()))
    c2.metric("Delay screening flags",int(df["DELAY_RISK"].sum()))
    c3.metric("Total records for review",int((df["ANOMALY_FLAG"]|df["DELAY_RISK"]).sum()))
    st.caption("These are explainable screening rules, not a trained fraud model or a finding of misconduct.")
    st.dataframe(df[df["ANOMALY_FLAG"]|df["DELAY_RISK"]][[c for c in [id_col,"WORK_DESCRIPTION","CONSTITUENCY","SANCTION_AMOUNT","RISK_REASON","ANOMALY_REASON"] if c in df]],use_container_width=True,hide_index=True)

# ---------------- Original module 5: Karnataka Insights ----------------
elif page == "Karnataka Insights":
    st.title("Karnataka Development Insights")
    if "CONSTITUENCY" in df:
        stats=df.groupby("CONSTITUENCY",dropna=False).agg(Records=(id_col,"count")).reset_index().sort_values("Records",ascending=False)
        st.dataframe(stats,use_container_width=True,hide_index=True)
        st.plotly_chart(px.bar(stats.head(20),x="CONSTITUENCY",y="Records",title="Constituency-wise project records"),use_container_width=True)
    else: st.warning("Constituency column not available.")
    st.info("A geographic map requires verified latitude/longitude. We do not infer coordinates from constituency names.")

# ---------------- Original module 6: Reports Centre ----------------
elif page == "Reports Centre":
    st.title("Reports Centre")
    st.write("Export current project dataset and screening queue.")
    st.download_button("Download full monitoring dataset (CSV)",df.to_csv(index=False).encode(),"mplads_monitoring_dataset.csv","text/csv")
    st.download_button("Download review queue (CSV)",df[df["ANOMALY_FLAG"]|df["DELAY_RISK"]].to_csv(index=False).encode(),"mplads_review_queue.csv","text/csv")
    pdf=make_pdf_report("MPLADS Monitoring Summary",
        [f"Generated: {datetime.now().strftime('%d %b %Y %H:%M')}",f"Project records: {len(df):,}",f"Sanctioned records: {sanctioned_count:,}",f"Completed records: {completed_count:,}",f"Delay screening flags: {int(df['DELAY_RISK'].sum()):,}",f"Anomaly screening flags: {int(df['ANOMALY_FLAG'].sum()):,}"],
        project_table(df,35))
    if pdf: st.download_button("Download PDF summary",pdf.getvalue(),"mplads_summary.pdf","application/pdf")
    else: st.warning("PDF library unavailable. CSV exports remain available.")

# ---------------- New 1: AI progress detection ----------------
elif page == "1. AI Progress Detection":
    st.title("1. AI Progress Detection")
    st.info("For a defensible demo, progress is recorded from dated field inspections. Image-only progress percentages are not invented.")
    choices=df[id_col].astype(str).drop_duplicates().head(2000).tolist()
    pid=st.selectbox("Select project ID",choices)
    progress=st.slider("Verified physical progress (%)",0,100,0,5)
    notes=st.text_area("Inspection notes / evidence")
    photo=st.file_uploader("Optional inspection photograph",type=["jpg","jpeg","png"])
    if st.button("Save progress inspection",type="primary"):
        h=hashlib.sha256(photo.getvalue()).hexdigest() if photo else ""
        with sqlite3.connect(DB_PATH) as con:
            con.execute("INSERT INTO inspections(created_at,project_id,progress,notes,photo_hash) VALUES(?,?,?,?,?)",
                        (datetime.now().isoformat(timespec="seconds"),pid,progress,notes,h))
        st.success("Inspection saved.")
    with sqlite3.connect(DB_PATH) as con: hist=pd.read_sql_query("SELECT * FROM inspections WHERE project_id=? ORDER BY created_at",(con),params=(pid,))
    if not hist.empty:
        st.plotly_chart(px.line(hist,x="created_at",y="progress",markers=True,title="Recorded inspection progress history"),use_container_width=True)
        st.dataframe(hist,use_container_width=True,hide_index=True)
    else: st.caption("No inspection history recorded for this project yet.")

# ---------------- New 2: Image comparison ----------------
elif page == "2. Image Comparison":
    st.title("2. Before / After Image Comparison")
    before=st.file_uploader("Earlier site photograph",type=["jpg","jpeg","png"],key="before")
    after=st.file_uploader("Later site photograph",type=["jpg","jpeg","png"],key="after")
    if before and after:
        im1=Image.open(before).convert("RGB"); im2=Image.open(after).convert("RGB")
        a,b=st.columns(2); a.image(im1,caption="Earlier image",use_container_width=True); b.image(im2,caption="Later image",use_container_width=True)
        st.caption("Images are resized for a simple pixel-level comparison. This does not establish construction progress.")
        size=(256,256); x=im1.resize(size); y=im2.resize(size)
        diff=ImageChops.difference(x,y)
        score=sum(ImageStat.Stat(diff).mean)/3
        st.metric("Average pixel difference (0–255)",f"{score:.1f}")
        st.image(diff,caption="Visual difference heatmap (brighter = more pixel difference)",use_container_width=True)
        st.info("Lighting, camera angle and weather can change this score. A human reviewer must assess actual work progress.")

# ---------------- New 3: Quality screening ----------------
elif page == "3. Quality Screening":
    st.title("3. Construction Image Quality Screening")
    st.warning("This first version checks image clarity and visual texture only. It is NOT a trained crack/structural-defect detector.")
    img=st.file_uploader("Upload construction photograph",type=["jpg","jpeg","png"])
    if img:
        im=Image.open(img).convert("L")
        st.image(img,caption="Uploaded inspection image",use_container_width=True)
        import numpy as np
        arr=np.asarray(im.resize((256,256)),dtype="float32")
        sharp=float(np.var(np.diff(arr,axis=0))+np.var(np.diff(arr,axis=1)))
        st.metric("Image sharpness indicator",f"{sharp:.1f}")
        if sharp < 150: st.warning("Image may be blurry or lack detail. Capture a clearer photograph.")
        else: st.success("Image has measurable detail. This does not certify construction quality.")
        st.text_area("Reviewer defect observations",placeholder="Record visible cracks, damage, incomplete work or other concerns.")

# ---------------- New 4: GPS verification ----------------
elif page == "4. GPS Verification":
    st.title("4. GPS Location Verification")
    st.caption("Enter registered project coordinates and photo/device coordinates. The tool calculates distance.")
    c1,c2=st.columns(2)
    with c1:
        st.subheader("Registered project location")
        lat1=st.number_input("Project latitude",min_value=-90.0,max_value=90.0,value=12.9716,format="%.6f")
        lon1=st.number_input("Project longitude",min_value=-180.0,max_value=180.0,value=77.5946,format="%.6f")
    with c2:
        st.subheader("Photograph / field location")
        lat2=st.number_input("Photo latitude",min_value=-90.0,max_value=90.0,value=12.9716,format="%.6f")
        lon2=st.number_input("Photo longitude",min_value=-180.0,max_value=180.0,value=77.5946,format="%.6f")
    threshold=st.slider("Allowed distance (metres)",25,2000,250)
    rad=6371000
    p1,p2=math.radians(lat1),math.radians(lat2)
    dp=math.radians(lat2-lat1); dl=math.radians(lon2-lon1)
    aa=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    distance=2*rad*math.asin(math.sqrt(aa))
    st.metric("Distance between coordinates",f"{distance:.1f} m")
    if distance<=threshold: st.success("Within configured distance threshold.")
    else: st.error("Outside configured distance threshold. Manual verification required.")
    st.caption("This verifies only the coordinates entered, not their authenticity. EXIF metadata can be missing or altered.")

# ---------------- New 5: Interactive Karnataka district choropleth ----------------
elif page == "5. GIS Project Map":
    st.title("5. Interactive Karnataka District Map")
    st.markdown("Explore Karnataka's district boundaries and MPLADS project distribution. Hover over a district for details; zoom and pan to explore.")

    import json
    import urllib.request

    GEOJSON_PATH = BASE / "karnataka_districts.geojson"
    GEOJSON_URLS = [
        "https://cdn.jsdelivr.net/gh/udit-001/india-maps-data@2884453/geojson/states/karnataka.geojson",
        "https://raw.githubusercontent.com/datameet/maps/master/Districts/karnataka.geojson",
    ]

    @st.cache_data(show_spinner=False, ttl=86400)
    def load_karnataka_geojson(local_path):
        # Prefer a locally uploaded GeoJSON; otherwise fetch a public district-boundary file.
        if Path(local_path).exists():
            with open(local_path, "r", encoding="utf-8") as f:
                return json.load(f), "Local karnataka_districts.geojson"
        last_error = None
        for url in GEOJSON_URLS:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "MPLADS-AI-Monitor/1.0"})
                with urllib.request.urlopen(req, timeout=20) as response:
                    geo = json.loads(response.read().decode("utf-8"))
                if geo.get("type") == "FeatureCollection" and geo.get("features"):
                    return geo, url
            except Exception as exc:
                last_error = str(exc)
        raise RuntimeError(f"Could not load Karnataka district boundaries. Add karnataka_districts.geojson beside app.py. Details: {last_error}")

    def clean_district_name(value):
        value = str(value or "").strip().lower()
        value = re.sub(r"[^a-z0-9]+", "", value)
        aliases = {
            "bangaloreurban": "bengaluruurban", "bangaloreurb": "bengaluruurban",
            "bangalorerural": "bengalururural", "bangalorerur": "bengalururural",
            "belgaum": "belagavi", "gulbarga": "kalaburagi", "bellary": "ballari",
            "bijapur": "vijayapura", "mysore": "mysuru", "tumkur": "tumakuru",
            "shimoga": "shivamogga", "chickmagalur": "chikkamagaluru",
            "chikmagalur": "chikkamagaluru", "chikballapur": "chikkaballapura",
            "uttarkannada": "uttarakannada", "northkannada": "uttarakannada",
            "southkannada": "dakshin kannada".replace(" ", ""),
            "chamarajnagar": "chamarajanagara", "chamrajnagar": "chamarajanagara",
        }
        return aliases.get(value, value)

    district_candidates = ["DISTRICT", "DISTRICT_NAME", "DISTRICTNAME", "DISTRICT_NM", "WORK_DISTRICT"]
    district_col = next((c for c in district_candidates if c in df.columns), None)
    map_df = df.copy()
    st.caption("Your source MPLADS exports do not include project GPS coordinates. District boundaries are shown from a public GeoJSON boundary dataset. Project counts are only coloured when a verified project-to-district mapping is supplied.")

    # District-level project attribution must come from verified records, never guessed from a constituency.
    district_upload = st.file_uploader(
        "Upload verified project-to-district CSV (optional)", type=["csv"], key="district_mapping_upload"
    )
    if district_upload is not None:
        try:
            lookup = pd.read_csv(district_upload)
            required = {"WORK_RECOMMENDATION_DTL_ID", "DISTRICT"}
            if not required.issubset(lookup.columns) or "WORK_RECOMMENDATION_DTL_ID" not in map_df.columns:
                st.error("CSV must contain WORK_RECOMMENDATION_DTL_ID and DISTRICT columns.")
            else:
                lookup = lookup[["WORK_RECOMMENDATION_DTL_ID", "DISTRICT"]].copy()
                lookup["WORK_RECOMMENDATION_DTL_ID"] = normalise_id(lookup["WORK_RECOMMENDATION_DTL_ID"])
                map_df["WORK_RECOMMENDATION_DTL_ID"] = normalise_id(map_df["WORK_RECOMMENDATION_DTL_ID"])
                map_df = map_df.drop(columns=[district_col], errors="ignore") if district_col else map_df
                map_df = map_df.merge(lookup.drop_duplicates("WORK_RECOMMENDATION_DTL_ID"), on="WORK_RECOMMENDATION_DTL_ID", how="left")
                district_col = "DISTRICT"
                st.success(f"Verified district mapping loaded: {map_df['DISTRICT'].notna().sum():,} project records matched.")
        except Exception as exc:
            st.error(f"Could not read district mapping CSV: {exc}")

    if district_col:
        map_df["DISTRICT_LABEL"] = map_df[district_col].astype(str).str.strip()
        map_df = map_df[map_df["DISTRICT_LABEL"].ne("") & map_df["DISTRICT_LABEL"].str.lower().ne("nan")].copy()
    else:
        map_df["DISTRICT_LABEL"] = ""

    try:
        geojson, geo_source = load_karnataka_geojson(str(GEOJSON_PATH))
        # Detect the district-name field used by the downloaded GeoJSON.
        prop_keys = list((geojson["features"][0].get("properties") or {}).keys())
        preferred = ["name", "dtname", "DISTRICT", "district", "DISTRICT_NAME", "NAME_2", "dt_name"]
        geo_name_key = next((k for k in preferred if k in prop_keys), None)
        if not geo_name_key:
            geo_name_key = next((k for k in prop_keys if "name" in k.lower() or "dist" in k.lower()), None)
        if not geo_name_key:
            raise ValueError(f"Cannot identify district-name property in GeoJSON. Properties: {prop_keys}")

        for feature in geojson["features"]:
            props = feature.setdefault("properties", {})
            props["_district_key"] = clean_district_name(props.get(geo_name_key, ""))
            props["_district_label"] = str(props.get(geo_name_key, "")).strip()

        district_summary = pd.DataFrame(columns=["DISTRICT_KEY", "DISTRICT", "TOTAL_PROJECTS", "RECOMMENDED", "SANCTIONED", "COMPLETED", "SANCTION_AMOUNT", "ACTUAL_AMOUNT"])
        if district_col and not map_df.empty:
            map_df["DISTRICT_KEY"] = map_df["DISTRICT_LABEL"].map(clean_district_name)
            district_summary = map_df.groupby("DISTRICT_KEY").agg(
                DISTRICT=("DISTRICT_LABEL", "first"),
                TOTAL_PROJECTS=(id_col, "nunique"),
                RECOMMENDED=("IS_RECOMMENDED", "sum"),
                SANCTIONED=("IS_SANCTIONED", "sum"),
                COMPLETED=("IS_COMPLETED", "sum"),
                SANCTION_AMOUNT=("SANCTION_AMOUNT", "sum"),
                ACTUAL_AMOUNT=("ACTUAL_AMOUNT", "sum"),
            ).reset_index()

        all_geo_names = [f.get("properties", {}).get("_district_label", "") for f in geojson["features"]]
        geo_keys = {f.get("properties", {}).get("_district_key", "") for f in geojson["features"]}
        # Keep every polygon visible; unmatched districts have null project counts rather than fabricated zeros.
        plot_df = pd.DataFrame({"DISTRICT_KEY": list(geo_keys)})
        plot_df = plot_df.merge(district_summary, on="DISTRICT_KEY", how="left")
        plot_df["MAP_VALUE"] = plot_df["TOTAL_PROJECTS"]
        plot_df["HOVER_PROJECTS"] = plot_df["TOTAL_PROJECTS"].apply(lambda x: "Not available" if pd.isna(x) else f"{int(x):,}")
        plot_df["DISTRICT_DISPLAY"] = plot_df["DISTRICT"].fillna(plot_df["DISTRICT_KEY"].str.title())

        if district_col and not district_summary.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("Districts with mapped projects", f"{district_summary['DISTRICT_KEY'].nunique():,}")
            c2.metric("Projects assigned to districts", f"{district_summary['TOTAL_PROJECTS'].sum():,}")
            c3.metric("Completed projects", f"{district_summary['COMPLETED'].sum():,}")
            color_title = "Projects mapped to district"
            hover_data = {"TOTAL_PROJECTS": True, "RECOMMENDED": True, "SANCTIONED": True, "COMPLETED": True, "SANCTION_AMOUNT": ":,.0f", "ACTUAL_AMOUNT": ":,.0f", "DISTRICT_KEY": False}
        else:
            st.warning("District boundaries are ready, but the project CSV has no district field. Upload a verified mapping CSV to colour the districts by project totals. The map will still display all district boundaries below.")
            color_title = "District project totals (data not yet supplied)"
            hover_data = {"DISTRICT_KEY": False}

        fig = px.choropleth(
            plot_df,
            geojson=geojson,
            locations="DISTRICT_KEY",
            featureidkey="properties._district_key",
            color="MAP_VALUE" if district_col and not district_summary.empty else None,
            color_continuous_scale="Tealgrn",
            hover_name="DISTRICT_DISPLAY",
            hover_data=hover_data,
            title="Karnataka — District-wise MPLADS Project Distribution",
        )
        fig.update_geos(fitbounds="locations", visible=False, showcountries=False, showcoastlines=False, showland=True, landcolor="#0b1d30", bgcolor="rgba(0,0,0,0)")
        fig.update_traces(marker_line_color="#b8d8e8", marker_line_width=1.15, opacity=0.88, showscale=bool(district_col and not district_summary.empty), colorbar_title="Projects")
        fig.update_layout(
            height=680, margin={"r": 5, "t": 65, "l": 5, "b": 5},
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#eaf5ff"}, title_font_size=20,
        )
        try:
            selected = st.plotly_chart(fig, use_container_width=True, key="karnataka_district_choropleth", on_select="rerun", selection_mode="points")
            selected_points = selected.selection.points if hasattr(selected, "selection") else []
            if selected_points:
                selected_key = selected_points[0].get("location")
                if selected_key and not district_summary.empty:
                    chosen = district_summary[district_summary["DISTRICT_KEY"].eq(selected_key)]
                    if not chosen.empty:
                        st.subheader(f"{chosen.iloc[0]['DISTRICT']} — project details")
                        st.dataframe(chosen, use_container_width=True, hide_index=True)
        except TypeError:
            st.plotly_chart(fig, use_container_width=True, key="karnataka_district_choropleth_fallback")

        st.caption(f"Boundary source: {geo_source}. District boundaries are geographic reference data; project attribution comes only from the supplied MPLADS district field or verified mapping CSV.")
        if not district_summary.empty:
            st.subheader("District-wise project summary")
            st.dataframe(district_summary.sort_values("TOTAL_PROJECTS", ascending=False), use_container_width=True, hide_index=True)
            st.download_button("Download district-wise summary CSV", district_summary.to_csv(index=False).encode("utf-8"), "mplads_district_summary.csv", "text/csv")
        else:
            st.info("To enable project-count colouring and district drill-down, upload a CSV with columns: WORK_RECOMMENDATION_DTL_ID,DISTRICT.")
    except Exception as exc:
        st.error(f"Karnataka district map could not be loaded: {exc}")
        st.markdown("Download the district boundary file and place it beside app.py using the exact filename `karnataka_districts.geojson`.")
        st.code("karnataka_districts.geojson", language="text")

# ---------------- New 6: Delay risk ----------------
elif page == "6. Delay Risk Prediction":
    st.title("6. Delay Risk Screening")
    st.info("This is a transparent rule-based risk screen, not a trained predictive model. Reliable prediction needs planned completion dates and historical progress.")
    st.metric("Records flagged by current rules",int(df["DELAY_RISK"].sum()))
    risk=df[df["DELAY_RISK"]]
    st.dataframe(project_table(risk),use_container_width=True,hide_index=True)
    st.download_button("Download delay review queue",risk.to_csv(index=False).encode(),"mplads_delay_review.csv","text/csv")

# ---------------- New 7: Budget ----------------
elif page == "7. Budget Utilization":
    st.title("7. Budget Utilization Monitoring")
    c1,c2,c3=st.columns(3)
    c1.metric("Recommended",money_cr(recommended_amount))
    c2.metric("Sanctioned",money_cr(sanctioned_amount))
    c3.metric("Actual",money_cr(actual_amount))
    if "SANCTION_AMOUNT" in df and "ACTUAL_AMOUNT" in df:
        bdf=df.copy()
        bdf["SANCTION_AMOUNT"]=to_num(bdf["SANCTION_AMOUNT"]); bdf["ACTUAL_AMOUNT"]=to_num(bdf["ACTUAL_AMOUNT"])
        bdf["UTILIZATION_PCT"]=bdf.apply(lambda r: (r["ACTUAL_AMOUNT"]/r["SANCTION_AMOUNT"]*100) if r["SANCTION_AMOUNT"]>0 else None,axis=1)
        st.plotly_chart(px.histogram(bdf.dropna(subset=["UTILIZATION_PCT"]),x="UTILIZATION_PCT",nbins=30,title="Actual amount / sanction amount (%)"),use_container_width=True)
        st.dataframe(project_table(bdf.sort_values("UTILIZATION_PCT",ascending=False)),use_container_width=True,hide_index=True)
    st.caption("Utilization is calculated only where both amounts are present and positive. It is not proof of fund release or payment.")

# ---------------- New 8: chatbot/data assistant ----------------
elif page == "8. AI Data Assistant":
    st.title("8. MPLADS Data Assistant")
    question=st.text_input("Ask about the loaded dataset",placeholder="Example: Which constituency has the most projects?")
    if question:
        q=question.lower()
        if "delay" in q or "risk" in q:
            st.write(f"Current delay screening flags: **{int(df['DELAY_RISK'].sum()):,}**")
            st.dataframe(project_table(df[df["DELAY_RISK"]].head(20)),use_container_width=True,hide_index=True)
        elif "anomal" in q or "fraud" in q:
            st.write(f"Records flagged for anomaly review: **{int(df['ANOMALY_FLAG'].sum()):,}**. Flags are not proof of fraud.")
            st.dataframe(project_table(df[df["ANOMALY_FLAG"]].head(20)),use_container_width=True,hide_index=True)
        elif "complete" in q:
            st.write(f"Completed records: **{completed_count:,}**")
        elif "sanction" in q:
            st.write(f"Sanctioned records: **{sanctioned_count:,}**; total recorded sanction amount: **{money_cr(sanctioned_amount)}**")
        elif "budget" in q or "amount" in q or "fund" in q:
            st.write(f"Recommended: {money_cr(recommended_amount)} · Sanctioned: {money_cr(sanctioned_amount)} · Actual amount recorded: {money_cr(actual_amount)}")
        elif "constituency" in q and "CONSTITUENCY" in df:
            top=df["CONSTITUENCY"].value_counts().head(10).rename_axis("Constituency").reset_index(name="Records")
            st.dataframe(top,use_container_width=True,hide_index=True)
        elif "how many" in q or "total" in q or "project" in q:
            st.write(f"Loaded project records: **{len(df):,}**")
            st.write("Use Project Explorer to filter by project ID, constituency, stage and review flag.")
        else:
            st.info("I can answer dataset questions about project counts, completion, sanctions, budget, constituencies, delay flags and anomaly flags. This demo assistant uses local data rules, not an external generative AI service.")

# ---------------- New 9: automated reports ----------------
elif page == "9. Automated Reports":
    st.title("9. Automated Project Reports")
    sel=df.copy()
    if "CONSTITUENCY" in df:
        con=st.selectbox("Report constituency",["All"]+sorted(df["CONSTITUENCY"].dropna().astype(str).unique()))
        if con!="All": sel=sel[sel["CONSTITUENCY"].astype(str)==con]
    st.write(f"Report scope: **{len(sel):,} records**")
    cols=[c for c in [id_col,"WORK_DESCRIPTION","CONSTITUENCY","MP_NAME","PROJECT_STAGE","SANCTION_AMOUNT","ACTUAL_AMOUNT","RISK_REASON"] if c in sel]
    st.download_button("Generate constituency/project CSV report",sel[cols].to_csv(index=False).encode(),"mplads_project_report.csv","text/csv")
    pdf=make_pdf_report("MPLADS Project Report",[f"Generated: {datetime.now()}",f"Records in scope: {len(sel)}",f"Completed records: {int(getcol(sel,'IS_COMPLETED',False).fillna(False).astype(bool).sum())}"],sel[cols])
    if pdf: st.download_button("Generate PDF report",pdf.getvalue(),"mplads_project_report.pdf","application/pdf")

# ---------------- New 10: anomaly screening ----------------
elif page == "10. Fraud & Anomaly Screening":
    st.title("10. Fraud & Anomaly Screening")
    st.warning("Automated flags identify records for human review only. They do not establish fraud, corruption or misconduct.")
    st.metric("Anomaly-screened records",int(df["ANOMALY_FLAG"].sum()))
    st.dataframe(df[df["ANOMALY_FLAG"]][[c for c in [id_col,"WORK_DESCRIPTION","CONSTITUENCY","SANCTION_AMOUNT","ANOMALY_REASON"] if c in df]],use_container_width=True,hide_index=True)
    st.download_button("Export anomaly review queue",df[df["ANOMALY_FLAG"]].to_csv(index=False).encode(),"mplads_anomaly_review.csv","text/csv")

# ---------------- New 11: citizen feedback ----------------
elif page == "11. Citizen Feedback":
    st.title("11. Citizen Feedback & Complaints")
    st.caption("Demonstration feedback form. For public deployment, add authentication, privacy notice, spam protection and secure hosting.")
    with st.form("feedback_form"):
        pid=st.text_input("Project ID / recommendation ID")
        constituency=st.text_input("Constituency")
        category=st.selectbox("Issue category",["Incomplete work","Quality concern","Project not found","Safety concern","Other"])
        desc=st.text_area("Describe the issue",max_chars=2000)
        contact=st.text_input("Contact (optional)")
        submitted=st.form_submit_button("Submit feedback")
    if submitted:
        if not pid.strip() or not desc.strip(): st.error("Project ID and issue description are required.")
        else:
            with sqlite3.connect(DB_PATH) as con:
                con.execute("INSERT INTO feedback(created_at,project_id,constituency,category,description,contact) VALUES(?,?,?,?,?,?)",
                            (datetime.now().isoformat(timespec="seconds"),pid,constituency,category,desc,contact))
            st.success("Feedback recorded in the local application database.")
    with sqlite3.connect(DB_PATH) as con: fb=pd.read_sql_query("SELECT id,created_at,project_id,constituency,category,description,status FROM feedback ORDER BY id DESC",con)
    st.subheader("Submitted feedback")
    st.dataframe(fb,use_container_width=True,hide_index=True)
    if not fb.empty:
        chosen=st.selectbox("Update complaint status",fb["id"].tolist())
        new_status=st.selectbox("New status",["Submitted","Under Review","Resolved","Closed"])
        if st.button("Update status"):
            with sqlite3.connect(DB_PATH) as con: con.execute("UPDATE feedback SET status=? WHERE id=?",(new_status,int(chosen)))
            st.success("Status updated. Refresh the page to view the change.")

# ---------------- New 12: alerts ----------------
elif page == "12. Smart Alerts":
    st.title("12. Smart Alerts & Notifications")
    st.caption("Create review alerts from transparent screening results. External email/SMS delivery is not configured in this demo.")
    candidates=df[df["DELAY_RISK"]|df["ANOMALY_FLAG"]]
    st.metric("Potential alert candidates",len(candidates))
    if st.button("Create alerts for current review queue",type="primary"):
        for _,r in candidates.head(500).iterrows():
            reasons="; ".join([str(r.get("RISK_REASON","")).strip(),str(r.get("ANOMALY_REASON","")).strip()]).strip("; ")
            save_alert(r[id_col],"Automated review","Medium",reasons or "Requires manual review")
        st.success(f"Created alerts for up to {min(len(candidates),500)} records.")
    with sqlite3.connect(DB_PATH) as con:
        alerts=pd.read_sql_query("SELECT * FROM alerts ORDER BY id DESC LIMIT 500",con)
    st.dataframe(alerts,use_container_width=True,hide_index=True)
    if not alerts.empty:
        alert_id=st.selectbox("Acknowledge alert ID",alerts["id"].tolist())
        if st.button("Acknowledge selected alert"):
            with sqlite3.connect(DB_PATH) as con: con.execute("UPDATE alerts SET acknowledged=1 WHERE id=?",(int(alert_id),))
            st.success("Alert acknowledged. Refresh to update the table.")

# ---------------- New 13: Explainable AI risk engine ----------------
elif page == "13. Explainable AI Risk Engine":
    st.title("13. Explainable AI Risk Engine")
    st.caption("Unsupervised Isolation Forest + transparent cost, duplicate, utilization and delay indicators. A risk score prioritises human review; it is not a finding of fraud.")
    ml_on = bool(df.attrs.get("ml_model_used", False))
    if ml_on:
        st.success("Isolation Forest model executed on the currently loaded dataset.")
    else:
        st.warning("Isolation Forest could not run in this environment or the dataset lacked sufficient numeric variation. Transparent evidence checks remain active.")
    high = int((df["RISK_LEVEL"] == "High").sum())
    medium = int((df["RISK_LEVEL"] == "Medium").sum())
    low = int((df["RISK_LEVEL"] == "Low").sum())
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("High risk", f"{high:,}")
    c2.metric("Medium risk", f"{medium:,}")
    c3.metric("Low risk", f"{low:,}")
    c4.metric("ML flagged", f"{int(df['ML_ANOMALY_FLAG'].sum()):,}")
    st.plotly_chart(px.histogram(df, x="RISK_SCORE", color="RISK_LEVEL", nbins=20, title="Explainable risk score distribution"), use_container_width=True)
    risk_filter = st.selectbox("Risk level", ["All", "High", "Medium", "Low"])
    view = df if risk_filter == "All" else df[df["RISK_LEVEL"] == risk_filter]
    show_cols = [c for c in [id_col, "WORK_DESCRIPTION", "CONSTITUENCY", "PROJECT_STAGE", "RISK_SCORE", "RISK_LEVEL", "RISK_EVIDENCE", "ML_ANOMALY_SCORE"] if c in view]
    st.dataframe(view[show_cols].sort_values("RISK_SCORE", ascending=False), use_container_width=True, hide_index=True)
    st.download_button("Download risk-ranked project review CSV", view.sort_values("RISK_SCORE", ascending=False).to_csv(index=False).encode("utf-8"), "mplads_risk_ranked_review.csv", "text/csv")


st.sidebar.divider()
st.sidebar.caption("MPLADS AI Monitor · Demonstration build")
st.sidebar.caption("Verify all flags with official records and field inspection.")
