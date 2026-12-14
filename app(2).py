import io, re, sqlite3, math, hashlib
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image, ImageChops, ImageStat

# ============================================================
# MPLADS INTELLIGENCE | Karnataka project monitoring
# Self-contained app: no risk_engine.py required.
# Risk indicators are decision-support screening signals only.
# ============================================================

st.set_page_config(page_title="MPLADS Intelligence | Karnataka", page_icon="🏛️", layout="wide", initial_sidebar_state="expanded")
BASE = Path(__file__).resolve().parent
ASSETS = BASE / "assets"
DB_PATH = BASE / "mplads_feedback.db"
DATA_FILES = {
    "recommended": BASE / "mplads_recommended.csv",
    "sanctioned": BASE / "mplads_sanctioned.csv",
    "completed": BASE / "mplads_completed.csv",
}

# Premium Karnataka-inspired palette
IVORY = "#F7F5EE"
PAPER = "#FFFEFA"
GREEN = "#173D32"
DARK_GREEN = "#102D25"
MID_GREEN = "#245744"
GOLD = "#C6A15B"
MUTED = "#68766E"
RED = "#B7473E"
BLUE = "#477C91"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');
:root {{ --ivory:{IVORY}; --green:{GREEN}; --dark:{DARK_GREEN}; --gold:{GOLD}; }}
.stApp {{ background:linear-gradient(180deg,#F7F5EE 0%,#F1F0E8 100%); color:{GREEN}; font-family:'DM Sans',sans-serif; }}
.block-container {{ max-width:1580px; padding-top:1.15rem; padding-bottom:2.5rem; }}
h1,h2,h3,h4 {{ color:{GREEN} !important; font-family:'DM Sans',sans-serif !important; letter-spacing:-.35px; }}
h1 {{ font-weight:800 !important; }}
p, label, [data-testid="stMarkdownContainer"] {{ color:{GREEN}; }}
[data-testid="stSidebar"] {{ background:linear-gradient(180deg,{DARK_GREEN} 0%,{GREEN} 62%,#214C3D 100%); border-right:3px solid {GOLD}; }}
[data-testid="stSidebar"] * {{ color:#F7F5EE !important; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ background:rgba(255,255,255,.055); border:1px solid rgba(255,255,255,.10); border-radius:9px; padding:7px 10px; margin:3px 0; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background:rgba(198,161,91,.20); border-color:{GOLD}; }}
[data-testid="stMetric"] {{ background:linear-gradient(145deg,#FFFEFA,#F1F0E7); border:1px solid #E2DDCE; border-left:4px solid {GOLD}; padding:16px 18px; border-radius:13px; box-shadow:0 5px 18px rgba(23,61,50,.055); }}
[data-testid="stMetricLabel"] {{ color:{MUTED} !important; font-weight:600; }}
[data-testid="stMetricValue"] {{ color:{GREEN} !important; font-weight:800; }}
[data-testid="stMetricDelta"] {{ color:{MID_GREEN} !important; }}
.stButton>button,.stDownloadButton>button {{ background:linear-gradient(110deg,{GREEN},{MID_GREEN}); color:white; border:1px solid {GOLD}; border-radius:9px; font-weight:700; padding:.48rem 1rem; }}
.stButton>button:hover,.stDownloadButton>button:hover {{ background:{DARK_GREEN}; color:white; border-color:{GOLD}; }}
[data-testid="stDataFrame"] {{ border:1px solid #DED9CA; border-radius:11px; overflow:hidden; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ background:rgba(255,254,250,.76); border:1px solid #E5E0D3; border-radius:14px; }}
hr {{ border-color:#DDD8C9; }}
.hero {{ background:linear-gradient(110deg,rgba(16,45,37,.97),rgba(36,87,68,.93)); border:1px solid rgba(198,161,91,.85); border-bottom:5px solid {GOLD}; border-radius:17px; padding:21px 24px; color:white; margin-bottom:18px; box-shadow:0 12px 28px rgba(16,45,37,.15); }}
.hero h1,.hero h2,.hero p,.hero span {{ color:#FFFDF5 !important; }}
.hero h1 {{ font-family:'Playfair Display',serif !important; font-size:clamp(1.65rem,3vw,2.45rem); margin:0 0 5px 0; }}
.hero p {{ margin:0; color:#E8E2D3 !important; font-size:.95rem; }}
.section-kicker {{ color:#92713A; font-size:.73rem; font-weight:800; letter-spacing:1.7px; text-transform:uppercase; margin-bottom:3px; }}
.info-strip {{ background:#E9EDE5; border-left:4px solid {GOLD}; padding:10px 14px; border-radius:8px; color:{GREEN}; margin:8px 0 15px; }}
.leader-card {{ background:#FFFEFA; border:1px solid #E4DECE; border-radius:12px; padding:9px; text-align:center; box-shadow:0 4px 14px rgba(23,61,50,.06); }}
.leader-name {{ font-weight:800; color:{GREEN}; font-size:.87rem; margin-top:6px; }}
.leader-role {{ color:{MUTED}; font-size:.72rem; }}
.photo-frame {{ border:1px solid rgba(198,161,91,.7); border-radius:12px; overflow:hidden; background:#E8E6DC; }}
.small-note {{ color:{MUTED}; font-size:.78rem; }}
@media(max-width:768px){{.block-container{{padding-left:1rem;padding-right:1rem}}}}
</style>
""", unsafe_allow_html=True)

# ---------------- Utilities and data ----------------
def safe_read_csv(path):
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return pd.DataFrame()

def normalise_id(s):
    return s.astype(str).str.strip().replace({"nan":"", "None":""})

def to_num(s):
    return pd.to_numeric(s, errors="coerce").fillna(0)

def getcol(df, name, default=None):
    return df[name] if name in df.columns else pd.Series(default, index=df.index)

def project_id_col(df):
    for c in ["WORK_RECOMMENDATION_DTL_ID", "WORK_ID", "Sno"]:
        if c in df.columns: return c
    return None

@st.cache_data(show_spinner=False)
def load_lifecycle_data(uploaded_bytes=None):
    frames = {}
    uploaded_bytes = uploaded_bytes or {}
    for name, content in uploaded_bytes.items():
        if content:
            try: frames[name] = pd.read_csv(io.BytesIO(content), low_memory=False)
            except Exception: pass
    for name, path in DATA_FILES.items():
        if name not in frames and path.exists(): frames[name] = safe_read_csv(path)
    rec = frames.get("recommended", pd.DataFrame()).copy()
    san = frames.get("sanctioned", pd.DataFrame()).copy()
    com = frames.get("completed", pd.DataFrame()).copy()
    key = "WORK_RECOMMENDATION_DTL_ID"
    if all(x.empty for x in (rec, san, com)):
        combined = safe_read_csv(BASE / "MPLADS_Dashboard_Data.csv")
        if combined.empty: return pd.DataFrame(), {"recommended":rec,"sanctioned":san,"completed":com}
        return combined, {"recommended":rec,"sanctioned":san,"completed":com}
    for d in (rec, san, com):
        if key in d:
            d[key] = normalise_id(d[key]); d.drop(d[d[key].eq("")].index, inplace=True)
    id_frames = [d[[key]].drop_duplicates() for d in (rec,san,com) if key in d]
    if not id_frames:
        base = rec.copy() if not rec.empty else (san.copy() if not san.empty else com.copy())
        base["_ROW_ID"] = range(len(base))
        return base, {"recommended":rec,"sanctioned":san,"completed":com}
    all_ids = pd.concat(id_frames, ignore_index=True).drop_duplicates(key)
    base = rec.drop_duplicates(key, keep="last").copy() if key in rec else all_ids.copy()
    missing = all_ids[~all_ids[key].isin(base[key])]
    if not missing.empty: base = pd.concat([base,missing],ignore_index=True,sort=False)
    def attach(frame,label):
        nonlocal base
        if frame.empty or key not in frame: return
        src = frame.drop_duplicates(key,keep="last").copy()
        rename = {c:f"{c}_{label}" for c in src.columns if c != key and c in base.columns}
        base = base.merge(src.rename(columns=rename),on=key,how="left")
    attach(san,"SANCTIONED"); attach(com,"COMPLETED")
    rec_ids = set(rec[key]) if key in rec else set()
    san_ids = set(san[key]) if key in san else set()
    com_ids = set(com[key]) if key in com else set()
    base["IS_RECOMMENDED"] = base[key].isin(rec_ids)
    base["IS_SANCTIONED"] = base[key].isin(san_ids)
    base["IS_COMPLETED"] = base[key].isin(com_ids)
    base["PROJECT_STAGE"] = "Not found in lifecycle exports"
    base.loc[base.IS_RECOMMENDED,"PROJECT_STAGE"] = "Recommended"
    base.loc[base.IS_SANCTIONED,"PROJECT_STAGE"] = "Sanctioned"
    base.loc[base.IS_COMPLETED,"PROJECT_STAGE"] = "Completed"
    for col, source_col in [("SANCTION_AMOUNT","SANCTION_AMOUNT_SANCTIONED"),("ACTUAL_AMOUNT","ACTUAL_AMOUNT_COMPLETED")]:
        if source_col in base: base[col] = pd.to_numeric(base[source_col],errors="coerce")
    date_cols = [c for c in base.columns if c.endswith("DATE") or c in ["ACTUAL_END_DATE","TENURE_START_DATE","TENURE_END_DATE"]]
    for c in date_cols: base[c] = pd.to_datetime(base[c],errors="coerce",dayfirst=True)
    for c in ["RECOMMENDED_AMOUNT","SANCTION_AMOUNT","ACTUAL_AMOUNT","Total_Amt"]:
        if c in base: base[c] = pd.to_numeric(base[c],errors="coerce").fillna(0)
    return base, {"recommended":rec,"sanctioned":san,"completed":com}

def add_risk_flags(data):
    d=data.copy(); d["RISK_REASON"]=""; stage=getcol(d,"PROJECT_STAGE","Recommended").astype(str)
    today=pd.Timestamp.today().normalize()
    if "RECOMMENDATION_DATE" in d:
        rd=pd.to_datetime(d["RECOMMENDATION_DATE"],errors="coerce",dayfirst=True)
        mask=(stage!="Completed") & rd.notna() & ((today-rd).dt.days>365)
        d.loc[mask,"RISK_REASON"] += "Recommendation older than 12 months; "
    if "SANCTION_DATE" in d:
        sd=pd.to_datetime(d["SANCTION_DATE"],errors="coerce",dayfirst=True)
        mask=(stage=="Sanctioned") & sd.notna() & ((today-sd).dt.days>365)
        d.loc[mask,"RISK_REASON"] += "Sanction older than 12 months; "
    d["DELAY_RISK"]=d.RISK_REASON.ne("")
    return d

def anomaly_screen(data):
    d=data.copy(); d["ANOMALY_FLAG"]=False; d["ANOMALY_REASON"]=""
    amount_col="SANCTION_AMOUNT" if "SANCTION_AMOUNT" in d else ("RECOMMENDED_AMOUNT" if "RECOMMENDED_AMOUNT" in d else None)
    if amount_col:
        vals=pd.to_numeric(d[amount_col],errors="coerce"); valid=vals[vals>0]
        if len(valid)>=8:
            q1,q3=valid.quantile(.25),valid.quantile(.75); upper=q3+1.5*(q3-q1)
            mask=vals>upper; d.loc[mask,"ANOMALY_FLAG"]=True; d.loc[mask,"ANOMALY_REASON"]=f"{amount_col} above IQR review threshold"
    idc=project_id_col(d)
    if idc:
        dup=d[idc].astype(str).duplicated(keep=False) & d[idc].notna()
        d.loc[dup,"ANOMALY_FLAG"]=True; d.loc[dup,"ANOMALY_REASON"] += " Duplicate project identifier"
    return d

def built_in_risk_engine(data):
    """Explainable score from available data; no external model or risk_engine.py."""
    d=data.copy(); score=pd.Series(0.0,index=d.index); evidence=[]
    def add(mask, points, label):
        nonlocal score
        mask=mask.fillna(False) if hasattr(mask,"fillna") else pd.Series(mask,index=d.index)
        score.loc[mask]+=points
        evidence.append((mask,label))
    add(d.get("DELAY_RISK",pd.Series(False,index=d.index)).astype(bool),30,"Age/delay rule triggered")
    add(d.get("ANOMALY_FLAG",pd.Series(False,index=d.index)).astype(bool),25,"Amount/duplicate review rule triggered")
    if "SANCTION_AMOUNT" in d and "ACTUAL_AMOUNT" in d:
        s=to_num(d.SANCTION_AMOUNT); a=to_num(d.ACTUAL_AMOUNT)
        add((s>0)&(a>s*1.10),20,"Actual amount exceeds sanction by more than 10%")
    idc=project_id_col(d)
    if idc:
        dup=d[idc].astype(str).duplicated(keep=False) & d[idc].notna()
        add(dup,20,"Repeated project identifier")
    d["RISK_SCORE"]=score.clip(0,100).round(0).astype(int)
    d["RISK_LEVEL"]=pd.cut(d.RISK_SCORE,[-1,24,49,100],labels=["Low","Medium","High"]).astype(str)
    d["RISK_EVIDENCE"]=""
    for mask,label in evidence: d.loc[mask,"RISK_EVIDENCE"] = d.loc[mask,"RISK_EVIDENCE"].apply(lambda x:(x+"; " if x else "")+label)
    d["ML_ANOMALY_FLAG"]=False
    d["ML_ANOMALY_SCORE"]=pd.NA
    return d

def money_cr(v): return f"₹{float(v or 0)/1e7:,.2f} Cr"
def project_table(data, id_col, max_rows=500):
    wanted=[c for c in [id_col,"WORK_DESCRIPTION","CONSTITUENCY","MP_NAME","PROJECT_STAGE","RECOMMENDED_AMOUNT","SANCTION_AMOUNT","ACTUAL_AMOUNT","RISK_REASON"] if c and c in data.columns]
    return data[wanted].head(max_rows)
def save_alert(project, typ, severity, message):
    with sqlite3.connect(DB_PATH) as con:
        con.execute("INSERT INTO alerts(created_at,project_id,alert_type,severity,message) VALUES(?,?,?,?,?)",(datetime.now().isoformat(timespec="seconds"),str(project),typ,severity,message))
def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY AUTOINCREMENT,created_at TEXT,project_id TEXT,constituency TEXT,category TEXT,description TEXT,contact TEXT,status TEXT DEFAULT 'Submitted')")
        con.execute("CREATE TABLE IF NOT EXISTS inspections(id INTEGER PRIMARY KEY AUTOINCREMENT,created_at TEXT,project_id TEXT,progress REAL,notes TEXT,photo_hash TEXT)")
        con.execute("CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT,created_at TEXT,project_id TEXT,alert_type TEXT,severity TEXT,message TEXT,acknowledged INTEGER DEFAULT 0)")
init_db()

def make_pdf_report(title, summary, table_df):
    try:
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
        buf=io.BytesIO(); doc=SimpleDocTemplate(buf,pagesize=landscape(A4),rightMargin=22,leftMargin=22,topMargin=24,bottomMargin=24)
        styles=getSampleStyleSheet(); story=[Paragraph(title,styles["Title"]),Spacer(1,10)]
        for line in summary: story.append(Paragraph(str(line),styles["BodyText"]))
        story.append(Spacer(1,10)); small=table_df.head(35).copy().fillna("")
        table=Table([list(map(str,small.columns))]+small.astype(str).values.tolist(),repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(GREEN)),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.25,colors.HexColor("#B7B7A4")),("FONTSIZE",(0,0),(-1,-1),7),("VALIGN",(0,0),(-1,-1),"TOP")]))
        story.append(table); doc.build(story); buf.seek(0); return buf
    except Exception: return None

def image_or_placeholder(path, caption, height=160):
    if path.exists(): st.image(str(path),caption=caption,use_container_width=True)
    else:
        st.markdown(f'<div style="height:{height}px;border:1px dashed #B7AD96;border-radius:10px;background:#ECE9DE;display:flex;align-items:center;justify-content:center;color:#68766E;text-align:center;padding:12px">Add image at<br><b>{path.relative_to(BASE)}</b></div>',unsafe_allow_html=True)

# ---------------- Sidebar: uploads and navigation ----------------
st.sidebar.markdown("<div style='font-family:Playfair Display,serif;font-size:1.42rem;font-weight:800;line-height:1.15'>🏛️ MPLADS<br>INTELLIGENCE</div>",unsafe_allow_html=True)
st.sidebar.caption("Karnataka · Public Development Monitoring")
st.sidebar.divider()
with st.sidebar.expander("Load / replace datasets",expanded=False):
    st.caption("Upload lifecycle CSVs for this session, or keep the files beside app.py in your GitHub repository.")
    up_rec=st.file_uploader("Recommended CSV",type="csv",key="up_rec")
    up_san=st.file_uploader("Sanctioned CSV",type="csv",key="up_san")
    up_com=st.file_uploader("Completed CSV",type="csv",key="up_com")
    st.caption("Uploaded files are used for this session only.")
uploads={"recommended":up_rec.getvalue() if up_rec else None,"sanctioned":up_san.getvalue() if up_san else None,"completed":up_com.getvalue() if up_com else None}
df,raw=load_lifecycle_data(uploads)
if df.empty:
    st.markdown('<div class="hero"><h1>MPLADS Intelligence</h1><p>Karnataka public development project monitoring</p></div>',unsafe_allow_html=True)
    st.error("No project data found. Add the three lifecycle CSV files beside app.py or upload them in the sidebar.")
    st.stop()

# Data preparation
if "PROJECT_STAGE" not in df:
    df["PROJECT_STAGE"]="Unknown"
if "IS_RECOMMENDED" not in df: df["IS_RECOMMENDED"]=df.PROJECT_STAGE.eq("Recommended")
if "IS_SANCTIONED" not in df: df["IS_SANCTIONED"]=df.PROJECT_STAGE.eq("Sanctioned")
if "IS_COMPLETED" not in df: df["IS_COMPLETED"]=df.PROJECT_STAGE.eq("Completed")
df=add_risk_flags(df); df=anomaly_screen(df); df=built_in_risk_engine(df)
id_col=project_id_col(df)
if id_col is None: df["PROJECT_ID_DISPLAY"]=df.index.astype(str); id_col="PROJECT_ID_DISPLAY"
for c in ["RECOMMENDED_AMOUNT","SANCTION_AMOUNT","ACTUAL_AMOUNT"]:
    if c in df: df[c]=to_num(df[c])

pages=["Overview","Project Explorer","Financial Intelligence","AI Investigation","Karnataka Insights","Reports Centre",
"1. AI Progress Detection","2. Image Comparison","3. Quality Screening","4. GPS Verification","5. GIS Project Map","6. Delay Risk Prediction","7. Budget Utilization","8. AI Data Assistant","9. Automated Reports","10. Fraud & Anomaly Screening","11. Citizen Feedback","12. Smart Alerts","13. Explainable AI Risk Engine"]
page=st.sidebar.radio("NAVIGATION",pages)
st.sidebar.divider(); st.sidebar.caption(f"Project records loaded: {len(df):,}"); st.sidebar.caption("All risk indicators require human verification.")

# Global metrics
stage_counts=df["PROJECT_STAGE"].value_counts()
recommended_amount=to_num(getcol(df,"RECOMMENDED_AMOUNT")).sum(); sanctioned_amount=to_num(getcol(df,"SANCTION_AMOUNT")).sum(); actual_amount=to_num(getcol(df,"ACTUAL_AMOUNT")).sum()
completed_count=int(getcol(df,"IS_COMPLETED",False).fillna(False).astype(bool).sum()); sanctioned_count=int(getcol(df,"IS_SANCTIONED",False).fillna(False).astype(bool).sum())
constituency_count=getcol(df,"CONSTITUENCY").nunique() if "CONSTITUENCY" in df else 0
priority=df[df["DELAY_RISK"]|df["ANOMALY_FLAG"]]

# ---------------- Header and leadership strip ----------------
def render_header(subtitle="Project lifecycle · financial intelligence · field monitoring"):
    c1,c2=st.columns([4.8,1.2],vertical_alignment="center")
    with c1:
        st.markdown(f'<div class="hero"><div class="section-kicker" style="color:#D9BD82">Government development monitoring · Karnataka</div><h1>🏛️ MPLADS INTELLIGENCE</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)
    with c2:
        path=ASSETS/"vidhana_soudha.jpg"
        if path.exists():
            st.markdown('<div class="photo-frame">',unsafe_allow_html=True); st.image(str(path),use_container_width=True); st.markdown('</div>',unsafe_allow_html=True)
        else:
            st.markdown('<div style="height:112px;border:1px dashed #B7AD96;border-radius:12px;background:#EAE7DC;display:flex;align-items:center;justify-content:center;text-align:center;color:#68766E;font-size:.78rem;padding:8px">Vidhana Soudha photo<br><b>assets/vidhana_soudha.jpg</b></div>',unsafe_allow_html=True)

def render_leadership():
    st.markdown("<div class='section-kicker'>Leadership & public administration</div>",unsafe_allow_html=True)
    a,b,c=st.columns([1,1,2.8])
    with a:
        p=ASSETS/"dk_shivakumar.jpg"
        if p.exists(): st.image(str(p),use_container_width=True)
        else: st.markdown("<div style='height:118px;background:#EAE7DC;border:1px dashed #B7AD96;border-radius:9px;display:flex;align-items:center;justify-content:center;text-align:center;font-size:.72rem;color:#68766E'>Add<br>assets/dk_shivakumar.jpg</div>",unsafe_allow_html=True)
        st.markdown("<div class='leader-name'>D. K. Shivakumar</div><div class='leader-role'>Chief Minister of Karnataka</div>",unsafe_allow_html=True)
    with b:
        p=ASSETS/"satish_jarkiholi.jpg"
        if p.exists(): st.image(str(p),use_container_width=True)
        else: st.markdown("<div style='height:118px;background:#EAE7DC;border:1px dashed #B7AD96;border-radius:9px;display:flex;align-items:center;justify-content:center;text-align:center;font-size:.72rem;color:#68766E'>Add<br>assets/satish_jarkiholi.jpg</div>",unsafe_allow_html=True)
        st.markdown("<div class='leader-name'>Satish Jarkiholi</div><div class='leader-role'>Minister for Public Works Department</div>",unsafe_allow_html=True)
    with c:
        st.markdown("<div class='info-strip'><b>Public infrastructure monitoring</b><br>Track recommendations, sanctions, completion records, financial indicators and field-review signals from the supplied MPLADS datasets. Leadership portraits are optional local assets and should be sourced from authorized/official images.</div>",unsafe_allow_html=True)

# ---------------- Page 1: Overview ----------------
if page=="Overview":
    render_header(); render_leadership()
    st.markdown("<div class='section-kicker'>At a glance</div>",unsafe_allow_html=True)
    a,b,c,d=st.columns(4)
    a.metric("Project records",f"{len(df):,}"); b.metric("Constituencies",f"{constituency_count:,}"); c.metric("Sanctioned records",f"{sanctioned_count:,}"); d.metric("Completed records",f"{completed_count:,}")
    st.subheader("Financial overview")
    x,y,z=st.columns(3); x.metric("Recommended amount",money_cr(recommended_amount)); y.metric("Sanction amount",money_cr(sanctioned_amount)); z.metric("Actual expenditure",money_cr(actual_amount))
    left,right=st.columns(2)
    with left:
        counts=df["PROJECT_STAGE"].value_counts().rename_axis("Stage").reset_index(name="Records")
        fig=px.pie(counts,names="Stage",values="Records",hole=.58,color="Stage",color_discrete_sequence=[GREEN,GOLD,BLUE,"#9A9B8E"],title="Project lifecycle distribution")
        fig.update_traces(textposition="inside",textinfo="percent+label",marker=dict(line=dict(color=IVORY,width=2)))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",font_color=GREEN,legend_title_text="")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        if "CONSTITUENCY" in df:
            cc=df["CONSTITUENCY"].fillna("Unknown").value_counts().head(12).rename_axis("Constituency").reset_index(name="Records")
            fig=px.bar(cc,x="Records",y="Constituency",orientation="h",title="Top constituencies by project records",text="Records",color="Records",color_continuous_scale=["#D8E3D8",GREEN])
            fig.update_layout(yaxis={"categoryorder":"total ascending"},paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color=GREEN,coloraxis_showscale=False)
            st.plotly_chart(fig,use_container_width=True)
    st.subheader("Priority review queue")
    st.dataframe(project_table(priority,id_col),use_container_width=True,hide_index=True)
    st.caption("Delay and anomaly flags are rule-based screening signals. They are not proof of wrongdoing.")

# ---------------- Page 2: Project Explorer ----------------
elif page=="Project Explorer":
    st.title("Project Explorer"); st.caption("Search, filter and export project lifecycle records.")
    q=st.text_input("Search project ID, description, MP or constituency")
    c1,c2,c3=st.columns(3)
    constituencies=["All"]+sorted(df["CONSTITUENCY"].dropna().astype(str).unique()) if "CONSTITUENCY" in df else ["All"]
    con_sel=c1.selectbox("Constituency",constituencies); stage_sel=c2.selectbox("Stage",["All"]+sorted(df["PROJECT_STAGE"].dropna().astype(str).unique())); review_sel=c3.selectbox("Review status",["All","Delay risk","Anomaly flag","High risk","No flags"])
    f=df.copy()
    if q:
        cols=[c for c in [id_col,"WORK_DESCRIPTION","MP_NAME","CONSTITUENCY"] if c in f]; mask=pd.Series(False,index=f.index)
        for col in cols: mask|=f[col].astype(str).str.contains(q,case=False,na=False)
        f=f[mask]
    if con_sel!="All": f=f[f["CONSTITUENCY"].astype(str)==con_sel]
    if stage_sel!="All": f=f[f["PROJECT_STAGE"].astype(str)==stage_sel]
    if review_sel=="Delay risk": f=f[f.DELAY_RISK]
    elif review_sel=="Anomaly flag": f=f[f.ANOMALY_FLAG]
    elif review_sel=="High risk": f=f[f.RISK_LEVEL.eq("High")]
    elif review_sel=="No flags": f=f[~(f.DELAY_RISK|f.ANOMALY_FLAG)]
    st.metric("Matching records",f"{len(f):,}"); st.dataframe(project_table(f,id_col),use_container_width=True,hide_index=True)
    st.download_button("Download filtered projects CSV",f.to_csv(index=False).encode("utf-8"),"mplads_filtered_projects.csv","text/csv")

# ---------------- Page 3: Financial Intelligence ----------------
elif page=="Financial Intelligence":
    st.title("Financial Intelligence"); a,b,c=st.columns(3); a.metric("Recommended",money_cr(recommended_amount)); b.metric("Sanctioned",money_cr(sanctioned_amount)); c.metric("Actual expenditure",money_cr(actual_amount))
    cols=[c for c in ["RECOMMENDED_AMOUNT","SANCTION_AMOUNT","ACTUAL_AMOUNT"] if c in df]
    if cols:
        sums=pd.DataFrame({"Measure":cols,"Amount (₹ Cr)":[to_num(df[c]).sum()/1e7 for c in cols]})
        fig=px.bar(sums,x="Measure",y="Amount (₹ Cr)",text_auto=".2f",title="Recorded financial amounts",color="Measure",color_discrete_sequence=[GREEN,GOLD,BLUE])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color=GREEN,showlegend=False)
        st.plotly_chart(fig,use_container_width=True)
    if "WORK_CATEGORY" in df and "SANCTION_AMOUNT" in df:
        cat=df.groupby("WORK_CATEGORY",dropna=False)["SANCTION_AMOUNT"].sum().reset_index(); cat["Sanction (₹ Cr)"]=cat.SANCTION_AMOUNT/1e7
        fig=px.bar(cat.sort_values("Sanction (₹ Cr)",ascending=False).head(15),x="Sanction (₹ Cr)",y="WORK_CATEGORY",orientation="h",title="Sanction amount by work category",color="Sanction (₹ Cr)",color_continuous_scale=["#D9E4D8",GREEN])
        fig.update_layout(yaxis={"categoryorder":"total ascending"},paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color=GREEN,coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
    st.info("Totals reflect values in the loaded lifecycle records. Review duplicate IDs and source exports before treating totals as unique-project expenditure.")

# ---------------- Page 4: AI Investigation ----------------
elif page=="AI Investigation":
    st.title("AI Investigation & Review"); a,b,c=st.columns(3); a.metric("IQR / duplicate flags",int(df.ANOMALY_FLAG.sum())); b.metric("Delay screening flags",int(df.DELAY_RISK.sum())); c.metric("Records for review",len(priority))
    st.warning("These are explainable screening rules, not a trained fraud model or a finding of misconduct.")
    st.dataframe(df[df.ANOMALY_FLAG|df.DELAY_RISK][[c for c in [id_col,"WORK_DESCRIPTION","CONSTITUENCY","SANCTION_AMOUNT","RISK_REASON","ANOMALY_REASON"] if c in df]],use_container_width=True,hide_index=True)

# ---------------- Page 5: Karnataka Insights ----------------
elif page=="Karnataka Insights":
    st.title("Karnataka Development Insights")
    if "CONSTITUENCY" in df:
        stats=df.groupby("CONSTITUENCY",dropna=False).agg(Records=(id_col,"count")).reset_index().sort_values("Records",ascending=False)
        st.dataframe(stats,use_container_width=True,hide_index=True)
        fig=px.bar(stats.head(20),x="CONSTITUENCY",y="Records",title="Constituency-wise project records",color="Records",color_continuous_scale=["#D9E4D8",GREEN])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color=GREEN,coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
    else: st.warning("Constituency column not available in this dataset.")
    st.info("A geographic project map requires verified district or latitude/longitude attribution. Constituency names are not converted into guessed coordinates.")

# ---------------- Page 6: Reports Centre ----------------
elif page=="Reports Centre":
    st.title("Reports Centre"); st.write("Export the monitoring dataset and review queues.")
    st.download_button("Download full monitoring dataset (CSV)",df.to_csv(index=False).encode(),"mplads_monitoring_dataset.csv","text/csv")
    st.download_button("Download review queue (CSV)",priority.to_csv(index=False).encode(),"mplads_review_queue.csv","text/csv")
    pdf=make_pdf_report("MPLADS Monitoring Summary",[f"Generated: {datetime.now():%d %b %Y %H:%M}",f"Project records: {len(df):,}",f"Sanctioned records: {sanctioned_count:,}",f"Completed records: {completed_count:,}",f"Delay screening flags: {int(df.DELAY_RISK.sum()):,}",f"Anomaly screening flags: {int(df.ANOMALY_FLAG.sum()):,}"],project_table(df,id_col,35))
    if pdf: st.download_button("Download PDF summary",pdf.getvalue(),"mplads_summary.pdf","application/pdf")
    else: st.warning("PDF library unavailable. CSV exports remain available.")

# ---------------- Page 7: AI progress detection ----------------
elif page=="1. AI Progress Detection":
    st.title("1. AI Progress Detection"); st.info("Physical progress is recorded from dated field inspections. This version does not invent image-only progress percentages.")
    choices=df[id_col].astype(str).drop_duplicates().head(3000).tolist(); pid=st.selectbox("Select project ID",choices)
    progress=st.slider("Verified physical progress (%)",0,100,0,5); notes=st.text_area("Inspection notes / evidence"); photo=st.file_uploader("Optional inspection photograph",type=["jpg","jpeg","png"])
    if st.button("Save progress inspection",type="primary"):
        ph=hashlib.sha256(photo.getvalue()).hexdigest() if photo else ""
        with sqlite3.connect(DB_PATH) as con: con.execute("INSERT INTO inspections(created_at,project_id,progress,notes,photo_hash) VALUES(?,?,?,?,?)",(datetime.now().isoformat(timespec="seconds"),pid,progress,notes,ph))
        st.success("Inspection saved in the application database.")
    with sqlite3.connect(DB_PATH) as con: hist=pd.read_sql_query("SELECT * FROM inspections WHERE project_id=? ORDER BY created_at",con,params=(pid,))
    if not hist.empty:
        fig=px.line(hist,x="created_at",y="progress",markers=True,title="Recorded inspection progress history"); fig.update_traces(line_color=GREEN,marker_color=GOLD); fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color=GREEN)
        st.plotly_chart(fig,use_container_width=True); st.dataframe(hist,use_container_width=True,hide_index=True)
    else: st.caption("No inspection history recorded for this project yet.")

# ---------------- Page 8: Image comparison ----------------
elif page=="2. Image Comparison":
    st.title("2. Before / After Image Comparison"); before=st.file_uploader("Earlier site photograph",type=["jpg","jpeg","png"],key="before"); after=st.file_uploader("Later site photograph",type=["jpg","jpeg","png"],key="after")
    if before and after:
        im1=Image.open(before).convert("RGB"); im2=Image.open(after).convert("RGB"); a,b=st.columns(2); a.image(im1,caption="Earlier image",use_container_width=True); b.image(im2,caption="Later image",use_container_width=True)
        st.caption("Images are resized for pixel-level comparison; this does not establish construction progress.")
        diff=ImageChops.difference(im1.resize((256,256)),im2.resize((256,256))); score=sum(ImageStat.Stat(diff).mean)/3
        st.metric("Average pixel difference (0–255)",f"{score:.1f}"); st.image(diff,caption="Visual difference map (brighter = more pixel difference)",use_container_width=True)
        st.info("Lighting, camera angle and weather affect this score. Human review is required.")

# ---------------- Page 9: Quality screening ----------------
elif page=="3. Quality Screening":
    st.title("3. Construction Image Quality Screening"); st.warning("This checks image sharpness/texture only. It is not a trained crack or structural-defect detector.")
    img=st.file_uploader("Upload construction photograph",type=["jpg","jpeg","png"],key="quality_img")
    if img:
        import numpy as np
        im=Image.open(img).convert("L"); st.image(img,caption="Uploaded inspection image",use_container_width=True); arr=np.asarray(im.resize((256,256)),dtype="float32")
        sharp=float(np.var(np.diff(arr,axis=0))+np.var(np.diff(arr,axis=1))); st.metric("Image sharpness indicator",f"{sharp:.1f}")
        if sharp<150: st.warning("Image may be blurry or lack detail. Capture a clearer photograph.")
        else: st.success("Image has measurable detail. This does not certify construction quality.")
        st.text_area("Reviewer defect observations",placeholder="Record visible cracks, damage, incomplete work or other concerns.")

# ---------------- Page 10: GPS verification ----------------
elif page=="4. GPS Verification":
    st.title("4. GPS Location Verification"); st.caption("Compare registered project coordinates with field/photo coordinates.")
    a,b=st.columns(2)
    with a:
        st.subheader("Registered project location"); lat1=st.number_input("Project latitude",-90.0,90.0,12.9716,format="%.6f"); lon1=st.number_input("Project longitude",-180.0,180.0,77.5946,format="%.6f")
    with b:
        st.subheader("Field/photo location"); lat2=st.number_input("Photo latitude",-90.0,90.0,12.9716,format="%.6f"); lon2=st.number_input("Photo longitude",-180.0,180.0,77.5946,format="%.6f")
    threshold=st.slider("Allowed distance (metres)",25,2000,250); p1,p2=math.radians(lat1),math.radians(lat2); dp=math.radians(lat2-lat1); dl=math.radians(lon2-lon1)
    aa=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2; distance=2*6371000*math.asin(math.sqrt(aa))
    st.metric("Distance between coordinates",f"{distance:.1f} m")
    if distance<=threshold: st.success("Within configured distance threshold.")
    else: st.error("Outside configured distance threshold. Manual verification required.")
    st.caption("This checks only the coordinates entered, not their authenticity. EXIF metadata can be missing or altered.")

# ---------------- Page 11: GIS map ----------------
elif page=="5. GIS Project Map":
    st.title("5. Interactive Karnataka District Map"); st.markdown("Explore district boundaries and project distribution using verified district attribution.")
    import json, urllib.request
    geo_path=BASE/"karnataka_districts.geojson"
    @st.cache_data(show_spinner=False,ttl=86400)
    def load_geo(local_path):
        if Path(local_path).exists():
            with open(local_path,encoding="utf-8") as f: return json.load(f),"Local karnataka_districts.geojson"
        urls=["https://raw.githubusercontent.com/datameet/maps/master/Districts/karnataka.geojson","https://cdn.jsdelivr.net/gh/udit-001/india-maps-data@2884453/geojson/states/karnataka.geojson"]
        err=None
        for url in urls:
            try:
                req=urllib.request.Request(url,headers={"User-Agent":"MPLADS-Intelligence/1.0"})
                with urllib.request.urlopen(req,timeout=15) as res: geo=json.loads(res.read().decode("utf-8"))
                if geo.get("features"): return geo,url
            except Exception as e: err=str(e)
        raise RuntimeError(err or "Boundary file unavailable")
    def clean_dist(v):
        v=re.sub(r"[^a-z0-9]+","",str(v or "").lower().strip())
        aliases={"bangaloreurban":"bengaluruurban","bangalorerural":"bengalururural","belgaum":"belagavi","gulbarga":"kalaburagi","bellary":"ballari","bijapur":"vijayapura","mysore":"mysuru","tumkur":"tumakuru","shimoga":"shivamogga","chickmagalur":"chikkamagaluru","chikmagalur":"chikkamagaluru","chikballapur":"chikkaballapura","uttarkannada":"uttarakannada","northkannada":"uttarakannada","southkannada":"dakshinakannada","chamarajnagar":"chamarajanagara"}
        return aliases.get(v,v)
    mapping=st.file_uploader("Optional verified project-to-district CSV",type="csv",key="district_mapping")
    mapdf=df.copy(); district_col=next((c for c in ["DISTRICT","DISTRICT_NAME","DISTRICTNAME","DISTRICT_NM","WORK_DISTRICT"] if c in mapdf.columns),None)
    if mapping:
        try:
            lookup=pd.read_csv(mapping); required={"WORK_RECOMMENDATION_DTL_ID","DISTRICT"}
            if not required.issubset(lookup.columns) or "WORK_RECOMMENDATION_DTL_ID" not in mapdf.columns: st.error("Mapping CSV must contain WORK_RECOMMENDATION_DTL_ID and DISTRICT.")
            else:
                lookup["WORK_RECOMMENDATION_DTL_ID"]=normalise_id(lookup.WORK_RECOMMENDATION_DTL_ID); mapdf["WORK_RECOMMENDATION_DTL_ID"]=normalise_id(mapdf.WORK_RECOMMENDATION_DTL_ID)
                mapdf=mapdf.drop(columns=[district_col],errors="ignore").merge(lookup[["WORK_RECOMMENDATION_DTL_ID","DISTRICT"]].drop_duplicates("WORK_RECOMMENDATION_DTL_ID"),on="WORK_RECOMMENDATION_DTL_ID",how="left"); district_col="DISTRICT"
                st.success(f"Verified district mapping matched {mapdf.DISTRICT.notna().sum():,} records.")
        except Exception as e: st.error(f"Could not read mapping: {e}")
    try:
        geo,source=load_geo(str(geo_path)); props=list((geo["features"][0].get("properties") or {}).keys()); namekey=next((k for k in ["name","dtname","DISTRICT","district","DISTRICT_NAME","NAME_2","dt_name"] if k in props),None)
        if not namekey: namekey=next((k for k in props if "name" in k.lower() or "dist" in k.lower()),None)
        if not namekey: raise ValueError(f"District property not found. Properties: {props}")
        for ft in geo["features"]:
            pr=ft.setdefault("properties",{}); pr["_dkey"]=clean_dist(pr.get(namekey,"")); pr["_dlabel"]=str(pr.get(namekey,""))
        summary=pd.DataFrame(columns=["DISTRICT_KEY","DISTRICT","TOTAL_PROJECTS","RECOMMENDED","SANCTIONED","COMPLETED","SANCTION_AMOUNT","ACTUAL_AMOUNT"])
        if district_col:
            mapdf["DISTRICT_KEY"]=mapdf[district_col].map(clean_dist)
            mapdf=mapdf[mapdf.DISTRICT_KEY.ne("") & mapdf.DISTRICT_KEY.notna()]
            summary=mapdf.groupby("DISTRICT_KEY").agg(DISTRICT=(district_col,"first"),TOTAL_PROJECTS=(id_col,"nunique"),RECOMMENDED=("IS_RECOMMENDED","sum"),SANCTIONED=("IS_SANCTIONED","sum"),COMPLETED=("IS_COMPLETED","sum"),SANCTION_AMOUNT=("SANCTION_AMOUNT","sum"),ACTUAL_AMOUNT=("ACTUAL_AMOUNT","sum")).reset_index()
        geo_keys=list(dict.fromkeys(ft["properties"]["_dkey"] for ft in geo["features"]))
        plot= pd.DataFrame({"DISTRICT_KEY":geo_keys}).merge(summary,on="DISTRICT_KEY",how="left")
        plot["DISTRICT_DISPLAY"]=plot.DISTRICT.fillna(plot.DISTRICT_KEY.str.title()); plot["MAP_VALUE"]=plot.TOTAL_PROJECTS
        if not summary.empty:
            a,b,c=st.columns(3); a.metric("Districts mapped",summary.DISTRICT_KEY.nunique()); b.metric("Projects attributed",int(summary.TOTAL_PROJECTS.sum())); c.metric("Completed",int(summary.COMPLETED.sum()))
            hover={"TOTAL_PROJECTS":True,"RECOMMENDED":True,"SANCTIONED":True,"COMPLETED":True,"SANCTION_AMOUNT":":,.0f","ACTUAL_AMOUNT":":,.0f","DISTRICT_KEY":False}
        else:
            st.warning("District boundaries are available, but the project data has no verified district mapping. Upload the mapping CSV to colour districts."); hover={"DISTRICT_KEY":False}
        fig=px.choropleth(plot,geojson=geo,locations="DISTRICT_KEY",featureidkey="properties._dkey",color="MAP_VALUE" if not summary.empty else None,color_continuous_scale=[[0,"#E5EBDD"],[.5,"#86A88E"],[1,GREEN]],hover_name="DISTRICT_DISPLAY",hover_data=hover,title="Karnataka — District-wise MPLADS Projects")
        fig.update_geos(fitbounds="locations",visible=False,bgcolor="rgba(0,0,0,0)"); fig.update_traces(marker_line_color=GOLD,marker_line_width=1.1,opacity=.9)
        fig.update_layout(height=650,margin=dict(l=0,r=0,t=55,b=0),paper_bgcolor="rgba(0,0,0,0)",font_color=GREEN)
        st.plotly_chart(fig,use_container_width=True)
        st.caption(f"Boundary source: {source}. Project attribution is only from the source district field or uploaded verified mapping.")
        if not summary.empty:
            st.subheader("District-wise project summary"); st.dataframe(summary.sort_values("TOTAL_PROJECTS",ascending=False),use_container_width=True,hide_index=True)
            st.download_button("Download district summary CSV",summary.to_csv(index=False).encode(),"mplads_district_summary.csv","text/csv")
    except Exception as e:
        st.error(f"Karnataka district map could not be loaded: {e}"); st.caption("You can place a verified karnataka_districts.geojson file beside app.py to use a local boundary file.")

# ---------------- Page 12: Delay risk ----------------
elif page=="6. Delay Risk Prediction":
    st.title("6. Delay Risk Screening"); st.info("Transparent rule-based screening. Reliable prediction requires planned completion dates and historical progress data.")
    st.metric("Records flagged by current rules",int(df.DELAY_RISK.sum())); risk=df[df.DELAY_RISK]; st.dataframe(project_table(risk,id_col),use_container_width=True,hide_index=True)
    st.download_button("Download delay review queue",risk.to_csv(index=False).encode(),"mplads_delay_review.csv","text/csv")

# ---------------- Page 13: Budget utilization ----------------
elif page=="7. Budget Utilization":
    st.title("7. Budget Utilization Monitoring"); a,b,c=st.columns(3); a.metric("Recommended",money_cr(recommended_amount)); b.metric("Sanctioned",money_cr(sanctioned_amount)); c.metric("Actual",money_cr(actual_amount))
    if "SANCTION_AMOUNT" in df and "ACTUAL_AMOUNT" in df:
        bdf=df.copy(); bdf["UTILIZATION_PCT"]=bdf.apply(lambda r:(r.ACTUAL_AMOUNT/r.SANCTION_AMOUNT*100) if r.SANCTION_AMOUNT>0 else None,axis=1)
        fig=px.histogram(bdf.dropna(subset=["UTILIZATION_PCT"]),x="UTILIZATION_PCT",nbins=30,title="Actual amount / sanction amount (%)",color_discrete_sequence=[GREEN]); fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color=GREEN)
        st.plotly_chart(fig,use_container_width=True); st.dataframe(project_table(bdf.sort_values("UTILIZATION_PCT",ascending=False),id_col),use_container_width=True,hide_index=True)
    st.caption("Utilization is calculated where both amounts are present and sanction is positive. It is not proof of fund release or payment.")

# ---------------- Page 14: Data assistant ----------------
elif page=="8. AI Data Assistant":
    st.title("8. MPLADS Data Assistant"); question=st.text_input("Ask about the loaded dataset",placeholder="Example: Which constituency has the most projects?")
    if question:
        q=question.lower()
        if "delay" in q or "risk" in q: st.write(f"Current delay screening flags: **{int(df.DELAY_RISK.sum()):,}**"); st.dataframe(project_table(df[df.DELAY_RISK].head(20),id_col),use_container_width=True,hide_index=True)
        elif "anomal" in q or "fraud" in q: st.write(f"Records flagged for anomaly review: **{int(df.ANOMALY_FLAG.sum()):,}**. Flags are not proof of fraud."); st.dataframe(project_table(df[df.ANOMALY_FLAG].head(20),id_col),use_container_width=True,hide_index=True)
        elif "complete" in q: st.write(f"Completed records: **{completed_count:,}**")
        elif "sanction" in q: st.write(f"Sanctioned records: **{sanctioned_count:,}**; recorded sanction amount: **{money_cr(sanctioned_amount)}**")
        elif any(x in q for x in ["budget","amount","fund"]): st.write(f"Recommended: {money_cr(recommended_amount)} · Sanctioned: {money_cr(sanctioned_amount)} · Actual: {money_cr(actual_amount)}")
        elif "constituency" in q and "CONSTITUENCY" in df:
            top=df.CONSTITUENCY.value_counts().head(10).rename_axis("Constituency").reset_index(name="Records"); st.dataframe(top,use_container_width=True,hide_index=True)
        elif any(x in q for x in ["how many","total","project"]): st.write(f"Loaded project records: **{len(df):,}**. Use Project Explorer to filter by ID, constituency, stage and review flag.")
        else: st.info("This local assistant answers dataset questions about counts, completion, sanctions, budget, constituencies, delay flags and anomaly flags. It does not call an external generative AI service.")

# ---------------- Page 15: Automated reports ----------------
elif page=="9. Automated Reports":
    st.title("9. Automated Project Reports"); sel=df.copy()
    if "CONSTITUENCY" in df:
        con=st.selectbox("Report constituency",["All"]+sorted(df.CONSTITUENCY.dropna().astype(str).unique()))
        if con!="All": sel=sel[sel.CONSTITUENCY.astype(str)==con]
    st.write(f"Report scope: **{len(sel):,} records**"); cols=[c for c in [id_col,"WORK_DESCRIPTION","CONSTITUENCY","MP_NAME","PROJECT_STAGE","SANCTION_AMOUNT","ACTUAL_AMOUNT","RISK_REASON"] if c in sel]
    st.download_button("Generate constituency/project CSV report",sel[cols].to_csv(index=False).encode(),"mplads_project_report.csv","text/csv")
    pdf=make_pdf_report("MPLADS Project Report",[f"Generated: {datetime.now()}",f"Records in scope: {len(sel)}",f"Completed records: {int(getcol(sel,'IS_COMPLETED',False).fillna(False).astype(bool).sum())}"],sel[cols])
    if pdf: st.download_button("Generate PDF report",pdf.getvalue(),"mplads_project_report.pdf","application/pdf")

# ---------------- Page 16: Fraud/anomaly screening ----------------
elif page=="10. Fraud & Anomaly Screening":
    st.title("10. Fraud & Anomaly Screening"); st.warning("Automated flags identify records for human review only. They do not establish fraud, corruption or misconduct.")
    st.metric("Anomaly-screened records",int(df.ANOMALY_FLAG.sum())); st.dataframe(df[df.ANOMALY_FLAG][[c for c in [id_col,"WORK_DESCRIPTION","CONSTITUENCY","SANCTION_AMOUNT","ANOMALY_REASON"] if c in df]],use_container_width=True,hide_index=True)
    st.download_button("Export anomaly review queue",df[df.ANOMALY_FLAG].to_csv(index=False).encode(),"mplads_anomaly_review.csv","text/csv")

# ---------------- Page 17: Citizen feedback ----------------
elif page=="11. Citizen Feedback":
    st.title("11. Citizen Feedback & Complaints"); st.caption("Demonstration form. Public deployment needs authentication, privacy notice, spam protection and secure hosting.")
    with st.form("feedback_form"):
        pid=st.text_input("Project ID / recommendation ID"); constituency=st.text_input("Constituency"); category=st.selectbox("Issue category",["Incomplete work","Quality concern","Project not found","Safety concern","Other"]); desc=st.text_area("Describe the issue",max_chars=2000); contact=st.text_input("Contact (optional)"); submitted=st.form_submit_button("Submit feedback")
    if submitted:
        if not pid.strip() or not desc.strip(): st.error("Project ID and issue description are required.")
        else:
            with sqlite3.connect(DB_PATH) as con: con.execute("INSERT INTO feedback(created_at,project_id,constituency,category,description,contact) VALUES(?,?,?,?,?,?)",(datetime.now().isoformat(timespec="seconds"),pid,constituency,category,desc,contact))
            st.success("Feedback recorded in the local application database.")
    with sqlite3.connect(DB_PATH) as con: fb=pd.read_sql_query("SELECT id,created_at,project_id,constituency,category,description,status FROM feedback ORDER BY id DESC",con)
    st.subheader("Submitted feedback"); st.dataframe(fb,use_container_width=True,hide_index=True)
    if not fb.empty:
        chosen=st.selectbox("Update complaint status",fb.id.tolist()); new_status=st.selectbox("New status",["Submitted","Under Review","Resolved","Closed"])
        if st.button("Update status"):
            with sqlite3.connect(DB_PATH) as con: con.execute("UPDATE feedback SET status=? WHERE id=?",(new_status,int(chosen)))
            st.success("Status updated. Refresh the page to view the change.")

# ---------------- Page 18: Smart alerts ----------------
elif page=="12. Smart Alerts":
    st.title("12. Smart Alerts & Notifications"); st.caption("Create review alerts from transparent screening results. External email/SMS delivery is not configured.")
    candidates=df[df.DELAY_RISK|df.ANOMALY_FLAG]; st.metric("Potential alert candidates",len(candidates))
    if st.button("Create alerts for current review queue",type="primary"):
        for _,r in candidates.head(500).iterrows():
            reasons="; ".join([str(r.get("RISK_REASON"," ")).strip(),str(r.get("ANOMALY_REASON"," ")).strip()]).strip("; ")
            save_alert(r[id_col],"Automated review","Medium",reasons or "Requires manual review")
        st.success(f"Created alerts for up to {min(len(candidates),500)} records.")
    with sqlite3.connect(DB_PATH) as con: alerts=pd.read_sql_query("SELECT * FROM alerts ORDER BY id DESC LIMIT 500",con)
    st.dataframe(alerts,use_container_width=True,hide_index=True)
    if not alerts.empty:
        alert_id=st.selectbox("Acknowledge alert ID",alerts.id.tolist())
        if st.button("Acknowledge selected alert"):
            with sqlite3.connect(DB_PATH) as con: con.execute("UPDATE alerts SET acknowledged=1 WHERE id=?",(int(alert_id),))
            st.success("Alert acknowledged. Refresh to update the table.")

# ---------------- Page 19: Explainable risk engine ----------------
elif page=="13. Explainable AI Risk Engine":
    st.title("13. Explainable AI Risk Engine"); st.caption("Built-in transparent score from delay, duplicate and financial review indicators. No external risk_engine.py is needed.")
    st.info("The score prioritises human review. It is not a trained fraud predictor or a finding of misconduct.")
    high=int(df.RISK_LEVEL.eq("High").sum()); medium=int(df.RISK_LEVEL.eq("Medium").sum()); low=int(df.RISK_LEVEL.eq("Low").sum())
    a,b,c,d=st.columns(4); a.metric("High risk",f"{high:,}"); b.metric("Medium risk",f"{medium:,}"); c.metric("Low risk",f"{low:,}"); d.metric("ML flagged","Not used")
    fig=px.histogram(df,x="RISK_SCORE",color="RISK_LEVEL",nbins=20,title="Explainable risk score distribution",color_discrete_map={"Low":"#6E9B78","Medium":GOLD,"High":RED})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color=GREEN)
    st.plotly_chart(fig,use_container_width=True)
    risk_filter=st.selectbox("Risk level",["All","High","Medium","Low"]); view=df if risk_filter=="All" else df[df.RISK_LEVEL==risk_filter]
    show=[c for c in [id_col,"WORK_DESCRIPTION","CONSTITUENCY","PROJECT_STAGE","RISK_SCORE","RISK_LEVEL","RISK_EVIDENCE"] if c in view]
    st.dataframe(view[show].sort_values("RISK_SCORE",ascending=False),use_container_width=True,hide_index=True)
    st.download_button("Download risk-ranked project review CSV",view.sort_values("RISK_SCORE",ascending=False).to_csv(index=False).encode(),"mplads_risk_ranked_review.csv","text/csv")

st.sidebar.divider(); st.sidebar.caption("MPLADS Intelligence · Demonstration build"); st.sidebar.caption("Verify all flags with official records and field inspection.")
