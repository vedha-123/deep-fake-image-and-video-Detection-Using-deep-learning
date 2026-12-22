import streamlit as st


STYLES = """
<style>
:root {
  color-scheme: dark;
  --page: #070b16;
  --sidebar: #0a1020;
  --panel: rgba(15, 23, 41, .88);
  --panel-raised: rgba(19, 30, 52, .9);
  --line: rgba(139, 165, 208, .15);
  --line-bright: rgba(83, 169, 255, .33);
  --text: #eef4ff;
  --muted: #91a1bb;
  --blue: #4ea4ff;
  --cyan: #51d5e8;
  --violet: #9e83ff;
}

html, body, [class*="css"] {
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
}
.stApp {
  color: var(--text);
  background:
    radial-gradient(ellipse at 77% -8%, rgba(108, 72, 218, .18), transparent 34%),
    radial-gradient(ellipse at 12% 18%, rgba(39, 133, 216, .12), transparent 31%),
    var(--page);
}
[data-testid="stHeader"] {
  background: rgba(7, 11, 22, .58);
  backdrop-filter: blur(14px);
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0b1222 0%, #090e1b 100%);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child { padding: 1.15rem .85rem 1.5rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--muted); }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .28rem; }
[data-testid="stSidebar"] input[type="radio"] { accent-color: var(--cyan); }
[data-testid="stSidebar"] [role="radiogroup"] label {
  min-height: 2.75rem;
  padding: .18rem .62rem;
  border: 1px solid transparent;
  border-radius: 10px;
  transition: background .18s ease, border-color .18s ease, transform .18s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background: rgba(77, 156, 255, .085);
  border-color: rgba(77, 156, 255, .18);
  transform: translateX(2px);
}
[data-testid="stSidebar"] [role="radiogroup"] label p {
  color: #b9c7dc !important;
  font-size: .88rem;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(100deg, rgba(47, 134, 234, .2), rgba(122, 91, 220, .16));
  border-color: rgba(85, 165, 255, .25);
  box-shadow: inset 2px 0 #53b6ff;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
  color: #eef6ff !important;
  font-weight: 600;
}
.block-container {
  max-width: 1480px;
  padding: 2rem clamp(1.1rem, 3.2vw, 3.4rem) 3rem;
}
h1, h2, h3, .display-font {
  font-family: "Bahnschrift", "Segoe UI", Arial, sans-serif !important;
  letter-spacing: -.035em;
}
h1 { color: var(--text); font-size: clamp(2rem, 3.4vw, 2.75rem) !important; }
h2, h3 { color: #e8f0fc; }
p { color: #aebbd0; }
button:focus-visible, input:focus-visible, [tabindex]:focus-visible {
  outline: 2px solid var(--cyan) !important;
  outline-offset: 3px !important;
}
.brand {
  display: flex;
  align-items: center;
  gap: .72rem;
  padding: .2rem .35rem 1.1rem;
}
.brand-mark {
  width: 38px; height: 38px; display: grid; place-items: center;
  color: #eff8ff; font-size: 1.15rem; font-weight: 700;
  border: 1px solid rgba(151, 196, 255, .28); border-radius: 12px;
  background: linear-gradient(140deg, #277bd4, #714ce0 75%, #a34ce2);
  box-shadow: 0 7px 25px rgba(67, 117, 230, .32);
}
.brand-title { color: #edf4ff; font: 650 .94rem "Bahnschrift", "Segoe UI", sans-serif; letter-spacing: .06em; }
.brand-subtitle { color: #8192ad; font-size: .68rem; margin-top: .13rem; }
.sidebar-section {
  margin: 1.25rem 0 .45rem !important;
  padding-left: .55rem;
  color: #8497b4 !important;
  font-size: .66rem !important;
  font-weight: 700;
  letter-spacing: .17em;
  text-transform: uppercase;
}
.sidebar-status {
  display: flex; align-items: center; gap: .65rem;
  margin: 1.8rem .1rem .25rem; padding: .75rem .7rem;
  border: 1px solid var(--line); border-radius: 12px;
  background: rgba(255,255,255,.025); color: #cad7e9; font-size: .74rem;
}
.sidebar-status small { color: #8293ac; }
.status-dot {
  width: 8px; height: 8px; border-radius: 50%; flex: 0 0 auto;
  background: var(--cyan); box-shadow: 0 0 12px rgba(81,213,232,.55);
}
.eyebrow {
  color: #83b9ee !important;
  font-size: .67rem !important;
  font-weight: 700;
  letter-spacing: .17em;
  text-transform: uppercase;
}
.page-heading {
  display: flex; justify-content: space-between; align-items: flex-start;
  gap: 1rem; margin: .2rem 0 1.55rem;
}
.page-heading h1 { margin: .42rem 0 .45rem; }
.page-heading p { max-width: 720px; margin: 0; color: var(--muted); line-height: 1.65; }
.page-badge, .soft-pill {
  display: inline-flex; align-items: center; gap: .4rem;
  white-space: nowrap; border: 1px solid rgba(88, 178, 246, .22);
  color: #a8d7ff; background: rgba(42, 133, 210, .09);
  border-radius: 99px; padding: .43rem .72rem; font-size: .7rem;
}
.hero {
  position: relative; display: flex; align-items: center; overflow: hidden;
  min-height: 284px; padding: clamp(1.45rem, 4vw, 2.8rem);
  border: 1px solid rgba(121, 160, 225, .22); border-radius: 22px;
  background:
    radial-gradient(ellipse at 78% 50%, rgba(95, 98, 221, .24), transparent 34%),
    linear-gradient(112deg, rgba(17, 44, 80, .97), rgba(27, 31, 74, .96) 62%, rgba(48, 30, 81, .94));
  box-shadow: 0 20px 60px rgba(0,0,0,.2), inset 0 1px rgba(255,255,255,.035);
}
.hero-copy { position: relative; z-index: 1; width: min(660px, 70%); }
.hero h1 { margin: .7rem 0 .65rem; line-height: 1.1; }
.hero p { color: #bdcce1; max-width: 600px; line-height: 1.75; }
.hero-visual {
  position: absolute; width: min(32%, 315px); right: 7%; top: 50%;
  transform: translateY(-50%); opacity: .94; filter: drop-shadow(0 12px 32px rgba(37, 161, 255, .17));
}
.hero-actions { display: flex; flex-wrap: wrap; gap: .55rem; margin-top: 1.3rem; }
.card {
  height: 100%; padding: 1.08rem 1.15rem; border-radius: 15px;
  border: 1px solid var(--line);
  background: linear-gradient(145deg, rgba(18, 29, 49, .9), rgba(12, 20, 36, .92));
  box-shadow: inset 0 1px rgba(255,255,255,.02);
  transition: border-color .2s ease, transform .2s ease, box-shadow .2s ease;
}
.card:hover, .info-card:hover {
  border-color: rgba(93, 171, 248, .29);
  transform: translateY(-2px);
  box-shadow: 0 12px 30px rgba(0,0,0,.15);
}
.metric-top { display: flex; align-items: center; justify-content: space-between; gap: .6rem; }
.metric-label { color: #a4b2c7; font-size: .78rem; }
.metric-icon {
  display: grid; place-items: center; width: 33px; height: 33px;
  border: 1px solid rgba(81, 169, 255, .14); border-radius: 10px;
  color: #92d5ff; background: linear-gradient(145deg, rgba(42, 137, 219, .17), rgba(125, 83, 220, .12));
}
.metric-value { margin: .8rem 0 .18rem; color: #f0f5ff; font: 650 1.5rem "Bahnschrift", "Segoe UI", sans-serif; }
.metric-note { color: #8292aa; font-size: .7rem; }
.section-title { margin: 1.55rem 0 .24rem; color: #e8f0fc; font: 650 1.08rem "Bahnschrift", "Segoe UI", sans-serif; }
.section-subtitle { margin: 0 0 .9rem; color: #8798b0; font-size: .8rem; }
.placeholder-panel {
  display: grid; place-items: center; min-height: 206px; padding: 1.35rem;
  text-align: center; border: 1px dashed rgba(139, 164, 204, .24);
  border-radius: 15px; background: linear-gradient(rgba(18, 28, 47, .55), rgba(12, 20, 35, .64));
}
.placeholder-icon { font-size: 1.45rem; color: #91c9ff; margin-bottom: .35rem; }
.placeholder-title { color: #d9e4f4; font-weight: 600; }
.placeholder-copy { max-width: 450px; margin: .38rem auto 0; color: #8899b1; font-size: .79rem; line-height: 1.6; }
.info-card {
  height: 100%; padding: 1.08rem 1.15rem; border: 1px solid var(--line);
  border-radius: 14px; background: rgba(16, 25, 43, .76);
  transition: border-color .2s ease, transform .2s ease, box-shadow .2s ease;
}
.info-card h3 { margin: .2rem 0 .4rem; color: #e5eefb; font-size: .98rem; }
.info-card p { margin: 0; color: #96a6bd; font-size: .8rem; line-height: 1.65; }
.notice {
  margin: .9rem 0; padding: .85rem 1rem; border: 1px solid rgba(153, 125, 246, .21);
  border-radius: 11px; color: #bdc8da; background: rgba(125, 90, 220, .07);
  font-size: .8rem; line-height: 1.6;
}
.empty-state {
  padding: 2.2rem 1rem; text-align: center; border: 1px dashed rgba(139, 164, 204, .22);
  border-radius: 15px; background: rgba(16, 25, 43, .45);
}
.result-card {
  margin: 1rem 0; padding: 1.15rem 1.2rem; border: 1px solid var(--line);
  border-radius: 15px; background: linear-gradient(145deg, rgba(17, 29, 49, .94), rgba(12, 20, 36, .96));
}
.result-card.real { border-color: rgba(56, 205, 164, .3); }
.result-card.fake { border-color: rgba(251, 108, 145, .3); }
.result-title { color: #f1f5fc; font: 650 1.15rem "Bahnschrift", "Segoe UI", sans-serif; }
.result-label { color: #a0afc4; font-size: .75rem; }
.result-card.real .result-title { color: #63e3bd; }
.result-card.fake .result-title { color: #ff91a9; }
.upload-caption { color: #94a5bc; font-size: .78rem; line-height: 1.6; }
.workflow-step { padding-left: .7rem; border-left: 2px solid rgba(80, 173, 255, .4); }
.footer {
  margin-top: 2.35rem; padding-top: .9rem; border-top: 1px solid var(--line);
  color: #71819a; font-size: .7rem;
}
div[data-testid="stFileUploader"] {
  padding: .55rem; border: 1px dashed rgba(103, 169, 238, .32);
  border-radius: 13px; background: linear-gradient(145deg, rgba(11, 20, 36, .8), rgba(21, 31, 51, .6));
}
div[data-testid="stFileUploader"]:hover { border-color: rgba(81, 213, 232, .48); }
div[data-testid="stFileUploader"] section { border: 0; background: transparent; }
div[data-testid="stFileUploader"] button {
  border: 1px solid rgba(90, 169, 247, .3);
  border-radius: 9px;
  color: #cde7ff;
  background: rgba(48, 125, 210, .12);
  transition: background .18s ease, border-color .18s ease;
}
div[data-testid="stFileUploader"] button:hover {
  border-color: rgba(81, 213, 232, .55);
  background: rgba(48, 151, 210, .2);
}
div[data-testid="stButton"] > button, div[data-testid="stDownloadButton"] > button {
  border: 1px solid rgba(101, 164, 235, .26);
  border-radius: 10px;
  color: #dceaff;
  background: rgba(29, 52, 83, .72);
  transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease, background .18s ease;
}
div[data-testid="stButton"] > button:hover, div[data-testid="stDownloadButton"] > button:hover {
  border-color: rgba(81, 213, 232, .46);
  background: rgba(43, 82, 127, .8);
  box-shadow: 0 7px 22px rgba(44, 117, 202, .16);
  transform: translateY(-1px);
}
div[data-testid="stButton"] > button[kind="primary"] {
  border: 1px solid rgba(83, 194, 255, .48);
  color: #f3fbff;
  background: linear-gradient(105deg, #176fc0, #5645c7);
  box-shadow: 0 6px 20px rgba(54, 117, 218, .18);
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
  background: linear-gradient(105deg, #2182d8, #6653dc);
  box-shadow: 0 9px 26px rgba(71, 133, 234, .28);
}
[data-testid="stProgressBar"] > div > div { background: linear-gradient(90deg, var(--blue), var(--cyan), var(--violet)); }
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--line);
  border-radius: 12px;
  overflow: hidden;
}
[data-testid="stTabs"] button { color: #aab9cf; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #9fd9ff; }
@media (max-width: 760px) {
  .block-container { padding: 1.15rem 1rem 2rem; }
  .page-heading { flex-direction: column; }
  .hero { min-height: 260px; }
  .hero-copy { width: 100%; }
  .hero-visual { right: -8%; width: 44%; opacity: .27; }
  .section-title { margin-top: 1.25rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { scroll-behavior: auto !important; transition-duration: .01ms !important; }
}
</style>
"""


def inject_styles():
    st.markdown(STYLES, unsafe_allow_html=True)


def render_sidebar_brand():
    st.sidebar.markdown(
        """
        <div class="brand">
          <div class="brand-mark">D</div>
          <div>
            <div class="brand-title">DEEPTRACE</div>
            <div class="brand-subtitle">AI media forensics</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_heading(title, description, badge=None):
    badge_html = f'<span class="page-badge">{badge}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="page-heading">
          <div>
            <div class="eyebrow">DEEPTRACE / FORENSICS WORKSPACE</div>
            <h1>{title}</h1>
            <p>{description}</p>
          </div>
          {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(icon, label, value, note):
    st.markdown(
        f"""
        <div class="card">
          <div class="metric-top">
            <span class="metric-label">{label}</span>
            <span class="metric-icon">{icon}</span>
          </div>
          <div class="metric-value">{value}</div>
          <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_placeholder(icon, title, description):
    st.markdown(
        f"""
        <div class="placeholder-panel">
          <div>
            <div class="placeholder-icon">{icon}</div>
            <div class="placeholder-title">{title}</div>
            <div class="placeholder-copy">{description}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_detection_result(result, confidence, confidence_label="Model confidence"):
    result_class = "real" if result == "REAL" else "fake"
    st.markdown(
        f"""
        <div class="result-card {result_class}">
          <div class="result-label">MODEL ANALYSIS RESULT</div>
          <div class="result-title">{result}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"{confidence_label}: {confidence * 100:.2f}% · not a verified probability")
    st.progress(
        max(0.0, min(1.0, float(confidence))),
        text=confidence_label,
    )


def render_footer():
    st.markdown(
        '<div class="footer">DEEPTRACE &nbsp;·&nbsp; Student forensics workspace '
        "&nbsp;·&nbsp; Model inference runs only when explicitly requested.</div>",
        unsafe_allow_html=True,
    )
