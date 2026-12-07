"""XAI Trust Dashboard: explore explanations, or run the user study.

Run: uv run streamlit run app.py
"""
import hmac
import html
import json

from datetime import date, datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from xai import analysis, progress, questions, storage, study_text
from xai.data import ARTIFACTS, DEFINITIONS, SECTIONS

st.set_page_config(page_title="Loan application review", layout="wide")

INK, MUTED, RULE = "#1E2A33", "#5C6B73", "#C9D3D6"
STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;800&display=swap');
:root { --paper:#F5F7F4; --sheet:#FFFFFF; --ink:#1E2A33; --muted:#5C6B73; --rule:#C9D3D6;
        --approve:#1F5FA8; --reject:#C4661F; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp button, .stApp input, .stApp textarea { font-family:'Public Sans', sans-serif; }
.stApp h1 { font-weight:800; font-size:2.1rem; letter-spacing:-0.015em; line-height:1.15; }
.stApp h5 { font-weight:600; font-size:1.05rem; }
.block-container { max-width:1180px; padding-top:2.5rem; }

/* The application form: a single sheet with fill-in lines. */
.sheet { background:var(--sheet); border:1px solid var(--rule); border-top:5px solid var(--ink);
         padding:1.1rem 1.4rem 1.3rem; }
.sheet-head { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:0.9rem; }
.sheet-head h3 { margin:0; padding:0; font-size:1.1rem; font-weight:600; color:var(--ink); }
.sheet-head span { font-size:0.85rem; color:var(--muted); font-variant-numeric:tabular-nums; }
dl.fields { margin:0; }
/* Term definitions: hovering, focusing or tapping a field name shows what it means. */
.stApp .sheet p.terms-hint { display:flex; align-items:center; gap:0.4rem; margin:0 0 0.4rem; font-size:0.8rem;
                             color:var(--muted); }
.info-mark { display:inline-flex; flex:none; align-items:center; justify-content:center; width:0.95rem;
             height:0.95rem; border:1px solid var(--muted); border-radius:50%; font-size:0.62rem; font-weight:700;
             font-style:normal; color:var(--muted); line-height:1; }
.term { position:relative; cursor:pointer; text-decoration:underline dotted var(--muted); text-underline-offset:3px; }
.term:hover, .term:focus { color:var(--ink); text-decoration-color:var(--ink); outline:none; }
.term:focus-visible { outline:2px solid var(--approve); outline-offset:2px; }
.term::after { content:attr(data-tip); position:absolute; left:0; top:calc(100% + 0.45rem); z-index:30;
               width:15rem; padding:0.5rem 0.65rem; border-radius:4px; background:var(--ink); color:#FFFFFF;
               font-size:0.8rem; font-weight:400; line-height:1.4; text-align:left; white-space:normal;
               box-shadow:0 4px 12px rgba(30,42,51,0.25); opacity:0; visibility:hidden; pointer-events:none; }
.term:hover::after, .term:focus::after { opacity:1; visibility:visible; }
@media (prefers-reduced-motion:no-preference) { .term::after { transition:opacity 0.12s ease-out; } }
.stApp .sheet h4.form-section { margin:1rem 0 0.1rem; padding:0; font-size:0.92rem; font-weight:700;
                                color:var(--ink); }
.stApp .sheet .sheet-head + h4.form-section { margin-top:0.2rem; }
.code-card { max-width:26rem; margin:0.4rem 0 1.2rem; }
.stApp .sheet p.code { margin:0; font-size:1.9rem; font-weight:800; letter-spacing:0.12em; color:var(--ink);
                       font-variant-numeric:tabular-nums; }
.stApp .sheet p.sheet-note { margin:0.8rem 0 0; font-size:0.8rem; color:var(--muted); }
dl.fields div { display:grid; grid-template-columns:minmax(9rem, 45%) 1fr; gap:1rem; align-items:baseline;
                border-bottom:1px dotted var(--rule); padding:0.38rem 0; }
dl.fields dt { font-size:0.84rem; color:var(--muted); font-weight:400; }
dl.fields dd { margin:0; font-size:0.95rem; font-weight:500; color:var(--ink); min-width:0;
               overflow-wrap:anywhere; }

/* The system's assessment: a second sheet beside the application, coloured by its decision. */
.sheet.assessment { margin-bottom:1.1rem; }
.sheet.assessment.approve { border-top-color:var(--approve); --decision:var(--approve); }
.sheet.assessment.reject { border-top-color:var(--reject); --decision:var(--reject); }
.sheet.assessment.hidden { border-top-color:var(--muted); --decision:var(--muted); }
.stApp .sheet.assessment.hidden p.decision { font-size:1.7rem; }
.stApp .sheet p.decision { margin:0 0 0.9rem; font-size:2.6rem; font-weight:800; line-height:1; letter-spacing:-0.02em;
            color:var(--decision); }
.meter .track { position:relative; height:10px; border-radius:5px;
                background:linear-gradient(90deg, rgba(196,102,31,0.22) 50%, rgba(31,95,168,0.22) 50%); }
.meter .line { position:absolute; top:-5px; bottom:-5px; width:2px; margin-left:-1px; background:var(--ink); }
.meter .dot { position:absolute; top:50%; width:18px; height:18px; margin:-9px 0 0 -9px; border-radius:50%;
              background:var(--decision); border:3px solid var(--sheet); box-shadow:0 0 0 1px var(--decision); }
.meter .ends { display:flex; justify-content:space-between; margin-top:0.45rem; font-size:0.8rem; color:var(--muted); }
.stApp .meter p { margin:0.35rem 0 0; font-size:0.85rem; color:var(--muted); }
.stApp .sheet p.outcome { margin:0.8rem 0 0; padding-top:0.6rem; border-top:1px dotted var(--rule); font-size:0.9rem; }
.outcome b.wrong { color:var(--reject); }

/* Sidebar: the case register. */
[data-testid="stSidebar"] h2 { font-size:1.35rem; font-weight:800; letter-spacing:-0.01em; margin-bottom:0; }
[data-testid="stSidebar"] h4 { font-size:0.95rem; font-weight:600; margin:1.3rem 0 0.2rem; padding:0;
                               color:#E9EEEB; border-top:1px solid #3A4A55; padding-top:1rem; }
[data-testid="stSidebar"] { min-width:320px; max-width:320px; }
.st-key-register [data-testid="stElementContainer"], .st-key-register [data-testid="stRadio"],
.st-key-register [data-testid="stRadioGroup"], .st-key-register [data-testid="stRadioGroup"] > div,
.st-key-register label[data-testid="stRadioOption"] { width:100% !important; }
.st-key-register [role="radiogroup"] { gap:0; }
.st-key-filter [data-testid="stButtonGroup"] button { padding:4px 10px; }
.st-key-register [role="radiogroup"] label { align-self:stretch; width:auto; margin:0; padding:0.5rem 0.6rem; border-bottom:1px solid #3A4A55;
                                      cursor:pointer; }
.st-key-register [role="radiogroup"] label > div > div:first-child { display:none; }
.st-key-register [role="radiogroup"] label:hover { background:#2A3944; }
.st-key-register [role="radiogroup"] label:has(input:checked) { background:#2A3944; box-shadow:inset 3px 0 0 #8DB4E2; }
.st-key-register [role="radiogroup"] label:has(input:focus-visible) { outline:2px solid #8DB4E2; outline-offset:-2px; }

/* Survey: the questionnaire is another sheet in the file. */
[class*="st-key-sheet_"] { background:var(--sheet); border:1px solid var(--rule); border-top:5px solid var(--ink);
                           padding:0.6rem 1.4rem 1.2rem; margin-top:0.6rem; }
.q-section { margin:1.2rem 0 0.2rem; }
.q-section h4 { margin:0; padding:0; font-size:1.08rem; font-weight:700; color:var(--ink); }
.q-section p { margin:0.15rem 0 0; font-size:0.88rem; color:var(--muted); }
[class*="st-key-q_"] { border-top:1px dotted var(--rule); padding:0.9rem 0 0.4rem; }
.q-head { display:flex; gap:0.9rem; align-items:baseline; }
.q-num { flex:0 0 2rem; font-weight:800; font-size:1.05rem; color:var(--muted); font-variant-numeric:tabular-nums; }
.q-text { margin:0; font-size:1rem; font-weight:500; color:var(--ink); line-height:1.4; }
[class*="st-key-q_"] [data-testid="stRadio"], [class*="st-key-q_"] [data-testid="stTextArea"] { margin-left:2.9rem; }
@media (max-width:640px) {
  [class*="st-key-q_"] [data-testid="stRadio"], [class*="st-key-q_"] [data-testid="stTextArea"] { margin-left:0; }
}

/* Answer options as buttons, all the same width. */
[class*="st-key-q_"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
[class*="st-key-q_"] [data-testid="stElementContainer"]:has([data-testid="stTextArea"]) { width:100% !important; }
[class*="st-key-q_first"] { border-top:none; }
/* Streamlit wraps each option in its own div, so the radio group itself is the grid. Five equal columns:
   every scale reads in one row and every button on the page has the same width. */
[class*="st-key-q_"] [data-testid="stRadioGroup"] { display:grid !important; width:100%;
                                                    grid-template-columns:repeat(5, minmax(0, 1fr)); gap:0.45rem; }
[class*="st-key-q_"] label[data-testid="stRadioOption"] {
  width:100%; min-height:3.6rem; margin:0; padding:0.4rem 0.45rem; box-sizing:border-box;
  display:flex; align-items:center; justify-content:center; text-align:center;
  background:#EEF2F0; border:1px solid var(--rule); border-radius:6px; cursor:pointer; }
[class*="st-key-q_"] label[data-testid="stRadioOption"] > div > div:first-child { display:none; }
[class*="st-key-q_"] label[data-testid="stRadioOption"] p { font-size:0.82rem; line-height:1.25; color:var(--ink);
                                                             hyphens:auto; }
[class*="st-key-q_"] label[data-testid="stRadioOption"]:hover { border-color:var(--ink); }
[class*="st-key-q_"] label[data-testid="stRadioOption"]:has(input:checked) { background:var(--ink); border-color:var(--ink); }
[class*="st-key-q_"] label[data-testid="stRadioOption"]:has(input:checked) p { color:#FFFFFF; font-weight:600; }
/* Agreement scales: a lighter tint and a lighter selected slate than the decision and prediction questions. */
[class*="st-key-q_agree"] label[data-testid="stRadioOption"] { background:#F6F8F7; border-color:#D5DDDF; }
[class*="st-key-q_agree"] label[data-testid="stRadioOption"]:hover { border-color:#4E6472; }
[class*="st-key-q_agree"] label[data-testid="stRadioOption"]:has(input:checked) { background:#4E6472;
                                                                                 border-color:#4E6472; }
[class*="st-key-q_"] label[data-testid="stRadioOption"]:has(input:focus-visible) { outline:2px solid var(--approve);
                                                                                   outline-offset:2px; }
@media (max-width:640px) {
  [class*="st-key-q_"] [data-testid="stRadioGroup"] { grid-template-columns:1fr; }
  [class*="st-key-q_"] label[data-testid="stRadioOption"] { min-height:2.8rem; }
}

/* "Clear" under a ranking row: a quiet text control, aligned with the options. */
[class*="st-key-clear_"] { margin-left:2.9rem; }
[class*="st-key-clear_"] button { min-height:0; padding:0.1rem 0; color:var(--muted); }
[class*="st-key-clear_"] button p { font-size:0.84rem; text-decoration:underline; text-underline-offset:2px; }
[class*="st-key-clear_"] button:hover p { color:var(--ink); }
@media (max-width:640px) { [class*="st-key-clear_"] { margin-left:0; } }

/* The brief under each part's title. */
.brief { max-width:46rem; margin:-0.3rem 0 1.2rem; padding:0.6rem 0.9rem; border-left:4px solid var(--ink);
         background:#EEF2F0; }
.brief-step { display:block; font-size:0.8rem; font-weight:700; color:var(--muted); }
.stApp .brief p { margin:0.15rem 0 0; font-size:0.95rem; color:var(--ink); line-height:1.45; }

.st-key-scroll_top { display:none; }

/* Why the button is disabled. */
.st-key-gate [data-testid="stElementContainer"] { align-self:flex-end; width:auto !important; }
.gate { margin:1rem 0 0.4rem; font-size:0.92rem; color:var(--reject); font-weight:500; text-align:right; }
.gate.ok { color:var(--muted); font-weight:400; }
.st-key-gate_left .gate { text-align:left; }

/* Participant information: the one floating element. */
.st-key-info_fab { position:fixed; right:1.5rem; bottom:1.5rem; z-index:1000; width:auto !important; }
.st-key-info_fab button { width:3.1rem; height:3.1rem; min-height:0; padding:0; border-radius:50%; border:none;
                          background:var(--ink); color:#FFFFFF; box-shadow:0 3px 10px rgba(30,42,51,0.28); }
.st-key-info_fab button p { font-size:1.3rem; font-weight:800; }
.st-key-info_fab button:hover { background:#2E3F4B; color:#FFFFFF; }
.st-key-info_fab button:focus-visible { outline:3px solid var(--approve); outline-offset:3px; }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

CONDITION_NAMES = {
    "black_box": "Prediction only",
    "lime": "LIME explanation",
    "shap": "SHAP explanation",
    "plain_language": "Plain-language explanation",
}
APPROVE, REJECT = "#1F5FA8", "#C4661F"  # blue / orange: distinguishable with colour-vision deficiency
# Every scale point is named; answers are stored as their position (1 = first label).
AGREE = ["Strongly disagree", "Disagree", "Neither agree nor disagree", "Agree", "Strongly agree"]
CONFIDENCE = ["Not at all confident", "Slightly confident", "Moderately confident", "Very confident",
              "Completely confident"]
FAMILIARITY = ["Not at all familiar", "Slightly familiar", "Somewhat familiar", "Moderately familiar",
               "Extremely familiar"]
LENDING = ["No", "Yes, personally (e.g. my own loans)", "Yes, professionally"]
RANKS = ["Most useful", "Second most useful", "Least useful"]

# Adapted from the Trust in Automation scale (Jian, Bisantz & Drury, 2000).
TRUST_ITEMS = {
    "trust_1": "I can trust the system's recommendations.",
    "trust_2": "The system's recommendations are reliable.",
    "trust_3": "I am confident in the system's recommendations.",
    "trust_4": "I would rely on this system to help make loan decisions.",
    "trust_5_rev": "The system's recommendations could be misleading.",
    "trust_6_rev": "I am wary of this system.",
}
UNDERSTANDING_ITEM = {"understand_self": "I understand why the system made this recommendation."}
# Adapted from the Explanation Satisfaction Scale (Hoffman et al., 2018).
SATISFACTION_ITEMS = {
    "sat_1": "The explanation helps me understand how the system works.",
    "sat_2": "The explanation is satisfying.",
    "sat_3": "The explanation has sufficient detail.",
    "sat_4": "The explanation is easy to follow.",
}


@st.cache_resource
def load_explanations():
    return json.loads((ARTIFACTS / "explanations.json").read_text())


@st.cache_resource
def load_metrics():
    return json.loads((ARTIFACTS / "model_comparison.json").read_text())


EXP = load_explanations()
LABELS = EXP["labels"]


# ---------- rendering ----------

def term(feature):
    """A field name that shows its definition on hover, keyboard focus or tap."""
    text = html.escape(DEFINITIONS[feature], quote=True)
    return (f"<span class='term' tabindex='0' aria-label='{html.escape(LABELS[feature], quote=True)}: {text}' "
            f"data-tip='{text}'>{html.escape(LABELS[feature])}</span>")


def applicant_panel(case):
    sections = []
    for title, features in SECTIONS:
        fields = "".join(f"<div><dt>{term(f)}</dt>"
                         f"<dd>{html.escape(case['applicant'][f])}</dd></div>" for f in features)
        sections.append(f"<h4 class='form-section'>{html.escape(title)}</h4><dl class='fields'>{fields}</dl>")
    st.markdown(f"<div class='sheet'><div class='sheet-head'><h3>Loan application</h3>"
                f"<span>Ref. {html.escape(case['id'])}</span></div>"
                f"<p class='terms-hint'><span class='info-mark' aria-hidden='true'>i</span>"
                f"Unsure what a term means? Hover over it to see a short definition.</p>"
                f"{''.join(sections)}"
                f"<p class='sheet-note'>A historical application from a public research dataset (Germany, 1994). "
                f"Amounts are in Deutsche Mark (DM).</p></div>",
                unsafe_allow_html=True)


def hidden_assessment():
    """The assessment sheet in the same place as on the review page, with the recommendation withheld."""
    st.markdown("<div class='sheet assessment hidden'><div class='sheet-head'><h3>System assessment</h3></div>"
                "<p class='decision'>Recommendation hidden</p>"
                "<p class='sheet-note'>The system has assessed this application. Predict its recommendation in the "
                "questions below.</p></div>", unsafe_allow_html=True)


def prediction_card(case, show_outcome=False):
    """The system's assessment: decision, confidence and where the case sits against the 50% line."""
    approved, p = case["approved"], case["proba_approve"]
    kind = "approve" if approved else "reject"
    outcome = ""
    if show_outcome:
        correct = approved == case["actual_good"]
        outcome = (f"<p class='outcome'>Actual outcome: {'good' if case['actual_good'] else 'bad'} credit. "
                   f"<b class='{'' if correct else 'wrong'}'>The system was {'right' if correct else 'wrong'}.</b></p>")
    st.markdown(
        f"<div class='sheet assessment {kind}'>"
        f"<div class='sheet-head'><h3>System assessment</h3><span>{max(p, 1 - p):.0%} confident</span></div>"
        f"<p class='decision'>{kind.capitalize()}</p>"
        f"<div class='meter' role='img' aria-label='Estimated chance of approval {p:.0%}; "
        f"applications above 50% are approved'>"
        f"<div class='track'><span class='line' style='left:50%'></span>"
        f"<span class='dot' style='left:{p:.1%}'></span></div>"
        f"<div class='ends'><span>Reject</span><span>Approve</span></div>"
        f"<p>Estimated chance of approval: {p:.0%}. Applications above the line at 50% are approved.</p>"
        f"</div>{outcome}</div>", unsafe_allow_html=True)


def bar_chart(labels, weights, xlabel):
    labels, weights = labels[::-1], weights[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 0.4 * len(labels) + 0.8))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.barh(labels, weights, color=[APPROVE if w > 0 else REJECT for w in weights], height=0.62)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    ax.tick_params(colors=INK, labelsize=10, length=0)
    ax.grid(axis="x", color=RULE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    fig.tight_layout()
    return fig


def lime_view(case, top=8):
    st.markdown("##### LIME explanation")
    st.caption("Each bar shows a condition about this applicant and how much it moved the system's "
               "local estimate. Blue bars support approval, orange bars support rejection.")
    rules = case["lime"][:top]
    fig = bar_chart([r["rule"] for r in rules], [r["weight"] for r in rules], "Weight towards approval")
    st.pyplot(fig)
    plt.close(fig)


def shap_view(case, top=8):
    st.markdown("##### SHAP explanation")
    st.caption("The system starts from the average applicant. "
               "Each bar shows how much a feature of this applicant moved that estimate up (blue) or down (orange).")
    items = sorted(case["shap"].items(), key=lambda kv: abs(kv[1]), reverse=True)
    shown, rest = items[:top], items[top:]
    labels = [f"{LABELS[f]} = {case['applicant'][f]}" for f, _ in shown]
    weights = [v for _, v in shown]
    if rest:
        labels.append(f"{len(rest)} other features")
        weights.append(sum(v for _, v in rest))
    if EXP["shap_units"].startswith("probability"):
        fig = bar_chart(labels, [w * 100 for w in weights], "Change in chance of approval (percentage points)")
        note = (f"Average applicant {EXP['shap_base']:.0%} + contributions = "
                f"{case['proba_approve']:.0%} chance of approval for this applicant.")
    else:
        fig = bar_chart(labels, weights, f"Contribution ({EXP['shap_units']})")
        note = f"Contributions are in {EXP['shap_units']}."
    st.pyplot(fig)
    plt.close(fig)
    st.caption(note)


def plain_language_view(case):
    st.markdown("##### Explanation")
    n = case["narrative"]
    st.markdown(n["headline"])
    st.markdown("The factors that influenced the system most:")
    st.markdown("\n".join(f"1. {r}" for r in n["reasons"]))
    st.markdown(n["summary"])


VIEWS = {"lime": lime_view, "shap": shap_view, "plain_language": plain_language_view}


def show_case(case, condition):
    form, decision = st.columns([1, 1], gap="large")
    with form:
        applicant_panel(case)
    with decision:
        prediction_card(case)
        if condition in VIEWS:
            VIEWS[condition](case)


# ---------- explore mode ----------

def explore(cid, compare, top, show_outcome):
    st.title("Loan application review", anchor=False)
    if cid is None:
        st.info("No applications match this filter. Choose another filter in the sidebar.")
        return
    case = EXP["cases"][cid]
    views = {"lime": lambda: lime_view(case, top), "shap": lambda: shap_view(case, top),
             "plain_language": lambda: plain_language_view(case)}
    form, decision = st.columns([1, 1], gap="large")
    with form:
        applicant_panel(case)
    with decision:
        prediction_card(case, show_outcome)
        if compare:
            views["plain_language"]()
        else:
            for tab, cond in zip(st.tabs(["LIME", "SHAP", "Plain language"]), views):
                with tab:
                    views[cond]()
    if compare:
        st.write("")
        lime_col, shap_col = st.columns(2, gap="large")
        with lime_col:
            views["lime"]()
        with shap_col:
            views["shap"]()

    st.write("")
    with st.expander("Model comparison and global feature importance"):
        m = load_metrics()
        st.markdown(f"Black-box model: **{m['chosen'].replace('_', ' ')}** (chosen by cross-validated ROC-AUC).")
        st.table({name.replace("_", " ").capitalize(): {**{f"CV {k}": v for k, v in r["cv"].items()},
                                                         **{f"Test {k}": v for k, v in r["test"].items()}}
                  for name, r in m["results"].items()})
        if (ARTIFACTS / "shap_global.png").exists():
            st.image(str(ARTIFACTS / "shap_global.png"),
                     caption="Average influence of each feature across the 200 test applicants (SHAP).")


# ---------- sidebar (Explore mode) ----------

FILTERS = {
    "All": lambda c: True,
    "Approved": lambda c: c["approved"],
    "Rejected": lambda c: not c["approved"],
    "Errors": lambda c: c["approved"] != c["actual_good"],
}


def hide_sidebar():
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl']"
                "{display:none}</style>", unsafe_allow_html=True)


def participant_link() -> str:
    """The study link for this deployment, e.g. https://<app>.streamlit.app/?mode=study."""
    base = (getattr(st.context, "url", None) or "http://localhost:8501").split("?")[0].rstrip("/")
    return f"{base}/?mode=study"


def researcher_password() -> str | None:
    try:
        return st.secrets.get("RESEARCHER_PASSWORD")
    except Exception:  # no secrets file locally
        return None


def researcher_unlocked() -> bool:
    """Explore mode shows every response, so online it sits behind a password."""
    password = researcher_password()
    if not password or st.session_state.get("researcher"):
        return True
    hide_sidebar()
    st.title("Researcher sign-in", anchor=False)
    st.markdown("This page is for the researcher. If you are taking part in the study, "
                "use the link you were sent.")
    with st.form("signin"):
        entered = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            if hmac.compare_digest(entered.encode(), password.encode()):
                st.session_state["researcher"] = True
                st.rerun()
            st.error("Incorrect password. Check the RESEARCHER_PASSWORD secret and try again.")
    return False


def sidebar():
    """Researcher console: mode, case register, display options and study status."""
    sb = st.sidebar
    sb.markdown("## Loan review lab")
    sb.caption("XAI trust study, MSc in Artificial Intelligence, NCI")
    mode = sb.segmented_control("Mode", ["Explore", "Participant preview", "Analysis"], default="Explore",
                                key="mode", help="Participant preview runs the study exactly as participants see it. "
                                                 "Analysis tracks participation and runs the statistics.")
    mode = mode or "Explore"
    settings = {"mode": mode}

    if mode == "Explore":
        register = sb.container()
        sb.markdown("#### Display")
        settings["compare"] = sb.toggle("Compare all explanations", help="Show LIME, SHAP and plain language together.")
        settings["top"] = sb.slider("Factors shown in charts", 3, 8, 8)
        settings["show_outcome"] = sb.toggle("Show actual outcome", value=True,
                                             help="Reveal whether the applicant really had good credit.")

        with register:
            st.markdown("#### Applications")
            filters = list(FILTERS) if settings["show_outcome"] else list(FILTERS)[:3]
            chosen = st.segmented_control("Show", filters, default="All", key="filter",
                                          label_visibility="collapsed") or "All"
            if chosen not in filters:
                chosen = "All"
            ids = [cid for cid, c in EXP["cases"].items() if FILTERS[chosen](c)]

            def row(cid):
                c = EXP["cases"][cid]
                text = f"**Ref. {cid}** :gray[{'approved' if c['approved'] else 'rejected'}]"
                if settings["show_outcome"] and c["approved"] != c["actual_good"]:
                    text += " :orange[model wrong]"
                return text

            with st.container(key="register"):
                settings["cid"] = st.radio("Application", ids, format_func=row, key="case",
                                           label_visibility="collapsed") if ids else None

    sb.markdown("#### Study")
    total, done = storage.counts()
    sb.markdown(f"{total} participants started, {done} completed.")
    sb.caption(f"Participant link (responses saved to {storage.backend()})")
    if not study_is_open():
        sb.caption("Closed to participants until the STUDY_OPEN secret is set to true.")
    sb.code(participant_link(), language=None)
    if total:
        sb.download_button("Download responses (CSV)", storage.export().to_csv(index=False),
                           "responses.csv", "text/csv", use_container_width=True)

    m = load_metrics()
    sb.caption(f"Model: {m['chosen'].replace('_', ' ')}, cross-validated ROC-AUC "
               f"{m['results'][m['chosen']]['cv']['roc_auc']:.2f}")
    return settings


# ---------- analysis mode ----------

CONDITION_NAMES = {"black_box": "No explanation", "lime": "LIME", "shap": "SHAP", "plain_language": "Plain language"}
CONDITION_COLOURS = {"black_box": "#9AA7AD", "lime": "#4E6472", "shap": "#1F5FA8", "plain_language": "#2E7D6B"}
MEASURES = {"trust": "Trust (1-5)", "understand": "Self-rated understanding (1-5)",
            "satisfaction": "Explanation satisfaction (1-5)", "factor_correct": "Picked the top factor",
            "forward_correct": "Predicted the next decision"}


@st.cache_data(ttl=60, show_spinner="Loading responses...")
def load_study_data(database: str):
    """Participants and responses, read-only. `database` keys the cache so it never mixes databases."""
    return storage.participants(), storage.export(), datetime.now(timezone.utc)


def funnel_chart(table):
    labels, values = table["page"].tolist()[::-1], table["participants"].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(labels) + 0.7))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    bars = ax.barh(labels, values, color=[APPROVE if l == progress.COMPLETED else INK for l in labels], height=0.6)
    ax.bar_label(bars, padding=4, color=INK, fontsize=9)
    ax.set_xlabel("Participants who reached this page", color=MUTED, fontsize=9)
    ax.tick_params(colors=INK, labelsize=9, length=0)
    ax.set_xlim(0, max(values + [1]) * 1.12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    fig.tight_layout()
    return fig


def means_chart(scores):
    """Mean and standard deviation per condition for the three rating measures."""
    measures = ["trust", "understand", "satisfaction"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    width = 0.2
    for i, cond in enumerate(storage.CONDITIONS):
        rows = scores[scores["condition"] == cond]
        means = [rows[m].mean() for m in measures]
        sds = [rows[m].std() for m in measures]
        xs = [j + (i - 1.5) * width for j in range(len(measures))]
        ax.bar(xs, means, width * 0.92, yerr=sds, capsize=3, label=CONDITION_NAMES[cond],
               color=CONDITION_COLOURS[cond], error_kw={"elinewidth": 0.8, "ecolor": MUTED})
    ax.set_xticks(range(len(measures)), ["Trust", "Understanding", "Satisfaction"])
    ax.set_ylim(1, 5.4)
    ax.set_ylabel("Mean (1-5), bars show ±1 SD", color=MUTED, fontsize=9)
    ax.tick_params(colors=INK, labelsize=9, length=0)
    ax.grid(axis="y", color=RULE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.legend(frameon=False, fontsize=8, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    return fig


def p_text(p):
    return "–" if p is None else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def p_equals(p):
    """'p = 0.123' or 'p < 0.001'."""
    text = p_text(p)
    return f"p {text}" if text.startswith("<") else f"p = {text}"


def verdict(p):
    if p is None:
        return "Not testable (no variation)"
    return "Significant (p < .05)" if p < 0.05 else "Not significant"


def alpha_text(a):
    if a is None:
        return "–", "not enough data"
    label = ("excellent" if a >= 0.9 else "good" if a >= 0.8 else "acceptable" if a >= 0.7
             else "questionable" if a >= 0.6 else "poor")
    return f"{a:.2f}", label


def participation_section(prog, responses):
    total = len(prog)
    done = int((prog["status"] == "Completed").sum())
    active = int((prog["status"] == "In progress").sum())
    left = int((prog["status"] == "Abandoned").sum())
    minutes = prog["minutes"].dropna()
    cols = st.columns(5)
    cols[0].metric("Started", total, help="Passed the consent page.")
    cols[1].metric("Completed", done, help=f"{done / total:.0%} of those who started." if total else None)
    cols[2].metric("In progress", active, help=f"Active in the last {int(progress.IDLE.total_seconds() // 60)} minutes.")
    cols[3].metric("Abandoned", left, help="Not finished and inactive for over an hour.")
    cols[4].metric("Median time to finish", f"{minutes.median():.0f} min" if len(minutes) else "–")

    st.markdown("##### Where participants stop")
    funnel, where = st.columns([3, 2], gap="large")
    with funnel:
        st.pyplot(funnel_chart(progress.reached(prog)), use_container_width=True)
    with where:
        table = progress.stopped(prog)
        if table.empty:
            st.markdown("Nobody has left part-way so far.")
        else:
            worst = table["Abandoned"].idxmax()
            if table["Abandoned"].max() > 0:
                share = table["Abandoned"].max() / max(left, 1)
                st.markdown(f"Most drop-outs leave on **{worst}** ({table['Abandoned'].max()} of {left}, "
                            f"{share:.0%}).")
            st.dataframe(table.rename_axis("Stopped on"), use_container_width=True)
            st.caption("The page each unfinished participant was on when they stopped: the page after the "
                       "last one they submitted.")

    st.markdown("##### Counterbalancing")
    balance = progress.order_balance(prog)
    st.dataframe(balance.rename(columns={"order": "Order", "sequence": "Condition sequence",
                                         "started": "Started", "completed": "Completed"}),
                 hide_index=True, use_container_width=True)
    if done and balance["completed"].max() - balance["completed"].min() > 1:
        st.warning("The condition orders are unbalanced among completed participants. The counterbalancing "
                   "assumes each order is about equally represented.")

    over_time, people = st.columns(2, gap="large")
    with over_time:
        st.markdown("##### Sessions per day")
        daily = pd.DataFrame({"day": prog["started"].map(lambda t: t.date()), "status": prog["status"]})
        per_day = (daily.assign(started=1, completed=daily["status"].eq("Completed").astype(int))
                   .groupby("day")[["started", "completed"]].sum())
        per_day.index = [d.isoformat() for d in per_day.index]  # ISO dates sort in date order
        st.bar_chart(per_day.rename(columns={"started": "Started", "completed": "Completed"}),
                     stack=False, color=[INK, APPROVE], height=260, x_label="", y_label="Sessions")
    with people:
        st.markdown("##### Who completed it")
        bg = progress.background(responses, prog[prog["status"] == "Completed"]["code"], FAMILIARITY, LENDING)
        for item, question in (("ai_familiarity", "Familiarity with AI"),
                               ("lending_experience", "Made or assessed lending decisions")):
            st.dataframe(bg[item].rename("Completed participants").rename_axis(question).to_frame(),
                         use_container_width=True)

    with st.expander(f"All sessions ({total})"):
        shown = prog.assign(started=prog["started"].map(lambda t: t.strftime("%d %b %H:%M")),
                            last_activity=prog["last_activity"].map(lambda t: t.strftime("%d %b %H:%M")))
        st.dataframe(shown.rename(columns={"code": "Code", "order": "Order", "started": "Started (UTC)",
                                           "status": "Status", "pages_done": "Pages submitted",
                                           "stopped_on": "Stopped on", "minutes": "Minutes to finish",
                                           "last_activity": "Last activity (UTC)"}),
                     hide_index=True, use_container_width=True)


def results_section(res, scores, responses):
    n = res["participants"]
    if n == 0:
        st.info(res["note"])
        return
    if "note" in res:
        st.warning(f"{n} completed participant{'s' if n != 1 else ''}. {res['note']} The averages below are "
                   "descriptive only.")

    st.markdown("##### Averages by condition")
    rows = []
    for cond in storage.CONDITIONS:
        part = scores[scores["condition"] == cond]
        row = {"Condition": CONDITION_NAMES[cond]}
        for m in ("trust", "understand", "satisfaction"):
            vals = part[m].dropna()
            row[MEASURES[m]] = f"{vals.mean():.2f} ± {vals.std():.2f}" if len(vals) > 1 else (
                f"{vals.mean():.2f}" if len(vals) else "–")
        for m in ("factor_correct", "forward_correct"):
            vals = part[m].dropna()
            row[MEASURES[m]] = f"{vals.mean():.0%} ({int(vals.sum())}/{len(vals)})" if len(vals) else "–"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Mean ± standard deviation. Satisfaction is only asked after an explanation. The two accuracy "
               "measures are the share of correct answers.")
    st.pyplot(means_chart(scores), use_container_width=True)

    if "trust" not in res:
        return

    st.markdown("##### Reliability of the questionnaires")
    rel = res["reliability_cronbach_alpha"]
    st.dataframe(pd.DataFrame([{"Scale": name, "Cronbach's alpha": alpha_text(rel[key])[0],
                                "Interpretation": alpha_text(rel[key])[1]}
                               for key, name in (("trust", "Trust (6 items)"),
                                                 ("satisfaction", "Explanation satisfaction (4 items)"))]),
                 hide_index=True, use_container_width=True)

    st.markdown("##### Do the four conditions differ?")
    tests = []
    for m in ("trust", "understand"):
        f = res[m]["friedman"]
        tests.append({"Measure": MEASURES[m], "Test": "Friedman",
                      "Statistic": "–" if f["chi2"] is None else f"χ² = {f['chi2']:.2f}",
                      "p": p_text(f["p"]), "Result": verdict(f["p"])})
    for m in ("factor_correct", "forward_correct"):
        q = res[m]["cochran_q"]
        tests.append({"Measure": MEASURES[m], "Test": "Cochran's Q",
                      "Statistic": "–" if q["Q"] is None else f"Q = {q['Q']:.2f}",
                      "p": p_text(q["p"]), "Result": verdict(q["p"])})
    rank = res["usefulness_rank"]["friedman"]
    if rank:
        tests.append({"Measure": "Usefulness ranking", "Test": "Friedman",
                      "Statistic": "–" if rank["chi2"] is None else f"χ² = {rank['chi2']:.2f}",
                      "p": p_text(rank["p"]), "Result": verdict(rank["p"])})
    st.dataframe(pd.DataFrame(tests), hide_index=True, use_container_width=True)

    st.markdown("##### Each explanation compared with no explanation")
    pairs = []
    for m in ("trust", "understand"):
        for cond, v in res[m]["vs_black_box"].items():
            pairs.append({"Measure": MEASURES[m], "Explanation": CONDITION_NAMES[cond],
                          "Median difference": f"{v['median_difference']:+.2f}",
                          "p (Holm-corrected)": p_text(v["p_holm"]), "Result": verdict(v["p_holm"])})
    st.dataframe(pd.DataFrame(pairs), hide_index=True, use_container_width=True)
    st.caption("Wilcoxon signed-rank tests, Holm-corrected for three comparisons. A positive difference "
               "means higher than with no explanation.")

    useful, link = st.columns(2, gap="large")
    with useful:
        st.markdown("##### Usefulness ranking")
        ranks = res["usefulness_rank"]
        st.dataframe(pd.DataFrame([{"Explanation": CONDITION_NAMES[k], "Mean rank": v,
                                    "Ranked most useful": ranks["ranked_first"].get(k, 0)}
                                   for k, v in sorted(ranks["mean_rank"].items(), key=lambda kv: kv[1])]),
                     hide_index=True, use_container_width=True)
        st.caption("1 = most useful, 3 = least useful.")
    with link:
        st.markdown("##### Satisfaction and trust")
        sp = res["satisfaction_vs_trust"]
        rho = "–" if sp["spearman_rho"] is None else f"{sp['spearman_rho']:.2f}"
        st.markdown(f"Spearman ρ = **{rho}**, {p_equals(sp['p'])}, over {sp['observations']} ratings.")
        st.caption("Each participant contributes up to three ratings (one per explanation), so these are not "
                   "independent and the p-value is optimistic.")

    comments = responses[(responses["item"] == "comment") & responses["value"].fillna("").str.strip().ne("")
                         & responses["completed_at"].notna()]["value"]
    with st.expander(f"Participant comments ({len(comments)})"):
        for c in comments:
            st.markdown(f"> {html.escape(c)}")
        if comments.empty:
            st.markdown("No comments yet.")


def analysis_mode():
    st.title("Study analysis", anchor=False)
    participants, responses, loaded = load_study_data(storage.database_url())
    top = st.columns([3, 1])
    top[0].caption(f"Live data from {storage.backend()}, loaded {loaded.strftime('%d %b %Y %H:%M')} UTC. "
                   "This page only reads the data; nothing is changed.")
    if top[1].button("Refresh data", use_container_width=True):
        load_study_data.clear()
        st.rerun()
    if participants.empty:
        st.info("No one has started the study yet.")
        return

    first = datetime.fromisoformat(participants["started_at"].min()).date()
    since = st.date_input("Include sessions started on or after", value=first, min_value=first,
                          max_value=max(date.today(), first), key="analysis_since",
                          help="Set this to the main study's first day to leave out pilot sessions.")
    participants = participants[participants["started_at"].str[:10] >= since.isoformat()]
    responses = responses[responses["started_at"].str[:10] >= since.isoformat()]
    if participants.empty:
        st.info("No sessions started on or after this date.")
        return

    st.header("Participation", anchor=False)
    prog = progress.participant_progress(participants, responses)
    participation_section(prog, responses)

    st.header("Results", anchor=False)
    done = int((prog["status"] == "Completed").sum())
    st.markdown(f"Runs the planned statistical analysis on the **{done} completed participant"
                f"{'s' if done != 1 else ''}** above. Unfinished sessions are never included.")
    if st.button("Run analysis", type="primary", disabled=done == 0):
        res = analysis.analyse(responses)
        scores = res.pop("_scores", None)
        if scores is None and done:
            scores = analysis.preview(responses)
        st.session_state["analysis_run"] = {"res": res, "scores": scores, "since": since,
                                            "at": datetime.now(timezone.utc), "n": done}
    run = st.session_state.get("analysis_run")
    if not run:
        return
    if run["since"] != since or run["n"] != done:
        st.info("The data or the date filter changed since this run. Run the analysis again to update it.")
    st.caption(f"Analysis run at {run['at'].strftime('%d %b %Y %H:%M')} UTC on {run['n']} completed participants.")
    results_section(run["res"], run["scores"], responses)
    downloads = st.columns(2)
    downloads[0].download_button("Download results (JSON)", json.dumps(run["res"], indent=2), "results.json",
                                 "application/json", use_container_width=True)
    if run["scores"] is not None and not run["scores"].empty:
        downloads[1].download_button("Download scores per participant (CSV)", run["scores"].to_csv(index=False),
                                     "scores_by_condition.csv", "text/csv", use_container_width=True)


# ---------- study mode ----------

def clear_answer(key):
    st.session_state[key] = None


class Questionnaire:
    """Numbered questions on one survey page; remembers which are still unanswered."""

    def __init__(self, page):
        self.page, self.n, self.missing = page, 0, []

    def section(self, title, note=None):
        note = f"<p>{html.escape(note)}</p>" if note else ""
        st.markdown(f"<div class='q-section'><h4>{html.escape(title)}</h4>{note}</div>", unsafe_allow_html=True)

    def _head(self, text):
        self.n += 1
        st.markdown(f"<div class='q-head'><span class='q-num'>{self.n}</span>"
                    f"<p class='q-text'>{html.escape(text)}</p></div>", unsafe_allow_html=True)

    def _key(self, variant=""):
        return f"q_{'first_' if self.n == 0 else ''}{variant}{self.page}_{self.n + 1}"

    def ask(self, text, options, key, format_func=str, variant="", on_change=None, clearable=False):
        with st.container(key=self._key(variant)):
            self._head(text)
            value = st.radio(text, options, index=None, key=key, format_func=format_func,
                             horizontal=True, label_visibility="collapsed", on_change=on_change)
            if clearable and value is not None:
                st.button("Clear", key=f"clear_{key}", type="tertiary", on_click=clear_answer, args=(key,),
                          help="Remove this answer")
        if value is None:
            self.missing.append(self.n)
        return value

    def scale(self, text, labels, key, variant=None, on_change=None, clearable=False):
        """A named rating scale; returns the chosen position (1 = first label) or None."""
        if variant is None:
            variant = "agree_" if labels is AGREE else ""
        value = self.ask(text, labels, key, variant=variant, on_change=on_change, clearable=clearable)
        return None if value is None else labels.index(value) + 1

    def comment(self, text, key):
        with st.container(key=self._key()):
            self._head(text)
            return st.text_area(text, key=key, label_visibility="collapsed")


def gated_button(label, problem, done="All questions answered.", align="right"):
    """A primary button that stays disabled while `problem` says what is missing."""
    with st.container(key="gate" if align == "right" else "gate_left"):
        if problem:
            st.markdown(f"<p class='gate'>{html.escape(problem)}</p>", unsafe_allow_html=True)
        elif done:
            st.markdown(f"<p class='gate ok'>{html.escape(done)}</p>", unsafe_allow_html=True)
        return st.button(label, type="primary", disabled=bool(problem), help=problem or None)


def missing_message(missing):
    return f"Answer all questions to continue ({len(missing)} left)." if missing else None


@st.dialog("About this study", width="large")
def study_information():
    st.markdown(study_text.INFORMATION)
    st.markdown("##### What you agreed to")
    st.markdown("\n".join(f"- {line}" for line in study_text.CONSENT_STATEMENTS))
    st.markdown(f"To stop taking part, close this page. Questions: {study_text.RESEARCHER_EMAIL} "
                f"(researcher) or {study_text.SUPERVISOR_EMAIL} (supervisor).")


def info_button():
    if st.button("?", key="info_fab", help="About this study: what it involves, your rights and who to contact"):
        study_information()


def short_name(label):
    return label.split(" (")[0]


def claim_rank_for(kind, kinds):
    """Keep ranks unique: if another explanation already holds the chosen rank, clear it there.
    Only reachable by keyboard, since taken ranks cannot be clicked (see lock_taken_ranks)."""
    def claim():
        chosen = st.session_state.get(f"rank_{kind}")
        for other in kinds:
            if other != kind and chosen is not None and st.session_state.get(f"rank_{other}") == chosen:
                st.session_state[f"rank_{other}"] = None
    return claim


def lock_taken_ranks(kinds):
    """Grey out, and block clicks on, each rank another explanation already holds, and say who holds it."""
    rules = []
    for kind in kinds:
        for other, label in kinds.items():
            taken = st.session_state.get(f"rank_{other}")
            if other == kind or taken is None:
                continue
            option = (f'[class*="st-key-q_"][class*="rank_{kind}_"] [data-testid="stRadioGroup"] '
                      f'> div:nth-child({RANKS.index(taken) + 1}) label')
            rules.append(f"{option} {{ opacity:0.5; pointer-events:none; cursor:not-allowed; }}")
            rules.append(f'{option} p::after {{ content:"Given to {short_name(label)}"; display:block; '
                         f"font-size:0.72rem; font-weight:400; }}")
    if rules:
        st.markdown(f"<style>{' '.join(rules)}</style>", unsafe_allow_html=True)


# What each part asks of the participant. Worded neutrally: it says what is on screen, never how to judge it.
SHOWN = {
    "black_box": "the system's recommendation, this time without an explanation",
    "lime": "the system's recommendation, with a chart explaining it",
    "shap": "the system's recommendation, with a chart explaining it",
    "plain_language": "the system's recommendation, with a short written explanation",
}
REVIEW_BRIEF = ("Read the loan application and {shown}. Then answer the questions below: which factor you think "
                "mattered most, and how you see the system. There are no right or wrong answers about your views.")
PREDICT_BRIEF = ("Here is a new applicant. The system has assessed this application, but its recommendation is "
                 "hidden. Read the application and predict what you think the system recommended, based on what "
                 "you have seen so far.")


def part_brief(step, text):
    """The short instruction under each part's title; step 1 = review, step 2 = predict."""
    st.markdown(f"<div class='brief'><span class='brief-step'>Step {step} of 2</span>"
                f"<p>{html.escape(text)}</p></div>", unsafe_allow_html=True)


def factor_question(q, case, key):
    """'Which factor influenced the decision most?' Scored against the explanation the participant saw."""
    options, shap_top, lime_top = questions.factor_options(case)
    answer = q.ask("Which factor do you think influenced the system's recommendation the most?",
                   options, key, format_func=LABELS.get)
    return {"top_factor_answer": answer, "top_factor_correct": answer == shap_top,
            "top_factor_matches_lime": answer == lime_top}


def study_is_open() -> bool:
    """Online, the participant link stays closed until the STUDY_OPEN secret is set to true (after ethical
    approval). Locally (SQLite) it is always open for development and testing."""
    if not storage.backend().startswith("Supabase"):
        return True
    try:
        return str(st.secrets.get("STUDY_OPEN", "false")).lower() == "true"
    except Exception:
        return False


def scroll_to_top(page):
    """Start each new study page at the top. Streamlit keeps the scroll position across reruns, so on a phone the
    next part would otherwise open where the previous Next button was. The page id makes the snippet new (and so
    run) only when the page changes, not on every answer."""
    with st.container(key="scroll_top"):
        st.html(f"""<script data-page="{html.escape(page)}">
            for (const el of [document.scrollingElement, ...document.querySelectorAll(
                    '[data-testid="stMain"], [data-testid="stAppViewContainer"], section.main, .stMain')]) {{
                if (el) el.scrollTop = 0;
            }}
            window.scrollTo(0, 0);
        </script>""", unsafe_allow_javascript=True)


def study(preview=False):
    s = st.session_state
    s.setdefault("step", "consent")
    scroll_to_top(f"{s.step}-{s.get('block', 0)}")
    if not preview and not study_is_open():
        st.title("How do people judge AI loan decisions?", anchor=False)
        st.markdown(study_text.CLOSED)
        return

    if s.step == "consent":
        st.title("How do people judge AI loan decisions?", anchor=False)
        st.markdown(study_text.INFORMATION)
        st.markdown("##### Consent")
        st.markdown("\n".join(f"- {line}" for line in study_text.CONSENT_STATEMENTS))
        agreed = st.checkbox(study_text.CONSENT_CHECKBOX)
        if gated_button("Start", None if agreed else "Tick the consent box above to start.", done=None, align="left"):
            s.pid, s.order = storage.new_participant()
            s.block, s.step = 0, "background"
            st.rerun()

    elif s.step == "background":
        st.title("Before we begin", anchor=False)
        st.markdown("Two short questions about you. There are no right or wrong answers.")
        with st.container(key="sheet_background"):
            q = Questionnaire("background")
            ai = q.scale("How familiar are you with artificial intelligence or machine learning?",
                         FAMILIARITY, "bg_ai")
            loans = q.ask("Have you ever made or assessed lending or credit decisions?", LENDING, "bg_loans")
        if gated_button("Continue", missing_message(q.missing)):
            storage.save(s.pid, -1, "background", "", {"ai_familiarity": ai, "lending_experience": loans})
            s.step = "explained"
            st.rerun()

    elif s.step in ("explained", "forward"):
        block, condition = s.block, s.order[s.block]
        spec = EXP["blocks"][block]
        st.progress(block / 4, text=f"Part {block + 1} of 4")
        key = f"b{block}_{s.step}"

        if s.step == "explained":
            case = EXP["cases"][spec["explained"]]
            st.title(f"Part {block + 1}: review this decision", anchor=False)
            part_brief(1, REVIEW_BRIEF.format(shown=SHOWN[condition]))
            show_case(case, condition)
            with st.container(key=f"sheet_{key}"):
                q = Questionnaire(key)
                q.section("The decision")
                answers = factor_question(q, case, f"{key}_factor")
                q.section("Your view of the system", "How much do you agree with each statement?")
                answers |= {k: q.scale(text, AGREE, f"{key}_{k}") for k, text in (TRUST_ITEMS | UNDERSTANDING_ITEM).items()}
                if condition != "black_box":
                    q.section("The explanation", "How much do you agree with each statement about the explanation?")
                    answers |= {k: q.scale(text, AGREE, f"{key}_{k}") for k, text in SATISFACTION_ITEMS.items()}
            if gated_button("Next", missing_message(q.missing)):
                storage.save(s.pid, block, condition, case["id"], answers)
                s.step = "forward"
                st.rerun()
        else:
            case = EXP["cases"][spec["forward"]]
            st.title(f"Part {block + 1}: predict the system", anchor=False)
            part_brief(2, PREDICT_BRIEF)
            form, assessment = st.columns([1, 1], gap="large")
            with form:
                applicant_panel(case)
            with assessment:
                hidden_assessment()
            with st.container(key=f"sheet_{key}"):
                q = Questionnaire(key)
                q.section("Your prediction")
                guess = q.ask("The system will recommend to...", ["Approve", "Reject"], f"{key}_guess")
                conf = q.scale("How confident are you in your prediction?", CONFIDENCE, f"{key}_conf")
            go = gated_button("Next", missing_message(q.missing))
            if go:
                storage.save(s.pid, block, condition, case["id"], {
                    "forward_guess": guess, "forward_confidence": conf,
                    "forward_correct": (guess == "Approve") == case["approved"]})
                s.block += 1
                s.step = "explained" if s.block < 4 else "final"
                st.rerun()

    elif s.step == "final":
        st.title("Last questions", anchor=False)
        st.markdown("You saw three kinds of explanation. Rank them from most to least useful.")
        kinds = {"lime": "LIME (bar chart of conditions)", "shap": "SHAP (bar chart of feature contributions)",
                 "plain-language": "Plain language (written sentences)"}
        lock_taken_ranks(kinds)
        with st.container(key="sheet_final"):
            q = Questionnaire("final")
            q.section("Usefulness of the explanations",
                      "Each rank can be given to one explanation only. To reuse a rank, clear it on the "
                      "explanation that has it first.")
            ranks = {k: q.scale(text, RANKS, f"rank_{k}", variant=f"rank_{k}_", on_change=claim_rank_for(k, kinds),
                                clearable=True)
                     for k, text in kinds.items()}
            q.section("Anything else?")
            comment = q.comment(study_text.COMMENT_LABEL, "comment")
        if gated_button("Submit my answers", missing_message(q.missing)):
            storage.save(s.pid, 4, "final", "", {**{f"rank_{k}": r for k, r in ranks.items()}, "comment": comment})
            storage.complete(s.pid)
            s.step = "done"
            st.rerun()

    else:
        st.title("Thank you!", anchor=False)
        st.markdown("Your responses have been saved.")
        st.markdown(f"<div class='sheet code-card'><div class='sheet-head'><h3>Your participant code</h3></div>"
                    f"<p class='code'>{html.escape(s.pid)}</p>"
                    f"<p class='sheet-note'>Keep this code if you might want to withdraw your answers within "
                    f"{study_text.WITHDRAW_DAYS} days (see below).</p></div>", unsafe_allow_html=True)
        st.markdown(study_text.debrief(s.pid))
        st.markdown("You can now close this page.")

    info_button()


# Participants get a link ending in ?mode=study, which hides the sidebar and Explore mode.
if st.query_params.get("mode") == "study":
    hide_sidebar()
    study()
elif researcher_unlocked():
    opts = sidebar()
    if opts["mode"] == "Explore":
        explore(opts["cid"], opts["compare"], opts["top"], opts["show_outcome"])
    elif opts["mode"] == "Analysis":
        analysis_mode()
    else:
        study(preview=True)
