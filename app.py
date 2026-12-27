import os, uuid, datetime as dt
import joblib, openai, shap
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config("Credit Risk Intelligence", ":material/credit_score:", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))
ORANGE, RED, GREEN, AMBER = "#ff7a1a", "#ff5c5c", "#3ddc97", "#ffc14d"

st.markdown("""<style>
[data-testid=stSidebar]{background:#161210;border-right:1px solid #2e2622}
[data-testid=stSidebar] label:has(input:checked){background:#ff7a1a26;box-shadow:inset 3px 0 #ff7a1a}
[data-testid=stSidebar] [role=radiogroup] label{width:100%;padding:8px 10px;border-radius:8px}
[data-testid=stMetric]{background:linear-gradient(145deg,#241c18,#191513);border:1px solid #332a25;border-radius:14px;padding:16px;transition:.2s}
[data-testid=stMetric]:hover{border-color:#ff7a1a}
.hero{background:linear-gradient(115deg,#8a3a08,#2a1a10 55%,#1b1715);border-radius:18px;padding:26px 30px;margin-bottom:18px}
.hero h1{margin:0;padding:0}.hero p{color:#e5d5cb;margin:6px 0 0}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load():
    path = lambda f: os.path.join(BASE, f)
    model = joblib.load(path("extra_trees_credit_model.pkl"))
    enc = {c: joblib.load(path(f"{c}_encoder.pkl")) for c in
           ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]}
    # Highest split per feature: larger inputs are treated the same as this
    top = {n: max(float(e.tree_.threshold[e.tree_.feature == i].max(initial=0)) for e in model.estimators_)
           for i, n in enumerate(model.feature_names_in_)}
    return model, enc, shap.TreeExplainer(model), top

model, encoders, explainer, limits = load()
history = st.session_state.setdefault("history", [])

def ai_explain(r):
    try:
        key = os.environ.get("GROQ_API_KEY") or st.secrets["GROQ_API_KEY"]
        client = openai.OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", timeout=30)
        factors = "\n".join(f"{f} = {r['inputs'][f]}: {v:+.4f}" for f, v in r["shap"])
        return client.responses.create(model="openai/gpt-oss-20b", input=f"""You explain a credit model output to an analyst.
Use ONLY the data below. Do not approve or reject, invent facts, or explain why a factor has its effect.
The model estimates the bad-credit class, not a verified default probability.
Do not treat Sex or Age as a reason for any action.
Risk score {r['score']:.2f}/100, {r['level']}. SHAP toward bad credit (positive raises, negative lowers):
{factors}
Write under 200 words with headings: Overall assessment; Factors increasing risk; Factors reducing risk;
Areas to verify; Analyst summary.""").output_text
    except Exception:
        return None

def assess(inputs):
    row = dict(inputs)
    for c, e in encoders.items():
        row[c] = e.transform([row[c]])[0]
    X = pd.DataFrame([row])[list(model.feature_names_in_)]
    p = dict(zip(model.classes_, model.predict_proba(X)[0]))  # 0 = bad, 1 = good
    values = explainer.shap_values(X)
    bad = list(model.classes_).index(0)
    values = values[bad] if isinstance(values, list) else values[:, :, bad]
    score = p[0] * 100
    level = "LOW RISK" if score < 30 else "MEDIUM RISK" if score < 60 else "HIGH RISK"
    r = dict(id="APP-" + uuid.uuid4().hex[:6].upper(), date=dt.datetime.now(dt.timezone.utc).strftime("%d %b %Y %H:%M UTC"),
             inputs=inputs, score=score, good=p[1] * 100, level=level,
             pred="Bad credit" if model.predict(X)[0] == 0 else "Good credit",
             shap=sorted(zip(X.columns, map(float, values[0])), key=lambda t: -abs(t[1])))
    r["ai"] = ai_explain(r)
    return r

def style(fig, h):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font_color="#f7f3f0")
    st.plotly_chart(fig)

def cards(r):
    c = st.columns(4)
    c[0].metric("Risk score", f"{r['score']:.2f}/100" if r else "—")
    c[1].metric("Predicted class", r["pred"] if r else "—")
    c[2].metric("Bad credit probability", f"{r['score']:.2f}%" if r else "—")
    c[3].metric("Good credit probability", f"{r['good']:.2f}%" if r else "—")

def results(r):
    color = {"LOW RISK": GREEN, "MEDIUM RISK": AMBER, "HIGH RISK": RED}[r["level"]]
    st.markdown(f"<h3 style='color:{color}'>{r['level']} · {r['id']}</h3>", unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        style(go.Figure(go.Indicator(mode="gauge+number", value=r["score"], number={"suffix": "/100", "valueformat": ".2f"},
              gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                     "steps": [{"range": [0, 30], "color": "#173327"}, {"range": [30, 60], "color": "#3a2e14"},
                               {"range": [60, 100], "color": "#3b1b1b"}]})), 270)
    with b:
        style(go.Figure(go.Bar(x=[r["good"], r["score"]], y=["Good credit", "Bad credit"], orientation="h",
              marker_color=[GREEN, RED], text=[f"{r['good']:.2f}%", f"{r['score']:.2f}%"])).update_xaxes(range=[0, 100]), 270)

pages = {"Overview": "dashboard", "Applicant Assessment": "person_add", "Risk Analysis": "speed",
         "Explainable AI": "psychology", "About the Model": "info"}
st.sidebar.markdown("## :orange[:material/credit_score:] Credit Risk Analytics")
page = st.sidebar.radio("Navigation", list(pages), format_func=lambda p: f":material/{pages[p]}: {p}", label_visibility="collapsed")
st.sidebar.caption("Decision support only. It does not approve or reject loans.")
r = history[-1] if history else None
st.markdown("<div class=hero><h1>Credit Risk Intelligence</h1><p>AI-powered credit assessment and explainable risk analytics.</p></div>", unsafe_allow_html=True)

if page == "Overview":
    st.write("Lenders lose money when risk is misjudged. This tool estimates whether an applicant looks like good or bad credit, shows which inputs drove that estimate, and flags what an analyst should review.")
    cards(r)
    if not r:
        st.info("No applicant assessed yet. Open **Applicant Assessment** in the sidebar.")
    else:
        results(r)
        if len(history) > 1:
            st.subheader("Predicted classes this session")
            n = pd.Series([h["pred"] for h in history]).value_counts()
            style(go.Figure(go.Pie(labels=n.index, values=n.values, hole=.65,
                  marker_colors=[RED if i == "Bad credit" else GREEN for i in n.index])), 260)
        st.subheader("Recent assessments")
        st.dataframe(pd.DataFrame([{"Reference": h["id"], "Date": h["date"], "Risk": h["level"], "Score": round(h["score"], 2)}
                                   for h in reversed(history)]), hide_index=True)

elif page == "Applicant Assessment":
    with st.form("applicant"):
        a, b = st.columns(2)
        pick = lambda col, label, name, opts: col.selectbox(label, opts)
        v = {"Age": a.number_input("Age", 18, 80, 30),
             "Sex": pick(b, "Sex", "Sex", ["male", "female"]),
             "Job": a.number_input("Job (0-3)", 0, 3, 1),
             "Housing": pick(b, "Housing", "Housing", ["own", "rent", "free"]),
             "Saving accounts": pick(a, "Saving Accounts", "s", ["little", "moderate", "rich", "quite rich"]),
             "Checking account": pick(b, "Checking Account", "c", ["little", "moderate", "rich"]),
             "Credit amount": a.number_input("Credit Amount", min_value=0, value=1000),
             "Duration": b.number_input("Duration (months)", min_value=1, value=12),
             "Purpose": st.selectbox("Purpose", ["radio/TV", "education", "furniture/equipment", "car", "business",
                                                 "domestic appliances", "repairs", "vacation/others"])}
        go_btn = st.form_submit_button("Predict Risk", type="primary")
    if go_btn:
        if v["Credit amount"] <= 0:
            st.error("Enter a credit amount above 0.")
        else:
            with st.spinner("Assessing applicant"):
                history.append(assess(v))
            r = history[-1]
            over = [k for k in ("Credit amount", "Duration") if v[k] > limits[k]]
            if over:
                st.warning(f"{', '.join(over)} is beyond what the model can distinguish. Treat this score with caution.")
            cards(r); results(r)

elif not r and page != "About the Model":
    st.info("Assess an applicant first to see this page.")

elif page == "Risk Analysis":
    cards(r); results(r)
    over = [k for k in ("Credit amount", "Duration") if r["inputs"][k] > limits[k]]
    if over:
        st.warning(f"{', '.join(over)} is outside the model's learned range.")
    st.subheader("Credit Analyst Recommendations")
    tips = {"Credit amount": "Review repayment capacity against the requested amount.",
            "Duration": "Check that the repayment term suits the applicant's cash flow.",
            "Saving accounts": "Verify savings information.", "Checking account": "Verify checking account information.",
            "Job": "Confirm employment details.", "Housing": "Confirm housing details.",
            "Purpose": "Confirm the stated loan purpose."}
    for f, value in r["shap"]:
        if value > 0 and f in tips:
            st.markdown(f"- {tips[f]} ({f} raised the estimate by {value * 100:.1f} points)")
    st.caption("Review suggestions, not lending decisions. Sex and age should not drive any lending action.")

elif page == "Explainable AI":
    st.write(f"SHAP values explain the **bad credit** class. Positive (red) pushes risk up; negative (green) pulls it down. They start from a base value of {explainer.expected_value[0] * 100:.0f} points and add up to this applicant's score.")
    d = r["shap"][::-1]
    style(go.Figure(go.Bar(x=[x for _, x in d], y=[f for f, _ in d], orientation="h",
          marker_color=[RED if x > 0 else GREEN for _, x in d], text=[f"{x:+.4f}" for _, x in d])), 380)
    for col, title, sign in zip(st.columns(2), ["Increasing risk", "Decreasing risk"], [1, -1]):
        col.subheader(title)
        for f, x in r["shap"]:
            if x * sign > 0:
                col.markdown(f"**{f}** ({r['inputs'][f]}): {x:+.4f}")
    with st.container(border=True):
        st.subheader(":orange[:material/auto_awesome:] AI Risk Insights")
        st.markdown(r["ai"] or "The AI explanation is unavailable. Check the GROQ_API_KEY secret. The prediction and SHAP results above are unaffected.")

else:
    st.subheader("About the model")
    st.markdown("""- **Model:** Extra Trees Classifier (scikit-learn), balanced class weights
- **Inputs:** nine applicant features, label-encoded as in training
- **Explainability:** SHAP TreeExplainer
- **AI summary:** gpt-oss-20b through Groq's OpenAI-compatible API
- **Risk bands:** low below 30, medium 30 to below 60, high 60 and above

**Limitations:** a portfolio decision-support demo, not a validated lending system. Probabilities are not calibrated default rates. The model uses sex and age, which would need fairness and legal review before real use. History lasts only for this browser session.""")
