"""
app.py
======
AI-BASED STUDENT PERFORMANCE PREDICTION SYSTEM  -  Streamlit web application

Run it with:   streamlit run app.py

Pages (chosen from the sidebar):
    Home | Dashboard | Predict Performance | Analytics | Prediction History | About Project
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

import utils

# ----------------------------------------------------------------------------
# Page settings + custom CSS (modern cards, fonts, colours)
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, label {
    font-family: 'Poppins', 'Segoe UI', sans-serif;
}
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1250px; }
#MainMenu, footer { visibility: hidden; }

/* Sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%); }
[data-testid="stSidebar"] * { color: #e0e7ff !important; }
[data-testid="stSidebar"] .stRadio label { padding: 6px 4px; font-weight: 500; }

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #06b6d4 100%);
    border-radius: 22px; padding: 48px 44px; color: white;
    box-shadow: 0 14px 34px rgba(79,70,229,.30); margin-bottom: 26px;
}
.hero h1 { font-size: 2.5rem; font-weight: 700; margin: 0 0 10px 0; color: white; }
.hero p  { font-size: 1.08rem; opacity: .95; margin: 0; max-width: 780px; line-height: 1.7; }
.hero .badge {
    display:inline-block; background: rgba(255,255,255,.2); border-radius: 30px;
    padding: 5px 16px; font-size: .82rem; margin-bottom: 16px; letter-spacing: .5px;
}

/* Cards */
.card {
    background: #ffffff; border-radius: 18px; padding: 22px 22px;
    box-shadow: 0 4px 18px rgba(30,27,75,.08); border: 1px solid #eef0ff;
    height: 100%;
}
.card h4 { margin: 8px 0 6px 0; color: #1e1b4b; font-weight: 600; }
.card p  { color: #475569; font-size: .92rem; margin: 0; line-height: 1.6; }
.card .icon { font-size: 2rem; }

.metric-card {
    border-radius: 18px; padding: 20px 22px; color: white; min-height: 112px;
    box-shadow: 0 8px 22px rgba(0,0,0,.12);
}
.metric-card .label { font-size: .85rem; opacity: .9; letter-spacing: .4px; }
.metric-card .value { font-size: 2rem; font-weight: 700; line-height: 1.25; }
.m1 { background: linear-gradient(135deg,#6366f1,#8b5cf6); }
.m2 { background: linear-gradient(135deg,#0ea5e9,#06b6d4); }
.m3 { background: linear-gradient(135deg,#10b981,#34d399); }
.m4 { background: linear-gradient(135deg,#f59e0b,#fb923c); }

.section-title { font-size: 1.5rem; font-weight: 700; color: #1e1b4b; margin: 6px 0 4px 0; }
.section-sub { color: #64748b; margin-bottom: 18px; }

/* Result box */
.result-box {
    border-radius: 20px; padding: 28px; text-align: center; color: white;
    box-shadow: 0 10px 28px rgba(0,0,0,.15);
}
.result-box .score { font-size: 3.4rem; font-weight: 700; line-height: 1.1; }
.result-box .cat   { font-size: 1.4rem; font-weight: 600; letter-spacing: .5px; }
.tip {
    background: #f8fafc; border-left: 5px solid #6366f1; border-radius: 10px;
    padding: 12px 16px; margin-bottom: 10px; color: #334155; font-size: .95rem;
}
.step {
    background: #eef2ff; border-radius: 14px; padding: 14px 18px; margin-bottom: 10px;
    color: #312e81; font-weight: 500;
}
div.stButton > button, div.stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed); color: white; border: none;
    border-radius: 12px; padding: .6rem 1.4rem; font-weight: 600;
}
div.stButton > button:hover, div.stDownloadButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover { filter: brightness(1.1); color: white; }

/* Responsive tweaks for small screens */
@media (max-width: 768px) {
    .hero { padding: 28px 22px; }
    .hero h1 { font-size: 1.7rem; }
    .metric-card .value { font-size: 1.5rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Cached loaders (so files are read only once)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_model():
    return utils.load_model()


@st.cache_data(show_spinner=False)
def get_dataset():
    return pd.read_csv(utils.DATA_PATH)


@st.cache_data(show_spinner=False)
def get_metrics():
    return utils.load_metrics()


def files_ready():
    return all(os.path.exists(p) for p in [utils.MODEL_PATH, utils.DATA_PATH, utils.METRICS_PATH])


def metric_card(label, value, css_class):
    st.markdown(
        f'<div class="metric-card {css_class}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def feature_card(icon, title, text):
    st.markdown(
        f'<div class="card"><div class="icon">{icon}</div><h4>{title}</h4><p>{text}</p></div>',
        unsafe_allow_html=True,
    )


def heading(title, sub=""):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="section-sub">{sub}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Sidebar navigation
# ----------------------------------------------------------------------------
PAGES = {
    "🏠 Home": "home",
    "📊 Dashboard": "dashboard",
    "🎯 Predict Performance": "predict",
    "📈 Analytics": "analytics",
    "🗂️ Prediction History": "history",
    "ℹ️ About Project": "about",
}

with st.sidebar:
    st.markdown("## 🎓 Student Predictor")
    st.caption("AI-Based Student Performance Prediction System")
    st.markdown("---")
    choice = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
    st.markdown("---")
    st.caption("B.Tech Computer Engineering\nCollege Project  •  Python + Streamlit + Scikit-learn")

page = PAGES[choice]

if not files_ready():
    st.error(
        "Model / dataset files are missing. Please run `python train_model.py` first, "
        "then restart the app."
    )
    st.stop()

model_bundle = get_model()
df = get_dataset()
metrics = get_metrics()


# ----------------------------------------------------------------------------
# PAGE: Home
# ----------------------------------------------------------------------------
def page_home():
    st.markdown(
        """
        <div class="hero">
            <div class="badge">🎓 B.Tech COMPUTER ENGINEERING PROJECT</div>
            <h1>AI-Based Student Performance Prediction System</h1>
            <p>Enter a student's study hours, attendance, previous marks and assignment marks.
            Our machine learning model predicts the final exam marks, classifies the performance
            and gives personalised suggestions to improve.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    best = metrics["results"][metrics["best_model"]]
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Students in Dataset", f"{metrics['total_rows']}", "m1")
    with c2: metric_card("Best Model", metrics["best_model"], "m2")
    with c3: metric_card("R² Accuracy", f"{best['R2'] * 100:.1f}%", "m3")
    with c4: metric_card("Average Error (MAE)", f"{best['MAE']:.2f} marks", "m4")

    st.markdown("<br>", unsafe_allow_html=True)
    heading("✨ Key Features", "Everything you need to understand and improve student results")
    cols = st.columns(3)
    items = [
        ("🎯", "Marks Prediction", "Predicts final exam marks using Random Forest and Linear Regression."),
        ("🏅", "Performance Category", "Classifies students as Excellent, Good, Average or Needs Improvement."),
        ("💡", "Smart Suggestions", "Gives personalised study tips based on each student's strengths and weaknesses."),
        ("📈", "Interactive Analytics", "Explore the dataset with interactive Plotly charts and heatmaps."),
        ("🗂️", "Prediction History", "Every prediction is saved so teachers can review past results."),
        ("⬇️", "CSV Reports", "Download single-student reports or the full history as CSV files."),
    ]
    for i, (icon, title, text) in enumerate(items):
        with cols[i % 3]:
            feature_card(icon, title, text)
            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    heading("🚀 How to use", "Just three simple steps")
    st.markdown('<div class="step">1️⃣  Open <b>Predict Performance</b> from the sidebar.</div>', unsafe_allow_html=True)
    st.markdown('<div class="step">2️⃣  Fill in the student form and click <b>Predict</b>.</div>', unsafe_allow_html=True)
    st.markdown('<div class="step">3️⃣  View the result, read the suggestions and download the CSV report.</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# PAGE: Dashboard
# ----------------------------------------------------------------------------
def page_dashboard():
    heading("📊 Dashboard Overview", "A quick summary of the training dataset and the saved predictions")
    history = utils.load_history()

    avg_final = df["final_marks"].mean()
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total Students", f"{len(df)}", "m1")
    with c2: metric_card("Average Final Marks", f"{avg_final:.1f}", "m2")
    with c3: metric_card("Average Attendance", f"{df['attendance'].mean():.1f}%", "m3")
    with c4: metric_card("Predictions Made", f"{len(history)}", "m4")
    st.markdown("<br>", unsafe_allow_html=True)

    cats = df["final_marks"].apply(utils.classify_performance)
    left, right = st.columns(2)
    with left:
        counts = cats.value_counts().reindex(list(utils.CATEGORY_COLORS.keys())).fillna(0).reset_index()
        counts.columns = ["Category", "Students"]
        fig = px.pie(counts, names="Category", values="Students", hole=0.5,
                     color="Category", color_discrete_map=utils.CATEGORY_COLORS,
                     title="Performance Category Distribution")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.histogram(df, x="final_marks", nbins=25, title="Distribution of Final Marks",
                           color_discrete_sequence=["#4f46e5"])
        fig.update_layout(bargap=0.05, xaxis_title="Final Marks", yaxis_title="Number of Students")
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        fig = px.scatter(df, x="study_hours", y="final_marks", color="attendance",
                         color_continuous_scale="Viridis", title="Study Hours vs Final Marks",
                         labels={"study_hours": "Study Hours / Day", "final_marks": "Final Marks"})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### 🕒 Latest Predictions")
        if history.empty:
            st.info("No predictions yet. Go to **Predict Performance** to make your first one.")
        else:
            st.dataframe(history.tail(6).iloc[::-1][["timestamp", "student_name", "predicted_marks", "category"]],
                         use_container_width=True, hide_index=True)


# ----------------------------------------------------------------------------
# PAGE: Predict
# ----------------------------------------------------------------------------
def page_predict():
    heading("🎯 Student Performance Prediction", "Register the student and enter the academic details below")

    with st.form("student_form", clear_on_submit=False):
        st.markdown("##### 👤 Student Registration")
        c1, c2 = st.columns(2)
        name = c1.text_input("Student Name", placeholder="e.g. Rahul Sharma")
        sid = c2.text_input("Student ID", placeholder="e.g. CE2024015")

        st.markdown("##### 📚 Academic Information")
        c3, c4 = st.columns(2)
        study_hours = c3.number_input("Study hours per day (0 - 24)", min_value=0.0, max_value=24.0,
                                      value=None, step=0.5, placeholder="e.g. 5")
        attendance = c4.number_input("Attendance percentage (0 - 100)", min_value=0.0, max_value=100.0,
                                     value=None, step=1.0, placeholder="e.g. 85")
        c5, c6 = st.columns(2)
        previous = c5.number_input("Previous exam marks (0 - 100)", min_value=0.0, max_value=100.0,
                                   value=None, step=1.0, placeholder="e.g. 72")
        assignment = c6.number_input("Assignment marks (0 - 100)", min_value=0.0, max_value=100.0,
                                     value=None, step=1.0, placeholder="e.g. 78")
        submitted = st.form_submit_button("🔮 Predict Performance")

    if submitted:
        clean, errors = utils.validate_inputs(name, sid, study_hours, attendance, previous, assignment)
        if errors:
            for e in errors:
                st.error(f"⚠️ {e}")
        else:
            predicted = utils.predict_marks(model_bundle, clean["study_hours"], clean["attendance"],
                                            clean["previous_marks"], clean["assignment_marks"])
            category = utils.classify_performance(predicted)
            record = utils.make_record(clean, predicted, category, model_bundle["model_name"])
            utils.add_to_history(record)
            st.session_state["last_result"] = {"record": record, "clean": clean}
            st.success("✅ Prediction completed and saved to history.")

    result = st.session_state.get("last_result")
    if result:
        show_result(result["record"], result["clean"])


def show_result(record, clean):
    predicted, category = record["predicted_marks"], record["category"]
    color = utils.CATEGORY_COLORS[category]
    st.markdown("---")
    heading("📋 Prediction Result", f"Student: {record['student_name']}  •  ID: {record['student_id']}")

    left, right = st.columns([1, 1.3])
    with left:
        st.markdown(
            f'<div class="result-box" style="background:{color}">'
            f'<div>Predicted Final Marks</div><div class="score">{predicted:.1f} / 100</div>'
            f'<div class="cat">{category}</div></div>',
            unsafe_allow_html=True,
        )
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=predicted,
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                   "steps": [{"range": [0, 50], "color": "#fee2e2"}, {"range": [50, 70], "color": "#fef3c7"},
                             {"range": [70, 85], "color": "#dbeafe"}, {"range": [85, 100], "color": "#dcfce7"}]},
        ))
        gauge.update_layout(height=260, margin=dict(l=30, r=45, t=30, b=10))
        st.plotly_chart(gauge, use_container_width=True)
    with right:
        st.markdown("#### 💡 Personalised Study Suggestions")
        for tip in utils.generate_suggestions(clean["study_hours"], clean["attendance"],
                                              clean["previous_marks"], clean["assignment_marks"], category):
            st.markdown(f'<div class="tip">{tip}</div>', unsafe_allow_html=True)

    # Compare the student with the class average
    st.markdown("#### 📊 Student vs Class Average")
    labels = ["Study Hours (x10)", "Attendance", "Previous Marks", "Assignment Marks"]
    student_vals = [clean["study_hours"] * 10, clean["attendance"], clean["previous_marks"], clean["assignment_marks"]]
    avg_vals = [df["study_hours"].mean() * 10, df["attendance"].mean(),
                df["previous_marks"].mean(), df["assignment_marks"].mean()]
    fig = go.Figure()
    fig.add_bar(name="This Student", x=labels, y=student_vals, marker_color="#4f46e5")
    fig.add_bar(name="Class Average", x=labels, y=avg_vals, marker_color="#94a3b8")
    fig.update_layout(barmode="group", height=340, yaxis_title="Value")
    st.plotly_chart(fig, use_container_width=True)

    report = pd.DataFrame([record])
    st.download_button("⬇️ Download Student Report (CSV)", report.to_csv(index=False).encode("utf-8"),
                       file_name=f"report_{record['student_id']}.csv", mime="text/csv")


# ----------------------------------------------------------------------------
# PAGE: Analytics
# ----------------------------------------------------------------------------
def page_analytics():
    heading("📈 Student Performance Analytics", "Understand what affects the final marks")
    tab1, tab2, tab3, tab4 = st.tabs(["🔥 Correlation", "🤖 Model Comparison", "🌲 Feature Importance", "🔍 Explore Data"])

    with tab1:
        features = utils.FEATURES + ["final_marks"]
        corr = df[features].corr().round(2)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                        title="Correlation Heatmap (Plotly)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("A value near 1 means a strong positive relationship with final marks.")
        fig2 = px.box(df.assign(Category=df["final_marks"].apply(utils.classify_performance)),
                      x="Category", y="attendance", color="Category",
                      color_discrete_map=utils.CATEGORY_COLORS, title="Attendance by Performance Category",
                      category_orders={"Category": list(utils.CATEGORY_COLORS.keys())})
        st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        res = metrics["results"]
        table = pd.DataFrame(res).T.round(4)
        table.index.name = "Model"
        st.markdown(f"**Best model: {metrics['best_model']}** (highest R² score on {metrics['test_rows']} unseen test students)")
        st.dataframe(table, use_container_width=True)
        long = table.reset_index().melt(id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="Error")
        fig = px.bar(long, x="Metric", y="Error", color="Model", barmode="group",
                     color_discrete_sequence=["#38bdf8", "#4f46e5"], title="Error Metrics (lower is better)")
        st.plotly_chart(fig, use_container_width=True)
        r2 = table.reset_index()
        fig = px.bar(r2, x="Model", y="R2", color="Model", color_discrete_sequence=["#38bdf8", "#4f46e5"],
                     title="R² Score (higher is better)", range_y=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        model = model_bundle["model"].named_steps["model"]
        if hasattr(model, "feature_importances_"):
            imp = pd.DataFrame({"Feature": utils.FEATURES, "Importance": model.feature_importances_}).sort_values("Importance")
            title = "Feature Importance (Random Forest)"
        else:
            imp = pd.DataFrame({"Feature": utils.FEATURES, "Importance": np.abs(model.coef_)}).sort_values("Importance")
            title = "Absolute Coefficients (Linear Regression)"
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h", title=title,
                     color_discrete_sequence=["#7c3aed"])
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Longer bar = that input has more effect on the predicted marks.")

    with tab4:
        x_col = st.selectbox("X axis", utils.FEATURES, index=0)
        y_col = st.selectbox("Y axis", utils.FEATURES + ["final_marks"], index=4)
        fig = px.scatter(df, x=x_col, y=y_col, color="final_marks", color_continuous_scale="Plasma",
                         trendline="ols" if _has_statsmodels() else None, title=f"{x_col} vs {y_col}")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("##### Statistical summary")
        st.dataframe(df[utils.FEATURES + ["final_marks"]].describe().round(2), use_container_width=True)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        sns.kdeplot(data=df, x="final_marks", fill=True, color="#4f46e5", ax=ax)
        ax.set_title("Density of Final Marks (Seaborn)")
        st.pyplot(fig)
        plt.close(fig)


def _has_statsmodels():
    try:
        import statsmodels  # noqa: F401
        return True
    except ImportError:
        return False


# ----------------------------------------------------------------------------
# PAGE: History
# ----------------------------------------------------------------------------
def page_history():
    heading("🗂️ Prediction History", "All predictions saved by this system")
    history = utils.load_history()
    if history.empty:
        st.info("No predictions saved yet. Make a prediction first.")
        return

    c1, c2 = st.columns([2, 1])
    search = c1.text_input("🔎 Search by student name or ID", "")
    cat_filter = c2.multiselect("Filter by category", list(utils.CATEGORY_COLORS.keys()))

    shown = history.copy()
    if search.strip():
        s = search.strip().lower()
        shown = shown[shown["student_name"].astype(str).str.lower().str.contains(s, regex=False)
                      | shown["student_id"].astype(str).str.lower().str.contains(s, regex=False)]
    if cat_filter:
        shown = shown[shown["category"].isin(cat_filter)]

    st.caption(f"Showing {len(shown)} of {len(history)} records")
    st.dataframe(shown.iloc[::-1], use_container_width=True, hide_index=True)

    fig = px.bar(shown.iloc[::-1].head(15), x="student_name", y="predicted_marks", color="category",
                 color_discrete_map=utils.CATEGORY_COLORS, title="Predicted Marks (latest 15 records)")
    st.plotly_chart(fig, use_container_width=True)

    d1, d2 = st.columns([1, 1])
    with d1:
        st.download_button("⬇️ Download History (CSV)", shown.to_csv(index=False).encode("utf-8"),
                           file_name="prediction_history.csv", mime="text/csv")
    with d2:
        if st.button("🗑️ Clear All History"):
            utils.clear_history()
            st.session_state.pop("last_result", None)
            st.rerun()


# ----------------------------------------------------------------------------
# PAGE: About
# ----------------------------------------------------------------------------
def page_about():
    heading("ℹ️ About the Project", "AI-Based Student Performance Prediction System")
    st.markdown(
        """
        **Aim:** To predict the final exam marks of a student from four simple inputs and to give
        helpful advice, so that weak students can be supported *before* the exam.

        **How it works**
        1. A synthetic dataset of students is generated and cleaned.
        2. Two models (**Linear Regression** and **Random Forest Regressor**) are trained and compared.
        3. The best model is saved with **Joblib** (`model.pkl`).
        4. This **Streamlit** app loads the model and predicts marks for new students.
        """
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🧰 Technology Stack")
        st.markdown("- Python 3\n- Streamlit (web interface)\n- Pandas & NumPy (data)\n- Scikit-learn (machine learning)\n"
                    "- Matplotlib, Seaborn & Plotly (charts)\n- Joblib (model saving)")
    with c2:
        st.markdown("#### 🏅 Performance Categories")
        st.markdown("- **Excellent:** 85 and above\n- **Good:** 70 to 84.9\n- **Average:** 50 to 69.9\n- **Needs Improvement:** below 50")
    st.markdown("#### 📐 Model Results (test set)")
    st.dataframe(pd.DataFrame(metrics["results"]).T.round(4), use_container_width=True)
    st.info("Note: the dataset is synthetic (computer generated) and is meant for learning and demonstration.")


PAGE_FUNCS = {
    "home": page_home, "dashboard": page_dashboard, "predict": page_predict,
    "analytics": page_analytics, "history": page_history, "about": page_about,
}
PAGE_FUNCS[page]()

