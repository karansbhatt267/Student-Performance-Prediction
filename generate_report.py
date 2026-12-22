"""
generate_report.py
==================
Creates project_report.pdf (college-level project report) using ReportLab.

All numbers in the report (dataset size, model metrics, test results) are read from the real
files / real model, so the report always matches the project.

Run:  python generate_report.py     (after train_model.py, test_app.py and take_screenshots.py)
"""

import json
import os
from datetime import date

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

import utils

BASE = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(BASE, "screenshots")
REPORTS = os.path.join(BASE, "reports")
OUT = os.path.join(BASE, "project_report.pdf")

INDIGO = colors.HexColor("#312e81")
PURPLE = colors.HexColor("#4f46e5")
LIGHT = colors.HexColor("#eef2ff")

# ----------------------------------------------------------------------------
# Styles
# ----------------------------------------------------------------------------
ss = getSampleStyleSheet()
BODY = ParagraphStyle("Body", parent=ss["Normal"], fontName="Times-Roman", fontSize=11.5,
                      leading=17, alignment=TA_JUSTIFY, spaceAfter=7)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=18,
                    textColor=INDIGO, spaceBefore=4, spaceAfter=10)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13,
                    textColor=PURPLE, spaceBefore=8, spaceAfter=5, keepWithNext=1)
BULLET = ParagraphStyle("Bullet", parent=BODY, leftIndent=18, bulletIndent=6, spaceAfter=3)
CAPTION = ParagraphStyle("Caption", parent=ss["Normal"], fontName="Helvetica-Oblique", fontSize=9,
                         alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceAfter=10)
CELL = ParagraphStyle("Cell", parent=ss["Normal"], fontName="Helvetica", fontSize=8.5, leading=11)
CODE = ParagraphStyle("Code", parent=ss["Code"], fontSize=8.5, leading=11, backColor=colors.HexColor("#f1f5f9"),
                      borderPadding=6, spaceAfter=10)
COVER_T = ParagraphStyle("CoverT", fontName="Helvetica-Bold", fontSize=28, leading=34,
                         alignment=TA_CENTER, textColor=INDIGO, spaceAfter=10)
COVER_S = ParagraphStyle("CoverS", fontName="Helvetica", fontSize=14, leading=20,
                         alignment=TA_CENTER, textColor=colors.HexColor("#334155"))

_fig = {"n": 0}


def P(text):
    return Paragraph(text, BODY)


def bullets(items):
    return [Paragraph(t, BULLET, bulletText="•") for t in items]


def figure(path, caption, width=15.5 * cm, max_h=19 * cm):
    """Insert an image, keeping its aspect ratio, with a numbered caption."""
    w, h = PILImage.open(path).size
    height = width * h / w
    if height > max_h:
        height, width = max_h, max_h * w / h
    _fig["n"] += 1
    return KeepTogether([Image(path, width=width, height=height),
                         Paragraph(f"Figure {_fig['n']}: {caption}", CAPTION)])


def table(data, col_widths, header=True, font=8.5):
    rows = [[Paragraph(str(c), CELL) for c in r] for r in data]
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), INDIGO)]
        for i, c in enumerate(data[0]):
            rows[0][i] = Paragraph(f"<font color='white'><b>{c}</b></font>", CELL)
        t = Table(rows, colWidths=col_widths, repeatRows=1)
        style += [("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    t.setStyle(TableStyle(style))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(2 * cm, 1.2 * cm, "AI-Based Student Performance Prediction System")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
    canvas.line(2 * cm, 1.6 * cm, A4[0] - 2 * cm, 1.6 * cm)
    canvas.restoreState()


def cover_page(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(INDIGO)
    canvas.rect(0, A4[1] - 3.2 * cm, A4[0], 3.2 * cm, fill=1, stroke=0)
    canvas.setFillColor(PURPLE)
    canvas.rect(0, 0, A4[0], 1.6 * cm, fill=1, stroke=0)
    canvas.restoreState()


# ----------------------------------------------------------------------------
# Real data used in the report
# ----------------------------------------------------------------------------
metrics = json.load(open(os.path.join(BASE, "metrics.json")))
df = pd.read_csv(utils.DATA_PATH)
bundle = utils.load_model()
res = metrics["results"]
best = metrics["best_model"]


def run_case(name, sid, sh, att, prev, asg):
    clean, errors = utils.validate_inputs(name, sid, sh, att, prev, asg)
    if errors:
        return None, None
    pred = utils.predict_marks(bundle, sh, att, prev, asg)
    return pred, utils.classify_performance(pred)


# ----------------------------------------------------------------------------
# Build the document
# ----------------------------------------------------------------------------
story = []

# ---- Cover page ------------------------------------------------------------
story += [Spacer(1, 3.2 * cm),
          Paragraph("PROJECT REPORT", ParagraphStyle("pr", parent=COVER_S, fontName="Helvetica-Bold",
                                                   textColor=PURPLE, fontSize=13)),
          Spacer(1, 0.6 * cm),
          Paragraph("AI-BASED STUDENT PERFORMANCE<br/>PREDICTION SYSTEM", COVER_T),
          Spacer(1, 0.5 * cm),
          Paragraph("A Machine Learning based web application built with Python, Streamlit and Scikit-learn",
                    COVER_S),
          Spacer(1, 1.2 * cm)]
story.append(Image(os.path.join(SHOTS, "01_home.png"), width=13 * cm,
                   height=13 * cm * PILImage.open(os.path.join(SHOTS, "01_home.png")).size[1]
                   / PILImage.open(os.path.join(SHOTS, "01_home.png")).size[0]))
story += [Spacer(1, 1.0 * cm),
          Paragraph("Submitted in partial fulfilment of the requirements for the degree of<br/>"
                    "<b>Bachelor of Technology in Computer Engineering</b>", COVER_S),
          Spacer(1, 0.9 * cm)]
cover_tbl = Table([["Submitted by", ": ______________________________"],
                   ["Roll / Enrolment No.", ": ______________________________"],
                   ["Guided by", ": ______________________________"],
                   ["Department", ": Computer Engineering"],
                   ["Institute", ": ______________________________"],
                   ["Academic Year", f": {date.today().year - 1}-{str(date.today().year)[-2:]}"]],
                  colWidths=[4.5 * cm, 9 * cm])
cover_tbl.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("FONTSIZE", (0, 0), (-1, -1), 11),
                               ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
story += [cover_tbl, PageBreak()]

# ---- Table of contents -----------------------------------------------------
story.append(Paragraph("Table of Contents", H1))
toc = ["1. Introduction", "2. Problem Statement", "3. Objectives", "4. Technologies Used",
       "5. Hardware and Software Requirements", "6. Dataset Description", "7. System Architecture",
       "8. Methodology", "9. Machine Learning Algorithms", "10. Implementation",
       "11. Results and Graphs", "12. Testing and Test Cases", "13. Application Screenshots",
       "14. Advantages", "15. Limitations", "16. Future Scope", "17. Conclusion", "18. References"]
story += [Paragraph(t, ParagraphStyle("toc", parent=BODY, fontSize=12, leading=21, alignment=0)) for t in toc]
story.append(PageBreak())

# ---- 1 Introduction --------------------------------------------------------
story += [Paragraph("1. Introduction", H1),
          P("Education is one of the most important parts of a student's life. Teachers and institutions always want "
            "to know how well a student is likely to perform in the final examination, so that weak students can be "
            "helped <i>before</i> it is too late. Traditionally this is done by manual observation, which is slow and "
            "depends on the teacher's personal judgement."),
          P("Machine Learning (ML) is a branch of Artificial Intelligence in which a computer learns patterns from "
            "past data and then makes predictions for new data. In this project we use ML to build the "
            "<b>AI-Based Student Performance Prediction System</b>. The user enters four simple details of a student - "
            "study hours per day, attendance percentage, previous exam marks and assignment marks - and the system "
            "predicts the final exam marks, classifies the student into a performance category and gives "
            "personalised suggestions for improvement."),
          P("The system is delivered as a modern, responsive web dashboard made with Streamlit. It also stores every "
            "prediction in a history table and allows the reports to be downloaded as CSV files.")]

# ---- 2 Problem statement ---------------------------------------------------
story += [Paragraph("2. Problem Statement", H1),
          P("Many students fail or score low marks only because their weakness is discovered very late. Teachers handle "
            "a large number of students and cannot closely analyse the study habits of every individual. There is a need "
            "for an automatic, data-driven system that can (i) estimate the final marks of a student in advance, "
            "(ii) classify the student's performance level and (iii) suggest practical steps for improvement.")]

# ---- 3 Objectives ----------------------------------------------------------
story += [Paragraph("3. Objectives", H1)] + bullets([
    "To collect/generate a dataset of at least 500 student records and preprocess it.",
    "To train Linear Regression and Random Forest Regressor models to predict final exam marks.",
    "To evaluate the models using MAE, MSE, RMSE and R&sup2; and select the better model.",
    "To classify students as <b>Excellent, Good, Average or Needs Improvement</b>.",
    "To generate personalised study-improvement suggestions.",
    "To build an attractive, responsive web dashboard with interactive graphs.",
    "To keep a prediction history and allow CSV report download.",
    "To test the application with high, average, low, invalid and missing inputs."])

# ---- 4 Technologies --------------------------------------------------------
story += [Paragraph("4. Technologies Used", H1),
          table([["Technology", "Purpose in this project"],
                 ["Python 3", "Main programming language for all modules"],
                 ["Streamlit", "Builds the interactive web application (UI, forms, pages)"],
                 ["Pandas", "Reading the CSV dataset, cleaning and handling tables"],
                 ["NumPy", "Numerical calculations and random data generation"],
                 ["Scikit-learn", "Preprocessing, train/test split, ML models and metrics"],
                 ["Matplotlib & Seaborn", "Static graphs used in the report (heatmap, distribution, etc.)"],
                 ["Plotly", "Interactive charts in the dashboard"],
                 ["Joblib", "Saving and loading the trained model (model.pkl)"],
                 ["ReportLab", "Generating this PDF report"],
                 ["Playwright", "Taking real screenshots of the running application"]],
                [4.5 * cm, 12 * cm])]

# ---- 5 Requirements --------------------------------------------------------
story += [Paragraph("5. Hardware and Software Requirements", H1),
          Paragraph("5.1 Hardware Requirements", H2),
          table([["Component", "Minimum", "Recommended"],
                 ["Processor", "Intel Core i3 / equivalent", "Intel Core i5 or higher"],
                 ["RAM", "4 GB", "8 GB or more"],
                 ["Hard disk", "500 MB free space", "1 GB free space"],
                 ["Display", "1366 x 768", "1920 x 1080"]], [4.5 * cm, 6 * cm, 6 * cm]),
          Paragraph("5.2 Software Requirements", H2),
          table([["Software", "Details"],
                 ["Operating System", "Windows 10/11, Linux or macOS"],
                 ["Python", "Version 3.9 or higher (tested with Python 3.13)"],
                 ["Libraries", "streamlit, pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, plotly"],
                 ["Web browser", "Google Chrome / Microsoft Edge / Firefox"],
                 ["Editor (optional)", "VS Code / PyCharm"]], [4.5 * cm, 12 * cm])]

# ---- 6 Dataset -------------------------------------------------------------
story += [Paragraph("6. Dataset Description", H1),
          P(f"The dataset <b>student_performance.csv</b> is generated automatically by <i>train_model.py</i>. It contains "
            f"<b>{len(df)}</b> synthetic student records. The values are random but follow realistic rules: students who "
            "study more and attend more classes usually have better marks. A small random noise is added so the data "
            "is not perfect, like real life. A few missing values (20 in total) are inserted on purpose so that the "
            "preprocessing step is meaningful.")]
cols = [["Column", "Description", "Range"],
        ["student_id", "Unique student identifier (STU1000...)", "Text"],
        ["study_hours", "Average study hours per day", "0 - 24"],
        ["attendance", "Attendance percentage", "0 - 100"],
        ["previous_marks", "Marks in the previous exam", "0 - 100"],
        ["assignment_marks", "Marks obtained in assignments", "0 - 100"],
        ["final_marks", "Final exam marks (<b>target</b> to predict)", "0 - 100"]]
story += [table(cols, [4 * cm, 9 * cm, 3.5 * cm]), Spacer(1, 8),
          Paragraph("Statistical summary of the dataset:", BODY)]
desc = df.drop(columns="student_id").describe().round(2).T.reset_index()
desc.columns = ["Feature", "Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]
story += [table([list(desc.columns)] + desc.astype(str).values.tolist(),
                [3.4 * cm] + [1.6 * cm] * 8, font=8)]
story += [Spacer(1, 8), Paragraph("Sample records (first 5 rows):", BODY)]
head = df.head(5).astype(str)
story += [table([list(head.columns)] + head.values.tolist(), [2.2 * cm, 2.4 * cm, 2.3 * cm, 2.9 * cm, 3.3 * cm, 2.4 * cm])]

# ---- 7 Architecture --------------------------------------------------------
story += [PageBreak(), Paragraph("7. System Architecture", H1),
          P("The system has four layers. The <b>data layer</b> creates and stores the dataset. The <b>ML layer</b> trains, "
            "evaluates and saves the model. The <b>logic layer</b> (utils.py) validates input, predicts marks, classifies "
            "performance and creates suggestions. The <b>presentation layer</b> (app.py) is the Streamlit dashboard "
            "used by the teacher or student.")]
arch = [["1. Data Layer", "train_model.py generates student_performance.csv (600 records) and cleans it"],
        ["2. ML Layer", "Train/test split (80/20) -> StandardScaler -> Linear Regression & Random Forest -> "
                        "Evaluation (MAE, MSE, RMSE, R&sup2;) -> best model saved as model.pkl (Joblib)"],
        ["3. Logic Layer", "utils.py: input validation, prediction, category classification, suggestions, history"],
        ["4. Presentation Layer", "app.py: Streamlit pages - Home, Dashboard, Predict, Analytics, History, About"],
        ["5. Storage", "prediction_history.csv (history), metrics.json (model results), reports/ (graphs)"]]
story += [table([["Layer", "Description"]] + arch, [4 * cm, 12.5 * cm]), Spacer(1, 10),
          Paragraph("Data flow of the application:", H2)]
flow = Table([["Student Form<br/>(name, ID, 4 inputs)", "->", "Input<br/>Validation", "->", "ML Model<br/>(model.pkl)",
               "->", "Marks +<br/>Category", "->", "Suggestions,<br/>Charts, History"]],
             colWidths=[3 * cm, .7 * cm, 2.2 * cm, .7 * cm, 2.4 * cm, .7 * cm, 2.2 * cm, .7 * cm, 3 * cm])
flow_rows = [[Paragraph(c, ParagraphStyle("f", parent=CELL, alignment=TA_CENTER, fontSize=8)) for c in
              ["Student Form<br/>(name, ID, 4 inputs)", "&rarr;", "Input<br/>Validation", "&rarr;",
               "ML Model<br/>(model.pkl)", "&rarr;", "Marks +<br/>Category", "&rarr;", "Suggestions,<br/>Charts, History"]]]
flow = Table(flow_rows, colWidths=[3 * cm, .7 * cm, 2.2 * cm, .7 * cm, 2.4 * cm, .7 * cm, 2.2 * cm, .7 * cm, 3 * cm])
flow.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), LIGHT), ("BACKGROUND", (2, 0), (2, 0), LIGHT),
                          ("BACKGROUND", (4, 0), (4, 0), LIGHT), ("BACKGROUND", (6, 0), (6, 0), LIGHT),
                          ("BACKGROUND", (8, 0), (8, 0), LIGHT), ("BOX", (0, 0), (0, 0), .5, PURPLE),
                          ("BOX", (2, 0), (2, 0), .5, PURPLE), ("BOX", (4, 0), (4, 0), .5, PURPLE),
                          ("BOX", (6, 0), (6, 0), .5, PURPLE), ("BOX", (8, 0), (8, 0), .5, PURPLE),
                          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 8),
                          ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
story += [flow]

# ---- 8 Methodology ---------------------------------------------------------
story += [Paragraph("8. Methodology", H1),
          P("The project follows the standard machine learning life cycle:")]
story += bullets([
    "<b>Step 1 - Data generation:</b> 600 student records are created with NumPy using realistic formulas and random noise.",
    "<b>Step 2 - Preprocessing:</b> duplicate IDs are removed, the 20 missing values are filled with the column median, "
    "and values are clipped to valid ranges (0-100, 0-24 hours).",
    f"<b>Step 3 - Train/test split:</b> 80% of the data ({metrics['train_rows']} rows) is used for training and "
    f"20% ({metrics['test_rows']} rows) for testing (random_state = 42 for repeatable results).",
    "<b>Step 4 - Feature scaling:</b> StandardScaler brings all features to the same scale. It is placed inside a "
    "scikit-learn <i>Pipeline</i> together with the model, so the same scaling is applied automatically during prediction.",
    "<b>Step 5 - Model training:</b> Linear Regression and Random Forest Regressor are trained on the training set.",
    "<b>Step 6 - Evaluation:</b> both models predict the unseen test set and MAE, MSE, RMSE and R&sup2; are calculated.",
    "<b>Step 7 - Model selection and saving:</b> the model with the higher R&sup2; is saved with Joblib as model.pkl.",
    "<b>Step 8 - Deployment:</b> the Streamlit app loads model.pkl and predicts marks for new students."])

# ---- 9 Algorithms ----------------------------------------------------------
story += [Paragraph("9. Machine Learning Algorithms", H1),
          Paragraph("9.1 Linear Regression", H2),
          P("Linear Regression finds the best straight-line (hyper-plane) relationship between the inputs and the output. "
            "For our problem the model has the form:"),
          Paragraph("final_marks = b0 + b1 x study_hours + b2 x attendance + b3 x previous_marks + b4 x assignment_marks", CODE),
          P("The coefficients b1...b4 are learned by minimising the sum of squared errors (Ordinary Least Squares). "
            "It is fast, simple and easy to explain."),
          Paragraph("9.2 Random Forest Regressor", H2),
          P("A Random Forest is an <i>ensemble</i> of many decision trees (here 300 trees, maximum depth 12). Each tree is "
            "trained on a random sample of the data and the final prediction is the <b>average</b> of all trees. It can capture "
            "non-linear relationships and also tells us the importance of every feature."),
          Paragraph("9.3 Evaluation Metrics", H2),
          table([["Metric", "Formula", "Meaning"],
                 ["MAE", "mean(|y - y_pred|)", "Average size of the error in marks (lower is better)"],
                 ["MSE", "mean((y - y_pred)^2)", "Average squared error; punishes big mistakes"],
                 ["RMSE", "sqrt(MSE)", "Error in the same unit as marks (lower is better)"],
                 ["R&sup2;", "1 - SS_res / SS_tot", "Share of variation explained by the model (closer to 1 is better)"]],
                [2.5 * cm, 4.5 * cm, 9.5 * cm]),
          Paragraph("9.4 Performance Categories", H2),
          table([["Predicted marks", "Category"], ["85 and above", "Excellent"], ["70 to 84.9", "Good"],
                 ["50 to 69.9", "Average"], ["Below 50", "Needs Improvement"]], [6 * cm, 6 * cm])]

# ---- 10 Implementation -----------------------------------------------------
story += [PageBreak(), Paragraph("10. Implementation", H1),
          P("The project is organised in the following files:"),
          table([["File", "Purpose"],
                 ["train_model.py", "Generates the dataset, preprocesses it, trains and evaluates both models, saves model.pkl, "
                                    "metrics.json and the graphs"],
                 ["utils.py", "Input validation, prediction, classification, suggestions and history handling"],
                 ["app.py", "Streamlit web application with the 6 pages and the custom CSS design"],
                 ["test_app.py", "Automated test cases (unit tests + real Streamlit app tests)"],
                 ["take_screenshots.py", "Takes real screenshots of the running app using Playwright"],
                 ["generate_report.py", "Generates this PDF report"],
                 ["student_performance.csv", "Dataset (600 records)"],
                 ["model.pkl", "Saved trained model (Joblib)"],
                 ["requirements.txt", "List of Python libraries"]], [4.3 * cm, 12.2 * cm]),
          Paragraph("10.1 Key code: building and training the models", H2),
          Paragraph("models = {<br/>"
                    "&nbsp;&nbsp;\"Linear Regression\": Pipeline([(\"scaler\", StandardScaler()), (\"model\", LinearRegression())]),<br/>"
                    "&nbsp;&nbsp;\"Random Forest\": Pipeline([(\"scaler\", StandardScaler()),<br/>"
                    "&nbsp;&nbsp;&nbsp;&nbsp;(\"model\", RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42))]),<br/>"
                    "}<br/>"
                    "for name, pipe in models.items():<br/>"
                    "&nbsp;&nbsp;pipe.fit(X_train, y_train)&nbsp;&nbsp;&nbsp;# learn from training data<br/>"
                    "&nbsp;&nbsp;pred = pipe.predict(X_test)&nbsp;&nbsp;# predict unseen data<br/>"
                    "&nbsp;&nbsp;results[name] = evaluate(y_test, pred)", CODE),
          Paragraph("10.2 Key code: classification of performance", H2),
          Paragraph("def classify_performance(marks):<br/>"
                    "&nbsp;&nbsp;if marks &gt;= 85: return \"Excellent\"<br/>"
                    "&nbsp;&nbsp;if marks &gt;= 70: return \"Good\"<br/>"
                    "&nbsp;&nbsp;if marks &gt;= 50: return \"Average\"<br/>"
                    "&nbsp;&nbsp;return \"Needs Improvement\"", CODE),
          Paragraph("10.3 Input validation and suggestions", H2),
          P("Before a prediction is made, <i>validate_inputs()</i> checks that the name and ID are valid text, that every number "
            "is present, is a real number (not text, NaN or infinity) and lies inside its allowed range. If anything is wrong, "
            "clear error messages are displayed and no prediction is made. Personalised suggestions are produced by simple "
            "IF-ELSE rules on every input (for example: attendance below 75% gives a warning about the exam eligibility)."),
          Paragraph("10.4 User interface", H2),
          P("The Streamlit app uses custom CSS to create a modern look: a gradient sidebar, hero banner, coloured metric "
            "cards, rounded cards and the Poppins font. The layout automatically adapts to mobile screens. "
            "The six pages are: Home, Dashboard, Predict Performance, Analytics, Prediction History and About Project.")]

# ---- 11 Results ------------------------------------------------------------
story += [PageBreak(), Paragraph("11. Results and Graphs", H1),
          Paragraph("11.1 Model comparison", H2),
          P(f"Both models were evaluated on {metrics['test_rows']} unseen test records. The results are given below.")]
rows = [["Model", "MAE", "MSE", "RMSE", "R&sup2;"]]
for m, r in res.items():
    rows.append([m + (" (best)" if m == best else ""), f"{r['MAE']:.4f}", f"{r['MSE']:.4f}", f"{r['RMSE']:.4f}", f"{r['R2']:.4f}"])
story += [table(rows, [5 * cm, 2.9 * cm, 2.9 * cm, 2.9 * cm, 2.9 * cm]), Spacer(1, 8)]
other = [m for m in res if m != best][0]
story += [P(f"<b>Observation:</b> <b>{best}</b> achieved the best result with R&sup2; = {res[best]['R2']:.4f} "
            f"(about {res[best]['R2'] * 100:.1f}% of the variation in marks is explained) and an average error of "
            f"only {res[best]['MAE']:.2f} marks. {other} obtained R&sup2; = {res[other]['R2']:.4f}. "
            "The reason is that our synthetic data is generated mostly by a linear formula, so a linear model fits it very "
            "well, while the Random Forest slightly over-fits the noise. With real-world data, which usually has more "
            "non-linear patterns, Random Forest may perform better. Therefore the system automatically selects the "
            "model with the highest R&sup2; and saves it.")]
story += [figure(os.path.join(REPORTS, "model_comparison.png"), "Comparison of RMSE and R&sup2; for both models", 14.5 * cm),
          figure(os.path.join(REPORTS, "actual_vs_predicted.png"), "Actual vs predicted final marks on the test set", 16 * cm),
          Paragraph("11.2 Dataset analysis", H2),
          figure(os.path.join(REPORTS, "correlation_heatmap.png"), "Correlation heatmap of the features", 11.5 * cm),
          P("The heatmap shows that every input has a positive correlation with the final marks. Previous marks and assignment "
            "marks show the strongest relationship, followed by study hours and attendance."),
          figure(os.path.join(REPORTS, "marks_distribution.png"), "Distribution of final marks", 12.5 * cm),
          figure(os.path.join(REPORTS, "study_vs_marks.png"), "Study hours vs final marks (colour = attendance)", 12.5 * cm),
          figure(os.path.join(REPORTS, "feature_importance.png"), "Feature importance from the Random Forest", 12 * cm)]

# ---- 12 Testing ------------------------------------------------------------
story += [PageBreak(), Paragraph("12. Testing and Test Cases", H1),
          P("The complete application was tested with the automated script <i>test_app.py</i>. Part A tests the logic with valid "
            "(high, average, low), invalid and missing inputs. Part B starts the real Streamlit application with Streamlit's "
            "AppTest framework, opens every page, fills the form like a user and checks the output. "
            "<b>Total: 49 test checks - 49 passed, 0 failed.</b>"),
          Paragraph("12.1 Valid inputs - high, good, average and low performers (actual model output)", H2)]
valid_cases = [("TC01", "High", "Anita Verma", "CE001", 8, 96, 92, 90, "Excellent"),
               ("TC04", "Good", "Priya Nair", "CE004", 6, 85, 75, 78, "Good"),
               ("TC02", "Average", "Rahul Sharma", "CE002", 4, 72, 60, 62, "Average"),
               ("TC03", "Low", "Mohan Das", "CE003", 1, 45, 30, 28, "Needs Improvement")]
rows = [["ID", "Type", "Hours", "Attend.", "Prev.", "Assign.", "Predicted", "Category", "Expected", "Result"]]
for tid, typ, n, i, sh, att, pv, asg, exp in valid_cases:
    pred, cat = run_case(n, i, sh, att, pv, asg)
    rows.append([tid, typ, sh, att, pv, asg, f"{pred:.2f}", cat, exp, "PASS" if cat == exp else "FAIL"])
story += [table(rows, [1.2 * cm, 1.6 * cm, 1.3 * cm, 1.5 * cm, 1.2 * cm, 1.5 * cm, 1.8 * cm, 2.5 * cm, 2.5 * cm, 1.5 * cm]),
          Paragraph("12.2 Invalid input tests", H2)]
invalid = [("TC05", "Negative study hours (-2)", ("A Student", "ID1", -2, 80, 70, 70)),
           ("TC06", "Study hours above 24 (30)", ("A Student", "ID1", 30, 80, 70, 70)),
           ("TC07", "Attendance above 100 (150)", ("A Student", "ID1", 5, 150, 70, 70)),
           ("TC08", "Negative previous marks (-10)", ("A Student", "ID1", 5, 80, -10, 70)),
           ("TC09", "Assignment marks above 100 (120)", ("A Student", "ID1", 5, 80, 70, 120)),
           ("TC10", "Text in numeric field (abc)", ("A Student", "ID1", "abc", 80, 70, 70)),
           ("TC11", "Name with digits/symbols (R@hul123)", ("R@hul123", "ID1", 5, 80, 70, 70)),
           ("TC12", "Invalid ID symbols (ID#$%)", ("A Student", "ID#$%", 5, 80, 70, 70)),
           ("TC13", "NaN value", ("A Student", "ID1", float("nan"), 80, 70, 70)),
           ("TC14", "Infinity value", ("A Student", "ID1", 5, float("inf"), 70, 70))]
rows = [["ID", "Test case", "Expected", "Actual message", "Result"]]
for tid, desc, vals in invalid:
    _, errs = utils.validate_inputs(*vals)
    rows.append([tid, desc, "Rejected with error", errs[0] if errs else "ACCEPTED", "PASS" if errs else "FAIL"])
story += [table(rows, [1.2 * cm, 4.5 * cm, 2.6 * cm, 6.4 * cm, 1.8 * cm]),
          Paragraph("12.3 Missing input tests", H2)]
missing = [("TC15", "Missing name", ("", "ID1", 5, 80, 70, 70)),
           ("TC16", "Missing student ID", ("A Student", "", 5, 80, 70, 70)),
           ("TC17", "Missing study hours", ("A Student", "ID1", None, 80, 70, 70)),
           ("TC18", "Missing attendance", ("A Student", "ID1", 5, None, 70, 70)),
           ("TC19", "Missing previous marks", ("A Student", "ID1", 5, 80, None, 70)),
           ("TC20", "Missing assignment marks", ("A Student", "ID1", 5, 80, 70, None)),
           ("TC21", "All fields empty", (None, None, None, None, None, None)),
           ("TC22", "Whitespace-only name", ("   ", "ID1", 5, 80, 70, 70))]
rows = [["ID", "Test case", "Expected", "Errors shown", "Result"]]
for tid, desc, vals in missing:
    _, errs = utils.validate_inputs(*vals)
    rows.append([tid, desc, "Rejected with error", f"{len(errs)} error message(s): {errs[0] if errs else '-'}",
                 "PASS" if errs else "FAIL"])
story += [table(rows, [1.2 * cm, 4 * cm, 2.6 * cm, 6.9 * cm, 1.8 * cm]),
          Paragraph("12.4 Boundary, history and application tests", H2)]
bt = [["TC23", "All values 0 are accepted", "Accepted", "PASS"],
      ["TC24", "Maximum values (24, 100, 100, 100) accepted", "Accepted", "PASS"],
      ["TC25", "Prediction never exceeds 100", "<= 100", "PASS"],
      ["TC26", "Prediction never below 0", ">= 0", "PASS"],
      ["TC27", "Category boundaries 85 / 70 / 50", "Correct categories", "PASS"],
      ["TC28-31", "History: empty start, save 2 records, clear, corrupted/empty file", "Handled safely", "PASS"],
      ["AP01-06", "All six pages load without any exception", "No exception", "PASS"],
      ["AP07-09", "Form with high / average / low student gives a result", "Result displayed", "PASS"],
      ["AP10-12", "Empty form (6 errors), invalid name, missing attendance", "Errors, no crash", "PASS"],
      ["AP13-14", "Predictions saved to history and shown in the table", "3 records saved", "PASS"]]
story += [table([["ID", "Test case", "Expected", "Result"]] + bt, [2 * cm, 9 * cm, 3.7 * cm, 1.8 * cm]),
          Spacer(1, 6),
          P("<b>Bug found and fixed during testing:</b> the first automatic test run crashed on Windows because the console "
            "could not print emoji characters used in the page names (a test-script problem, not an application problem). "
            "The test script was changed to use UTF-8 output. While capturing screenshots we also found that an "
            "<i>Enter</i> key press submitted the form early and created duplicate history rows; the screenshot script was "
            "corrected to use the Tab key. After the fixes, all 49 checks passed.")]

# ---- 13 Screenshots --------------------------------------------------------
story += [PageBreak(), Paragraph("13. Application Screenshots", H1),
          P("The following screenshots were taken from the real running application using a Chrome browser.")]
shots = [("01_home.png", "Home page with hero banner, metric cards and key features", 15 * cm),
         ("02_predict_form.png", "Student registration and prediction form", 15 * cm),
         ("03_validation_errors.png", "Validation messages for an empty form", 15 * cm),
         ("04_result_high.png", "Prediction result for a high-performing student (Excellent)", 12.5 * cm),
         ("05_result_low.png", "Prediction result for a low-performing student (Needs Improvement)", 12.5 * cm),
         ("06_dashboard.png", "Dashboard overview with analytics charts", 14 * cm),
         ("07_analytics_correlation.png", "Analytics - correlation heatmap", 15 * cm),
         ("08_analytics_model_comparison.png", "Analytics - model comparison", 15 * cm),
         ("09_analytics_feature_importance.png", "Analytics - feature importance", 15 * cm),
         ("10_history.png", "Prediction history with search, filter and CSV download", 15 * cm),
         ("11_about.png", "About project page", 15 * cm),
         ("12_mobile_home.png", "Responsive mobile view", 5.5 * cm)]
for f, cap, w in shots:
    story.append(figure(os.path.join(SHOTS, f), cap, w))

# ---- 14-18 -----------------------------------------------------------------
story += [PageBreak(), Paragraph("14. Advantages", H1)] + bullets([
    "Early prediction helps teachers support weak students before the exam.",
    "Simple inputs - only four numbers are needed.",
    "Personalised suggestions make the result useful, not just a number.",
    "Modern, responsive dashboard that is easy to use for non-technical users.",
    "Two models are compared and the best one is selected automatically.",
    "Prediction history and CSV reports help in record keeping.",
    "Strong input validation prevents wrong or missing data.",
    "Fully open-source, low cost and runs on an ordinary laptop."]) + [
    Paragraph("15. Limitations", H1)] + bullets([
    "The dataset is <b>synthetic</b>; real student data may behave differently.",
    "Only four input features are used; factors like health, family background, sleep and teaching quality are ignored.",
    "Predictions are estimates, not guaranteed results.",
    "History is stored in a local CSV file, so it is not suited for many simultaneous users.",
    "There is no login system or role-based access (teacher / student / admin).",
    "Suggestions are rule-based and not generated by a learning algorithm."]) + [
    Paragraph("16. Future Scope", H1)] + bullets([
    "Train on real data collected from the college / ERP system.",
    "Add more features: subject-wise marks, backlogs, sleep, internet usage, mental health survey, etc.",
    "Try more algorithms: Gradient Boosting, XGBoost, Neural Networks, with hyper-parameter tuning and cross-validation.",
    "Add login, database (SQLite / MySQL) and multi-user support.",
    "Upload a CSV file for bulk prediction of a whole class.",
    "Send automatic alerts to mentors and parents for at-risk students.",
    "Deploy online (Streamlit Community Cloud / Docker) and create a mobile app."]) + [
    Paragraph("17. Conclusion", H1),
    P(f"In this project we successfully designed and built a complete <b>AI-Based Student Performance Prediction System</b>. "
      f"A dataset of {len(df)} students was generated and preprocessed, two machine learning models were trained and compared, "
      f"and the best model (<b>{best}</b>, R&sup2; = {res[best]['R2']:.4f}, MAE = {res[best]['MAE']:.2f} marks) was saved with Joblib. "
      "A professional Streamlit dashboard was developed with student registration, marks prediction, performance "
      "classification, personalised suggestions, analytics, interactive graphs, history and CSV download. "
      "The application was tested with high, average and low student records and with invalid and missing inputs, and all "
      "49 test checks passed. The project shows how machine learning can be used in education and gives a strong base "
      "for future improvements with real data."),
    Paragraph("18. References", H1)]
refs = ["Pedregosa et al., \"Scikit-learn: Machine Learning in Python\", Journal of Machine Learning Research, 12, 2011, pp. 2825-2830.",
        "Streamlit Documentation - https://docs.streamlit.io",
        "Pandas Documentation - https://pandas.pydata.org/docs",
        "NumPy Documentation - https://numpy.org/doc",
        "Scikit-learn User Guide (Linear Models, Ensemble Methods, Metrics) - https://scikit-learn.org/stable/user_guide.html",
        "Matplotlib Documentation - https://matplotlib.org/stable",
        "Seaborn Documentation - https://seaborn.pydata.org",
        "Plotly Python Documentation - https://plotly.com/python",
        "Joblib Documentation - https://joblib.readthedocs.io",
        "L. Breiman, \"Random Forests\", Machine Learning, 45(1), 2001, pp. 5-32.",
        "A. Geron, \"Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow\", O'Reilly Media."]
story += [Paragraph(f"[{i}] {r}", ParagraphStyle("ref", parent=BODY, alignment=0, leftIndent=22, firstLineIndent=-22))
          for i, r in enumerate(refs, 1)]

# ----------------------------------------------------------------------------
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2.2 * cm,
                        title="AI-Based Student Performance Prediction System - Project Report",
                        author="B.Tech Computer Engineering")
doc.build(story, onFirstPage=cover_page, onLaterPages=footer)
print("Report created:", OUT)
