"""
utils.py
========
Helper functions used by app.py (and by the test script).

Keeping the "brain" of the project here (and the screen design in app.py)
makes the code easier to read and easier to test.
"""

import json
import math
import os
import re
from datetime import datetime

import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "student_performance.csv")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")
HISTORY_PATH = os.path.join(BASE_DIR, "prediction_history.csv")

FEATURES = ["study_hours", "attendance", "previous_marks", "assignment_marks"]

HISTORY_COLUMNS = [
    "timestamp", "student_id", "student_name", "study_hours", "attendance",
    "previous_marks", "assignment_marks", "predicted_marks", "category", "model",
]

# Category colours (used by the app for badges and charts)
CATEGORY_COLORS = {
    "Excellent": "#16a34a",
    "Good": "#2563eb",
    "Average": "#f59e0b",
    "Needs Improvement": "#dc2626",
}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_model(path=MODEL_PATH):
    """Load the saved model bundle created by train_model.py."""
    return joblib.load(path)


def load_metrics(path=METRICS_PATH):
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Input validation
# ----------------------------------------------------------------------------
def _to_number(value):
    """Convert a value to float. Returns None if it is empty / not a number."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def validate_inputs(name, student_id, study_hours, attendance, previous_marks, assignment_marks):
    """Check every field. Returns (clean_values_dict, list_of_error_messages)."""
    errors = []

    name = (name or "").strip() if isinstance(name, str) or name is None else str(name).strip()
    student_id = (student_id or "").strip() if isinstance(student_id, str) or student_id is None else str(student_id).strip()

    if not name:
        errors.append("Student name is required.")
    elif len(name) < 2:
        errors.append("Student name must have at least 2 characters.")
    elif not re.fullmatch(r"[A-Za-z][A-Za-z .'\-]*", name):
        errors.append("Student name can contain only letters, spaces, dots, hyphens and apostrophes.")

    if not student_id:
        errors.append("Student ID is required.")
    elif not re.fullmatch(r"[A-Za-z0-9_\-/]{2,20}", student_id):
        errors.append("Student ID must be 2-20 characters (letters, digits, '-', '_' or '/').")

    numeric_rules = [
        ("Study hours per day", study_hours, 0, 24),
        ("Attendance percentage", attendance, 0, 100),
        ("Previous exam marks", previous_marks, 0, 100),
        ("Assignment marks", assignment_marks, 0, 100),
    ]
    numbers = []
    for label, raw, low, high in numeric_rules:
        number = _to_number(raw)
        if number is None:
            errors.append(f"{label} is missing or not a valid number.")
        elif not (low <= number <= high):
            errors.append(f"{label} must be between {low} and {high}.")
        numbers.append(number)

    clean = {
        "student_name": name,
        "student_id": student_id,
        "study_hours": numbers[0],
        "attendance": numbers[1],
        "previous_marks": numbers[2],
        "assignment_marks": numbers[3],
    }
    return clean, errors


# ----------------------------------------------------------------------------
# Prediction, classification and suggestions
# ----------------------------------------------------------------------------
def predict_marks(bundle, study_hours, attendance, previous_marks, assignment_marks):
    """Predict final marks (always kept between 0 and 100)."""
    row = pd.DataFrame(
        [[study_hours, attendance, previous_marks, assignment_marks]], columns=FEATURES
    )
    value = float(bundle["model"].predict(row)[0])
    return round(min(100.0, max(0.0, value)), 2)


def classify_performance(marks):
    """Turn a number into one of the four performance categories."""
    if marks >= 85:
        return "Excellent"
    if marks >= 70:
        return "Good"
    if marks >= 50:
        return "Average"
    return "Needs Improvement"


def generate_suggestions(study_hours, attendance, previous_marks, assignment_marks, category):
    """Create personalised advice using simple IF-ELSE rules."""
    tips = []

    if study_hours < 2:
        tips.append("Your daily study time is very low. Try to study at least 3-4 hours per day with a fixed timetable.")
    elif study_hours < 4:
        tips.append("Increase your study time slowly towards 4-5 hours per day, with short breaks (Pomodoro method).")
    elif study_hours > 9:
        tips.append("You study for very long hours. Add proper sleep, exercise and breaks so that you do not get burnt out.")
    else:
        tips.append("Your study hours are healthy. Keep the routine and focus on quality (revision + practice).")

    if attendance < 60:
        tips.append("Attendance is critically low. Attend every class from now on - you may be barred from the exam below 75%.")
    elif attendance < 75:
        tips.append("Attendance is below 75%. Improve it, because missed lectures create gaps in understanding.")
    elif attendance < 90:
        tips.append("Attendance is fair. Try to reach 90%+ and meet teachers about any missed topics.")
    else:
        tips.append("Excellent attendance. Keep it up!")

    if previous_marks < 50:
        tips.append("Previous marks are low. Revise basic concepts, solve earlier question papers and ask teachers for doubt-clearing sessions.")
    elif previous_marks < 70:
        tips.append("Previous marks are average. Practise more problems and make short notes for quick revision.")
    else:
        tips.append("Your previous exam result is strong. Continue solving past papers to stay sharp.")

    if assignment_marks < 50:
        tips.append("Assignment marks are low. Submit assignments on time and take feedback from your teacher.")
    elif assignment_marks < 75:
        tips.append("Assignments are average. Spend extra time on presentation, accuracy and completeness.")
    else:
        tips.append("Assignments are great. Help classmates through group study - teaching improves your own learning.")

    closing = {
        "Excellent": "Overall: you are on track for an excellent result. Maintain consistency and aim for the top rank.",
        "Good": "Overall: good performance. A little more practice can move you into the Excellent category.",
        "Average": "Overall: average performance. A focused weekly plan can raise your marks by 10-15 points.",
        "Needs Improvement": "Overall: you need urgent improvement. Meet your mentor, make a daily plan and start with the weakest subject.",
    }
    tips.append(closing[category])
    return tips


# ----------------------------------------------------------------------------
# Prediction history (stored in a CSV file so it survives app restarts)
# ----------------------------------------------------------------------------
def load_history(path=HISTORY_PATH):
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            for col in HISTORY_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            return df[HISTORY_COLUMNS]
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            pass
    return pd.DataFrame(columns=HISTORY_COLUMNS)


def add_to_history(record, path=HISTORY_PATH):
    history = load_history(path)
    new_row = pd.DataFrame([record], columns=HISTORY_COLUMNS)
    history = new_row if history.empty else pd.concat([history, new_row], ignore_index=True)
    history.to_csv(path, index=False)
    return history


def clear_history(path=HISTORY_PATH):
    pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(path, index=False)


def make_record(clean, predicted, category, model_name):
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "student_id": clean["student_id"],
        "student_name": clean["student_name"],
        "study_hours": clean["study_hours"],
        "attendance": clean["attendance"],
        "previous_marks": clean["previous_marks"],
        "assignment_marks": clean["assignment_marks"],
        "predicted_marks": predicted,
        "category": category,
        "model": model_name,
    }
