"""
test_app.py
===========
Automated tests for the Student Performance Prediction System.

Run with:   python test_app.py

Part A tests the helper functions (high / average / low students, invalid and missing inputs).
Part B starts the real Streamlit app (using Streamlit's AppTest) and fills the form like a user.
"""

import os
import sys
import tempfile

import utils

# Page names contain emojis; make sure the Windows console can print them.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PASSED, FAILED = [], []


def check(test_id, description, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    (PASSED if condition else FAILED).append(test_id)
    print(f"[{status}] {test_id}: {description} {detail}")
    return condition


def run_unit_tests():
    bundle = utils.load_model()

    # ---- Valid students: high / average / low -------------------------------
    cases = [
        ("TC01", "High performer",    ("Anita Verma", "CE001", 8, 96, 92, 90), "Excellent"),
        ("TC02", "Average performer", ("Rahul Sharma", "CE002", 4, 72, 60, 62), "Average"),
        ("TC03", "Low performer",     ("Mohan Das", "CE003", 1, 45, 30, 28), "Needs Improvement"),
        ("TC04", "Good performer",    ("Priya Nair", "CE004", 6, 85, 75, 78), "Good"),
    ]
    for tid, desc, vals, expected in cases:
        clean, errors = utils.validate_inputs(*vals)
        ok = not errors
        pred = utils.predict_marks(bundle, clean["study_hours"], clean["attendance"],
                                   clean["previous_marks"], clean["assignment_marks"])
        cat = utils.classify_performance(pred)
        check(tid, f"{desc} -> predicted {pred}, category {cat} (expected {expected})",
              ok and 0 <= pred <= 100 and cat == expected)
        tips = utils.generate_suggestions(clean["study_hours"], clean["attendance"],
                                          clean["previous_marks"], clean["assignment_marks"], cat)
        check(tid + "-S", "Suggestions generated", len(tips) >= 4)

    # ---- Invalid inputs ------------------------------------------------------
    invalid = [
        ("TC05", "Negative study hours",        ("A Student", "ID1", -2, 80, 70, 70)),
        ("TC06", "Study hours above 24",        ("A Student", "ID1", 30, 80, 70, 70)),
        ("TC07", "Attendance above 100",        ("A Student", "ID1", 5, 150, 70, 70)),
        ("TC08", "Negative previous marks",     ("A Student", "ID1", 5, 80, -10, 70)),
        ("TC09", "Assignment marks above 100",  ("A Student", "ID1", 5, 80, 70, 120)),
        ("TC10", "Text in a numeric field",     ("A Student", "ID1", "abc", 80, 70, 70)),
        ("TC11", "Name with digits/symbols",    ("R@hul123", "ID1", 5, 80, 70, 70)),
        ("TC12", "Student ID with bad symbols", ("A Student", "ID#$%", 5, 80, 70, 70)),
        ("TC13", "NaN value",                   ("A Student", "ID1", float("nan"), 80, 70, 70)),
        ("TC14", "Infinity value",              ("A Student", "ID1", 5, float("inf"), 70, 70)),
    ]
    for tid, desc, vals in invalid:
        _, errors = utils.validate_inputs(*vals)
        check(tid, f"{desc} is rejected", len(errors) >= 1, f"-> {errors[:1]}")

    # ---- Missing inputs ------------------------------------------------------
    missing = [
        ("TC15", "Missing name",             ("", "ID1", 5, 80, 70, 70)),
        ("TC16", "Missing student ID",       ("A Student", "", 5, 80, 70, 70)),
        ("TC17", "Missing study hours",      ("A Student", "ID1", None, 80, 70, 70)),
        ("TC18", "Missing attendance",       ("A Student", "ID1", 5, None, 70, 70)),
        ("TC19", "Missing previous marks",   ("A Student", "ID1", 5, 80, None, 70)),
        ("TC20", "Missing assignment marks", ("A Student", "ID1", 5, 80, 70, None)),
        ("TC21", "All fields missing",       (None, None, None, None, None, None)),
        ("TC22", "Whitespace-only name",     ("   ", "ID1", 5, 80, 70, 70)),
    ]
    for tid, desc, vals in missing:
        _, errors = utils.validate_inputs(*vals)
        check(tid, f"{desc} is rejected", len(errors) >= 1, f"-> {len(errors)} error(s)")

    # ---- Boundary values -----------------------------------------------------
    _, e = utils.validate_inputs("Zero Student", "Z0", 0, 0, 0, 0)
    check("TC23", "All-zero boundary values are accepted", not e)
    _, e = utils.validate_inputs("Max Student", "M1", 24, 100, 100, 100)
    check("TC24", "Maximum boundary values are accepted", not e)
    clean, _ = utils.validate_inputs("Max Student", "M1", 24, 100, 100, 100)
    p = utils.predict_marks(bundle, 24, 100, 100, 100)
    check("TC25", f"Prediction is capped at 100 (got {p})", p <= 100)
    p0 = utils.predict_marks(bundle, 0, 0, 0, 0)
    check("TC26", f"Prediction never below 0 (got {p0})", p0 >= 0)

    # ---- Category boundaries -------------------------------------------------
    check("TC27", "Category boundaries correct",
          [utils.classify_performance(x) for x in (85, 84.9, 70, 69.9, 50, 49.9)]
          == ["Excellent", "Good", "Good", "Average", "Average", "Needs Improvement"])

    # ---- History -------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "history.csv")
        check("TC28", "History empty at start", utils.load_history(path).empty)
        clean, _ = utils.validate_inputs("Anita Verma", "CE001", 8, 96, 92, 90)
        rec = utils.make_record(clean, 91.2, "Excellent", "Random Forest")
        utils.add_to_history(rec, path)
        utils.add_to_history(rec, path)
        check("TC29", "Two records saved in history", len(utils.load_history(path)) == 2)
        utils.clear_history(path)
        check("TC30", "History can be cleared", utils.load_history(path).empty)
        with open(path, "w") as f:
            f.write("")  # corrupted / empty file
        check("TC31", "Empty history file handled safely", utils.load_history(path).empty)


def run_app_tests():
    from streamlit.testing.v1 import AppTest

    # Use a temporary history file so real history is not touched
    tmp_history = os.path.join(tempfile.gettempdir(), "spp_test_history.csv")
    if os.path.exists(tmp_history):
        os.remove(tmp_history)
    utils.HISTORY_PATH = tmp_history
    for fn in (utils.load_history, utils.add_to_history, utils.clear_history):
        fn.__defaults__ = (tmp_history,)

    # ---- Every page loads without exceptions --------------------------------
    pages = ["🏠 Home", "📊 Dashboard", "🎯 Predict Performance", "📈 Analytics",
             "🗂️ Prediction History", "ℹ️ About Project"]
    for i, page in enumerate(pages, start=1):
        at = AppTest.from_file("app.py", default_timeout=60).run()
        at.sidebar.radio[0].set_value(page).run()
        check(f"AP0{i}", f"Page '{page}' loads without exception", not at.exception,
              f"{[str(e.value) for e in at.exception]}" if at.exception else "")

    # ---- Fill the prediction form --------------------------------------------
    def submit(name, sid, sh, att, prev, asg):
        at = AppTest.from_file("app.py", default_timeout=60).run()
        at.sidebar.radio[0].set_value("🎯 Predict Performance").run()
        at.text_input[0].set_value(name)
        at.text_input[1].set_value(sid)
        for widget, val in zip(at.number_input, (sh, att, prev, asg)):
            if val is not None:
                widget.set_value(val)
        at.button[0].click().run()
        return at

    at = submit("Anita Verma", "CE001", 8.0, 96.0, 92.0, 90.0)
    check("AP07", "High student: success message + result shown",
          not at.exception and len(at.success) == 1 and any("Excellent" in m.value for m in at.markdown))
    at = submit("Rahul Sharma", "CE002", 4.0, 72.0, 60.0, 62.0)
    check("AP08", "Average student: prediction works",
          not at.exception and len(at.success) == 1 and any("Average" in m.value for m in at.markdown))
    at = submit("Mohan Das", "CE003", 1.0, 45.0, 30.0, 28.0)
    check("AP09", "Low student: prediction works",
          not at.exception and len(at.success) == 1 and any("Needs Improvement" in m.value for m in at.markdown))
    at = submit("", "", None, None, None, None)
    check("AP10", "Empty form shows 6 error messages and no crash",
          not at.exception and len(at.error) == 6, f"(errors shown: {len(at.error)})")
    at = submit("R@hul", "CE9", 5.0, 80.0, 70.0, 70.0)
    check("AP11", "Invalid name shows error", not at.exception and len(at.error) == 1)
    at = submit("Priya Nair", "CE004", 5.0, None, 70.0, 70.0)
    check("AP12", "Missing attendance shows error", not at.exception and len(at.error) == 1)

    # ---- History page shows the 3 saved predictions ---------------------------
    hist = utils.load_history(tmp_history)
    check("AP13", f"3 predictions saved in history file (found {len(hist)})", len(hist) == 3)
    at = AppTest.from_file("app.py", default_timeout=60).run()
    at.sidebar.radio[0].set_value("🗂️ Prediction History").run()
    check("AP14", "History page displays the table", not at.exception and len(at.dataframe) >= 1)

    if os.path.exists(tmp_history):
        os.remove(tmp_history)


if __name__ == "__main__":
    print("=" * 70)
    print(" PART A - UNIT TESTS")
    print("=" * 70)
    run_unit_tests()
    print("\n" + "=" * 70)
    print(" PART B - STREAMLIT APPLICATION TESTS")
    print("=" * 70)
    run_app_tests()
    print("\n" + "=" * 70)
    print(f" TOTAL: {len(PASSED)} passed, {len(FAILED)} failed")
    print("=" * 70)
    if FAILED:
        print("Failed tests:", FAILED)
    sys.exit(1 if FAILED else 0)
