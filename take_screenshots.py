"""
take_screenshots.py
===================
Opens the running Streamlit app (http://localhost:8501) in a real Chrome browser,
fills the form with sample students and saves screenshots into the screenshots/ folder.
These screenshots are used in README.md and project_report.pdf.

Usage:  1) streamlit run app.py        (in one terminal)
        2) python take_screenshots.py  (in another terminal)
Needs:  pip install playwright   (and Google Chrome installed)
"""

import os
import time

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")
os.makedirs(OUT, exist_ok=True)


def settle(page, seconds=2.5):
    page.wait_for_selector('[data-testid="stSidebar"]', timeout=30000)
    time.sleep(seconds)


def go(page, label):
    page.get_by_text(label, exact=False).first.click()
    settle(page, 3.5)


def crop_blank_bottom(path):
    """Remove the empty white area below the page content (main area only)."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    left = min(330, w // 2) if w > 600 else w  # skip the sidebar on desktop
    main = img.crop((left, 0, w, h))
    bg = Image.new("RGB", main.size, (255, 255, 255))
    box = ImageChops.difference(main, bg).getbbox()
    if box and w > 600:
        img.crop((0, 0, w, min(h, box[3] + 50))).save(path)


def snap(page, name, full=True):
    path = os.path.join(OUT, name)
    # Streamlit scrolls inside its own container, so we use a tall viewport instead of full_page
    page.screenshot(path=path, full_page=False)
    crop_blank_bottom(path)
    print("saved", path)


def fill_form(page, name, sid, sh, att, prev, asg):
    page.get_by_label("Student Name").fill(name)
    page.get_by_label("Student ID").fill(sid)
    page.get_by_label("Study hours per day (0 - 24)").fill(sh)
    page.get_by_label("Attendance percentage (0 - 100)").fill(att)
    page.get_by_label("Previous exam marks (0 - 100)").fill(prev)
    page.get_by_label("Assignment marks (0 - 100)").fill(asg)
    # Streamlit commits number inputs on blur (Tab). Enter would submit the form early.
    page.get_by_label("Assignment marks (0 - 100)").press("Tab")
    time.sleep(0.8)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 2100})
    page.goto(URL)
    settle(page, 4)

    snap(page, "01_home.png")

    go(page, "Predict Performance")
    snap(page, "02_predict_form.png", full=False)

    # Validation screenshot: submit empty form
    page.get_by_role("button", name="Predict Performance").click()
    time.sleep(2)
    snap(page, "03_validation_errors.png", full=False)

    # Three real predictions: average, low, then high (last one is displayed)
    students = [
        ("Rahul Sharma", "CE2024002", "4", "72", "60", "62"),
        ("Mohan Das", "CE2024003", "1", "45", "30", "28"),
        ("Priya Nair", "CE2024004", "6", "85", "75", "78"),
        ("Anita Verma", "CE2024001", "7", "90", "85", "85"),
    ]
    for i, s in enumerate(students):
        fill_form(page, *s)
        page.get_by_role("button", name="Predict Performance").click()
        time.sleep(3.5)
        if i == 1:
            snap(page, "05_result_low.png")
    snap(page, "04_result_high.png")

    go(page, "Dashboard")
    snap(page, "06_dashboard.png")

    go(page, "Analytics")
    snap(page, "07_analytics_correlation.png")
    page.get_by_role("tab", name="Model Comparison").click()
    time.sleep(2.5)
    snap(page, "08_analytics_model_comparison.png")
    page.get_by_role("tab", name="Feature Importance").click()
    time.sleep(2.5)
    snap(page, "09_analytics_feature_importance.png")

    go(page, "Prediction History")
    snap(page, "10_history.png")

    go(page, "About Project")
    snap(page, "11_about.png")

    # Mobile / responsive view
    mobile = browser.new_page(viewport={"width": 420, "height": 860})
    mobile.goto(URL)
    settle(mobile, 4)
    # (the sidebar is closed above so the responsive layout is visible)

    mobile.locator('[data-testid="stSidebarCollapseButton"] button').first.click()
    time.sleep(1.5)

    snap(mobile, "12_mobile_home.png", full=False)

    browser.close()
print("All screenshots done.")


