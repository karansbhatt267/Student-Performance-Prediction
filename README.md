# 🎓 AI-Based Student Performance Prediction System

A complete **B.Tech Computer Engineering** college project that predicts a student's **final exam marks** using Machine Learning, classifies the performance level and gives **personalised study suggestions** — all inside a modern, responsive **Streamlit** dashboard.

![Home page](screenshots/01_home.png)

---

## 📌 Table of Contents
1. [Features](#-features)
2. [Technology Stack](#-technology-stack)
3. [Project Structure](#-project-structure)
4. [Installation and Running](#-installation-and-running)
5. [How the Machine Learning Works](#-how-the-machine-learning-works)
6. [Model Results](#-model-results)
7. [Screenshots](#-screenshots)
8. [Testing](#-testing)
9. [Code Explained in Simple English](#-code-explained-in-simple-english)
10. [Publishing on GitHub](#-publishing-on-github-step-by-step)
11. [Limitations and Future Scope](#-limitations-and-future-scope)

---

## ✨ Features

| Feature | Description |
|---|---|
| Student registration form | Name, Student ID, study hours/day, attendance %, previous marks, assignment marks |
| Marks prediction | Predicts final exam marks (0–100) using the best trained ML model |
| Performance category | **Excellent** (≥85), **Good** (70–84.9), **Average** (50–69.9), **Needs Improvement** (<50) |
| Personalised suggestions | Rule-based advice for study time, attendance, previous marks and assignments |
| Analytics | Correlation heatmap, model comparison, feature importance, data explorer |
| Interactive charts | Plotly charts (pie, histogram, scatter, gauge, bar, heatmap) + Seaborn/Matplotlib |
| Prediction history | Every prediction is saved; search, filter, clear and download as CSV |
| CSV reports | Download a single student report or the full history |
| Input validation | Rejects empty, text, negative, out-of-range, NaN and infinite values |
| Responsive design | Works on desktop and mobile screens |

## 🧰 Technology Stack

Python • Streamlit • Pandas • NumPy • Scikit-learn • Matplotlib • Seaborn • Joblib • Plotly (+ ReportLab and Playwright for the report and screenshots)

## 📁 Project Structure

```
Student_Performance_Prediction/
├── app.py                  # Streamlit web application (6 pages)
├── train_model.py          # Creates dataset, trains + evaluates models, saves model.pkl
├── utils.py                # Validation, prediction, classification, suggestions, history
├── student_performance.csv # Dataset (600 synthetic students)
├── model.pkl               # Trained model saved with Joblib
├── metrics.json            # Model results (MAE, MSE, RMSE, R²) used by the app
├── requirements.txt        # Python libraries
├── project_report.pdf      # Complete college project report (25 pages)
├── README.md               # This file
├── test_app.py             # 49 automated test checks
├── take_screenshots.py     # Takes real app screenshots with Playwright
├── generate_report.py      # Builds project_report.pdf
├── reports/                # Graphs created during training
└── screenshots/            # Real screenshots of the running application
```

## 🚀 Installation and Running

**Requirements:** Python 3.9 or newer.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Student_Performance_Prediction.git
cd Student_Performance_Prediction

# 2. (Recommended) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 3. Install the libraries
pip install -r requirements.txt

# 4. (Optional) re-create dataset and re-train the models
python train_model.py

# 5. Start the web app
streamlit run app.py
```

The app opens at **http://localhost:8501**.

> The repository already contains `student_performance.csv`, `model.pkl` and `metrics.json`, so step 4 is optional.
> If you delete them, just run `python train_model.py` once to create them again.

## 🤖 How the Machine Learning Works

1. **Dataset** – 600 synthetic students are generated with NumPy. Final marks depend on study hours, attendance, previous marks and assignment marks, plus random noise. 20 missing values are added on purpose.
2. **Preprocessing** – remove duplicates, fill missing values with the median, clip values to valid ranges.
3. **Split** – 80 % training (480 rows), 20 % testing (120 rows), `random_state=42`.
4. **Scaling + Model** – a scikit-learn `Pipeline` of `StandardScaler` → model.
5. **Models** – Linear Regression and Random Forest Regressor (300 trees, depth 12).
6. **Evaluation** – MAE, MSE, RMSE and R² on the unseen test set.
7. **Selection** – the model with the highest R² is saved as `model.pkl` using Joblib.

## 📊 Model Results

Evaluated on 120 unseen test students:

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| **Linear Regression (best)** | **3.3536** | **17.8907** | **4.2297** | **0.8719** |
| Random Forest | 3.8568 | 23.4710 | 4.8447 | 0.8320 |

**Why does Linear Regression win?** The synthetic data is created mostly with a linear formula, so a linear model fits it very well. With real-world data (more non-linear), Random Forest may win. The training script picks the better model automatically.

## 🖼️ Screenshots

| Prediction result (high performer) | Dashboard |
|---|---|
| ![Result](screenshots/04_result_high.png) | ![Dashboard](screenshots/06_dashboard.png) |

| Model comparison | Prediction history |
|---|---|
| ![Models](screenshots/08_analytics_model_comparison.png) | ![History](screenshots/10_history.png) |

| Validation errors | Mobile view |
|---|---|
| ![Validation](screenshots/03_validation_errors.png) | ![Mobile](screenshots/12_mobile_home.png) |

More screenshots are in the [`screenshots/`](screenshots) folder.

## 🧪 Testing

Run all tests with:

```bash
python test_app.py
```

The script runs **49 checks**:

* **High, good, average, low** students → correct category.
* **Invalid inputs** – negative numbers, values above range, text in number fields, NaN, infinity, bad name/ID.
* **Missing inputs** – every field empty one by one, all empty, whitespace-only name.
* **Boundary values** – all zeros, maximum values, category limits (85 / 70 / 50).
* **History** – save, clear, corrupted/empty file.
* **Real application** – Streamlit's `AppTest` opens all 6 pages and fills the form like a user.

Result: **49 passed, 0 failed.** Details are in Section 12 of `project_report.pdf`.

## 📖 Code Explained in Simple English

**`train_model.py` – the "teacher" of the computer**
* `generate_dataset()` makes 600 fake students. Each student has study hours, attendance, previous marks and assignment marks. The final marks are calculated from them plus a little random noise, like real life.
* `preprocess()` cleans the table: removes duplicates, fills empty cells with the middle (median) value, and keeps numbers inside valid limits.
* `train_test_split` hides 20 % of the students from the model. After learning, we test the model on those hidden students to see how good it really is.
* `Pipeline([StandardScaler, model])` first puts all numbers on the same scale and then predicts. Keeping both together means the same steps are repeated automatically when we predict later.
* `evaluate()` measures the error: **MAE** (average mistake in marks), **MSE/RMSE** (squared mistakes, punishes big errors), **R²** (how much of the marks pattern the model understands; 1.0 is perfect).
* `joblib.dump()` saves the best model into `model.pkl`, so we do not need to train again every time.

**`utils.py` – the "brain" used by the website**
* `validate_inputs()` checks the form: name and ID must be valid, numbers must exist and be inside the allowed range. It returns a list of error messages.
* `predict_marks()` loads the saved model's answer and keeps it between 0 and 100.
* `classify_performance()` uses simple `if` statements to give Excellent / Good / Average / Needs Improvement.
* `generate_suggestions()` checks each input and adds a helpful tip (for example: attendance below 75 % gives a warning).
* `add_to_history()` / `load_history()` store predictions in `prediction_history.csv`.

**`app.py` – the "face" of the project**
* `st.set_page_config` and the CSS block create the colourful modern look.
* The sidebar `st.radio` is the navigation menu. Each page is one function: `page_home`, `page_dashboard`, `page_predict`, `page_analytics`, `page_history`, `page_about`.
* `st.form` groups the input boxes; the prediction runs only when the **Predict** button is clicked.
* Plotly (`px.pie`, `px.histogram`, `px.scatter`, `go.Indicator`) draws the interactive charts.
* `st.download_button` lets the user download CSV reports.

## 🌐 Publishing on GitHub (step by step)

### Option A – Using the GitHub website + Git

1. **Create an account / log in** at <https://github.com>.
2. Click **“+” → New repository**.
3. Fill in:
   * **Repository name:** `Student_Performance_Prediction`
   * **Description:** `AI-Based Student Performance Prediction System using Python, Streamlit and Scikit-learn`
   * Select **Public** ✅
   * **Do NOT** tick “Add a README / .gitignore / license” (we already have them).
4. Click **Create repository**.
5. Open a terminal inside the project folder and run:

```bash
git init
git add .
git commit -m "Initial commit: AI-Based Student Performance Prediction System"
git branch -M main
git remote add origin https://github.com/<your-username>/Student_Performance_Prediction.git
git push -u origin main
```

6. Refresh the GitHub page – all files (code, dataset, model, report PDF, screenshots) should be visible.

> If Git asks for a password, use a **Personal Access Token**: GitHub → Settings → Developer settings → Personal access tokens → *Generate new token* (tick `repo`), and paste it as the password.

### Option B – Upload without Git commands
1. Create the public repository as in steps 1-4 above.
2. Click **“uploading an existing file”**.
3. Drag and drop **all files and folders** (`app.py`, `train_model.py`, `utils.py`, `student_performance.csv`, `model.pkl`, `metrics.json`, `requirements.txt`, `README.md`, `project_report.pdf`, `reports/`, `screenshots/`, …).
4. Click **Commit changes**.

### Make an existing private repository public
Repository → **Settings** → scroll to **Danger Zone** → **Change repository visibility** → **Make public** → confirm by typing the repository name.

### Upload the report as a Release (optional)
Repository → **Releases** → **Create a new release** → tag `v1.0` → attach `project_report.pdf` → **Publish release**.

### Deploy online for free (optional)
1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. Click **New app**, choose your repository, branch `main`, main file `app.py`.
3. Click **Deploy**. You get a public link such as `https://<your-app>.streamlit.app` that you can add to the README and show in your viva.

### Deliverables checklist

- [x] `app.py`, `train_model.py`, `utils.py`
- [x] `student_performance.csv` (600 records)
- [x] `model.pkl`
- [x] `requirements.txt`
- [x] `README.md`
- [x] `project_report.pdf`
- [x] `screenshots/`

## ⚠️ Limitations and Future Scope

* The dataset is **synthetic**; for real use, train on real college data.
* Only four input features are used.
* History is stored in a local CSV file and there is no login system.
* Future: more features, XGBoost / neural networks, cross-validation, database, bulk CSV upload, e-mail alerts, online deployment.

## 📜 License

Released under the [MIT License](LICENSE) – free for learning and academic use.

---
*Made for B.Tech Computer Engineering • Python • Streamlit • Scikit-learn*
