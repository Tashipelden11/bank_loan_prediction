# AI-Powered Bank Loan Default Prediction System

Production-ready machine learning platform for bank loan default risk assessment. Built with Python, Streamlit, and Scikit-learn — deployable locally, on **Streamlit Cloud**, and **Render** without extra configuration.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3%2B-orange)

---

## Features

- Loan application form using **only dataset features** (no PII)
- ML models: Logistic Regression, Decision Tree, Random Forest
- Trust score, default probability, risk level, approval recommendation
- Plotly dashboards: gauges, feature importance, model comparison
- Auto-trains model on first run if artifacts are missing (cloud-friendly)

---

## Project Structure

```
bank_loan/
├── app/
│   ├── app.py              # Streamlit entry point (deploy this)
│   ├── bootstrap.py        # Auto-train on missing model
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── visualization.py
│   └── utils.py
├── data/
│   └── loan_data.csv       # Training data (committed or auto-generated)
├── models/                 # Generated at build / first run (*.pkl gitignored)
├── notebooks/
│   └── model_development.ipynb
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── train_model.py
├── requirements.txt
├── runtime.txt
├── render.yaml
├── README.md
└── .gitignore
```

---

## VS Code — Local Setup

### 1. Open project

```bash
git clone https://github.com/YOUR_USERNAME/bank-loan-ai.git
cd bank_loan
```

Open the folder in **Visual Studio Code** (`File → Open Folder`).

### 2. Virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Train model (optional — app can auto-train)

```bash
python train_model.py
```

### 5. Run Streamlit

```bash
streamlit run app/app.py
```

Open **http://localhost:8501**.

### VS Code tips

- `Ctrl+Shift+P` → **Python: Select Interpreter** → `./venv`
- Install extensions: **Python**, **Jupyter** (for notebooks)
- Optional secrets: copy `.streamlit/secrets.toml.example` → `.streamlit/secrets.toml`

---

## GitHub Upload

```bash
git init
git add .
git commit -m "Add bank loan AI prediction system"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/bank-loan-ai.git
git push -u origin main
```

### What gets committed

| Included | Excluded (`.gitignore`) |
|----------|-------------------------|
| Source code, `data/loan_data.csv` | `venv/`, `__pycache__/` |
| `.streamlit/config.toml` | `*.pkl`, `.streamlit/secrets.toml` |
| `requirements.txt`, `render.yaml` | `.DS_Store`, `.env` |

> `*.pkl` files are ignored by design. Models are built on **Render** during build, or **auto-trained** on first Streamlit Cloud / local start.

---

## Streamlit Cloud Deployment

### Prerequisites

- GitHub repository with this project
- [Streamlit Community Cloud](https://share.streamlit.io) account

### Steps

1. Push code to GitHub (see above).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Select your repository and branch (`main`).
4. Set **Main file path**:

   ```
   app/app.py
   ```

5. **Advanced settings** (optional):
   - Python version: `3.11` (matches `runtime.txt`)
6. Click **Deploy**.

### How it works on Cloud

- Streamlit installs `requirements.txt` automatically.
- On first load, `app/bootstrap.py` trains the model if `models/best_model.pkl` is missing (~30–60 seconds once).
- Subsequent loads use the cached model in the container.

### Streamlit Cloud checklist

| Setting | Value |
|---------|--------|
| Main file | `app/app.py` |
| Requirements | `requirements.txt` (root) |
| Secrets | None required (optional template in `.streamlit/secrets.toml.example`) |

### Optional: pre-build model locally

Faster first deploy (still do not commit `.pkl` if gitignored):

```bash
python train_model.py
```

---

## Render Deployment

### Option A — Blueprint (`render.yaml`)

1. Push repo to GitHub.
2. [Render Dashboard](https://dashboard.render.com) → **New** → **Blueprint**.
3. Connect the repository — Render reads `render.yaml` automatically.
4. Deploy.

**`render.yaml` configuration:**

```yaml
buildCommand: pip install --upgrade pip && pip install -r requirements.txt && python train_model.py
startCommand: streamlit run app/app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true
```

### Option B — Manual Web Service

1. **New** → **Web Service** → connect GitHub repo.
2. Settings:

   | Field | Value |
   |-------|--------|
   | **Runtime** | Python 3 |
   | **Build Command** | `pip install -r requirements.txt && python train_model.py` |
   | **Start Command** | `streamlit run app/app.py --server.port=$PORT --server.address=0.0.0.0` |
   | **Python Version** | `3.11.9` (or use `runtime.txt`) |

3. Deploy.

### Render notes

- Free tier may sleep after inactivity; first request can be slow.
- Model is trained during **build**, so runtime starts are fast.
- `$PORT` is injected by Render automatically.

---

## Requirements

| Package | Purpose |
|---------|---------|
| streamlit | Web UI |
| pandas, numpy | Data processing |
| scikit-learn | ML models |
| plotly | Charts |
| joblib | Model persistence |
| matplotlib, seaborn | Notebook EDA |
| jupyter, ipykernel | Notebooks |

**Optional:** uncomment `xgboost` in `requirements.txt` for extended experiments.

---

## Model Training

```bash
python train_model.py
```

Pipeline:

1. Load / generate `data/loan_data.csv`
2. Handle missing values, encode categoricals
3. Train Logistic Regression, Decision Tree, Random Forest
4. Compare Accuracy, Precision, Recall, F1-score
5. Save best model → `models/best_model.pkl`

---

## Risk & Approval Logic

| Default Probability | Risk Level |
|--------------------|------------|
| 0–30% | Low Risk |
| 31–60% | Medium Risk |
| > 60% | High Risk |

| Default Probability | Approval |
|--------------------|----------|
| ≤ 35% | APPROVED |
| 36–55% | CONDITIONAL |
| > 55% | REJECTED |

---

## Deployment Files Reference

| File | Purpose |
|------|---------|
| `app/app.py` | Streamlit entry point |
| `requirements.txt` | Python dependencies |
| `runtime.txt` | Python 3.11.9 (Streamlit Cloud / compatible hosts) |
| `render.yaml` | Render Blueprint |
| `.streamlit/config.toml` | Theme & server settings |
| `.streamlit/secrets.toml.example` | Secrets template |

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Model not found | Run `python train_model.py` or restart app (auto-trains) |
| Slow first Streamlit Cloud load | Normal — model training on first visit |
| Render build fails | Check Python 3.11 and `requirements.txt` versions |
| Import errors | Run from repo root; `app/app.py` adds project root to `sys.path` |

---

## License

MIT — free for learning and portfolio use.
