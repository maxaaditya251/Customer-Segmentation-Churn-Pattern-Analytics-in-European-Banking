# ⬡ ChurnIQ — Predictive Churn Intelligence System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-1.32-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Flask-3.0-000000?style=for-the-badge&logo=flask&logoColor=white"/>
  <img src="https://img.shields.io/badge/Vercel-Deployed-000000?style=for-the-badge&logo=vercel&logoColor=white"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-1.3-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Plotly-5.18-3F4F75?style=for-the-badge&logo=plotly&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">
  <b>End-to-end machine learning system for predicting customer churn in European retail banking.</b><br/>
  Gradient Boosting · 87.1% Accuracy · 0.870 ROC-AUC · Two Deployment Targets
</p>

---

## 🚀 Live Deployments

| Platform | URL | Stack |
|---|---|---|
| **Vercel** | [churniq.vercel.app](https://your-app.vercel.app) | Flask + HTML/Plotly.js |
| **Streamlit Cloud** | [churniq.streamlit.app](https://your-app.streamlit.app) | Streamlit + Plotly |

> Replace the links above with your actual deployment URLs after deploying.

---

## 📌 Overview

ChurnIQ predicts which bank customers are likely to churn — before they leave. The system scores every customer with a churn probability (0–100%), explains the top risk factors, and simulates how changes in engagement or product usage would affect that score.

**This repo supports two simultaneous deployments from the same codebase:**
- `app.py` → **Vercel** (Flask web app, real-time ML API)
- `churn_dashboard.py` → **Streamlit Cloud** (data science dashboard)

---

## 📊 Key Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 80.85% | 59.09% | 19.16% | 0.289 | 0.773 |
| Decision Tree | 85.90% | 77.06% | 43.73% | 0.558 | 0.837 |
| Random Forest | 86.30% | 77.82% | 45.70% | 0.576 | 0.855 |
| **Gradient Boosting ★** | **87.10%** | **79.68%** | **49.14%** | **0.608** | **0.870** |

---

## 🔍 Critical Findings

- **Over-bundling destroys loyalty** — 3–4 products → 83–100% churn rate
- **Germany anomaly** — 32.4% churn, double France (16.2%) and Spain (16.7%)
- **Wealth amplifies risk** — Churned avg. balance €91K vs €72K retained (+25.2%)
- **Engagement is the lever** — Inactive members churn at 26.9% vs 14.3% active
- **Age is the top predictor** — 20.37% Random Forest importance

---

## 📁 Project Structure

```
churniq-bank-churn-analysis/
│
├── app.py                    ← Flask app (Vercel deployment)
├── churn_dashboard.py        ← Streamlit app (Streamlit Cloud)
├── European_Bank__1_.csv     ← Dataset (10,000 records)
├── model.pkl                 ← Pre-trained Gradient Boosting model
├── requirements.txt          ← All dependencies (Flask + Streamlit)
├── vercel.json               ← Vercel deployment config
├── .gitignore
├── LICENSE
├── README.md
└── templates/
    └── index.html            ← Flask HTML dashboard (Plotly.js charts)
```

---

## ⚙️ Local Setup

```bash
# 1. Clone
git clone https://github.com/your-username/churniq-bank-churn-analysis.git
cd churniq-bank-churn-analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3a. Run Flask (Vercel version)
python app.py
# Open http://localhost:5000

# 3b. Run Streamlit
streamlit run churn_dashboard.py
# Open http://localhost:8501
```

---

## 🌐 Deploy to Vercel

### Option A — Vercel Dashboard (Recommended)
1. Push this repo to GitHub
2. Go to [vercel.com](https://vercel.com) → **New Project**
3. Import your GitHub repository
4. Vercel auto-detects `vercel.json` — no configuration needed
5. Click **Deploy**

### Option B — Vercel CLI
```bash
npm install -g vercel
vercel login
vercel --prod
```

The `vercel.json` is already configured to route all traffic to `app.py`.

---

## ☁️ Deploy to Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub → **New App**
3. Select this repo → branch `main` → file `churn_dashboard.py`
4. Click **Deploy**

---

## 🔌 API Endpoints (Vercel / Flask)

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Main dashboard |
| `/api/predict` | POST | Score a customer, returns probability + factors |
| `/api/stats` | GET | Pre-computed dashboard statistics |
| `/health` | GET | Health check |

**Example API call:**
```bash
curl -X POST https://your-app.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{"age":45,"products":3,"geo":"Germany","active":"Inactive","gender":"Female","balance":90000,"credit":620,"tenure":2,"salary":80000}'
```

**Response:**
```json
{
  "probability": 0.847,
  "percent": 84.7,
  "tier": "HIGH",
  "guidance": "Urgent intervention required...",
  "factors": [...]
}
```

---

## 📱 Dashboard Pages

| Page | Description |
|---|---|
| Overview | KPI band, churn donut, geographic analysis, key findings |
| EDA & Insights | Distributions, box plots, gender/activity comparisons |
| Feature Analysis | RF importance bars, correlation heatmap |
| Model Comparison | ROC curves, metrics table, confusion matrix |
| Risk Calculator | Profile form → ML prediction → gauge + factors |
| What-If Simulator | Live sliders → real-time API scoring → guidance |

---

## 🔧 Feature Engineering

| Feature | Formula | RF Importance |
|---|---|---|
| Balance / Salary Ratio | `balance ÷ salary` | 8.07% |
| Age × Tenure | `age × tenure` | 9.57% |
| Product × Activity | `products × is_active` | 4.31% |
| Zero Balance Flag | `balance == 0` | Binary |

Engineered features contribute **~18%** of total model importance.

---

## 📄 Deliverables

| File | Description |
|---|---|
| `churn_dashboard.py` | Streamlit dashboard (6 pages) |
| `app.py` | Flask app with REST API (Vercel) |
| `templates/index.html` | Production HTML dashboard |
| `ChurnIQ_Research_Paper.docx` | 7-section academic research paper |
| `ChurnIQ_Executive_Summary.docx` | Government-grade policy brief |

---

## 🏛️ Internship

Completed as part of the **Financial Analytics Internship** at **Skillfied Mentor** (Edgenius Skillfied Mentor Pvt. Ltd.)

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">Built with precision. Deployed with purpose. ⬡</p>
