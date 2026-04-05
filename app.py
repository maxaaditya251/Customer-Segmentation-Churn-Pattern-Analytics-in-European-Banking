"""
ChurnIQ — Flask Application for Vercel Deployment
==================================================
This is the Vercel-compatible version of ChurnIQ.
The Streamlit version (churn_dashboard.py) is for Streamlit Cloud.

Both use the same dataset and model.pkl.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request

# ─────────────────────────────────────────────────────────────
# APP INIT
# ─────────────────────────────────────────────────────────────
app = Flask(__name__)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL (once at startup — cached for Vercel warm state)
# ─────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
DATA_PATH  = os.path.join(BASE_DIR, "European_Bank__1_.csv")

with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

MODEL     = bundle["model"]
FEAT_COLS = bundle["feat_cols"]

# ─────────────────────────────────────────────────────────────
# PRE-COMPUTE DASHBOARD STATISTICS
# ─────────────────────────────────────────────────────────────
def compute_stats():
    df = pd.read_csv(DATA_PATH)

    geo_churn    = df.groupby("Geography")["Exited"].mean().round(4).to_dict()
    geo_count    = df.groupby("Geography")["Exited"].count().to_dict()
    prod_churn   = df.groupby("NumOfProducts")["Exited"].mean().round(4).to_dict()
    prod_churn   = {int(k): float(v) for k, v in prod_churn.items()}
    gender_churn = df.groupby("Gender")["Exited"].mean().round(4).to_dict()
    active_churn = df.groupby("IsActiveMember")["Exited"].mean().round(4).to_dict()

    churned  = df[df["Exited"] == 1]
    retained = df[df["Exited"] == 0]

    age_hist_data = []
    bins = [18, 28, 38, 45, 55, 65, 100]
    labels = ["18-28", "28-38", "38-45", "45-55", "55-65", "65+"]
    for lo, hi, lbl in zip(bins[:-1], bins[1:], labels):
        c_cnt = int(((churned["Age"] >= lo) & (churned["Age"] < hi)).sum())
        r_cnt = int(((retained["Age"] >= lo) & (retained["Age"] < hi)).sum())
        age_hist_data.append({"band": lbl, "churned": c_cnt, "retained": r_cnt})

    return {
        "total":           int(len(df)),
        "churned_count":   int(len(churned)),
        "retained_count":  int(len(retained)),
        "churn_rate":      round(len(churned) / len(df) * 100, 2),
        "geo_churn":       geo_churn,
        "geo_count":       geo_count,
        "prod_churn":      prod_churn,
        "gender_churn":    gender_churn,
        "active_churn":    {int(k): float(v) for k, v in active_churn.items()},
        "churned_avg_age": round(float(churned["Age"].mean()), 1),
        "retained_avg_age":round(float(retained["Age"].mean()), 1),
        "churned_avg_bal": round(float(churned["Balance"].mean()), 0),
        "retained_avg_bal":round(float(retained["Balance"].mean()), 0),
        "age_hist":        age_hist_data,
        "model_metrics": {
            "Logistic Regression": {"accuracy":0.8085,"precision":0.5909,"recall":0.1916,"f1":0.2894,"auc":0.7734},
            "Decision Tree":       {"accuracy":0.8590,"precision":0.7706,"recall":0.4373,"f1":0.5580,"auc":0.8372},
            "Random Forest":       {"accuracy":0.8630,"precision":0.7782,"recall":0.4570,"f1":0.5759,"auc":0.8553},
            "Gradient Boosting":   {"accuracy":0.8710,"precision":0.7968,"recall":0.4914,"f1":0.6079,"auc":0.8699},
        },
        "feature_importance": {
            "Age":                    0.2037,
            "CreditScore":            0.1073,
            "EstimatedSalary":        0.1040,
            "NumOfProducts":          0.1035,
            "Age_Tenure_Interaction": 0.0957,
            "Balance":                0.0948,
            "Balance_Salary_Ratio":   0.0807,
            "Tenure":                 0.0534,
            "Product_Activity":       0.0431,
            "IsActiveMember":         0.0240,
        },
    }

# Pre-compute stats at startup
STATS = compute_stats()

# ─────────────────────────────────────────────────────────────
# PREDICTION HELPER
# ─────────────────────────────────────────────────────────────
def build_features(d):
    geo    = d.get("geo", "France")
    gender = d.get("gender", "Male")
    row = {
        "CreditScore":       float(d.get("credit", 650)),
        "Age":               float(d.get("age", 38)),
        "Tenure":            float(d.get("tenure", 5)),
        "Balance":           float(d.get("balance", 75000)),
        "NumOfProducts":     float(d.get("products", 2)),
        "HasCrCard":         float(d.get("card", 1)),
        "IsActiveMember":    1.0 if d.get("active") in ["Active", "1", 1, True] else 0.0,
        "EstimatedSalary":   float(d.get("salary", 100000)),
        "Geography_France":  1.0 if geo == "France"  else 0.0,
        "Geography_Germany": 1.0 if geo == "Germany" else 0.0,
        "Geography_Spain":   1.0 if geo == "Spain"   else 0.0,
        "Gender_Female":     1.0 if gender == "Female" else 0.0,
        "Gender_Male":       1.0 if gender == "Male"   else 0.0,
    }
    bal = row["Balance"]
    sal = row["EstimatedSalary"]
    row["Balance_Salary_Ratio"]   = bal / (sal + 1)
    row["Age_Tenure_Interaction"] = row["Age"] * row["Tenure"]
    row["Product_Activity"]       = row["NumOfProducts"] * row["IsActiveMember"]
    row["Balance_Zero"]           = 1.0 if bal == 0 else 0.0
    return pd.DataFrame([row])[FEAT_COLS]


# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", stats=json.dumps(STATS))


@app.route("/api/stats")
def api_stats():
    return jsonify(STATS)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(force=True)
        inp  = build_features(data)
        prob = float(MODEL.predict_proba(inp)[0][1])
        pct  = round(prob * 100, 1)

        if pct >= 65:
            tier = "HIGH"
            guidance = (
                "Urgent intervention required. Assign a dedicated relationship manager, "
                "offer a fee waiver or premium loyalty upgrade within 72 hours."
            )
        elif pct >= 35:
            tier = "MEDIUM"
            guidance = (
                "Proactive monitoring recommended. Enrol in targeted digital retention "
                "campaign. Send a personalised product recommendation within 2 weeks."
            )
        else:
            tier = "LOW"
            guidance = (
                "Stable profile. Maintain standard engagement cadence and flag for "
                "cross-sell review quarterly."
            )

        # Top factors
        age      = float(data.get("age", 38))
        products = int(data.get("products", 2))
        geo      = data.get("geo", "France")
        active   = data.get("active", "Active")
        gender   = data.get("gender", "Male")
        balance  = float(data.get("balance", 75000))

        factors = []
        if age >= 43:
            factors.append({"name": f"Age {int(age)} — elevated risk band", "impact": "high", "direction": "up"})
        else:
            factors.append({"name": f"Age {int(age)} — lower-risk demographic", "impact": "low", "direction": "down"})
        if products >= 3:
            factors.append({"name": f"{products} products — over-bundling detected", "impact": "critical", "direction": "up"})
        elif products == 2:
            factors.append({"name": "2 products — optimal engagement", "impact": "low", "direction": "down"})
        else:
            factors.append({"name": "1 product — under-engaged", "impact": "medium", "direction": "up"})
        if geo == "Germany":
            factors.append({"name": "Germany — 2× market churn rate", "impact": "high", "direction": "up"})
        if active in ["Inactive", "0", 0, False]:
            factors.append({"name": "Inactive member — 26.9% base rate", "impact": "medium", "direction": "up"})
        else:
            factors.append({"name": "Active member — strong retention signal", "impact": "medium", "direction": "down"})
        if gender == "Female":
            factors.append({"name": "Female — 52% higher churn likelihood", "impact": "medium", "direction": "up"})
        if balance > 80000:
            factors.append({"name": f"€{int(balance):,} balance — high-value at risk", "impact": "low", "direction": "up"})

        return jsonify({
            "probability": prob,
            "percent":     pct,
            "tier":        tier,
            "guidance":    guidance,
            "factors":     factors[:5],
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "GradientBoosting", "auc": 0.870})


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)
