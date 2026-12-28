# Product Recommendation Prediction (PySpark & Spark ML)

End-to-end **distributed clickstream classification pipeline** built with **Apache Spark (PySpark)** and **Spark MLlib** to predict whether an e-commerce browsing session ends in a purchase (`Revenue = True`), paired with an interactive **React + TypeScript** analytics dashboard.

Developed for **INT315: Cluster Computing** at Lovely Professional University (Valle Vamshi Krishna Yadav / `Vamshi Krishna`, Reg. No. `12308678`).

---

## Live Dashboards

- **React + TypeScript Dashboard (Vercel):** https://rapid-iodine-2nl9srr.tmp.now *(claim / permanent `.vercel.app` link can be updated once linked in Vercel)*
- **Static Interactive Dashboard (GitHub Pages):** https://vamshikrishnavalle-star.github.io/pyspark-product-recommendation-prediction/
- **Original INT315 Dashboard Snapshot:** [`assets/original_dashboard.png`](assets/original_dashboard.png)

---

## Key Results (Held-Out Test Set: `3,560` Sessions)

| Metric | Value | Note |
| :--- | :---: | :--- |
| **Raw Dataset** | `12,330` rows | UCI Online Shoppers Purchasing Intention (`18` attributes) |
| **Cleaned Sessions** | `12,205` rows | Missing values & duplicate sessions removed |
| **Overall Purchase Rate** | `15.6%` | Imbalanced binary target (`Revenue`) |
| **Accuracy** | **`87.6%`** | Beats majority-class baseline (`83.8%`) |
| **Precision (Purchase = 1)** | **`70.2%`** | `236 / (236 + 100)` |
| **Recall (Purchase = 1)** | **`40.8%`** | `236 / (236 + 342)` |
| **F1-Score (Purchase = 1)** | **`51.6%`** | Computed from test confusion matrix |

### Confusion Matrix (Logistic Regression, Threshold = `0.5`)
| | Predicted: No Buy (`0`) | Predicted: Buy (`1`) |
| :--- | :---: | :---: |
| **Actual: No Buy (`0`)** | **2,882** (TN) | 100 (FP) |
| **Actual: Buy (`1`)** | 342 (FN) | **236** (TP) |

---

## PySpark Pipeline Architecture
1. **Ingest (`spark.read.csv`):** Load `data/online_shoppers_intention.csv` with schema inference.
2. **Clean (`dropna`, `dropDuplicates`):** Remove incomplete and repeated clickstream sessions.
3. **Feature Engineering:** Derive dominant `PageCategory` (`Product_Pages`, `Account_Pages`, `Informational_Pages`, `No_Engagement`) from browsing duration columns.
4. **Encoding:** `StringIndexer` + `OneHotEncoder` on categorical features (`PageCategory`, `VisitorType`, `Month`, `OperatingSystems`, `Browser`).
5. **Vector Assembly:** Combine 10 numeric metrics + encoded vectors via `VectorAssembler`.
6. **Model & Evaluation:** 70/30 `randomSplit(seed=42)` → `LogisticRegression` → Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, and category-level conversion calibration.
7. **Outputs:** Exports `outputs/purchase_rate_by_category.png`, `outputs/rates_by_category.csv`, and `outputs/run_metrics.json`.

---

## How to Run Locally

### 1. PySpark Pipeline
```bash
pip install -r requirements.txt
python src/project41.py
```

### 2. React + TypeScript Dashboard
```bash
cd dashboard
npm install
npm run dev       # Local development server
npm run build     # Production build -> dashboard/dist
```

*(To deploy permanently on Vercel from GitHub: import this repo in Vercel, set **Root Directory** to `dashboard`, Framework **Vite**, Build Command `npm run build`, Output Directory `dist`.)*

---

## Repository Structure
```text
├── dashboard/                          # React + TypeScript + Vite + Recharts dashboard
│   ├── src/
│   │   ├── App.tsx                     # Tabbed interactive analytics UI
│   │   ├── data/metrics.ts             # Verified metrics & dataset aggregations
│   │   └── index.css                   # Responsive styling
│   ├── vercel.json                     # Vercel Vite config
│   └── package.json
├── data/
│   └── online_shoppers_intention.csv   # UCI clickstream dataset
├── src/
│   └── project41.py                    # Portable PySpark + Spark ML pipeline
├── outputs/
│   └── metrics_summary.json            # Exact aggregated metrics & dataset stats
├── docs/
│   └── index.html                      # GitHub Pages static dashboard
├── assets/
│   └── original_dashboard.png          # Original INT315 dashboard snapshot
├── requirements.txt
└── README.md
```

## Dataset Citation
Sakar, C.O., Polat, S.O., Katircioglu, M., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository.
