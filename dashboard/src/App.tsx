import { useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Database,
  ExternalLink,
  GitBranch,
  Layers,
  ShoppingCart,
  Target,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { METRICS } from "./data/metrics";

type TabKey = "overview" | "segments" | "model" | "pipeline";
type ChartMetric = "rate_pct" | "n";

const REPO_URL =
  "https://github.com/vamshikrishnavalle-star/pyspark-product-recommendation-prediction";

const PIPELINE_STEPS = [
  {
    step: "Step 1",
    title: "Distributed Ingestion",
    desc: "spark.read.csv loads 12,330 UCI clickstream sessions (18 attributes) with schema inference.",
  },
  {
    step: "Step 2",
    title: "Data Cleaning",
    desc: "dropna() and dropDuplicates() remove incomplete and repeated sessions → 12,205 clean rows.",
  },
  {
    step: "Step 3",
    title: "Feature Engineering",
    desc: "Derives dominant PageCategory (Product, Account, Informational, No Engagement) from durations.",
  },
  {
    step: "Step 4",
    title: "Categorical Encoding",
    desc: "StringIndexer + OneHotEncoder transform PageCategory, VisitorType, Month, OS, and Browser.",
  },
  {
    step: "Step 5",
    title: "Vector Assembly",
    desc: "VectorAssembler merges 10 numeric metrics with one-hot vectors into a single ML feature column.",
  },
  {
    step: "Step 6",
    title: "Train / Test Split",
    desc: "70/30 randomSplit(seed=42) yields 8,645 training sessions and 3,560 held-out test sessions.",
  },
  {
    step: "Step 7",
    title: "Spark ML Classification",
    desc: "LogisticRegression fits binary purchase likelihood (threshold = 0.5) over the distributed pipeline.",
  },
  {
    step: "Step 8",
    title: "Evaluation & Export",
    desc: "Evaluates Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, and category calibration.",
  },
];

export default function App() {
  const [tab, setTab] = useState<TabKey>("overview");
  const [metric, setMetric] = useState<ChartMetric>("rate_pct");

  const derived = useMemo(() => {
    const { tn, fp, fn, tp } = METRICS.model_metrics.confusion_matrix;
    const precision = tp / (tp + fp);
    const recall = tp / (tp + fn);
    const f1 = (2 * precision * recall) / (precision + recall);
    const specificity = tn / (tn + fp);
    const npv = tn / (tn + fn);
    const balancedAcc = (recall + specificity) / 2;
    return {
      f1Pct: (f1 * 100).toFixed(1),
      specificityPct: (specificity * 100).toFixed(1),
      npvPct: (npv * 100).toFixed(1),
      balancedAccPct: (balancedAcc * 100).toFixed(1),
    };
  }, []);

  const metricLabel = metric === "rate_pct" ? "Purchase Rate (%)" : "Sessions (n)";

  return (
    <div className="app-shell">
      <header className="hero">
        <div>
          <h1>
            <ShoppingCart size={26} />
            Product Recommendation Prediction
          </h1>
          <p>
            Interactive React &amp; TypeScript analytics dashboard for an end-to-end{" "}
            <strong>Apache Spark (PySpark) &amp; Spark MLlib</strong> clickstream pipeline
            predicting online purchase intent.
          </p>
        </div>
        <div className="hero-actions">
          <span className="pill">{METRICS.model_metrics.framework}</span>
          <span className="pill">React + TypeScript</span>
          <a className="btn-link" href={REPO_URL} target="_blank" rel="noreferrer">
            <GitBranch size={15} />
            GitHub Repo
            <ExternalLink size={13} />
          </a>
        </div>
      </header>

      <div className="nav-bar">
        <div className="tabs" role="tablist" aria-label="Dashboard sections">
          <button
            className={`tab-btn ${tab === "overview" ? "active" : ""}`}
            onClick={() => setTab("overview")}
          >
            <BarChart3 size={15} />
            Overview
          </button>
          <button
            className={`tab-btn ${tab === "segments" ? "active" : ""}`}
            onClick={() => setTab("segments")}
          >
            <TrendingUp size={15} />
            Segments &amp; Seasonality
          </button>
          <button
            className={`tab-btn ${tab === "model" ? "active" : ""}`}
            onClick={() => setTab("model")}
          >
            <Target size={15} />
            Model &amp; Matrix
          </button>
          <button
            className={`tab-btn ${tab === "pipeline" ? "active" : ""}`}
            onClick={() => setTab("pipeline")}
          >
            <Layers size={15} />
            PySpark Pipeline
          </button>
        </div>

        {(tab === "overview" || tab === "segments") && (
          <div className="metric-toggle" aria-label="Chart metric toggle">
            <button
              className={`toggle-btn ${metric === "rate_pct" ? "active" : ""}`}
              onClick={() => setMetric("rate_pct")}
            >
              Purchase Rate (%)
            </button>
            <button
              className={`toggle-btn ${metric === "n" ? "active" : ""}`}
              onClick={() => setMetric("n")}
            >
              Session Volume (n)
            </button>
          </div>
        )}
      </div>

      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-top">
            <span>Sessions Analysed</span>
            <Database size={15} />
          </div>
          <div className="kpi-value">{METRICS.clean_rows.toLocaleString()}</div>
          <div className="kpi-sub">
            From {METRICS.raw_rows.toLocaleString()} raw UCI sessions
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-top">
            <span>Overall Purchase Rate</span>
            <ShoppingCart size={15} />
          </div>
          <div className="kpi-value">{METRICS.overall_purchase_rate_pct}%</div>
          <div className="kpi-sub">
            {METRICS.total_purchases.toLocaleString()} completed purchases
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-top">
            <span>Test Accuracy</span>
            <CheckCircle2 size={15} />
          </div>
          <div className="kpi-value">{METRICS.model_metrics.accuracy_pct}%</div>
          <div className="kpi-sub">
            +{
              (
                METRICS.model_metrics.accuracy_pct -
                METRICS.model_metrics.baseline_no_buy_accuracy_pct
              ).toFixed(1)
            }{" "}
            pts vs. {METRICS.model_metrics.baseline_no_buy_accuracy_pct}% baseline
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-top">
            <span>Precision (Buy = 1)</span>
            <Target size={15} />
          </div>
          <div className="kpi-value">{METRICS.model_metrics.precision_pct}%</div>
          <div className="kpi-sub">236 TP / 336 predicted buys</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-top">
            <span>Recall (Buy = 1)</span>
            <Activity size={15} />
          </div>
          <div className="kpi-value">{METRICS.model_metrics.recall_pct}%</div>
          <div className="kpi-sub">F1-Score: {derived.f1Pct}%</div>
        </div>
      </section>

      {tab === "overview" && (
        <>
          <section className="grid-2">
            <div className="card">
              <h2>Predicted vs Actual Purchase Rate by Category</h2>
              <div className="subtitle">
                Held-out test set (n = {METRICS.model_metrics.test_rows.toLocaleString()}) ·
                Logistic Regression (threshold = 0.5)
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={METRICS.model_metrics.test_by_category}
                    margin={{ top: 6, right: 12, left: -8, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="category" tick={{ fontSize: 12 }} />
                    <YAxis tick={{ fontSize: 12 }} unit="%" />
                    <Tooltip />
                    <Legend />
                    <Bar
                      dataKey="actual_pct"
                      name="Actual (%)"
                      fill="#1d4ed8"
                      radius={[6, 6, 0, 0]}
                    />
                    <Bar
                      dataKey="predicted_pct"
                      name="Predicted (%)"
                      fill="#ea580c"
                      radius={[6, 6, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <h2>Monthly Seasonality ({metricLabel})</h2>
              <div className="subtitle">
                All cleaned sessions · Note: Jan &amp; Apr are absent from the UCI dataset
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={METRICS.by_month}
                    margin={{ top: 6, right: 12, left: -6, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="month" tick={{ fontSize: 12 }} />
                    <YAxis
                      tick={{ fontSize: 12 }}
                      unit={metric === "rate_pct" ? "%" : ""}
                    />
                    <Tooltip />
                    <Bar
                      dataKey={metric}
                      name={metricLabel}
                      fill={metric === "rate_pct" ? "#2563eb" : "#0f766e"}
                      radius={[6, 6, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          <section className="grid-3">
            <div className="card">
              <h2>By Visitor Type</h2>
              <div className="subtitle">New visitors convert 1.77× higher than returning</div>
              <div className="chart-box-sm">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={METRICS.by_visitor} margin={{ left: -10, right: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="visitor" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} unit={metric === "rate_pct" ? "%" : ""} />
                    <Tooltip />
                    <Bar dataKey={metric} name={metricLabel} fill="#0284c7" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <h2>By Operating System (n ≥ 75)</h2>
              <div className="subtitle">Device OS code across cleaned browsing sessions</div>
              <div className="chart-box-sm">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={METRICS.by_os} margin={{ left: -10, right: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="os" tick={{ fontSize: 12 }} />
                    <YAxis tick={{ fontSize: 11 }} unit={metric === "rate_pct" ? "%" : ""} />
                    <Tooltip />
                    <Bar dataKey={metric} name={metricLabel} fill="#1d4ed8" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <h2>Confusion Matrix (Test Set)</h2>
              <div className="subtitle">Threshold = 0.5 · n = 3,560 sessions</div>
              <div className="cm-grid">
                <div />
                <div className="cm-head">Pred: No Buy</div>
                <div className="cm-head">Pred: Buy</div>

                <div className="cm-head">Actual: No Buy</div>
                <div className="cm-cell cm-tn">
                  {METRICS.model_metrics.confusion_matrix.tn.toLocaleString()}
                  <span>True Negative</span>
                </div>
                <div className="cm-cell cm-fp">
                  {METRICS.model_metrics.confusion_matrix.fp.toLocaleString()}
                  <span>False Positive</span>
                </div>

                <div className="cm-head">Actual: Buy</div>
                <div className="cm-cell cm-fn">
                  {METRICS.model_metrics.confusion_matrix.fn.toLocaleString()}
                  <span>False Negative</span>
                </div>
                <div className="cm-cell cm-tp">
                  {METRICS.model_metrics.confusion_matrix.tp.toLocaleString()}
                  <span>True Positive</span>
                </div>
              </div>
            </div>
          </section>
        </>
      )}

      {tab === "segments" && (
        <section className="grid-2">
          <div className="card">
            <h2>All-Sessions Conversion by Page Category</h2>
            <div className="subtitle">Toggle rate vs. session volume in the top-right bar</div>
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={METRICS.by_category_all} margin={{ left: -4, right: 12 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="category" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 12 }} unit={metric === "rate_pct" ? "%" : ""} />
                  <Tooltip />
                  <Bar
                    dataKey={metric}
                    name={metricLabel}
                    fill="#1d4ed8"
                    radius={[6, 6, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card">
            <h2>Monthly Breakdown Table</h2>
            <div className="subtitle">Exact counts and conversion rates from the UCI dataset</div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Month</th>
                    <th className="num">Sessions</th>
                    <th className="num">Purchase Rate</th>
                  </tr>
                </thead>
                <tbody>
                  {METRICS.by_month.map((row) => (
                    <tr key={row.month}>
                      <td>{row.month}</td>
                      <td className="num">{row.n.toLocaleString()}</td>
                      <td className="num">{row.rate_pct.toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {tab === "model" && (
        <section className="grid-2">
          <div className="card">
            <h2>Derived Classification Metrics</h2>
            <div className="subtitle">
              Calculated directly from the held-out Logistic Regression confusion matrix
            </div>
            <div className="derived-grid">
              <div className="derived-item">
                <div className="d-label">F1-Score (Purchase = 1)</div>
                <div className="d-val">{derived.f1Pct}%</div>
              </div>
              <div className="derived-item">
                <div className="d-label">Specificity (No-Buy Recall)</div>
                <div className="d-val">{derived.specificityPct}%</div>
              </div>
              <div className="derived-item">
                <div className="d-label">Negative Predictive Value</div>
                <div className="d-val">{derived.npvPct}%</div>
              </div>
              <div className="derived-item">
                <div className="d-label">Balanced Accuracy</div>
                <div className="d-val">{derived.balancedAccPct}%</div>
              </div>
            </div>
            <div className="callout">
              <strong>Imbalance insight:</strong> Always predicting &ldquo;no purchase&rdquo; already
              achieves <strong>83.8%</strong> accuracy on the test set. Spark ML Logistic
              Regression reaches <strong>87.6%</strong> accuracy with <strong>70.2%</strong>{" "}
              precision, showing strong signal on high-intent buyers while leaving room to improve
              recall by lowering the decision threshold below 0.5.
            </div>
          </div>

          <div className="card">
            <h2>Category-Level Calibration (Test Set)</h2>
            <div className="subtitle">Actual vs. predicted purchase rates across PageCategory</div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Category</th>
                    <th className="num">Test Sessions</th>
                    <th className="num">Actual %</th>
                    <th className="num">Predicted %</th>
                    <th className="num">Gap</th>
                  </tr>
                </thead>
                <tbody>
                  {METRICS.model_metrics.test_by_category.map((row) => (
                    <tr key={row.category}>
                      <td>{row.category}</td>
                      <td className="num">{row.n.toLocaleString()}</td>
                      <td className="num">{row.actual_pct.toFixed(1)}%</td>
                      <td className="num">{row.predicted_pct.toFixed(1)}%</td>
                      <td className="num">
                        {(row.predicted_pct - row.actual_pct).toFixed(1)} pts
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {tab === "pipeline" && (
        <div className="card" style={{ marginTop: 14 }}>
          <h2>End-to-End PySpark &amp; Spark ML Pipeline</h2>
          <div className="subtitle">
            Reproducible script available at <code>src/project41.py</code> in the GitHub
            repository
          </div>
          <div className="pipeline-list">
            {PIPELINE_STEPS.map((s) => (
              <div className="pipe-step" key={s.step}>
                <div className="step-num">{s.step}</div>
                <h3>{s.title}</h3>
                <p>{s.desc}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      <footer className="footer">
        Built by <strong>Valle Vamshi Krishna Yadav</strong> (B.Tech CSE, Data Science Minor —
        LPU) ·{" "}
        <a href={REPO_URL} target="_blank" rel="noreferrer">
          Source Code &amp; PySpark Pipeline on GitHub
        </a>
      </footer>
    </div>
  );
}
