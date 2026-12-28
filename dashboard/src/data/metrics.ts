export interface CategoryTestRow {
  category: string;
  n: number;
  actual_pct: number;
  predicted_pct: number;
}

export interface MonthRow {
  month: string;
  n: number;
  rate_pct: number;
}

export interface VisitorRow {
  visitor: string;
  n: number;
  rate_pct: number;
}

export interface OsRow {
  os: string;
  n: number;
  rate_pct: number;
}

export interface CategoryAllRow {
  category: string;
  n: number;
  rate_pct: number;
}

export interface MetricsSummary {
  raw_rows: number;
  clean_rows: number;
  overall_purchase_rate_pct: number;
  total_purchases: number;
  model_metrics: {
    framework: string;
    algorithm: string;
    train_rows: number;
    test_rows: number;
    accuracy_pct: number;
    precision_pct: number;
    recall_pct: number;
    baseline_no_buy_accuracy_pct: number;
    confusion_matrix: {
      tn: number;
      fp: number;
      fn: number;
      tp: number;
    };
    test_by_category: CategoryTestRow[];
  };
  by_month: MonthRow[];
  by_visitor: VisitorRow[];
  by_os: OsRow[];
  by_category_all: CategoryAllRow[];
}

export const METRICS: MetricsSummary = {
  raw_rows: 12330,
  clean_rows: 12205,
  overall_purchase_rate_pct: 15.6,
  total_purchases: 1908,
  model_metrics: {
    framework: "PySpark 3.5.9 (Spark ML)",
    algorithm: "Logistic Regression (threshold = 0.5)",
    train_rows: 8645,
    test_rows: 3560,
    accuracy_pct: 87.6,
    precision_pct: 70.2,
    recall_pct: 40.8,
    baseline_no_buy_accuracy_pct: 83.8,
    confusion_matrix: {
      tn: 2882,
      fp: 100,
      fn: 342,
      tp: 236,
    },
    test_by_category: [
      { category: "Product Pages", n: 3257, actual_pct: 17.0, predicted_pct: 10.1 },
      { category: "No Engagement", n: 149, actual_pct: 0.0, predicted_pct: 0.0 },
      { category: "Account Pages", n: 125, actual_pct: 16.8, predicted_pct: 4.8 },
      { category: "Informational Pages", n: 29, actual_pct: 13.8, predicted_pct: 6.9 },
    ],
  },
  by_month: [
    { month: "Feb", n: 181, rate_pct: 1.7 },
    { month: "Mar", n: 1860, rate_pct: 10.3 },
    { month: "May", n: 3329, rate_pct: 11.0 },
    { month: "June", n: 285, rate_pct: 10.2 },
    { month: "Jul", n: 432, rate_pct: 15.3 },
    { month: "Aug", n: 433, rate_pct: 17.6 },
    { month: "Sep", n: 448, rate_pct: 19.2 },
    { month: "Oct", n: 549, rate_pct: 20.9 },
    { month: "Nov", n: 2982, rate_pct: 25.5 },
    { month: "Dec", n: 1706, rate_pct: 12.7 },
  ],
  by_visitor: [
    { visitor: "Returning Visitor", n: 10431, rate_pct: 14.1 },
    { visitor: "New Visitor", n: 1693, rate_pct: 24.9 },
    { visitor: "Other", n: 81, rate_pct: 19.8 },
  ],
  by_os: [
    { os: "OS 1", n: 2549, rate_pct: 14.9 },
    { os: "OS 2", n: 6541, rate_pct: 17.7 },
    { os: "OS 3", n: 2530, rate_pct: 10.6 },
    { os: "OS 4", n: 478, rate_pct: 17.8 },
    { os: "OS 8", n: 75, rate_pct: 22.7 },
  ],
  by_category_all: [
    { category: "Product Pages", n: 11103, rate_pct: 16.5 },
    { category: "No Engagement", n: 595, rate_pct: 0.5 },
    { category: "Account Pages", n: 426, rate_pct: 14.8 },
    { category: "Informational Pages", n: 81, rate_pct: 13.6 },
  ],
};
