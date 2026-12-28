"""
INT315 - Project 41: Product Recommendation Prediction (PySpark + Spark ML)

Predicts whether an online shopping session ends in a purchase (Revenue = True)
from clickstream and session-level features using Apache Spark DataFrames and
Spark ML (StringIndexer, OneHotEncoder, VectorAssembler, LogisticRegression).

Usage:
    python src/project41.py
    python src/project41.py --data data/online_shoppers_intention.csv --out outputs
"""

import argparse
import csv
import json
import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler


def main() -> None:
    parser = argparse.ArgumentParser(description="PySpark Product Recommendation Prediction")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument(
        "--data",
        default=os.path.join(base_dir, "data", "online_shoppers_intention.csv"),
        help="Path to online_shoppers_intention.csv",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(base_dir, "outputs"),
        help="Directory for output charts, CSV, and JSON summary",
    )
    parser.add_argument("--show", action="store_true", help="Display matplotlib chart interactively")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("ProductRecommendationPrediction-Project41")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    # STEP 1: Load data
    df = spark.read.csv(args.data, header=True, inferSchema=True)
    raw_rows = df.count()
    print(f"Loaded rows: {raw_rows} | Columns: {len(df.columns)}")
    df.printSchema()

    # STEP 2: Clean missing values & duplicate sessions
    df = df.dropna().dropDuplicates()
    clean_rows = df.count()
    print(f"Rows after cleaning: {clean_rows}")

    # STEP 3: Target label & dominant PageCategory feature
    df = df.withColumn("label", F.col("Revenue").cast("double"))
    df = df.withColumn(
        "PageCategory",
        F.when(
            (F.col("Administrative_Duration") == 0)
            & (F.col("Informational_Duration") == 0)
            & (F.col("ProductRelated_Duration") == 0),
            "No_Engagement",
        )
        .when(
            (F.col("ProductRelated_Duration") >= F.col("Administrative_Duration"))
            & (F.col("ProductRelated_Duration") >= F.col("Informational_Duration")),
            "Product_Pages",
        )
        .when(F.col("Administrative_Duration") >= F.col("Informational_Duration"), "Account_Pages")
        .otherwise("Informational_Pages"),
    )

    # STEP 4: Encode categorical columns
    cat_cols = ["PageCategory", "VisitorType", "Month", "OperatingSystems", "Browser"]
    for c in cat_cols:
        df = StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep").fit(df).transform(df)

    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in cat_cols],
        outputCols=[f"{c}_vec" for c in cat_cols],
    )
    df = encoder.fit(df).transform(df)

    # STEP 5: Assemble feature vector
    num_cols = [
        "Administrative", "Administrative_Duration",
        "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration",
        "BounceRates", "ExitRates", "PageValues", "SpecialDay",
    ]
    assembler = VectorAssembler(
        inputCols=num_cols + [f"{c}_vec" for c in cat_cols],
        outputCol="features",
    )
    data = assembler.transform(df)

    # STEP 6: Train / test split
    train, test = data.randomSplit([0.7, 0.3], seed=42)
    train_count, test_count = train.count(), test.count()
    print(f"Train rows: {train_count} | Test rows: {test_count}")

    # STEP 7: Train Logistic Regression
    lr = LogisticRegression(featuresCol="features", labelCol="label")
    model = lr.fit(train)
    predictions = model.transform(test)

    # STEP 8: Evaluation
    acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy").evaluate(predictions)
    prec = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="precisionByLabel", metricLabel=1.0).evaluate(predictions)
    rec = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="recallByLabel", metricLabel=1.0).evaluate(predictions)
    f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1").evaluate(predictions)
    roc_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC").evaluate(predictions)

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    # Confusion Matrix
    print("Confusion Matrix:")
    predictions.groupBy("label").pivot("prediction").count().orderBy("label").show()

    # STEP 9: Purchase Rate by Product Category
    rates = (
        predictions.groupBy("PageCategory")
        .agg(
            F.count("*").alias("sessions"),
            F.round(F.avg("label") * 100, 1).alias("actual_rate_pct"),
            F.round(F.avg("prediction") * 100, 1).alias("predicted_rate_pct"),
        )
        .orderBy(F.desc("sessions"))
    )
    rates.show()

    rows = rates.collect()
    names = [r["PageCategory"].replace("_", " ") for r in rows]
    actual = [r["actual_rate_pct"] for r in rows]
    predicted = [r["predicted_rate_pct"] for r in rows]

    x = list(range(len(names)))
    plt.figure(figsize=(8.5, 4.8))
    plt.bar([i - 0.2 for i in x], actual, width=0.4, label="Actual", color="#1d4ed8")
    plt.bar([i + 0.2 for i in x], predicted, width=0.4, label="Predicted", color="#f97316")
    plt.xticks(x, names, rotation=15)
    plt.ylabel("Purchase rate (%)")
    plt.title("Actual vs Predicted Purchase Rate by Product Category (PySpark LR)")
    plt.legend()
    plt.tight_layout()

    chart_path = os.path.join(args.out, "purchase_rate_by_category.png")
    csv_out_path = os.path.join(args.out, "rates_by_category.csv")
    plt.savefig(chart_path, dpi=150)
    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(rates.columns)
        for r in rows:
            w.writerow(list(r))

    metrics_path = os.path.join(args.out, "run_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "raw_rows": raw_rows,
                "clean_rows": clean_rows,
                "train_rows": train_count,
                "test_rows": test_count,
                "accuracy": round(acc, 4),
                "precision_class_1": round(prec, 4),
                "recall_class_1": round(rec, 4),
                "f1_weighted": round(f1, 4),
                "roc_auc": round(roc_auc, 4),
                "by_category": [dict(r.asDict()) for r in rows],
            },
            f,
            indent=2,
        )

    print(f"Saved: {chart_path}")
    print(f"Saved: {csv_out_path}")
    print(f"Saved: {metrics_path}")

    if args.show:
        plt.show()

    spark.stop()


if __name__ == "__main__":
    main()
