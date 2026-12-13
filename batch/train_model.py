# -*- coding: utf-8 -*-
"""FireWatch - ML : entrainement et comparaison de LR / RF / GBT, tuning du meilleur,
sauvegarde du PipelineModel et rapport PNG (methode proche du TP2)."""
from __future__ import print_function

import json
import os
import time

import numpy as np
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ============================================================ 1. CONFIGURATION
BASE = os.getenv("FIREWATCH_BASE", "hdfs://namenode:9000")
SPLITS_DIR = os.getenv("SPLITS_DIR", "splits_balanced")            # "splits_balanced" pour la version a 45 %
VERSION = os.getenv("MODEL_VERSION", "balanced_v1")
TRAIN_PATH = "%s/processed/ml/%s/train" % (BASE, SPLITS_DIR)
VALID_PATH = "%s/processed/ml/%s/validation" % (BASE, SPLITS_DIR)
TEST_PATH = "%s/processed/ml/%s/test" % (BASE, SPLITS_DIR)
MODEL_PATH = "%s/models/firewatch_best_%s" % (BASE, VERSION)
REPORT_DIR = os.getenv("REPORT_DIR", "/tmp/firewatch_reports")
WEIGHT_POWER = float(os.getenv("CLASS_WEIGHT_POWER", "0.5"))   # poids positif = (neg/pos) ** 0.5
F_BETA = float(os.getenv("F_BETA", "1"))                        # >1 : privilegie le rappel
MIN_PRECISION = float(os.getenv("MIN_PRECISION", "0"))
SEED = 42

NUM_CANDIDATES = [
    "detections_count", "high_conf_detections", "nh_detections", "frp_mean", "frp_max",
    "week_of_year", "month_sin", "month_cos", "history_weeks_available",
    "detections_prev_week", "detections_lag_2", "detections_lag_3", "detections_lag_4",
    "high_conf_prev_week", "high_conf_lag_2", "high_conf_lag_3", "high_conf_lag_4",
    "frp_mean_prev_week", "frp_max_prev_week", "detections_2weeks", "detections_sum_4w",
    "high_conf_sum_4w", "avg_frp_4w", "max_frp_4w", "active_weeks_4w", "detections_sum_8w",
    "high_conf_ratio",
]
CAT_COLS = ["country", "season"]

spark = SparkSession.builder.appName("FireWatch-Train-Compare-Tune").getOrCreate()
spark.sparkContext.setLogLevel("WARN")
print("\n" + "=" * 70 + "\n FIREWATCH - ENTRAINEMENT, COMPARAISON ET TUNING (LR / RF / GBT)\n" + "=" * 70)

# ============================================================ 2. DONNEES
raw_train = spark.read.parquet(TRAIN_PATH)
LABEL_SRC = "cible" if "cible" in raw_train.columns else "label"
NUM = [c for c in NUM_CANDIDATES if c in raw_train.columns]
BASELINE_COL = "nh_detections" if "nh_detections" in raw_train.columns else "detections_count"


def load(df):
    out = df.withColumn("label", F.col(LABEL_SRC).cast("double"))
    for c in NUM:
        out = out.withColumn(c, F.col(c).cast("double"))
    return out


train, valid, test = load(raw_train), load(spark.read.parquet(VALID_PATH)), load(spark.read.parquet(TEST_PATH))

# poids de classe calcules sur le TRAIN uniquement
n_pos = train.filter("label = 1").count()
n_neg = train.filter("label = 0").count()
W_POS = (n_neg / float(n_pos)) ** WEIGHT_POWER
for name in ("train", "valid", "test"):
    d = {"train": train, "valid": valid, "test": test}[name]
    n = d.count()
    p = d.filter("label = 1").count()
    print("%-6s : %8d lignes | %6d positifs (%.2f %%)" % (name, n, p, 100.0 * p / n))
print("Variables numeriques : %d | poids de la classe positive : %.2f | reference : %s > 0"
      % (len(NUM), W_POS, BASELINE_COL))


def add_weight(df):
    return df.withColumn("weight", F.when(F.col("label") == 1, F.lit(W_POS)).otherwise(F.lit(1.0)))


train, valid, test = add_weight(train), add_weight(valid), add_weight(test)

# ============================================================ 3. PREPARATION (ajustee sur train)
IMP = [c + "_imp" for c in NUM]
prep_stages = [
    Imputer(strategy="median", inputCols=NUM, outputCols=IMP),
    StringIndexer(inputCol="country", outputCol="country_idx", handleInvalid="keep"),
    StringIndexer(inputCol="season", outputCol="season_idx", handleInvalid="keep"),
    OneHotEncoder(inputCols=["country_idx", "season_idx"], outputCols=["country_oh", "season_oh"],
                  handleInvalid="keep"),
    VectorAssembler(inputCols=IMP + ["country_oh", "season_oh"], outputCol="features_raw",
                    handleInvalid="keep"),
    StandardScaler(inputCol="features_raw", outputCol="features_std", withMean=False, withStd=True),
]
prep_model = Pipeline(stages=prep_stages).fit(train)          # fit() sur train uniquement
train_t = prep_model.transform(train).cache()
valid_t = prep_model.transform(valid).cache()
test_t = prep_model.transform(test).cache()
train_t.count()


# ============================================================ 4. LES TROIS MODELES
def make_clf(name):
    if name == "LR":
        return LogisticRegression(labelCol="label", featuresCol="features_std", weightCol="weight",
                                  maxIter=100, regParam=0.01, elasticNetParam=0.0)
    if name == "RF":
        return RandomForestClassifier(labelCol="label", featuresCol="features_raw", weightCol="weight",
                                      numTrees=100, maxDepth=8, minInstancesPerNode=50,
                                      subsamplingRate=0.7, featureSubsetStrategy="sqrt", seed=SEED)
    return GBTClassifier(labelCol="label", featuresCol="features_raw", weightCol="weight",
                         maxIter=80, maxDepth=3, stepSize=0.1, subsamplingRate=0.7,
                         minInstancesPerNode=50, seed=SEED)


def param_grid(name, clf):
    g = ParamGridBuilder()
    if name == "LR":
        g.addGrid(clf.regParam, [0.001, 0.01, 0.1]).addGrid(clf.elasticNetParam, [0.0, 0.5])
    elif name == "RF":
        g.addGrid(clf.numTrees, [100, 200]).addGrid(clf.maxDepth, [6, 10]) \
         .addGrid(clf.minInstancesPerNode, [20, 50])
    else:
        g.addGrid(clf.maxDepth, [3, 5]).addGrid(clf.maxIter, [60, 120]).addGrid(clf.stepSize, [0.05, 0.1])
    return g.build()


# ============================================================ 5. METRIQUES (calculees sur le driver)
def scores(model_or_clf_model, df_t):
    """Retourne (y, p) : etiquette reelle et probabilite de la classe 1."""
    rows = (model_or_clf_model.transform(df_t)
            .select(F.col("label").alias("y"), vector_to_array("probability")[1].alias("p")).collect())
    return np.array([r["y"] for r in rows]), np.array([r["p"] for r in rows])


def curve_metrics(y, p):
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    prec, rec = tp / k, tp / max(ys.sum(), 1.0)
    pr_auc = float(np.sum(np.diff(np.concatenate(([0.0], rec))) * prec))
    fpr = np.concatenate(([0.0], np.cumsum(1 - ys) / max((1 - ys).sum(), 1.0)))
    tpr = np.concatenate(([0.0], rec))
    roc_auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))
    return pr_auc, roc_auc, prec, rec


def at_threshold(y, pred):
    pred = np.asarray(pred).astype(bool)
    yb = y == 1
    tp, fp = int((pred & yb).sum()), int((pred & ~yb).sum())
    fn, tn = int((~pred & yb).sum()), int((~pred & ~yb).sum())
    pr = tp / float(tp + fp) if tp + fp else 0.0
    rc = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": pr, "recall": rc, "f1": f1,
            "accuracy": (tp + tn) / float(len(y))}


def choose_threshold(y, p):
    b2, best = F_BETA ** 2, (0.5, -1.0)
    for t in np.arange(0.02, 0.99, 0.01):
        m = at_threshold(y, p >= t)
        if m["precision"] < MIN_PRECISION:
            continue
        d = b2 * m["precision"] + m["recall"]
        fb = (1 + b2) * m["precision"] * m["recall"] / d if d else 0.0
        if fb > best[1]:
            best = (float(t), fb)
    return best[0]


def full_eval(y, p, thr):
    pr_auc, roc_auc, prec, rec = curve_metrics(y, p)
    m = at_threshold(y, p >= thr)
    m.update({"threshold": thr, "pr_auc": pr_auc, "roc_auc": roc_auc,
              "lift": pr_auc / max(y.mean(), 1e-12)})
    return m, (prec, rec)


# ============================================================ 6. ENTRAINEMENT ET COMPARAISON
print("\n--- Entrainement des trois modeles (train) ---")
fitted, results, curves = {}, {}, {}
for name in ("LR", "RF", "GBT"):
    t0 = time.time()
    clf_model = make_clf(name).fit(train_t)
    fitted[name] = clf_model
    yv, pv = scores(clf_model, valid_t)
    thr = choose_threshold(yv, pv)                      # seuil choisi sur la VALIDATION
    mv, _ = full_eval(yv, pv, thr)
    yt, pt = scores(clf_model, test_t)
    mt, cur = full_eval(yt, pt, thr)
    results[name] = {"val": mv, "test": mt, "seconds": round(time.time() - t0, 1)}
    curves[name] = cur
    print("%-4s val PR-AUC %.4f | test PR-AUC %.4f | P %.3f R %.3f F1 %.3f | seuil %.2f | %.0fs"
          % (name, mv["pr_auc"], mt["pr_auc"], mt["precision"], mt["recall"], mt["f1"], thr,
             results[name]["seconds"]))

# reference simple (persistance) sur le test
ytest = np.array([r["y"] for r in test.select(F.col("label").alias("y")).collect()])
base_flag = np.array([r["b"] for r in test.select((F.col(BASELINE_COL) > 0).cast("int").alias("b")).collect()])
baseline = at_threshold(ytest, base_flag)
print("REFERENCE (%s > 0) : P %.3f R %.3f F1 %.3f" % (BASELINE_COL, baseline["precision"],
                                                       baseline["recall"], baseline["f1"]))

best_name = sorted(results, key=lambda n: (results[n]["val"]["pr_auc"], results[n]["val"]["f1"]),
                   reverse=True)[0]
print("\nMeilleur modele (PR-AUC validation) : %s" % best_name)

# ============================================================ 7. TUNING DU MEILLEUR
print("\n--- Tuning de %s (ParamGridBuilder, evalue sur la validation 2024) ---" % best_name)
clf = make_clf(best_name)
grid = param_grid(best_name, clf)
print("Nombre de combinaisons : %d" % len(grid))
tuning = []
for i, pm in enumerate(grid):
    m = clf.fit(train_t, pm)
    yv, pv = scores(m, valid_t)
    pr_auc = curve_metrics(yv, pv)[0]
    desc = {p.name: v for p, v in pm.items()}
    tuning.append({"params": desc, "map": pm, "val_pr_auc": pr_auc})
    print("  [%d/%d] %s -> PR-AUC val %.4f" % (i + 1, len(grid), desc, pr_auc))
best_tuned = max(tuning, key=lambda r: r["val_pr_auc"])
print("Parametres retenus : %s" % best_tuned["params"])

tuned_model = clf.fit(train_t, best_tuned["map"])
yv, pv = scores(tuned_model, valid_t)
thr_tuned = choose_threshold(yv, pv)
yt, pt = scores(tuned_model, test_t)
tuned_test, tuned_curve = full_eval(yt, pt, thr_tuned)
before = results[best_name]["test"]
print("AVANT tuning : PR-AUC %.4f P %.3f R %.3f F1 %.3f" % (before["pr_auc"], before["precision"],
                                                          before["recall"], before["f1"]))
print("APRES tuning : PR-AUC %.4f P %.3f R %.3f F1 %.3f" % (tuned_test["pr_auc"], tuned_test["precision"],
                                                          tuned_test["recall"], tuned_test["f1"]))

# ============================================================ 8. MODELE FINAL (train + validation) ET SAUVEGARDE
print("\n--- Modele final : train + validation, hyperparametres retenus ---")
final_clf = make_clf(best_name).copy(best_tuned["map"])
final_model = Pipeline(stages=prep_stages + [final_clf]).fit(train.union(valid))
yf, pf = scores(final_model, test)
final_test, final_curve = full_eval(yf, pf, thr_tuned)
print("TEST final : P %.3f R %.3f F1 %.3f PR-AUC %.4f | TP %d FP %d FN %d TN %d"
      % (final_test["precision"], final_test["recall"], final_test["f1"], final_test["pr_auc"],
         final_test["tp"], final_test["fp"], final_test["fn"], final_test["tn"]))

final_model.write().overwrite().save(MODEL_PATH)
meta = {"version": VERSION, "model": best_name, "threshold": thr_tuned, "params": best_tuned["params"],
        "features": NUM + CAT_COLS, "label": LABEL_SRC, "splits": SPLITS_DIR,
        "class_weight_positive": W_POS, "baseline": BASELINE_COL,
        "test": final_test, "comparison": {n: results[n]["test"] for n in results}}
spark.createDataFrame([(json.dumps(meta),)], ["json"]).coalesce(1).write.mode("overwrite") \
    .text(MODEL_PATH + "_metadata")
print("Modele sauvegarde : %s" % MODEL_PATH)

# ============================================================ 9. RAPPORT PNG
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
    print("\nmatplotlib absent : docker exec -u root firewatch-spark-master pip install matplotlib")

if plt is not None:
    os.makedirs(REPORT_DIR, exist_ok=True)
    names = ["LR", "RF", "GBT"]
    colors = {"LR": "#1f77b4", "RF": "#2ca02c", "GBT": "#d62728", "Reference": "#7f7f7f"}

    def cm_plot(ax, m, title):
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, "{:,}".format(int(mat[i, j])), ha="center", va="center", fontsize=11,
                        color="white" if mat[i, j] > mat.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["pred 0", "pred 1"]); ax.set_yticklabels(["reel 0", "reel 1"])
        ax.set_title(title, fontsize=10)

    # ---- figure 1 : comparaison des trois modeles (test)
    fig = plt.figure(figsize=(15, 10))
    for i, n in enumerate(names):
        cm_plot(fig.add_subplot(2, 3, i + 1), results[n]["test"],
                "%s - matrice de confusion (test, seuil %.2f)" % (n, results[n]["test"]["threshold"]))
    ax = fig.add_subplot(2, 3, 4)
    metrics = ["precision", "recall", "f1"]
    w = 0.2
    for k, n in enumerate(names + ["Reference"]):
        src = baseline if n == "Reference" else results[n]["test"]
        ax.bar(np.arange(3) + (k - 1.5) * w, [src[x] for x in metrics], w, label=n, color=colors[n])
    ax.set_xticks(range(3)); ax.set_xticklabels(["Precision", "Rappel", "F1"])
    ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.set_title("Metriques de la classe positive (test)", fontsize=10)
    ax = fig.add_subplot(2, 3, 5)
    for n in names:
        ax.plot(curves[n][1], curves[n][0], label="%s (PR-AUC %.3f)" % (n, results[n]["test"]["pr_auc"]),
                color=colors[n])
    ax.axhline(ytest.mean(), color="k", ls=":", lw=1, label="hasard (%.3f)" % ytest.mean())
    ax.set_xlabel("Rappel"); ax.set_ylabel("Precision"); ax.legend(fontsize=8)
    ax.set_title("Courbes precision-rappel (test)", fontsize=10)
    ax = fig.add_subplot(2, 3, 6); ax.axis("off")
    rows = [[n, "%.4f" % results[n]["val"]["pr_auc"], "%.4f" % results[n]["test"]["pr_auc"],
             "%.3f" % results[n]["test"]["precision"], "%.3f" % results[n]["test"]["recall"],
             "%.3f" % results[n]["test"]["f1"], "%.3f" % results[n]["test"]["roc_auc"]] for n in names]
    rows.append(["Reference", "-", "-", "%.3f" % baseline["precision"], "%.3f" % baseline["recall"],
                 "%.3f" % baseline["f1"], "-"])
    tb = ax.table(cellText=rows, colLabels=["Modele", "PR val", "PR test", "Prec.", "Rappel", "F1", "ROC"], loc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(0.9, 1.8)
    ax.set_title("Tableau comparatif (meilleur : %s)" % best_name, fontsize=10)
    fig.suptitle("FireWatch - comparaison LR / RF / GBT (jeu %s, version %s)" % (SPLITS_DIR, VERSION), fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = os.path.join(REPORT_DIR, "01_comparaison_modeles_%s.png" % VERSION)
    fig.savefig(p1, dpi=130); plt.close(fig)

    # ---- figure 2 : tuning + modele final + importance des variables
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    keys = ["precision", "recall", "f1", "pr_auc"]
    ax.bar(np.arange(4) - 0.2, [before[k] for k in keys], 0.4, label="avant tuning", color="#9ecae1")
    ax.bar(np.arange(4) + 0.2, [tuned_test[k] for k in keys], 0.4, label="apres tuning", color="#08519c")
    ax.set_xticks(range(4)); ax.set_xticklabels(["Precision", "Rappel", "F1", "PR-AUC"])
    ax.set_ylim(0, 1); ax.legend(); ax.set_title("%s : avant / apres tuning (test)" % best_name, fontsize=10)
    cm_plot(axes[1], final_test, "Modele final - matrice de confusion (test, seuil %.2f)" % thr_tuned)
    ax = axes[2]
    last = final_model.stages[-1]
    vec = np.array(last.featureImportances.toArray()) if hasattr(last, "featureImportances") \
        else np.abs(np.array(last.coefficients.toArray()))
    vec = vec[:len(NUM)]
    top = np.argsort(vec)[::-1][:12][::-1]
    ax.barh([NUM[i] for i in top], vec[top], color="#d95f02")
    ax.set_title("Variables les plus importantes (%s)" % best_name, fontsize=10)
    fig.suptitle("FireWatch - tuning et modele sauvegarde : %s %s" % (best_name, best_tuned["params"]), fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = os.path.join(REPORT_DIR, "02_tuning_et_modele_final_%s.png" % VERSION)
    fig.savefig(p2, dpi=130); plt.close(fig)

    with open(os.path.join(REPORT_DIR, "resultats_%s.json" % VERSION), "w") as fh:
        json.dump(meta, fh, indent=2, default=float)
    print("\nRapport PNG : %s\n              %s" % (p1, p2))
    print("Recuperation : docker cp firewatch-spark-master:%s ./rapport_ml" % REPORT_DIR)

spark.stop()
