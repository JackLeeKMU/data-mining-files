"""議題三：純腦影像認知障礙初篩模型（CDR=0 vs CDR=0.5）

放置位置：<project_root>/src/models_q3.py
輸入：data/processed/clean_core.csv（可改成 clean_core65.csv 做敏感度分析）
輸出：outputs/03_models/q3/（表格、模型檔）與 outputs/04_validation/q3/（圖檔）

"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import (
    train_test_split, RepeatedStratifiedKFold, StratifiedKFold,
    GridSearchCV, cross_val_predict, cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
    average_precision_score, balanced_accuracy_score,
)

# ----------------------------- 設定區（欄位名稱依你的 clean_core.csv 修改） -----------------------------
SEED = 42
DATA_FILE = "data/processed/clean_core.csv"
MODEL_DIR = "outputs/03_models"
FIG_DIR = "outputs/04_validation"
TARGET_COL = "CDR"
FEATURES = ["Age", "Sex", "eTIV", "nWBV"]
FORBIDDEN = ["MMSE"]            # 不得出現在特徵中
ID_COL = "ID"                   # 若沒有此欄會自動略過唯一性檢查
TEST_SIZE = 0.25
SENS_TARGET = 0.80              # 篩檢情境：要求敏感度至少 80%
N_BOOT = 1000

warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------- 工具函式 -----------------------------
def pick_threshold(y, p, sens_target):
    """在敏感度 >= sens_target 的條件下，選特異度最高（FPR 最低）的閾值。"""
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where((tpr >= sens_target) & np.isfinite(thr))[0]
    if len(ok) == 0:
        return 0.5
    return float(thr[ok[np.argmin(fpr[ok])]])


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    j[~np.isfinite(thr)] = -np.inf
    return float(thr[np.argmax(j)])


def cm_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else float("nan")
    return {
        "threshold": round(float(thr), 4),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Sensitivity(Recall)": div(tp, tp + fn),
        "Specificity": div(tn, tn + fp),
        "PPV(Precision)": div(tp, tp + fp),
        "NPV": div(tn, tn + fn),
        "Accuracy": div(tp + tn, tp + tn + fp + fn),
        "Balanced_Accuracy": balanced_accuracy_score(y, pred),
    }


def bootstrap_auc_ci(y, p, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def build_models():
    """回傳 {名稱: (Pipeline, 參數網格)}。"""
    lr = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)),
    ])
    rf = Pipeline([
        ("clf", RandomForestClassifier(class_weight="balanced_subsample",
                                       n_estimators=300, random_state=SEED, n_jobs=-1)),
    ])
    dummy = Pipeline([("clf", DummyClassifier(strategy="prior"))])
    return {
        "Baseline(prior)": (dummy, {}),
        "LogisticRegression": (lr, {"clf__C": [0.01, 0.1, 1, 10, 100]}),
        "RandomForest": (rf, {"clf__max_depth": [2, 3, 5],
                              "clf__min_samples_leaf": [5, 10, 20]}),
    }


# ----------------------------- 主流程 -----------------------------
def find_project_root():
    """由目前位置往上尋找含 config.yaml 的專案根目錄。"""
    root = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "config.yaml").is_file()), None)
    if root is None:
        raise FileNotFoundError("找不到含 config.yaml 的專案根目錄。")
    return root


def run_q3_screening(project_root=None, data_file=DATA_FILE, tag="q3"):
    """執行議題三完整流程。tag 可改為 q3_core65 以保留敏感度分析的輸出。"""
    project_root = Path(project_root) if project_root else find_project_root()
    out = project_root / MODEL_DIR / tag      # 表格、模型檔
    figs = project_root / FIG_DIR / tag       # 圖檔
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    # ---- 1. 讀檔與建立分析母體：CDR 0 vs 0.5 ----
    df = pd.read_csv(project_root / data_file)
    assert not set(FORBIDDEN) & set(FEATURES), "特徵中不得包含 MMSE 等測驗項目"
    df = df[df[TARGET_COL].isin([0, 0.5])].copy()
    n_before = len(df)
    df = df.dropna(subset=FEATURES + [TARGET_COL])
    print(f"分析母體：{len(df)} 筆（特徵缺失刪除 {n_before - len(df)} 筆）")
    if ID_COL in df.columns:
        assert df[ID_COL].is_unique, "同一受試者出現多筆，需改用 Group 切分"

    X = df[FEATURES].astype(float)
    y = (df[TARGET_COL] == 0.5).astype(int)       # 1 = CDR 0.5（極輕度）
    print("類別分布：CDR=0 →", int((y == 0).sum()), "；CDR=0.5 →", int((y == 1).sum()))

    # ---- 2. 切出鎖定的測試集 ----
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    cv_tune = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)

    # ---- 3. 消融實驗：nWBV / eTIV 比「只有年齡」多了什麼？（只用訓練集） ----
    subsets = {
        "Age only": ["Age"],
        "Age+Sex": ["Age", "Sex"],
        "nWBV only": ["nWBV"],
        "Age+nWBV": ["Age", "nWBV"],
        "Age+Sex+nWBV": ["Age", "Sex", "nWBV"],
        "All 4 (Age,Sex,eTIV,nWBV)": ["Age", "Sex", "eTIV", "nWBV"],
    }
    lr_fixed = build_models()["LogisticRegression"][0]
    rows = []
    for name, cols in subsets.items():
        s = cross_val_score(lr_fixed, X_tr[cols], y_tr, cv=cv_tune, scoring="roc_auc")
        rows.append({"FeatureSet": name, "AUC_mean": s.mean(), "AUC_sd": s.std()})
    abl = pd.DataFrame(rows)
    abl.to_csv(out / "ablation_auc.csv", index=False, encoding="utf-8-sig")
    print("\n[消融實驗] 訓練集 5x3 重複交叉驗證 AUC\n", abl.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(abl["FeatureSet"], abl["AUC_mean"], xerr=abl["AUC_sd"], color="#4C78A8")
    ax.axvline(0.5, ls="--", c="gray")
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("CV ROC-AUC (mean ± sd)")
    ax.set_title("Ablation: contribution of each feature set")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(figs / "fig_ablation.png", dpi=200)
    plt.close(fig)

    # ---- 4. 調參與模型比較（只用訓練集） ----
    fitted, cv_rows = {}, []
    for name, (pipe, grid) in build_models().items():
        if grid:
            gs = GridSearchCV(pipe, grid, cv=cv_tune, scoring="roc_auc", n_jobs=-1)
            gs.fit(X_tr, y_tr)
            best, best_auc, best_p = gs.best_estimator_, gs.best_score_, gs.best_params_
        else:
            best_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv_tune, scoring="roc_auc").mean()
            best = pipe.fit(X_tr, y_tr)
            best_p = {}
        fitted[name] = best
        cv_rows.append({"Model": name, "CV_AUC": best_auc, "BestParams": json.dumps(best_p)})
    cv_table = pd.DataFrame(cv_rows).sort_values("CV_AUC", ascending=False)
    cv_table.to_csv(out / "model_comparison_cv.csv", index=False, encoding="utf-8-sig")
    print("\n[模型比較] 訓練集 CV AUC\n", cv_table.round(3).to_string(index=False))

    best_name = cv_table[cv_table["Model"] != "Baseline(prior)"].iloc[0]["Model"]
    model = fitted[best_name]
    print(f"\n最佳模型：{best_name}")

    # ---- 5. 閾值：用訓練集 out-of-fold 預測決定（不看測試集） ----
    oof = cross_val_predict(
        model, X_tr, y_tr, method="predict_proba",
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    thr_screen = pick_threshold(y_tr, oof, SENS_TARGET)
    thr_youden = youden_threshold(y_tr, oof)
    print(f"閾值：預設 0.5 ／ Youden {thr_youden:.3f} ／ 篩檢(敏感度≥{SENS_TARGET:.0%}) {thr_screen:.3f}")

    # ---- 6. 測試集最終評估 ----
    model.fit(X_tr, y_tr)
    p_te = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, p_te)
    lo, hi = bootstrap_auc_ci(y_te, p_te)
    ap = average_precision_score(y_te, p_te)
    print(f"\n[測試集] AUC = {auc:.3f} (95% CI {lo:.3f}–{hi:.3f})，PR-AUC = {ap:.3f}（陽性比例 {y_te.mean():.2f}）")

    settings = {"Default 0.5": 0.5, "Youden": thr_youden, f"Screening (Sens≥{SENS_TARGET:.0%})": thr_screen}
    res = pd.DataFrame({k: cm_metrics(y_te, p_te, v) for k, v in settings.items()}).T
    res.to_csv(out / "test_metrics.csv", encoding="utf-8-sig")
    print(res.round(3).to_string())

    # ---- 7. 圖：ROC（測試集 + 訓練集 CV）與混淆矩陣 ----
    fpr, tpr, _ = roc_curve(y_te, p_te)
    fpr_o, tpr_o, _ = roc_curve(y_tr, oof)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot(fpr, tpr, lw=2, label=f"Test  AUC={auc:.3f} (95% CI {lo:.2f}–{hi:.2f})")
    ax.plot(fpr_o, tpr_o, lw=1.5, ls="-.", c="gray",
            label=f"Train CV  AUC={roc_auc_score(y_tr, oof):.3f}")
    for (k, v), mk in zip(settings.items(), ["o", "s", "^"]):
        m = cm_metrics(y_te, p_te, v)
        ax.scatter(1 - m["Specificity"], m["Sensitivity(Recall)"], marker=mk, s=60, zorder=3, label=k)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"ROC curve — {best_name}\nCDR 0 vs 0.5 (Age, Sex, eTIV, nWBV)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "fig_roc.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (k, v) in zip(axes, settings.items()):
        cm = confusion_matrix(y_te, (p_te >= v).astype(int), labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["CDR 0", "CDR 0.5"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"{k}\nthreshold={v:.2f}")
    fig.tight_layout()
    fig.savefig(figs / "fig_confusion_matrix.png", dpi=200)
    plt.close(fig)

    # ---- 8. 特徵重要性（可解釋性） ----
    perm = permutation_importance(model, X_te, y_te, scoring="roc_auc",
                                  n_repeats=100, random_state=SEED)
    imp = pd.DataFrame({"Feature": FEATURES, "PermImportance_AUC_drop": perm.importances_mean,
                        "sd": perm.importances_std}).sort_values("PermImportance_AUC_drop", ascending=False)
    if best_name == "LogisticRegression":
        coef = model.named_steps["clf"].coef_[0]
        imp["StdCoef"] = pd.Series(coef, index=FEATURES).reindex(imp["Feature"]).values
        imp["OddsRatio_per_SD"] = np.exp(imp["StdCoef"])
    imp.to_csv(out / "feature_importance.csv", index=False, encoding="utf-8-sig")
    print("\n[特徵重要性]\n", imp.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(imp["Feature"], imp["PermImportance_AUC_drop"], xerr=imp["sd"], color="#F58518")
    ax.invert_yaxis()
    ax.set_xlabel("Drop in test AUC after permutation")
    ax.set_title("Permutation importance")
    fig.tight_layout()
    fig.savefig(figs / "fig_importance.png", dpi=200)
    plt.close(fig)

    # ---- 9. 存檔 ----
    joblib.dump(model, out / "best_model.joblib")
    summary = {"n_total": int(len(df)), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
               "best_model": best_name, "test_auc": auc, "test_auc_ci95": [lo, hi],
               "test_pr_auc": ap, "thresholds": {k: float(v) for k, v in settings.items()}}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n表格與模型已寫入 {out}\n圖檔已寫入 {figs}")
    return {"metrics": res, "ablation": abl, "cv_table": cv_table, "importance": imp,
            "summary": summary, "model_dir": out, "fig_dir": figs}


if __name__ == "__main__":
    run_q3_screening()


def run_q3_diagnostics(project_root=None, data_file=DATA_FILE, tag="q3"):
    """解釋性邏輯斯迴歸與模型診斷（對應 R1 的『係數表、假設與影響力診斷』）。
    注意：此處以全部樣本做描述性推論（OR、95% CI、p），預測績效仍以 run_q3_screening 的交叉驗證與測試集為準。"""
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss

    root = Path(project_root) if project_root else find_project_root()
    out, figs = root / MODEL_DIR / tag, root / FIG_DIR / tag
    out.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(root / data_file)
    df = df[df[TARGET_COL].isin([0, 0.5])].dropna(subset=FEATURES)
    y = (df[TARGET_COL] == 0.5).astype(int).values
    Xz = (df[FEATURES] - df[FEATURES].mean()) / df[FEATURES].std()          # 每 1 SD 的勝算比
    Xc = sm.add_constant(Xz)

    fit = sm.Logit(y, Xc).fit(disp=0)
    ci = np.exp(fit.conf_int())
    tab = pd.DataFrame({"OR_per_SD": np.exp(fit.params), "CI_low": ci[0], "CI_high": ci[1], "p": fit.pvalues}).drop("const")
    tab.to_csv(out / "logit_or_table.csv", encoding="utf-8-sig")

    vif = pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])], index=FEATURES, name="VIF")
    cond = float(np.linalg.cond(Xc.values))
    vif.to_csv(out / "vif.csv", encoding="utf-8-sig")

    infl = sm.GLM(y, Xc, family=sm.families.Binomial()).fit().get_influence()
    lev, cook, rs = infl.hat_matrix_diag, infl.cooks_distance[0], infl.resid_studentized
    lev_thr, cook_thr = 2 * Xc.shape[1] / len(y), 4 / len(y)

    oof = cross_val_predict(build_models()["LogisticRegression"][0], df[FEATURES].astype(float), y,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    frac, mean_p = calibration_curve(y, oof, n_bins=5, strategy="quantile")
    brier = brier_score_loss(y, oof)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    yy = np.arange(len(tab))[::-1]
    ax.errorbar(tab["OR_per_SD"], yy, xerr=[tab["OR_per_SD"] - tab["CI_low"], tab["CI_high"] - tab["OR_per_SD"]], fmt="o", capsize=3)
    ax.axvline(1, ls="--", c="gray"); ax.set_yticks(yy); ax.set_yticklabels(tab.index); ax.set_xscale("log")
    ax.set_xlabel("Odds ratio per 1 SD (95% CI, log scale)"); ax.set_title(f"Logistic regression ORs (n={len(y)})")
    fig.tight_layout(); fig.savefig(figs / "fig_or_forest.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.plot(mean_p, frac, "o-")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed CDR 0.5 fraction")
    ax.set_title(f"Calibration (OOF), Brier = {brier:.3f}"); fig.tight_layout()
    fig.savefig(figs / "fig_calibration.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    ax.scatter(lev, rs, s=np.clip(cook / cook_thr * 25, 8, 120), alpha=0.6)
    ax.axvline(lev_thr, ls="--", c="orange", label=f"Leverage {lev_thr:.3f}"); ax.axhline(0, c="gray", lw=0.8)
    ax.set_xlabel("Leverage"); ax.set_ylabel("Studentized residual"); ax.set_title(f"Influence (n={len(y)})"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "fig_influence.png", dpi=200); plt.close(fig)

    summary = {"brier": float(brier), "condition_number": cond, "n_high_leverage": int((lev > lev_thr).sum()),
               "n_cooks_gt_4n": int((cook > cook_thr).sum()), "max_cooks": float(cook.max()), "leverage_threshold": float(lev_thr)}
    (out / "diagnostics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"or_table": tab, "vif": vif, "summary": summary, "fig_dir": figs, "model_dir": out}
