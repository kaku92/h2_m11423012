# -*- coding: utf-8 -*-
"""

"""

import os, argparse, time, re
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor, DMatrix

# 🔹 新增：用來畫特徵重要性長條圖
import matplotlib.pyplot as plt

# ---------- metrics ----------
def mape(y_true, y_pred, eps=1e-6):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)))

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

# ---------- load Boston (StatLib txt, 11+3 或 12+2 皆可) ----------
def load_boston_statlib_txt(path="boston.txt"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到資料檔：{path}")

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    data_lines = [ln.strip() for ln in lines[22:] if ln.strip()]
    if len(data_lines) % 2 != 0:
        raise ValueError("資料行數不是偶數，檔案可能損壞。")

    cols = ["CRIM","ZN","INDUS","CHAS","NOX","RM","AGE","DIS",
            "RAD","TAX","PTRATIO","B","LSTAT"]
    feats, targets = [], []

    for i in range(0, len(data_lines), 2):
        l1 = re.sub(r'[\[\]]', ' ', data_lines[i])
        l2 = re.sub(r'[\[\]]', ' ', data_lines[i+1])
        a = np.fromstring(l1, sep=' ')
        b = np.fromstring(l2, sep=' ')

        if a.size == 11 and b.size >= 3:        
            x = np.concatenate([a, b[:2]])
            y = float(b[2])
        elif a.size == 12 and b.size >= 2:      
            x = np.concatenate([a, b[:1]])
            y = float(b[1])
        else:
            raise ValueError(f"第 {22+i+1}~{22+i+2} 行欄位數異常：行1={a.size}, 行2={b.size}\n"
                             f"l1='{l1}'\nl2='{l2}'")
        feats.append(x[:13])
        if not np.isfinite(y):
            raise ValueError(f"MEDV 解析失敗：{y}")
        targets.append(y)

    X = pd.DataFrame(feats, columns=cols)
    y = pd.Series(targets, name="MEDV", dtype=float)
    if X.shape != (506, 13) or y.shape[0] != 506:
        raise ValueError(f"讀檔尺寸不符，X={X.shape}, y={y.shape}")
    return X, y

# ---------- [2025-11-07 ADD] 產生或重用固定切分，方便你和同學對齊 ----------
def make_or_load_splits(n, k, seed, splits_in=None, splits_out=None):
    # 讀既有切分
    if splits_in and os.path.exists(splits_in):
        data = np.load(splits_in, allow_pickle=True)
        splits = []
        i = 0
        while f"tr_{i}" in data and f"va_{i}" in data:
            splits.append((data[f"tr_{i}"], data[f"va_{i}"]))
            i += 1
        if splits:
            return splits
    # 重新產生切分
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    splits = list(kf.split(np.arange(n)))
    # 輸出讓同學重用
    if splits_out:
        payload = {}
        for i, (tr, va) in enumerate(splits):
            payload[f"tr_{i}"] = tr
            payload[f"va_{i}"] = va
        os.makedirs(os.path.dirname(splits_out) or ".", exist_ok=True)
        np.savez(splits_out, **payload)
    return splits

# ---------- 5-fold CV with XGBRegressor ----------
def kfold_eval_xgb(X, y, xgb_params, k=5, seed=42, show_folds=False, splits=None):
    if splits is None:
        kf = KFold(n_splits=k, shuffle=True, random_state=seed)
        splits = list(kf.split(X))

    rows = []
    for i, (tr, va) in enumerate(splits, 1):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]

        model = XGBRegressor(random_state=seed+i, **xgb_params)
        t0 = time.perf_counter(); model.fit(X_tr, y_tr); fit_s = time.perf_counter() - t0
        t1 = time.perf_counter(); yhat = model.predict(X_va); pred_s = time.perf_counter() - t1

        row = {"fold": i, "MAPE": mape(y_va, yhat), "RMSE": rmse(y_va, yhat),
               "R2": r2_score(y_va, yhat), "fit_s": fit_s, "pred_s": pred_s}
        rows.append(row)
        if show_folds:
            print(f"  Fold {i}: MAPE={row['MAPE']:.6f}  RMSE={row['RMSE']:.6f}  "
                  f"R²={row['R2']:.6f}  fit={fit_s:.2f}s  pred={pred_s:.4f}s")

    df = pd.DataFrame(rows)
    avg = df[["MAPE","RMSE","R2","fit_s","pred_s"]].mean().to_dict()
    return df, avg

# ---------- XGBoost 內建 SHAP 排名（pred_contribs=True） ----------
def xgb_shap_rank(X, y, xgb_params, seed=42, sample_n=3000):
    model = XGBRegressor(random_state=seed, **xgb_params)
    model.fit(X, y)

    if len(X) > sample_n:
        X_use = X.sample(n=sample_n, random_state=seed)
    else:
        X_use = X

    dmat = DMatrix(X_use, feature_names=list(X.columns))
    contrib = model.get_booster().predict(dmat, pred_contribs=True)  # [n, d+1]，最後一欄是 bias
    shap_vals = contrib[:, :-1]
    imp = np.abs(shap_vals).mean(axis=0)
    rank = (pd.DataFrame({"feature": X.columns, "mean_abs_shap": imp})
              .sort_values("mean_abs_shap", ascending=False)
              .reset_index(drop=True))
    return rank

def parse_k_list(k_arg, d):
    if not k_arg: return [d]
    out = []
    for tok in (t.strip().lower() for t in k_arg.split(",")):
        if tok in ("", "all", "9999"): out.append(d)
        elif tok.startswith("p"):
            p = float(tok[1:]); out.append(max(1, int(round(d * (p/100.0)))))
        else:
            out.append(max(1, min(int(tok), d)))
    return sorted(set(out))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=str, default="boston.txt")
    ap.add_argument("--n_estimators", type=int, default=400)
    ap.add_argument("--max_depth",   type=int, default=6)
    ap.add_argument("--lr",          type=float, default=0.05)
    ap.add_argument("--subsample",   type=float, default=0.8)
    ap.add_argument("--colsample_bytree", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--show-folds", action="store_true",
                    help="列出每一折指標（題目一要求列每折＋平均）")
    # [2025-11-07 ADD] 題目一專用/固定切分/存檔
    ap.add_argument("--only-task1", action="store_true",
                    help="只跑題目一（XGBoost + K=5），輸出每折與平均；跳過 SHAP 與 Top-k")
    ap.add_argument("--splits-in", type=str, default=None,
                    help="讀取既有 KFold 切分（.npz），與同學對齊")
    ap.add_argument("--splits-out", type=str, default=None,
                    help="輸出本次 KFold 切分到 .npz，分享給同學")
    ap.add_argument("--save-baseline", action="store_true",
                    help="把題目一的每折與平均另存 CSV（results/boston_xgb_task1_k5.csv）")
    # 題目二（可選）
    ap.add_argument("--topk", type=str, default="p20,p40,p60,9999")
    ap.add_argument("--shap-n", type=int, default=3000)
    ap.add_argument("--save", action="store_true",
                    help="（題目二）存 SHAP 排名與 Top-k 結果到 results/")
    args = ap.parse_args()

    xgb_params = dict(
        n_estimators=args.n_estimators, max_depth=args.max_depth, learning_rate=args.lr,
        subsample=args.subsample, colsample_bytree=args.colsample_bytree,
        tree_method="hist", n_jobs=-1
    )

    # 讀資料
    print("=== 讀取 Boston Housing（StatLib）===")
    X, y = load_boston_statlib_txt(args.file)
    print(f"樣本數={len(X)}, 特徵數={X.shape[1]} (應為 506×13)")

    # 固定切分（題目一與題目二都重用）
    splits = make_or_load_splits(len(X), args.folds, args.seed,
                                 splits_in=args.splits_in, splits_out=args.splits_out)

    # 題目一：Baseline（全特徵）5-fold，列每折＋平均
    print("\n=== 題目一：XGBoost + 5-fold CV（全 13 特徵） ===")
    df_all, avg_all = kfold_eval_xgb(
        X, y, xgb_params, k=args.folds, seed=args.seed,
        show_folds=True,  # 題目一強制列出每折
        splits=splits
    )
    print("\n五折平均："
          f"MAPE={avg_all['MAPE']:.6f}  RMSE={avg_all['RMSE']:.6f}  R²={avg_all['R2']:.6f}  "
          f"fit={avg_all['fit_s']:.2f}s  pred={avg_all['pred_s']:.4f}s")

    if args.save_baseline:
        os.makedirs("results", exist_ok=True)
        out_path = "results/boston_xgb_task1_k5.csv"
        # 在檔尾加一列「Average」
        avg_row = pd.DataFrame([{"fold": "Average", **{k: avg_all[k] for k in ["MAPE","RMSE","R2","fit_s","pred_s"]}}])
        pd.concat([df_all, avg_row], ignore_index=True).to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"[已存] 題目一結果：{out_path}")

    # 若只跑題目一，就在這裡結束
    if args.only_task1:
        return

    # ===== 題目二（可選）：SHAP 排名 → Top-k → 5-fold 對照 =====
    print("\n=== 題目二：XGBoost 內建 SHAP（pred_contribs）→ mean|SHAP| 排名 ===")
    rank_df = xgb_shap_rank(X, y, xgb_params, seed=args.seed, sample_n=args.shap_n)
    print("Top-10 特徵：")
    for i, r in rank_df.head(10).iterrows():
        print(f"{i+1:>2}. {r['feature']:<10s} {r['mean_abs_shap']:.6f}")

    # 🔹 新增：用 mean_abs_shap 畫特徵重要性長條圖（不用 shap 套件）
    print("\n[SHAP] 產生特徵重要性長條圖中...")
    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(8, 6))
    # 反轉順序，讓最重要的在圖上方
    features = rank_df["feature"][::-1]
    values = rank_df["mean_abs_shap"][::-1]
    plt.barh(features, values)
    plt.xlabel("Mean |SHAP value|")
    plt.ylabel("Feature")
    plt.title("XGBoost Feature Importance (mean |SHAP|)")
    plt.tight_layout()
    plt.savefig("results/boston_xgb_shap_bar.png", dpi=300)
    plt.close()
    print("[SHAP] 特徵重要性長條圖已儲存於 results/boston_xgb_shap_bar.png")

   

    print("\n=== 依 Top-k 篩選特徵 → 5-fold CV 對照（重用同一組 splits）===")
    rows, k_list = [], parse_k_list(args.topk, X.shape[1])
    for k in k_list:
        keep = list(rank_df["feature"].head(k))
        df_k, avg_k = kfold_eval_xgb(X[keep], y, xgb_params, k=args.folds,
                                     seed=args.seed, show_folds=args.show_folds, splits=splits)
        rows.append({"K": k, "n_feat": len(keep), **{m: avg_k[m] for m in ["MAPE","RMSE","R2","fit_s","pred_s"]}})
        print(f"Top-{k:>3}: MAPE={avg_k['MAPE']:.6f}  RMSE={avg_k['RMSE']:.6f}  R²={avg_k['R2']:.6f}  "
              f"fit={avg_k['fit_s']:.2f}s  pred={avg_k['pred_s']:.4f}s")

    if args.save:
        os.makedirs("results", exist_ok=True)
        rank_df.to_csv("results/boston_xgb_shap_rank.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(rows).to_csv("results/boston_xgb_shap_topk_compare.csv", index=False, encoding="utf-8-sig")
        df_all.to_csv("results/boston_xgb_baseline_5fold.csv", index=False, encoding="utf-8-sig")
        # 同步把切分也存起來（若尚未存）
        if args.splits_out and not os.path.exists(args.splits_out):
            make_or_load_splits(len(X), args.folds, args.seed, splits_out=args.splits_out)
        print("\n[已存] SHAP 排名與 Top-k 結果於 results/，切分檔（如指定）亦已輸出")

if __name__ == "__main__":
    main()
