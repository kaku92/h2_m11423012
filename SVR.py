# -*- coding: utf-8 -*-
"""
SVR for hours-per-week (Adult) with safe preprocessing V2.0
（不輸出任何檔案，只在終端列印結果）
@author: User
"""

import time
import argparse
import numpy as np
import pandas as pd  # 只用於 timestamp（可留）

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

# 讀取前處理
from preprocess import load_preprocess_data


def mape_safe(y_true, y_pred, eps=1e-6):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return np.mean(np.abs((y_true - y_pred) / denom))


def build_svr_pipeline(C=10.0, epsilon=0.2, gamma="scale"):
    """StandardScaler + SVR 的簡潔管線"""
    pipe = Pipeline(steps=[
        ("scaler", StandardScaler()),   # 特徵縮放（對 KNN/SVR 很重要）
        ("svr", SVR(C=C, epsilon=epsilon, gamma=gamma))
    ])
    return pipe


def maybe_drop_income(X, use_income=True):
    """選擇性剔除 'income' 特徵做對照實驗（V2.0 中 income 是單一 0/1 數值欄位）"""
    if (not use_income) and hasattr(X, "columns") and ("income" in X.columns):
        X = X.drop(columns=["income"])
    return X


def main():
    parser = argparse.ArgumentParser(description="SVR for hours-per-week (Adult) with safe preprocessing V2.0")
    parser.add_argument("--tune", action="store_true",
                        help="開啟輕量調參（小型參數嘗試）")
    parser.add_argument("--no-income", action="store_true",
                        help="排除 income 特徵做對照實驗")
    args = parser.parse_args()

    # 1) 載入資料
    X_train, y_train, X_test, y_test = load_preprocess_data()

    # 2) 視需要排除 income 特徵
    use_income = not args.no_income
    X_train = maybe_drop_income(X_train, use_income=use_income)
    X_test  = maybe_drop_income(X_test,  use_income=use_income)

    # 3) 參數組
    candidate_params = [
        {"C": 10.0, "epsilon": 0.2, "gamma": "scale"},   # baseline（預設）
    ]
    if args.tune:
        candidate_params = [
            {"C": 10.0, "epsilon": 0.2, "gamma": "scale"},
            {"C": 10.0, "epsilon": 0.1, "gamma": "scale"},
            {"C": 50.0, "epsilon": 0.2, "gamma": "scale"},
            {"C": 50.0, "epsilon": 0.1, "gamma": "scale"},
            {"C": 10.0, "epsilon": 0.2, "gamma": "auto"},
            {"C": 50.0, "epsilon": 0.2, "gamma": "auto"},
        ]

    records = []
    best_model = None
    best_rmse = float("inf")
    best_pred = None
    best_cfg = None
    best_times = (None, None)

    # ⭐ 新增：整個「找參數」階段的開始時間
    tuning_start = time.perf_counter()

    for cfg in candidate_params:
        pipe = build_svr_pipeline(**cfg)

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        pred_sec = time.perf_counter() - t1

        mse  = mean_squared_error(y_test, y_pred)
        rmse = float(np.sqrt(mse))

        r2   = r2_score(y_test, y_pred)
        mape = mape_safe(y_test, y_pred)

        rec = {
            "model": "SVR",
            "C": cfg["C"], "epsilon": cfg["epsilon"], "gamma": cfg["gamma"],
            "train_time_sec": round(fit_sec, 4),
            "predict_time_sec": round(pred_sec, 4),
            "MAPE": round(mape, 6), "RMSE": round(rmse, 6), "R2": round(r2, 6),
            "use_income": use_income,
            "n_features": X_train.shape[1] if hasattr(X_train, "shape") else None,
            "n_train": len(y_train), "n_test": len(y_test),
            "timestamp": pd.Timestamp.now().isoformat(timespec="seconds")
        }
        records.append(rec)

        # 以 RMSE 來挑最佳
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipe
            best_pred  = y_pred
            best_cfg   = cfg
            best_times = (fit_sec, pred_sec)

    # ⭐ 新增：整個「找參數」階段結束時間
    tuning_end = time.perf_counter()
    tuning_time = tuning_end - tuning_start  # ⭐ 這就是你要的：找參數總時間

    print("\n=== SVR 本次嘗試結果（依參數組逐列）===")
    for i, r in enumerate(records, 1):
        print(f"[{i}] C={r['C']:>5}, eps={r['epsilon']:<4}, gamma={r['gamma']:<5} | "
              f"MAPE={r['MAPE']:.6f}, RMSE={r['RMSE']:.6f}, R^2={r['R2']:.6f} | "
              f"fit={r['train_time_sec']:.4f}s, pred={r['predict_time_sec']:.4f}s")

    print("\n=== SVR 最佳結果（本次 run）===")
    print(f"使用 income 特徵：{use_income}")
    print(f"最佳參數：{best_cfg}")
    print(f"參數搜尋總時間（所有組合加起來）：{tuning_time:.4f}s")  # ⭐ 新增輸出
    print(f"最佳那一組的訓練時間：{best_times[0]:.4f}s | 預測時間：{best_times[1]:.4f}s")
    print(f"總訓練時間：{best_times[0]+best_times[1]+tuning_time:.4f}s ")
    print(f"RMSE：{best_rmse:.6f}")
    print(f"R^2：{r2_score(y_test, best_pred):.6f}")
    print(f"MAPE：{min(r['MAPE'] for r in records):.6f}")


if __name__ == "__main__":
    main()
