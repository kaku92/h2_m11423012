# -*- coding: utf-8 -*-
"""
XGBoost 模型訓練與評估 (預測 hours-per-week)
使用多組參數嘗試 + 計算參數搜尋時間 (tuning_time)
"""

import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from preprocess import load_preprocess_data

print("=" * 60)
print("XGBoost 模型訓練與評估（含參數搜尋）")
print("=" * 60)

# ============ 1. 載入前處理後的資料 ============
print("\n[步驟 1] 執行資料前處理...")

X_train, y_train, X_test, y_test = load_preprocess_data()

print(f"\n✓ 特徵數量: {X_train.shape[1]}")
print(f"✓ 訓練樣本: {X_train.shape[0]} 筆")
print(f"✓ 測試樣本: {X_test.shape[0]} 筆")

# ============ 2. 定義候選參數組 ============
# 你可以視情況調整這幾組參數的多寡
candidate_params = [
    {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.1,
     "subsample": 0.8, "colsample_bytree": 0.8},
    {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05,
     "subsample": 0.8, "colsample_bytree": 0.8},
    {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05,
     "subsample": 0.8, "colsample_bytree": 0.8},
    {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.03,
     "subsample": 0.8, "colsample_bytree": 0.8},
]

print("\n[步驟 2] 針對多組參數進行訓練與評估（輕量調參）...")
print(f"✓ 總共要嘗試的參數組數量：{len(candidate_params)} 組")

records = []
best_model = None
best_rmse = float("inf")
best_pred = None
best_cfg = None
best_times = (None, None)  # (fit_time, pred_time)

overall_start = time.perf_counter()
tuning_start = time.perf_counter()   # ⭐ 參數搜尋開始時間

# ============ 3. 參數搜尋迴圈 ============
for idx, cfg in enumerate(candidate_params, start=1):
    print(f"\n--- 嘗試第 {idx} 組參數 ---")
    print(cfg)

    model = xgb.XGBRegressor(
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        learning_rate=cfg["learning_rate"],
        subsample=cfg["subsample"],
        colsample_bytree=cfg["colsample_bytree"],
        random_state=42,
        n_jobs=-1
    )

    # 訓練時間
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_sec = time.perf_counter() - t0

    # 預測時間
    t1 = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_sec = time.perf_counter() - t1

    # 評估指標
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred) * 100  # 轉百分比

    rec = {
        "n_estimators": cfg["n_estimators"],
        "max_depth": cfg["max_depth"],
        "learning_rate": cfg["learning_rate"],
        "subsample": cfg["subsample"],
        "colsample_bytree": cfg["colsample_bytree"],
        "train_time_sec": round(fit_sec, 4),
        "predict_time_sec": round(pred_sec, 4),
        "MAPE": round(mape, 6),
        "RMSE": round(rmse, 6),
        "R2": round(r2, 6),
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds")
    }
    records.append(rec)

    print(f"→ MAPE={mape:.4f}% | RMSE={rmse:.4f} | R²={r2:.4f}")
    print(f"→ 訓練時間={fit_sec:.4f}s | 預測時間={pred_sec:.4f}s")

    # 以 RMSE 挑最佳參數組
    if rmse < best_rmse:
        best_rmse = rmse
        best_model = model
        best_pred = y_pred
        best_cfg = cfg
        best_times = (fit_sec, pred_sec)

tuning_end = time.perf_counter()
tuning_time = tuning_end - tuning_start  # ⭐ 參數搜尋總時間

overall_end = time.perf_counter()
overall_time = overall_end - overall_start

# ============ 4. 印出所有參數組的結果 ============
print("\n" + "=" * 60)
print("XGBoost 本次所有參數組結果：")
print("=" * 60)

for i, r in enumerate(records, 1):
    print(
        f"[{i}] n_estimators={r['n_estimators']}, "
        f"max_depth={r['max_depth']}, "
        f"lr={r['learning_rate']}, "
        f"subsample={r['subsample']}, "
        f"colsample_bytree={r['colsample_bytree']} | "
        f"MAPE={r['MAPE']:.4f}%, RMSE={r['RMSE']:.4f}, R²={r['R2']:.4f} | "
        f"fit={r['train_time_sec']:.4f}s, pred={r['predict_time_sec']:.4f}s"
    )

# ============ 5. 最佳結果總結 ============
print("\n" + "=" * 60)
print("【XGBoost 最佳結果（本次 run）】")
print("=" * 60)
print(f"最佳參數組：{best_cfg}")
print(f"參數搜尋總時間（所有組合加起來）：{tuning_time:.4f} 秒")
print(f"最佳參數組的訓練時間：{best_times[0]:.4f} 秒")
print(f"最佳參數組的預測時間：{best_times[1]:.4f} 秒")
print(f"總訓練時間：{best_times[0]+best_times[1]+tuning_time:.4f} 秒")

# 用最佳預測結果重新算一次指標（用 best_pred）
best_mape = mean_absolute_percentage_error(y_test, best_pred) * 100
best_r2 = r2_score(y_test, best_pred)

print(f"MAPE: {best_mape:.2f}%")
print(f"RMSE: {best_rmse:.2f}")
print(f"R²:   {best_r2:.4f}")
print("-" * 60)
print(f"程式總耗時（含調參）：{overall_time:.4f} 秒")
print("=" * 60)

# ============ 6. （選擇性）最佳模型特徵重要性 ============
print("\n特徵重要性 (Top 10, 以最佳模型計算):")
print("-" * 60)
feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": best_model.feature_importances_
}).sort_values("Importance", ascending=False).head(10)

for _, row in feature_importance.iterrows():
    print(f"{row['Feature']:30s} : {row['Importance']:.4f}")

print("\n" + "=" * 60)
print("✓ XGBoost 參數搜尋與評估完成！")
print("=" * 60)
