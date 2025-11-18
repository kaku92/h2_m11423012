

# -*- coding: utf-8 -*-
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
import time  # ✅ 計算時間

from preprocess import load_preprocess_data
#from export_results import export_to_excel  # 如果沒用到也可以先刪掉

# 🔔 紀錄整體程式開始時間
overall_start = time.time()

# 1️⃣ 載入與前處理
X_train, y_train, X_test, y_test = load_preprocess_data()

# 2️⃣ 標準化（不做 PCA，直接用原始維度）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3️⃣ GridSearch 設定（只調參 K 跟 weights）
k_values = list(range(3, 31, 2))        # 測試 K 值
weights = ['uniform', 'distance']       # 測試加權策略

param_grid = {
    'n_neighbors': k_values,
    'weights': weights
}

print("\n🌀 不使用 PCA，直接在標準化後特徵上進行 GridSearch")

grid = GridSearchCV(
    estimator=KNeighborsRegressor(),
    param_grid=param_grid,
    scoring='r2',
    cv=5,
    n_jobs=-1,
    verbose=0
)

grid_fit_start = time.time()  # ✅ GridSearch 開始時間
grid.fit(X_train_scaled, y_train)
grid_fit_end = time.time()    # ✅ GridSearch 結束時間

best_params = grid.best_params_
best_k = best_params['n_neighbors']
best_weight = best_params['weights']
best_r2_cv = grid.best_score_

print(f"最佳 K={best_k}, weights={best_weight}, 平均交叉驗證 R²={best_r2_cv:.4f}")
print(f"➡️ GridSearchCV 耗時：{grid_fit_end - grid_fit_start:.4f} 秒")

# 4️⃣ 使用最佳參數在測試集上驗證
print("\n===============================")
print("🎯 使用標準化後原始特徵（無 PCA）")
print(f"🎯 最佳參數: {best_params}")
print(f"🎯 交叉驗證最佳 R²: {best_r2_cv:.4f}")

# 重新訓練最佳模型
best_knn = KNeighborsRegressor(**best_params)

train_start = time.time()   # ✅ 訓練時間開始
best_knn.fit(X_train_scaled, y_train)
train_end = time.time()     # ✅ 訓練時間結束

predict_start = time.time() # ✅ 預測時間開始
y_pred = best_knn.predict(X_test_scaled)
predict_end = time.time()   # ✅ 預測時間結束

print(f"\n⏱ 最佳模型訓練耗時：{train_end - train_start:.4f} 秒")
print(f"⏱ 測試集預測耗時：{predict_end - predict_start:.4f} 秒")

# 5️⃣ 評估結果（只留 MAPE, RMSE, R²）
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = mean_absolute_percentage_error(y_test, y_pred) * 100  # 轉成百分比 %
r2 = r2_score(y_test, y_pred)

print("\n===== 測試集回歸評估結果 =====")
print(f"MAPE (Mean Absolute Percentage Error): {mape:.2f}%")
print(f"RMSE (Root Mean Squared Error)       : {rmse:.2f}")
print(f"R²   (R-squared)                     : {r2:.4f}")

# 🔔 整體程式總耗時
overall_end = time.time()
print(f"\n✅ 整個程式總耗時：{(train_end - train_start)+(predict_end - predict_start)+(grid_fit_end - grid_fit_start):.4f} 秒")
