import time
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from preprocess import load_preprocess_data
import pandas as pd # 確保 DataFrame 和 Series 可用

# ---------------------------------------------------------
# 1. 載入前處理後資料
# ---------------------------------------------------------
print("=== 載入前處理後資料 ===")
try:
    X_train, y_train, X_test, y_test = load_preprocess_data()
    print(f"訓練資料集筆數: {X_train.shape[0]}")
    print(f"測試資料集筆數: {X_test.shape[0]}")
except Exception as e:
    print(f"載入資料發生錯誤，請檢查您的 preprocess.py 檔案: {e}")
    exit()

# ---------------------------------------------------------
# 2. 訓練 Random Forest 迴歸模型
# ---------------------------------------------------------
print("\n---------- 開始訓練 Random Forest 模型 ----------- ")
#model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
# 🎯 套用您找到的最佳參數組合
best_params = {
    'max_depth': 15, 
    'min_samples_leaf': 9, 
    'min_samples_split': 6, 
    'n_estimators': 274
}
# 
model = RandomForestRegressor(
    n_estimators=best_params['n_estimators'],
    max_depth=best_params['max_depth'],
    min_samples_leaf=best_params['min_samples_leaf'],
    min_samples_split=best_params['min_samples_split'],
    random_state=42, 
    n_jobs=-1 # 保持使用所有核心以加速運算
)
# 記錄【訓練】開始時間
start_time_train = time.time()

# 訓練模型
model.fit(X_train, y_train)

# 記錄【訓練】結束時間
end_time_train = time.time()
training_time = end_time_train - start_time_train

# ---------------------------------------------------------
# 3. 進行預測與績效評估
# ---------------------------------------------------------
print(f"使用演算法：Random Forest Regressor")
print("\n--------------- 進行預測與績效評估 ---------------")

# 記錄【預測】開始時間
start_time_predict = time.time()

# 在測試集上進行預測
y_pred = model.predict(X_test)

# 記錄【預測】結束時間
end_time_predict = time.time()
prediction_time = end_time_predict - start_time_predict

# 計算績效指標
# 1. 均方根誤差 (RMSE)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse) # 使用 NumPy 函式計算平方根

# 2. 決定係數 (R^2)
r2 = r2_score(y_test, y_pred)

# 3. 平均絕對百分比誤差 (MAPE)
# 注意: 如果 y_test 中有 0 值，此處可能會報錯，但對於 hours-per-week 欄位通常不會為零。
# 'wape' = True 參數可以避免除以零錯誤，但我們使用 sklearn 內建函式即可。
mape = mean_absolute_percentage_error(y_test, y_pred)

# ---------------------------------------------------------
# 4. 特徵重要性分析 (新增部分)
# ---------------------------------------------------------

# 創建包含特徵名稱和重要性分數的 DataFrame
feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False).head(10)

# ---------------------------------------------------------
# 5. 輸出結果
# ---------------------------------------------------------
print(f"模型訓練所需時間: {training_time:.4f} 秒")
print(f"模型預測所需時間: {prediction_time:.4f} 秒")
print(f"總計算時間 (訓練 + 預測): {(training_time + prediction_time):.4f} 秒")

print(f"\nRMSE (均方根誤差):{rmse:.4f}")
print(f"R^2 (決定係數): {r2:.4f}")
# MAPE 通常以百分比呈現，乘以 100
print(f"MAPE (平均絕對百分比誤差):{mape * 100:.2f}%")

# 輸出前 10 特徵重要性 (使用您同學提供的格式)
print("\n--------------- 特徵重要性 (Top 10) ---------------")
for idx, row in feature_importance.iterrows():
    # 使用 f-string 的格式化對齊，{:.4f} 確保四位小數，{:30s} 確保特徵名稱有足夠空間
    print(f"{row['Feature']:30s} : {row['Importance']:.4f}")
print("-" * 50)