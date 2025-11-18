# -*- coding: utf-8 -*-
"""
資料前處理 (for KNN 預測 hours-per-week)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_preprocess_data():
    # 1. 欄位名稱定義
    column_names = [
        'age', 'workclass', 'fnlwgt', 'education', 'education-num',
        'marital-status', 'occupation', 'relationship', 'race', 'sex',
        'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
    ]    
    
    # 2. 載入訓練與測試資料
    train_path = 'AdultData/adult.data'
    test_path = 'AdultData/adult.test'
    train_df = pd.read_csv(train_path, header=None, names=column_names, 
                           sep=r',\s*', engine='python', na_values='?')
    test_df = pd.read_csv(test_path, header=None, names=column_names, 
                          sep=r',\s*', engine='python', na_values='?', skiprows=1)
    
    train_df_org = train_df.copy()
    test_df_org = test_df.copy()
    
    # 3. 移除不需要欄位
    columns_to_drop = ['fnlwgt', 'education']  # 這兩個沒太大意義
    train_df = train_df.drop(columns=columns_to_drop, axis=1)
    test_df = test_df.drop(columns=columns_to_drop, axis=1)
    print(f"\n移除了 {len(columns_to_drop)} 個欄位: {columns_to_drop}")
    
    # 4. 處理缺失值
    train_df.dropna(inplace=True)
    test_df.dropna(inplace=True)
    
    # 修正測試資料集 income 欄位的句點
    test_df['income'] = test_df['income'].str.replace('.', '', regex=False)
    
    train_df.reset_index(drop=True, inplace=True)
    test_df.reset_index(drop=True, inplace=True)
    
    # 5. 資料特徵編碼
    train_df['source'] = 'train'
    test_df['source'] = 'test'
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # 對 income（仍作為特徵）進行 Label Encoding
    le = LabelEncoder()
    combined_df['income'] = le.fit_transform(combined_df['income'])
    
    # 找出要做 One-Hot 的類別欄位（排除目標欄位 hours-per-week）
    categorical_cols = combined_df.select_dtypes(include=['object']).columns
    categorical_cols = [col for col in categorical_cols if col not in ['hours-per-week']]
    
    combined_df = pd.get_dummies(combined_df, columns=categorical_cols, drop_first=True)
    
    # 分開訓練與測試
    train_df = combined_df[combined_df['source_train'] == 1].copy()
    test_df = combined_df[combined_df['source_train'] == 0].copy()
    
    train_df.drop(columns=['source_train'], inplace=True)
    test_df.drop(columns=['source_train'], inplace=True)
    
    # 6. 分割成 X 和 y（目標改為 hours-per-week）
    X_train = train_df.drop('hours-per-week', axis=1)
    y_train = train_df['hours-per-week']
    X_test = test_df.drop('hours-per-week', axis=1)
    y_test = test_df['hours-per-week']
    
    print("\n資料編碼與最終分割完成！")
    print(f"訓練資料最終維度: {X_train.shape}")
    print(f"測試資料最終維度: {X_test.shape}")
    
    print("--------------------前處理完成--------------------")

    return X_train, y_train, X_test, y_test
