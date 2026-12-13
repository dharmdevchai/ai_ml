import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate
import os
import warnings

warnings.filterwarnings('ignore')

CSV_PATH = "dataset/lec.csv"
FEATURES = ['Returns', 'MA5_diff', 'RSI', 'Lag_1', 'Vol_Change', 'Volatility']

def engineer_features(df):
    df = df.copy()
    df['Returns'] = df['CLOSE PRICE'].pct_change()
    df['MA5_diff'] = (df['CLOSE PRICE'] - df['CLOSE PRICE'].rolling(5).mean()) / (df['CLOSE PRICE'] + 1e-9)
    df['Vol_Change'] = df['TOTAL TRADED QUANTITY'].pct_change()
    df['Lag_1'] = df['Returns'].shift(1)
    df['Volatility'] = df['Returns'].rolling(window=7).std()
    
    delta = df['CLOSE PRICE'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + (gain / (loss + 1e-9))))
    return df.bfill().ffill()

def main():
    if not os.path.exists(CSV_PATH): 
        print(f"Error: {CSV_PATH} not found.")
        return
        
    raw_df = pd.read_csv(CSV_PATH)
    df = engineer_features(raw_df)
    
    X = df[FEATURES].values[:-1]
    y = df['Returns'].shift(-1).dropna().values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- AUTO-TUNING LOGIC ---
    param_dist = {
        'n_estimators': [500, 1000],
        'learning_rate': [0.01, 0.02, 0.05],
        'max_depth': [3, 4, 5],
        'subsample': [0.7, 0.8, 0.9]
    }
    
    base_gbr = GradientBoostingRegressor(random_state=42)
    search = RandomizedSearchCV(base_gbr, param_dist, n_iter=15, cv=3, random_state=42)
    search.fit(X_scaled, y)
    best_gbr = search.best_estimator_

    best_rf = RandomForestRegressor(n_estimators=500, max_depth=5, random_state=42)
    ensemble = VotingRegressor(estimators=[('gbr', best_gbr), ('rf', best_rf)])
    
    # Validation Table Generation (80/20 Split)
    split = int(len(X_scaled) * 0.8)
    ensemble.fit(X_scaled[:split], y[:split])
    val_preds = ensemble.predict(X_scaled[split:])
    
    val_table = []
    dates_val = df['BUSINESS DATE'].values[split:-1]
    prices_val = df['CLOSE PRICE'].values[split:-1]
    for i in range(len(dates_val)):
        actual = prices_val[i] * (1 + y[split+i])
        pred = prices_val[i] * (1 + val_preds[i])
        val_table.append([dates_val[i], f"रु {actual:.2f}", f"रु {pred:.2f}", f"{actual-pred:+.2f}"])

    print(f"\n[AUTO-TUNING COMPLETE] Best Settings: {search.best_params_}")
    print("\n" + "="*60 + "\n[1] AUTO-TUNED VALIDATION REPORT\n" + "="*60)
    print(tabulate(val_table[-15:], headers=["Date", "Actual", "AI Guess", "Error"], tablefmt="fancy_grid"))
    
    # --- 15-DAY NEPSE FORECAST (MON-FRI SCHEDULE) ---
    ensemble.fit(X_scaled, y)
    sim_df = raw_df.copy()
    forecast_results = []
    
    current_date = pd.to_datetime(sim_df['BUSINESS DATE'].iloc[-1])
    days_forecasted = 0

    while days_forecasted < 15:
        current_date += pd.Timedelta(days=1)
        
        # NEPSE 2026: Closed on Saturday (5) and Sunday (6)
        if current_date.weekday() >= 5:
            continue
            
        current_df = engineer_features(sim_df)
        last_X = scaler.transform(current_df[FEATURES].iloc[-1:].values)
        pred_ret = ensemble.predict(last_X)[0]
        
        # Stability Shield: Prevents the model from over-reacting
        last_real_ret = current_df['Returns'].iloc[-1]
        balanced_ret = (pred_ret * 0.75) + (last_real_ret * 0.25)
        
        last_p = sim_df['CLOSE PRICE'].iloc[-1]
        next_p = last_p * (1 + balanced_ret)
        date_str = current_date.strftime('%Y-%m-%d')
        
        forecast_results.append([date_str, f"रु {next_p:.2f}", f"{balanced_ret:+.4%}"])
        
        # Update simulation for the next recursive step
        new_row = pd.DataFrame([{
            'BUSINESS DATE': date_str, 
            'CLOSE PRICE': next_p, 
            'TOTAL TRADED QUANTITY': sim_df['TOTAL TRADED QUANTITY'].mean(),
            'HIGH PRICE': next_p * 1.01,
            'LOW PRICE': next_p * 0.99
        }])
        sim_df = pd.concat([sim_df, new_row], ignore_index=True)
        days_forecasted += 1

    print("\n" + "="*60 + "\n[2] FINAL OPTIMIZED 15-DAY NEPSE FORECAST\n" + "="*60)
    print(tabulate(forecast_results, headers=["Date", "Target Price", "Move %"], tablefmt="psql"))

if __name__ == "__main__":
    main()
