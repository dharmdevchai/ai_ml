import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

def run_forecast():
    # 1. Load the sample CSV
    try:
        df = pd.read_csv('NABIL_history.csv')
        # Ensure prices are floats (handles commas if they exist)
        prices = df['Close'].astype(str).str.replace(',', '').astype(float).values
        
        # 2. Windowing (Last 3 days to predict the next)
        window = 3
        if len(prices) <= window:
            print("Not enough data rows in CSV.")
            return

        X, y = [], []
        for i in range(len(prices) - window):
            X.append(prices[i : i + window])
            y.append(prices[i + window])
        
        # 3. Training
        model = LinearRegression().fit(np.array(X), np.array(y))
        
        # 4. Recursive 15-Day Prediction
        current_window = list(prices[-window:])
        predictions = []
        
        for _ in range(15):
            # Predict based on current window
            pred = model.predict(np.array(current_window).reshape(1, -1))[0]
            predictions.append(pred)
            
            # Update window: shift left and add prediction to the end
            current_window = current_window[1:] + [pred]
            
        # 5. Output
        print("\n--- 15-Day Recursive Forecast (NABIL) ---")
        for i, p in enumerate(predictions, 1):
            print(f"Day {i:02d}: रु {p:.2f}")
            
    except FileNotFoundError:
        print("Error: NABIL_history.csv not found. Create the file first!")

if __name__ == "__main__":
    run_forecast()
