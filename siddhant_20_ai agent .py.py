"""
AI-Based Demand Forecasting and Inventory Optimization Agent
"""

import pandas as pd
import numpy as np
from datetime import timedelta
import warnings
warnings.filterwarnings("ignore")

from pmdarima import auto_arima
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


class DataPreprocessor:

    def __init__(self, filepath):
        self.filepath = filepath

    def load_data(self):
        df = pd.read_csv(self.filepath, parse_dates=["date"])
        df.sort_values("date", inplace=True)
        df.fillna(0, inplace=True)
        return df

    def create_features(self, df):
        df["month"] = df["date"].dt.month
        df["dayofweek"] = df["date"].dt.dayofweek
        df["lag_7"] = df["quantity"].shift(7)
        df["rolling_mean_7"] = df["quantity"].rolling(7).mean()
        df.dropna(inplace=True)
        return df


class ForecastingEngine:

    def __init__(self, df):
        self.df = df.set_index("date")
        self.best_model = None
        self.best_model_name = None

    def train_test_split(self, test_size=0.2):
        n = len(self.df)
        split = int(n * (1 - test_size))
        train = self.df.iloc[:split]
        test = self.df.iloc[split:]
        return train, test

    def evaluate_models(self):

        train, test = self.train_test_split()

        sarima_model = auto_arima(
            train["quantity"],
            seasonal=True,
            m=7,
            trace=False,
            error_action="ignore",
            suppress_warnings=True
        )

        sarima_pred = sarima_model.predict(n_periods=len(test))
        sarima_mae = mean_absolute_error(test["quantity"], sarima_pred)
        sarima_rmse = np.sqrt(mean_squared_error(test["quantity"], sarima_pred))

        feature_cols = ["month", "dayofweek", "lag_7", "rolling_mean_7"]

        X_train = train[feature_cols]
        y_train = train["quantity"]

        X_test = test[feature_cols]
        y_test = test["quantity"]

        xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
        xgb_model.fit(X_train, y_train)

        xgb_pred = xgb_model.predict(X_test)
        xgb_mae = mean_absolute_error(y_test, xgb_pred)
        xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))

        print("Model Comparison:")
        print("SARIMA  MAE:", round(sarima_mae, 2), "RMSE:", round(sarima_rmse, 2))
        print("XGBoost MAE:", round(xgb_mae, 2), "RMSE:", round(xgb_rmse, 2))

        if sarima_mae < xgb_mae:
            self.best_model = sarima_model
            self.best_model_name = "SARIMA"
        else:
            self.best_model = xgb_model
            self.best_model_name = "XGBoost"

        print("Best Model Selected:", self.best_model_name)

    def forecast_future(self, periods=30):

        last_date = self.df.index[-1]

        if self.best_model_name == "SARIMA":

            forecast_values = self.best_model.predict(n_periods=periods)
            forecast_values = np.array(forecast_values).astype(float)

            future_dates = pd.date_range(
                start=last_date + timedelta(days=1),
                periods=periods,
                freq="D"
            )

            forecast_series = pd.Series(
                data=forecast_values,
                index=future_dates
            )

            return forecast_series

        else:

            temp_df = self.df.copy()
            forecast_values = []

            for _ in range(periods):

                last_row = temp_df.iloc[-1:]
                new_row = last_row.copy()

                new_date = last_row.index[0] + timedelta(days=1)
                new_row.index = [new_date]

                new_row["month"] = new_date.month
                new_row["dayofweek"] = new_date.dayofweek
                new_row["lag_7"] = temp_df["quantity"].iloc[-7]
                new_row["rolling_mean_7"] = temp_df["quantity"].iloc[-7:].mean()

                pred = self.best_model.predict(
                    new_row[["month", "dayofweek", "lag_7", "rolling_mean_7"]]
                )[0]

                new_row["quantity"] = float(pred)
                temp_df = pd.concat([temp_df, new_row])
                forecast_values.append(float(pred))

            future_dates = pd.date_range(
                start=last_date + timedelta(days=1),
                periods=periods,
                freq="D"
            )

            return pd.Series(forecast_values, index=future_dates)


class InventoryOptimizer:

    def __init__(self, forecast_series, current_stock, lead_time=7):
        self.forecast = forecast_series
        self.current_stock = current_stock
        self.lead_time = lead_time

    def reorder_decision(self):

        demand_lead_time = self.forecast.iloc[:self.lead_time].sum()

        if self.current_stock < demand_lead_time:
            reorder_qty = demand_lead_time - self.current_stock
            print("Reorder Required:", int(reorder_qty), "units")
        else:
            reorder_qty = 0
            print("Stock is sufficient.")

        return reorder_qty


class DemandForecastingAgent:

    def __init__(self, data_path, current_stock):
        self.data_path = data_path
        self.current_stock = current_stock

    def run(self):

        print("Loading Data...")
        pre = DataPreprocessor(self.data_path)
        df = pre.load_data()
        df = pre.create_features(df)

        print("Training Models...")
        engine = ForecastingEngine(df)
        engine.evaluate_models()

        print("Forecasting Next 30 Days...")
        forecast = engine.forecast_future(30)

        optimizer = InventoryOptimizer(forecast, self.current_stock)
        reorder_qty = optimizer.reorder_decision()

        print("Agent Execution Completed.")
        return forecast, reorder_qty


if __name__ == "__main__":

    agent = DemandForecastingAgent(
        data_path="sales_data.csv",
        current_stock=150
    )

    forecast, reorder_qty = agent.run()

    print("Sample Forecast:")
    print(forecast.head())