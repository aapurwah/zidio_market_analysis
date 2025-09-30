# stock_forecasting.py

import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import plotly.graph_objects as go

# -------------------- STEP 1: Get Data --------------------
print("Downloading stock data...")
data = yf.download("AAPL", start="2018-01-01", end="2023-12-31")
print(data.head())

plt.figure(figsize=(12,6))
plt.plot(data['Close'], label='Close Price')
plt.title("Apple Stock Closing Price")
plt.legend()
plt.show()

# -------------------- STEP 2: ARIMA --------------------
print("Running ARIMA model...")
model_arima = ARIMA(data['Close'], order=(5,1,0))
model_arima_fit = model_arima.fit()
forecast_arima = model_arima_fit.forecast(steps=30)

# -------------------- STEP 3: Prophet --------------------
print("Running Prophet model...")
df = data.reset_index()[['Date','Close']]
df.columns = ['ds','y']

model_prophet = Prophet()
model_prophet.fit(df)
future = model_prophet.make_future_dataframe(periods=30)
forecast_prophet = model_prophet.predict(future)

# Plot Prophet forecast
model_prophet.plot(forecast_prophet)

# -------------------- STEP 4: LSTM --------------------
print("Running LSTM model...")
scaler = MinMaxScaler(feature_range=(0,1))
scaled = scaler.fit_transform(data['Close'].values.reshape(-1,1))

# Train/Test split
train_size = int(len(scaled) * 0.8)
train_data = scaled[:train_size]
test_data = scaled[train_size:]

# Function to create sequences
def create_dataset(dataset, time_step=60):
    X, y = [], []
    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

X_train, y_train = create_dataset(train_data)
X_test, y_test = create_dataset(test_data)

# Reshape for LSTM
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Build LSTM model
model_lstm = Sequential()
model_lstm.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1],1)))
model_lstm.add(Dropout(0.2))
model_lstm.add(LSTM(units=50))
model_lstm.add(Dense(1))
model_lstm.compile(optimizer='adam', loss='mean_squared_error')

# Train LSTM
model_lstm.fit(X_train, y_train, epochs=5, batch_size=32, verbose=1)

# Predictions
predictions = model_lstm.predict(X_test)
predictions = scaler.inverse_transform(predictions.reshape(-1,1))
y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1,1))

# Evaluate LSTM
rmse_lstm = np.sqrt(mean_squared_error(y_test_rescaled, predictions))
print("LSTM RMSE:", rmse_lstm)

# -------------------- STEP 5: Visualization --------------------
print("Plotting results...")
fig = go.Figure()
fig.add_trace(go.Scatter(y=data['Close'], name="Actual"))
fig.add_trace(go.Scatter(y=forecast_arima, name="ARIMA Forecast"))
fig.add_trace(go.Scatter(x=future['ds'], y=forecast_prophet['yhat'], name="Prophet Forecast"))
fig.show()

print("✅ Project Completed Successfully!")
