import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from scipy.optimize import linprog


df = pd.read_csv("time_series_60min_singleindex_filtered.csv")

# Display all column names
print(df.columns.tolist())

# Display data types and non-null counts
df.info()

# Count missing values per column
print("\nMissing values:")
print(df.isna().sum())

# Convert timestamps to datetime
df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)

# Sort chronologically and reset index
df = df.sort_values("utc_timestamp").reset_index(drop=True)

# Check duplicate timestamps
print("\nDuplicate timestamps:")
print(df["utc_timestamp"].duplicated().sum())

# Check hourly continuity
print("\nTime intervals:")
print(df["utc_timestamp"].diff().value_counts())

df1 = df[[
    'utc_timestamp',
    'DE_load_actual_entsoe_transparency',
    'DE_load_forecast_entsoe_transparency',
    'DE_solar_capacity',
    'DE_solar_generation_actual',
    'DE_wind_capacity',
    'DE_wind_generation_actual'
]].rename(columns={
    'utc_timestamp': 'timestamp',
    'DE_load_actual_entsoe_transparency': 'demand',
    'DE_load_forecast_entsoe_transparency': 'official_forecast',
    'DE_solar_capacity': 'solar_capacity',
    'DE_solar_generation_actual': 'solar_generation',
    'DE_wind_capacity': 'wind_capacity',
    'DE_wind_generation_actual': 'wind_generation'
})

#forward fill makes the nan's into their last not nan value
df1['solar_capacity'] = df1['solar_capacity'].ffill()
df1['wind_capacity'] = df1['wind_capacity'].ffill()


print("\nMissing values:")
print(df1.isna().sum())

print(df1.describe())

df1['renewable_generation'] = df1['solar_generation'] + df1['wind_generation']

df1['net_demand'] = df1['demand'] - df1['renewable_generation']


# capacity factor is the ratio of the electrical energy a power plant actually produces over a given period to the maximum energy it could produce if it ran at full rated power 24/7
df1['solar_cf'] = df1['solar_generation'] / df1['solar_capacity']
df1['wind_cf'] = df1['wind_generation'] / df1['wind_capacity']
df1['renewable_cf'] = df1['renewable_generation'] / (df1['solar_capacity'] + df1['wind_capacity'])



#feature extraction for ML
local_time = df1['timestamp'].dt.tz_convert('Europe/Berlin')

df1['hour'] = local_time.dt.hour
df1['day_of_week'] = local_time.dt.dayofweek
df1['month'] = local_time.dt.month
df1['is_weekend'] = (df1['day_of_week'] >= 5).astype(int)



#Lag features : allows ML to access historical using 24 hr intervals

#demand
df1['demand_lag_24'] = df1['demand'].shift(24)
df1['demand_lag_48'] = df1['demand'].shift(48)
df1['demand_lag_168'] = df1['demand'].shift(168)

# Solar capacity factor
df1['solar_cf_lag_24'] = df1['solar_cf'].shift(24)
df1['solar_cf_lag_48'] = df1['solar_cf'].shift(48)
df1['solar_cf_lag_168'] = df1['solar_cf'].shift(168)

# Wind capacity factor
df1['wind_cf_lag_24'] = df1['wind_cf'].shift(24)
df1['wind_cf_lag_48'] = df1['wind_cf'].shift(48)
df1['wind_cf_lag_168'] = df1['wind_cf'].shift(168)

df1 = df1.dropna(subset=['demand_lag_168']).reset_index(drop=True)

print(df1.isna().sum())


#ACTUAL ML XGBOOST for electricity / overall electricity forecast
features = [
    'hour', 'day_of_week', 'month', 'is_weekend', 
    'demand_lag_24', 'demand_lag_48', 'demand_lag_168', 
    'solar_cf_lag_24', 'solar_cf_lag_48', 'solar_cf_lag_168', 
    'wind_cf_lag_24', 'wind_cf_lag_48', 'wind_cf_lag_168'
]

X = df1[features]
Y = df1['demand']

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, shuffle=False)

n_estimators = 300
xgb = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42,n_jobs=-1)

start_time_xgb = time.time()
xgb.fit(X_train, y_train)
end_time_xgb = time.time()
xgb_train_time = end_time_xgb - start_time_xgb


start_time_xgb = time.time()
y_pred_xgb = xgb.predict(X_test)
end_time_xgb = time.time()
xgb_pred_time = end_time_xgb - start_time_xgb

mse_xgb = mean_squared_error(y_test, y_pred_xgb)
r2_xgb = r2_score(y_test, y_pred_xgb)

print('XGBoost:  MSE = ' + str(round(mse_xgb, 4)) + ', R^2 = ' + str(round(r2_xgb, 4)))
print('XGBoost:  Training Time = ' + str(round(xgb_train_time, 3)) + ' seconds, Testing time = ' + str(round(xgb_pred_time, 3)) + ' seconds')


rmse_xgb = np.sqrt(mse_xgb)
mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
mape_xgb = mean_absolute_percentage_error(y_test, y_pred_xgb) * 100

print('RMSE:', round(rmse_xgb, 2), 'MW')
print('MAE:', round(mae_xgb, 2), 'MW')
print('MAPE:', round(mape_xgb, 2), '%')



# ML for Solar
Y1 = df1['solar_cf']

X_train, X_test, y_train_solar, y_test_solar = train_test_split(
    X, Y1, test_size=0.2, shuffle=False
)

xgb_solar = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)

xgb_solar.fit(X_train, y_train_solar)
y_pred_solar = np.clip(xgb_solar.predict(X_test), 0, 1)

mse_solar = mean_squared_error(y_test_solar, y_pred_solar)
rmse_solar = np.sqrt(mse_solar)
mae_solar = mean_absolute_error(y_test_solar, y_pred_solar)
r2_solar = r2_score(y_test_solar, y_pred_solar)

print('\nSolar Forecasting:')
print('RMSE:', round(rmse_solar, 4))
print('MAE:', round(mae_solar, 4))
print('R^2:', round(r2_solar, 4))

# ML for Wind
Y2 = df1['wind_cf']

X_train, X_test, y_train_wind, y_test_wind = train_test_split(X, Y2, test_size=0.2, shuffle=False)

xgb_wind = XGBRegressor(n_estimators=300, max_depth=6,learning_rate=0.05, random_state=42, n_jobs=-1)

xgb_wind.fit(X_train, y_train_wind)
y_pred_wind = np.clip(xgb_wind.predict(X_test), 0, 1)

mse_wind = mean_squared_error(y_test_wind, y_pred_wind)
rmse_wind = np.sqrt(mse_wind)
mae_wind = mean_absolute_error(y_test_wind, y_pred_wind)
r2_wind = r2_score(y_test_wind, y_pred_wind)

print('\nWind Forecasting:')
print('RMSE:', round(rmse_wind, 4))
print('MAE:', round(mae_wind, 4))
print('R^2:', round(r2_wind, 4))

#create new df for all predictions
forecast_df = pd.DataFrame()

test_timestamps = df1['timestamp'][X_test.index]

forecast_df['timestamp'] = test_timestamps.iloc[:24].values
forecast_df['predicted_demand'] = y_pred_xgb[:24]
forecast_df['predicted_solar_cf'] = y_pred_solar[:24]
forecast_df['predicted_wind_cf'] = y_pred_wind[:24]

print(forecast_df)

#get the latest known installed generation capacities
solar_capacity = df1['solar_capacity'][X_train.index[-1]]
wind_capacity = df1['wind_capacity'][X_train.index[-1]]

# Convert predicted capacity factors into electricity generation (MW)
forecast_df['predicted_solar'] = forecast_df['predicted_solar_cf'] * solar_capacity
forecast_df['predicted_wind'] = forecast_df['predicted_wind_cf'] * wind_capacity

# Calculate remaining electricity demand after subtracting renewable generation
forecast_df['predicted_net_demand'] = (forecast_df['predicted_demand'] - forecast_df['predicted_solar']- forecast_df['predicted_wind'])

print(forecast_df)

#OPTIMIZATIOOOOON linear programming 
# S; solar
# W; wind
# S + W = total capacity

# Total available renewable capacity (MW)
total_capacity = solar_capacity + wind_capacity

# Predicted renewable capacity factors over 24 hours
solar_cf = forecast_df['predicted_solar_cf'].values
wind_cf = forecast_df['predicted_wind_cf'].values

c = []

#taking - because we want to maximize and lin prog naturally minamizes
c.append(-np.sum(solar_cf))
c.append(-np.sum(wind_cf))


#A has the S, W tuples that have to add up to the B tuples S + W = total capacity

A_tuples = [(1,1)]
B_totalcap = [total_capacity]

#bounds is a simulation of split of wind and solar each between 30-70% of total
bounds = [(0.3 * total_capacity, 0.7 * total_capacity),(0.3 * total_capacity, 0.7 * total_capacity)]

#call linprog finds the best possible values for decision variables
result = linprog(c=c, A_eq=A_tuples, b_eq=B_totalcap, bounds=bounds, method='highs')
print(result)


print('Optimal solar capacity:', round(result.x[0], 2), 'MW')
print('Optimal wind capacity:', round(result.x[1], 2), 'MW')
print('Optimized renewable generation:', round(-result.fun, 2), 'MWh')
forecast_df.to_csv('forecast_results.csv', index=False)

forecast_df['optimized_solar'] = solar_cf * result.x[0]
forecast_df['optimized_wind'] = wind_cf * result.x[1]
forecast_df.to_csv('forecast_results.csv', index=False)