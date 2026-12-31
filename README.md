# CAPACITY – Intelligent Energy Forecasting & Resource Optimization

A machine learning and optimization platform for electricity demand forecasting, renewable energy allocation, and data-driven resource planning.

## Features
- Three XGBoost models for electricity demand, solar, and wind forecasting.
- Data preprocessing and feature engineering using 26,280 hourly German electricity observations.
- Demand forecasting with an R² of 0.939.
- Constrained linear programming for optimal renewable capacity allocation.
- Interactive Streamlit dashboard for forecasting and scenario analysis.

## Tech Stack
Python, Pandas, NumPy, XGBoost, Scikit-learn, SciPy, Streamlit, Plotly.

## Usage
```bash
pip install pandas numpy matplotlib xgboost scikit-learn scipy streamlit plotly
python code.py
streamlit run app.py
```

## Dataset
Open Power System Data (OPSD) – German electricity time-series data.

## Limitations
Capacity optimization represents a simulated 24-hour planning scenario. Wind forecasting accuracy is limited by the absence of weather forecast data.
