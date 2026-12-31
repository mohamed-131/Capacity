import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title='CAPACITY', layout='wide')

df = pd.read_csv('forecast_results.csv')

st.title('CAPACITY')
st.caption('Intelligent Energy Forecasting & Resource Optimization')
st.info('Historical forecast simulation with hypothetical renewable capacity reallocation.')

c1, c2, c3 = st.columns(3)

c1.metric('Demand Forecast MAPE', '2.70%')
c2.metric('Solar Model R²', '0.9126')
c3.metric('Wind Model R²', '0.2254')

st.subheader('24-Hour Electricity Forecast')
st.plotly_chart(px.line(df, x='timestamp', y=['predicted_demand', 'predicted_solar', 'predicted_wind', 'predicted_net_demand']))

st.subheader('Renewable Capacity Optimization')
st.plotly_chart(px.pie(names=['Solar', 'Wind'], values=[30, 70], hole=0.5))

st.subheader('Original vs Optimized Renewable Generation')

df['original_generation'] = df['predicted_solar'] + df['predicted_wind']
df['optimized_generation'] = df['optimized_solar'] + df['optimized_wind']

st.plotly_chart(px.line(df, x='timestamp', y=['original_generation', 'optimized_generation']))

st.subheader('Forecast Data')
st.dataframe(df)