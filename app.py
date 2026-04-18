import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
import os
import datetime

# Page Configuration
st.set_page_config(
    page_title="Sales Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .stPlotlyChart {
        background-color: #ffffff;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        padding: 10px;
    }
    h1, h2, h3 { color: #1e3d59; font-family: 'Inter', sans-serif; }
    </style>
    """, unsafe_allow_index=True)

# Data Loading
@st.cache_data
def load_data():
    df = pd.read_csv('sales_data_clean.csv')
    df['Purchase_Date'] = pd.to_datetime(df['Purchase_Date'])
    df['Month'] = df['Purchase_Date'].dt.month
    return df

df = load_data()

# Load Models
@st.cache_resource
def load_models():
    with open('rf_model.pkl', 'rb') as f:
        rf_data = pickle.load(f)
    forecast_df = pd.read_csv('prophet_forecast.csv')
    forecast_df['ds'] = pd.to_datetime(forecast_df['ds'])
    return rf_data, forecast_df

try:
    rf_data, forecast_df = load_models()
    models_loaded = True
except Exception as e:
    st.error(f"Error loading models: {e}. Ensure you ran the logic sync.")
    models_loaded = False

# Sidebar Filters
st.sidebar.title("🔍 Filters")
selected_city = st.sidebar.multiselect("Select City", options=df['City'].unique(), default=df['City'].unique())
selected_category = st.sidebar.multiselect("Select Category", options=df['Product_Category'].unique(), default=df['Product_Category'].unique())

# Filtered Data
filtered_df = df[(df['City'].isin(selected_city)) & (df['Product_Category'].isin(selected_category))]

# Main Header
st.title("📊 Sales Data Analysis Dashboard")
st.markdown("---")

# KPI Section
if not filtered_df.empty:
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("💰 Total Revenue", f"₹{filtered_df['Purchase_Amount'].sum():,.0f}")
    with col2: st.metric("🛒 Avg Purchase", f"₹{filtered_df['Purchase_Amount'].mean():,.0f}")
    with col3: st.metric("👥 Unique Customers", filtered_df['Customer_ID'].nunique())
    
    # SAFE Top Category Calculation
    top_cat_agg = filtered_df.groupby('Product_Category')['Purchase_Amount'].sum()
    top_cat = top_cat_agg.idxmax() if not top_cat_agg.empty else "N/A"
    with col4: st.metric("🏆 Top Category", top_cat)

    st.markdown("### 📈 Revenue Trends & Insights")

    # Charts
    col_a, col_b = st.columns([2, 1])
    with col_a:
        monthly_rev = filtered_df.groupby(filtered_df['Purchase_Date'].dt.to_period('M'))['Purchase_Amount'].sum().reset_index()
        monthly_rev['Purchase_Date'] = monthly_rev['Purchase_Date'].dt.to_timestamp()
        fig_trend = px.line(monthly_rev, x='Purchase_Date', y='Purchase_Amount', title='Monthly Revenue Trend', markers=True)
        st.plotly_chart(fig_trend, use_container_width=True)
    with col_b:
        cat_rev = filtered_df.groupby('Product_Category')['Purchase_Amount'].sum().reset_index()
        fig_pie = px.pie(cat_rev, values='Purchase_Amount', names='Product_Category', title='Revenue by Category')
        st.plotly_chart(fig_pie, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        city_rev = filtered_df.groupby('City')['Purchase_Amount'].sum().sort_values(ascending=False).reset_index()
        fig_city = px.bar(city_rev, x='City', y='Purchase_Amount', title='Revenue by City', color='Purchase_Amount')
        st.plotly_chart(fig_city, use_container_width=True)
    with col_d:
        bins, labels = [0, 18, 25, 35, 45, 100], ['<18', '19-25', '26-35', '36-45', '45+']
        filtered_df['Age_Group'] = pd.cut(filtered_df['Age'], bins=bins, labels=labels)
        age_rev = filtered_df.groupby('Age_Group', observed=False)['Purchase_Amount'].sum().reset_index()
        fig_age = px.bar(age_rev, x='Age_Group', y='Purchase_Amount', title='Revenue by Age Group')
        st.plotly_chart(fig_age, use_container_width=True)
else:
    st.warning("No data matches the selected filters. Please adjust them in the sidebar.")

# ML & Forecasting
st.markdown("---")
st.markdown("## 🔮 Machine Learning & Forecasting")
t1, t2 = st.tabs(["🚀 6-Month Revenue Forecast", "🎯 Purchase Amount Prediction"])

with t1:
    if models_loaded:
        fig_forecast = go.Figure()
        hist_df = forecast_df[forecast_df['y'].notnull()]
        pred_df = forecast_df.tail(7)
        fig_forecast.add_trace(go.Scatter(x=hist_df['ds'], y=hist_df['y'], name='Actual', mode='lines+markers', line=dict(color='#1f77b4')))
        fig_forecast.add_trace(go.Scatter(x=pred_df['ds'], y=pred_df['yhat'], name='Forecast', line=dict(dash='dash', color='#ff7f0e')))
        fig_forecast.update_layout(title="Historical + Forecasted Revenue", xaxis_title="Date", yaxis_title="Revenue (₹)")
        st.plotly_chart(fig_forecast, use_container_width=True)

with t2:
    if models_loaded:
        with st.form("predict_form"):
            cp1, cp2 = st.columns(2)
            with cp1:
                p_age = st.slider("Age", 18, 70, 30)
                p_gender = st.selectbox("Gender", ["Male", "Female"])
            with cp2:
                p_city = st.selectbox("City", df['City'].unique())
                p_cat = st.selectbox("Category", df['Product_Category'].unique())
            if st.form_submit_button("Predict Amount"):
                rf_model, scaler, encs = rf_data['model'], rf_data['scaler'], rf_data['encoders']
                input_df = pd.DataFrame({
                    'Age': [p_age],
                    'Gender_enc': [encs['Gender'].transform([p_gender])[0]],
                    'City_enc': [encs['City'].transform([p_city])[0]],
                    'Product_Category_enc': [encs['Category'].transform([p_cat])[0]],
                    'Month': [datetime.datetime.now().month]
                })
                input_df = input_df[["Gender_enc", "City_enc", "Product_Category_enc", "Age", "Month"]]
                input_df[["Age", "Month"]] = scaler.transform(input_df[["Age", "Month"]])
                prediction = rf_model.predict(input_df)[0]
                st.success(f"💰 Predicted Purchase Amount: **₹{prediction:,.2f}**")

st.markdown("---")
st.markdown("Built with ❤️ by Rajesh Praharaj | Sales Analytics")
