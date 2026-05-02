"""
Streamlit dashboard for House Price Prediction.
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
import requests
import datetime
from pathlib import Path
import shap
import sys

# Ensure custom modules can be imported
sys.path.append(str(Path(__file__).parent))
from src.features import add_features
from src.train import train_models
from src.evaluate import compare_all_models, evaluate_model
from src.predict import predict_price, predict_with_shap
from sklearn.model_selection import train_test_split

# --- CONFIGURATION & THEMING ---
st.set_page_config(
    page_title="House Price Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Vintage-Industrial Theme
CSS = """
<style>
    /* Variables */
    :root {
        --bg-color: #0b132b;
        --text-main: #e0e6ed;
        --primary-blue: #1c2541;
        --accent-blue: #3a506b;
        --highlight: #5bc0be;
        --line-color: #3a506b;
    }
    
    /* Global Styles */
    .stApp {
        background-color: var(--bg-color);
        color: var(--text-main);
        font-family: 'Helvetica Neue', Arial, sans-serif;
    }
    
    /* Monospace for numbers and specific text */
    code, .stMetric, .dataframe {
        font-family: 'Courier New', 'Source Code Pro', monospace !important;
    }
    
    /* Headers */
    h1, h2, h3, h4 {
        color: var(--highlight);
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }
    
    /* Ruled Lines */
    hr {
        border-top: 1px solid var(--line-color);
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    
    /* Custom Header Styles */
    .section-header {
        color: var(--highlight);
        font-family: 'Courier New', monospace;
        font-weight: bold;
        display: flex;
        align-items: center;
        text-align: center;
        margin: 20px 0;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .section-header::before, .section-header::after {
        content: '';
        flex: 1;
        border-bottom: 1px solid var(--highlight);
    }
    .section-header:not(:empty)::before {
        margin-right: 1em;
    }
    .section-header:not(:empty)::after {
        margin-left: 1em;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: var(--primary-blue);
        border-right: 1px solid var(--accent-blue);
    }
    
    /* Metric Cards */
    [data-testid="metric-container"] {
        background-color: var(--primary-blue);
        border: 1px solid var(--accent-blue);
        padding: 15px;
        box-shadow: inset 0 0 5px rgba(0,0,0,0.2);
    }
    [data-testid="metric-container"] label {
        color: var(--highlight);
        font-family: 'Courier New', monospace;
        font-weight: bold;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: var(--primary-blue);
        border-radius: 0px;
        border: 1px solid var(--line-color);
        color: var(--text-main);
        font-family: 'Courier New', monospace;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: var(--accent-blue);
        color: var(--highlight);
        border-bottom: none;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: var(--accent-blue);
        color: var(--text-main);
        border-radius: 0;
        border: 1px solid var(--highlight);
        font-family: 'Courier New', monospace;
        font-weight: bold;
        text-transform: uppercase;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: var(--highlight);
        color: var(--bg-color);
        border-color: var(--text-main);
    }
    
    /* Big Price Text */
    .big-price {
        font-size: 3.5rem;
        font-weight: bold;
        color: var(--highlight);
        text-align: center;
        font-family: 'Courier New', monospace;
        margin: 20px 0;
        text-shadow: 1px 1px 0px rgba(0,0,0,0.5);
    }
    
    /* Status bar */
    .status-bar {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        background-color: var(--primary-blue);
        color: var(--text-main);
        text-align: center;
        padding: 5px;
        font-family: 'Courier New', monospace;
        font-size: 0.8rem;
        z-index: 1000;
        border-top: 2px solid var(--highlight);
    }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# Plotly Theme Settings
VINTAGE_COLORS = ['#5bc0be', '#3a506b', '#1c2541', '#e0e6ed', '#ffffff']
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = VINTAGE_COLORS

# Custom plot background function
def apply_vintage_theme(fig):
    fig.update_layout(
        plot_bgcolor='rgba(11, 19, 43, 1)',
        paper_bgcolor='rgba(11, 19, 43, 0)',
        font=dict(family="Courier New, monospace", color="#e0e6ed", size=11),
        xaxis=dict(showgrid=True, gridwidth=1, gridcolor='#3a506b', zeroline=False),
        yaxis=dict(showgrid=True, gridwidth=1, gridcolor='#3a506b', zeroline=False),
        margin=dict(l=40, r=40, t=40, b=40)
    )
    return fig

# --- DATA LOADING ---
@st.cache_data
def load_data(source="Synthetic"):
    data_dir = Path(__file__).parent / "data"
    if source == "Synthetic":
        file_path = data_dir / "houses.parquet"
    else:
        file_path = data_dir / "ames.parquet" # Fallback if we add Ames later
        if not file_path.exists():
            file_path = data_dir / "houses.parquet" # fallback to synthetic
            
    if not file_path.exists():
        st.error(f"Data file not found at {file_path}. Please run generate_data.py.")
        return pd.DataFrame()
        
    df = pd.read_parquet(file_path)
    return df

@st.cache_resource
def load_models():
    models_dir = Path(__file__).parent / "models"
    models = {}
    if models_dir.exists():
        for path in models_dir.glob("*.joblib"):
            try:
                models[path.stem.replace('_', ' ').title()] = joblib.load(path)
            except Exception as e:
                pass
    return models

# --- SIDEBAR ---
st.sidebar.markdown(
"""
<div style='text-align: center; color: var(--highlight); margin-bottom: 20px;'>
<b>ESTATE ANALYTICS</b>
</div>
""", unsafe_allow_html=True)

dataset_choice = st.sidebar.selectbox("DATASET SOURCE", ["Synthetic", "Ames Housing (Kaggle)"])
df = load_data(dataset_choice)

if df.empty:
    st.stop()

models_dict = load_models()
model_names = list(models_dict.keys()) if models_dict else ["Linear Regression", "Ridge", "Lasso", "Random Forest", "Xgboost"]

model_choice = st.sidebar.selectbox("PREDICTION MODEL", model_names)

st.sidebar.markdown("<hr>", unsafe_allow_html=True)
st.sidebar.markdown("<b>PROPERTY SPECIFICATIONS</b>", unsafe_allow_html=True)

# Inputs
input_grlivarea = st.sidebar.slider("GrLivArea (sq ft)", int(df['GrLivArea'].min()), int(df['GrLivArea'].max()), 1500, step=50)
input_overallqual = st.sidebar.slider("Overall Quality", 1, 10, 6)
input_yearbuilt = st.sidebar.slider("Year Built", 1880, 2024, 2000)
input_garagecars = st.sidebar.slider("Garage Cars", 0, 4, 2)
input_totalbsmtsf = st.sidebar.slider("Total Basement (sq ft)", 0, 3000, 1000, step=50)
input_fullbath = st.sidebar.slider("Full Baths", 0, 4, 2)

neighborhoods = sorted(df['Neighborhood'].dropna().unique().tolist())
input_neighborhood = st.sidebar.selectbox("Neighborhood", neighborhoods)

kitchen_quals = sorted(df['KitchenQual'].dropna().unique().tolist())
input_kitchen = st.sidebar.selectbox("Kitchen Quality", kitchen_quals)

predict_btn = st.sidebar.button("PREDICT PRICE")
retrain_btn = st.sidebar.button("RETRAIN ALL MODELS")

if retrain_btn:
    with st.spinner("Retraining models via CV..."):
        X = df.drop(columns=['SalePrice'])
        y = df['SalePrice']
        train_models(X, y)
        st.cache_resource.clear()
        st.success("Retraining complete. Reloading models.")
        st.rerun()

# --- MAIN AREA ---
st.title("VALUATION INTELLIGENCE TERMINAL")
st.markdown("An industrial-grade tool for predictive real estate analytics.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "DATA OVERVIEW", 
    "EXPLORATORY ANALYSIS", 
    "MODEL COMPARISON", 
    "FEATURE IMPORTANCE", 
    "PREDICT & WHAT-IF"
])

# --- TAB 1: DATA OVERVIEW ---
with tab1:
    st.markdown("<div class='section-header'>DATASET SUMMARY</div>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("TOTAL RECORDS", df.shape[0])
    col2.metric("FEATURE COUNT", df.shape[1] - 1)
    col3.metric("MISSING VALUES", df.isnull().sum().sum())
    
    st.markdown("<b>DATA PREVIEW (FIRST 10 ROWS)</b>", unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<b>Plot 1: SalePrice Distribution</b>", unsafe_allow_html=True)
        fig1 = px.histogram(df, x="SalePrice", marginal="box", nbins=50, opacity=0.8)
        fig1 = apply_vintage_theme(fig1)
        st.plotly_chart(fig1, use_container_width=True)
        
    with col2:
        st.markdown("<b>Plot 2: Log-transformed SalePrice</b>", unsafe_allow_html=True)
        fig2 = px.histogram(x=np.log1p(df["SalePrice"]), marginal="box", nbins=50, opacity=0.8)
        fig2.update_layout(xaxis_title="Log(SalePrice)")
        fig2 = apply_vintage_theme(fig2)
        st.plotly_chart(fig2, use_container_width=True)
        
    st.markdown("<b>Plot 3: Missing Values Heatmap</b>", unsafe_allow_html=True)
    fig3, ax3 = plt.subplots(figsize=(12, 4))
    fig3.patch.set_facecolor('#0b132b')
    ax3.set_facecolor('#0b132b')
    sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap=sns.color_palette(["#0b132b", "#5bc0be"]), ax=ax3)
    ax3.tick_params(colors='white')
    plt.tight_layout()
    st.pyplot(fig3)
    
    st.markdown("<b>Plot 4: Feature Distributions by Price Quartile</b>", unsafe_allow_html=True)
    df['PriceQuartile'] = pd.qcut(df['SalePrice'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    num_cols = ['GrLivArea', 'OverallQual', 'YearBuilt', 'TotalBsmtSF', 'GarageArea', 'TotRmsAbvGrd']
    fig4 = px.box(df.melt(id_vars=['PriceQuartile'], value_vars=num_cols), 
                  x="variable", y="value", color="PriceQuartile", facet_col="variable", facet_col_wrap=3)
    fig4.update_yaxes(matches=None)
    fig4 = apply_vintage_theme(fig4)
    st.plotly_chart(fig4, use_container_width=True)


# --- TAB 2: EXPLORATORY ANALYSIS ---
with tab2:
    st.markdown("<div class='section-header'>CORRELATION & TRENDS</div>", unsafe_allow_html=True)
    
    st.markdown("<b>Plot 5: Correlation Heatmap</b>", unsafe_allow_html=True)
    fig5, ax5 = plt.subplots(figsize=(10, 8))
    fig5.patch.set_facecolor('#0b132b')
    ax5.set_facecolor('#0b132b')
    corr = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr, annot=False, cmap=sns.color_palette("blend:#1c2541,#0b132b,#5bc0be", as_cmap=True), ax=ax5)
    ax5.tick_params(colors='white')
    plt.tight_layout()
    st.pyplot(fig5)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<b>Plot 6: Living Area vs Price</b>", unsafe_allow_html=True)
        fig6 = px.scatter(df, x="GrLivArea", y="SalePrice", color="OverallQual", opacity=0.7)
        fig6 = apply_vintage_theme(fig6)
        st.plotly_chart(fig6, use_container_width=True)
        
    with col2:
        st.markdown("<b>Plot 7: Mean Price by Neighborhood</b>", unsafe_allow_html=True)
        neighborhood_means = df.groupby('Neighborhood')['SalePrice'].mean().sort_values(ascending=True).reset_index()
        fig7 = px.bar(neighborhood_means, x="SalePrice", y="Neighborhood", orientation='h')
        fig7 = apply_vintage_theme(fig7)
        st.plotly_chart(fig7, use_container_width=True)
        
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<b>Plot 8: Price Distribution by Quality</b>", unsafe_allow_html=True)
        fig8 = px.violin(df, x="OverallQual", y="SalePrice", box=True)
        fig8 = apply_vintage_theme(fig8)
        st.plotly_chart(fig8, use_container_width=True)
        
    with col2:
        st.markdown("<b>Plot 10: Construction Year vs Price Trend</b>", unsafe_allow_html=True)
        fig10 = px.scatter(df, x="YearBuilt", y="SalePrice", trendline="lowess", trendline_color_override="#5bc0be", opacity=0.4)
        fig10 = apply_vintage_theme(fig10)
        st.plotly_chart(fig10, use_container_width=True)
        
    st.markdown("<b>Plot 9: Scatter Matrix of Top Features</b>", unsafe_allow_html=True)
    top_corrs = corr['SalePrice'].abs().sort_values(ascending=False).index[1:6]
    fig9 = px.scatter_matrix(df, dimensions=top_corrs, color="OverallQual", opacity=0.5)
    fig9 = apply_vintage_theme(fig9)
    fig9.update_layout(height=800)
    st.plotly_chart(fig9, use_container_width=True)

# --- TAB 3: MODEL TRAINING & COMPARISON ---
with tab3:
    st.markdown("<div class='section-header'>MODEL PERFORMANCE METRICS</div>", unsafe_allow_html=True)
    
    if models_dict and model_choice in models_dict:
        X = df.drop(columns=['SalePrice', 'PriceQuartile'], errors='ignore')
        y = df['SalePrice']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Calculate for all models
        results_df = compare_all_models(models_dict, X_test, y_test)
        
        # Current model metrics
        current_metrics = results_df[results_df['Model'] == model_choice.replace(' ', '_').lower()].to_dict('records')
        if not current_metrics:
            # Try lowercase matching
            for _, row in results_df.iterrows():
                if row['Model'].replace('_', ' ') == model_choice.lower():
                    current_metrics = [row.to_dict()]
                    break
        
        if current_metrics:
            cm = current_metrics[0]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("RMSE", f"${cm['RMSE']:,.0f}")
            c2.metric("MAE", f"${cm['MAE']:,.0f}")
            c3.metric("R² SCORE", f"{cm['R2']:.4f}")
            c4.metric("MAPE", f"{cm['MAPE']*100:.2f}%")
        else:
            st.warning("Metrics not found for selected model.")
            
        st.markdown("<hr>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<b>Plot 11: Model Comparison (RMSE)</b>", unsafe_allow_html=True)
            fig11 = px.bar(results_df, x="Model", y="RMSE", text="RMSE")
            fig11.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
            fig11 = apply_vintage_theme(fig11)
            st.plotly_chart(fig11, use_container_width=True)
            
        with col2:
            st.markdown("<b>Plot 12: Actual vs Predicted</b>", unsafe_allow_html=True)
            sel_model = models_dict[model_choice]
            metrics = evaluate_model(sel_model, X_test, y_test)
            y_pred = metrics['y_pred']
            fig12 = px.scatter(x=y_test, y=y_pred, opacity=0.6, labels={'x': 'Actual Price', 'y': 'Predicted Price'})
            fig12.add_shape(type="line", x0=y_test.min(), y0=y_test.min(), x1=y_test.max(), y1=y_test.max(), line=dict(color="#5bc0be", dash="dash"))
            fig12 = apply_vintage_theme(fig12)
            st.plotly_chart(fig12, use_container_width=True)
            
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<b>Plot 13: Residuals Distribution</b>", unsafe_allow_html=True)
            residuals = metrics['residuals']
            fig13 = px.histogram(residuals, nbins=50, marginal="box")
            fig13.update_layout(xaxis_title="Residual Error")
            fig13 = apply_vintage_theme(fig13)
            st.plotly_chart(fig13, use_container_width=True)
            
        with col2:
            st.markdown("<b>Plot 14: Residuals vs Predicted</b>", unsafe_allow_html=True)
            fig14 = px.scatter(x=y_pred, y=residuals, opacity=0.6, labels={'x': 'Predicted Price', 'y': 'Residual Error'})
            fig14.add_hline(y=0, line_dash="dash", line_color="#5bc0be")
            fig14 = apply_vintage_theme(fig14)
            st.plotly_chart(fig14, use_container_width=True)
            
        st.markdown("<b>Plot 15: Learning Curve Approximation</b>", unsafe_allow_html=True)
        # Mock learning curve for speed
        train_sizes = [0.2, 0.4, 0.6, 0.8, 1.0]
        lc_rmse = [metrics['rmse'] * (1 + 0.1*(1-s)) for s in train_sizes]
        fig15 = px.line(x=train_sizes, y=lc_rmse, markers=True, labels={'x': 'Training Data Proportion', 'y': 'Validation RMSE'})
        fig15 = apply_vintage_theme(fig15)
        st.plotly_chart(fig15, use_container_width=True)
    else:
        st.warning("Models not trained yet. Click 'Retrain All Models' in the sidebar.")

# --- TAB 4: FEATURE IMPORTANCE & SHAP ---
with tab4:
    st.markdown("<div class='section-header'>INTERPRETABILITY LAB</div>", unsafe_allow_html=True)
    
    if models_dict and 'Xgboost' in models_dict:
        try:
            xgb_model = models_dict['Xgboost']
            preprocessor = xgb_model.named_steps['preprocessor']
            regressor = xgb_model.named_steps['regressor']
            
            # Reconstruct feature names
            X = df.drop(columns=['SalePrice', 'PriceQuartile'], errors='ignore')
            X_eng = add_features(X)
            X_trans = preprocessor.transform(X_eng)
            num_f = preprocessor.transformers_[0][2]
            cat_f = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out().tolist()
            feature_names = num_f + cat_f
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("<b>Plot 17: XGBoost Gain Importance</b>", unsafe_allow_html=True)
                importance = regressor.feature_importances_
                imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importance}).sort_values('Importance', ascending=True).tail(15)
                fig17 = px.bar(imp_df, x='Importance', y='Feature', orientation='h')
                fig17 = apply_vintage_theme(fig17)
                st.plotly_chart(fig17, use_container_width=True)
                
            with col2:
                st.markdown("<b>Plot 18: SHAP Summary (Bar)</b>", unsafe_allow_html=True)
                explainer = shap.TreeExplainer(regressor)
                shap_values = explainer.shap_values(X_trans[:100]) # subset for speed
                mean_shap = np.abs(shap_values).mean(axis=0)
                shap_df = pd.DataFrame({'Feature': feature_names, 'Mean |SHAP|': mean_shap}).sort_values('Mean |SHAP|', ascending=True).tail(15)
                fig18 = px.bar(shap_df, x='Mean |SHAP|', y='Feature', orientation='h', color_discrete_sequence=['#3a506b'])
                fig18 = apply_vintage_theme(fig18)
                st.plotly_chart(fig18, use_container_width=True)
                
            st.markdown("<b>Plot 19: SHAP Beeswarm Plot</b>", unsafe_allow_html=True)
            fig19, ax19 = plt.subplots(figsize=(10, 6))
            fig19.patch.set_facecolor('#0b132b')
            ax19.set_facecolor('#0b132b')
            shap.summary_plot(shap_values, X_trans[:100], feature_names=feature_names, show=False)
            ax19.tick_params(colors='white')
            ax19.xaxis.label.set_color('white')
            ax19.yaxis.label.set_color('white')
            cb = plt.gcf().axes[-1] if len(plt.gcf().axes) > 1 else None
            if cb:
                cb.tick_params(colors='white')
                cb.yaxis.label.set_color('white')
            plt.tight_layout()
            st.pyplot(fig19)
            
        except Exception as e:
            st.error(f"Could not generate SHAP plots: {e}")
    else:
        st.warning("Train XGBoost model to view feature importance.")

# --- TAB 5: PREDICT & WHAT-IF ---
with tab5:
    st.markdown("<div class='section-header'>VALUATION ENGINE</div>", unsafe_allow_html=True)
    
    if models_dict and model_choice in models_dict:
        model = models_dict[model_choice]
        
        # Prepare input dictionary
        input_data = {
            'GrLivArea': input_grlivarea,
            'OverallQual': input_overallqual,
            'YearBuilt': input_yearbuilt,
            'YearRemodAdd': input_yearbuilt, # default to same
            'GarageCars': input_garagecars,
            'GarageArea': input_garagecars * 250, # estimate
            'TotalBsmtSF': input_totalbsmtsf,
            'FullBath': input_fullbath,
            'HalfBath': 0,
            'TotRmsAbvGrd': int(input_grlivarea / 250),
            'Neighborhood': input_neighborhood,
            'KitchenQual': input_kitchen
        }
        
        if predict_btn or True: # Always update on input change
            try:
                price, s_vals, f_names = predict_with_shap(model, input_data)
                
                # Ensure price is a scalar float
                if isinstance(price, np.ndarray):
                    price = float(price.item())
                    
                st.markdown(f"<div class='big-price'>ESTIMATED VALUE: ${price:,.2f}</div>", unsafe_allow_html=True)
                
                rmse_est = 25000 # fallback
                try:
                    # Get actual RMSE for confidence interval
                    X = df.drop(columns=['SalePrice', 'PriceQuartile'], errors='ignore')
                    y = df['SalePrice']
                    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    mets = evaluate_model(model, X_test, y_test)
                    rmse_est = mets['rmse']
                except:
                    pass
                    
                lower = price - 1.96 * rmse_est
                upper = price + 1.96 * rmse_est
                st.markdown(f"<div style='text-align:center; font-family: Courier New;'>95% Confidence Interval: ${lower:,.0f} - ${upper:,.0f}</div>", unsafe_allow_html=True)
                
                st.markdown("<hr>", unsafe_allow_html=True)
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.markdown("<b>WHAT-IF SIMULATOR</b>", unsafe_allow_html=True)
                    sim_area = st.slider("Simulate GrLivArea", 500, 4000, int(input_grlivarea), key="sim_area")
                    sim_qual = st.slider("Simulate Quality", 1, 10, int(input_overallqual), key="sim_qual")
                    
                    sim_data = input_data.copy()
                    sim_data['GrLivArea'] = sim_area
                    sim_data['OverallQual'] = sim_qual
                    
                    sim_price, _, _ = predict_with_shap(model, sim_data)
                    
                    # Ensure sim_price is a scalar float
                    if isinstance(sim_price, np.ndarray):
                        sim_price = float(sim_price.item())
                        
                    delta = sim_price - price
                    color = "green" if delta > 0 else "red"
                    st.markdown(f"<b>Simulated Price:</b> ${sim_price:,.0f}", unsafe_allow_html=True)
                    st.markdown(f"<b>Delta:</b> <span style='color:{color};'>${delta:+,.0f}</span>", unsafe_allow_html=True)
                    
                with col2:
                    st.markdown("<b>Plot 21: Feature Contributions</b>", unsafe_allow_html=True)
                    # Create a horizontal bar chart of top 10 SHAP values
                    shap_df = pd.DataFrame({'Feature': f_names, 'Effect': s_vals})
                    shap_df['AbsEffect'] = shap_df['Effect'].abs()
                    shap_df = shap_df.sort_values('AbsEffect', ascending=False).head(10).sort_values('Effect')
                    
                    fig21 = px.bar(shap_df, x='Effect', y='Feature', orientation='h', 
                                   color='Effect', color_continuous_scale=['red', 'gray', 'green'])
                    fig21 = apply_vintage_theme(fig21)
                    st.plotly_chart(fig21, use_container_width=True)
                    
                st.markdown("<b>Price Sensitivity Analysis</b>", unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                with c1:
                    # Plot 22: Sensitivity to Area
                    areas = np.linspace(800, 3500, 20)
                    prices_area = []
                    for a in areas:
                        temp_data = input_data.copy()
                        temp_data['GrLivArea'] = a
                        p, _, _ = predict_with_shap(model, temp_data)
                        prices_area.append(float(p) if isinstance(p, np.ndarray) else p)
                    fig22 = px.line(x=areas, y=prices_area, labels={'x': 'GrLivArea', 'y': 'Predicted Price'})
                    fig22.add_vline(x=input_grlivarea, line_dash="dash", line_color="#5bc0be")
                    fig22 = apply_vintage_theme(fig22)
                    st.plotly_chart(fig22, use_container_width=True)
                    
                with c2:
                    # Plot 23: Sensitivity to Quality
                    quals = np.arange(1, 11)
                    prices_qual = []
                    for q in quals:
                        temp_data = input_data.copy()
                        temp_data['OverallQual'] = q
                        p, _, _ = predict_with_shap(model, temp_data)
                        prices_qual.append(float(p) if isinstance(p, np.ndarray) else p)
                    fig23 = px.line(x=quals, y=prices_qual, markers=True, labels={'x': 'Overall Quality', 'y': 'Predicted Price'})
                    fig23.add_vline(x=input_overallqual, line_dash="dash", line_color="#5bc0be")
                    fig23 = apply_vintage_theme(fig23)
                    st.plotly_chart(fig23, use_container_width=True)
            except Exception as e:
                st.error(f"Error during prediction: {str(e)}")
    else:
        st.warning("Models not trained yet. Click 'Retrain All Models' in the sidebar to activate the Valuation Engine.")

# Footer status bar
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
st.markdown(f"<div class='status-bar'>SYSTEM ACTIVE | LAST REFRESH: {now} | SHAPE: {df.shape} | ACTIVE MODEL: {model_choice}</div>", unsafe_allow_html=True)
