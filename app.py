# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Nifty50 Option Predictor",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for better mobile experience
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #374151;
        margin-top: 1.5rem;
    }
    .stButton > button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        font-weight: bold;
        font-size: 1.1em;
    }
    .prediction-card {
        background-color: #F3F4F6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        margin: 1rem 0;
    }
    .success-card {
        border-left: 5px solid #10B981;
        background-color: #D1FAE5;
    }
    .warning-card {
        border-left: 5px solid #F59E0B;
        background-color: #FEF3C7;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    @media (max-width: 768px) {
        .main-header {
            font-size: 2rem;
        }
        .sub-header {
            font-size: 1.3rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for model persistence
if 'model' not in st.session_state:
    st.session_state.model = None
if 'data_cleaned' not in st.session_state:
    st.session_state.data_cleaned = None

# Title
st.markdown('<h1 class="main-header">📊 Nifty50 Option Predictor</h1>', unsafe_allow_html=True)
st.markdown("Predict Call/Put buying decisions based on market indicators")

# Data loading function
@st.cache_data
def load_data():
    """Load and clean the option data"""
    data_text = """Date ,DAY,OPTION Name,CE-previous,PE- previous,PCR,OPCR,CE – Buy,PE- Buy,CE – Sell,PE – Sell,CE – Profit,PE – Profit
29 / 10 / 2025,Wednesday,25950,155.13,113.32,0.59,0.78,0,96,0,102.72,0,504
31 / 10 / 2025,Friday,25950,93.64,101.6,0.44,0.6,78.2,101.6,83.674,108.712,410.55,533.4
04 / 11 / 2025,Tuesday (EXP),25800,52.111,59.532,0.6,0.66,0,0,0,0,0,0
06 / 11 / 2025,Thursday,25700,88.478,151.618,0.65,0.73,0,122.65,0,131.2355,0,643.9125
07 / 11 / 2025,Friday,25600,68.101,104.304,0.56,0.62,37,0,47,0,750,0
10 / 11 / 2025,Monday,25500,83.599,59.532,0.88,0.89,0,35.95,0,45,0,678.75
11 / 11 / 2025,Tuesday (EXP),25600,53.915,41.287,0.89,0.97,53.95,41.28,63.95,51,750,729
11 / 11 / 2025,Tuesday(NP),25600,157.317,105.78,1.07,0.79,157,0,167,0,750,0
12 / 11 / 2025,Wednesday,25700,163.18,95.038,0.91,1.04,0,66.25,0,77.25,0,825
13 / 11 / 2025,Thursday,25850,146.575,80.483,2.13,1.31,136.7,0,147.55,0,813.750000000002,0
14 / 11 / 2025,Friday,25900,116.85,109.265,1.08,1.06,114.6,0,124.6,0,750,0
17 / 11 / 2025,Monday,25850,123.82,51.66,1.48,0.81,0,51.66,0,0,0,-3874.5
18  / 11 / 2025,Tuesday(NP),25950,191.019,97.211,1.35,1.01,0,95.7,0,0,0,-7177.5
20 / 11 / 2025,Thursday,26000,151.044,89.544,1.07,1.29,0,73.6,0,83.6,0,750
21 / 11 / 2025,Friday,26100,164.328,53.259,2.18,1.51,136,0,146,0,750,0
24 / 11 / 2025,Monday,26050,95.202,75.891,1.35,1,0,51.6,0,61.6,0,750
25 / 11 / 2025,Tuesday (EXP),26000,43.87,72.98,0.8,0.66,39.4,72.98,49.4,82.98,,
25 / 11 / 2025,Tuesday (NP),26050,124.927,154.16,0.76,0.73,143.1,154.1,153.6,164.1,787.5,750
26 / 11 / 2025,Wednesday,26000,87.494,148.707,0.7,0.73,0,117.05,0,0,0,-8778.75
27 / 11 / 2025,Thursday,26150,148.912,78.72,1.94,1.56,0,70.3,0,80.3,0,750
01 / 12 / 2025,Monday,26200,93.357,52.357,1.35,1.13,0,35.15,0,45.15,0,750
02 / 12 / 2025,Tuesday (EXP),26200,43.665,54.284,0.57,0.75,21.9,0,31.9,0,750,0
02 / 12 / 2025,Tuesday (NP),26200,140.876,111.028,0.92,0.91,136.95,0,146.95,0,750,0
03 / 12 / 2025,Wednesday,26100,122.426,102.869,0.72,0.73,111.15,0,90,0,-1586.25,
04 / 12 / 2025,Thursday,26000,111.684,86.92,0.73,0.69,98.85,0,108.85,0,750,0
05 / 12 / 2025,Friday,26000,114.964,57.605,1.09,0.8,0,57.4,0,0,0,-4305
08 / 12 / 2025,Monday,26150,86.55,43.911,1.27,1.23,86,0,96,0,750,0
09 / 12 / 2025,Tuesday (EXP),26000,30.422,77.49,0.39,0.48,16.05,,,,-1203.75,0
09 / 12 / 2025,Tuesday (NP),26000,115.251,130.175,0.94,0.68,107.3,0,117.3,0,750,0
10 / 12  / 2025,Wednesday,25900,100.86,117.26,0.68,0.67,0,117.26,0,127.26,0,750
11 / 12 / 2025,Thursday,25850,82.82,132.717,0.36,0.54,82.4,131.7,92.4,142.7,750,825
12 / 12 / 2025,Friday,25900,94.792,70.684,0.95,0.84,0,52,0,62,0,750
15 / 12 / 2025,Monday,26000,92.332,40.426,1.47,1.17,56.9,0,66.9,0,750.000000000001,0
16 / 12 / 2025,Tuesday (EXP),26000,58.302,38.376,1.44,1.23,28,0,0.05,0,-2096.25,0
16 / 12 / 2025,Tuesday (NP),26000,147.518,90.2,1.03,0.97,128.8,0,84.3,0,-3337.5,0
17 / 12 / 2025,Wednesday,25900,108.445,108.24,0.73,0.68,0,108.24,0,118.24,0,750
18 / 12 / 2025,Thursday,25850,102.828,85.936,0.59,0.58,0,85.65,0,95.65,0,750
19 / 12 / 2025,Friday,25850,78.18,89.995,0.59,0.68,78.18,0,0,0,-5863.5,0
22 / 12 / 2025,Monday,25950,77.9,49.446,1.57,1.12,77.9,0,0,0,-5842.5,0
23 / 12 / 2025,Tuesday(EXP),26150,44.97,42.64,1.2,1.64,44.2,33.35,54.2,43.35,750,750
23  / 12 / 2025,Tuesday ,26000,212.05,49.32,1.36,1.13,0,48.8,0,0,0,-3660
24 / 12 / 2025,Wednesday,26100,143.459,55.268,1.65,1.08,143,55.25,154,0,825,-4143.75
26 / 12 / 2025,Friday,26100,100.901,45.715,1.6,0.91,0,0,0,0,0,0
29 / 12 / 2025,Monday,26000,82.697,33.702,1.34,0.66,0,29.25,0,39.25,0,750
30 / 12 / 2025,Tuesday (EXP),25950,42.722,36.777,0.83,0.56,21.95,0,31.95,0,750,0
30 / 12 / 2025,Tuesday,26000,103.648,97.99,0.79,0.69,96.4,0,106.4,0,750,0
31 / 12 / 2025,Wednesday,26000,91.102,89.052,0.7,0.75,0,83.05,0,93.05,0,750
01 / 01 / 2026,Thursday,26100,119.67,56.08,1.92,1.35,0,49.4,0,59.4,0,750
02 / 01 / 2026,Friday,26150,73.759,57.441,0.94,0.89,0,49.35,0,0,0,-3701.25"""
    
    df = pd.read_csv(pd.io.common.StringIO(data_text))
    
    # Clean data function
    def clean_data_manual(df):
        data = df.copy()
        cleaned_data = {}
        
        # Extract and clean each column
        cleaned_data['Date'] = pd.to_datetime(data.iloc[:, 0].str.strip(), format='%d / %m / %Y', errors='coerce')
        cleaned_data['Day'] = data.iloc[:, 1].str.strip()
        cleaned_data['Option_Name'] = pd.to_numeric(data.iloc[:, 2], errors='coerce')
        cleaned_data['Strike_Price'] = cleaned_data['Option_Name']
        cleaned_data['CE_previous'] = pd.to_numeric(data.iloc[:, 3], errors='coerce')
        cleaned_data['PE_previous'] = pd.to_numeric(data.iloc[:, 4], errors='coerce')
        cleaned_data['PCR'] = pd.to_numeric(data.iloc[:, 5], errors='coerce')
        cleaned_data['OPCR'] = pd.to_numeric(data.iloc[:, 6], errors='coerce')
        cleaned_data['CE_Buy'] = pd.to_numeric(data.iloc[:, 7], errors='coerce')
        cleaned_data['PE_Buy'] = pd.to_numeric(data.iloc[:, 8], errors='coerce')
        
        cleaned_df = pd.DataFrame(cleaned_data)
        cleaned_df['CE_Buy'] = cleaned_df['CE_Buy'].fillna(0)
        cleaned_df['PE_Buy'] = cleaned_df['PE_Buy'].fillna(0)
        
        cleaned_df['Buy_Decision'] = np.where(cleaned_df['CE_Buy'] > 0, 1,
                                             np.where(cleaned_df['PE_Buy'] > 0, 0, -1))
        cleaned_df['Buy_Price'] = np.where(cleaned_df['CE_Buy'] > 0, cleaned_df['CE_Buy'],
                                          np.where(cleaned_df['PE_Buy'] > 0, cleaned_df['PE_Buy'], 0))
        
        return cleaned_df
    
    return clean_data_manual(df)

# Model class
class SimpleOptionPredictor:
    def __init__(self):
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
        self.regressor = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5)
        self.scaler = StandardScaler()
        self.feature_cols = ['CE_previous', 'PE_previous', 'PCR', 'OPCR', 'Strike_Price']
    
    def prepare_features(self, data):
        X = pd.DataFrame()
        for col in self.feature_cols:
            if col in data.columns:
                X[col] = data[col]
            else:
                X[col] = 0
        
        if 'Date' in data.columns:
            X['Day_of_Week'] = data['Date'].dt.dayofweek
            X['Month'] = data['Date'].dt.month
        
        X['CE_PE_Ratio'] = X['CE_previous'] / (X['PE_previous'] + 1e-10)
        X['PCR_OPCR_Ratio'] = X['PCR'] / (X['OPCR'] + 1e-10)
        X['PCR_OPCR_Diff'] = X['PCR'] - X['OPCR']
        
        return X
    
    def train(self, data):
        X = self.prepare_features(data)
        mask = data['Buy_Decision'] != -1
        X_buy = X[mask]
        y_class = data.loc[mask, 'Buy_Decision']
        y_reg = data.loc[mask, 'Buy_Price']
        
        if len(X_buy) < 5:
            return self
        
        X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
            X_buy, y_class, y_reg, test_size=0.3, random_state=42, stratify=y_class
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train classifier
        self.classifier.fit(X_train_scaled, y_class_train)
        y_class_pred = self.classifier.predict(X_test_scaled)
        
        # Train regressor
        self.regressor.fit(X_train_scaled, y_reg_train)
        
        return self
    
    def predict_single(self, input_dict):
        try:
            input_df = pd.DataFrame([{
                'Date': pd.to_datetime(input_dict['Date']),
                'Option_Name': float(input_dict['Option_Name']),
                'CE_previous': float(input_dict['CE_previous']),
                'PE_previous': float(input_dict['PE_previous']),
                'PCR': float(input_dict['PCR']),
                'OPCR': float(input_dict['OPCR']),
                'Strike_Price': float(input_dict['Option_Name'])
            }])
            
            X = self.prepare_features(input_df)
            X_scaled = self.scaler.transform(X)
            
            decision = self.classifier.predict(X_scaled)[0]
            proba = self.classifier.predict_proba(X_scaled)[0]
            price = max(0, self.regressor.predict(X_scaled)[0])
            
            if decision == 1:
                result = {
                    'action': 'BUY_CALL',
                    'predicted_CE_Buy': round(float(price), 2),
                    'predicted_PE_Buy': 0.0,
                    'confidence': round(float(max(proba)), 3),
                    'call_probability': round(float(proba[1]), 3),
                    'put_probability': round(float(proba[0]), 3)
                }
            else:
                result = {
                    'action': 'BUY_PUT',
                    'predicted_CE_Buy': 0.0,
                    'predicted_PE_Buy': round(float(price), 2),
                    'confidence': round(float(max(proba)), 3),
                    'call_probability': round(float(proba[1]), 3),
                    'put_probability': round(float(proba[0]), 3)
                }
            
            result['feature_analysis'] = {
                'CE_PE_Ratio': round(float(X['CE_PE_Ratio'].iloc[0]), 3),
                'PCR_OPCR_Ratio': round(float(X['PCR_OPCR_Ratio'].iloc[0]), 3),
                'PCR_OPCR_Diff': round(float(X['PCR_OPCR_Diff'].iloc[0]), 3)
            }
            
            return result
        except Exception as e:
            st.error(f"Prediction error: {e}")
            return None

# Initialize app
def initialize_app():
    """Initialize the app by loading data and training model"""
    with st.spinner("Loading data and training model..."):
        data_cleaned = load_data()
        predictor = SimpleOptionPredictor()
        predictor.train(data_cleaned)
        st.session_state.model = predictor
        st.session_state.data_cleaned = data_cleaned
        st.success("✅ Model trained successfully!")

# Sidebar for information
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=100)
    st.header("ℹ️ About")
    st.markdown("""
    This app predicts option buying decisions based on:
    - Previous day's option prices
    - Put-Call Ratio (PCR)
    - Overall PCR (OPCR)
    - Strike price analysis
    
    **Model Details:**
    - Uses Random Forest algorithm
    - Predicts: BUY_CALL or BUY_PUT
    - Estimates optimal buying price
    """)
    
    if st.button("🔄 Retrain Model", use_container_width=True):
        initialize_app()
    
    st.markdown("---")
    st.caption("📱 Mobile optimized")
    st.caption("⚡ Fast predictions")

# Main content area
if st.session_state.model is None:
    initialize_app()

# Create tabs for different sections
tab1, tab2 = st.tabs(["📊 Make Prediction", "📈 Model Info"])

with tab1:
    st.markdown('<h2 class="sub-header">Input Parameters for Prediction</h2>', unsafe_allow_html=True)
    st.markdown("Enter the following market data to get a prediction:")
    
    # Create input form
    with st.form("prediction_form"):
        # Two-column layout for better mobile experience
        col1, col2 = st.columns(2)
        
        with col1:
            # Date input with mobile-friendly date picker
            input_date = st.date_input(
                "📅 Date",
                value=pd.to_datetime("2026-01-05"),
                help="Select the trading date"
            )
            
            # Day selection
            input_day = st.selectbox(
                "📆 Day of Week",
                ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                index=4,
                help="Select the day of the week"
            )
            
            # Option name/strike price
            input_option_name = st.number_input(
                "🎯 Strike Price",
                min_value=25000,
                max_value=27000,
                value=26000,
                step=50,
                help="Option strike price (25000-27000)"
            )
        
        with col2:
            # Previous prices
            input_ce_prev = st.number_input(
                "📈 CE Previous Price",
                min_value=0.0,
                value=100.0,
                step=0.1,
                format="%.2f",
                help="Previous day's Call option price"
            )
            
            input_pe_prev = st.number_input(
                "📉 PE Previous Price",
                min_value=0.0,
                value=80.0,
                step=0.1,
                format="%.2f",
                help="Previous day's Put option price"
            )
            
            # PCR and OPCR with sliders for mobile
            input_pcr = st.slider(
                "⚖️ PCR (Put-Call Ratio)",
                min_value=0.0,
                max_value=3.0,
                value=1.0,
                step=0.01,
                help="Contract-specific Put-Call Ratio"
            )
            
            input_opcr = st.slider(
                "📊 OPCR (Overall PCR)",
                min_value=0.0,
                max_value=3.0,
                value=0.9,
                step=0.01,
                help="Market-wide Put-Call Ratio"
            )
        
        # Submit button
        submitted = st.form_submit_button(
            "🚀 Get Prediction",
            use_container_width=True,
            type="primary"
        )
    
    # Make prediction when form is submitted
    if submitted:
        st.markdown("---")
        with st.spinner("Analyzing market data..."):
            # Prepare input dictionary
            input_data = {
                'Date': str(input_date),
                'Day': input_day,
                'Option_Name': str(input_option_name),
                'CE_previous': input_ce_prev,
                'PE_previous': input_pe_prev,
                'PCR': input_pcr,
                'OPCR': input_opcr
            }
            
            # Get prediction
            prediction = st.session_state.model.predict_single(input_data)
            
            if prediction:
                # Display prediction results
                st.markdown('<h2 class="sub-header">📋 Prediction Results</h2>', unsafe_allow_html=True)
                
                # Determine card style based on action
                card_class = "success-card" if prediction['action'] == 'BUY_CALL' else "warning-card"
                
                st.markdown(f'<div class="prediction-card {card_class}">', unsafe_allow_html=True)
                
                # Display action with emoji
                if prediction['action'] == 'BUY_CALL':
                    st.markdown(f"### 📈 Recommended Action: **BUY CALL OPTION**")
                    st.markdown(f"**Predicted Buying Price:** ₹{prediction['predicted_CE_Buy']:.2f}")
                else:
                    st.markdown(f"### 📉 Recommended Action: **BUY PUT OPTION**")
                    st.markdown(f"**Predicted Buying Price:** ₹{prediction['predicted_PE_Buy']:.2f}")
                
                # Confidence indicator
                confidence_percent = prediction['confidence'] * 100
                if confidence_percent > 70:
                    confidence_text = f"🟢 High Confidence ({confidence_percent:.1f}%)"
                elif confidence_percent > 50:
                    confidence_text = f"🟡 Moderate Confidence ({confidence_percent:.1f}%)"
                else:
                    confidence_text = f"🔴 Low Confidence ({confidence_percent:.1f}%)"
                
                st.markdown(f"**Confidence Level:** {confidence_text}")
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Probability breakdown
                st.markdown("#### 📊 Probability Breakdown")
                prob_col1, prob_col2 = st.columns(2)
                
                with prob_col1:
                    st.metric(
                        "Call Probability",
                        f"{prediction['call_probability']*100:.1f}%",
                        delta=None
                    )
                
                with prob_col2:
                    st.metric(
                        "Put Probability",
                        f"{prediction['put_probability']*100:.1f}%",
                        delta=None
                    )
                
                # Market analysis
                st.markdown("#### 🔍 Market Analysis")
                
                analysis_cols = st.columns(3)
                
                with analysis_cols[0]:
                    ce_pe_ratio = prediction['feature_analysis']['CE_PE_Ratio']
                    if ce_pe_ratio > 1.5:
                        interpretation = "📈 Bullish (Calls favored)"
                    elif ce_pe_ratio < 0.67:
                        interpretation = "📉 Bearish (Puts favored)"
                    else:
                        interpretation = "⚖️ Neutral"
                    st.markdown(f"""
                    <div class="metric-card">
                        <strong>CE/PE Ratio:</strong><br>
                        {ce_pe_ratio:.3f}<br>
                        <small>{interpretation}</small>
                    </div>
                    """, unsafe_allow_html=True)
                
                with analysis_cols[1]:
                    pcr_opcr_ratio = prediction['feature_analysis']['PCR_OPCR_Ratio']
                    if pcr_opcr_ratio > 1.1:
                        interpretation = "📉 Contract bearish"
                    elif pcr_opcr_ratio < 0.9:
                        interpretation = "📈 Contract bullish"
                    else:
                        interpretation = "⚖️ In-line"
                    st.markdown(f"""
                    <div class="metric-card">
                        <strong>PCR/OPCR Ratio:</strong><br>
                        {pcr_opcr_ratio:.3f}<br>
                        <small>{interpretation}</small>
                    </div>
                    """, unsafe_allow_html=True)
                
                with analysis_cols[2]:
                    pcr_opcr_diff = prediction['feature_analysis']['PCR_OPCR_Diff']
                    if pcr_opcr_diff > 0.1:
                        interpretation = "📉 More puts in contract"
                    elif pcr_opcr_diff < -0.1:
                        interpretation = "📈 More calls in contract"
                    else:
                        interpretation = "⚖️ Balanced"
                    st.markdown(f"""
                    <div class="metric-card">
                        <strong>PCR-OPCR Diff:</strong><br>
                        {pcr_opcr_diff:.3f}<br>
                        <small>{interpretation}</small>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Trading suggestion
                st.markdown("#### 💡 Trading Suggestion")
                
                if prediction['action'] == 'BUY_CALL':
                    st.info("""
                    **Consider buying CALL options because:**
                    - CE/PE ratio favors call options
                    - PCR indicates relatively more call buying interest
                    - Market sentiment appears bullish for this contract
                    """)
                else:
                    st.info("""
                    **Consider buying PUT options because:**
                    - CE/PE ratio favors put options
                    - PCR indicates relatively more put buying interest
                    - Market sentiment appears bearish for this contract
                    """)
                
                # Quick interpretation
                st.markdown("##### 🎯 Quick Interpretation")
                if prediction['action'] == 'BUY_CALL':
                    st.success(f"Market expects upward movement. Consider buying CALL options at strike {input_option_name} with target entry around ₹{prediction['predicted_CE_Buy']:.2f}")
                else:
                    st.success(f"Market expects downward movement. Consider buying PUT options at strike {input_option_name} with target entry around ₹{prediction['predicted_PE_Buy']:.2f}")

with tab2:
    st.markdown('<h2 class="sub-header">Model Information</h2>', unsafe_allow_html=True)
    
    if st.session_state.data_cleaned is not None:
        data = st.session_state.data_cleaned
        
        # Statistics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Samples", len(data))
        
        with col2:
            call_buys = (data['Buy_Decision'] == 1).sum()
            st.metric("Call Buy Samples", call_buys)
        
        with col3:
            put_buys = (data['Buy_Decision'] == 0).sum()
            st.metric("Put Buy Samples", put_buys)
        
        # Model features
        st.markdown("#### 🔧 Model Features")
        st.markdown("""
        The model analyzes these key features:
        
        1. **Price Information**
           - CE Previous Price
           - PE Previous Price
           - Strike Price
        
        2. **Sentiment Indicators**
           - PCR (Put-Call Ratio)
           - OPCR (Overall PCR)
           - CE/PE Ratio
           - PCR-OPCR Difference
        
        3. **Derived Features**
           - Day of week patterns
           - Ratio analysis
        """)
        
        # Data preview
        with st.expander("📁 View Sample Data"):
            st.dataframe(data.head(10), use_container_width=True)
        
        # Interpretation guide
        st.markdown("#### 📖 Interpretation Guide")
        st.markdown("""
        **PCR Interpretation:**
        - **PCR < 0.8**: Strong signal for Call buying
        - **PCR > 1.2**: Strong signal for Put buying
        - **PCR 0.8-1.2**: Mixed signals, check other indicators
        
        **CE/PE Ratio:**
        - **Ratio > 1.5**: Favor Calls (Calls relatively expensive)
        - **Ratio < 0.67**: Favor Puts (Puts relatively expensive)
        
        **PCR vs OPCR:**
        - **PCR > OPCR**: This contract has more put interest than market average
        - **PCR < OPCR**: This contract has more call interest than market average
        """)
        
        # Quick tips
        st.markdown("#### 💡 Quick Tips")
        st.markdown("""
        1. For **conservative trades**, wait for confidence > 70%
        2. **PCR extremes** (<0.6 or >1.8) often indicate strong momentum
        3. **Compare** PCR with OPCR for contract-specific insights
        4. **Monitor** CE/PE ratio for relative option pricing
        5. **Start small** and validate predictions with actual market movements
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>📱 Mobile Optimized | ⚡ Streamlit Cloud | 📊 Option Analytics</p>
    <p><small>Predictions are based on historical patterns. Past performance doesn't guarantee future results.</small></p>
</div>
""", unsafe_allow_html=True)

# Requirements file (for deployment)
requirements = """streamlit>=1.28.0
pandas>=1.5.0
scikit-learn>=1.0.0
numpy>=1.21.0
"""

# Create requirements.txt if needed (for local deployment)
import os
if not os.path.exists("requirements.txt"):
    with open("requirements.txt", "w") as f:
        f.write(requirements)