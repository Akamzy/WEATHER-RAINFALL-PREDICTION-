"""
Beautiful Weather Prediction App - Streamlit
"""
import streamlit as st
import sys
import os
from datetime import datetime

# Add models directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))

# Lazy import models only when needed - cached for faster loading
@st.cache_resource
def get_models():
    """Cache model classes to avoid reloading"""
    from models import RainPredictionModel, DecisionTreeRainModel
    return RainPredictionModel, DecisionTreeRainModel

# Import pandas only when needed (for feature importance charts)
def get_pandas():
    import pandas as pd
    return pd

# Page configuration
st.set_page_config(
    page_title="Weather Prediction AI",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS - PROFESSIONAL STYLING ====================
st.markdown("""
    <style>
    /* Main Background - Black */
    .stApp {
        background: #000000;
        background-attachment: fixed;
        color: #ffffff;
    }

    /* Main Container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Header Styling */
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        color: #ffffff;
        margin-bottom: 0.5rem;
        line-height: 1.2;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        font-size: 1.2rem;
        color: #ffffff;
        margin-bottom: 2rem;
        font-weight: 500;
    }

    /* Card Styling - Black Background */
    .card {
        background: #000000;
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 8px 32px rgba(255, 255, 255, 0.1);
        border: 2px solid #333333;
        position: relative;
        transition: all 0.3s ease;
    }

    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(255, 255, 255, 0.2);
        border-color: #555555;
    }

    /* Card Text Styling - Black on White */
    .card h1, .card h2, .card h3, .card h4, .card h5, .card h6 {
        font-weight: 600 !important;
        color: #000000 !important;
        margin-bottom: 1rem;
    }

    .card p, .card div, .card span, .card label {
        font-weight: 400 !important;
        color: #000000 !important;
        line-height: 1.6;
    }

    /* Input Labels - White */
    label {
        font-weight: 500 !important;
        color: #ffffff !important;
        font-size: 0.95rem !important;
        margin-bottom: 0.5rem;
    }

    /* Number inputs and selectboxes */
    .stNumberInput label, .stSelectbox label {
        font-weight: 500 !important;
        color: #ffffff !important;
    }

    /* Button Styling */
    .stButton>button {
        width: 100%;
        background: #007bff;
        color: white;
        font-weight: 500;
        font-size: 1rem;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        transition: all 0.2s ease;
        box-shadow: 0 2px 4px rgba(0, 123, 255, 0.2);
    }

    .stButton>button:hover {
        background: #0056b3;
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(0, 123, 255, 0.3);
    }

    /* Success Box */
    .success-box {
        padding: 1rem;
        border-radius: 8px;
        background: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        margin: 1rem 0;
    }

    /* Error Box */
    .error-box {
        padding: 1rem;
        border-radius: 8px;
        background: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        margin: 1rem 0;
    }

    /* Info Box */
    .info-box {
        padding: 1rem;
        border-radius: 8px;
        background: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
        margin: 1rem 0;
    }

    /* Metric Cards - Black Background */
    .metric-card {
        background: #111111;
        border-radius: 8px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(255, 255, 255, 0.1);
        border: 1px solid #333333;
    }

    .metric-card * {
        font-weight: 500 !important;
        color: #ffffff !important;
    }

    /* Tabs Styling - Eye-catching */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 12px;
        padding: 6px;
        border: 2px solid #dee2e6;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }

    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        padding: 12px 20px;
        color: #6c757d;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }

    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(0,123,255,0.1);
        color: #007bff;
        transform: translateY(-1px);
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #007bff 0%, #0056b3 100%);
        color: white;
        box-shadow: 0 4px 15px rgba(0,123,255,0.3);
        font-weight: 700;
    }

    .stTabs [aria-selected="true"]::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(135deg, rgba(255,255,255,0.1) 0%, transparent 100%);
        border-radius: 8px;
    }

    /* Input Fields - Black Background */
    .stNumberInput>div>div>input,
    .stSelectbox>div>div>select {
        border-radius: 6px;
        border: 1px solid #555555;
        background: #222222;
        font-weight: 400 !important;
        font-size: 0.95rem !important;
        color: #ffffff !important;
        padding: 0.5rem;
        transition: border-color 0.2s ease;
    }

    .stNumberInput>div>div>input:focus,
    .stSelectbox>div>div>select:focus {
        border-color: #007bff;
        box-shadow: 0 0 0 2px rgba(0, 123, 255, 0.25);
        outline: none;
    }

    /* Form Labels - White */
    .stForm label {
        font-weight: 500 !important;
        color: #ffffff !important;
    }

    /* Streamlit Text Elements - White */
    .stMarkdown, .stText {
        font-weight: 600 !important;
        color: #ffffff !important;
        line-height: 1.6;
    }

    /* Headers in Cards - White */
    div[data-testid="stMarkdownContainer"] h1,
    div[data-testid="stMarkdownContainer"] h2,
    div[data-testid="stMarkdownContainer"] h3 {
        font-weight: 700 !important;
        color: #ffffff !important;
        margin-bottom: 1rem;
    }

    /* Sidebar - Ultra Eye-catching Design */
    .css-1d391kg {
        background: linear-gradient(180deg, #1a252f 0%, #2c3e50 50%, #34495e 100%);
        border-right: 4px solid #007bff;
        box-shadow: 5px 0 20px rgba(0,123,255,0.3);
        padding: 1.5rem;
        position: relative;
        overflow: hidden;
    }

    .css-1d391kg::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: url('data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><pattern id="grain" width="100" height="100" patternUnits="userSpaceOnUse"><circle cx="25" cy="25" r="1" fill="%23ffffff" opacity="0.03"/><circle cx="75" cy="75" r="1" fill="%23ffffff" opacity="0.03"/><circle cx="50" cy="10" r="0.5" fill="%23ffffff" opacity="0.02"/></pattern></defs><rect width="100" height="100" fill="url(%23grain)"/></svg>');
        pointer-events: none;
    }

    /* Sidebar Text - Pure White - Comprehensive */
    .css-1d391kg,
    .css-1d391kg *,
    .css-1d391kg [data-testid="stMetricLabel"],
    .css-1d391kg [data-testid="stMetricValue"],
    .css-1d391kg .st-emotion-cache-1qg05tj,
    .css-1d391kg .st-emotion-cache-10trblm,
    .css-1d391kg .metric-container,
    .css-1d391kg .metric-label,
    .css-1d391kg .metric-value {
        color: #ffffff !important;
    }

    .css-1d391kg .stMarkdown,
    .css-1d391kg .stText,
    .css-1d391kg h1,
    .css-1d391kg h2,
    .css-1d391kg h3,
    .css-1d391kg h4,
    .css-1d391kg h5,
    .css-1d391kg h6,
    .css-1d391kg p,
    .css-1d391kg div,
    .css-1d391kg span,
    .css-1d391kg label,
    .css-1d391kg [data-testid="stMetricLabel"],
    .css-1d391kg [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 700 !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.8) !important;
        font-size: 1.1rem !important;
        line-height: 1.4 !important;
    }

    /* Sidebar Metrics - Glassmorphism Effect */
    .css-1d391kg .metric-card,
    .css-1d391kg [data-testid="stMetricValue"],
    .css-1d391kg [data-testid="stMetricLabel"] {
        background: rgba(255,255,255,0.15) !important;
        border: 2px solid rgba(255,255,255,0.3) !important;
        border-radius: 15px !important;
        padding: 1.2rem !important;
        backdrop-filter: blur(15px) !important;
        color: #ffffff !important;
        font-weight: 800 !important;
        font-size: 1.2rem !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2) !important;
        transition: all 0.3s ease !important;
    }

    .css-1d391kg [data-testid="stMetricValue"] {
        font-size: 1.8rem !important;
        background: linear-gradient(135deg, #ffffff, #f0f0f0) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
    }

    /* Sidebar Success/Warning Boxes - Enhanced */
    .css-1d391kg .stSuccess,
    .css-1d391kg .stWarning,
    .css-1d391kg .stInfo {
        background: rgba(40,167,69,0.2) !important;
        border: 2px solid rgba(40,167,69,0.4) !important;
        border-radius: 12px !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        padding: 1rem !important;
        box-shadow: 0 2px 10px rgba(40,167,69,0.2) !important;
    }

    .css-1d391kg .stWarning {
        background: rgba(255,193,7,0.2) !important;
        border-color: rgba(255,193,7,0.4) !important;
        box-shadow: 0 2px 10px rgba(255,193,7,0.2) !important;
    }

    /* Sidebar Icons and Emojis - Larger */
    .css-1d391kg .stMarkdown {
        font-size: 1.3rem !important;
    }

    /* Sidebar Date/Time - Special Styling */
    .css-1d391kg .stMarkdown:contains("📅"),
    .css-1d391kg .stMarkdown:contains("🕐") {
        background: rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        padding: 0.5rem !important;
        margin: 0.5rem 0 !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
    }

    /* Prediction Result - Black Background */
    .prediction-result {
        background: #111111;
        border-radius: 20px;
        padding: 2.5rem;
        color: #ffffff;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 10px 40px rgba(255, 255, 255, 0.1);
        border: 3px solid #333333;
        position: relative;
        animation: fadeInUp 0.6s ease-out;
    }

    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    .prediction-result * {
        font-weight: 700 !important;
    }

    .prediction-text {
        font-size: 2.2rem;
        font-weight: 800 !important;
        margin: 1.5rem 0;
        color: #ffffff;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
        animation: textGlow 2s ease-in-out infinite alternate;
    }

    @keyframes textGlow {
        from { filter: brightness(1); }
        to { filter: brightness(1.2); }
    }

    /* Hide Streamlit Default Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Responsive Design */
    @media (max-width: 768px) {
        .main-header {
            font-size: 2.5rem;
        }
        .card {
            padding: 1.5rem;
        }
        .prediction-result {
            padding: 1.5rem;
        }
    }

    /* Professional Typography */
    * {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }
    </style>
""", unsafe_allow_html=True)

# Data paths - cached (must be defined before auto-training)
@st.cache_data
def get_data_paths():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    return (
        os.path.join(BASE_DIR, 'data', 'Weather Training Data.csv'),
        os.path.join(BASE_DIR, 'data', 'Weather Test Data.csv')
    )

TRAIN_DATA_PATH, TEST_DATA_PATH = get_data_paths()

# ==================== INITIALIZE SESSION STATE ====================
if 'rain_logistic_model' not in st.session_state:
    st.session_state.rain_logistic_model = None
    st.session_state.rain_logistic_trained = False
    st.session_state.rain_logistic_results = None
    st.session_state.auto_train_logistic = False  # Flag to prevent re-training

if 'rain_tree_model' not in st.session_state:
    st.session_state.rain_tree_model = None
    st.session_state.rain_tree_trained = False
    st.session_state.rain_tree_results = None
    st.session_state.tree_model_type = 'decision_tree'
    st.session_state.tree_max_depth = 10
    st.session_state.auto_train_tree = False  # Flag to prevent re-training

# Auto-train models on first load
if not st.session_state.auto_train_logistic:
    with st.spinner("🔄 Auto-training Logistic Regression model... This may take 1-3 minutes."):
        try:
            RainPredictionModel, DecisionTreeRainModel = get_models()
            model = RainPredictionModel()
            results = model.train(train_path=TRAIN_DATA_PATH, test_path=TEST_DATA_PATH)
            st.session_state.rain_logistic_model = model
            st.session_state.rain_logistic_trained = True
            st.session_state.rain_logistic_results = results
            st.session_state.auto_train_logistic = True
            st.success("✅ Logistic Regression model auto-trained successfully!")
        except Exception as e:
            st.error(f"❌ Auto-training failed: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
            st.session_state.auto_train_logistic = True  # Prevent retry loop

if not st.session_state.auto_train_tree:
    with st.spinner("🔄 Auto-training Decision Tree model... This may take 1-5 minutes."):
        try:
            RainPredictionModel, DecisionTreeRainModel = get_models()
            model = DecisionTreeRainModel(model_type='decision_tree', max_depth=10)
            results = model.train(train_path=TRAIN_DATA_PATH, test_path=TEST_DATA_PATH)
            st.session_state.rain_tree_model = model
            st.session_state.rain_tree_trained = True
            st.session_state.rain_tree_results = results
            st.session_state.tree_model_type = 'decision_tree'
            st.session_state.tree_max_depth = 10
            st.session_state.auto_train_tree = True
            st.success("✅ Decision Tree model auto-trained successfully!")
        except Exception as e:
            st.error(f"❌ Auto-training failed: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
            st.session_state.auto_train_tree = True  # Prevent retry loop

# ==================== HEADER ====================
st.markdown('<h1 class="main-header">🌦️ Weather Prediction AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Predict tomorrow\'s weather with advanced machine learning models</p>', unsafe_allow_html=True)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("### 📊 Model Status")
    st.markdown("---")
    
    # Logistic Regression Status
    st.markdown("#### 🌧️ Logistic Regression")
    if st.session_state.rain_logistic_trained:
        st.success("✅ Trained & Ready")
        if st.session_state.rain_logistic_results:
            st.metric("Accuracy", f"{st.session_state.rain_logistic_results.get('val_accuracy', 0)*100:.2f}%")
    else:
        st.warning("⏳ Not Trained")
    
    st.markdown("---")
    
    # Decision Tree Status
    st.markdown("#### 🌳 Decision Tree")
    if st.session_state.rain_tree_trained:
        st.success("✅ Trained & Ready")
        if st.session_state.rain_tree_results:
            st.metric("Accuracy", f"{st.session_state.rain_tree_results.get('val_accuracy', 0)*100:.2f}%")
    else:
        st.warning("⏳ Not Trained")
    
    st.markdown("---")
    st.markdown("### 🚀 Quick Guide")
    st.info("""
    1. Select a model tab
    2. Click "Train Model"
    3. Fill in weather data
    4. Get predictions!
    """)
    
    st.markdown("---")
    st.markdown("### 📅 " + datetime.now().strftime("%B %d, %Y"))
    st.markdown(f"### 🕐 {datetime.now().strftime('%I:%M %p')}")

# ==================== MAIN TABS ====================
tab1, tab2 = st.tabs(["🌧️ Logistic Regression", "🌳 Decision Tree / Random Forest"])

# ==================== TAB 1: LOGISTIC REGRESSION ====================
with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    
    # Quick train button at top
    col_train, col_status = st.columns([3, 1])
    with col_train:
        if st.button("🚀 Train Model Now", key="train_logistic_top", use_container_width=True, type="primary"):
            RainPredictionModel, DecisionTreeRainModel = get_models()
            with st.spinner("🔄 Training model... This may take 1-3 minutes."):
                try:
                    model = RainPredictionModel()
                    results = model.train(train_path=TRAIN_DATA_PATH, test_path=TEST_DATA_PATH)
                    st.session_state.rain_logistic_model = model
                    st.session_state.rain_logistic_trained = True
                    st.session_state.rain_logistic_results = results
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
    
    with col_status:
        if st.session_state.rain_logistic_trained:
            st.success("✅ Ready")
        else:
            st.warning("⏳ Not Trained")
    
    st.markdown("---")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📊 Model Status")
        if st.session_state.rain_logistic_trained and st.session_state.rain_logistic_results:
            st.metric("Train Accuracy", f"{st.session_state.rain_logistic_results['train_accuracy']*100:.2f}%")
            st.metric("Validation Accuracy", f"{st.session_state.rain_logistic_results['val_accuracy']*100:.2f}%")
            st.metric("Training Records", f"{st.session_state.rain_logistic_results['train_size']:,}")
        else:
            st.info("Train the model to see metrics")
    
    with col2:
        st.markdown("### 🔮 Make Prediction")
        st.markdown("Enter weather conditions to predict if it will rain tomorrow")
        
        with st.form("rain_logistic_form"):
            col_a, col_b = st.columns(2)
            
            with col_a:
                min_temp = st.number_input("🌡️ Min Temperature (°C)", value=15.0, step=0.1, key="log_min")
                max_temp = st.number_input("🌡️ Max Temperature (°C)", value=25.0, step=0.1, key="log_max")
                rainfall = st.number_input("💧 Rainfall (mm)", min_value=0.0, value=0.0, step=0.1, key="log_rain")
                humidity9am = st.number_input("💨 Humidity 9am (%)", min_value=0, max_value=100, value=70, key="log_h9")
                humidity3pm = st.number_input("💨 Humidity 3pm (%)", min_value=0, max_value=100, value=50, key="log_h3")
                pressure9am = st.number_input("📊 Pressure 9am (hPa)", value=1015.0, step=0.1, key="log_p9")
            
            with col_b:
                pressure3pm = st.number_input("📊 Pressure 3pm (hPa)", value=1013.0, step=0.1, key="log_p3")
                windspeed9am = st.number_input("💨 Wind Speed 9am (km/h)", min_value=0.0, value=20.0, step=0.1, key="log_w9")
                windspeed3pm = st.number_input("💨 Wind Speed 3pm (km/h)", min_value=0.0, value=25.0, step=0.1, key="log_w3")
                raintoday = st.selectbox("🌧️ Rain Today", ["No", "Yes"], key="log_rt")
                winddir9am = st.selectbox("🧭 Wind Direction 9am", 
                    ["N", "NE", "E", "SE", "S", "SW", "W", "NW"], key="log_wd9")
                winddir3pm = st.selectbox("🧭 Wind Direction 3pm", 
                    ["N", "NE", "E", "SE", "S", "SW", "W", "NW"], key="log_wd3")
            
            submitted = st.form_submit_button("🔮 Predict Rain", use_container_width=True)
            
            if submitted:
                if not st.session_state.rain_logistic_trained:
                    st.error("❌ Please train the model first using the top 'Train Model Now' button.")
                else:
                    try:
                        result = st.session_state.rain_logistic_model.predict(
                            MinTemp=min_temp, MaxTemp=max_temp, Rainfall=rainfall,
                            Humidity9am=humidity9am, Humidity3pm=humidity3pm,
                            Pressure9am=pressure9am, Pressure3pm=pressure3pm,
                            WindSpeed9am=windspeed9am, WindSpeed3pm=windspeed3pm,
                            RainToday=raintoday, WindDir9am=winddir9am, WindDir3pm=winddir3pm
                        )

                        # Professional prediction display
                        prediction = result['prediction']
                        prob_rain = result['probability_rain'] * 100
                        prob_no_rain = result['probability_no_rain'] * 100

                        if prediction == 'Yes':
                            text = "Rain Expected Tomorrow"
                            status_color = "#dc3545"
                        else:
                            text = "No Rain Expected Tomorrow"
                            status_color = "#28a745"

                        st.markdown(f"""
                            <div class="prediction-result">
                                <div class="prediction-text" style="color: {status_color};">{text}</div>
                                <div style="margin-top: 1.5rem; display: flex; gap: 1rem;">
                                    <div style="flex: 1; background: #222222; border-radius: 8px; padding: 1rem; border: 1px solid #555555;">
                                        <div style="font-size: 0.9rem; color: #ffffff; margin-bottom: 0.5rem;">No Rain Probability</div>
                                        <div style="font-size: 1.8rem; font-weight: 600; color: #ffffff;">{prob_no_rain:.1f}%</div>
                                    </div>
                                    <div style="flex: 1; background: #222222; border-radius: 8px; padding: 1rem; border: 1px solid #555555;">
                                        <div style="font-size: 0.9rem; color: #ffffff; margin-bottom: 0.5rem;">Rain Probability</div>
                                        <div style="font-size: 1.8rem; font-weight: 600; color: #ffffff;">{prob_rain:.1f}%</div>
                                    </div>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        import traceback
                        st.code(traceback.format_exc())
    
    st.markdown('</div>', unsafe_allow_html=True)

# ==================== TAB 2: DECISION TREE ====================
with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    
    # Quick train button at top
    col_train, col_status = st.columns([3, 1])
    with col_train:
        model_type = st.selectbox("Model Type", ["decision_tree", "random_forest"], 
                                 key="tree_type_select", index=0, label_visibility="collapsed")
        max_depth = st.slider("Max Depth", min_value=1, max_value=20, value=10, 
                            key="tree_depth_slider", label_visibility="collapsed")
        if st.button("🚀 Train Model Now", key="train_tree_top", use_container_width=True, type="primary"):
            RainPredictionModel, DecisionTreeRainModel = get_models()
            with st.spinner("🔄 Training model... This may take 1-5 minutes."):
                try:
                    model = DecisionTreeRainModel(model_type=model_type, max_depth=max_depth)
                    results = model.train(train_path=TRAIN_DATA_PATH, test_path=TEST_DATA_PATH)
                    st.session_state.rain_tree_model = model
                    st.session_state.rain_tree_trained = True
                    st.session_state.rain_tree_results = results
                    st.session_state.tree_model_type = model_type
                    st.session_state.tree_max_depth = max_depth
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
    
    with col_status:
        if st.session_state.rain_tree_trained:
            st.success("✅ Ready")
        else:
            st.warning("⏳ Not Trained")
    
    st.markdown("---")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📊 Model Status")
        st.selectbox("Model Type", ["decision_tree", "random_forest"], 
                     key="tree_type_display", index=0 if st.session_state.tree_model_type == 'decision_tree' else 1,
                     disabled=True)
        st.slider("Max Depth", min_value=1, max_value=20, value=st.session_state.tree_max_depth, 
                 key="tree_depth_display", disabled=True)
        
        if st.session_state.rain_tree_trained and st.session_state.rain_tree_results:
            st.metric("Train Accuracy", f"{st.session_state.rain_tree_results['train_accuracy']*100:.2f}%")
            st.metric("Validation Accuracy", f"{st.session_state.rain_tree_results['val_accuracy']*100:.2f}%")
            st.metric("Training Records", f"{st.session_state.rain_tree_results['train_size']:,}")
            
            # Show feature importance
            if 'feature_importance' in st.session_state.rain_tree_results and st.session_state.rain_tree_results['feature_importance']:
                st.subheader("📊 Top Features")
                pd = get_pandas()
                importance_df = pd.DataFrame(
                    list(st.session_state.rain_tree_results['feature_importance'].items())[:10],
                    columns=['Feature', 'Importance']
                ).sort_values('Importance', ascending=False)
                st.bar_chart(importance_df.set_index('Feature'))
        else:
            st.info("Train the model to see metrics")
    
    with col2:
        st.markdown("### 🔮 Make Prediction")
        st.markdown("Enter weather conditions to predict if it will rain tomorrow")
        
        # Quick train button outside form for easy access
        if not st.session_state.rain_tree_trained:
            if st.button("🚀 Train Model First", key="train_tree_quick", use_container_width=True, type="secondary"):
                RainPredictionModel, DecisionTreeRainModel = get_models()
                with st.spinner("🔄 Training model... This may take 1-5 minutes."):
                    try:
                        model = DecisionTreeRainModel(model_type=model_type, max_depth=max_depth)
                        results = model.train(train_path=TRAIN_DATA_PATH, test_path=TEST_DATA_PATH)
                        st.session_state.rain_tree_model = model
                        st.session_state.rain_tree_trained = True
                        st.session_state.rain_tree_results = results
                        st.session_state.tree_model_type = model_type
                        st.session_state.tree_max_depth = max_depth
                        st.success("✅ Model trained! You can now make predictions.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        import traceback
                        st.code(traceback.format_exc())
        
        with st.form("rain_tree_form"):
            col_a, col_b = st.columns(2)
            
            with col_a:
                min_temp = st.number_input("🌡️ Min Temperature (°C)", value=15.0, step=0.1, key="tree_min")
                max_temp = st.number_input("🌡️ Max Temperature (°C)", value=25.0, step=0.1, key="tree_max")
                rainfall = st.number_input("💧 Rainfall (mm)", min_value=0.0, value=0.0, step=0.1, key="tree_rain")
                humidity9am = st.number_input("💨 Humidity 9am (%)", min_value=0, max_value=100, value=70, key="tree_h9")
                humidity3pm = st.number_input("💨 Humidity 3pm (%)", min_value=0, max_value=100, value=50, key="tree_h3")
                pressure9am = st.number_input("📊 Pressure 9am (hPa)", value=1015.0, step=0.1, key="tree_p9")
            
            with col_b:
                pressure3pm = st.number_input("📊 Pressure 3pm (hPa)", value=1013.0, step=0.1, key="tree_p3")
                windspeed9am = st.number_input("💨 Wind Speed 9am (km/h)", min_value=0.0, value=20.0, step=0.1, key="tree_w9")
                windspeed3pm = st.number_input("💨 Wind Speed 3pm (km/h)", min_value=0.0, value=25.0, step=0.1, key="tree_w3")
                raintoday = st.selectbox("🌧️ Rain Today", ["No", "Yes"], key="tree_rt")
                winddir9am = st.selectbox("🧭 Wind Direction 9am", 
                    ["N", "NE", "E", "SE", "S", "SW", "W", "NW"], key="tree_wd9")
                winddir3pm = st.selectbox("🧭 Wind Direction 3pm", 
                    ["N", "NE", "E", "SE", "S", "SW", "W", "NW"], key="tree_wd3")
            
            submitted = st.form_submit_button("🔮 Predict Rain", use_container_width=True)
            
            if submitted:
                if not st.session_state.rain_tree_trained:
                    st.error("❌ Please train the model first using the top 'Train Model Now' button.")
                else:
                    try:
                        result = st.session_state.rain_tree_model.predict(
                            MinTemp=min_temp, MaxTemp=max_temp, Rainfall=rainfall,
                            Humidity9am=humidity9am, Humidity3pm=humidity3pm,
                            Pressure9am=pressure9am, Pressure3pm=pressure3pm,
                            WindSpeed9am=windspeed9am, WindSpeed3pm=windspeed3pm,
                            RainToday=raintoday, WindDir9am=winddir9am, WindDir3pm=winddir3pm
                        )

                        # Professional prediction display
                        prediction = result['prediction']
                        prob_rain = result['probability_rain'] * 100
                        prob_no_rain = result['probability_no_rain'] * 100

                        if prediction == 'Yes':
                            text = "Rain Expected Tomorrow"
                            status_color = "#dc3545"
                        else:
                            text = "No Rain Expected Tomorrow"
                            status_color = "#28a745"

                        st.markdown(f"""
                            <div class="prediction-result">
                                <div class="prediction-text" style="color: {status_color};">{text}</div>
                                <div style="margin-top: 1.5rem; display: flex; gap: 1rem;">
                                    <div style="flex: 1; background: #f8f9fa; border-radius: 8px; padding: 1rem; border: 1px solid #e9ecef;">
                                        <div style="font-size: 0.9rem; color: #6c757d; margin-bottom: 0.5rem;">No Rain Probability</div>
                                        <div style="font-size: 1.8rem; font-weight: 600; color: #495057;">{prob_no_rain:.1f}%</div>
                                    </div>
                                    <div style="flex: 1; background: #f8f9fa; border-radius: 8px; padding: 1rem; border: 1px solid #e9ecef;">
                                        <div style="font-size: 0.9rem; color: #6c757d; margin-bottom: 0.5rem;">Rain Probability</div>
                                        <div style="font-size: 1.8rem; font-weight: 600; color: #495057;">{prob_rain:.1f}%</div>
                                    </div>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        import traceback
                        st.code(traceback.format_exc())
    
    st.markdown('</div>', unsafe_allow_html=True)

# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #ffffff; padding: 2rem;">
        <p>🌦️ Weather Prediction AI | Powered by Machine Learning</p>
        <p style="font-size: 0.9rem;">Built with Streamlit & scikit-learn</p>
    </div>
""", unsafe_allow_html=True)
