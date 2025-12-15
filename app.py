import streamlit as st
import pandas as pd
import joblib
from datetime import datetime, time
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# --- Asset Definitions ---
PLANE_IMAGE_URL = 'https://fonts.gstatic.com/s/i/short-term/release/materialsymbolsrounded/flight_takeoff/fill/48px.svg'
# Emojis for the three cards (highly reliable across environments)
CALENDAR_EMOJI = "🗓️"
LOCATION_EMOJI = "📍"
PRICE_EMOJI = "💰"

# --- Configuration & Styling for Pastel/Card Aesthetic ---
st.set_page_config(
    page_title="💵 Smart Flight Price Predictor",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for the specific aesthetic look: Soft background, bordered cards, bold result
st.markdown("""
<style>
    /* 1. Main App Background (Soft Beige/Light Orange) */
    .stApp {
        background-color: #f7f0e6; /* Soft, warm beige color */
        color: #333333; /* Dark gray text */
    }
    
    /* 2. Main Title Layout for the Image and Text */
    div.stTitleContainer {
        display: flex;
        align-items: center;
        margin-bottom: 20px;
    }
    
    /* 3. Icon Card Styling (Simplified for Emoji use) */
    .icon-card {
        background-color: #ffffff; /* White card background */
        border: 1px solid #ffcc99; /* Soft orange border */
        border-radius: 8px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        height: 100%; 
    }
    .icon-card .emoji {
        font-size: 3rem; /* Large size for the emoji */
        display: block;
        margin-bottom: 5px;
    }
    .icon-card h4 {
        color: #e67e22; /* Burnt orange title */
        font-size: 1.1rem;
        margin-top: 0;
        margin-bottom: 5px;
    }
    .icon-card p {
        font-size: 0.9rem;
        color: #555;
    }

    /* 4. Result Box Styling */
    .result-box {
        background-color: #ffffff; /* White background for the result box */
        border: 2px solid #ffcc99; /* Soft orange border */
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        margin-top: 30px;
    }
    .prediction-label {
        font-size: 1.2rem;
        color: #555555;
        margin-bottom: 5px;
    }
    .prediction-value {
        font-size: 3rem;
        font-weight: 700;
        color: #e67e22; /* Burnt orange for the main value */
        margin-top: 0;
    }
    .stButton>button {
        background-color: #e67e22; /* Burnt orange button */
        color: white;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #d35400; /* Darker orange on hover */
    }
    .center-button-container {
        display: flex;
        justify-content: center;
        width: 100%;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)


# --- Data Loading and Caching ---

@st.cache_resource
def load_assets():
    """Loads the model and feature columns, handles file not found errors."""
    model = None
    feature_columns = None
    
    try:
        # Load the trained model
        model = joblib.load('flight_price_predictor.pkl')
    except FileNotFoundError:
        st.error("❌ ERROR: 'flight_price_predictor.pkl' not found. Please ensure the model file is in the application directory.")
    except Exception as e:
        st.error(f"❌ ERROR loading model: {e}")
        
    try:
        # Load the columns used during training (CRITICAL for correct feature mapping)
        feature_columns = joblib.load('model_features.pkl')
    except FileNotFoundError:
        st.error("❌ ERROR: 'model_features.pkl' not found. This file is required for correct feature engineering.")
    except Exception as e:
        st.error(f"❌ ERROR loading features: {e}")
        
    return model, feature_columns

model, FEATURE_COLUMNS = load_assets()


# --- The Preprocessing Function ---
def preprocess_input(raw_input_data, feature_columns):
    """
    Transforms raw user input into the feature DataFrame the model expects.
    """
    
    # 1. Create a DataFrame from the single row of input data
    input_df = pd.DataFrame([raw_input_data])
    
    # Rename columns for consistency with typical training data
    input_df.rename(columns={
        'date': 'Journey_Date',
        'source': 'Source',
        'destination': 'Destination',
        'total_stops': 'Total_Stops',
        'airline': 'Airline',
        'info': 'Additional_Info'
    }, inplace=True)
    
    # 2. Extract Date/Time Features
    input_df['Journey_Date'] = pd.to_datetime(input_df['Journey_Date'])
    input_df['Date'] = input_df['Journey_Date'].dt.day.astype(int)
    input_df['Month'] = input_df['Journey_Date'].dt.month.astype(int)
    input_df['Year'] = input_df['Journey_Date'].dt.year.astype(int)
    input_df.drop('Journey_Date', axis=1, inplace=True)
    
    # Departure Time Features
    input_df['dep_time'] = input_df['dep_time'].apply(lambda t: datetime.strptime(str(t), '%H:%M:%S').time() if isinstance(t, str) else t)
    input_df['Departure_hour'] = input_df['dep_time'].apply(lambda t: t.hour).astype(int)
    input_df['Departure_min'] = input_df['dep_time'].apply(lambda t: t.minute).astype(int)
    input_df.drop('dep_time', axis=1, inplace=True)
    
    # Arrival Time Features
    input_df['arr_time'] = input_df['arr_time'].apply(lambda t: datetime.strptime(str(t), '%H:%M:%S').time() if isinstance(t, str) else t)
    input_df['Arrival_hour'] = input_df['arr_time'].apply(lambda t: t.hour).astype(int)
    input_df['Arrival_min'] = input_df['arr_time'].apply(lambda t: t.minute).astype(int)
    input_df.drop('arr_time', axis=1, inplace=True)
    
    # 3. Calculate Duration and Convert Total Stops
    input_df['Duration_in_minutes'] = (input_df['duration_h'] * 60) + input_df['duration_m']
    input_df.drop(['duration_h', 'duration_m'], axis=1, inplace=True)
    
    # Convert Total_Stops categorical string to a numeric value
    total_stops_map = {'non-stop': 0, '1 stop': 1, '2 stops': 2, '3 stops': 3, '4 stops': 4}
    input_df['Total_Stops'] = input_df['Total_Stops'].map(total_stops_map).astype(int)

    # 4. One-Hot Encode Categorical Variables
    df_processed = pd.get_dummies(input_df, columns=['Airline', 'Source', 'Destination', 'Additional_Info'], drop_first=False)
    
    # 5. ALIGN COLUMNS (The Critical Step)
    final_df = df_processed.reindex(columns=feature_columns, fill_value=0)
    extra_cols = set(final_df.columns) - set(feature_columns)
    final_df.drop(columns=list(extra_cols), inplace=True, errors='ignore')
    
    return final_df


# --- Application UI ---

# Main Title with Plane Icon
st.markdown(f'<div class="stTitleContainer"><img src="{PLANE_IMAGE_URL}" width="40"/><h1>Smart Flight Price Predictor</h1></div>', unsafe_allow_html=True)
st.write("Estimate the cost of your flight based on key booking parameters.")

# --- NEW SECTION: Visual Feature Overview (with Icons) ---
st.markdown("---") # Visual separator

icon_col1, icon_col2, icon_col3 = st.columns(3)

# Card 1: Date & Time
with icon_col1:
    st.markdown(
        f"""
        <div class="icon-card">
            <span class="emoji">{CALENDAR_EMOJI}</span>
            <h4>Date & Time</h4>
            <p>Journey date, departure, and arrival times drive seasonal and daily costs.</p>
        </div>
        """, unsafe_allow_html=True
    )

# Card 2: Route & Stops
with icon_col2:
    st.markdown(
        f"""
        <div class="icon-card">
            <span class="emoji">{LOCATION_EMOJI}</span>
            <h4>Route & Stops</h4>
            <p>Source, destination, and the number of stops are the primary cost factors.</p>
        </div>
        """, unsafe_allow_html=True
    )
    
# Card 3: Airline & Info
with icon_col3:
    st.markdown(
        f"""
        <div class="icon-card">
            <span class="emoji">{PRICE_EMOJI}</span>
            <h4>Airline & Info</h4>
            <p>The chosen carrier and special conditions (e.g., no meal) modify the final price.</p>
        </div>
        """, unsafe_allow_html=True
    )

st.markdown("---") # Visual separator before the input widgets start


# 1. Row for Journey Date and Stops
col1, col2 = st.columns(2)
with col1:
    journey_date = st.date_input(
        "Journey Date", 
        datetime.now().date(),
        min_value=datetime.now().date()
    )
with col2:
    total_stops = st.selectbox(
        "Total Stops",
        ('non-stop', '1 stop', '2 stops', '3 stops', '4 stops'),
        index=0
    )
    
# 2. Row for Source and Destination
col3, col4 = st.columns(2)
with col3:
    # Assuming these were your top 5 sources
    source = st.selectbox(
        "Source City",
        ('Delhi', 'Kolkata', 'Banglore', 'Mumbai', 'Chennai') 
    )
with col4:
    # Assuming these were your top 6 destinations
    destination = st.selectbox(
        "Destination City",
        ('Cochin', 'Banglore', 'Delhi', 'New Delhi', 'Hyderabad', 'Kolkata')
    )
    
# 3. Row for Times
st.markdown("---")
st.subheader("Timing Details")
col5, col6, col7 = st.columns(3)
with col5:
    departure_time = st.time_input("Departure Time", time(10, 0)) 
with col6:
    arrival_time = st.time_input("Arrival Time", time(12, 0))
with col7:
    st.write("Flight Duration")
    dur_h, dur_m = st.columns(2)
    with dur_h:
        duration_h = st.number_input("Hours", min_value=0, max_value=50, value=2, key="dur_h")
    with dur_m:
        duration_m = st.number_input("Minutes", min_value=0, max_value=59, value=0, key="dur_m")

# 4. Row for Airline and Additional Info
st.markdown("---")
col8, col9 = st.columns(2)
with col8:
    # Assuming common airlines from your dataset
    airline = st.selectbox(
        "Airline",
        ('Jet Airways', 'IndiGo', 'Air India', 'Multiple carriers', 'SpiceJet', 'Vistara', 
         'GoAir', 'Air Asia', 'Trujet') 
    )
with col9:
    # Assuming common additional info categories
    info = st.selectbox(
        "Additional Information",
        ('No info', 'In-flight meal not included', 'No check-in baggage included', '1 Long layover',
         'Change airports', 'Business class', '1 Short layover', 'Red-eye flight')
    )
    

# --- Prediction Logic ---

# Center the button 
st.markdown('<div class="center-button-container">', unsafe_allow_html=True)

if st.button("Calculate Estimated Price"):
    if model is None or FEATURE_COLUMNS is None:
        st.error("❌ Cannot calculate price: Model or feature files could not be loaded. Check the error messages above.")
    else:
        # 1. Gather all inputs 
        # Convert time objects to string for consistent handling in preprocess_input
        raw_input_data = {
            'date': journey_date, 
            'dep_time': departure_time.strftime('%H:%M:%S'), 
            'arr_time': arrival_time.strftime('%H:%M:%S'),
            'source': source, 
            'destination': destination, 
            'total_stops': total_stops,
            'airline': airline, 
            'duration_h': duration_h, 
            'duration_m': duration_m,
            'info': info
        }

        try:
            # 2. Preprocess the input
            processed_df = preprocess_input(raw_input_data, FEATURE_COLUMNS)
            
            if processed_df.empty or processed_df.shape[1] != len(FEATURE_COLUMNS):
                 st.error(f"Preprocessing failed. Expected {len(FEATURE_COLUMNS)} features but got {processed_df.shape[1]}. Check `model_features.pkl`.")
            else:
                # 3. Make the prediction
                predicted_price = model.predict(processed_df)[0]
                
                # Ensure prediction is positive
                predicted_price = max(100.00, predicted_price)
                
                # 4. Display the result
                st.markdown(
                    f"""
                    <div class="result-box">
                        <p class="prediction-label">Estimated Price for Your Flight:</p>
                        <p class="prediction-value">$ {predicted_price:,.2f}</p> 
                        <p style="font-size: 0.7rem; color: #777;">*Estimated, subject to real-time market changes.</p>
                    </div>
                    """, unsafe_allow_html=True
                )
            
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            st.warning("Please check the format of your inputs and ensure the model files are correct.")

st.markdown('</div>', unsafe_allow_html=True)