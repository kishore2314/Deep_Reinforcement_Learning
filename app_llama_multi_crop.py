import streamlit as st
import numpy as np
from stable_baselines3 import PPO
import requests
import os

# Import our custom modules
from irrigation_advisor_llama import IrrigationAdvisorLlama

# ============================================================
# CROP PARAMETERS
# ============================================================

CROP_PARAMS = {
    "Wheat": {"field_capacity": 0.35, "wilting_point": 0.15, "mad_threshold": 0.50, 
              "root_depth": 800.0, "crop_coefficient": 1.1},
    "Rice": {"field_capacity": 0.45, "wilting_point": 0.20, "mad_threshold": 0.30,
             "root_depth": 400.0, "crop_coefficient": 1.2},
    "Corn": {"field_capacity": 0.38, "wilting_point": 0.17, "mad_threshold": 0.45,
             "root_depth": 700.0, "crop_coefficient": 1.15},
    "Cotton": {"field_capacity": 0.32, "wilting_point": 0.14, "mad_threshold": 0.60,
               "root_depth": 900.0, "crop_coefficient": 0.95},
    "Tomato": {"field_capacity": 0.40, "wilting_point": 0.18, "mad_threshold": 0.40,
               "root_depth": 600.0, "crop_coefficient": 1.05}
}

# ============================================================
# ENVIRONMENT CLASS
# ============================================================

class IrrigationEnvInference:
    def __init__(self, crop_name: str):
        params = CROP_PARAMS[crop_name]
        self.crop_name = crop_name
        self.field_capacity = params["field_capacity"]
        self.wilting_point = params["wilting_point"]
        self.mad_threshold = params["mad_threshold"]
        self.mad = self.wilting_point + (self.mad_threshold * (self.field_capacity - self.wilting_point))
        self.root_depth = params["root_depth"]
        self.crop_coefficient = params["crop_coefficient"]
        self.episode_length = 120
        self.current_step = 0
        self.soil_moisture = self.field_capacity
        self.cumulative_stress_days = 0
        self.daily_et = np.zeros(120)
        self.daily_rainfall = np.zeros(120)
    
    def set_farmer_input(self, soil_moisture: float, day: int, et: float, 
                        rainfall: float, stress_days: int):
        self.soil_moisture = soil_moisture
        self.current_step = min(day, self.episode_length - 1)
        self.cumulative_stress_days = stress_days
        self.daily_et = np.full(self.episode_length, et * self.crop_coefficient, dtype=np.float32)
        self.daily_rainfall = np.full(self.episode_length, rainfall, dtype=np.float32)
        return self._get_obs()
    
    def _get_obs(self):
        day_normalized = self.current_step / self.episode_length
        et_today = self.daily_et[self.current_step]
        rain_today = self.daily_rainfall[self.current_step]
        et_forecast = self.daily_et[min(self.current_step + 1, self.episode_length - 1)]
        rain_forecast = self.daily_rainfall[min(self.current_step + 1, self.episode_length - 1)]
        return np.array([self.soil_moisture, day_normalized, et_today, rain_today,
                        et_forecast, rain_forecast, float(self.cumulative_stress_days)], 
                       dtype=np.float32)
    
    def get_recommendation(self, action):
        irrigation_amount = float(np.clip(action[0], 0.0, 40.0))
        soil_moisture = self.soil_moisture
        et_today = self.daily_et[self.current_step]
        rain_today = self.daily_rainfall[self.current_step]
        water_input = irrigation_amount + rain_today
        expected_moisture = min(soil_moisture + (water_input - et_today) / self.root_depth, 
                               self.field_capacity)
        
        if soil_moisture < self.mad:
            irrigate, priority, status = True, "HIGH", "Water stress - irrigation critical"
        elif soil_moisture < self.field_capacity * 0.8:
            irrigate, priority, status = irrigation_amount > 5.0, "MEDIUM", "Below optimal"
        elif soil_moisture >= self.field_capacity:
            irrigate, priority, status = False, "LOW", "At field capacity"
        else:
            irrigate, priority, status = False, "LOW", "Sufficient moisture"
        
        daily_depletion = (et_today - rain_today) / self.root_depth
        days_until_stress = (
            int((soil_moisture - self.mad) / daily_depletion) 
            if daily_depletion > 0 and soil_moisture > self.mad 
            else (0 if soil_moisture <= self.mad else 999)
        )
        
        return {
            "irrigate": irrigate, "amount": round(irrigation_amount, 1),
            "current_soil_moisture": round(soil_moisture, 3),
            "new_moisture": round(expected_moisture, 3),
            "status": status, "priority": priority,
            "days_to_stress": days_until_stress, "crop": self.crop_name
        }

# ============================================================
# WEATHER API
# ============================================================

class WeatherAPI:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.endpoint = "https://api.openweathermap.org/data/2.5/weather"
    
    def get_current_weather(self, city: str):
        try:
            response = requests.get(
                self.endpoint,
                params={'q': city, 'appid': self.api_key, 'units': 'metric'},
                timeout=10
            )
            data = response.json()
            if response.status_code != 200:
                return None
            return {
                "temperature": data["main"]["temp"],
                "humidity": data["main"]["humidity"],
                "rainfall": data.get("rain", {}).get("1h", 0.0),
                "description": data["weather"][0]["description"],
                "et": max(0.0, 0.0023 * (data["main"]["temp"] + 17.8) * 2.5)
            }
        except Exception as e:
            st.error(f"Weather API error: {e}")
            return None

# ============================================================
# CONFIGURATION
# ============================================================

WEATHER_API_KEY = "5b64ec936404a6eeee7d61e9a0336c55"  # Replace!
MODEL_DIR = "models"  # Path to downloaded PPO models
LLAMA_MODEL_PATH = None  # Set to local path if downloaded, else None

# ============================================================
# CACHING FUNCTIONS
# ============================================================

@st.cache_resource
def load_ppo_models():
    """Load all crop-specific PPO models"""
    models = {}
    for crop in CROP_PARAMS.keys():
        try:
            env = IrrigationEnvInference(crop_name=crop)
            model = PPO.load(f"{MODEL_DIR}/irrigation_ppo_{crop.lower()}")
            models[crop] = (model, env)
        except Exception as e:
            st.error(f"Failed to load {crop} PPO model: {e}")
    return models

@st.cache_resource
def load_llm():
    """Load Llama 3.1 8B Instruct - BEST instruction-tuned LLM"""
    return IrrigationAdvisorLlama(model_path=LLAMA_MODEL_PATH)

# ============================================================
# MAIN APP
# ============================================================

def main():
    st.set_page_config(
        page_title="AI Irrigation Advisor - Llama 3.1",
        page_icon="🌾",
        layout="wide"
    )
    
    st.title("🌾 Smart Multi-Crop Irrigation Advisor")
    st.caption("Powered by PPO Reinforcement Learning + Meta Llama 3.1 8B Instruct")
    
    # Load models
    try:
        with st.spinner("Loading AI models..."):
            ppo_models = load_ppo_models()
            llm_advisor = load_llm()
        weather_api = WeatherAPI(WEATHER_API_KEY)
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        st.info("Make sure you have:\n1. PPO models in 'models/' folder\n2. HuggingFace access for Llama 3.1")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        crop_name = st.selectbox(
            "Select Crop",
            list(CROP_PARAMS.keys()),
            help="Choose your crop type"
        )
        location = st.text_input("City/Location", "New Delhi")
        fetch_weather = st.button("🌤️ Fetch Live Weather")
        
        st.markdown("---")
        st.info(
            f"**{crop_name} Profile:**\n\n"
            f"🌱 Root Depth: {CROP_PARAMS[crop_name]['root_depth']:.0f} mm\n\n"
            f"💧 Field Capacity: {CROP_PARAMS[crop_name]['field_capacity']*100:.0f}%\n\n"
            f"📊 Crop Coeff: {CROP_PARAMS[crop_name]['crop_coefficient']}"
        )
    
    if crop_name not in ppo_models:
        st.error(f"PPO model for {crop_name} not found!")
        return
    
    model, env = ppo_models[crop_name]
    
    # Weather fetching
    weather_data = None
    if fetch_weather:
        with st.spinner("Fetching weather..."):
            weather_data = weather_api.get_current_weather(location)
            if weather_data:
                st.sidebar.success(f"✓ {weather_data['description'].title()}")
            else:
                st.sidebar.error("Weather fetch failed")
    
    # Input form
    with st.form(key="irrigation_form"):
        st.subheader("📋 Field Conditions")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            soil_moisture = st.slider("Soil Moisture (%)", 10.0, 50.0, 25.0, 0.5)
            day = st.number_input("Day of Season", 1, 120, 30)
        
        with col2:
            temp = weather_data["temperature"] if weather_data else 28.0
            rain = weather_data["rainfall"] if weather_data else 0.0
            temperature = st.number_input("Temperature (°C)", 10.0, 45.0, temp)
            rainfall = st.number_input("Rainfall (mm)", 0.0, 50.0, rain)
        
        with col3:
            et_val = weather_data["et"] if weather_data else 5.0
            hum = weather_data["humidity"] if weather_data else 50.0
            et = st.number_input("ET (mm/day)", 0.0, 15.0, et_val)
            humidity = st.number_input("Humidity (%)", 0.0, 100.0, float(hum))
            stress_days = st.slider("Previous Stress Days", 0, 20, 0)
        
        submitted = st.form_submit_button("🚀 Get AI Recommendation", 
                                          use_container_width=True)
    
    # Process recommendation
    if submitted:
        try:
            with st.spinner("Analyzing with AI..."):
                # Get PPO recommendation
                sm = soil_moisture / 100
                obs = env.set_farmer_input(sm, int(day), et, rainfall, stress_days)
                action, _ = model.predict(obs, deterministic=True)
                rec = env.get_recommendation(action)
                
                # Get Llama 3.1 explanation
                explanation = llm_advisor.explain_decision(
                    crop_name=crop_name,
                    irrigation_amount=float(action[0]),
                    soil_moisture=sm,
                    et=et,
                    rainfall=rainfall,
                    temperature=temperature,
                    humidity=humidity,
                    day=int(day),
                    stress_days=stress_days,
                    field_capacity=env.field_capacity,
                    mad_threshold=env.mad
                )
            
            st.markdown("---")
            
            # Display recommendation
            st.markdown("### 💡 Irrigation Decision")
            if rec['irrigate']:
                st.success(
                    f"✅ **IRRIGATE:** Apply **{rec['amount']} mm** "
                    f"of water to your {crop_name} field"
                )
            else:
                st.info(f"⛔ **NO IRRIGATION** needed for {crop_name} today")
            
            # Metrics
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Current Moisture", f"{sm*100:.1f}%")
                st.metric("After Irrigation", f"{rec['new_moisture']*100:.1f}%")
            with col_b:
                st.metric("Field Capacity", f"{env.field_capacity*100:.1f}%")
                st.metric("MAD Threshold", f"{env.mad*100:.1f}%")
            with col_c:
                st.metric("Days to Stress", rec['days_to_stress'])
                st.metric("Priority", rec['priority'])
            
            # LLM Explanation
            st.markdown("### 🤖 Expert AI Analysis (Llama 3.1)")
            st.info(explanation)
            
            # Weather details
            if weather_data:
                with st.expander("🌤️ Weather Details"):
                    st.write(f"**Location:** {location}")
                    st.write(f"**Condition:** {weather_data['description'].title()}")
                    st.write(f"**Temperature:** {weather_data['temperature']:.1f}°C")
                    st.write(f"**Humidity:** {weather_data['humidity']}%")
        
        except Exception as e:
            st.error(f"Processing error: {e}")
            st.exception(e)
    
    st.markdown("---")
    st.caption(
        "*Powered by Meta Llama 3.1 8B Instruct (state-of-the-art reasoning) "
        "+ PPO Reinforcement Learning*"
    )

if __name__ == "__main__":
    main()
