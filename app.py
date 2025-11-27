"""
Smart Irrigation Advisor - Streamlit Version
PPO RL + Llama 3.1 (via HF API) + Weather API
"""

import streamlit as st
import numpy as np
from stable_baselines3 import PPO
import requests
import os
from datetime import datetime

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Smart Irrigation Advisor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_DIR = r"D:\Deep RL\models"  # Update to your PPO models directory
WEATHER_API_KEY = "YOUR_OPENWEATHERMAP_API_KEY"  # Get from openweathermap.org
HF_TOKEN = "YOUR_HUGGINGFACE_TOKEN"  # Get from huggingface.co/settings/tokens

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
            irrigate, priority, status = True, "HIGH", "⚠️ Water stress detected"
        elif soil_moisture < self.field_capacity * 0.8:
            irrigate, priority, status = irrigation_amount > 5.0, "MEDIUM", "Below optimal"
        else:
            irrigate, priority, status = False, "LOW", "✅ Sufficient moisture"
        
        daily_depletion = (et_today - rain_today) / self.root_depth
        days_until_stress = (
            int((soil_moisture - self.mad) / daily_depletion) 
            if daily_depletion > 0 and soil_moisture > self.mad 
            else (0 if soil_moisture <= self.mad else 999)
        )
        
        return {
            "irrigate": irrigate,
            "amount": round(irrigation_amount, 1),
            "current_soil_moisture": round(soil_moisture, 3),
            "new_moisture": round(expected_moisture, 3),
            "status": status,
            "priority": priority,
            "days_to_stress": days_until_stress
        }

# ============================================================
# WEATHER API
# ============================================================

class WeatherAPI:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.endpoint = "https://api.openweathermap.org/data/2.5/weather"
    
    def get_weather(self, city: str):
        try:
            response = requests.get(
                self.endpoint,
                params={'q': city, 'appid': self.api_key, 'units': 'metric'},
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                temp = data["main"]["temp"]
                et = max(0.0, 0.0023 * (temp + 17.8) * 2.5)
                
                return {
                    "temperature": temp,
                    "humidity": data["main"]["humidity"],
                    "rainfall": data.get("rain", {}).get("1h", 0.0),
                    "description": data["weather"][0]["description"],
                    "et": et,
                    "success": True
                }
            else:
                return {"success": False, "error": f"Status {response.status_code}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

# ============================================================
# LLAMA API (HUGGING FACE INFERENCE)
# ============================================================

class LlamaAdvisorAPI:
    """Uses Llama 3.1 via HF Inference API - No download needed"""
    def __init__(self, hf_token: str):
        self.api_url = "https://api-inference.huggingface.co/models/meta-llama/Llama-3.1-8B-Instruct"
        self.headers = {"Authorization": f"Bearer {hf_token}"}
    
    def _query(self, prompt: str, max_new_tokens: int = 250):
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_new_tokens,
                "temperature": 0.7,
                "top_p": 0.9,
                "repetition_penalty": 1.1,
                "return_full_text": False
            }
        }
        
        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get("generated_text", "").strip()
                return ""
            elif response.status_code == 503:
                import time
                time.sleep(5)
                return self._query(prompt, max_new_tokens)
            else:
                return ""
        except:
            return ""
    
    def explain_decision(self, crop_name, irrigation_amount, soil_moisture, et, 
                        rainfall, temperature, humidity, day, stress_days, 
                        field_capacity, mad_threshold):
        
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are an expert agricultural advisor. Give clear, practical irrigation advice in 3-4 sentences.<|eot_id|><|start_header_id|>user<|end_header_id|>

I'm growing {crop_name}, day {day} of season.

Field: Soil moisture {soil_moisture:.1%} (optimal: {mad_threshold:.1%}-{field_capacity:.1%}), {stress_days} stress days
Weather: {temperature:.1f}°C, {humidity:.0f}% humidity, {rainfall:.1f}mm rain, {et:.2f}mm/day ET
AI recommends: {irrigation_amount:.1f}mm irrigation

Should I irrigate? Why? What happens if I do/don't?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        
        response = self._query(prompt)
        
        if not response or len(response) < 30:
            if irrigation_amount > 0.5:
                return (f"Yes, irrigate with {irrigation_amount:.1f}mm. Your {crop_name}'s soil moisture "
                       f"({soil_moisture:.1%}) is below optimal ({mad_threshold:.1%}). This prevents water "
                       f"stress and protects yield.")
            else:
                return (f"No irrigation needed. Your {crop_name} has adequate moisture ({soil_moisture:.1%}). "
                       f"Continue monitoring daily.")
        
        return response

# ============================================================
# MODEL LOADING (CACHED)
# ============================================================

@st.cache_resource
def load_ppo_models():
    """Load all PPO models (cached)"""
    models = {}
    for crop in CROP_PARAMS.keys():
        try:
            env = IrrigationEnvInference(crop_name=crop)
            model_path = os.path.join(MODEL_DIR, f"irrigation_ppo_{crop.lower()}")
            model = PPO.load(model_path)
            models[crop] = (model, env)
        except Exception as e:
            st.error(f"Failed to load {crop} model: {e}")
    return models

@st.cache_resource
def load_llm_api():
    """Initialize Llama API (cached)"""
    return LlamaAdvisorAPI(HF_TOKEN)

@st.cache_resource
def load_weather_api():
    """Initialize Weather API (cached)"""
    return WeatherAPI(WEATHER_API_KEY)

# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def get_growth_stage(day: int) -> str:
    if day < 20:
        return "Early/Seedling"
    elif day < 60:
        return "Vegetative"
    elif day < 100:
        return "Reproductive/Flowering"
    else:
        return "Maturation/Harvest"

# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    # Header
    st.title("🌾 Smart Irrigation Advisor")
    st.markdown("**AI-Powered Irrigation Recommendations**")
    st.caption("PPO Reinforcement Learning + Llama 3.1 8B + Live Weather API")
    
    # Load models
    try:
        with st.spinner("🔄 Loading AI models..."):
            ppo_models = load_ppo_models()
            llm_api = load_llm_api()
            weather_api = load_weather_api()
        
        if not ppo_models:
            st.error("❌ No PPO models loaded. Check MODEL_DIR path.")
            st.stop()
        
        st.success("✅ All systems ready!")
    except Exception as e:
        st.error(f"❌ Initialization failed: {e}")
        st.stop()
    
    # Sidebar Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        crop_name = st.selectbox(
            "🌱 Select Crop",
            list(CROP_PARAMS.keys()),
            help="Choose your crop type"
        )
        
        location = st.text_input(
            "📍 Location (City)",
            "New Delhi",
            help="Enter city for weather data"
        )
        
        fetch_weather = st.button("🌤️ Fetch Live Weather", use_container_width=True)
        
        st.markdown("---")
        
        params = CROP_PARAMS[crop_name]
        st.info(
            f"**{crop_name} Profile**\n\n"
            f"🌿 Root: {params['root_depth']:.0f}mm\n\n"
            f"💧 FC: {params['field_capacity']*100:.0f}%\n\n"
            f"⚠️ MAD: {params['mad_threshold']*100:.0f}%\n\n"
            f"📊 Kc: {params['crop_coefficient']}"
        )
    
    # Fetch weather
    weather_data = None
    if fetch_weather:
        with st.spinner(f"Fetching weather for {location}..."):
            weather_data = weather_api.get_weather(location)
            if weather_data["success"]:
                st.sidebar.success(f"✅ {weather_data['description'].title()}")
            else:
                st.sidebar.error(f"❌ {weather_data['error']}")
    
    # Main Input Form
    st.markdown("---")
    st.subheader("📋 Enter Field Information")
    
    with st.form("irrigation_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**🌾 Field Status**")
            soil_moisture = st.slider("Soil Moisture (%)", 10.0, 50.0, 25.0, 0.5)
            days_cultivated = st.number_input("Days Since Planting", 1, 120, 30)
            stress_days = st.slider("Recent Stress Days", 0, 20, 0)
        
        with col2:
            st.markdown("**🌤️ Weather Conditions**")
            temperature = st.number_input(
                "Temperature (°C)",
                value=float(weather_data["temperature"]) if weather_data and weather_data["success"] else 28.0,
                min_value=0.0, max_value=50.0
            )
            rainfall = st.number_input(
                "Rainfall Today (mm)",
                value=float(weather_data["rainfall"]) if weather_data and weather_data["success"] else 0.0,
                min_value=0.0, max_value=100.0
            )
            humidity = st.number_input(
                "Humidity (%)",
                value=float(weather_data["humidity"]) if weather_data and weather_data["success"] else 50.0,
                min_value=0.0, max_value=100.0
            )
        
        with col3:
            st.markdown("**📊 Advanced (Optional)**")
            et = st.number_input(
                "ET (mm/day, 0=auto)",
                value=float(weather_data["et"]) if weather_data and weather_data["success"] else 5.0,
                min_value=0.0, max_value=15.0
            )
            if et == 0:
                et = max(0.0, 0.0023 * (temperature + 17.8) * 2.5)
                st.caption(f"Auto-calculated: {et:.2f} mm/day")
        
        submitted = st.form_submit_button("🚀 Get Recommendation", use_container_width=True)
    
    # Process Recommendation
    if submitted:
        with st.spinner("🤖 Analyzing with AI..."):
            model, env = ppo_models[crop_name]
            
            sm = soil_moisture / 100
            obs = env.set_farmer_input(sm, days_cultivated, et, rainfall, stress_days)
            action, _ = model.predict(obs, deterministic=True)
            irrigation_amount = float(action[0])
            rec = env.get_recommendation(action)
            
            # Get LLM explanation
            explanation = llm_api.explain_decision(
                crop_name, irrigation_amount, sm, et, rainfall,
                temperature, humidity, days_cultivated, stress_days,
                env.field_capacity, env.mad
            )
        
        # Display Results
        st.markdown("---")
        
        # Main Decision
        st.markdown("### 🎯 Irrigation Decision")
        if rec['irrigate']:
            st.success(f"✅ **YES, IRRIGATE YOUR {crop_name.upper()} FIELD**\n\n**Amount:** {rec['amount']} mm")
        else:
            st.info(f"⛔ **NO IRRIGATION NEEDED FOR {crop_name.upper()}**")
        
        # Metrics
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("Current Moisture", f"{sm*100:.1f}%")
        with col_b:
            st.metric("After Irrigation", f"{rec['new_moisture']*100:.1f}%", 
                     delta=f"{(rec['new_moisture']-sm)*100:.1f}%")
        with col_c:
            st.metric("Days to Stress", rec['days_to_stress'] if rec['days_to_stress'] < 999 else "Safe")
        with col_d:
            priority_emoji = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
            st.metric("Priority", f"{priority_emoji.get(rec['priority'], '')} {rec['priority']}")
        
        # Field Status
        st.markdown("### 📊 Field Status")
        status_col1, status_col2 = st.columns(2)
        
        with status_col1:
            st.info(
                f"**Status:** {rec['status']}\n\n"
                f"**Field Capacity:** {env.field_capacity*100:.1f}%\n\n"
                f"**MAD Threshold:** {env.mad*100:.1f}%"
            )
        
        with status_col2:
            if weather_data and weather_data["success"]:
                st.info(
                    f"**Weather:** {weather_data['description'].title()}\n\n"
                    f"**Location:** {location}\n\n"
                    f"**Temp:** {temperature:.1f}°C | **Humidity:** {humidity:.0f}%"
                )
        
        # AI Explanation
        st.markdown("### 🤖 AI Expert Analysis")
        st.markdown(
            f"""<div style='background-color: #f0f8ff; padding: 20px; border-radius: 10px; 
            border-left: 5px solid #2E86AB;'>
            <p style='font-size: 16px; line-height: 1.8; color: #333;'>{explanation}</p>
            </div>""",
            unsafe_allow_html=True
        )
        
        # Additional Insights
        with st.expander("📈 Detailed Analysis"):
            insight_col1, insight_col2 = st.columns(2)
            
            with insight_col1:
                st.markdown("**Water Balance:**")
                water_input = irrigation_amount + rainfall
                water_loss = et * CROP_PARAMS[crop_name]['crop_coefficient']
                net = water_input - water_loss
                st.write(f"- Input: {water_input:.1f} mm")
                st.write(f"  - Irrigation: {irrigation_amount:.1f} mm")
                st.write(f"  - Rainfall: {rainfall:.1f} mm")
                st.write(f"- Loss (ET): {water_loss:.1f} mm")
                st.write(f"- **Net: {net:+.1f} mm**")
            
            with insight_col2:
                st.markdown("**Crop Info:**")
                st.write(f"- Crop: {crop_name}")
                st.write(f"- Days: {days_cultivated}")
                st.write(f"- Stage: {get_growth_stage(days_cultivated)}")
                st.write(f"- Root: {CROP_PARAMS[crop_name]['root_depth']:.0f}mm")
        
        st.caption(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Footer
    st.markdown("---")
    st.caption("*Llama 3.1 8B via Hugging Face Inference API (no download) | OpenWeatherMap | Stable-Baselines3 PPO*")

if __name__ == "__main__":
    main()
