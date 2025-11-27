# irrigation_app.py
import sys
import warnings

# Check Python version
if sys.version_info >= (3, 14):
    warnings.warn("Python 3.14 has limited package support. Some features may not work.", UserWarning)

import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime
import zipfile
import os
import json

# Try importing torch with error handling
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError as e:
    st.error(f"PyTorch import error: {e}")
    st.error("Please downgrade to Python 3.11 or 3.12")
    TORCH_AVAILABLE = False

# Try importing transformers
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    TRANSFORMERS_AVAILABLE = True
except ImportError as e:
    st.warning(f"Transformers import error: {e}")
    TRANSFORMERS_AVAILABLE = False


# ======================== RL MODEL ARCHITECTURE ========================
if TORCH_AVAILABLE:
    class PPOActorCritic(nn.Module):
        """PPO Actor-Critic network for irrigation control"""
        def __init__(self, state_dim=8, action_dim=1):
            super(PPOActorCritic, self).__init__()
            
            self.actor = nn.Sequential(
                nn.Linear(state_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim),
                nn.Sigmoid()
            )
            
            self.critic = nn.Sequential(
                nn.Linear(state_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1)
            )
        
        def forward(self, state):
            return self.actor(state), self.critic(state)
        
        def get_action(self, state):
            action, _ = self.forward(state)
            return action


# ======================== MISTRAL LLM ADVISOR ========================
class IrrigationAdvisorMistral:
    """LLM-based irrigation advisor using Mistral 7B v0.3"""
    def __init__(self, model_path: str = r"D:\Deep RL\mistral_models\7B-v0.3"):
        if not TRANSFORMERS_AVAILABLE:
            st.warning("Transformers not available. Using fallback advisor only.")
            self.model = None
            return
            
        if not os.path.exists(model_path):
            st.warning(f"Mistral model path not found: {model_path}")
            self.model = None
            return
        
        with st.spinner("Loading Mistral 7B v0.3..."):
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_path,
                    trust_remote_code=True
                )
                
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16 if TORCH_AVAILABLE else torch.float32,
                    device_map="auto",
                    trust_remote_code=True
                )
                
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception as e:
                st.error(f"Error loading Mistral: {e}")
                self.model = None
    
    def explain_decision(self, crop_name: str, irrigation_amount: float,
                        soil_moisture: float, et: float, rainfall: float,
                        temperature: float, humidity: float, day: int,
                        stress_days: int, field_capacity: float, 
                        mad_threshold: float) -> str:
        
        if self.model is None:
            return self._generate_fallback(crop_name, irrigation_amount, 
                                          soil_moisture, mad_threshold)
        
        system_instruction = "You are an expert agricultural advisor specializing in irrigation management. Provide clear, actionable advice to farmers in 2-3 sentences."
        
        user_prompt = f"""I'm a farmer growing {crop_name}. Today is day {day} of my {self._get_growth_stage(day)} growing season.

**Current Field Conditions:**
- Soil moisture: {soil_moisture:.1%} (optimal range: {mad_threshold:.1%} to {field_capacity:.1%})
- Temperature: {temperature:.1f}°C | Humidity: {humidity:.0f}%
- Evapotranspiration (ET): {et:.2f} mm/day
- Rainfall today: {rainfall:.2f} mm
- Consecutive stress days: {stress_days}

**AI Recommendation:** Apply {irrigation_amount:.1f} mm irrigation today.

Please advise:
1. Should I irrigate? (Yes/No and why)
2. What happens if I follow this advice?
3. What happens if I don't irrigate?"""
        
        messages = [{"role": "user", "content": f"{system_instruction}\n\n{user_prompt}"}]
        
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=250,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            if len(response) < 30 or not self._is_valid_response(response):
                return self._generate_fallback(crop_name, irrigation_amount, 
                                               soil_moisture, mad_threshold)
            
            return response
            
        except Exception as e:
            st.warning(f"LLM error: {e}")
            return self._generate_fallback(crop_name, irrigation_amount, 
                                          soil_moisture, mad_threshold)
    
    def _get_growth_stage(self, day: int) -> str:
        if day < 20:
            return "early-stage"
        elif day < 60:
            return "vegetative"
        elif day < 100:
            return "reproductive"
        else:
            return "maturation"
    
    def _is_valid_response(self, response: str) -> bool:
        invalid_phrases = ["i don't have", "i cannot", "i'm not sure",
                          "that's a great", "thank you", "sorry"]
        return not any(phrase in response.lower() for phrase in invalid_phrases)
    
    def _generate_fallback(self, crop_name: str, irrigation_amount: float,
                          soil_moisture: float, mad_threshold: float) -> str:
        if irrigation_amount > 0.5:
            status = "below" if soil_moisture < mad_threshold else "approaching"
            return (
                f"**Yes, irrigate with {irrigation_amount:.1f} mm.** "
                f"Your {crop_name} field's soil moisture ({soil_moisture:.1%}) is {status} "
                f"the critical threshold ({mad_threshold:.1%}). Irrigating now will maintain "
                f"optimal soil water availability, support healthy root uptake, and prevent "
                f"yield-reducing water stress. Without irrigation, crop performance will decline "
                f"within 1-3 days depending on weather conditions."
            )
        else:
            return (
                f"**No irrigation needed today.** Your {crop_name} field has adequate soil "
                f"moisture ({soil_moisture:.1%}), which is within the healthy range above "
                f"the stress threshold ({mad_threshold:.1%}). The current water content "
                f"supports normal crop transpiration and nutrient uptake. Continue monitoring "
                f"daily, especially if hot/dry weather is forecasted."
            )


# ======================== RL MODEL LOADER ========================
@st.cache_resource
def load_crop_specific_rl_model(crop_name: str, base_path: str = r"D:\Deep RL"):
    """Load trained RL model for specific crop"""
    if not TORCH_AVAILABLE:
        st.error("PyTorch not available. Cannot load RL model.")
        return None
        
    try:
        crop_lower = crop_name.lower()
        zip_filename = f"irrigation_ppo_{crop_lower}.zip"
        zip_path = os.path.join(base_path, zip_filename)
        
        if not os.path.exists(zip_path):
            st.error(f"Model not found: {zip_path}")
            return None
        
        extract_dir = f"temp_model_{crop_lower}"
        if os.path.exists(extract_dir):
            import shutil
            shutil.rmtree(extract_dir)
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        
        model_files = []
        for root, dirs, files in os.walk(extract_dir):
            for f in files:
                if f.endswith('.pth') or f.endswith('.pt'):
                    model_files.append(os.path.join(root, f))
        
        if not model_files:
            st.error(f"No model checkpoint found in {zip_filename}")
            return None
        
        model_path = model_files[0]
        checkpoint = torch.load(model_path, map_location='cpu')
        
        model = PPOActorCritic(state_dim=8, action_dim=1)
        
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            elif 'actor_state_dict' in checkpoint:
                model.actor.load_state_dict(checkpoint['actor_state_dict'])
                model.critic.load_state_dict(checkpoint['critic_state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        st.success(f"✓ {crop_name} RL Model loaded!")
        return model
        
    except Exception as e:
        st.error(f"Error loading {crop_name} model: {e}")
        return None


@st.cache_resource
def load_llm_advisor():
    """Load Mistral LLM advisor"""
    return IrrigationAdvisorMistral()


# ======================== IRRIGATION PREDICTOR ========================
def predict_irrigation(model, soil_moisture, temperature, humidity, 
                       rainfall, et, day, field_capacity, mad_threshold):
    """Get irrigation recommendation from RL model"""
    
    state = np.array([
        soil_moisture / field_capacity,
        temperature / 50.0,
        humidity / 100.0,
        rainfall / 20.0,
        et / 10.0,
        day / 120.0,
        field_capacity,
        mad_threshold
    ], dtype=np.float32)
    
    with torch.no_grad():
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        action = model.get_action(state_tensor)
        irrigation_mm = action.item() * 15.0
    
    return irrigation_mm, state


# ======================== STREAMLIT APP ========================
def main():
    st.set_page_config(
        page_title="Smart Irrigation System",
        page_icon="💧",
        layout="wide"
    )
    
    # Python version warning
    if sys.version_info >= (3, 14):
        st.warning(f"⚠️ Running on Python {sys.version_info.major}.{sys.version_info.minor} - Experimental support. Consider using Python 3.11 or 3.12 for stability.")
    
    st.title("🌾 Smart Irrigation Advisory System")
    st.markdown("**AI-Powered Irrigation Management with Deep Reinforcement Learning + Mistral LLM**")
    
    if not TORCH_AVAILABLE:
        st.error("PyTorch not installed properly. Please check installation instructions.")
        st.stop()
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    base_model_path = st.sidebar.text_input(
        "Models Base Path", 
        value=r"D:\Deep RL"
    )
    
    available_crops = ["Corn", "Cotton", "Rice", "Tomato", "Wheat"]
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Available Crop Models:**")
    for crop in available_crops:
        crop_path = os.path.join(base_model_path, f"irrigation_ppo_{crop.lower()}.zip")
        status = "✅" if os.path.exists(crop_path) else "❌"
        st.sidebar.text(f"{status} {crop}")
    
    llm_advisor = load_llm_advisor()
    
    st.sidebar.markdown("---")
    
    # Main Interface
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📊 Field Parameters")
        crop_name = st.selectbox("Crop Type", available_crops)
        day = st.number_input("Day of Growing Season", 1, 120, 35)
        soil_moisture = st.slider("Soil Moisture (%)", 0.0, 1.0, 0.22, 0.01)
        field_capacity = st.slider("Field Capacity (%)", 0.2, 0.5, 0.35, 0.01)
        mad_threshold = st.slider("MAD Threshold (%)", 0.1, 0.4, 0.25, 0.01)
        
    with col2:
        st.subheader("🌡️ Weather Conditions")
        temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 32.0, 0.5)
        humidity = st.slider("Humidity (%)", 0, 100, 45)
        rainfall = st.number_input("Rainfall Today (mm)", 0.0, 50.0, 0.0, 0.5)
        et = st.number_input("Evapotranspiration (mm/day)", 0.0, 15.0, 4.5, 0.1)
        stress_days = st.number_input("Consecutive Stress Days", 0, 10, 2)
    
    st.markdown("---")
    
    if st.button("🚀 Get Irrigation Recommendation", type="primary"):
        with st.spinner(f"Loading {crop_name} model..."):
            rl_model = load_crop_specific_rl_model(crop_name, base_model_path)
        
        if rl_model is None:
            st.error(f"Failed to load {crop_name} model.")
            return
        
        with st.spinner("Analyzing..."):
            irrigation_amount, state = predict_irrigation(
                rl_model, soil_moisture, temperature, humidity,
                rainfall, et, day, field_capacity, mad_threshold
            )
            
            st.success(f"### 💧 Irrigation Recommendation for {crop_name}")
            
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            
            with metric_col1:
                st.metric("Recommended Irrigation", f"{irrigation_amount:.2f} mm")
            
            with metric_col2:
                status = "✅ Adequate" if soil_moisture >= mad_threshold else "⚠️ Low"
                st.metric("Soil Moisture Status", status)
            
            with metric_col3:
                water_stress = "High" if stress_days > 3 else "Moderate" if stress_days > 0 else "None"
                st.metric("Water Stress Level", water_stress)
            
            with metric_col4:
                growth_stage = "Early" if day < 20 else "Vegetative" if day < 60 else "Reproductive" if day < 100 else "Maturation"
                st.metric("Growth Stage", growth_stage)
            
            st.markdown("---")
            
            st.subheader("🤖 Expert Advisory")
            
            advice = llm_advisor.explain_decision(
                crop_name=crop_name,
                irrigation_amount=irrigation_amount,
                soil_moisture=soil_moisture,
                et=et,
                rainfall=rainfall,
                temperature=temperature,
                humidity=humidity,
                day=day,
                stress_days=stress_days,
                field_capacity=field_capacity,
                mad_threshold=mad_threshold
            )
            
            st.info(advice)
            
            col_vis1, col_vis2 = st.columns(2)
            
            with col_vis1:
                st.markdown("**Soil Moisture Analysis**")
                moisture_data = pd.DataFrame({
                    'Status': ['Current', 'MAD Threshold', 'Field Capacity'],
                    'Value': [soil_moisture, mad_threshold, field_capacity]
                })
                st.bar_chart(moisture_data.set_index('Status'))
            
            with col_vis2:
                st.markdown("**Water Balance**")
                balance_data = pd.DataFrame({
                    'Component': ['Recommended Irrigation', 'ET Loss', 'Rainfall'],
                    'Amount (mm)': [irrigation_amount, et, rainfall]
                })
                st.bar_chart(balance_data.set_index('Component'))
            
            with st.expander("📈 Technical Details"):
                st.write(f"**Python Version:** {sys.version}")
                st.write(f"**Model:** irrigation_ppo_{crop_name.lower()}.zip")
                state_df = pd.DataFrame({
                    'Parameter': ['Soil Moisture', 'Temperature', 'Humidity', 'Rainfall', 'ET', 'Day', 'Field Capacity', 'MAD Threshold'],
                    'Raw Value': [soil_moisture, temperature, humidity, rainfall, et, day, field_capacity, mad_threshold],
                    'Normalized': state
                })
                st.dataframe(state_df, use_container_width=True)
    
    st.markdown("---")
    st.caption("🌱 Smart Irrigation System | Powered by Deep RL (PPO) + Mistral 7B | 2025")


if __name__ == "__main__":
    main()
