import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import zipfile
import os
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px


# ======================== RL MODEL ARCHITECTURE ========================
class PPOActorCritic(nn.Module):
    """PPO Actor-Critic network for irrigation control"""
    def __init__(self, state_dim=8, action_dim=1):
        super(PPOActorCritic, self).__init__()
        
        # Actor network (policy)
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Sigmoid()  # Output between 0-1
        )
        
        # Critic network (value function)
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
    
    def get_value(self, state):
        _, value = self.forward(state)
        return value


# ======================== MODEL LOADER ========================
@st.cache_resource
def load_crop_model(crop_name: str, base_path: str = r"D:\Deep RL"):
    """Load trained RL model for specific crop"""
    try:
        crop_lower = crop_name.lower()
        zip_filename = f"irrigation_ppo_{crop_lower}.zip"
        zip_path = os.path.join(base_path, zip_filename)
        
        if not os.path.exists(zip_path):
            st.error(f"❌ Model not found: {zip_path}")
            return None
        
        # Extract zip file
        extract_dir = f"temp_model_{crop_lower}"
        if os.path.exists(extract_dir):
            import shutil
            shutil.rmtree(extract_dir)
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        
        # Find model checkpoint
        model_files = []
        for root, dirs, files in os.walk(extract_dir):
            for f in files:
                if f.endswith('.pth') or f.endswith('.pt'):
                    model_files.append(os.path.join(root, f))
        
        if not model_files:
            st.error(f"❌ No checkpoint found in {zip_filename}")
            return None
        
        # Load model
        checkpoint = torch.load(model_files[0], map_location='cpu')
        model = PPOActorCritic(state_dim=8, action_dim=1)
        
        # Handle different checkpoint formats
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
        return model
        
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None


# ======================== INFERENCE FUNCTION ========================
def predict_irrigation(model, soil_moisture, temperature, humidity, 
                      rainfall, et, day, field_capacity, mad_threshold):
    """Get irrigation recommendation from RL model"""
    
    # Normalize state (match your training normalization)
    state = np.array([
        soil_moisture / field_capacity,  # Normalized soil moisture
        temperature / 50.0,              # Normalized temperature (0-50°C)
        humidity / 100.0,                # Normalized humidity (0-100%)
        rainfall / 20.0,                 # Normalized rainfall (0-20mm)
        et / 10.0,                       # Normalized ET (0-10mm/day)
        day / 120.0,                     # Normalized day (0-120 days)
        field_capacity,                  # Field capacity
        mad_threshold                    # MAD threshold
    ], dtype=np.float32)
    
    # Get prediction
    with torch.no_grad():
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        action = model.get_action(state_tensor)
        value = model.get_value(state_tensor)
        
        # Scale action to irrigation amount (0-15mm)
        irrigation_mm = action.item() * 15.0
        state_value = value.item()
    
    return irrigation_mm, state_value, state


# ======================== HELPER FUNCTIONS ========================
def get_growth_stage(day):
    """Determine crop growth stage"""
    if day < 20:
        return "Early Stage (Germination)"
    elif day < 60:
        return "Vegetative Stage"
    elif day < 100:
        return "Reproductive Stage"
    else:
        return "Maturation Stage"


def get_recommendation_status(irrigation_amount):
    """Get recommendation category"""
    if irrigation_amount < 1.0:
        return "No Irrigation", "🟢", "Soil moisture is adequate"
    elif irrigation_amount < 5.0:
        return "Light Irrigation", "🟡", "Moderate water stress detected"
    elif irrigation_amount < 10.0:
        return "Moderate Irrigation", "🟠", "Significant water needed"
    else:
        return "Heavy Irrigation", "🔴", "Critical water stress"


# ======================== STREAMLIT APP ========================
def main():
    st.set_page_config(
        page_title="Smart Irrigation System",
        page_icon="💧",
        layout="wide"
    )
    
    # Header
    st.title("🌾 Smart Irrigation System")
    st.markdown("**AI-Powered Irrigation Recommendation using Deep Reinforcement Learning**")
    st.markdown("---")
    
    # Sidebar Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        base_path = st.text_input(
            "Models Directory", 
            value=r"D:\Deep RL",
            help="Path where your RL models are stored"
        )
        
        st.markdown("---")
        st.subheader("📦 Available Models")
        
        # Available crops
        available_crops = ["Corn", "Cotton", "Rice", "Tomato", "Wheat"]
        
        for crop in available_crops:
            crop_path = os.path.join(base_path, f"irrigation_ppo_{crop.lower()}.zip")
            if os.path.exists(crop_path):
                st.success(f"✅ {crop}")
            else:
                st.error(f"❌ {crop}")
        
        st.markdown("---")
        st.info("💡 Adjust field parameters and weather conditions to get irrigation recommendations")
    
    # Main Content
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌱 Field Parameters")
        
        crop_name = st.selectbox(
            "Select Crop",
            available_crops,
            help="Choose the crop type for which you want irrigation recommendations"
        )
        
        day = st.slider(
            "Day of Growing Season",
            min_value=1,
            max_value=120,
            value=35,
            help="Current day in the growing season (1-120)"
        )
        
        st.caption(f"**Growth Stage:** {get_growth_stage(day)}")
        
        soil_moisture = st.slider(
            "Current Soil Moisture (%)",
            min_value=0.0,
            max_value=1.0,
            value=0.22,
            step=0.01,
            format="%.2f",
            help="Current soil moisture content (0.0 = dry, 1.0 = saturated)"
        )
        
        field_capacity = st.slider(
            "Field Capacity (%)",
            min_value=0.20,
            max_value=0.50,
            value=0.35,
            step=0.01,
            format="%.2f",
            help="Maximum water holding capacity of the soil"
        )
        
        mad_threshold = st.slider(
            "MAD Threshold (%)",
            min_value=0.10,
            max_value=0.40,
            value=0.25,
            step=0.01,
            format="%.2f",
            help="Management Allowed Depletion - critical soil moisture level"
        )
    
    with col2:
        st.subheader("🌤️ Weather Conditions")
        
        temperature = st.number_input(
            "Temperature (°C)",
            min_value=0.0,
            max_value=50.0,
            value=32.0,
            step=0.5,
            help="Current air temperature"
        )
        
        humidity = st.slider(
            "Humidity (%)",
            min_value=0,
            max_value=100,
            value=45,
            help="Relative humidity"
        )
        
        rainfall = st.number_input(
            "Rainfall Today (mm)",
            min_value=0.0,
            max_value=50.0,
            value=0.0,
            step=0.5,
            help="Rainfall received today"
        )
        
        et = st.number_input(
            "Evapotranspiration (mm/day)",
            min_value=0.0,
            max_value=15.0,
            value=4.5,
            step=0.1,
            help="Expected water loss due to evaporation and transpiration"
        )
        
        stress_days = st.number_input(
            "Consecutive Stress Days",
            min_value=0,
            max_value=10,
            value=2,
            step=1,
            help="Number of consecutive days with water stress"
        )
    
    st.markdown("---")
    
    # Prediction Button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    with col_btn2:
        predict_button = st.button(
            "🚀 Get Irrigation Recommendation",
            type="primary",
            use_container_width=True
        )
    
    # Inference
    if predict_button:
        with st.spinner(f"Loading {crop_name} model..."):
            model = load_crop_model(crop_name, base_path)
        
        if model is None:
            st.error("❌ Failed to load model. Please check the model path.")
            return
        
        with st.spinner("Analyzing field conditions..."):
            irrigation_amount, state_value, state_vector = predict_irrigation(
                model, soil_moisture, temperature, humidity,
                rainfall, et, day, field_capacity, mad_threshold
            )
        
        # Display Results
        st.success("### 💧 Irrigation Recommendation")
        
        # Metrics
        metric_cols = st.columns(4)
        
        status, emoji, description = get_recommendation_status(irrigation_amount)
        
        with metric_cols[0]:
            st.metric(
                "Recommended Irrigation",
                f"{irrigation_amount:.2f} mm",
                help="Amount of water to apply"
            )
        
        with metric_cols[1]:
            st.metric(
                "Status",
                status,
                delta=emoji,
                help=description
            )
        
        with metric_cols[2]:
            moisture_status = "Adequate" if soil_moisture >= mad_threshold else "Low"
            moisture_delta = "normal" if soil_moisture >= mad_threshold else "inverse"
            st.metric(
                "Soil Moisture",
                f"{soil_moisture:.1%}",
                delta=moisture_status,
                delta_color=moisture_delta
            )
        
        with metric_cols[3]:
            st.metric(
                "State Value",
                f"{state_value:.2f}",
                help="RL model's estimated value of current state"
            )
        
        st.markdown("---")
        
        # Visualizations
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            st.markdown("#### 📊 Soil Moisture Analysis")
            
            # Soil moisture gauge
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=soil_moisture * 100,
                title={'text': "Soil Moisture (%)"},
                delta={'reference': mad_threshold * 100, 'increasing': {'color': "green"}},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, mad_threshold * 100], 'color': "lightgray"},
                        {'range': [mad_threshold * 100, field_capacity * 100], 'color': "lightgreen"},
                        {'range': [field_capacity * 100, 100], 'color': "lightblue"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': mad_threshold * 100
                    }
                }
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, use_container_width=True)
        
        with viz_col2:
            st.markdown("#### 💧 Water Balance")
            
            # Water balance chart
            water_data = pd.DataFrame({
                'Component': ['Irrigation\n(Recommended)', 'ET Loss', 'Rainfall'],
                'Amount (mm)': [irrigation_amount, et, rainfall],
                'Type': ['Input', 'Output', 'Input']
            })
            
            fig_bar = px.bar(
                water_data,
                x='Component',
                y='Amount (mm)',
                color='Type',
                color_discrete_map={'Input': 'blue', 'Output': 'red'},
                text='Amount (mm)'
            )
            fig_bar.update_traces(texttemplate='%{text:.2f}mm', textposition='outside')
            fig_bar.update_layout(height=300, showlegend=True)
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Decision Explanation
        st.markdown("---")
        st.markdown("#### 🤖 AI Decision Explanation")
        
        if irrigation_amount > 0.5:
            if soil_moisture < mad_threshold:
                explanation = f"""
                **⚠️ Irrigation Required**
                
                Your {crop_name} field's soil moisture ({soil_moisture:.1%}) has fallen below the critical 
                MAD threshold ({mad_threshold:.1%}). The AI recommends applying **{irrigation_amount:.2f} mm** 
                of irrigation to prevent water stress and maintain optimal crop productivity.
                
                **Key Factors:**
                - Current soil moisture is in the stress zone
                - Evapotranspiration rate: {et:.2f} mm/day
                - {stress_days} consecutive days of water stress
                - Growth stage: {get_growth_stage(day)}
                
                **Action:** Irrigate within the next 24 hours to restore soil moisture to optimal levels.
                """
            else:
                explanation = f"""
                **🟡 Preventive Irrigation**
                
                While soil moisture ({soil_moisture:.1%}) is above the critical threshold ({mad_threshold:.1%}), 
                the AI recommends **{irrigation_amount:.2f} mm** irrigation as a preventive measure considering:
                
                **Key Factors:**
                - High evapotranspiration: {et:.2f} mm/day
                - Temperature: {temperature:.1f}°C
                - Low rainfall: {rainfall:.2f} mm
                - Growth stage: {get_growth_stage(day)}
                
                **Action:** Apply light irrigation to maintain optimal soil moisture levels.
                """
        else:
            explanation = f"""
            **✅ No Irrigation Needed**
            
            Your {crop_name} field has adequate soil moisture ({soil_moisture:.1%}), which is above the 
            MAD threshold ({mad_threshold:.1%}). The current conditions support normal crop growth without 
            additional irrigation.
            
            **Current Status:**
            - Soil moisture is in the optimal range
            - Field capacity: {field_capacity:.1%}
            - Recent rainfall: {rainfall:.2f} mm
            - Growth stage: {get_growth_stage(day)}
            
            **Recommendation:** Continue monitoring daily, especially if weather conditions change.
            """
        
        st.info(explanation)
        
        # Technical Details
        with st.expander("📈 Technical Details"):
            st.markdown("**Model Information**")
            st.write(f"- **Crop Model:** irrigation_ppo_{crop_name.lower()}.zip")
            st.write(f"- **State Value:** {state_value:.4f}")
            st.write(f"- **Model Type:** PPO Actor-Critic")
            st.write(f"- **Device:** {next(model.parameters()).device}")
            
            st.markdown("**Normalized State Vector**")
            state_df = pd.DataFrame({
                'Parameter': [
                    'Soil Moisture', 'Temperature', 'Humidity', 
                    'Rainfall', 'ET', 'Day', 
                    'Field Capacity', 'MAD Threshold'
                ],
                'Raw Value': [
                    soil_moisture, temperature, humidity, 
                    rainfall, et, day, 
                    field_capacity, mad_threshold
                ],
                'Normalized': state_vector
            })
            st.dataframe(state_df, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.caption(f"🌱 Smart Irrigation System | Deep RL (PPO) | © 2025 | Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")


if __name__ == "__main__":
    main()
