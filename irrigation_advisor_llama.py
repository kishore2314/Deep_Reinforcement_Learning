from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os

class IrrigationAdvisorLlama:
    """
    Best-in-class instruction-tuned LLM for irrigation advice
    Uses Meta Llama 3.1 8B Instruct - NO FINE-TUNING REQUIRED
    """
    def __init__(self, model_path: str = None):
        """
        Args:
            model_path: Local path if already downloaded, or None to download from HF
        """
        if model_path and os.path.exists(model_path):
            model_name = model_path
            print(f"Loading local Llama 3.1 from: {model_path}")
        else:
            model_name = "meta-llama/Llama-3.1-8B-Instruct"
            print("Downloading Llama 3.1 8B Instruct from Hugging Face...")
            print("Note: You may need HuggingFace token for gated models")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"✓ Llama 3.1 8B loaded on: {self.device}")
    
    def explain_decision(self, crop_name: str, irrigation_amount: float,
                        soil_moisture: float, et: float, rainfall: float,
                        temperature: float, humidity: float, day: int,
                        stress_days: int, field_capacity: float, 
                        mad_threshold: float) -> str:
        """
        Generate expert irrigation advice using Llama 3.1's superior reasoning
        """
        
        # Llama 3.1 Instruct prompt format
        messages = [
            {
                "role": "system",
                "content": "You are an expert agricultural advisor specializing in irrigation management. Provide clear, actionable advice to farmers in 2-3 sentences."
            },
            {
                "role": "user",
                "content": f"""I'm a farmer growing {crop_name}. Today is day {day} of my {self._get_growth_stage(day)} growing season.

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
            }
        ]
        
        try:
            # Apply chat template (Llama 3.1 format)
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
            
            # Decode only the new tokens (exclude prompt)
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            # Quality check
            if len(response) < 30 or not self._is_valid_response(response):
                return self._generate_fallback(crop_name, irrigation_amount, 
                                               soil_moisture, mad_threshold)
            
            return response
            
        except Exception as e:
            print(f"LLM error: {e}")
            return self._generate_fallback(crop_name, irrigation_amount, 
                                          soil_moisture, mad_threshold)
    
    def _get_growth_stage(self, day: int) -> str:
        """Determine crop growth stage based on day"""
        if day < 20:
            return "early-stage"
        elif day < 60:
            return "vegetative"
        elif day < 100:
            return "reproductive"
        else:
            return "maturation"
    
    def _is_valid_response(self, response: str) -> bool:
        """Check if response is relevant and not generic"""
        invalid_phrases = [
            "i don't have", "i cannot", "i'm not sure",
            "that's a great", "thank you", "sorry"
        ]
        return not any(phrase in response.lower() for phrase in invalid_phrases)
    
    def _generate_fallback(self, crop_name: str, irrigation_amount: float,
                          soil_moisture: float, mad_threshold: float) -> str:
        """High-quality fallback when LLM fails"""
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
