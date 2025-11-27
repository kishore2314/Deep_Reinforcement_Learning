# advisor_mistral.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os

class IrrigationAdvisorMistral:
    """
    Irrigation Advisor using LOCAL Mistral 7B model from drive.
    Loads only from a local folder (no Hugging Face download).
    """

    def __init__(self, model_path: str = r"D:\Deep RL\mistral_models\7B-v0.3"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at: {model_path}")

        print(f"Loading Mistral locally from: {model_path}")

        # CPU-safe settings (prevents CUDA DLL issues). Change if you have a working GPU.
        dtype = torch.float32
        device_map = "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True
        )

        # Ensure a pad token exists
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"✓ Mistral 7B loaded on: {self.device}")

    def explain_decision(self, crop_name: str, irrigation_amount: float,
                         soil_moisture: float, et: float, rainfall: float,
                         temperature: float, humidity: float, day: int,
                         stress_days: int, field_capacity: float,
                         mad_threshold: float) -> str:
        """
        Generate expert irrigation advice using the local base Mistral 7B.
        Since it's a base model (not instruct), we use a strong instruction-style prompt.
        """

        # Strong instruction-style prompt for base models
        content = (
            "### Role\n"
            "You are an expert agricultural advisor specializing in irrigation management. "
            "Respond in 2-3 concise sentences, specific and actionable.\n\n"
            "### Task\n"
            "Given the field conditions and an AI irrigation recommendation, provide:\n"
            "1) Should I irrigate today? (Yes/No and why)\n"
            "2) What happens if I follow the advice?\n"
            "3) What happens if I don't irrigate?\n\n"
            "### Field Conditions\n"
            f"- Crop: {crop_name}\n"
            f"- Day: {day} of the {self._get_growth_stage(day)} stage\n"
            f"- Soil moisture: {soil_moisture:.1%} (optimal range: {mad_threshold:.1%}–{field_capacity:.1%})\n"
            f"- Temperature: {temperature:.1f}°C\n"
            f"- Humidity: {humidity:.0f}%\n"
            f"- Evapotranspiration (ET): {et:.2f} mm/day\n"
            f"- Rainfall today: {rainfall:.2f} mm\n"
            f"- Consecutive stress days: {stress_days}\n\n"
            "### AI Recommendation\n"
            f"Apply {irrigation_amount:.1f} mm irrigation today.\n\n"
            "### Response Format\n"
            "Answer as:\n"
            "1) <Yes/No + reason>\n"
            "2) <If irrigate>\n"
            "3) <If not irrigate>\n\n"
            "### Response\n"
        )

        try:
            inputs = self.tokenizer(
                content,
                return_tensors="pt"
            ).to(self.model.device)

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=220,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

            # Decode only the generated part
            prompt_len = inputs["input_ids"].shape[1]
            response = self.tokenizer.decode(
                outputs[0][prompt_len:],
                skip_special_tokens=True
            ).strip()

            if len(response) < 30 or not self._is_valid_response(response):
                return self._generate_fallback(
                    crop_name, irrigation_amount, soil_moisture, mad_threshold
                )

            return response

        except Exception as e:
            print(f"Generation error: {e}")
            return self._generate_fallback(
                crop_name, irrigation_amount, soil_moisture, mad_threshold
            )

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
        invalid_phrases = [
            "i don't have", "i cannot", "i'm not sure",
            "that's a great", "thank you", "sorry"
        ]
        return not any(p in response.lower() for p in invalid_phrases)

    def _generate_fallback(self, crop_name: str, irrigation_amount: float,
                           soil_moisture: float, mad_threshold: float) -> str:
        if irrigation_amount > 0.5:
            status = "below" if soil_moisture < mad_threshold else "approaching"
            return (
                f"1) **Yes, irrigate with {irrigation_amount:.1f} mm.** Soil moisture "
                f"({soil_moisture:.1%}) is {status} the stress threshold "
                f"({mad_threshold:.1%}). Applying water now preserves root uptake and "
                f"prevents stress.\n"
                f"2) Expect steady transpiration, nutrient flow, and stable yield potential.\n"
                f"3) Without irrigation, stress will increase within 1–3 days (weather-dependent), "
                f"risking reduced growth and yield."
            )
        else:
            return (
                f"1) **No irrigation needed today.** Moisture ({soil_moisture:.1%}) is above "
                f"the stress threshold ({mad_threshold:.1%}).\n"
                f"2) Holding irrigation avoids overwatering while maintaining healthy uptake; keep monitoring daily.\n"
                f"3) Skipping today is low risk; reassess if conditions turn hotter/drier or moisture drops toward threshold."
            )

# -----------------------
# Quick usage example
# -----------------------
if __name__ == "__main__":
    advisor = IrrigationAdvisorMistral(
        model_path=r"D:\Deep RL\mistral_models\7B-v0.3"
    )

    # Demo inputs
    text = advisor.explain_decision(
        crop_name="maize",
        irrigation_amount=12.0,
        soil_moisture=0.18,     # 18%
        et=4.2,
        rainfall=0.0,
        temperature=33.5,
        humidity=48.0,
        day=45,
        stress_days=2,
        field_capacity=0.30,    # 30%
        mad_threshold=0.20      # 20%
    )
    print("\n=== Advice ===\n", text)
