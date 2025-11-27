from huggingface_hub import hf_hub_download
from pathlib import Path

mistral_path = Path(r"D:\Deep RL\mistral_models\7B-v0.3")

print("Downloading missing Mistral config files...")
print("=" * 60)

# List of config files needed for Transformers
config_files = [
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "generation_config.json"
]

repo_id = "mistralai/Mistral-7B-Instruct-v0.3"

for file in config_files:
    try:
        print(f"Downloading {file}...")
        hf_hub_download(
            repo_id=repo_id,
            filename=file,
            local_dir=mistral_path,
            local_dir_use_symlinks=False
        )
        print(f"  ✓ {file} downloaded")
    except Exception as e:
        print(f"  ✗ Error downloading {file}: {e}")

print("=" * 60)
print("✓ Config files download complete!")
print(f"Model path: {mistral_path}")
