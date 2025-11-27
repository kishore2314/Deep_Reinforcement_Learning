# === Single-run Colab cell for ZIP workflow (H2 mode, GPT-2 enabled) ===

# 1) Unzip uploaded project (assumes you uploaded dynamic_rpg.zip to /content/)
import os, sys, time, subprocess

if not os.path.exists("dynamic_rpg.zip"):
    raise FileNotFoundError("Please upload dynamic_rpg.zip to Colab (left Files panel) before running this cell.")

print("Unzipping...")
!unzip -o /content/dynamic_rpg.zip -d /content/

proj_dir = "/content/dynamic_rpg"
if not os.path.isdir(proj_dir):
    raise FileNotFoundError(f"After unzip, expected folder at {proj_dir} — check ZIP structure.")

# 2) Install dependencies (may take a minute)
print("\nInstalling dependencies (torch, transformers, streamlit, localtunnel)...")
!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
!pip install -q transformers sentencepiece streamlit
!npm install -g localtunnel

# 3) Confirm files and model exist
print("\nProject folder contents:")
!ls -la /content/dynamic_rpg
print("\nModels folder contents (if present):")
!ls -la /content/dynamic_rpg/models || true

# Sanity check for required files
expected_files = ["app.py", "project_env.py"]
for f in expected_files:
    if not os.path.exists(os.path.join(proj_dir, f)):
        raise FileNotFoundError(f"Missing {f} in {proj_dir} — ensure your ZIP contains these files at top-level inside dynamic_rpg/")

# 4) Start Streamlit in background (log to streamlit.log)
print("\nStarting Streamlit (background). Logs -> /content/dynamic_rpg/streamlit.log")
!pkill -f streamlit || true
time.sleep(1)
cmd_start = f"nohup streamlit run {proj_dir}/app.py --server.port 8501 --server.enableCORS false --server.enableXsrfProtection false > {proj_dir}/streamlit.log 2>&1 &"
print("Running:", cmd_start)
os.system(cmd_start)
time.sleep(3)

# show the last few lines of the log (may show model-loading progress)
print("\n--- tail of streamlit.log (first 200 lines) ---")
!tail -n 200 /content/dynamic_rpg/streamlit.log || true

# 5) Expose port with localtunnel in foreground to print URL
print("\nStarting localtunnel (this will print the public URL). If it hangs, open a new cell and run: !npx localtunnel --port 8501")
lt_proc = subprocess.Popen(["npx","localtunnel","--port","8501"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

try:
    start = time.time()
    url = None
    while True:
        line = lt_proc.stdout.readline()
        if not line:
            if lt_proc.poll() is not None:
                break
            time.sleep(0.1)
            if time.time() - start > 120:
                break
            continue
        print(line.strip())
        if "url" in line.lower() or "https://" in line:
            import re
            m = re.search(r"https?://[^\s]+", line)
            if m:
                url = m.group(0)
                print("\n=== OPEN THIS URL IN A NEW TAB ===\n", url, "\n")
                break
        if time.time() - start > 120:
            print("Timed out waiting for localtunnel URL. You can run !npx localtunnel --port 8501 manually in a new cell.")
            break
    if url is None:
        print("No URL detected automatically. Run: !npx localtunnel --port 8501")
except KeyboardInterrupt:
    print("Localtunnel aborted by user.")
finally:
    pass

# End of cell: tunnel process remains running while this Colab cell is active.