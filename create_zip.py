import os
import zipfile

project_dir = r"C:\Users\SAIM\.gemini\antigravity\scratch\spacecraft_anomaly_detection"
zip_path = r"C:\Users\SAIM\.gemini\antigravity\brain\5c7b66d0-9e1b-49ca-93e3-006282257c8f\spacecraft_anomaly_detection.zip"

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(project_dir):
        for file in files:
            full_path = os.path.join(root, file)
            # archive name should be relative to project_dir
            rel_path = os.path.relpath(full_path, project_dir)
            zipf.write(full_path, rel_path)
print(f"Created zip at {zip_path}")
