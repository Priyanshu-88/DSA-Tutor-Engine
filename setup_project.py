# setup_project.py  — place in project ROOT
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

dirs = [
    "1_data/raw",
    "1_data/processed",
    "1_data/uploads/pdfs",
    "1_data/uploads/docs",
    "2_model/saved_model",
    "5_outputs/responses",
    "5_outputs/flowcharts",
    "5_outputs/exports",
    "4_frontend/assets",
]

for d in dirs:
    full = os.path.join(ROOT, d)
    os.makedirs(full, exist_ok=True)
    print(f"✓ {d}")

print("\n✅ All folders ready!")