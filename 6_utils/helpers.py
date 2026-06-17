"""
helpers.py
General utility helpers for DSA-LLM-ENGINE.
"""

import os
import json
import yaml
import hashlib
from datetime import datetime
from typing import Any, Dict, Optional


def ensure_dirs(config_path: str = "config/global_config.yaml"):
    """Create all necessary directories from config."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    dirs = [
        "1_data/raw",
        "1_data/processed",
        "1_data/uploads/pdfs",
        "1_data/uploads/docs",
        "2_model/saved_model",
        "5_outputs/responses",
        "5_outputs/flowcharts",
        "5_outputs/exports",
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"[Helpers] ✓ {d}")
    
    print("[Helpers] All directories ready.")


def hash_text(text: str) -> str:
    """Generate a short hash for a text string."""
    return hashlib.md5(text.encode()).hexdigest()[:8]


def timestamp() -> str:
    """Return current timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def load_jsonl(path: str) -> list:
    """Load all records from a JSONL file."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list, path: str):
    """Save records to a JSONL file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[Helpers] Saved {len(records)} records to {path}")


def count_tokens_approx(text: str) -> int:
    """Rough token count estimate (1 token ≈ 4 chars)."""
    return len(text) // 4


def print_banner():
    """Print ASCII banner."""
    banner = """
╔══════════════════════════════════════════════════════╗
║         DSA - LLM - ENGINE  v1.0                    ║
║    Powered by Qwen2.5-Coder-7B + QLoRA              ║
║    Author: DSA-LLM-ENGINE Project                   ║
╚══════════════════════════════════════════════════════╝
"""
    print(banner)


def get_gpu_info() -> Dict:
    """Get GPU memory and type info."""
    try:
        import torch
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            return {
                "available": True,
                "name": torch.cuda.get_device_name(device),
                "total_memory_gb": round(torch.cuda.get_device_properties(device).total_memory / 1e9, 2),
                "allocated_gb": round(torch.cuda.memory_allocated(device) / 1e9, 2),
                "free_gb": round((torch.cuda.get_device_properties(device).total_memory - torch.cuda.memory_allocated(device)) / 1e9, 2)
            }
        return {"available": False}
    except Exception as e:
        return {"available": False, "error": str(e)}