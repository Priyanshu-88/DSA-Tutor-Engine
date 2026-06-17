# 2_model/model_loader.py
# Windows-compatible version — NO bitsandbytes needed
# Uses Qwen2.5-Coder-1.5B-Instruct in float16 (~3GB VRAM)

import torch
import yaml
import os

MODEL_DIR   = os.path.dirname(os.path.abspath(__file__))
ROOT        = os.path.dirname(MODEL_DIR)
CONFIG_PATH = os.path.join(ROOT, 'config', 'global_config.yaml')


def _load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_base_model(model_name):
    from transformers import AutoModelForCausalLM

    print(f"[ModelLoader] Loading: {model_name}")
    print("[ModelLoader] First run downloads model — please wait...")

    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[ModelLoader] GPU VRAM: {vram_gb:.1f} GB")
        print("[ModelLoader] Loading in float16 on GPU...")

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
    else:
        print("[ModelLoader] No GPU found — loading on CPU (slow)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )

    model.config.use_cache = False
    print("[ModelLoader] [OK] Model loaded successfully.")
    return model


def load_tokenizer(model_name):
    from transformers import AutoTokenizer

    print(f"[ModelLoader] Loading tokenizer...")
    tok = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    tok.pad_token    = tok.eos_token
    tok.padding_side = "right"
    print("[ModelLoader] [OK] Tokenizer loaded.")
    return tok


def load_for_inference(config_path=None):
    cfg        = _load_yaml(config_path or CONFIG_PATH)
    base_model = cfg["model"]["base_model"]
    adapter    = cfg["model"]["adapter_path"]

    if not os.path.isabs(adapter):
        adapter = os.path.join(ROOT, adapter)

    model = load_base_model(base_model)
    tok   = load_tokenizer(base_model)

    # Load LoRA adapter only if it exists and has files
    if os.path.exists(adapter) and os.listdir(adapter):
        try:
            from peft import PeftModel
            print(f"[ModelLoader] Applying LoRA adapter from {adapter}")
            model = PeftModel.from_pretrained(model, adapter)
            print("[ModelLoader] [OK] Adapter applied.")
        except Exception as e:
            print(f"[ModelLoader] [WARN] Adapter load failed: {e} -- using base model.")

    return model, tok


def load_for_training(config_path=None):
    cfg   = _load_yaml(config_path or CONFIG_PATH)
    model = load_base_model(cfg["model"]["base_model"])
    tok   = load_tokenizer(cfg["model"]["base_model"])
    return model, tok