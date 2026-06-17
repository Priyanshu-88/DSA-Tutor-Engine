"""
train_qlora.py
QLoRA fine-tuning script for DSA-LLM-ENGINE using Qwen2.5-Coder-7B.
Designed to run in Google Colab or Kaggle with T4/P100 GPU.
"""

import json
import yaml
import os
import torch
from datasets import Dataset
from transformers import TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from trl import SFTTrainer

from model_loader import load_for_training, get_bnb_config
from prompt_template import build_training_text


def load_config(config_path: str = "config/global_config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_ft_config(ft_config_path: str = "2_model/fine_tune_config.yaml") -> dict:
    with open(ft_config_path, "r") as f:
        return yaml.safe_load(f)


def load_dataset_from_jsonl(path: str) -> Dataset:
    """Load training data from JSONL file."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    
    print(f"[Trainer] Loaded {len(data)} training examples.")
    return Dataset.from_list(data)


def format_dataset(example: dict) -> dict:
    """Format a dataset example into training text."""
    text = build_training_text(
        problem=example.get("problem", ""),
        user_approach=example.get("user_approach", ""),
        structured_response=example.get("response", "")
    )
    return {"text": text}


def get_lora_config(ft_config: dict) -> LoraConfig:
    """Build LoRA config from YAML."""
    lc = ft_config["lora"]
    return LoraConfig(
        r=lc["r"],
        lora_alpha=lc["lora_alpha"],
        target_modules=lc["target_modules"],
        lora_dropout=lc["lora_dropout"],
        bias=lc["bias"],
        task_type=TaskType.CAUSAL_LM,
    )


def get_training_args(ft_config: dict) -> TrainingArguments:
    """Build HuggingFace TrainingArguments from YAML."""
    tc = ft_config["training"]
    return TrainingArguments(
        output_dir=tc["output_dir"],
        num_train_epochs=tc["num_train_epochs"],
        per_device_train_batch_size=tc["per_device_train_batch_size"],
        gradient_accumulation_steps=tc["gradient_accumulation_steps"],
        gradient_checkpointing=tc["gradient_checkpointing"],
        optim=tc["optim"],
        save_steps=tc["save_steps"],
        logging_steps=tc["logging_steps"],
        learning_rate=tc["learning_rate"],
        weight_decay=tc["weight_decay"],
        fp16=tc["fp16"],
        bf16=tc["bf16"],
        max_grad_norm=tc["max_grad_norm"],
        warmup_ratio=tc["warmup_ratio"],
        group_by_length=tc["group_by_length"],
        lr_scheduler_type=tc["lr_scheduler_type"],
        report_to=tc["report_to"],
    )


def train():
    """Main training function."""
    print("="*60)
    print("DSA-LLM-ENGINE: QLoRA Fine-tuning")
    print("="*60)
    
    config = load_config()
    ft_config = load_ft_config()
    
    # Load model and tokenizer
    model, tokenizer = load_for_training()
    
    # Prepare model for kbit training
    model = prepare_model_for_kbit_training(model)
    
    # Apply LoRA
    lora_config = get_lora_config(ft_config)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load dataset
    dataset = load_dataset_from_jsonl(ft_config["data"]["dataset_path"])
    dataset = dataset.map(format_dataset)
    
    # Training arguments
    training_args = get_training_args(ft_config)
    
    # SFT Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        tokenizer=tokenizer,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=ft_config["data"]["max_seq_length"],
        packing=ft_config["data"]["packing"],
    )
    
    print("[Trainer] Starting fine-tuning...")
    trainer.train()
    
    # Save adapter
    output_dir = ft_config["training"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[Trainer] ✅ Model saved to: {output_dir}")


if __name__ == "__main__":
    train()