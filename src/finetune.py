import os
import sys
import argparse
import yaml
import torch
from pathlib import Path
from huggingface_hub import login
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

# Add package directory to sys.path to allow running this script directly
src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from peft import LoraConfig, get_peft_model
from utils import load_and_preprocess_dataset

def parse_args():
    parser = argparse.ArgumentParser(description="Finetune an LLM using LoRA.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file."
    )
    return parser.parse_args()

def main():
    args = parse_args()

    # Load parameters from configuration file
    config = {}
    if os.path.exists(args.config):
        print(f"Loading configuration parameters from {args.config}...")
        with open(args.config, "r") as f:
            config = yaml.safe_load(f) or {}

    # Extract configs with safety fallbacks
    model_config = config.get("model", {})
    dataset_config = config.get("dataset", {})
    lora_config_data = config.get("lora", {})
    training_config = config.get("training", {})

    model_name = model_config.get("base_model", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    output_dir = model_config.get("output_dir", "./finetuned_model")
    dataset_path = dataset_config.get("path", "data/dataset_example.jsonl")
    max_length = dataset_config.get("max_length", 256)

    # LoRA settings
    lora_r = lora_config_data.get("r", 32)
    lora_alpha = lora_config_data.get("alpha", 64)
    lora_dropout = lora_config_data.get("dropout", 0.05)
    lora_bias = lora_config_data.get("bias", "none")
    lora_task_type = lora_config_data.get("task_type", "CAUSAL_LM")

    # Training hyperparams
    epochs = training_config.get("epochs", 6)
    batch_size = training_config.get("batch_size", 2)
    learning_rate = training_config.get("learning_rate", 2e-4)
    grad_accum_steps = training_config.get("gradient_accumulation_steps", 4)
    logging_steps = training_config.get("logging_steps", 10)
    eval_strategy = training_config.get("eval_strategy", "epoch")
    save_strategy = training_config.get("save_strategy", "epoch")
    grad_checkpointing = training_config.get("gradient_checkpointing", True)

    # Authenticate with Hugging Face if token exists in environment
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        print("Authenticating to Hugging Face Hub...")
        login(token=hf_token)

    print(f"Loading tokenizer for base model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model: {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )

    # Load and preprocess datasets using modular helper
    train_dataset, eval_dataset = load_and_preprocess_dataset(
        dataset_path=dataset_path,
        tokenizer=tokenizer,
        max_length=max_length
    )

    # Determine self-attention target modules based on model architecture
    target_modules = ["q_proj", "v_proj"]
    if "stablelm" in model_name.lower():
        target_modules = ["query_key_value"]

    print(f"Configuring LoRA adapters with target modules: {target_modules}...")
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias=lora_bias,
        task_type=lora_task_type,
        target_modules=target_modules
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("Setting up training hyperparameters...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=logging_steps,
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=grad_checkpointing,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    print("Starting model finetuning...")
    trainer.train()

    print(f"Finetuning complete. Saving LoRA adapter weights and tokenizer to: {output_dir}...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Saving completed.")

if __name__ == "__main__":
    main()
