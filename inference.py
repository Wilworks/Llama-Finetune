import os
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def parse_args():
    parser = argparse.ArgumentParser(description="Run inference using finetuned LoRA adapters.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Base model name used during finetuning."
    )
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default="./finetuned_model",
        help="Directory containing the saved LoRA adapter weights."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Hello, who are you?",
        help="Input text prompt for model generation."
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=100,
        help="Maximum number of new tokens to generate."
    )
    return parser.parse_args()

def main():
    args = parse_args()

    if not os.path.exists(args.adapter_dir):
        raise FileNotFoundError(
            f"LoRA adapter directory '{args.adapter_dir}' not found. Please run finetuning first."
        )

    print(f"Loading base model: {args.model_name}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )

    print(f"Loading LoRA adapters from {args.adapter_dir}...")
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)

    print("Merging adapter weights with base model layers...")
    model = model.merge_and_unload()

    print(f"Loading tokenizer from {args.adapter_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)

    print(f"\nPrompt: {args.prompt}")
    
    # Format conversational prompt if model is a chat variant
    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids
    if torch.cuda.is_available():
        input_ids = input_ids.cuda()

    print("Generating response...")
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\nGenerated Text Response:")
    print(generated_text)

if __name__ == "__main__":
    main()
