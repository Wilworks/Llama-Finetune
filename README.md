# Llama Finetuning Pipeline (LoRA)

A production-ready, modular pipeline for parameter-efficient finetuning (PEFT) of causal language models (such as LLaMA or TinyLlama) using Low-Rank Adaptation (LoRA) and Hugging Face's `transformers` ecosystem.

## Project Structure

```text
Llama Finetune/
├── .gitignore             # Standard git exclusions for models, logs, and checkpoints
├── README.md              # Documentation
├── requirements.txt       # Python library dependencies
├── run_finetune.bat       # Windows batch script helper for one-click training
├── run_finetune.sh        # Unix shell script helper for one-click training
├── run_inference.bat      # Windows batch script helper for one-click evaluation
├── run_inference.sh       # Unix shell script helper for one-click evaluation
├── configs/
│   └── config.yaml        # Training & LoRA hyperparameter configuration
├── data/
│   └── dataset_example.jsonl # Sample dialogue dataset showing required JSONL structure
└── src/
    ├── __init__.py        # Package initialization file
    ├── finetune.py        # Main training script (parses configs/config.yaml)
    ├── inference.py       # Evaluation/inference script (loads base + LoRA adapters)
    └── utils.py           # Modular dataset loading, formatting, and tokenization utilities
```

## Features

- **Configuration Driven**: All model, dataset, LoRA, and training parameters are kept out of the code, housed inside the customizable `configs/config.yaml`.
- **Modular Data Engineering**: Conversation formatting and tokenization are separated into `src/utils.py`, allowing easy modifications to input structures.
- **Hardware Optimization**: Built-in support for CUDA automatic device mapping, low-precision floating-point formats, and gradient checkpointing to reduce VRAM consumption.
- **Simple Evaluation**: Merges LoRA adapters and the base model seamlessly in `src/inference.py` to evaluate your customized outputs.

## Setup Instructions

### 1. Installation

Clone the repository, create a virtual environment, and install dependencies:

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### 2. Dataset Formatting

The pipeline expects a JSONL dataset where each line represents a full conversation dialogue in chronological order. Place your dataset in the `data/` folder (default example is `data/dataset_example.jsonl`, configurable in `configs/config.yaml`).

Example structure (`data/dataset_example.jsonl`):
```json
{"dialogue": [{"user": "Hello"}, {"assistant": "Hi Wilfred! How can I help you today?"}], "meta": {"source": "manual"}}
{"dialogue": [{"user": "How does LoRA work?"}, {"assistant": "LoRA freezes the pre-trained model weights..."}], "meta": {"source": "manual"}}
```

## Running the Pipeline

### 1. Train/Finetune

To start the training run using your config file:

```bash
python src/finetune.py --config configs/config.yaml
```

Alternatively, use the convenience scripts:
- **Unix**: `bash run_finetune.sh`
- **Windows**: `run_finetune.bat`

*Note: If you are using a gated model (like LLaMA-2/3), set your Hugging Face write token in your environment variables:*
```bash
export HF_TOKEN="your_huggingface_write_token"
```

### 2. Test Inference

Once training is complete, test the generated LoRA adapter outputs:

```bash
python src/inference.py --adapter_dir ./finetuned_model --prompt "Hello, who are you?"
```

Alternatively, use the convenience scripts:
- **Unix**: `bash run_inference.sh`
- **Windows**: `run_inference.bat`

## Hyperparameter Customization

You can change models and adjust hyperparameters by editing `configs/config.yaml`:

- **`model.base_model`**: Hugging Face repository name (e.g. `TinyLlama/TinyLlama-1.1B-Chat-v1.0`).
- **`lora.r`**: Rank dimension (lower reduces parameters, higher increases adapter capacity).
- **`training.epochs`**: Full training iterations over the dataset.
- **`training.batch_size`**: Increase if your GPU has sufficient VRAM (e.g., 4 or 8), or decrease if you experience Out-Of-Memory (OOM) issues.
