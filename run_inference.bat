@echo off
rem Trigger the model inference using finetuned LoRA adapter weights
python src/inference.py --model_name "TinyLlama/TinyLlama-1.1B-Chat-v1.0" --adapter_dir "./finetuned_model"
pause
