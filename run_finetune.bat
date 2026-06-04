@echo off
rem Trigger the finetuning pipeline using configs/config.yaml parameters
python src/finetune.py --config configs/config.yaml
pause
