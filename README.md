# Fine Tuning LLMs

Short guide and companion notebook for step-by-step fine-tuning of Gemma‑4 (E2B) using LoRA.

Overview
- Fine‑tuning adapts a pretrained LLM to behave for a specific task or organization by training on example data.
- Full fine‑tuning updates the entire model weights; LoRA/QLoRA are parameter‑efficient techniques that add small trainable adapters.

What this repo contains
- notebooks/FineTuning_Gemma4_model.ipynb — main hands‑on notebook (installation, data prep, LoRA finetuning, save/load, inference)

Minimal steps (see notebook for runnable code)
1) Install dependencies and set up a Python environment.
2) Load Gemma‑4 via Unsloth's FastModel and wrap it with a PEFT/LoRA config.
3) Prepare chat data in Gemma‑4 format and map to a "text" field.
4) Train with TRL's SFTTrainer (use LoRA adapters to save GPU/memory).
5) Save adapters locally with `model.save_pretrained("gemma_4_lora")` and reload for inference.

Notes
- GPUs are recommended for training; MPS/CPU can work only for small tests.
- To resume a training run: call `trainer.train(resume_from_checkpoint=True)` or pass a checkpoint path.
- To use saved LoRA adapters after restarting the kernel, run the loader cell in the notebook (it contains the FastModel.from_pretrained call).
- Remove any secrets (tokens/keys) from notebooks before publishing; prefer environment variables.

Run the notebook
- Open `notebooks/FineTuning_Gemma4_model.ipynb` and follow the cells. The notebook includes capture magics and optional 4‑bit/bitsandbytes options — enable only if supported by your environment.

