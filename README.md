# Telco Fine-Tuned Model

This repository contains the `Step-by-Step Notebook.ipynb` which demonstrates the end-to-end process of fine-tuning a Large Language Model (LLM) for a domain-specific task: answering technical telecommunications questions.

## Overview

The notebook consists of the following key sections:

### 0. Setup
- Installs necessary dependencies such as `unsloth`, `trl`, `peft`, `bitsandbytes`, and `accelerate`.
- Configures the PyTorch environment and authenticates with Hugging Face and Google Gemini APIs.

### 1. Task Definition, Data, and Model Loading
- **Task**: Telecommunications Question & Answering (QA).
- **Dataset**: [TeleQnA](https://huggingface.co/datasets/netop/TeleQnA) - A dataset containing multiple-choice questions based on 3GPP and IEEE telecommunication research.
- **Model**: `Llama-3.2-3B-Instruct` - Chosen for its strong performance on benchmarks like SQuAD, manageable size (3B parameters), and a suitable context window for technical specification cross-referencing.
- **Processing**: The model is loaded and patched using **Unsloth** for memory-efficient fine-tuning. The dataset is downloaded, formatted into a standard instructional prompt, and split into train, validation, and test sets.

### 2. Training and Fine-Tuning
- Implements Parameter-Efficient Fine-Tuning (PEFT) with **LoRA** (Low-Rank Adaptation) for targeted updates.
- Uses `SFTTrainer` (Supervised Fine-Tuning Trainer) from the `trl` library.
- Executes a hyperparameter grid search across different LoRA configurations (e.g., varying rank `r`, `lora_alpha`, `lora_dropout`, and `learning_rate`) to identify the optimal model setting.

### 3. Evaluation
- Evaluates the fine-tuned models against standard baselines on the test set.
- Computes performance metrics such as **Accuracy** and **Exact Match (EM)**.
- Comparisons are made against the base `Llama-3.2-3B-Instruct` model and `Gemini 1.5 Pro` as baselines.

### 4. Results and Analysis
- Visualizes evaluation results for straightforward comparison of hyperparameter combinations and baselines.
- Conducts error analysis to gauge the strengths and weaknesses of the fine-tuned models in handling specialized telecom terminology and contexts.

### 5. Reproducibility, Licenses, and Ethical Considerations
- Stores the best fine-tuned LoRA weights and illustrates model loading processes.
- Records the hardware and system specifications used for training (e.g., NVIDIA GeForce RTX 3090, 24GB VRAM).
- Discusses data usage, reproducible conditions, and ethical considerations surrounding the `Llama 3.2` and `TeleQnA` dataset licenses.

## Usage
To execute the notebook, supply your `GEMINI_API` and `HUGGINGFACE_TOKEN` keys in Section 0. It is heavily recommended to use a capable GPU (e.g., RTX 3090) to ensure the `unsloth` library optimizations and memory management workflows process successfully.
