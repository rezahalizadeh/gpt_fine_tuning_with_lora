# Fine-tuning GPT-2 with LoRA for Question Answering on SQuAD

> A complete **LoRA hyperparameter tuning pipeline** for fine-tuning GPT-2 on the SQuAD dataset for question answering.  
> Implements **grid search**, **training monitoring**, **SQuAD evaluation**, **generation strategy analysis**, and **failure case inspection**



---

## Overview

This project fine-tunes **GPT-2** (a causal language model) on the **SQuAD v1.1** dataset using **LoRA (Low-Rank Adaptation)**. Unlike traditional encoder-decoder QA models, we treat QA as a *text generation task*:  
`Context + Question → Answer`

The system includes:
- ✅ **Automatic hyperparameter grid search** over LoRA rank, learning rate, target modules
- ✅ **Custom data preprocessing** for causal LM fine-tuning (prompt masking)
- ✅ **Training with Hugging Face `Trainer` + `PEFT`**
- ✅ **Evaluation with SQuAD metrics (F1, Exact Match)**
- ✅ **Interactive Plotly visualizations** of loss curves, parameter-performance tradeoffs
- ✅ **Generation strategy comparison** (greedy, top-k, nucleus, temperature)
- ✅ **Failure case analysis** to understand model limitations
