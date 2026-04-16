# LLM Fine-Tuning for Macroeconomic Topic Classification

Fine-tuning an open-weight LLM to classify central bank communication sentences into macroeconomic topic categories using **QLoRA**, reducing invalid output rate from 4.67% → 0% and improving classification accuracy by 9 percentage points.

**Base Model**: Qwen/Qwen2.5-3B-Instruct  
**Stack**: Python · PyTorch · HuggingFace · QLoRA (PEFT) · scikit-learn

---

## Problem

Off-the-shelf LLMs applied to domain-specific classification tasks suffer from output formatting inconsistencies — the model generates text that doesn't match any valid label, producing unusable predictions. Applied to central bank communication sentences, the base Qwen2.5-3B-Instruct model produced an **UNKNOWN rate of 4.67%** and accuracy of 55.67% in zero-shot setting.

**Goal**: Fine-tune the model on labelled central bank communication data to improve topic classification accuracy and eliminate invalid label generation.

---

## Results

| Model | Accuracy | Macro-F1 | UNKNOWN Rate |
|-------|----------|----------|--------------|
| Base model (zero-shot) | 0.5567 | 0.5516 | 4.67% |
| **QLoRA Fine-Tuned** | **0.6467** | **0.5691** | **0.00%** |

- **+9.0pp accuracy** improvement over zero-shot baseline
- **UNKNOWN rate eliminated** — model reliably produces valid labels after fine-tuning
- Modest Macro-F1 gain (+1.75pp) reflects remaining class imbalance across minority topics

---

## Approach

### Task Framing
Rather than attaching a classification head, the task is framed as **instruction-following text generation** — the model is prompted to generate exactly one valid topic label from a structured instruction prompt. This leverages the model's existing instruction-tuning alignment and allows zero-shot and fine-tuned performance to be compared under identical conditions.

### Why QLoRA
QLoRA loads the pretrained backbone in **4-bit quantized format** and trains only low-rank adapter matrices (LoRA), significantly reducing GPU memory requirements versus full fine-tuning. This enabled systematic hyperparameter exploration within practical resource constraints (RTX 3090).

### Dataset
**Central Bank Communications dataset** (`aufklarer/central-bank-communications`) — English sentences from central bank publications, filtered to the **top-9 most frequent topic categories** to ensure sufficient training examples per class and stable evaluation.

| Split | Size |
|-------|------|
| Train | 10,000 |
| Validation | 1,000 |
| Test | 1,000 |

Stratified 80/10/10 split preserving class distribution across all three sets.

---

## Hyperparameter Sweep

A two-stage sweep was run on a stratified subset (2,000 train / 200 validation) to identify the optimal configuration efficiently.

**Stage 1 — Coarse search** (3 configurations varying learning rate and LoRA rank):

| Config | Val Macro-F1 | Val Accuracy | UNKNOWN |
|--------|-------------|--------------|---------|
| lr=1e-5, r=8, 2 epochs | **0.575** | 0.660 | 0.013 |
| lr=1e-4, r=8, 2 epochs | 0.512 | 0.641 | 0.020 |
| lr=5e-5, r=16, 2 epochs | 0.541 | 0.697 | 0.010 |

**Stage 2 — Local refinement** around best Stage 1 config (lr scaling ±40%, +1 epoch):
- Scaling learning rate down degraded performance
- Scaling learning rate up did not improve Macro-F1
- Extending to 3 epochs caused generation collapse (UNKNOWN rate = 1.0)

**Final configuration selected**: `lr=1e-5, r=8, epochs=2`

> Macro-F1 was prioritised over validation loss for model selection — lower loss did not consistently correspond to better balanced multi-class performance under class imbalance.

---

## Training

Final adapter trained on full 10,000-sample training set with validation monitoring:
- Training loss: ~3.01 → ~0.70 across 2 epochs
- Validation loss plateaued at ~0.724 after ~step 800, indicating convergence
- `load_best_model_at_end=True` with checkpoint saving every 100 steps

**LoRA configuration**:
```
r = 8
lora_alpha = 16
lora_dropout = 0.05
target_modules = [q_proj, k_proj, v_proj, o_proj, up_proj, down_proj, gate_proj]
```

---

## Per-Class Performance

The fine-tuned model performs strongly on topics with distinctive terminology:
- `mp_exchange_rate` — F1 ≈ 0.86
- `mp_inflation` — F1 ≈ 0.84
- `mp_labor_market` — F1 ≈ 0.74
- `mp_economic_activity` — F1 ≈ 0.71

Weaker performance on semantically overlapping categories:
- `financial_stability` — F1 ≈ 0.11
- `governance` — F1 ≈ 0.22
- `mp_credit` — F1 ≈ 0.34

Confusion matrix shows many `financial_stability` and `governance` instances misclassified as `mp_economic_activity`, reflecting semantic overlap in macroeconomic policy language.

---

## Evaluation Metrics

- **Accuracy** — overall proportion of correctly classified sentences
- **Macro-F1** — F1 averaged equally across all classes, ensuring minority topics contribute equally; used as primary selection metric during hyperparameter sweep
- **UNKNOWN rate** — proportion of outputs that did not match any valid label; captures generation reliability specific to instruction-style classification

---

## Setup

```bash
pip install torch transformers datasets peft trl bitsandbytes evaluate scikit-learn pandas numpy matplotlib
```

Set your HuggingFace token for model access:
```bash
export HF_TOKEN=your_token_here
```

Run the notebook:
```bash
jupyter notebook SereneCheng_Assignment1_CS614_Notebook.ipynb
```

**Hardware used**: NVIDIA GeForce RTX 3090 (24GB VRAM)

---

## Limitations

- **Class imbalance** — minority topics such as `financial_stability` and `governance` remain challenging; improvements would require oversampling or class-weighted loss
- **Semantic overlap** — central bank language often blurs boundaries between economically related topics, limiting per-class F1 on overlapping categories
- **Generative classification sensitivity** — predictions must exactly match predefined label strings; minor formatting variations produce UNKNOWN outputs in the base model
- **Dataset scope** — restricted to top-9 topics; extending to rare categories would require additional data and training stability measures
