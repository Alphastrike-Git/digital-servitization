# Qwen2.5-3B 数字服务化句级分类器（白穗）复现包

Binary sentence-level classifier for Chinese listed-company annual-report sentences:

- `1`: the sentence describes the firm providing digital services to external customers;
- `0`: otherwise.

This repository contains the original Qwen2.5-3B LoRA/QLoRA adapter ("白穗"), scoring and evaluation scripts, and the original Qwen training script. The labelled training data `data_v3` is not redistributed in this repository.

## 1. Included files

| Path | Description |
|---|---|
| `qwen3b_v3_adapter/` | Original Qwen2.5-3B adapter (`adapter_model.safetensors` + config + tokenizer) |
| `train_qwen_cls.py` | Original training script used to produce the reported Qwen2.5-3B model |
| `metrics.py` | Original metrics helpers (`summarize`, `compute_metrics`) |
| `score_full_corpus.py` | Batch scoring for parquet corpus (`sent_id, code, year, text`) |
| `score_text_xz.py` | Batch scoring for compressed one-sentence-per-line corpus |
| `eval_adapter_csv.py` | Evaluate an adapter on a labelled CSV (`text, score`) |
| `download_qwen3b.py` | ModelScope download helper for `Qwen/Qwen2.5-3B-Instruct` |
| `scores_2016_2025.parquet` | Original sentence-level probabilities for 2016–2025 (632,576 rows: `sent_id, code, year, p`) |
| `original_validity_1ep.json` | Original reported metrics and validity checks |
| `requirements.txt` | Python dependencies matching the verified environment |

Base model weights and the labelled training data `data_v3` are not included. Download `Qwen/Qwen2.5-3B-Instruct` from ModelScope or Hugging Face. `original_validity_1ep.json` records the original test metrics and split sizes; `eval_adapter_csv.py` can evaluate the adapter on any labelled CSV with `text` and `score` columns.

## 2. Adapter identity

- File: `qwen3b_v3_adapter/adapter_model.safetensors`
- SHA-256: `fc3dcd95dc45344ce5e750fa8cc091c93f7c45086c8b2cc19ddac803841ab3c8`
- LoRA: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targets `q_proj/k_proj/v_proj/o_proj`, `modules_to_save=["score"]`
- Base: `Qwen/Qwen2.5-3B-Instruct`
- Quantization/training: 4-bit NF4 QLoRA, bf16 compute, 1 epoch, lr `2e-4`, warmup `30`, batch `4` × accumulation `4`, max length `256`, seed `42`, balanced class weights `[0.5671, 4.2239]`.

## 3. Reported test-set performance

Original `data_v3/test.csv`: 2,515 sentences, 305 positives (12.13%). Threshold = 0.5.

| Metric | Reported |
|---|---:|
| Cohen's κ | 0.7401 |
| Accuracy | 94.16% |
| macro-F1 | 87.00% |
| Positive precision | 72.97% |
| Positive recall | 82.30% |

Re-evaluating the original adapter in this package with `transformers==4.46.3` and 4-bit inference gave κ=0.7373, precision=72.54%, recall=82.30% (TP=251, FP=95, FN=54, TN=2115); the small difference from the reported κ=0.7401 is within the documented 1–2 sentence 4-bit nondeterminism.

## 4. Environment

Verified environment:

- GPU: NVIDIA RTX 4080 SUPER 32GB (any >=12GB GPU is usable for 3B QLoRA)
- Python 3.12
- PyTorch 2.8.0 + CUDA 12.8 (or PyTorch 2.4 + CUDA 12.1)
- `transformers==4.46.3`
- `peft==0.22.0`
- `bitsandbytes==0.51.0`
- `datasets==2.21.0`
- `huggingface_hub==0.25.2`
- `scikit-learn`, `pandas`, `numpy`, `modelscope`

Do not use transformers 5.x for this adapter: it triggers a `kernels-community/rotary` trust/remote-code error in the tested environment.

```bash
pip install -r requirements.txt
python download_qwen3b.py
# prints MODEL_DIR, e.g. /root/autodl-tmp/models/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master
```

## 5. Reproduce test metrics

```bash
python eval_adapter_csv.py \
  --base /path/to/Qwen2.5-3B-Instruct \
  --adapter qwen3b_v3_adapter \
  --csv data_v3/test.csv
```

## 6. Score a new sentence corpus

Input parquet must contain at least `sent_id, code, year, text`:

```bash
python score_full_corpus.py \
  --base /path/to/Qwen2.5-3B-Instruct \
  --adapter qwen3b_v3_adapter \
  --input /path/to/mda_2006.parquet \
  --output /path/to/scores_2006.parquet
```

The script is resumable (writes `.partial.npy` and `.status.json`). For each sentence it outputs the positive-class probability `p`.

## 7. Retraining from scratch (optional)

The reported model was trained with `train_qwen_cls.py`, not with the simplified GitHub training scripts. Use the original script for exact reproduction:

```bash
python train_qwen_cls.py \
  --data_dir data_v3 \
  --model_dir /path/to/Qwen2.5-3B-Instruct \
  --num_labels 2 \
  --max_len 256 \
  --batch 4 --accum 4 --epochs 1 --lr 2e-4 \
  --warmup_steps 30 --seed 42 --class_weights balanced --loss ce \
  --load_4bit --lora_r 16 --lora_alpha 32 --lora_targets qkvo
```

`train_lora_cls.py` and `train_qlora_4bit.py` are earlier simplified scripts retained for reference; they do not reproduce the exact reported metrics and should not be used as the primary reproduction path.

## 8. Acknowledgements

感谢以下模型与工具对本项目的支持：

- DeepSeek：在本项目的数据分析、代码实现与论文修改过程中提供了协助。
- Qwen（通义千问）：Qwen2.5-3B-Instruct 是白穗句级数字服务化分类器的基础模型，小模型与开源生态对科研提供了重要支持。
- Kimi：在本项目的文献梳理、思路讨论与论文修改过程中提供了协助。

## 9. Notes on data leakage

The original `data_v3` train/val/test splits (kept by the authors, not redistributed here) are isolated by enterprise and text; enterprise overlap between splits is 0, identical-text overlap is 0. Test-set precision/recall are on the keyword-enriched pool (12.13% positive), not the full-corpus prevalence.
