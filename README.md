# Qwen2.5-3B LoRA / 4-bit QLoRA for Chinese Digital-Servitization Sentence Classification

Binary sentence-level classifier for Chinese listed-company annual-report sentences:

- `1`: the sentence describes the firm providing digital services to external customers
- `0`: otherwise

## Files

- `train_lora_cls.py`: Qwen2.5-3B bf16 LoRA training (Trainer + PEFT).
- `train_qlora_4bit.py`: same training pipeline with optional 4-bit nf4 QLoRA (`--load_in_4bit`), suitable for a 6GB GPU.
- `eval_adapter_csv.py`: evaluate a saved LoRA adapter on a labeled CSV.
- `metrics.py`: metrics used by the training script.
- `download_qwen3b.py`: ModelScope download helper for `Qwen/Qwen2.5-3B-Instruct`.
- `requirements.txt`.

## Model / training configuration (paper setting)

- Base model: `Qwen/Qwen2.5-3B-Instruct`
- Task: binary sequence classification (`AutoModelForSequenceClassification`, `num_labels=2`)
- LoRA: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `task_type="SEQ_CLS"`, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`, `modules_to_save=["score"]`
- Loading: 4-bit nf4 QLoRA, compute dtype bfloat16 (or bf16 LoRA without `--load_in_4bit`)
- Optimizer: AdamW, learning rate `2e-4`, warmup `30` steps, weight decay `0`, linear decay
- Effective batch size `16` (batch `4` x gradient accumulation `4`), epochs `1`, max_len `256`, seed `42`
- Class imbalance: balanced class weights
- Fixed threshold `0.5`; no test-set threshold tuning
- Split files: `train.csv`, `val.csv`, `test.csv` with columns `text` and `score` (0/1)

## Usage

```bash
python train_qlora_4bit.py   --model_dir path/to/Qwen2.5-3B-Instruct   --data_dir path/to/data_dir   --out_dir outputs/qwen3b_qlora   --epochs 1 --lr 2e-4 --batch 4 --accum 4 --max_len 256 --warmup 30 --seed 42   --load_in_4bit
```

Outputs: `adapter/`, `metrics.json`, `val_probs.npy`, `test_probs.npy`, `test_pred.csv`.

Evaluate a saved adapter:

```bash
python eval_adapter_csv.py --base path/to/Qwen2.5-3B-Instruct --adapter path/to/adapter --csv path/to/labeled.csv
```

Data and model weights are not included in this repository.
