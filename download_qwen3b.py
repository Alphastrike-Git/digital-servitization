from modelscope import snapshot_download

p = snapshot_download("Qwen/Qwen2.5-3B-Instruct", cache_dir="/root/autodl-tmp/models")
print("MODEL_DIR", p, flush=True)
