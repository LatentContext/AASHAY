"""Download the public BLOOM-1b1 weights (fp16 safetensors, 2.1 GB) and tokenizer into the Hugging Face cache, for the scale experiment (BLOOM-1b1 against OPT-350m).  No token is used or needed.
   python3 -I download_bloom_1b1.py"""
import time
from huggingface_hub import snapshot_download
t = time.time(); p = snapshot_download("bigscience/bloom-1b1", allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"], ignore_patterns=["onnx/*", "flax*", "pytorch_model.bin"])
print("downloaded to", p, f"in {time.time() - t:.0f}s")
