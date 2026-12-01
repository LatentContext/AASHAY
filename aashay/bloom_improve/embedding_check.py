"""Is BLOOM-560m's start symbol <s> an untrained token?  Norm of its input embedding against the unused <unk> and against </s>, and where it ranks among the 250,880 tokens.  CPU only.
   python3 -I embedding_check.py   ->  results/bloom_start_token_embedding_check.json"""
import json, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
tk = AutoTokenizer.from_pretrained("bigscience/bloom-560m"); m = AutoModelForCausalLM.from_pretrained("bigscience/bloom-560m", torch_dtype=torch.float32); E = m.transformer.word_embeddings.weight.detach(); n = E.norm(dim=1)
ids = {t: tk.convert_tokens_to_ids(t) for t in ("<unk>", "<s>", "</s>", "<pad>")}
out = {"model": "bigscience/bloom-560m", "tokens": int(n.numel()), "ids": ids, "norm": {t: round(n[i].item(), 4) for t, i in ids.items()}, "median_norm": round(n.median().item(), 4), "p5_p95": [round(n.quantile(0.05).item(), 4), round(n.quantile(0.95).item(), 4)],
       "rank_by_norm_0_is_smallest": {t: int((n < n[i]).sum()) for t, i in ids.items()}, "cosine_with_eos": {t: round(torch.nn.functional.cosine_similarity(E[i], E[ids["</s>"]], dim=0).item(), 4) for t, i in ids.items()}}
json.dump(out, open(f"{RES}/bloom_start_token_embedding_check.json", "w"), indent=1); print(json.dumps(out))
