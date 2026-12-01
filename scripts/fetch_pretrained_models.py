"""Downloads the pretrained base models of AASHAY at the exact revisions used for the reported results (Hugging Face Hub, public models).
  python3 scripts/fetch_pretrained_models.py            # the runtime models of pretrained/ (about 3.5 GB; the folder pretrained/ already holds them)
  python3 scripts/fetch_pretrained_models.py --all      # also the models of earlier experiments and controls
  python3 scripts/fetch_pretrained_models.py --list     # show what would be fetched
Files go to the normal Hugging Face cache (HF_HOME) so every script finds them by name.  Needs network access once; everything runs offline afterwards.
Licences stay those of the model authors (BLOOM: BigScience RAIL; OPT: Meta OPT licence; Qwen2.5-0.5B: Apache-2.0; Whisper, Vocos: MIT) - see MODELS.md."""
import argparse, sys

# (repo id, revision used for our results, role, needed for the app / final experiments)
MODELS = [
    ("bigscience/bloom-560m", "ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971", "base language model of the proposed system (LoRA adapters are applied to it)", True),
    ("facebook/opt-350m", "08ab08cc4b72ff5593870b5d527cf4230323703c", "English baseline model (frozen and fine-tuned), OPT control", True),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "sentence generator of the app (grammar engine)", True),
    ("charactr/vocos-mel-24khz", "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21", "vocoder of the speech engine", True),
    ("facebook/opt-125m", "1f9886ce095904096e22b0f4d9e7ba932fa7df2a", "reference smaller model", False),
    ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1", "larger generator used for synthetic English text", False),
    ("facebook/nllb-200-distilled-600M", "a3e77be725cf30383f1faeb8d2f0b0ea98ac554e", "machine translation used to build and check data and labels", False),
    ("bigscience/bloom-1b1", "eb3dd7399312f5f94fd13f41d2f318117d3eb1e4", "scale-up gate", False),
    ("google/byt5-small", "68377bdc18a2ffec8a0533fef03b1c513a4dd49d", "byte-level control", False),
    ("google/mt5-small", "73fb5dbe4756edadc8fbe8c769b0a109493acf7a", "earlier experiments", False),
    ("google/flan-t5-small", "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab", "earlier experiments", False),
    ("facebook/xglm-564M", "f3059f01b98ccc877c673149e0178c0e957660f9", "earlier experiments (tokenizer)", False),
    ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "sentence similarity in the evaluation", False),
    ("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478", "speech recognition for the evaluation", False),
    ("nvidia/stt_en_fastconformer_ctc_large", "5a84a7a3bee8d9bd414c6719ddfea7bc723e3961", "English speech recognition for the evaluation", False),
    ("facebook/hubert-base-ls960", "af46f65f540dc3ca7aa59f46c6c3d5dbb4374fa8", "speech features for the evaluation", False),
]
# not pinned here (not in our cache listing): the IndicF5 speech checkpoint (ai4bharat/IndicF5, see INDICF5_LOCAL_SETUP.md) and the local Whisper-turbo used by the app's speech input (openai/whisper-large-v3-turbo)
UNPINNED = [("ai4bharat/IndicF5", "speech engine checkpoint, goes to AI4Bharat-Indic-TTS/checkpoint (INDICF5_LOCAL_SETUP.md)"), ("openai/whisper-large-v3-turbo", "local speech input, goes to .runtime/asr/whisper-turbo")]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--all", action="store_true"); ap.add_argument("--list", action="store_true"); a = ap.parse_args()
    todo = [m for m in MODELS if a.all or m[3]]
    for repo, rev, role, _ in todo: print(f"{repo:44s} {rev[:10]}  {role}")
    for repo, role in UNPINNED: print(f"{repo:44s} (latest)     {role}")
    if a.list: return
    from huggingface_hub import snapshot_download
    for repo, rev, role, _ in todo:
        print("fetching", repo, rev[:10], flush=True)
        snapshot_download(repo_id=repo, revision=rev, allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.bin", "*.py", "merges.txt", "vocab*"])
    print("done; fetch the two unpinned ones by hand (see the notes above)")

if __name__ == "__main__":
    sys.exit(main())
