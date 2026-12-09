# %% [markdown]
# # Step 2b -- calibrate a duration-based decoding cap for Whisper (uses train_real ONLY, never the benchmark)
# Why: Whisper can fall into repetition loops ("7 8 6 7 8 6 ..." / "पर पर पर ...") that keep generating until the token limit,
# which inflates WER above 100%. A cap proportional to audio duration limits the damage WITHOUT looking at the benchmark
# references. K is calibrated on the 400-row `train_real` split: p99 of (reference tokens / second) x 1.5 safety margin.
# Output: decode_guard.json  (cite the numbers in the paper; apply the same guard to EVERY Whisper model)
#
# !pip install -q "datasets[audio]" transformers

# %%
import json
import numpy as np
from datasets import load_dataset, Audio
from transformers import WhisperTokenizer

REPO = "ai4bharat/Rural_Women_Bhojpuri"
tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3")      # multilingual vocab shared by large-v3 / medium
ds = load_dataset(REPO, split="train_real", streaming=True).cast_column("audio", Audio(decode=False))

rates, n = [], 0
for ex in ds:
    ntok = len(tok(ex["text"], add_special_tokens=False).input_ids)
    rates.append(ntok / max(float(ex["duration"]), 0.5))
    n += 1
r = np.array(rates)
K = float(np.percentile(r, 99) * 1.5)
guard = dict(source="train_real", n_utts=n, tokens_per_sec_median=float(np.median(r)),
             tokens_per_sec_p99=float(np.percentile(r, 99)), margin=1.5, tokens_per_sec_cap=K,
             cap_formula="max_new_tokens = min(440, int(duration_sec * tokens_per_sec_cap) + 10)")
json.dump(guard, open("decode_guard.json", "w"), indent=2)
print(json.dumps(guard, indent=2))
