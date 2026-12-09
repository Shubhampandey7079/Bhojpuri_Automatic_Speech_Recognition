# %% [markdown]
# # Step 3 -- Multi-model inference on the 444 benchmark utterances
# Input : benchmark_refs.csv + audio/benchmark/*.wav   (made by 01_audit_benchmark.py)
# Output: preds/<model_name>.csv  with  utterance_id, pseudo_speaker_id, domain, reference, hypothesis
#         preds/<model_name>.meta.json  (exact settings used -> cite in the paper)
#
# Already-finished models are skipped, so you can add models one at a time.
#
# STATUS OF ADAPTERS
#   whisper-*        : run and tested in Colab (your run).
#   indicconformer   : written from the model card usage; NOT run by me. Model is gated -> accept conditions on its
#                      HF page and log in (huggingface_hub.login()). Bhojpuri is not one of its 22 official languages,
#                      so Hindi ("hi") is used as proxy (same reasoning as Whisper) -> say so in the paper.
#   omniasr          : written from the repo README usage; NOT run by me. Needs `pip install omnilingual-asr`
#                      (fairseq2 -> may clash with Colab's torch): run it in a FRESH runtime, models one by one.
#   SRUTI            : no adapter yet (need the checkpoint + loader from the dataset's HF collection / paper).
# For every model: check license + whether its training data could include this benchmark (leakage) and write it down.

# %%
# !pip install -q transformers accelerate soundfile librosa torch

# %%
import os, time, json
import numpy as np, pandas as pd, soundfile as sf, torch

REFS = "benchmark_refs.csv"
PRED_DIR = "preds"
BATCH = 8
DEVICE = 0 if torch.cuda.is_available() else -1
DTYPE = torch.float16 if DEVICE == 0 else torch.float32
from tqdm.auto import tqdm

MODELS = {
    "whisper-large-v3":       dict(kind="whisper", hf_id="openai/whisper-large-v3", language="hi"),
    "whisper-medium":         dict(kind="whisper", hf_id="openai/whisper-medium", language="hi"),
    "whisper-large-v3-turbo": dict(kind="whisper", hf_id="openai/whisper-large-v3-turbo", language="hi"),
    # same models + duration-based max_new_tokens cap from decode_guard.json (run 02_calibrate_decode_cap.py first)
    "whisper-large-v3-guard": dict(kind="whisper", hf_id="openai/whisper-large-v3", language="hi", guard=True),
    "whisper-medium-guard":   dict(kind="whisper", hf_id="openai/whisper-medium", language="hi", guard=True),
    "indicconformer-600m":    dict(kind="indicconformer", hf_id="ai4bharat/indic-conformer-600m-multilingual", language="hi", decoder="ctc"),
    "omniasr-ctc-300m":       dict(kind="omniasr", model_card="omniASR_CTC_300M", lang="bho_Deva"),
    "omniasr-llm-300m":       dict(kind="omniasr", model_card="omniASR_LLM_300M", lang="bho_Deva"),
}
# Pick which ones to run now (edit this list):
RUN = ["whisper-large-v3", "whisper-medium"]


def load_audio(path):
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    assert sr == 16000, f"{path}: expected 16 kHz, got {sr}"
    return a


def transcribe_whisper(cfg, audio_list):
    from transformers import pipeline
    pipe = pipeline("automatic-speech-recognition", model=cfg["hf_id"], torch_dtype=DTYPE, device=DEVICE)
    gen = dict(language=cfg["language"], task="transcribe", num_beams=1, do_sample=False)  # greedy, deterministic
    outs = []
    if cfg.get("guard"):
        K = json.load(open("decode_guard.json"))["tokens_per_sec_cap"]
        for a in tqdm(audio_list, desc=cfg["hf_id"] + " (guard)"):   # one by one: each clip gets its own duration-based cap
            cap = int(min(440, len(a) / 16000 * K + 10))
            r = pipe({"raw": a, "sampling_rate": 16000}, generate_kwargs=dict(gen, max_new_tokens=cap))
            outs.append(r["text"].strip())
    else:
        for i in tqdm(range(0, len(audio_list), BATCH), desc=cfg["hf_id"]):
            chunk = [{"raw": a, "sampling_rate": 16000} for a in audio_list[i:i + BATCH]]
            res = pipe(chunk, batch_size=BATCH, generate_kwargs=gen)
            outs += [r["text"].strip() for r in (res if isinstance(res, list) else [res])]
    del pipe
    torch.cuda.empty_cache()
    return outs


def transcribe_indicconformer(cfg, audio_list):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(cfg["hf_id"], trust_remote_code=True)
    dev = "cuda" if DEVICE == 0 else "cpu"
    try:
        model = model.to(dev)
    except Exception as e:
        print("could not move model to", dev, "->", e)
        dev = "cpu"
    outs = []
    for a in audio_list:
        wav = torch.from_numpy(a).unsqueeze(0).to(dev)           # [1, T] mono 16 kHz
        with torch.no_grad():
            out = model(wav, cfg["language"], cfg["decoder"])     # usage per model card: model(wav, "hi", "ctc")
        outs.append(str(out).strip())
    del model
    torch.cuda.empty_cache()
    return outs


def transcribe_omniasr(cfg, audio_list):
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    try:
        from omnilingual_asr.models.wav2vec2_llama.lang_ids import supported_langs
        if cfg["lang"] not in supported_langs:
            raise RuntimeError(f'{cfg["lang"]} not in supported_langs -> check the exact Bhojpuri code before reporting')
    except ImportError:
        print("WARNING: could not import supported_langs; language code unchecked")
    pipe = ASRInferencePipeline(model_card=cfg["model_card"])
    outs = []
    for i in range(0, len(audio_list), BATCH):
        chunk = [{"waveform": a, "sample_rate": 16000} for a in audio_list[i:i + BATCH]]
        res = pipe.transcribe(chunk, lang=[cfg["lang"]] * len(chunk), batch_size=BATCH)
        outs += [str(r).strip() for r in res]
    return outs


ADAPTERS = {"whisper": transcribe_whisper, "indicconformer": transcribe_indicconformer, "omniasr": transcribe_omniasr}

# %%
if __name__ == "__main__":
    print("device:", "GPU " + torch.cuda.get_device_name(0) if DEVICE == 0 else "CPU", "| models to run:", RUN, flush=True)
    if DEVICE == -1 and not os.environ.get("ALLOW_CPU"):
        raise SystemExit("GPU nahi mila. Colab: Runtime -> Change runtime type -> T4 GPU -> Save, phir ye cell dobara chalao. "
                         "(CPU par large-v3 ghanton lagta hai; fir bhi chalana ho to ALLOW_CPU=1 set karo.)")
    os.makedirs(PRED_DIR, exist_ok=True)
    refs = pd.read_csv(REFS)
    audio = [load_audio(p) for p in refs.audio_path]
    for name in RUN:
        cfg = MODELS[name]
        out_path = f"{PRED_DIR}/{name}.csv"
        if os.path.exists(out_path):
            print("skip (exists):", name); continue
        t0 = time.time()
        hyp = ADAPTERS[cfg["kind"]](cfg, audio)
        assert len(hyp) == len(refs), f"{name}: got {len(hyp)} outputs for {len(refs)} utterances"
        d = refs[["utterance_id", "pseudo_speaker_id", "domain", "reference"]].copy()
        d["hypothesis"] = hyp
        d.to_csv(out_path, index=False)
        meta = dict(model=name, **{k: v for k, v in cfg.items() if k != "guard"}, seconds=round(time.time() - t0, 1), n=len(d), decoding="greedy/default",
                guard=(json.load(open("decode_guard.json")) if cfg.get("guard") else None))
        json.dump(meta, open(f"{PRED_DIR}/{name}.meta.json", "w"), ensure_ascii=False)
        print(name, "done in", meta["seconds"], "s")
