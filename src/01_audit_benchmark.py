# %% [markdown]
# # Step 1 -- Dataset audit + pseudo-speaker blocks  (Gap 3: Bhojpuri ASR evaluation)
# Loads ONLY the 444-row `benchmark` split via streaming (no 34 GB download), saves 16 kHz wavs
# (needed for Step 3 inference, ~100-200 MB), drops the audio column, writes the metadata CSV and audit tables.
#
# Colab usage:   upload bhojpuri_norm.py + bhojpuri_lexicon.py next to this file (or into /content), then run all cells.

# %%
# !pip install -q "datasets[audio]" soundfile librosa pandas numpy

# %%
import os, re, json, unicodedata
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

from bhojpuri_norm import normalize_bhojpuri_tier1 as n1, NORMALIZER_VERSION, rules_fingerprint
from bhojpuri_lexicon import is_number_token, has_number_word

REPO = "ai4bharat/Rural_Women_Bhojpuri"   # (the dataset card's code snippet has a typo: "Rural__Women")
SPLIT = "benchmark"
OUT = "audit_outputs"
AUDIO_DIR = "audio/benchmark"
SAVE_AUDIO = True                          # needed for Step 3; set False for a metadata-only audit

# The benchmark's `task_name` column holds the 4 domains. Mapping is by keyword -> verify against the printed counts.
DOMAIN_KEYWORDS = [("financ", "finance"), ("health", "health"), ("govern", "governance"), ("agricult", "agriculture")]
BLOCK_KEYS = ["district", "age_group", "job_type", "qualification"]


def domain_from_task(task: str) -> str:
    t = str(task).lower()
    for kw, dom in DOMAIN_KEYWORDS:
        if kw in t:
            return dom
    return "UNKNOWN"


# %%
def load_benchmark(save_audio=SAVE_AUDIO):
    """Stream the benchmark split only. Returns a DataFrame WITHOUT the audio column."""
    from datasets import load_dataset, Audio
    import soundfile as sf
    ds = load_dataset(REPO, split=SPLIT, streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    os.makedirs(AUDIO_DIR, exist_ok=True)
    rows = []
    for idx, ex in enumerate(ds):
        uid = f"bm_{idx:04d}"
        a = ex.pop("audio")
        arr, sr = np.asarray(a["array"], dtype=np.float32), a["sampling_rate"]
        ex["utterance_id"] = uid
        ex["row_idx"] = idx
        ex["audio_dur_from_array"] = len(arr) / sr
        ex["audio_path"] = os.path.join(AUDIO_DIR, uid + ".wav") if save_audio else ""
        if save_audio:
            sf.write(ex["audio_path"], arr, sr)
        rows.append(ex)
    return pd.DataFrame(rows)


# %%
def build_meta(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["domain"] = df["task_name"].map(domain_from_task)
    df["reference"] = df["text"].astype(str)
    # pseudo-speaker blocks: consecutive rows with identical metadata tuple
    key = df[BLOCK_KEYS].astype(str).agg("|".join, axis=1)
    df["pseudo_speaker_id"] = (key != key.shift()).cumsum().map(lambda i: f"ps{i:03d}")
    df["n_tokens"] = df["reference"].map(lambda s: len(s.split()))
    df["has_number_word"] = df["reference"].map(has_number_word)
    df["has_repetition"] = df["reference"].map(lambda s: any(a == b for a, b in zip(s.split(), s.split()[1:])))
    return df


# %%
_LATIN = re.compile(r"[A-Za-z]")
_PUNCT = re.compile(r"[\u0964\u0965.,;:!?\"'()\[\]{}\-_/\\|*#@%&+=<>~`^]")
_NON_DEV = re.compile(r"[^\u0900-\u097F\s\u200c\u200d]")


def run_audit(df: pd.DataFrame, out=OUT):
    os.makedirs(out, exist_ok=True)
    logf = open(f"{out}/audit_report.txt", "w", encoding="utf-8")   # written line-by-line, so a crash keeps the partial report

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    P("=== normalizer", NORMALIZER_VERSION, "fingerprint", rules_fingerprint(), "===")
    P("rows:", len(df), "(expected 444 for the benchmark split)")
    P("\n-- task_name -> domain (VERIFY the mapping) --")
    P(df.groupby(["task_name", "domain"]).size().to_string())
    if (df.domain == "UNKNOWN").any():
        P("WARNING: some rows have domain UNKNOWN -> fix DOMAIN_KEYWORDS")

    # durations
    dur = df["duration"].astype(float)
    P("\n-- duration (s) --")
    P(f"total {dur.sum()/3600:.2f} h | mean {dur.mean():.2f} | median {dur.median():.2f} | min {dur.min():.2f} | max {dur.max():.2f}")
    if "audio_dur_from_array" in df:
        diff = (df["audio_dur_from_array"] - dur).abs()
        P(f"max |duration column - decoded array length| = {diff.max():.3f}s")
    P(df.groupby("domain")["duration"].agg(["count", "sum", "mean"]).round(2).to_string())

    # text characteristics
    txt = df["reference"]
    chk = pd.DataFrame({
        "latin": txt.map(lambda s: bool(_LATIN.search(s))),
        "punct": txt.map(lambda s: bool(_PUNCT.search(s))),
        "non_devanagari_char": txt.map(lambda s: bool(_NON_DEV.search(s))),
        "digit_char": txt.map(lambda s: any(c.isdigit() for c in s)),
        "not_nfc": txt.map(lambda s: unicodedata.normalize("NFC", s) != s),
        "empty": txt.map(lambda s: len(s.strip()) == 0),
        "changed_by_tier1": txt.map(lambda s: n1(s) != " ".join(s.split())),
    })
    P("\n-- text checks (number of utterances) --")
    P(chk.sum().to_string())
    chk.insert(0, "utterance_id", df["utterance_id"])
    chk.to_csv(f"{out}/text_checks.csv", index=False)

    # tokens / types
    toks = [t for s in txt for t in s.split()]
    vocab = Counter(toks)
    P("\n-- tokens / types --")
    P(f"tokens {len(toks)} | types {len(vocab)} | type/token {len(vocab)/max(len(toks),1):.3f}")
    ntok_norm = [t for s in txt for t in n1(s).split()]
    P(f"types after Tier-1 normalisation: {len(set(ntok_norm))}  (shrink = {len(vocab)-len(set(ntok_norm))} spelling types folded)")
    g = df.groupby("domain").agg(utts=("utterance_id", "count"), tokens=("n_tokens", "sum"))
    g["types"] = [len({t for s in df[df.domain == d].reference for t in s.split()}) for d in g.index]
    P(g.to_string())

    # number words / repetitions
    P("\n-- number-word utterances --")
    nn = df.groupby("domain")["has_number_word"].agg(["sum", "count"])
    nn["pct"] = (100 * nn["sum"] / nn["count"]).round(1)
    P(nn.to_string())
    P(f"overall: {int(df.has_number_word.sum())}/{len(df)}")
    P("\n-- immediate verbatim repetitions (w w) --")
    rr = df.groupby("domain")["has_repetition"].agg(["sum", "count"])
    P(rr.to_string())
    rep_rows = []
    for r in df[df.has_repetition].itertuples():
        w = r.reference.split()
        for a, b in zip(w, w[1:]):
            if a == b:
                rep_rows.append((r.utterance_id, r.domain, a))
    rc = Counter(x[2] for x in rep_rows)
    P("most repeated tokens:", rc.most_common(10))

    # pseudo-speakers
    bs = df.groupby("pseudo_speaker_id").agg(n=("utterance_id", "count"), district=("district", "first"),
                                             age=("age_group", "first"), job=("job_type", "first"),
                                             qual=("qualification", "first"), domains=("domain", lambda x: ",".join(sorted(set(x)))))
    P("\n-- pseudo-speaker blocks --")
    P(f"{len(bs)} blocks | size min {bs.n.min()} / median {bs.n.median()} / max {bs.n.max()}")
    P(f"blocks with only 1 utterance: {(bs.n == 1).sum()}  (bootstrap level-2 is degenerate for these)")
    P("districts:", df.district.value_counts().to_dict())
    P("age_group:", df.age_group.value_counts().to_dict())
    bs.to_csv(f"{out}/pseudo_speaker_blocks.csv")
    for c in ["speaker_id", "prompt_text"]:
        if c in df:
            P(f"column {c}: non-null = {df[c].notna().sum()}")
    P("CAVEAT: blocks are an inferred proxy for speakers; the same real speaker may span several blocks "
      "and one block may mix speakers. Say so in the paper.")

    # ---------- candidates for the variant lattice (review by hand, then FREEZE) ----------
    cand = []
    # (1) split/fused: adjacent pair (a,b) whose concatenation exists as a token elsewhere
    pair_ct = Counter()
    for s in txt:
        w = n1(s).split()
        for a, b in zip(w, w[1:]):
            pair_ct[(a, b)] += 1
    nvocab = Counter(ntok_norm)
    for (a, b), c in pair_ct.items():
        if a + b in nvocab:
            cand.append(dict(type="split_fused", form1=f"{a} {b}", form2=a + b, count1=c, count2=nvocab[a + b]))
    # (2) consonant-skeleton groups: same consonants, different vowel marks/nasals -> possible variants
    def skeleton(w):
        return "".join(ch for ch in unicodedata.normalize("NFC", w) if unicodedata.category(ch) not in ("Mn", "Mc"))
    grp = defaultdict(list)
    for w, c in nvocab.items():
        grp[skeleton(w)].append((w, c))
    for sk, items in grp.items():
        if len(items) > 1 and len(sk) >= 2:
            cand.append(dict(type="skeleton_group", form1=" | ".join(f"{w}({c})" for w, c in sorted(items, key=lambda x: -x[1])),
                             form2="", count1=sum(c for _, c in items), count2=""))
    # (3) number-ish tokens inside finance that the lexicon does not know yet
    fin_unknown = Counter(t for s in df[df.domain == "finance"].reference for t in n1(s).split() if not is_number_token(t))
    pd.DataFrame(cand).sort_values(["type", "count1"], ascending=[True, False]).to_csv(f"{out}/variant_candidates.csv", index=False)
    P(f"\nvariant candidates written: {len(cand)} rows -> {out}/variant_candidates.csv")
    P("top NON-number tokens in finance utterances (scan for number spellings missing from bhojpuri_lexicon.py):")
    P(", ".join(f"{w}({c})" for w, c in fin_unknown.most_common(60)))

    vocab_df = pd.DataFrame(sorted(vocab.items(), key=lambda x: -x[1]), columns=["token", "count"])
    vocab_df["tier1"] = vocab_df.token.map(n1)
    vocab_df["is_number"] = vocab_df.token.map(is_number_token)
    vocab_df.to_csv(f"{out}/vocab.csv", index=False)

    logf.close()
    return bs


# %%
if __name__ == "__main__":
    raw = load_benchmark()
    meta = build_meta(raw)
    os.makedirs(OUT, exist_ok=True)
    meta.drop(columns=[c for c in ["audio"] if c in meta]).to_csv("sruti_benchmark_meta.csv", index=False)
    run_audit(meta)
    print("\nSaved: sruti_benchmark_meta.csv, audit_outputs/*, audio/benchmark/*.wav")
    # Step 3 input skeleton (reference side):
    meta[["utterance_id", "domain", "pseudo_speaker_id", "reference", "audio_path"]].to_csv("benchmark_refs.csv", index=False)
