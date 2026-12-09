"""
bhojpuri_eval.py -- Side-by-side scoring + speaker-grouped bootstrap + rank stability + taxonomy
=================================================================================================
Input  : prediction CSV(s) with columns
            utterance_id, pseudo_speaker_id, domain, reference, hypothesis   [+ optional: model]
         (one CSV per model -> model name = file stem;  or one CSV with a `model` column)
Output : <out>/summary_metrics.csv     A / B / C WER (+CER) with 95% two-level bootstrap CI + ranks
         <out>/kendall_tau.csv         tau(A,B), tau(A,C), tau(B,C) with bootstrap CI
         <out>/slices.csv              per domain and number-word vs no-number-word
         <out>/taxonomy_by_model.csv   WER_A decomposed into taxonomy buckets (sums exactly to WER_A)
         <out>/taxonomy_tokens.csv     every mismatching block with its bucket (for manual review)
         <out>/qualitative_examples.csv utterances where metric choice changes the error most

Conditions
    A  Raw WER/CER      : jiwer, whitespace trim only
    B  Rule-normalised  : jiwer after frozen Tier-1 normaliser on BOTH sides
    C  Lattice OIWER    : own DP aligner (below) with zero-cost equivalences for
                          (i)  words in the same lattice class (variant_lattice.json)
                          (ii) split/fused forms (concatenation of up to 3 tokens == 1 token)
       NOTE: this is a self-contained implementation so the logic is auditable and does not
       depend on an external package's API. If you want to cross-check against the Voice of
       India `voi_oiwer` tool, run it on the same CSV and report both.

Usage
    python bhojpuri_eval.py --pred preds/*.csv --lattice variant_lattice.json --out results/ --B 2000
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

try:
    import jiwer
except ImportError:  # pragma: no cover
    sys.exit("pip install jiwer")

from scipy.stats import kendalltau

from bhojpuri_norm import normalize_bhojpuri_tier1 as n1, vowel_length_key, NORMALIZER_VERSION, rules_fingerprint
from bhojpuri_lexicon import is_number_token, has_number_word

DOMAINS = ["agriculture", "finance", "governance", "health"]
BUCKETS = [
    "orthographic",            # (a) pure spelling variance  (Tier-1 foldable or lattice 'orthographic')
    "split_fusion",            # (b)
    "dialect_pronunciation",   # (c)  lattice 'dialect'  OR  heuristic candidate (flagged)
    "lexical",                 # (d)  lattice 'lexical'
    "repetition_disfluency",   # (e)
    "number_digit_format",     # (f1) reference = spoken number words, hypothesis = digits (format mismatch, not mishearing)
    "number_word_error",       # (f2) number-word mis-recognised / dropped / inserted
    "domain_term_error",       # (f3) domain term (bank, scheme, crop ...) mis-recognised
    "tier2_vowel_length",      # diagnostic: short/long vowel pair, NOT merged in scoring
    "other_true_error",        # everything else = genuine recognition error
]


# =====================================================================================
# Lattice
# =====================================================================================
class Lattice:
    def __init__(self, path=None):
        self.word2cls, self.cls_cat = {}, {}
        self.domain_terms = defaultdict(set)
        self.version = "none"
        if path:
            d = json.load(open(path, encoding="utf-8"))
            self.version = d.get("version", "?")
            for c in d["classes"]:
                self.cls_cat[c["id"]] = c["category"]
                for w in c["words"]:
                    self.word2cls[n1(w)] = c["id"]
            for dom, ws in d.get("domain_terms", {}).items():
                self.domain_terms[dom] = {n1(w) for w in ws}

    def equiv(self, a, b):
        if a == b:
            return True
        ca, cb = self.word2cls.get(a), self.word2cls.get(b)
        return ca is not None and ca == cb

    def category(self, a, b):
        c = self.word2cls.get(a)
        return self.cls_cat.get(c) if c is not None and c == self.word2cls.get(b) else None


# =====================================================================================
# Condition C: lattice-aware edit distance (counts only)
# =====================================================================================
def lattice_errors(ref_tokens, hyp_tokens, lat: Lattice, max_span=3):
    m, n = len(ref_tokens), len(hyp_tokens)
    INF = 10 ** 9
    D = [[INF] * (n + 1) for _ in range(m + 1)]
    D[0][0] = 0
    for i in range(m + 1):
        for j in range(n + 1):
            cur = D[i][j]
            if cur >= INF:
                continue
            if i < m and j < n:  # match / sub
                c = 0 if lat.equiv(ref_tokens[i], hyp_tokens[j]) else 1
                if cur + c < D[i + 1][j + 1]:
                    D[i + 1][j + 1] = cur + c
            if i < m and cur + 1 < D[i + 1][j]:   # deletion
                D[i + 1][j] = cur + 1
            if j < n and cur + 1 < D[i][j + 1]:   # insertion
                D[i][j + 1] = cur + 1
            # split / fusion spans: k ref tokens  <->  1 hyp token  (and vice versa), zero cost
            for k in range(2, max_span + 1):
                if i + k <= m and j < n and "".join(ref_tokens[i:i + k]) == hyp_tokens[j]:
                    if cur < D[i + k][j + 1]:
                        D[i + k][j + 1] = cur
                if j + k <= n and i < m and ref_tokens[i] == "".join(hyp_tokens[j:j + k]):
                    if cur < D[i + 1][j + k]:
                        D[i + 1][j + k] = cur
    return D[m][n]


# =====================================================================================
# Plain Levenshtein with backtrace (used ONLY for the taxonomy)
# =====================================================================================
def _soft_kind(a_raw, b_raw, lat):
    """None if raw-equal; otherwise the kind of 'soft' (non-identical but equivalent) pair, or 'hard'."""
    if a_raw == b_raw:
        return None
    a, b = n1(a_raw), n1(b_raw)
    if a == b:
        return "orthographic"
    cat = lat.category(a, b)
    if cat:
        return {"orthographic": "orthographic", "dialect": "dialect_pronunciation", "lexical": "lexical"}[cat]
    if vowel_length_key(a) == vowel_length_key(b):
        return "tier2_vowel_length"
    return "hard"


def align(ref, hyp, lat):
    """Levenshtein alignment whose number of error ops == standard WER edit distance (exactly).
    Among all minimum-error alignments, ones that pair up 'soft' equivalents are preferred (tiny bonus),
    so a spelling variant is not swallowed into a bigger mismatching block."""
    EPS = 0.001
    m, n = len(ref), len(hyp)
    kind = [[None] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            kind[i][j] = _soft_kind(ref[i], hyp[j], lat)
    D = np.zeros((m + 1, n + 1))
    D[:, 0] = np.arange(m + 1)
    D[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            k = kind[i - 1][j - 1]
            c = 0.0 if k is None else (1.0 - EPS if k != "hard" else 1.0)
            D[i, j] = min(D[i - 1, j - 1] + c, D[i - 1, j] + 1, D[i, j - 1] + 1)
    ops, i, j = [], m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            k = kind[i - 1][j - 1]
            c = 0.0 if k is None else (1.0 - EPS if k != "hard" else 1.0)
            if abs(D[i, j] - (D[i - 1, j - 1] + c)) < 1e-9:
                ops.append(("match" if k is None else "sub", i - 1, j - 1, k)); i -= 1; j -= 1
                continue
        if i > 0 and abs(D[i, j] - (D[i - 1, j] + 1)) < 1e-9:
            ops.append(("del", i - 1, None, None)); i -= 1
        else:
            ops.append(("ins", None, j - 1, None)); j -= 1
    ops = ops[::-1]
    return ops, sum(o[0] != "match" for o in ops)


def _collapse(seq):
    out = []
    for t in seq:
        if not out or out[-1] != t:
            out.append(t)
    return out


def _char_ned(a, b):
    """normalised char edit distance"""
    if not a and not b:
        return 0.0
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[n] / max(m, n)


def classify_block(R, H, left, right, lat: Lattice, domain: str):
    """R/H = raw tokens of a block of HARD mismatches (soft variants were already peeled off);
    left/right = neighbouring token (Tier-1 form) or None.  Returns (bucket, confidence)."""
    Rn, Hn = [n1(x) for x in R], [n1(x) for x in H]
    if "".join(Rn) == "".join(Hn):
        return "split_fusion", "rule"                                  # (b)
    ctx = lambda s: ([left] if left else []) + s + ([right] if right else [])
    if _collapse(ctx(Rn)) == _collapse(ctx(Hn)):
        return "repetition_disfluency", "rule"                         # (e)
    dom_terms = lat.domain_terms.get(domain, set())
    h_has_digit = any(ch.isdigit() or ch in "\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f" for t in H for ch in t)
    if h_has_digit and any(is_number_token(t) for t in Rn):
        return "number_digit_format", "rule"                           # (f1)
    if any(is_number_token(t) for t in Rn + Hn):
        return "number_word_error", "rule"                             # (f2)
    if any(t in dom_terms for t in Rn):
        return "domain_term_error", "rule"                             # (f3)
    if len(Rn) == len(Hn) == 1 and len(Rn[0]) >= 3 and _char_ned(Rn[0], Hn[0]) <= 0.34:
        return "dialect_pronunciation", "heuristic"                    # (c) candidate -> MANUAL REVIEW
    return "other_true_error", "rule"


def taxonomy_for_utterance(ref_raw, hyp_raw, domain, lat):
    r, h = ref_raw.split(), hyp_raw.split()
    ops, dist = align(r, h, lat)
    rows, k = [], 0
    while k < len(ops):
        op = ops[k]
        if op[0] == "match":
            k += 1; continue
        if op[0] == "sub" and op[3] != "hard":             # soft pair -> classified directly
            conf = "lattice" if op[3] in ("dialect_pronunciation", "lexical") else "rule"
            rows.append(dict(ref_block=r[op[1]], hyp_block=h[op[2]], n_ops=1, bucket=op[3], confidence=conf))
            k += 1; continue
        s = k
        while k < len(ops) and ops[k][0] != "match" and not (ops[k][0] == "sub" and ops[k][3] != "hard"):
            k += 1
        blk = ops[s:k]
        R = [r[i] for _, i, _, _ in blk if i is not None]
        H = [h[j] for _, _, j, _ in blk if j is not None]
        left = n1(r[ops[s - 1][1]]) if s > 0 and ops[s - 1][1] is not None else None
        right = n1(r[ops[k][1]]) if k < len(ops) and ops[k][1] is not None else None
        bucket, conf = classify_block(R, H, left, right, lat, domain)
        rows.append(dict(ref_block=" ".join(R), hyp_block=" ".join(H), n_ops=len(blk), bucket=bucket, confidence=conf))
    return rows, dist, len(r)


# =====================================================================================
# Per-utterance scoring table
# =====================================================================================
def _jiwer_counts(ref, hyp):
    ref, hyp = ref.strip(), hyp.strip()
    nref = len(ref.split())
    if nref == 0:
        return 0, 0
    if not hyp:
        return nref, nref
    o = jiwer.process_words(ref, hyp)
    return o.substitutions + o.deletions + o.insertions, nref


def _cer_counts(ref, hyp):
    ref, hyp = ref.strip(), hyp.strip()
    if not ref:
        return 0, 0
    if not hyp:
        return len(ref), len(ref)
    o = jiwer.process_characters(ref, hyp)
    return o.substitutions + o.deletions + o.insertions, len(ref)


def score_utterances(df: pd.DataFrame, lat: Lattice) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        ref, hyp = str(r.reference), "" if pd.isna(r.hypothesis) else str(r.hypothesis)
        eA, N = _jiwer_counts(ref, hyp)
        rn, hn = n1(ref), n1(hyp)
        eB, _ = _jiwer_counts(rn, hn)
        eC = lattice_errors(rn.split(), hn.split(), lat)
        eCER, Nc = _cer_counts(ref, hyp)
        rows.append(dict(utterance_id=r.utterance_id, pseudo_speaker_id=r.pseudo_speaker_id, domain=r.domain,
                         N=N, errA=eA, errB=eB, errC=eC, Nc=Nc, errCER=eCER,
                         has_number=has_number_word(ref)))
    return pd.DataFrame(rows)


# =====================================================================================
# Two-level speaker bootstrap  (shared weights across models => paired comparison)
# =====================================================================================
def bootstrap_weights(speaker_ids, B=1000, seed=0):
    """Level 1: resample speaker blocks with replacement.
       Level 2: inside every drawn block, resample its utterances with replacement.
       Returns W of shape (B, n_utt): how many times each utterance was drawn."""
    rng = np.random.default_rng(seed)
    sp = np.asarray(speaker_ids)
    blocks = {s: np.where(sp == s)[0] for s in pd.unique(sp)}
    keys = list(blocks)
    W = np.zeros((B, len(sp)), dtype=np.float32)
    for b in range(B):
        for s in rng.choice(len(keys), size=len(keys), replace=True):
            idx = blocks[keys[s]]
            draw = rng.choice(idx, size=len(idx), replace=True)
            np.add.at(W[b], draw, 1.0)
    return W


def ratio_ci(W, err, N, mask=None, alpha=0.05):
    m = np.ones(len(err), bool) if mask is None else mask
    num = W[:, m] @ err[m]
    den = W[:, m] @ N[m]
    ok = den > 0
    vals = num[ok] / den[ok]
    point = err[m].sum() / max(N[m].sum(), 1)
    if len(vals) == 0:
        return point, np.nan, np.nan
    return point, np.percentile(vals, 100 * alpha / 2), np.percentile(vals, 100 * (1 - alpha / 2))


def kendall(x, y):
    t = kendalltau(x, y).statistic
    return t


# =====================================================================================
# Main
# =====================================================================================
def load_predictions(paths):
    frames = []
    for p in paths:
        d = pd.read_csv(p, dtype={"utterance_id": str, "pseudo_speaker_id": str}).fillna({"hypothesis": ""})
        if "model" not in d.columns:
            d["model"] = os.path.splitext(os.path.basename(p))[0]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    need = {"utterance_id", "pseudo_speaker_id", "domain", "reference", "hypothesis", "model"}
    miss = need - set(df.columns)
    if miss:
        sys.exit(f"missing columns: {miss}")
    return df


def run(pred_paths, lattice_path, out_dir, B=1000, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    lat = Lattice(lattice_path)
    df = load_predictions(pred_paths)
    models = sorted(df.model.unique())

    # make sure every model covers the same utterances, in the same order
    base = df[df.model == models[0]].utterance_id.tolist()
    for m in models[1:]:
        assert df[df.model == m].utterance_id.tolist() == base, f"utterance mismatch for model {m}"

    per_model, tax_rows, tax_tok = {}, [], []
    for m in models:
        d = df[df.model == m].reset_index(drop=True)
        per_model[m] = score_utterances(d, lat)
        per_model[m].insert(0, "model", m)
        for r in d.itertuples(index=False):
            blocks, dist, N = taxonomy_for_utterance(" ".join(str(r.reference).split()),
                                                     " ".join(str(r.hypothesis).split()), r.domain, lat)
            for b in blocks:
                tax_tok.append(dict(model=m, utterance_id=r.utterance_id, domain=r.domain, **b))
    U = pd.concat(per_model.values(), ignore_index=True)
    U.to_csv(os.path.join(out_dir, "per_utterance_scores.csv"), index=False)
    pd.DataFrame(tax_tok).to_csv(os.path.join(out_dir, "taxonomy_tokens.csv"), index=False)

    ref_frame = per_model[models[0]]
    W = bootstrap_weights(ref_frame.pseudo_speaker_id.values, B=B, seed=seed)

    # ---------------- summary + CI ----------------
    summ, point = [], {}
    for m in models:
        u = per_model[m]
        row = dict(model=m)
        for tag, col, den in [("A_rawWER", "errA", "N"), ("B_normWER", "errB", "N"),
                              ("C_OIWER", "errC", "N"), ("A_rawCER", "errCER", "Nc")]:
            p, lo, hi = ratio_ci(W, u[col].values.astype(float), u[den].values.astype(float))
            row.update({tag: 100 * p, tag + "_lo": 100 * lo, tag + "_hi": 100 * hi})
            point[(m, tag)] = p
        summ.append(row)
    S = pd.DataFrame(summ)
    for tag in ["A_rawWER", "B_normWER", "C_OIWER"]:
        S["rank_" + tag[0]] = S[tag].rank(method="min").astype(int)
    S.round(2).to_csv(os.path.join(out_dir, "summary_metrics.csv"), index=False)

    # ---------------- Kendall tau + bootstrap CI ----------------
    errs = {c: np.stack([per_model[m][c].values.astype(float) for m in models]) for c in ["errA", "errB", "errC"]}
    Nn = per_model[models[0]]["N"].values.astype(float)
    pairs = [("errA", "errB", "A_vs_B"), ("errA", "errC", "A_vs_C"), ("errB", "errC", "B_vs_C")]
    tau_rows = []
    for c1, c2, name in pairs:
        pt = kendall([point[(m, {"errA": "A_rawWER", "errB": "B_normWER", "errC": "C_OIWER"}[c1])] for m in models],
                     [point[(m, {"errA": "A_rawWER", "errB": "B_normWER", "errC": "C_OIWER"}[c2])] for m in models])
        taus = []
        for b in range(W.shape[0]):
            den = W[b] @ Nn
            if den <= 0:
                continue
            x = (errs[c1] @ W[b]) / den
            y = (errs[c2] @ W[b]) / den
            taus.append(kendall(x, y))
        taus = np.array(taus, float)
        tau_rows.append(dict(comparison=name, n_models=len(models), tau=pt,
                             lo=np.nanpercentile(taus, 2.5), hi=np.nanpercentile(taus, 97.5),
                             frac_boot_identical_ranking=float(np.nanmean(taus == 1.0))))
    pd.DataFrame(tau_rows).round(3).to_csv(os.path.join(out_dir, "kendall_tau.csv"), index=False)

    # ---------------- slices ----------------
    slice_rows = []
    masks = {f"domain={d}": (ref_frame.domain.str.lower() == d).values for d in DOMAINS}
    masks["has_number_word"] = ref_frame.has_number.values
    masks["no_number_word"] = ~ref_frame.has_number.values
    for sname, mk in masks.items():
        if mk.sum() == 0:
            continue
        for m in models:
            u = per_model[m]
            row = dict(slice=sname, model=m, n_utt=int(mk.sum()), n_words=int(u.N.values[mk].sum()))
            for tag, col in [("A", "errA"), ("B", "errB"), ("C", "errC")]:
                p, lo, hi = ratio_ci(W, u[col].values.astype(float), u["N"].values.astype(float), mask=mk)
                row.update({f"{tag}_WER": 100 * p, f"{tag}_lo": 100 * lo, f"{tag}_hi": 100 * hi})
            slice_rows.append(row)
    pd.DataFrame(slice_rows).round(2).to_csv(os.path.join(out_dir, "slices.csv"), index=False)

    # ---------------- taxonomy decomposition ----------------
    T = pd.DataFrame(tax_tok)
    totN = {m: int(per_model[m].N.sum()) for m in models}
    trows = []
    for m in models:
        tm = T[T.model == m] if len(T) else T
        row = dict(model=m, WER_A=100 * per_model[m].errA.sum() / totN[m])
        for b in BUCKETS:
            row[b] = 100 * (tm[tm.bucket == b].n_ops.sum() if len(tm) else 0) / totN[m]
        row["of_which_heuristic_dialect"] = 100 * (tm[(tm.bucket == "dialect_pronunciation") & (tm.confidence == "heuristic")].n_ops.sum() if len(tm) else 0) / totN[m]
        trows.append(row)
    TB = pd.DataFrame(trows)
    TB["check_sum"] = TB[BUCKETS].sum(axis=1)       # must equal WER_A
    TB["f_number_domain_total"] = TB[["number_digit_format", "number_word_error", "domain_term_error"]].sum(axis=1)  # = taxonomy bucket (f)
    TB.round(2).to_csv(os.path.join(out_dir, "taxonomy_by_model.csv"), index=False)

    # ---------------- qualitative examples: where metric choice matters most ----------------
    ex = U.copy()
    ex["drop_A_to_C"] = ex.errA - ex.errC
    ex = ex.sort_values("drop_A_to_C", ascending=False).head(40)
    txt = df[["model", "utterance_id", "reference", "hypothesis"]]
    ex = ex.merge(txt, on=["model", "utterance_id"], how="left")
    ex[["model", "utterance_id", "domain", "N", "errA", "errB", "errC", "drop_A_to_C", "reference", "hypothesis"]] \
        .to_csv(os.path.join(out_dir, "qualitative_examples.csv"), index=False)

    meta = dict(normalizer=NORMALIZER_VERSION, rules_fingerprint=rules_fingerprint(), lattice_version=lat.version,
                bootstrap_B=B, seed=seed, models=models, n_utt=len(base), n_speaker_blocks=int(ref_frame.pseudo_speaker_id.nunique()))
    json.dump(meta, open(os.path.join(out_dir, "run_meta.json"), "w"), indent=2)
    return S, pd.DataFrame(tau_rows), TB


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True)
    ap.add_argument("--lattice", default="variant_lattice.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = sorted({p for pat in a.pred for p in glob.glob(pat)})
    if not paths:
        sys.exit(f"Koi prediction CSV nahi mili for {a.pred}. Pehle 03_run_inference.py POORA chalne do "
                 f"(preds/ folder me <model>.csv banni chahiye) ya --pred ka path check karo.")
    print("prediction files:", paths, flush=True)
    S, T, TB = run(paths, a.lattice, a.out, a.B, a.seed)
    pd.set_option("display.width", 200)
    print(S.round(2).to_string(index=False)); print(); print(T.round(3).to_string(index=False)); print(); print(TB.round(2).to_string(index=False))
