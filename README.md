# Bhojpuri ASR: Orthographic Normalization and Acceptable Spelling Variants

Code, frozen normalization rules, variant lattice and anonymized predictions for the paper
**"Evaluating Orthographic Normalization and Acceptable Spelling Variants in Bhojpuri Automatic Speech Recognition"**.

Authors: Aryan Baranwal, Shubham Pandey, Aamir Adib, Rajat Kumar (guide), School of Computer Applications and Technology, Galgotias University, Greater Noida, India.

## What this repo does

Bhojpuri has no single standard orthography, so single-reference WER can count valid spelling variants as errors.
We score four open ASR systems on the 444-utterance benchmark split of
[`ai4bharat/Rural_Women_Bhojpuri`](https://huggingface.co/datasets/ai4bharat/Rural_Women_Bhojpuri) (CC BY-SA 4.0)
under three primary conditions:

| Condition | Meaning |
|-----------|---------|
| A | Raw WER / CER (jiwer, whitespace trimming only) |
| B | WER after frozen Tier-1 Devanagari normalization |
| C | Lattice-based orthography-insensitive WER (OIWER), own implementation |
| D (post hoc, exploratory) | Digits in hypotheses converted to number words, punctuation removed; A-C recomputed |

Extras: two-level bootstrap CIs (2000 resamples) over inferred pseudo-speaker blocks, Kendall's tau between scoring
methods, a ten-bucket error taxonomy, domain / number-word slices and a loop-sensitivity analysis.
Normalization fingerprint: `fae06d886e8e`.

## Headline results (full set, N = 444, WER %)

| Model | A raw | B Tier-1 | C OIWER |
|-------|------:|---------:|--------:|
| indic-conformer-600m-multilingual | 37.79 | 34.48 | 28.56 |
| whisper-large-v3 | 59.51 | 57.17 | 53.48 |
| whisper-large-v3-turbo | 64.81 | 61.83 | 57.53 |
| whisper-medium | 95.05 | 94.07 | 91.26 |

The ranking is identical under A, B and C (Kendall's tau = 1.0). Whisper-medium's error is dominated by decoding loops.
See the paper for intervals, loop-excluded results (N = 382) and the taxonomy.

## Models (no training or fine-tuning)

| System | Licence (per HF model card) |
|--------|-----------------------------|
| openai/whisper-large-v3 | Apache-2.0 |
| openai/whisper-large-v3-turbo | MIT |
| openai/whisper-medium | Apache-2.0 |
| ai4bharat/indic-conformer-600m-multilingual (gated: accept terms on Hugging Face) | MIT |

Whisper is decoded greedily with the Hindi language token as a Bhojpuri proxy, with a per-clip token cap
`min(440, int(25.8 * duration_s) + 10)`. IndicConformer uses the Hindi setting with its CTC decoder (ONNX Runtime, CPU).
GPU: single NVIDIA T4 (Google Colab).

## Repository layout

```
notebooks/   Colab notebook used to run the pipeline (Gap3_Fresh_Start.ipynb)
src/         01_audit_benchmark.py, 02_calibrate_decode_cap.py, 03_run_inference.py,
             bhojpuri_norm.py, bhojpuri_eval.py, requirements.txt
lattice/     variant_lattice.json (frozen before scoring)
predictions/ per-model prediction CSVs (CC BY-SA 4.0, see predictions/README.md)
results/     summary_metrics.csv, kendall_tau.csv, taxonomy_*.csv, slices.csv, per_utterance_scores.csv, ...
paper/       paper source (optional)
```

## Reproduce

1. Open `notebooks/Gap3_Fresh_Start.ipynb` in Google Colab (T4 GPU). Put the files from `src/` and `lattice/` in the working folder.
2. Audit the benchmark: `python 01_audit_benchmark.py`
3. Calibrate the decode cap once: `python 02_calibrate_decode_cap.py` (writes `decode_guard.json`)
4. Run inference: `python 03_run_inference.py` (needs an `HF_TOKEN` secret for the gated IndicConformer model)
5. Score (A/B/C on raw predictions, then D on digit-fixed predictions):
   ```
   python bhojpuri_eval.py --pred "preds/*.csv" --lattice variant_lattice.json --out results --B 2000
   python bhojpuri_eval.py --pred "preds_digitfix/*.csv" --lattice variant_lattice.json --out results_digitfix --B 2000
   ```
6. Loop-sensitivity analysis: flag any hypothesis with a word n-gram (n = 1..4) repeated back to back more often than in the
   references (max 5, 3, 1, 2), drop flagged utterances for all models (382 of 444 remain) and score again.

## Limitations

- Four models from two families; Hindi-proxy decoding; rural women speakers from three Uttar Pradesh districts only.
- The decode cap was calibrated on the 400-utterance `train_real` split (1.5 x p99 of reference tokens/s = 25.8), not on benchmark references; it was added post hoc after loops were seen in a first run.
- Pseudo-speaker blocks are inferred from metadata, not true speaker labels (192 consecutive blocks, 96 of them single-utterance; 37 metadata groups as robustness check).
- The error taxonomy and the lattice were not validated by a native Bhojpuri speaker.
- The OIWER scoring is our own implementation and was not checked against a reference implementation.
- Training-data overlap between the models and the benchmark was not verified.

## Licence

Code and lattice: MIT (see `LICENSE`). Predictions: CC BY-SA 4.0 (they contain benchmark references).

## Citation

Paper under submission. Citation will be added here after acceptance.
