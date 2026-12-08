# Predictions

One CSV per model (columns: `utterance_id, pseudo_speaker_id, domain, reference, hypothesis, model`).

These files contain reference transcripts from the benchmark split of
`ai4bharat/Rural_Women_Bhojpuri`, so they are shared under **CC BY-SA 4.0**
(same licence as the source dataset). No audio is included.
Anonymized: only `bm_XXXX` utterance ids and inferred pseudo-speaker block ids; no speaker identity.

Expected files:
- `whisper-large-v3-guard.csv`
- `whisper-large-v3-turbo.csv`
- `whisper-medium-guard.csv`
- `indicconformer-600m.csv`
