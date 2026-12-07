# Data licenses and what this repository redistributes

Checked 2026-10-27 on each dataset's own page. Not legal advice.

| Data | Used for | License / terms | Obligations |
|---|---|---|---|
| DL Sprint 4.0 long-form ASR (Bengali-Loop) | train, dev, eval (media speech) | Kaggle data tab: "Subject to Competition Rules". The rules name no data license; the audio comes from 11 public YouTube channels and the transcripts from their subtitle tracks, human-verified (Bengali-Loop paper: users should respect the original source licenses; takedown channel offered). | No audio is redistributed. We treat the transcripts and models derived from it as permissively usable (see below). |
| Common Voice 27.0, Bengali | train, test | CC0 1.0 (public domain) | none (citation customary) |
| Kathbath, Bengali (AI4Bharat) | train, test (validation split) | CC BY 4.0 (dataset metadata; the card also mentions CC0 for the packaging). Gated: accept the conditions on Hugging Face. | attribution |
| Shrutilipi, Bengali (AI4Bharat) | train | CC BY 4.0; gated | attribution, cite the paper |
| OpenSLR 53, Large Bengali ASR training data (Google) | train (final model only) | CC BY-SA 4.0 | attribution; share-alike applies to adaptations of the data |
| FLEURS, Bengali (Google) | test, model selection (validation) | CC BY 4.0 | attribution |
| SUBAK.KO (SUST CSE speech group) | test only (its test split; its train split shares every speaker and source with the test, so it is not used) | CC BY 4.0 (Hugging Face `SUST-CSE-Speech/SUBAK.KO`) | attribution |
| IndicVoices, Bengali (AI4Bharat) | train (planned retrain) | CC BY 4.0; gated (conditions accepted on Hugging Face) | attribution, cite the paper |
| RegSpeech12 (Kaggle `mdrezuwanhassan/regspeech12`) | train (10 regions) and test (Comilla, Noakhali held out), planned retrain | Kaggle licence field: "Unknown"; the paper (arXiv 2510.24096) says the dataset is released for public use | attribution, cite the paper; no audio redistributed; data removed from future training on the authors' request |
| Bangla Regional Dialects Speech Dataset (Mendeley `777wsgjgtm` v1; M Sakib Rahman, Shahrier Shimul, Salman Nur Ramim, Dr. Nasima Begum, University of Asia Pacific) | test only (out-of-corpus dialect test; never training) | CC BY 4.0 |
| tugstugi Whisper-medium (base model) | starting checkpoint | Apache-2.0 | keep the license notice |

## What the repository contains

- **No audio** from any corpus.
- **Transcripts:** `results/**/predictions.jsonl` carry each test clip's reference text next to the model output, the
  forced-aligned segmentation lists clip boundaries with their transcripts, and `results/labels/` holds the 605
  human-verified references. For Common Voice, Kathbath and FLEURS this is permitted with attribution (above). For DL
  Sprint the transcripts are derived from subtitle tracks of third-party videos and have no explicit license.

## DL Sprint: models and transcripts

- No license is stated for the competition data, and the competition rules (§10.1) require finalist teams to publish
  their weights "under an open-source or Creative Commons license of their choice", so the organizers expect models
  trained on this data to be public. **We therefore treat the data as permissively usable** for releasing models,
  the segmentation and the verified references, and never redistribute the audio itself.
- The underlying media belongs to the channel owners. On request by the organizers or a rights holder, we remove the
  affected transcripts, segmentation or models (contact: the repository owner); the model and dataset cards state the
  data provenance and this route.

## Licensing the release

- **Code:** Apache-2.0 (`LICENSE` in the repository root).
- **Weights:** released under Apache-2.0, matching the base model, with OpenSLR 53 and its CC BY-SA 4.0 license named
  in the model card. The final model is trained on CC0, CC BY and CC BY-SA data plus the DL Sprint data (treated as
  permissive, above); OpenSLR 53 is the only share-alike source and supplies about 144 h, 48% of the training audio.
  Whether share-alike carries over from training data to model weights is legally unsettled. Apache-2.0 assumes it
  does not; if the authors or a rights holder decide otherwise, CC BY-SA 4.0 for the weights would settle it. This
  is still the authors' call, not a closed question.
