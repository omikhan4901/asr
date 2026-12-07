---
language:
- bn
license: apache-2.0
base_model: bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- whisper
- bangla
- bengali
- speech-recognition
---

# Bangla ASR: Whisper-medium fine-tuned on ~300 h

A Whisper-medium model (764M parameters) for Bangla speech recognition, fine-tuned from
[tugstugi Whisper-medium](https://huggingface.co/bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium) on about
300 hours of public Bangla speech: media recordings (drama, narration, news) and read speech. It is the final model
of the CSE499 capstone at North South University; method, every result with 95% confidence intervals, and the scoring
code are in the repository: [github.com/omikhan4901/asr](https://github.com/omikhan4901/asr).

## Faster versions

| Model | What it is | 1 min of audio (RTX 3060) | WER, DL Sprint eval |
|---|---|---:|---:|
| **This model** | The full model, standard format | **14.9 s** | **11.17** |
| [bangla-asr-whisper-medium-ct2](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-ct2) | The same weights in CTranslate2 (faster-whisper) | 5.3 s | 11.33 |
| [bangla-asr-whisper-medium-distil](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-distil) | Smaller model: 4 of 24 decoder layers, trained from this one | 3.2 s | 12.27 |
| [bangla-asr-whisper-medium-live-ct2](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-live-ct2) | The model behind our live captions, in CTranslate2 | 1.7 s | 13.02 |

Times are for one clip at a time on an RTX 3060 (12 GB), greedy decoding. WER on DL Sprint eval from an A100 run
(11.17; 11.18 on a T4).

## Results

Word error rate (%), greedy decoding, one normalizer for every system (`bangla_asr.common.text.normalize_bangla_text`).
In brackets: the spelling-aware WER, which does not count differences that human annotators confirmed as spelling only
(ছিল / ছিলো).

| Test set | This model | Zero-shot base model |
|---|---:|---:|
| DL Sprint 4.0 eval (media speech, 4,234 clips) | **11.18** (8.82) | 22.70 (15.82) |
| FLEURS test | **15.60** (10.89) | 21.54 (14.56) |
| Common Voice test | **10.13** (6.61) | 14.80 (10.15) |
| Kathbath validation | **10.28** (5.87) | 14.81 (9.02) |
| Average | **11.80** (8.04) | 18.46 (12.39) |

Against the open Bangla models scored with the same harness it is best on DL Sprint, Common Voice and Kathbath among
the models not trained on those sets; on FLEURS the non-commercial Hishab conformer is ahead (14.24). Against 605
human-verified references the order of the systems is unchanged.
Whole raw recordings (22, 20.4 h, cut by voice detection): 14.2% WER.

Two Bangladeshi test sets added after the release, never used for training or tuning this model:

| Test set | This model | Zero-shot base model |
|---|---:|---:|
| SUBAK.KO test (read speech, 6,533 clips, 20.3 h) | **20.25** | 24.49 |
| BanSpeech (13 domains of broadcast and YouTube speech, 8,082 clips, 6.5 h) | **21.14** | 26.96 |

SUBAK.KO is high mainly because 30% of its clips contain numbers (see Limitations); on its clips without digits the
WER is 16.33.

## Use

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="OmiKhan/bangla-asr-whisper-medium")
print(asr("clip.wav", generate_kwargs={"language": "bn", "task": "transcribe"})["text"])
```

Audio is resampled to 16 kHz. The model was trained and scored on clips of 1–25 s; for long recordings, cut the audio
at pauses (for example with Silero VAD) or pass `chunk_length_s=30`.

## Training

Full fine-tuning, 2 epochs, learning rate 1e-5, from the tugstugi Whisper-medium checkpoint. The released weights are
a weight average of two runs with the same recipe, chosen by a rule fixed before any test score (lowest average WER
over three development sets): 0.25 × M1 (DL Sprint, 60 h) + 0.75 × M5-300 (all data below, ~300 h).

| Data | Hours used | License |
|---|---:|---|
| DL Sprint 4.0 long-form ASR (Bengali-Loop), training recordings, forced-aligned | ~60 | no license stated; see below |
| Common Voice 27.0, Bengali (train) | ~34 | CC0 |
| Kathbath, Bengali (train) | ~34 | CC BY 4.0 |
| Shrutilipi, Bengali | ~28 | CC BY 4.0 |
| OpenSLR 53, Large Bengali ASR training data | ~144 | CC BY-SA 4.0 |

The test sets are the corpora's official test (or validation) splits; OpenSLR 53 sentences that also occur in a test
set were removed before training.

## Limitations

- **Clips, not whole recordings.** Scored on forced-aligned clips of 1–25 s; whole recordings are harder (14.2% WER above).
- **Spelling.** Spelling follows the training corpora's conventions, which differ between corpora (15–50% of the
  remaining errors are spelling only, such as ছিল / ছিলো).
- **Numbers.** The model writes numbers as digits, and the value is right in only 55.6% of cases on FLEURS and 69.7% on
  DL Sprint eval; years in casual speech are often wrong (1994 → 1900). The training texts mix digits and words. A
  number-fix retrain improved numbers but made other words slightly worse, so it was not released.
- **Dialects.** On RegSpeech12 regional dialect speech the WER is above 60% (62.45% on Comilla and Noakhali), and
  fine-tuning made this worse than the base model (56.50%). On a second dialect corpus (UAP, scripted sentences) this cost does not appear.
- **Live captions.** Fed short chunks with standard settings, Whisper repeats words in silence. For live use, see
  [bangla-asr-whisper-medium-live-ct2](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-live-ct2).

## Data provenance and takedown

The DL Sprint 4.0 audio comes from public Bangla YouTube channels and is subject to the competition's rules, which
state no data license; no audio is included in this repository. If you are a rights holder or the organizers and want
a model or derived material removed, open an issue at [github.com/omikhan4901/asr](https://github.com/omikhan4901/asr).

## Citation

Mehboob Ehsan Khan, Nabigah Bin Sayeed, Nafisa Rodela. *Why N-best Rescoring Plateaus for Bangla Speech Recognition,
and How Far Fixing the Cause Goes.* CSE499 capstone, North South University, 2026. github.com/omikhan4901/asr
