---
language:
- bn
license: apache-2.0
base_model: OmiKhan/bangla-asr-whisper-medium
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- whisper
- distillation
- bangla
- bengali
- speech-recognition
---

# Bangla ASR: Whisper-medium with a 4-layer decoder (4.6× faster)

A smaller version of [OmiKhan/bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium).
It keeps the full encoder (the part that listens) and only 4 of the 24 decoder layers (the part that writes the
text, one token at a time). The decoder is where the time goes, so cutting it makes the model 4.6× faster.

- **Speed:** 1 minute of audio in 3.2 s instead of 14.9 s (RTX 3060, one clip at a time).
- **Accuracy:** +1.10 WER points on media speech (12.27% instead of 11.17%), +0.6 to +2.3 on the read-speech test sets.
- **Size:** 428M parameters instead of 764M; 1.71 GB on disk.

## Other versions

| Model | What it is | 1 min of audio (RTX 3060) | WER, DL Sprint eval |
|---|---|---:|---:|
| [bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium) | The full model, standard format | 14.9 s | 11.17 |
| [bangla-asr-whisper-medium-ct2](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-ct2) | The full model in CTranslate2 | 5.3 s | 11.33 |
| **This model** | 4 of 24 decoder layers, trained 4 epochs | **3.2 s** | **12.27** |
| [bangla-asr-whisper-medium-live-ct2](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-live-ct2) | 4 decoder layers, trained 2 epochs, in CTranslate2; behind our live captions | 1.7 s | 13.02 |

## Use

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="OmiKhan/bangla-asr-whisper-medium-distil", device=0)
out = asr("clip.wav", generate_kwargs={"language": "bn", "task": "transcribe", "num_beams": 1,
                                       "max_new_tokens": 440})
print(out["text"])
```

These are the settings behind every number on this page: greedy decoding (one candidate) and at most 440 new tokens.
Audio is resampled to 16 kHz. We trained and scored on clips of 1–25 s; for long recordings, cut the audio at pauses
first (for example with Silero VAD).

## Results

Word error rate (WER, %): the share of reference words that are wrong, missing or added; lower is better. Greedy
decoding, one text normalizer for every system (`bangla_asr.common.text.normalize_bangla_text` in the repository),
all scored on an A100. The change is this model minus the full model, with a 95% confidence interval from a paired
bootstrap over recordings or speakers.

| Test set | Full model | This model | Change [95% CI] |
|---|---:|---:|---:|
| DL Sprint 4.0 eval (media speech: drama, narration, news; 4,234 clips, 16.85 h) | 11.17 | 12.27 | +1.10 [+0.81, +1.41] |
| FLEURS test (read Wikipedia sentences, 920 clips) | 15.60 | 16.67 | +1.07 [+0.45, +1.72] |
| Common Voice test (read sentences, volunteers) | 10.14 | 12.41 | +2.27 [+2.09, +2.45] |
| Kathbath validation (read sentences) | 10.28 | 10.88 | +0.60 [+0.19, +1.00] |

For comparison, the model this project started from (tugstugi Whisper-medium, no further training) scores 22.70 /
21.54 / 14.80 / 14.81 on the same four sets. This small model beats it on every set.

**What the extra errors are.** For the first version of this model (2 epochs, see below) we sorted every added error on
DL Sprint eval by type. Most were near misses (a word one or two letters off) and missing words. They were not mostly
spelling variants (ছিল / ছিলো) and not mostly real but different words. We did not repeat this for the 4-epoch model.

## Speed

RTX 3060 (12 GB), one clip at a time, 200 DL Sprint eval clips (48.8 min of audio), after 5 warm-up clips, float16.

| Model | Time ÷ audio | 1 min of audio | GPU memory used |
|---|---:|---:|---:|
| Full model | 0.248 | 14.9 s | +2,159 MB |
| **This model** | **0.054** | **3.2 s** | +1,291 MB |

"Time ÷ audio" is decoding time divided by audio length. The full model was timed in November and this model in December, on the same GPU, clips and settings. The 2-epoch version of this model (same size) measured 0.058 in November, so expect about ±0.004 between runs. Decoding several clips at once makes both faster.

## How it was made

This is **knowledge distillation**: a small model (the *student*) learns from a big trained model (the *teacher*).

1. **Teacher:** [OmiKhan/bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium), our
   full fine-tuned model. It is frozen: it only gives answers, it does not learn.
2. **Student at the start:** a copy of the teacher with only decoder layers 0, 8, 15 and 23 kept (evenly spaced from
   first to last); the other 20 decoder layers are removed. The encoder is the teacher's, unchanged and frozen, so only
   the decoder is trained. Both models share one encoder pass per batch.
3. **What the student learns from**, for every next token of every training transcript:
   - the correct token from the human transcript (cross-entropy, weight 1.0), and
   - the teacher's whole probability spread over all possible next tokens, softened with temperature 2 (KL divergence,
     weight 0.8 × 2² = 3.2).
   These weights and the temperature are the defaults of distil-whisper (Gandhi et al., 2023).
4. **Training data:** the same ~300 hours as the full model's main training run: DL Sprint 4.0 training recordings
   (~60 h), Common Voice 27.0 Bengali train (~34 h), Kathbath Bengali train (~34 h), Shrutilipi Bengali (~28 h) and
   OpenSLR 53 (~144 h). No test recording or test speaker is in the training data, and OpenSLR 53 sentences that
   also occur in a test set were removed.
5. **Settings:** 4 epochs (4 passes over the data, 12,080 updates), 32 clips per update (8 clips × 4 accumulated),
   learning rate 1e-4 with 50 warm-up steps, weight decay 0.01, gradients clipped at 1.0, seed 42. One A100 (40 GB),
   2.7 hours, $6.94 of free cloud credit (Modal).
6. **Which checkpoint:** the development set (646 DL Sprint dev clips, never used for testing) was scored every 1,000
   updates; the best one was kept: update 12,000 of 12,080, dev WER 18.56%. Dev WER was still falling at the end, so
   longer training might help further.

**Why 4 layers.** Before training we fixed a rule: at most 2.5 WER points worse than the full model on DL Sprint eval,
and at least 3× faster on the same GPU. The options we trained:

| Student | Epochs | WER, DL Sprint eval | Speed-up | Rule |
|---|---:|---:|---:|---|
| 2 decoder layers | 2 | 21.22 | not timed | fails (+10 points) |
| 4 decoder layers | 2 | 12.93 | 4.3× | passes |
| **4 decoder layers (this model)** | **4** | **12.27** | **4.6×** | trained after the rule was decided |
| 8 decoder layers | 2 | 11.82 | 2.4× | too slow |

Training code: `pipeline/11_finetune.py --method distill --student_layers 4` in the repository.

## Limitations

- About 1 to 2 WER points less accurate than the full model; the largest cost is on Common Voice (+2.27).
- Everything on the full model's card applies too: numbers are often wrong (the model writes digits, and the value is
  right only 56–70% of the time), regional dialects are much harder, spelling follows the training texts, and all
  numbers here are for clips of 1–25 s.
- Not converted to CTranslate2 and not tested for live captions. The live model is the 2-epoch version
  ([live-ct2](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-live-ct2)).

## Citation

Mehboob Ehsan Khan, Nabigah Bin Sayeed, Nafisa Rodela. *Why N-best Rescoring Plateaus for Bangla Speech Recognition,
and How Far Fixing the Cause Goes.* CSE499 capstone, North South University, 2026.
[github.com/omikhan4901/asr](https://github.com/omikhan4901/asr)
