---
language:
- bn
license: apache-2.0
base_model: OmiKhan/bangla-asr-whisper-medium
pipeline_tag: automatic-speech-recognition
library_name: ctranslate2
tags:
- whisper
- faster-whisper
- ctranslate2
- distillation
- streaming
- bangla
- bengali
- speech-recognition
---

# Bangla ASR: the live captions model (4-layer decoder, CTranslate2, 8.5× faster)

The model behind our live Bangla captions ([asr.omikhan.com](https://asr.omikhan.com)). It is a smaller version of
[OmiKhan/bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium): the full encoder (the
part that listens) and only 4 of the 24 decoder layers (the part that writes the text, one token at a time), trained
for 2 epochs and converted to [CTranslate2](https://github.com/OpenNMT/CTranslate2) for
[faster-whisper](https://github.com/SYSTRAN/faster-whisper).

- **Speed:** 1 minute of audio in 1.7 s instead of 14.9 s (RTX 3060, one clip at a time): 8.5× faster than the full model.
- **Accuracy on clips:** +1.85 WER points on media speech (13.02% instead of 11.17%).
- **Live:** 17.1% WER at a median delay of 1.9 s on 22 TV and YouTube recordings, against 30.1% for the next best open
  Bangla live model (details below).
- **Size:** 428M parameters; 0.86 GB on disk.

## Other versions

| Model | What it is | 1 min of audio (RTX 3060) | WER, DL Sprint eval |
|---|---|---:|---:|
| [bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium) | The full model, standard format | 14.9 s | 11.17 |
| [bangla-asr-whisper-medium-ct2](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-ct2) | The full model in CTranslate2 | 5.3 s | 11.33 |
| [bangla-asr-whisper-medium-distil](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-distil) | 4 decoder layers, trained 4 epochs (more accurate) | 3.2 s | 12.27 |
| **This model** | 4 decoder layers, trained 2 epochs, in CTranslate2 | **1.7 s** | **13.02** |

The 4-epoch student is more accurate, but it was trained later. This 2-epoch model is the one we developed and tested
live captions with, so it is the one released for live use.

## Use

### On clips (offline)

```python
import librosa
from faster_whisper import WhisperModel

audio, _ = librosa.load("clip.wav", sr=16000, mono=True)  # 16 kHz mono samples

model = WhisperModel("OmiKhan/bangla-asr-whisper-medium-live-ct2", device="cuda", compute_type="float16")
model.max_length = 880  # needed: see "Long transcripts" below

segments, _ = model.transcribe(
    audio, language="bn", task="transcribe", beam_size=1, temperature=0.0,
    without_timestamps=True, condition_on_previous_text=False, vad_filter=False,
)
print(" ".join(s.text.strip() for s in segments))
```

Tested with faster-whisper 1.2.1, ctranslate2 4.9.1 and librosa on Windows with an RTX 3060. Two setup notes:
- **Load the audio yourself** (as above). faster-whisper 1.2.1 cannot open files with PyAV 19 (`open() got an
  unexpected keyword argument 'metadata_errors'`); passing samples avoids this.
- **GPU libraries.** ctranslate2 needs CUDA 12 cuBLAS and cuDNN 9. If you get `cublas64_12.dll is not found`, install
  them as in faster-whisper's README, or `import torch` (a CUDA 12 build) before faster_whisper, which loads them.

**Long transcripts.** With ctranslate2 4.9.1, Whisper stops writing after half of `max_length` tokens.
faster-whisper's default `max_length` is 448, which cuts a transcript after 224 tokens (Bangla needs about 5 tokens per
word with this tokenizer). `max_length = 880` allows 440 tokens, the limit used for every number here. Values above 880
can run past Whisper's 448 positions and crash.

### Live captions

Do not just feed short chunks to `transcribe()`. Whisper is not built for live audio: decoded chunk by chunk with
standard settings, it writes the same word dozens of times where there is little or no speech, and this costs 7.7 WER
points at 1 s chunks. Use our live loop, which fixes this. It is in the repository, frozen at the tag
[`live-v1`](https://github.com/omikhan4901/asr/tree/live-v1):

- `pipeline/stream_sim.py`: the live loop, run on recordings in simulated real time (what produced the numbers below).
- `web/backend/live.py`: the same loop behind a microphone web page (`web/run_local.sh`).

What the loop does, every chunk (1 s in live version 1):
1. **Decode** all recent audio that is not final yet.
2. **Agree:** a word becomes final once two decodes in a row agree on it and on every word before it. Words that are
   not final yet are shown as a grey draft.
3. **Repeat guard:** a phrase of 1–4 words repeated 5 or more times in a row is cut to one copy, and a decode may write
   at most 24 + 15 tokens per second of audio.
4. **Silence cut:** a speech detector (Silero VAD) finds the last speech; audio after it is never decoded, and words
   become final after 1.5 s of silence.
5. **No second decode of tiny leftovers:** faster-whisper normally decodes the 0.1–0.3 s after the last word again,
   and the model invents words there. Our loop skips leftovers shorter than 1 s.
6. **Trim:** when the recent audio grows past 15 s, it is cut after the last final word.

The settings: `--chunk_s 1 --repeat_guard 5 --vad --trim_silence --endpoint_s 1.5 --min_leftover_s 1` in
`pipeline/stream_sim.py`.

## Results on clips

Word error rate (WER, %): the share of reference words that are wrong, missing or added; lower is better. Greedy
decoding, one text normalizer for every system (`bangla_asr.common.text.normalize_bangla_text`), all scored on an A100.
The change is this model minus the full model, with a 95% confidence interval from a paired bootstrap over recordings
or speakers.

| Test set | Full model | This model | Change [95% CI] |
|---|---:|---:|---:|
| DL Sprint 4.0 eval (media speech: drama, narration, news; 4,234 clips, 16.85 h) | 11.17 | 13.02 | +1.85 [+1.48, +2.28] |
| FLEURS test (read Wikipedia sentences, 920 clips) | 15.60 | 17.94 | +2.34 [+1.45, +3.34] |
| Common Voice test (read sentences, volunteers) | 10.14 | 13.05 | +2.91 [+2.73, +3.10] |
| Kathbath validation (read sentences) | 10.28 | 11.50 | +1.22 [+0.86, +1.59] |

Converting to CTranslate2 cost nothing measurable: against the same student in standard format the changes are +0.09,
+0.21, +0.02 and +0.13 points, and every confidence interval includes 0.

## Results live

Test: the first 10 minutes of each of the 22 DL Sprint eval recordings (3.7 h, 23,402 words), played in real time.
Computing time counts: the next decode starts only when the previous one is done. **Delay** is the time from the end of
a spoken word to the moment it becomes final. "Keeps up" means it was never more than 2 s behind the audio.

| System | Hardware | WER % | Median delay | Keeps up |
|---|---|---:|---:|---|
| **This model, our live loop, 1 s chunks (live version 1)** | RTX 3060 | **17.13** | 1.87 s | yes |
| This model, our live loop, 1 s chunks | A100 | 17.08 | 1.67 s | yes |
| This model, our live loop, 0.75 s chunks | RTX 3060 | 17.31 | 1.44 s | yes |
| This model, offline on the same audio (cut at pauses) | A100 | 16.60 | – | – |
| Vosk small Bangla streaming model | CPU | 30.10 | 0.62 s | yes |
| SraVaani-0.5-live (lookahead 1040 ms) | RTX 3060 | 34.57 | 0.98 s | no |

- Live version 1 costs +0.48 points over offline decoding of the same audio (95% CI [−0.23, +1.05], so no measurable
  cost).
- It beats every other open live model we could run on this test by 11 to 18 points (paired CIs all exclude 0). For the
  other models, a word counted as final from the first moment it stopped changing, which is in their favour.
- The other models are faster. Our loop decodes recent audio again at every step, so going well under 1 s would need a
  model built for live use, not more tuning of this one.

## How it was made

1. **Distillation:** a small model (the *student*) learns from a big trained model (the *teacher*).
   - Teacher: [OmiKhan/bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium), frozen.
   - Student at the start: a copy of the teacher with only decoder layers 0, 8, 15 and 23 kept. The encoder is the
     teacher's, unchanged and frozen, so only the decoder is trained.
   - For every next token of every training transcript, the student learns from the correct token (cross-entropy,
     weight 1.0) and from the teacher's whole probability spread over all next tokens, softened with temperature 2 (KL
     divergence, weight 0.8 × 2² = 3.2). These are distil-whisper's defaults (Gandhi et al., 2023).
   - Data: the same ~300 hours as the full model's main training run (DL Sprint 4.0 training recordings ~60 h, Common
     Voice 27.0 Bengali train ~34 h, Kathbath Bengali train ~34 h, Shrutilipi Bengali ~28 h, OpenSLR 53 ~144 h).
   - Settings: 2 epochs (6,040 updates), 32 clips per update (8 × 4 accumulated), learning rate 1e-4 with 50 warm-up
     steps, weight decay 0.01, gradients clipped at 1.0, seed 42. One A100, about 1.3 hours, $3.49 of free cloud
     credit (Modal). The best development checkpoint was the last one (update 6,040, dev WER 19.93% on 646 DL Sprint
     dev clips).
   - Why 4 layers: a rule fixed before training asked for at most 2.5 WER points worse than the full model on DL Sprint
     eval and at least 3× faster. 2 layers failed (21.22% WER), 8 layers were too slow (2.4×), 4 layers passed
     (+1.75 in standard format, 4.3× faster).
2. **Conversion to CTranslate2:**
   ```python
   import ctranslate2
   ctranslate2.converters.TransformersConverter(
       "student_folder", copy_files=["tokenizer.json", "processor_config.json"]
   ).convert("bangla-asr-whisper-medium-live-ct2", quantization="float16")
   ```
   ctranslate2 4.9.1, faster-whisper 1.2.1 (`pipeline/convert_ct2.py` in the repository).

## Limitations

- About 2 WER points less accurate than the full model on clips; use the full model when speed does not matter.
- Live captions need our live loop (above). The live numbers are for TV and YouTube media speech; a real microphone in
  a room was tested by hand only, not scored.
- Everything on the full model's card applies too: numbers are often wrong (the model writes digits, and the value is
  right only 56–70% of the time), regional dialects are much harder, and spelling follows the training texts.

## Citation

Mehboob Ehsan Khan, Nabigah Bin Sayeed, Nafisa Rodela. *Why N-best Rescoring Plateaus for Bangla Speech Recognition,
and How Far Fixing the Cause Goes.* CSE499 capstone, North South University, 2026.
[github.com/omikhan4901/asr](https://github.com/omikhan4901/asr)
