# Why N-best Rescoring Plateaus for Bangla Speech Recognition, and How Far Fixing the Cause Goes

**CSE499 capstone, North South University.** Team: Mehboob Ehsan Khan, Nabigah Bin Sayeed, Nafisa Rodela.
Supervisor: Dr. Nabeel Mohammed.

*This README is the paper. Every number comes from a result file in this repository's pipeline, with 95%
cluster-bootstrap confidence intervals. All experiments are complete (October 2026).*

## At a glance

- **Problem.** For Bangla media speech (drama, narration, news), choosing among a Whisper model's candidate
  transcripts (N-best rescoring) stops helping early. We ask why, and whether fixing the cause helps.
- **Why it stalls.** Most remaining errors are in *every* candidate, so no selection rule can recover them, and
  about 41% of errors are the same word in another spelling or dialect form (ছিল/ছিলো, কি/কী).
- **Fixing the cause.** On our held-out media test set (DL Sprint eval), word error rate (WER) falls from 22.71%
  to 17.46% by adding learned spelling variants to the candidate list (no retraining of the speech model), and to
  11.34% by fine-tuning on 60 h of in-domain speech.
- **Across corpora.** Each public corpus trains its own test set best; 10 h from each of four corpora gives the
  best average over the four test sets (13.18%).
- **Final model.** One Whisper-medium trained on all of it (~300 h), with a weight average chosen on dev data:
  11.18% on DL Sprint eval and 11.80% averaged over four test sets (zero-shot: 22.70% and 18.46%). It is the best open
  model we scored on every clean test set except FLEURS, where Hishab's non-commercial conformer leads by 1.4 points,
  and ahead of every published open result on Common Voice and Kathbath (IndicWhisper, Omnilingual ASR, MMS,
  SeamlessM4T): the strongest Bangla model under 1B parameters that we know of.
- **Checked by hand.** Against 605 human-verified references, about 2% of the media reference words are wrong, and
  59% of the errors no candidate can fix are spelling, dialect or transcript errors, not recognizer errors.
- **Spelling-aware WER.** Not counting the confirmed spelling differences (15–50% of every system's errors), the final
  model reaches 8.82% on DL Sprint and 8.04% on average, and every conclusion stays the same.

<p align="center"><img src="figures/png/f0_hero.png" width="900" alt="(a) DL Sprint eval WER: zero-shot greedy 22.7, MBR rescoring 22.8, best in the list (12 samples plus greedy) 18.3, list correction 17.5, final fine-tuned model 11.2. (b) Zero-shot vs final model on four test sets: 22.7 to 11.2, 21.5 to 15.6, 14.8 to 10.1, 14.8 to 10.3."></p>

**Summary figure.** (a) Rescoring the zero-shot model's candidates does not beat greedy decoding, and even a perfect
selector choosing from the 12 samples plus the greedy output stops at 18.3%; adding the missing spelling variants to the list (no retraining) and fine-tuning attack the
cause. (b) The final model on the four test sets, with 95% confidence intervals.

| Part | Status |
|---|---|
| 499A (Sept 2026): first rescoring study | done |
| 499B: rebuilt evaluation, diagnosis, list correction, fine-tuning, train × test matrix (§3–5) | done |
| Human verification of the references (§5.11) | done |
| Final model on all four corpora (156 h, then ~300 h), whole-recording evaluation (§5.12) | done |
| Comparison with other open Bangla models (§5.13) | done |
| Spelling-aware WER as a second metric (§5.14) | done |
| Spelling keys, searching the transcripts, errors on meaning-carrying words (§5.15–5.17) | done |
| Results frozen / final report | Nov 12 / Dec 1, 2026 |
| Release: model on Hugging Face (Apache-2.0), segmentation, verified references and scoring code in this repository | done: [huggingface.co/OmiKhan/bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium) |

**Links:** [Model on Hugging Face](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium) · [Bangla subtitle demo](https://asr-phi.vercel.app) · [Setup](#setup) · [Data](#data) ·
[Reproducing](#reproducing) · [Notebooks](notebooks/README.md) · [All results](results/)

<p align="center"><img src="figures/png/pipeline_overview.drawio.png" width="900" alt="Pipeline overview: DL Sprint recordings are cut into clips by forced alignment and split by recording; tugstugi produces greedy output and 12 candidates; the agreement anatomy finds that candidates share spelling variants; list correction fixes the candidate lists and fine-tuning fixes the model; one frozen harness scores everything."></p>

**Figure 1.** Overview. Data preparation (grey), the diagnosis of the plateau (blue), the two ways of fixing
the cause (orange: change the candidate list; green: change the model), and the work still running (dashed).
Editable source: `figures/pipeline_overview.drawio`.

---

## Abstract

N-best rescoring is a cheap way to improve a speech recognizer without retraining, but for Bangla media
speech (drama, narration, news) its benefit stalled at a fraction of the oracle gap. We rebuilt the
evaluation of a Bangla Whisper-medium model around forced-aligned references and a frozen scoring
harness, and found that the apparent gain of Minimum Bayes Risk (MBR) selection came from comparing
against a sampled candidate: against greedy decoding, MBR changes word error rate (WER) by +0.14 points
(95% CI −0.11 to +0.35), although a perfect selector would gain 4.12 points. Counting, for every reference
word, how many of 12 candidates contain it explains the gap: 57% of greedy errors appear in no candidate,
and MBR fixes an error only when most candidates already agree. About 41% of errors are the same word in
another spelling or dialect form, and the candidates share these errors far more often than other errors;
the pattern holds on FLEURS, Kathbath and a
second model, and accounts for the whole lead of a stronger open baseline. Adding learned spelling
variants to the candidate lists moves the oracle from 18.35% to 13.75% and the WER from 22.71% to 17.46%
without retraining the speech model (only a word n-gram LM and spelling rules built from the training text); fine-tuning the model on 60 h of in-domain data reaches **11.34%** (−11.36 points
[−12.32, −10.46]), and five predictions derived from the diagnosis all hold. A train × test matrix
over four public corpora shows that each corpus trains its own test set best, and that 10 h from each of
four corpora gives the best average over the four test sets (13.18% vs 13.99% for the in-domain model); with every
hour of the four corpora plus 144 h of public read speech (300 h), one model of the same size and speed reaches an
average of 11.78% while matching the in-domain model on DL Sprint (11.49%), and averaging its weights with the in-domain
model, chosen on development data, gives **11.18%** on DL Sprint and an average of **11.80%**. Against every open Bangla
model we scored, the final model is best on every clean test set except FLEURS, where a non-commercial conformer leads
by 1.4 points, and it is ahead of the published results of larger open models (Omnilingual ASR 7B, IndicWhisper,
SeamlessM4T). After
fine-tuning, rescoring gains almost vanish (−0.45 points): training removes exactly the errors that
selection could reach. Against 605 human-verified references, about 2% of the media reference words are wrong, most
errors that no candidate contains are spelling, dialect or transcript errors rather than recognizer errors, and every
model's WER changes by less than 2 points; not counting confirmed spelling differences (15–50% of a system's
errors) leaves the conclusions unchanged. We release the model (Apache-2.0), the forced-aligned segmentation of 93.1
hours of Bengali-Loop recordings, the verified references and the scoring code.

**Keywords:** speech recognition, Bangla, N-best rescoring, minimum Bayes risk, error analysis, spelling variation, Whisper

---

## 1. Introduction

Rescoring is one of the cheapest ways to improve a speech recognizer. The model produces several candidate
transcripts for each utterance, and a second rule chooses among them, so accuracy can improve without
retraining. The upper bound is the *oracle*: the candidate with the fewest errors, chosen with access to the
reference. For Bangla media speech, our earlier work (499A) reported that MBR selection closes about 41% of
the gap between the first candidate and the oracle, and then stops: more candidates, other temperatures and
a learned reranker barely moved it. This work asks why it stops, and whether removing the cause helps.

Bangla makes the question interesting. Many common words have more than one accepted spelling
(ছিল/ছিলো, কি/কী), spoken forms differ from standard writing (নিয়া for নিয়ে), and public corpora
follow different conventions. The model we study is a Whisper-medium checkpoint fine-tuned by Bengali.AI on
regional Bangla. Its decoder has learned a spelling habit. If every candidate shares that habit, the
reference spelling is never in the list, and no selection rule can recover it, however good.

In practice the hard part was measurement, not modeling. The earlier evaluation clips had been selected by
the very model being evaluated; the text normalizer left punctuation that turned one word into two errors;
the "first candidate" was a random sample rather than the model's best guess; and the candidate scores used
by MBR were silently wrong under the current toolkit. Each of these changed the conclusion, so the study
rebuilds the evaluation first and then diagnoses the plateau with a count anyone can reproduce: for every
reference word, how many of the candidates contain it.

**Contributions.**
- **A corrected measurement of rescoring for Bangla:** forced-aligned references chosen without the
  evaluated model, a frozen normalizer and harness with cluster-bootstrap intervals, and the finding that
  MBR does not beat greedy decoding on media speech (it helps slightly on read speech).
- **A diagnosis of the plateau:** per-word candidate agreement separates errors no selector can reach
  (57% of greedy errors) from errors MBR out-votes; rule-based typing shows that about 41% of errors are
  spelling or dialect variants, across two models and three test sets.
- **A reference-free signal:** candidate agreement alone flags erroneous words (AUROC 0.823), and spelling
  errors are the ones on which all candidates agree.
- **Tests of the diagnosis:** hypothesis expansion with a learned convention rewriter and an n-gram LM, and
  an error-locus comparison of LoRA, decoder-only, encoder-only and full fine-tuning against five
  predictions derived from the diagnosis.
- **A train × test matrix and a final model:** each public corpus trains its own test set best and mixing them
  gives the best average; one Whisper-medium trained on ~300 h reaches 11.18% on media speech and 11.80% on average,
  the strongest Bangla model under 1B parameters we know of, compared with every open model under one harness.
- **Human verification and a second metric:** 605 references and the error types checked by two annotators, which
  confirm the diagnosis and expose a contaminated baseline; a spelling-aware WER that leaves out the differences the
  annotators confirmed as spelling only.
- **Released resources:** the final model (Apache-2.0), the forced-aligned segmentation of the DL Sprint /
  Bengali-Loop recordings, 605 human-verified references with agreement statistics
  (`results/labels/verified_references.csv`), and the normalizer and scoring code.

---

## 2. Background and related work

**Bangla media-speech data and systems.** The BUET DL Sprint 4.0 competition released transcribed
recordings of public Bangla media, later published as the Bengali-Loop benchmark [1]. We use its training
recordings as our media-speech data; because the competition test transcripts are hidden, our media-speech
test set is a group of held-out training recordings. Competition systems fine-tuned the same Bengali.AI
Whisper-medium checkpoint we study and added source separation, voice-activity windowing or careful
chunking [2, 3]; the strongest, ShobdoSetu, reaches 15.55% WER on the hidden test [4]. These papers report how
low WER goes, not which errors remain. For read speech, Vistaar evaluated Indian-language models on
Kathbath, FLEURS and Common Voice [5], and Voice of India reports open and commercial systems on a Bengali
benchmark [6]; commercial systems lead there, so every claim here is scoped to *open* models on our test sets.

**N-best rescoring and its ceiling.** MBR selects the candidate with the lowest expected loss against the
others and remains competitive for Whisper [7]. The closest analysis is Novosad's decomposition of the oracle
gap of English CTC models [8]: MBR over the model's own posteriors gives nothing, while MBR weighted by an
external language model helps. PERL measured, for Chinese, how often the correct character appears among the
candidates for each 1-best error [9]; our per-word agreement count is the same coverage idea at word level,
and we add the linguistic types of the uncovered errors and their link to MBR's behavior.

**Expanding the candidate list.** Guo et al. applied a text-trained spelling corrector to every candidate
and halved the oracle WER [10]; generative error correction rewrites N-best lists with large language
models [11]. Expansion is therefore not new; we use it as a controlled test of the diagnosis.

**Spelling variation and evaluation.** Several works change the metric instead of the model: unsupervised
WER standardization [12] and Vimarsha's lattice of valid spellings for Indian languages [13]. Whisper's
default normalizer removes Indic vowel signs [14]. We do not propose a metric: we keep strict WER, publish
our normalizer, and use spelling analysis to explain rescoring and fine-tuning behavior.

**Spelling, dialect and search.** Rule-based phonetic keys for Bangla spelling go back to UzZaman and Khan's
Soundex-style encoding [21]; we use it as a baseline, not a contribution (§5.15). Chari et al. measured how regional
spelling conventions (American vs British English) affect lexical and neural retrieval and found that normalizing
documents to the query's convention helps BM25 [19]; we ask the same question for Bangla over ASR transcripts and
add the effect of fine-tuning (§5.16). Sun et al. defined a dialect-robust metric as one that charges a dialect
change less than a change of meaning, and showed that standard text-generation metrics fail this [20]; we apply
their test to WER and our spelling-aware WER (§5.14).

**Fine-tuning Whisper.** On DL Sprint data, Bangla-WhisperDiar reports 31.32% WER with LoRA and 24.41% with
full fine-tuning [3]. A study on Russian found that Whisper fine-tuning gains vanish when the test set
accepts multiple spellings [15]. We use the LoRA / decoder-only / encoder-only / full contrast diagnostically,
to locate which part of the network fixes which error type.

---

## 3. Method

Figure 1 (top of the page) shows the whole pipeline.

### 3.1 Forced-alignment segmentation
Each DL Sprint recording comes with one untimed transcript for 40–86 minutes of audio. The earlier pipeline
cut audio at pauses, transcribed each piece with the evaluated model and fuzzy-matched that guess against
the transcript, discarding poor matches: it lost 27% of the audio and let the model under test choose its
own test clips. We replace it with forced alignment: transcripts are romanized with uroman and aligned with
the MMS aligner (a multilingual wav2vec 2.0 CTC model, used only as an alignment tool). Anchors (character
8-grams that occur exactly once in the romanized transcript and once in the aligner's own greedy
transcription, kept as a monotonic chain) split each recording into pieces that are aligned independently,
with a wildcard token at both ends to absorb untranscribed audio (ads, music). Words are grouped into clips of
at most 25 s, cut at the longest inter-word pause; each clip's reference is exactly the transcript words
inside it. Clips are filtered only by the aligner's confidence, never by a recognizer we evaluate.
Segmentation yields **24,156 clips (93.1 h) from 112 recordings**. The confidence filter (mean word posterior
≥ 0.5, at most half of the words below 0.4, 1–25.5 s) keeps 20,272 clips (79.2 h, §4): it drops 16% of the clips
and 15% of the audio, against the 27% of the audio the earlier pipeline lost, and the choice is made by the
aligner, not by a model we evaluate.

### 3.2 Normalization and scoring harness
Hypotheses and references are normalized identically: Unicode NFC; one form for the nukta letters
(ড়, ঢ়, য়); removal of Bangla and Latin punctuation including hyphens, quotes, brackets and speaker marks;
whitespace collapsed. Vowel signs, virama and chandrabindu are never removed. WER is computed at corpus level,

$$\mathrm{WER} = \frac{\sum_u (S_u + D_u + I_u)}{\sum_u N_u},$$

and confidence intervals come from a cluster bootstrap over recordings (speakers or sentences for read
speech), 1,000–2,000 resamples; a comparison resamples both systems together and reports the paired
difference. Under this normalizer, the 499A 1-best / MBR / oracle WERs of 34.85 / 32.29 / 28.72% become
26.98 / 24.35 / 20.57% for the identical outputs (the earlier rule stripped only five punctuation marks).

### 3.3 Candidates, exact scores and MBR
Greedy decoding (batch 8, fp16) is the baseline for every comparison. For rescoring, the model produces 12
candidates by beam-search multinomial sampling (T = 0.7). Each candidate's score is its exact log-probability
under the model, recomputed by teacher forcing (the generation toolkit no longer returned usable beam
scores). MBR selects

$$\hat{h} = \arg\min_{h_i} \sum_{j \ne i} P(h_j \mid x)\, \mathrm{WER}(h_i, h_j),$$

with $P(h_j \mid x)$ a softmax of the candidate scores at temperature τ = 0.5.

### 3.4 Candidate-agreement anatomy
For each reference word $r_i$ we count $c_i$, the number of the $K = 12$ candidates in which it is aligned
as correct. A word with $c_i = 0$ is **selection-proof**: no candidate contains it, so no rule that chooses
among candidates can recover it. Without a reference, the same count on the greedy output ($a_j$ = number of
candidates containing greedy word $j$) is an error detector, scored by AUROC.

### 3.5 Error typing
Each error gets one type by rules on a folding key that maps common spelling variants to one form (final ো,
ি/ী, ু/ূ, chandrabindu, য়/য, ঙ/ং, hasanta): *convention* (ছিল/ছিলো, কি/কী), *vowel shift* (নিয়ে/নিয়া,
তোমার/তুমার), *segmentation* (দু পাশে/দুপাশে), near miss, substitution, number, deletion, insertion. The
first three form the **variant share**. The rules are proxies; human labels measure their precision
(§5.11).

### 3.6 List correction: raising the ceiling without retraining
List correction is a diagnostic, not a proposed method: it measures how much of the zero-shot error disappears
when only the missing spelling enters the candidate list. The released model is the fine-tuned one (§3.7), and it
uses no rewrite table. Each clip's pool is the 12 sampled candidates plus the greedy output, scored by

$$s(h) = \log P_{\mathrm{AM}}(h \mid x) + \lambda \log P_{\mathrm{LM}}(h) + \beta |h|,$$

with a word n-gram LM (interpolated Kneser–Ney) trained only on the DL Sprint training references. Methods:
LM reranking; LM-weighted MBR; ROVER-style word voting; a convention rewriter (rules "model writes w,
reference writes w′" learned from greedy-vs-reference alignments on the training split); and **expansion**,
where each candidate's rewrite joins the pool with its parent's acoustic score and the LM chooses the
spelling. Every weight, threshold and the LM order is chosen on the development split only and applied
unchanged to every test set; human labels are never used.

### 3.7 Fine-tuning
The model is fine-tuned on the cleaned DL Sprint training clips (15,325 clips, 59.6 h; bracketed tags
stripped, 67 clips with non-Bangla script dropped) in four ways: LoRA (rank 32 on every attention and MLP
projection of encoder and decoder, lr 2e-4), decoder only, encoder only, and all weights (lr 1e-5); AdamW,
batch 8×4, 2 epochs, bf16 autocast, gradient checkpointing. We add no SpecAugment of our own: the trainer keeps
the checkpoint's `apply_spec_augment` setting, and Hugging Face Whisper masks input features during training only
when that flag is true (`mask_time_prob` 0.05 is the library default and has no effect otherwise). **From the
diagnosis we derived five predictions:**
- **P1** the best variant beats the strongest open zero-shot model (Hishab, 21.18%) on DL Sprint eval;
- **P2** at least half of the WER reduction comes from variant types;
- **P3** FLEURS improves less than DL Sprint eval;
- **P4** decoder-only reaches at least 80% of the best variant's gain;
- **P5** the variant share of the remaining errors falls below the zero-shot share (40.6%).

### 3.8 Failures found during development
Several conclusions changed while the evaluation was being rebuilt; each failure became a check.

| Failure | Evidence → correction → check |
|---|---|
| Normalizer | 499A WER 34.85% reproduced by stripping five marks only → full punctuation removal → frozen normalizer |
| Model-gated clips | eval clips kept only if the evaluated model matched them → forced alignment, aligner-only filter |
| Aligner drift | one drama aligned 1,408 of 4,578 words → anchor-based alignment → per-recording aligned-word counts |
| Weak baseline | "1-best" was a sampled candidate, worse than greedy → every comparison paired against greedy |
| Candidate scores | toolkit no longer returned beam scores; fallback read the wrong beams → exact teacher-forced scores |
| Spelling rule | folding merged different words (আর/আরো) → exceptions and a stricter vowel-shift rule → regression tests |
| Token limit | one transcript re-tokenized to 499 tokens crashed GPU scoring → truncation with a flag |
| Batch effect | greedy output differs between batch 1 and 8 → batch 8 for every row |
| GPU type | rows from different GPUs mixed → same-GPU baseline re-score (A100 vs RTX 3060: 96–99% identical hypotheses, WER within 0.02) |

---

## 4. Experimental setup

**Data splits** (forced-aligned DL Sprint, by recording):

| Split | Recordings | Clips | Hours |
|---|---:|---:|---:|
| Train | 83 | 15,392 | 59.92 |
| Development | 6 | 646 | 2.39 |
| Evaluation | 22 | 4,234 | 16.85 |

Clips and hours are after the aligner-confidence filter (§3.1): 20,272 of the 24,156 segmented clips. A recording
is counted when at least one of its clips is kept, so the table lists 111 of the 112 segmented recordings: every
clip of the remaining one fell below the filter.

The split is disjoint by recording but not by speaker or series: some narrators and serialized stories appear
on both sides. **Public test sets:** FLEURS-bn test (920 utterances, read Wikipedia), Kathbath validation
(2,236; the public repository has no test split), Common Voice 27.0 test (9,408 clips). These splits are never used
for training or tuning. From §5.8 on, the *training* splits of Common Voice, Kathbath and Shrutilipi (and OpenSLR 53
in §5.12) are used for training, and FLEURS validation plus a 1,999-clip Common Voice dev sample only to choose the
final weight average.

**Contamination.** Hishab's model card lists Kathbath and Common Voice among its training data, and it
transcribes 50.9% and 61.5% of those utterances exactly; BanglaASR, fine-tuned on Common Voice, does so for
59.1%. These rows are marked † and never compared. **Our own training data** (the M5-300 list, which contains M1's) was
checked against every test set (`analysis/own_contamination.py`): no DL Sprint training clip comes from a dev or
evaluation recording, no Common Voice or Kathbath test speaker is in the training data, FLEURS is not used for
training, and only 9 of 16,798 test clips share a sentence with the training text (DL Sprint radio jingles,
advertisements and credits repeated across recordings, and three Common Voice sentences); leaving them out changes the
final model's WER by at most 0.002 points. The base model was trained on Ben-10, a regional-dialect corpus that
shares no data with these test sets.

**Hardware.** Zero-shot, rescoring and list-correction inference on one RTX 3060 (12 GB); fine-tuning training and scoring on a
Modal A100-40GB, the M1 rows and the zero-shot baseline scored on that same GPU; the matrix models (§5.8),
LoRA's Kathbath and Common Voice rows and the stacking candidates on Kaggle T4s, which give the same WER as
the A100 within 0.01 points (zero-shot tugstugi on dev, FLEURS and Kathbath; 96–99% identical outputs); the Hishab
baseline on a Kaggle T4. The final models (§5.12) were trained on a Modal A100 and every final-model, weight-average
and outside-baseline row was scored on a Kaggle T4. Budget: $0 out of pocket (free cloud credits).

---

## 5. Results

<p align="center"><img src="figures/png/f7_main_results_forest.png" width="900" alt="WER with confidence intervals for every system on DL Sprint eval, FLEURS, Kathbath and Common Voice; fine-tuned models are best on every set; contaminated rows hollow."></p>

**Figure 2.** All systems on all test sets: WER with 95% cluster-bootstrap CIs. Grey = zero-shot, orange = the
list-correction system (speech model not retrained), blue = fine-tuned on DL Sprint train (M1). Hollow markers: the test set is in that
model's declared training data (not compared). Whisper large-v3 / turbo (80–93% WER) are off the scale.
Zero-shot and list-correction rows were scored on an RTX 3060, fine-tuned rows on an A100 (the same model gives the same
WER within 0.02 points on both).

### 5.1 Zero-shot baselines
WER (%), greedy decoding, one normalizer. † = the model's declared training data includes this test set.

| Model | DL Sprint eval | FLEURS | Kathbath | Common Voice |
|---|---:|---:|---:|---:|
| Hishab conformer large (CTC, ~120M, CC-BY-NC) | **21.18** | **14.24** | 8.32† | 7.72† |
| tugstugi Whisper-medium (764M, Apache-2.0) | 22.71 [20.55, 25.26] | 21.54 | **14.79** | **14.81** |
| IndicWav2Vec (bn) | 42.80 | 28.18 | 22.15 | 25.80 |
| BanglaASR (Whisper-small) | 58.20 | 32.94 | 32.20 | 9.66† |
| wav2vec2-xls-r-300m-bengali | 65.20 | 47.46 | 38.57 | 43.35 |
| Whisper large-v3 | – | 79.89 | 93.24 | – |
| Whisper large-v3-turbo | – | 91.54 | 92.64 | – |

Generic Whisper models write Bangla partly in Devanagari zero-shot and are not usable without adaptation.

### 5.2 Rescoring against greedy decoding
WER points, system − greedy, 95% cluster-bootstrap CI for eval. *Sel.-proof* = share of greedy's errors that
no candidate contains; *Variant* = spelling/dialect share of greedy's errors (rule-based).

| Condition | Greedy | MBR − G | Oracle − G | Sel.-proof | Variant | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| tugstugi, DL Sprint eval | 22.71 | +0.14 [−0.11, +0.35] | −4.12 | 57.0% | 40.6% | 0.823 |
| tugstugi, DL Sprint dev | 29.33 | +0.11 | −4.97 | 54.9% | 28.0% | 0.838 |
| tugstugi, FLEURS | 21.54 | −0.51 | −5.15 | 65.3% | 40.8% | 0.771 |
| tugstugi, Kathbath | 14.79 | −0.28 | −5.46 | 54.5% | 49.8% | 0.795 |
| BanglaASR, DL Sprint eval | 58.20 | +2.82 | −4.86 | 77.5% | 14.0% | 0.784 |
| BanglaASR, FLEURS | 32.94 | +1.53 | −3.02 | 78.3% | 22.3% | 0.760 |

On media speech MBR does not differ from greedy, while the oracle is 4–5 points better; on read speech MBR
gains a little; for the weaker model it hurts. The first sampled candidate, the baseline of the 499A study, is
3.15 points *worse* than greedy on eval, which is where the old "41% recovery" came from.

<p align="center"><img src="figures/png/f9_oracle_vs_n.png" width="440" alt="Oracle WER against the number of candidates for four sets; it falls quickly up to about 6 candidates and slowly after; one random candidate is worse than greedy."></p>

**Figure 3.** Oracle WER of the best of the first N sampled candidates (averaged over 20 random orderings) against
N, with 95% CIs; dashed lines = greedy decoding. One sampled candidate is 2–4 points worse than greedy; two
come close to it. The oracle keeps falling, but slowly: on eval 23.2 (N = 2) → 20.1 (6) → 18.6 (12). More
candidates add headroom that MBR cannot use (Table above), because the new correct words are minority votes.

### 5.3 Candidate agreement

<p align="center"><img src="figures/png/f1_example.png" width="900" alt="One DL Sprint eval clip with its 12 sampled candidates: all 12 write ছিলো where the reference writes ছিল; 4 of 12 differ on বড় and তোরে, where the majority is right; the fine-tuned model writes the reference exactly."></p>

**Example.** One DL Sprint eval clip (`train_033_0003`) and its 12 sampled candidates. Where the candidates
disagree, the majority is right and voting fixes the word; where all 12 share a spelling variant, no selector can
output the reference word. The final model writes it.

<p align="center"><img src="figures/png/f2_mbr_fix_by_agreement.png" width="560" alt="Errors of the first sampled candidate on DL Sprint eval by the number of candidates with the reference word right, split into fixed and not fixed by MBR; the share fixed rises from 0% at c=0 to nearly 100% at c=11."></p>

**Figure 4.** DL Sprint eval, tugstugi, sampled 12-best: errors of the first candidate by the number of
candidates that have the reference word right ($c$), split into those MBR fixes and those it does not; the
line is the share MBR fixes (95% cluster-bootstrap CIs over 22 recordings).

The largest group by far has $c = 0$: 49.5% of these errors appear in no candidate. (The table in §5.2
reports 57.0% for greedy's errors. Both shares are correct and differ in their denominator: the first sampled
candidate makes 3.15 points more errors than greedy, and its extra errors are mostly words that other
candidates get right, so a smaller share of its errors is selection-proof.) MBR fixes almost none of
the errors that only a few candidates get right and almost all of those that most candidates get right.
Without any reference, agreement flags erroneous greedy words with AUROC 0.823 [0.812, 0.834]. All 12
candidates agree on the same wrong form for 25.4% of spelling/dialect errors but only 12.8% of other errors.

<p align="center"><img src="figures/png/f8_ceilings.png" width="900" alt="Ceilings on DL Sprint eval: greedy 22.71, MBR 22.84, oracle 18.35, coverage bound 11.41, after rewrites oracle 13.75 and coverage 8.33, list correction 17.46, M1 full 11.34; and the type mix of the errors no candidate can fix."></p>

**Figure 5.** (a) Ceilings on DL Sprint eval: what selection can reach (the best single candidate, and the share
of reference words that no candidate contains, a bound for any selection or word-level combination), before and
after adding spelling rewrites to the list, and what each intervention reached. (b) The rule-based types of
greedy's selection-proof errors: 36% are spelling/dialect variants (convention, vowel shift, segmentation).
Two oracles appear in the text: 18.59% is the best of the 12 sampled candidates (§5.2), 18.35% the best of the 12
plus the greedy output, the pool that list correction works on.

### 5.4 Error types

<p align="center"><img src="figures/png/f3_variant_share_by_model.png" width="440" alt="Variant share of errors against WER for each model and test set; better models have a higher variant share."></p>

**Figure 6.** Share of each model's errors that are spelling/dialect variants (rule-based) against its WER,
per test set, with 95% CIs; contaminated rows excluded.

About 40.6% [36.1, 44.8] of tugstugi's errors on DL Sprint eval are spelling or dialect variants; without them
its WER would be 13.48%. The variant share grows as WER falls. Splitting WER into variant and other errors,
Hishab and tugstugi spend 7.8 and 9.2 points on variants on DL Sprint eval, and 13.4 and 13.5 on everything
else: **the stronger baseline's whole lead is spelling convention.**

**Table: the 20 most frequent substitutions of zero-shot tugstugi on DL Sprint eval** (counts of the same pair
in the list-correction output and in M1 full; type from the rule-based typer). All twenty are accepted spellings or
spoken forms of the same word (19 typed as variants by the rules, জন্যে as a near miss); both fixes remove most of them.

| reference → model wrote | type | zero-shot | List correction | M1 full |
|---|---|---:|---:|---:|
| কোন → কোনো | convention | 438 | 24 | 2 |
| কি → কী | convention | 416 | 6 | 0 |
| গেল → গেলো | convention | 331 | 16 | 0 |
| যেন → যেনো | convention | 264 | 7 | 0 |
| বলল → বললো | convention | 226 | 5 | 0 |
| মত → মতো | convention | 211 | 22 | 28 |
| ছিল → ছিলো | convention | 180 | 9 | 0 |
| করল → করলো | convention | 161 | 14 | 11 |
| দিল → দিলো | convention | 142 | 3 | 0 |
| তার → তাঁর | convention | 141 | 5 | 0 |
| আরো → আরও | convention | 100 | 8 | 0 |
| এত → এতো | convention | 92 | 9 | 0 |
| নিয়ে → নিয়া | vowel shift | 65 | 1 | 5 |
| দিয়ে → দিয়া | vowel shift | 64 | 3 | 6 |
| যাব → যাবো | convention | 64 | 6 | 0 |
| এখনো → এখনও | convention | 63 | 1 | 0 |
| রইল → রইলো | convention | 61 | 5 | 0 |
| জন্য → জন্যে | near miss | 59 | 5 | 2 |
| করে → কইরে | vowel shift | 58 | 0 | 0 |
| কোন → কোনও | convention | 48 | 1 | 2 |

### 5.5 List correction: raising the ceiling without retraining

<p align="center"><img src="figures/png/f6_list_correction.png" width="900" alt="List correction: greedy WER versus LM-MBR on the expanded list per test set, and oracle WER before and after expansion."></p>

**Figure 7.** List correction per test set: (a) greedy vs LM-weighted MBR on the expanded candidate list (95% CI of the
paired difference); (b) oracle WER of the candidate pool before and after adding the learned spelling rewrites.
All settings were tuned on DL Sprint dev (top row) and applied unchanged.

All settings chosen on DL Sprint dev and applied unchanged; WER points vs greedy [95% CI].

| Set | Greedy | LM rerank | LM-MBR | ROVER | Rewriter | **LM-MBR on expanded list** | Oracle: pool → expanded |
|---|---:|---:|---:|---:|---:|---:|---:|
| DL Sprint eval | 22.71 | −1.15 | −1.15 | −0.92 | −5.13 | **−5.25 [−5.58, −4.85] → 17.46** | 18.35 → 13.75 |
| FLEURS | 21.54 | −1.29 | −1.29 | −0.90 | −1.31 | **−2.06 [−2.72, −1.47] → 19.48** | 16.34 → 14.66 |
| Kathbath | 14.79 | −0.60 | −0.64 | −0.30 | +0.43 (worse) | **−0.54 [−0.81, −0.27] → 14.25** | 9.28 → 8.72 |

Plain MBR gave nothing; an LM that knows the target spelling makes selection work (Novosad's result
reproduced for an encoder-decoder model in Bangla). Putting the reference spelling into the list is what
matters: expansion lowers the oracle by 4.6 points on eval and LM-MBR reaches 17.46%, below Hishab's
zero-shot 21.18% without any training. **How much of this is search, and how much is spelling?** Applying the
same rewrite rules directly to the greedy output is the control. In domain it gets almost the same result
(DL Sprint eval 17.58% vs 17.46%, a tie: −0.12 [−0.31, +0.06]), so on media speech the gain is mostly
normalization to the corpus's spelling. Out of domain the list and the LM matter: expansion with LM-MBR beats the
plain rewriter on FLEURS (−0.75 [−1.38, −0.25]) and Kathbath (−0.97 [−1.27, −0.69]), where blind rewriting
applies DL Sprint's convention to references that use another one, and the LM decides when a rewrite fits
(`results/compare/listcorr_expanded_vs_rewrite_*.json`). 75% of the rewriter's gain on eval survives with spelling/dialect rules
only. Conventions are corpus-specific: the DL Sprint rewriter *hurts* Kathbath, whose references use the
other spelling of the most frequent variant pairs. The same rewriter applied to Hishab, with rules learned from
Hishab's own training-set errors, gives 17.76% on eval: a statistical tie with ours (−0.30 [−1.05, +0.37]), so
the convention fix is model-agnostic. A word-to-word rewrite table has two limits shown later: it cannot
handle words it has not seen (0 of 36 unseen-word spelling pairs, §5.15), and on read speech it turns some correct
words into other words (FLEURS পিসি 'PC' -> পিশি 'aunt'), adding meaning-changing errors (§5.17).

### 5.6 Fine-tuning

<p align="center"><img src="figures/png/f4_finetune_by_set.png" width="760" alt="WER of zero-shot tugstugi and four fine-tuning variants on four test sets with confidence intervals; full fine-tuning is best everywhere; encoder-only does not improve Kathbath or Common Voice."></p>

**Figure 8.** WER of zero-shot tugstugi and the four M1 variants (trained on DL Sprint train only), all scored
with the same harness, with 95% cluster-bootstrap CIs. Every row is from the A100 except LoRA on Kathbath and
Common Voice, which were scored on a Kaggle T4 (the same model gives the same WER within 0.01 points on both).

Paired difference vs zero-shot on the same GPU (WER points [95% CI]):

| Model | DL Sprint eval | FLEURS | Kathbath | Common Voice |
|---|---:|---:|---:|---:|
| zero-shot tugstugi (WER) | 22.70 | 21.54 | 14.81 | 14.80 |
| **full** | **11.34** (−11.36 [−12.32, −10.46]) | **18.34** (−3.20 [−4.07, −2.27]) | **13.48** (−1.33 [−2.00, −0.69]) | **12.80** (−2.00 [−2.23, −1.77]) |
| LoRA | 11.76 (−10.94 [−11.86, −10.05]) | 18.40 (−3.14) | 13.61 (−1.20) | 12.84 (−1.96) |
| decoder-only | 12.99 (−9.71 [−10.32, −9.07]) | 18.61 (−2.93) | 13.62 (−1.19) | 13.13 (−1.68) |
| encoder-only | 13.83 (−8.87 [−9.78, −7.87]) | 19.90 (−1.64) | 14.59 (−0.22, n.s.) | 14.69 (−0.11, n.s.) |

Full fine-tuning and LoRA are close but not equal: paired, LoRA is worse on DL Sprint eval by +0.42
[+0.14, +0.81] and statistically equal on FLEURS (+0.06), Kathbath (+0.13) and Common Voice (+0.04). The saved
full model differs from the base model in every weight, including the convolutional front end and the token
embeddings, which LoRA does not touch; rank-32 LoRA on every projection is enough for a weight change of about 1%.

<p align="center"><img src="figures/png/f5_gain_by_error_type.png" width="440" alt="DL Sprint eval WER split into variant and other errors for zero-shot, list correction and four fine-tuning variants."></p>

**Figure 9.** DL Sprint eval WER split into spelling/dialect-variant errors and all other errors (rule-based),
for zero-shot, the list-correction system (speech model not retrained), and the four fine-tuning variants.

**The five predictions:**

| | Prediction | Outcome | Verdict |
|---|---|---|---|
| P1 | best variant < 21.18% on eval, CI below 0 | full 11.34%, −11.36 [−12.32, −10.46] | **holds** |
| P2 | ≥ 50% of the gain from variant types | 53% (full: −6.00 of −11.36 points); LoRA 54%, decoder 60%, encoder 61% | **holds** (narrowly, rule-based) |
| P3 | FLEURS improves less than eval | −3.20 vs −11.36 | **holds** |
| P4 | decoder-only ≥ 80% of the best gain | 85% (−9.71 / −11.36) | **holds** |
| P5 | variant share of remaining errors < 40.6% | 28.5% [24.9, 32.0] | **holds** |

Two results go beyond the predictions. First, **training buys more than the convention**: list correction removes
variant errors (9.2 → 5.2 points) but barely touches the rest, while full fine-tuning removes 6.0 variant
points *and* 5.4 other points. Second, **encoder-only fine-tuning removes almost as many variant errors on
DL Sprint as decoder-only** (−5.4 vs −5.9 points): the spelling habit is not stored only in the decoder; the
encoder adapts to what the frozen decoder needs. But the encoder-only gains do not transfer (Kathbath and
Common Voice unchanged), while decoder-only and full fine-tuning help on every set.

<p align="center"><img src="figures/png/f12_training_curves.png" width="900" alt="Training loss and training-time dev WER for the four fine-tuning variants; full fine-tuning reaches the lowest loss and dev WER; encoder-only the highest loss."></p>

**Figure 10.** Training of the four variants (2 epochs, 956 steps): (a) training loss (rolling mean); (b) dev WER
of the checks during training (646 dev clips, before training and at each epoch end; fp16 decoding inside the
trainer, so the values differ slightly from the harness numbers). Dev WER still falls between the two epoch ends
for every variant, so longer training may help; the learning rates are untuned initial choices.

**Learning rate and epochs (chosen on dev only).** Two more full runs changed only the learning rate: dev WER
after 2 epochs was 17.53% (5e-6), 16.73% (1e-5, M1 full) and 16.63% (2e-5), so 2e-5 won by the rule fixed
beforehand. Four epochs at 2e-5 lowered dev WER further (16.26%), but on the test sets **longer training
over-fits to DL Sprint**: DL Sprint eval improves only within noise (11.02%, −0.32 [−0.68, +0.05] vs M1 full),
while FLEURS (+1.38 [+0.71, +2.20]), Kathbath (+1.50 [+1.12, +1.86]) and Common Voice (+2.34 [+2.15, +2.52], now
worse than zero-shot) all get worse. Selecting on an in-domain dev set alone hides this, so the released model
will be chosen on a dev set that mixes all sources.

**Real examples** (DL Sprint eval, normalized text; words that differ from the reference in **bold**). Chosen by a
fixed rule (seed 0) among clips of 6–14 words where zero-shot WER ≥ 25% and M1 full is perfect, so they show what
changes, not typical output. List correction fixes the spelling (এতো → এত, কোনো → কোন, ছিলো → ছিল) but not word
splits or misheard words; the fine-tuned model also learns the references' word boundaries (জানিনা, কিনা)
and the English loanwords written in Bangla script.

| clip | system | transcript |
|---|---|---|
| train_039_0047 | reference | জানিনা এখন এসব বলা উচিত কিনা |
|  | zero-shot | **জানি** **না** এখন এসব বলা উচিত **কি** **না** |
|  | List correction | **জানি** **না** এখন এসব বলা উচিত **কি** **না** |
|  | M1 full | জানিনা এখন এসব বলা উচিত কিনা |
| train_064_0230 | reference | তুই এত দেরি করলি বৌমা কোথায় |
|  | zero-shot | তুই **এতো** দেরি করলি **বউমা** কোথায় |
|  | List correction | তুই এত দেরি করলি **বউমা** কোথায় |
|  | M1 full | তুই এত দেরি করলি বৌমা কোথায় |
| train_081_0071 | reference | ন্যায় অন্যায় বিচার করার কোন দরকার নেই |
|  | zero-shot | **নেই** অন্যায় বিচার করার **কোনো** দরকার নেই |
|  | List correction | **নেই** অন্যায় বিচার করার কোন দরকার নেই |
|  | M1 full | ন্যায় অন্যায় বিচার করার কোন দরকার নেই |
| train_090_0113 | reference | আসলে ইটস ওকে ইজ ইট রিয়েলি ওকে |
|  | zero-shot | **আসলেই** **আইচ্ছা** ওকে **ইজি** **ট্রিলি** ওকে |
|  | List correction | আসলে **আচ্ছা** ওকে **ইজি** **ট্রিলি** ওকে |
|  | M1 full | আসলে ইটস ওকে ইজ ইট রিয়েলি ওকে |
| train_120_0016 | reference | তার জেদ ছিল তিনি চাননি এই মূর্তির দ্বিতীয় কোন প্রতিরূপ কোনদিন তৈরি হোক |
|  | zero-shot | তার জেদ **ছিলো** তিনি চাননি এই মূর্তির দ্বিতীয় **কোনো** প্রতিরূপ **কোনো** **দিন** তৈরি হোক |
|  | List correction | তার জেদ ছিল তিনি চাননি এই মূর্তির দ্বিতীয় কোন প্রতিরূপ **কোন** **দিন** তৈরি হোক |
|  | M1 full | তার জেদ ছিল তিনি চাননি এই মূর্তির দ্বিতীয় কোন প্রতিরূপ কোনদিন তৈরি হোক |

### 5.7 Where the remaining errors are

<p align="center"><img src="figures/png/f10_wer_by_alignment_score.png" width="440" alt="WER by aligner confidence bin for zero-shot and M1 full; WER falls as confidence rises; fine-tuning roughly halves it in every bin."></p>

**Figure 11.** WER by the forced aligner's confidence in the clip (mean word posterior; clips below 0.5 were
removed by the aligner, never by an evaluated model), with 95% CIs and clip counts.

<p align="center"><img src="figures/png/f11_robustness.png" width="760" alt="WER against clip length and speaking rate for zero-shot and M1 full; both are nearly flat."></p>

**Figure 12.** WER against (a) clip length and (b) speaking rate (reference words per second, quintiles) on DL
Sprint eval, with 95% CIs.

WER rises steeply as the aligner becomes less sure of a clip: 16.2% for the most confident clips vs 43.9% for the
least confident (zero-shot), 7.0% vs 25.8% after fine-tuning. Low aligner confidence marks clips with music, crosstalk
or transcripts that do not match the audio, so part of the error in those bins is likely in the reference, not the
recognizer. The human-verified references separate the two (§5.11): reference noise is 3.5 times higher in the
least confident third of the clips, but at 2.8% of words it explains only a small part of the rise. Clip length and speaking rate barely matter
(zero-shot 21–24% in every length bin; fine-tuned 10.6–11.8%), so clip length up to the 25 s limit is not a source of errors.

### 5.8 Train × test matrix

The M1 full recipe (all weights, lr 1e-5, 2 epochs) was trained on each public corpus alone, at a similar size,
and on a merged set: **M2** Common Voice train (34.4 h), **M3** Kathbath train (33.9 h, 11 speakers; the 17
speakers of our Kathbath test set removed), **M4** Shrutilipi (news, 28.1 h, all of the public release) and
**M5** 10 h from each of DL Sprint, Common Voice, Kathbath and Shrutilipi. Every model was scored on every test
set. No test sentence occurs in any training list (2 of 9,408 Common Voice sentences, none for the other sets).

<p align="center"><img src="figures/png/f13_matrix_heatmap.png" width="900" alt="Heatmap of WER for six models (zero-shot and five training sources) on four test sets plus the average; each single-source model is best on its own test set; the in-domain model is best on DL Sprint eval; the merged model has the best average."></p>

**Figure 13.** Train × test matrix: WER (large), paired difference vs zero-shot in points with 95% cluster CI
(small), shade = relative WER reduction vs zero-shot in that column; outlined = best model per column. The
average is the mean of the four test-set WERs. M1 scored on the A100, M2–M6 on Kaggle T4s. Every difference
from zero-shot is significant.

- **Each corpus trains its own test set best.** Common Voice → Common Voice 10.46%, Kathbath → Kathbath 10.44%,
  DL Sprint → DL Sprint eval 11.34%. The test sets measure different recording conditions and spelling
  conventions, so no single set stands in for "Bangla ASR", and the average over the four is the fair headline.
- **In-domain data drives DL Sprint eval.** Models trained only on other corpora reach 20.4–20.6% there (from
  22.70%); 10 h of DL Sprint inside M5 brings it to 13.84%.
- **Diversity wins the average.** M5 has the best average (13.18% vs 13.99% for M1) with a third less audio.
  Against M1 it loses on DL Sprint eval (+2.50 [+2.11, +2.96]) and wins on FLEURS (−1.49 [−2.28, −0.74]), Common
  Voice (−1.83 [−2.03, −1.62]) and Kathbath (−2.41 [−2.87, −2.05]).
- **Read speech transfers to read speech.** Kathbath training helps FLEURS most (16.44%; not significantly
  different from M5's 16.85%, −0.41 [−1.00, +0.18]). Shrutilipi is the weakest source on every set.

- **Harmonizing the spelling does not help (M6).** M6 uses M5's clips with the targets rewritten to DL
  Sprint's spelling by 33 rules learned from training text (about 1% of the other corpora's words change). Against
  M5 it ties on DL Sprint eval (−0.03 [−0.14, +0.09]), and it is slightly worse where the references use the other
  forms: Common Voice +0.25 [+0.15, +0.36], FLEURS +0.19 and Kathbath +0.18 (both n.s.). The model already learns
  each corpus's convention from its own clips; forcing one convention costs a little on the others.

### 5.9 Rescoring after fine-tuning

The list-correction methods were run unchanged on M1 full's own sampled 12-best (exact scores, the greedy output added;
the rewrite rules learned from zero-shot tugstugi on train; every weight chosen on dev). Paired difference vs M1
full greedy:

| Set | M1 full greedy | best stacking (ROVER, chosen on dev) | rewrite only | oracle: pool → expanded | selection-proof share of 1-best errors |
|---|---:|---:|---:|---:|---:|
| DL Sprint eval | 11.34 | **10.89** (−0.45 [−0.74, −0.23]) | −0.02 n.s. | 8.21 → 8.17 | 52.4% (zero-shot 49.5%) |
| FLEURS | 18.34 | 17.90 (−0.44 [−0.82, −0.15]) | +0.09 | 14.43 → 14.42 | 73.2% |
| Kathbath | 13.48 | 13.29 (−0.18 [−0.34, −0.03]) | +0.07 | 9.64 → 9.62 | 65.7% |

On zero-shot tugstugi the same methods gained 5.25 points on DL Sprint eval; on the fine-tuned model they gain
0.45. **Spelling expansion no longer lowers the oracle** (8.21 → 8.17, vs 18.35 → 13.75 zero-shot) and the
rewriter changes nothing: the fine-tuned model already writes the references' convention. Plain acoustic MBR,
which tied with greedy zero-shot, now helps a little (eval 10.99, −0.35 [−0.62, −0.15]); the candidates are better
calibrated. What is left is mostly selection-proof: no candidate contains the right word. The variant share of
the remaining errors falls on DL Sprint eval (40.6% → 28.5%) but not on Kathbath (49.7% → 50.0%): the model
learned DL Sprint's convention, not Kathbath's.

### 5.10 Combining models, and the remaining gap to the strongest baseline

**Combining models.** Voting (ROVER) over the greedy outputs of eleven models trained on different data reaches an
average of 12.58% over the four test sets (FLEURS 16.43, Common Voice 10.90, Kathbath 11.52, each about 1.9 points
below M1 full, all significant; DL Sprint eval 11.47, n.s.). Models trained on different data make different errors,
which is the condition under which voting helps, unlike the candidates of a single model (§5.2). The ensemble costs
eleven decodings and is reported as a reference, not as a system. Choosing its members on DL Sprint dev alone selects
only the over-fitted 4-epoch model: a development set from a single corpus is not a safe selector.

**Averaging weights and beam search (single models).** All fine-tuned models start from the same checkpoint and move
about 1% from it, so their weights can be averaged into one model of the same size and speed. Averaging M1 full and M5
gives the best single-model average so far, **12.89%** (DL Sprint eval 11.96, FLEURS 16.97, Common Voice 11.14,
Kathbath 11.47): against M1 it is better on FLEURS (−1.37 [−1.91, −0.90]), Common Voice (−1.65) and Kathbath (−2.01)
and worse on DL Sprint eval (+0.62 [+0.29, +1.03]); against M5 it is better on DL Sprint eval (−1.87) and close
elsewhere (+0.12 n.s. to +0.40). Averaging all five single-corpus and merged models (M1–M5) gives the lowest Common
Voice WER of any model (10.38) but loses 3.9 points on DL Sprint eval (average 13.20); mixing 25% of the zero-shot
weights into M1 helps Common Voice and Kathbath (−0.5 to −0.6) at +0.52 on DL Sprint eval. These recipes were compared on
the test sets, so they are exploratory until chosen on a development set that mixes all sources. Beam search (5 beams)
on M1 full lowers DL Sprint eval to 10.84 (−0.50 [−0.77, −0.29]), about as much as ROVER over 12 sampled candidates
(10.89), with smaller gains elsewhere (FLEURS −0.33, Common Voice −0.23, Kathbath −0.08 n.s.); it is about 5× slower
than greedy (real-time factor 0.20 vs 0.04 on a T4), against about 14× for the 12-candidate ROVER.

**The gap on FLEURS.** Hishab remains 2.2 points ahead on FLEURS (14.24 vs 16.44 for the best single model):

| FLEURS, WER points | Hishab | M3 Kathbath | Gap |
|---|---:|---:|---:|
| Errors on words that occur in our 156 h of training text | 7.44 | 9.02 | +1.58 |
| Errors on words that never occur in it (10.0% of the words) | 4.85 | 5.53 | +0.68 |
| Total | 14.24 | 16.44 | +2.20 |

About 70% of the lead lies in words our training text contains, mostly formal and technical vocabulary misheard in read
speech; 85% of the edit difference comes from 10% of the utterances. Word-boundary errors and number errors are not the
cause (equal or in our favour). Words absent from the training text cost every model about five points, Hishab
included.

### 5.11 Human verification

The error types come from rules, and the references themselves may be wrong, so two native-speaker annotators checked
a sample by hand, independently and without seeing which system produced a transcript, following a written guide
(`labeling_site/guide/labeling_guide.html`: valid spellings stay, dialect forms are written as spoken, an accent on one
sound keeps the standard spelling, numbers as spoken words).

| Task | Labels | Done by both | Agreement |
|---|---|---:|---|
| Verified references (listen, correct the transcript) | 605 clips (669 labels): 305 DL Sprint, 100 each FLEURS, Kathbath, Common Voice | 64 clips | 73% same status; corrected texts differ by 3.9% WER |
| Word pairs (same word in another spelling, dialect form, or a different word) | 746 pairs (896 labels) | 150 | Cohen's κ 0.71 |
| Error audit (each difference: recognizer wrong, transcript wrong, or only spelling) | 208 clips, 1,180 differences | 370 differences | Cohen's κ 0.56 (71% raw) |

**Settling disagreements.** The 103 items the two annotators disagreed on (30 references, 29 word pairs, 109
judgments in 44 audit clips) were settled by a third party in one adjudication pass: for every item
one of the two answers was chosen, never a third, by the guide's rules, with the outputs of two recognizers (zero-shot
tugstugi and the final model) as evidence of what was said, since the pass did not re-listen to the audio. Each
decision and its reason is in `results/labels/adjudication.json`. Because one of the recognizers is the final model,
we checked that this does not favour it: putting the other annotator's text on every settled clip changes the final
model's verified WER by −0.02 points on DL Sprint and −0.11 to −0.37 elsewhere, no more than for the baselines
(zero-shot −0.11 to −0.37, Hishab 0.00 to −0.47; `analysis/labeling/adjudication_sensitivity.py`).

**Sampling.** The verified references are a seeded sample: 305 DL Sprint eval clips stratified by recording and 100
clips each from FLEURS, Common Voice and Kathbath (Kathbath stratified by speaker); about 10% of each block went to
both annotators. The error audit uses 208 other DL Sprint eval clips, stratified by recording. The word pairs are the
most frequent substitution pairs of the models (plus the most frequent per rule type), so the rule precisions below
describe the frequent pairs, which carry most of the errors (222 pairs labeled as convention). An annotator corrected
a reference only when the spoken word was written wrongly or differently from what was said; a valid alternative
spelling (ছিল / ছিলো) was left as it was, so a corrected reference is a transcript error, not a convention.

**The rules hold up:** pairs the rules call a spelling convention are spelling to the annotators in 98% of cases
(99% in the audit); segmentation differences in 83%; the near-miss type is a genuine mix (33% spelling, 30% dialect,
36% different word); every number difference in the audit is a transcript error (digits where words were spoken).
**Many apparent errors are not the model's:** of all differences between the zero-shot model and the reference on DL
Sprint eval, 40% [34, 46] are recognizer errors, 18% [16, 21] transcript errors and 38% only spelling or dialect.
Among the errors no candidate can fix, **59% [51, 66] are not recognizer errors** (transcript wrong 22% [18, 26],
spelling or dialect 37%), and transcript errors are twice as common there as among the errors a candidate can fix (11%
[8, 14]): the selection ceiling of §5.3–5.4 is mostly convention and reference noise.

**Reference noise by test set** (share of reference words the annotators changed): DL Sprint 1.9% [1.3, 2.5] (30% of
clips needed a correction), FLEURS 4.4% [3.2, 5.9] (46%), Common Voice 1.8% [0.9, 3.1] (14%), Kathbath 1.2% [0.4, 2.0]
(9%). On DL Sprint it follows the aligner's confidence (§5.7): 2.8% [1.9, 3.7] of words in the least confident third of
the clips vs 0.8% [0.4, 1.3] in the most confident third (39% vs 15% of clips corrected;
`analysis/labeling/noise_by_alignment.py`). Reference noise is real but small next to the WER rise across those bins
(16% to 44% zero-shot), so most of the error in low-confidence clips is the recognizer's.

<p align="center"><img src="figures/png/f17_verified_references.png" width="900" alt="WER against the original and the human-verified reference for six systems on the verified clips of four test sets; every system changes by less than two points and the order of the systems stays the same."></p>

**Figure 14.** WER on the verified clips against the original (hollow) and the verified reference (filled); the number
is the paired change in points (bold: the 95% cluster-bootstrap CI excludes 0).

**WER against the verified references** (the official second number for every model; all 31–35 scored systems are in
`results/labels/summary.json`). Correcting the references lowers WER by at most 1.9 points, most for the zero-shot
model on FLEURS, and leaves the order of the systems unchanged:

| WER % on the verified clips: verified (original) | DL Sprint eval (305) | FLEURS (100) | Common Voice (100) | Kathbath (100) |
|---|---:|---:|---:|---:|
| **Final model** | **10.65** (11.07) | 15.60 (16.52) | **11.71** (11.70) | **9.17** (9.07) |
| M1 (DL Sprint, 60 h) | 9.89 (10.23) | 18.67 (19.25) | 13.45 (13.33) | 11.74 (11.73) |
| Team Villagers (DL Sprint 4.0 finalist) | 12.85* (13.15) | 20.12 (20.67) | 15.73 (15.49) | 13.85 (13.93) |
| IndicConformer 600M, CTC | 26.08 (26.48) | 15.25 (16.83) | 14.75 (15.49) | 10.46 (10.63) |
| Hishab conformer large | 19.80 (20.35) | **14.05** (15.31) | 9.65‡ (9.21) | 7.52‡ (7.61) |
| tugstugi zero-shot | 21.00 (21.63) | 20.02 (21.93) | 13.23 (13.43) | 15.05 (14.94) |

\* trained on DL Sprint 4.0 data. ‡ trained on this corpus. The subsets are small (100 clips), so differences of under
about 1.5 points between systems are within noise there; the full test sets of §5.13 are the main comparison.

### 5.12 All the training data: the final model

The matrix (§5.8) showed that mixing corpora works and that M5's remaining gap to the in-domain model is on DL Sprint,
where it had 10 h instead of 60 h. Two runs with M5's recipe unchanged (full fine-tuning, 2 epochs at 1e-5,
unharmonized spelling, no selection on any test set) test whether hours close that gap: **M5-full** trains on every
hour of the four corpora (156 h, 73,879 clips), and **M5-300** adds 144 h of OpenSLR 53 read speech (short clips of
one speaker joined into samples of up to 25 s; 24 sentences that also occur in a test set removed), about 300 h in
all. The targets for M5-full were fixed before any score: DL Sprint eval at most 12.0%, every other set within 0.5 of
its specialist, and an average of at most 12.5%.

| WER % (T4, greedy) | DL Sprint eval | FLEURS | Common Voice | Kathbath | Average |
|---|---:|---:|---:|---:|---:|
| M1 (DL Sprint, 60 h) | 11.34 | 18.34 | 12.80 | 13.48 | 13.99 |
| M5 (10 h × 4) | 13.84 | 16.85 | 10.97 | 11.06 | 13.18 |
| M5-full (156 h) | 11.50 | 16.23 | 10.35 | 10.07 | 12.04 |
| M5-300 (300 h) | 11.49 | 15.35 | 10.21 | 10.07 | 11.78 |
| **Final: 0.25 M1 + 0.75 M5-300 (weight average)** | **11.18** | **15.60** | **10.13** | **10.28** | **11.80** |
| Hishab conformer (reference) | 21.18 | 14.24 | – | – | – |

**M5-full meets all three targets** and is significantly better than M5 on every set (DL Sprint eval −2.34 [−2.67,
−2.03], FLEURS −0.62 [−1.18, −0.06], Common Voice −0.62, Kathbath −1.00); it is within 0.16 of the DL Sprint
specialist and better than the CV, Kathbath and FLEURS specialists. **M5-300 is better again where the added data is
of its kind:** FLEURS −0.88 [−1.30, −0.45] against M5-full, Common Voice −0.14 [−0.29, +0.00], DL Sprint eval and
Kathbath unchanged (−0.02, 0.00); its average is 0.26 lower (about [−0.40, −0.12] when the per-set intervals are
combined). Against M1 it ties on DL Sprint eval (+0.14 [−0.20, +0.47]) and is 2.6 to 3.4 points better on the
other three sets. The gap to Hishab on FLEURS halves (+1.11 [+0.21, +2.01], from +2.20), while M5-300 stays 9.7 points
ahead on DL Sprint eval. Both models have the size and speed of every other model here (real-time factor 0.040 to
0.052 on a T4, greedy). On DL Sprint dev, M5-300 is 0.74 behind M1 (17.48 vs 16.74): the larger eval split does not
show this.

<p align="center"><img src="figures/png/f16_data_scale.png" width="440" alt="WER against training hours for M5 (40 h), M5-full (156 h) and M5-300 (300 h) on four test sets; every set improves or stays level; M1 (60 h of DL Sprint) is a separate hollow marker."></p>

**Figure 15.** WER against training hours with the same recipe (M5, M5-full, M5-300; filled) and the in-domain M1
(hollow square, DL Sprint only). 95% cluster-bootstrap CIs.

**Weight averaging (the final model).** Averaging the weights of fine-tuned models from the same starting point
costs nothing at inference. Four candidates were fixed before any score (M5-300 alone; M5-full + M5-300; M1 + M5-300;
0.25 M1 + 0.75 M5-300), with the rule: pick the lowest average WER over three development sets (DL Sprint dev, 1,999
Common Voice dev clips and FLEURS validation, with every sentence that occurs in a training or test set removed), and
adopt it only if it beats M5-300 alone. The rule picks **0.25 M1 + 0.75 M5-300** (dev average 13.86 vs 14.21), which
is the final model. On the test sets it is the same model in a different balance: DL Sprint eval −0.31 [−0.42, −0.22]
against M5-300, Kathbath +0.21 [+0.06, +0.36], FLEURS and Common Voice n.s., average 11.80 vs 11.78. Two thirds of
its dev gain came from DL Sprint dev (6 recordings), and M1 is the DL Sprint model. The equal average of M5-full and
M5-300 would have scored 11.67 on test, but it lost on dev (13.91), so it is reported and not used.

<p align="center"><img src="figures/png/f15_weight_averaging.png" width="900" alt="(a) Dev average against test average WER for four weight-averaging candidates; the chosen 0.25 M1 + 0.75 M5-300 has the lowest dev average, 13.86, and test average 11.80. (b) Per-set difference of the chosen average against M5-300: DL Sprint dev -0.98, DL Sprint eval -0.31, Kathbath +0.21, others not significant."></p>

**Figure 16.** (a) The four pre-registered candidates: average WER over the three dev sets (used to choose) against
the average over the four test sets. (b) The chosen average against M5-300 per set (orange = dev), paired 95% CIs.

**Rescoring the final model** (measured on M5-300, before the weight average was chosen). ROVER over M5-300's own 12 sampled candidates, fixed as the target before any score,
gives DL Sprint eval 11.25 (−0.23 [−0.41, −0.08]), FLEURS 15.10 (−0.25 [−0.55, −0.03]) and Kathbath 9.94 (−0.13, n.s.),
at about 14 times the decoding cost. The oracle of the same lists is 8.22% on DL Sprint eval: 3.3 points of headroom,
of which voting recovers 7%. As in §5.9, a stronger model leaves selection less to do, and what remains is shared by
the candidates.

**Whole recordings.** Transcribing each of the 22 raw evaluation recordings end to end (20.4 h; voice detection cuts
the audio, the chunk texts are joined, no reference-guided cuts) gives 26.11% [22.89, 29.63] for the zero-shot model,
14.55% for M1, 14.62% for M5-full and **14.21% [11.59, 17.25]** for M5-300. The whole-recording WER is about 2.7 points
above the clip-level WER of the same model, because the raw audio includes material the forced-aligned clips leave out
and the cuts are not reference-guided; the fine-tuned models differ by less than the intervals.

**An independent test set: SUBAK.KO.** To check the final model on data that played no part in any choice, we added
the test split of SUBAK.KO [22] (Bangladeshi read speech: studio book reading, some broadcast clips and a folder of
second-language speakers; 6,533 clips, 20.3 h, scored once with the frozen normalizer, Modal A100). Two predictions
were fixed before scoring: the final model beats zero-shot (held: **20.25% [19.65, 20.81]** against 24.49%, −4.24
[−4.53, −3.91]; `zarifmahir21/whisper-medium-bangla`, which leads on DL Sprint eval only because it trained on that material (§5.13), scores 24.25%, −4.00 [−4.73, −3.38]),
and it lands inside its read-speech range of 10.1 to 15.6% (failed). A breakdown, also fixed in
advance, shows what the gap is made of. 30% of SUBAK.KO references contain digits; on those clips the WER is 29.9%,
on the rest 16.3% (we had predicted at most 16). Number format alone costs 3.5 WER points (1.4 on FLEURS).
Once spelling variants and number formats are discounted (§5.14), SUBAK.KO is at 11.2%, 1.7 points above FLEURS
(9.5%) instead of 4.7. That remainder is real: words seen in training are missed more often than on any other set
(13.8% against 7 to 9.5%), and the second-language speakers are the hardest part (23.1% against 20.1% for studio
reading). The training set has 7.7% of SUBAK.KO's words never seen, as for FLEURS, and those fail 61% of the time.
SUBAK.KO's own training split cannot be used: every speaker and source of its test split also occurs there.

### 5.13 Against other open Bangla models

<p align="center"><img src="figures/png/f14_baselines.png" width="900" alt="WER with confidence intervals for seven systems on four test sets; the final model is lowest on DL Sprint eval, Common Voice and Kathbath among models not trained on that material; Hishab is lower on FLEURS."></p>

**Figure 17.** The final model against the open Bangla models we scored with the same harness (greedy), with 95%
cluster-bootstrap CIs. Hollow marker: the model was trained on that material (flags set before scoring; not compared).

Four more open models were scored zero-shot: AI4Bharat's IndicConformer 600M (both heads), the DL Sprint 4.0 finalist
Team Villagers' release (faster-whisper), `zarifmahir21/whisper-medium-bangla` and `psdn-ai/bangla-asr`. **The final
model is the best rankable model on DL Sprint eval, Common Voice and Kathbath**: 17.0 points better than IndicConformer
on DL Sprint eval and 2.6 better than the Team Villagers model, whose eval row is not even clean. **FLEURS is the one
loss:** Hishab's non-commercial conformer is 1.36 [0.43, 2.29] points ahead, and IndicConformer ties (+0.12, n.s.).
Two caveats on the baselines: IndicConformer's RNN-T decoder returns an empty transcript for many clips over 15 s
(41–75% of them on DL Sprint dev), so its row uses the better head per set, which favours it; and `psdn-ai/bangla-asr`
writes case endings as separate words (প্রোগ্রাম এর), which gives 63–76% WER at a normal 10–17% CER, so it is left
out of the figure. `zarifmahir21` beats our model on DL Sprint eval (8.51%), but it was trained on our evaluation material; on the three
clean sets it is 3.6 to 4.5 points worse. **Direct evidence:** its model card names its training data, the public
dataset `zarifmahir21/bengali-asr-chunked` (13,547 chunks, 100 h). That dataset contains chunks of all 112 DL Sprint
training recordings, including all 22 of our evaluation recordings, and 13,136 of the 13,137 eight-word passages of
our DL Sprint eval references occur in it verbatim (FLEURS test, as a control: 0 of 1,845;
`analysis/zarif_overlap.py`). **Supporting evidence:** on the 92 eval clips whose reference our annotators corrected,
it is the only model closer to the original, erroneous transcript than to the corrected one (43 clips vs 27; ours 18
vs 45, zero-shot 15 vs 48), and against the corrected text it makes more errors than the final model (13.87% vs
11.54%; `analysis/labeling/memorization_check.py`). The Team Villagers model also reports DL Sprint 4.0 training
data, but its training set is not public and it does not show this pattern, so its DL Sprint row stays flagged rather
than shown to overlap.

| WER % (T4, greedy) | DL Sprint eval | FLEURS | Common Voice | Kathbath |
|---|---:|---:|---:|---:|
| **Final model** | **11.18** | 15.60 | **10.13** | **10.28** |
| Hishab conformer large (CC-BY-NC) | 21.18 | **14.24** | 7.72‡ | 8.32‡ |
| IndicConformer 600M, CTC / RNN-T | 28.13 / 31.02 | 16.03 / 15.72 | 14.04 / 13.20 | 11.20 / 10.64? |
| Team Villagers (DL Sprint 4.0 finalist) | 13.73*† | 19.42† | 15.62 | 14.65 |
| zarifmahir21/whisper-medium-bangla | 8.51* | 20.11 | 13.71 | 14.51 |
| psdn-ai/bangla-asr (WER / CER) | 75.87 / 16.9 | 69.26 | 62.69 | 66.40 / 10.2 |

\* trained on DL Sprint 4.0 data. ‡ trained on this corpus. ? training data not stated (AI4Bharat built Kathbath).
† repaired 2026-11-27: our faster-whisper path cut transcripts at 224 tokens (a CTranslate2 4.9.1 length rule); the
clips near that cap were decoded again with the fixed harness (`analysis/rescore_ct2_capped.py`; was 13.87 / 19.57).
The spelling-aware and verified-clip tables still use the original predictions.

**Reported results of other open models (not re-scored).** Several larger or newer models have published Bengali
results on the same public test sets. They use other text normalizers and sometimes other splits or samples, so they
are not paired comparisons and only indicate the order of magnitude; none of them reports results on media speech.

| Model (size, license) | Reported Bengali result | Final model, same set | Source |
|---|---|---|---|
| IndicWhisper (Whisper fine-tuned on Vistaar data) | WER Kathbath 16.6, Common Voice 24.7, FLEURS 20.9 | 10.28, 10.13, 15.60 | Vistaar [5] |
| Omnilingual ASR 7B (Meta, Apache-2.0) | WER 17.41 on Common Voice + FLEURS combined (1B: 27.23) | FLEURS 15.60, CV 10.13 | BuzzASR [16] |
| MMS-1B (Meta) | WER 33.89 on Common Voice + FLEURS combined | FLEURS 15.60, CV 10.13 | BuzzASR [16] |
| SeamlessM4T v2 large | CER about 9.0 on FLEURS (train, dev and test pooled) | CER 4.37 | Fleurs-SLU [17] |
| Voxtral-Mini 3B, Bangla fine-tune (non-commercial, training data not stated) | FLEURS WER 14.73 / CER 4.78; Kathbath 10.8 and Common Voice 17 10.32 WER (1,000-clip samples) | FLEURS 15.60 / CER 4.37; 10.28; 10.13 | model card [18] |

Every reported result is behind the final model except one FLEURS word error rate: the non-commercial Voxtral
fine-tune, four times our size, reports 14.73% WER, but its character error rate (4.78%) is higher than ours
(4.37%), so the difference is most likely in word segmentation and normalization rather than recognition. Taken
together with §5.13, the final model (764M parameters) is the strongest Bangla model under 1B parameters that we
know of: ahead on every test set except FLEURS, where the non-commercial Hishab conformer leads. No other model has
been evaluated on Bangla media speech.

### 5.14 Spelling-aware WER

WER counts ছিল for ছিলো as an error, so part of every number above is spelling convention, not recognition. As a
second metric next to the unchanged WER, the **spelling-aware WER** does not count the edits that the rules type as
*convention* or *segmentation* (§3.5), the two types the annotators confirmed as spelling only (98–99% and 83%,
§5.11). Everything else is as before: same normalizer, same alignment (its edit count equals the WER numerator on
every clip), 95% cluster-bootstrap CIs, paired tests (`analysis/spelling_aware_wer.py`).

| Spelling-aware WER % (standard WER) | DL Sprint eval | FLEURS | Common Voice | Kathbath | Average |
|---|---:|---:|---:|---:|---:|
| **Final model** | **8.82** (11.18) | 10.89 (15.60) | **6.61** (10.13) | **5.87** (10.28) | **8.04** (11.80) |
| M5-300 (300 h) | 9.07 (11.49) | 10.87 (15.35) | 6.72 (10.21) | 5.90 (10.07) | 8.14 (11.78) |
| M1 (DL Sprint, 60 h) | 9.16 (11.34) | 12.77 (18.34) | 8.80 (12.80) | 7.94 (13.48) | 9.67 (13.99) |
| Hishab conformer large | 15.40 (21.18) | **10.15** (14.24) | 3.87‡ (7.72) | 4.80‡ (8.32) | – |
| IndicConformer 600M, CTC | 23.79 (28.13) | 12.10 (16.03) | 9.77 (14.04) | 6.97 (11.20) | 13.16 (17.35) |
| Team Villagers (DL Sprint 4.0 finalist) | 11.38* (13.87) | 14.13 (19.57) | 11.57 (15.62) | 9.13 (14.65) | 11.55 (15.93) |
| zarifmahir21 | 7.61* (8.51) | 14.28 (20.11) | 9.53 (13.71) | 9.27 (14.51) | 10.17 (14.21) |
| tugstugi zero-shot | 15.82 (22.70) | 14.56 (21.54) | 10.15 (14.80) | 9.02 (14.81) | 12.39 (18.46) |

\* trained on DL Sprint 4.0 data. ‡ trained on this corpus. Not counting number-format differences as well (digits vs
spoken words) lowers the final model's numbers by at most 1.4 points (FLEURS 9.47) and changes no comparison
(`results/spelling_aware/summary.csv`, column `sa_wer_num`).

<p align="center"><img src="figures/png/f18_spelling_aware.png" width="900" alt="Standard and spelling-aware WER for seven systems on four test sets; every system drops by 15–50%, the final model stays lowest wherever the comparison is clean except FLEURS, where the gap to Hishab narrows to 0.7 points."></p>

**Figure 18.** Standard WER (hollow) and spelling-aware WER (filled, 95% CI) on the four full test sets.

**Spelling is 15–50% of a system's errors** (final model: 21% on DL Sprint, 30–43% on the read-speech sets), which is the size of the convention problem the diagnosis describes. **The conclusions do not depend on it:** the
final model stays best on DL Sprint eval, Common Voice and Kathbath among the outside models not trained on them
(paired differences −1.1 to −17.6 points, all significant except IndicConformer RNN-T on Kathbath, −0.32 [−0.60,
0.00]), and on FLEURS the lead of Hishab's conformer shrinks from 1.36 to
0.73 points [0.01, 1.48], while IndicConformer RNN-T ties (−0.50 [−1.15, +0.20]). **Much of the measured fine-tuning gain is
spelling:** on DL Sprint eval fine-tuning lowers the standard WER by 11.5 points and the spelling-aware WER by 7.0
[6.1, 8.0], so about 39% of the standard-WER reduction lies in differences the spelling-aware metric discounts; the
remaining errors fall by 44%. The metric measures what changed in the output, not what the network learned
internally, and it deliberately still counts dialect forms (নিয়া / নিয়ে) as errors, because they can carry real
lexical or grammatical differences.

**Is the metric fair to spelling and dialect?** Sun et al. call a metric dialect-robust when a change of form
costs less than a change of meaning [20]. The annotators' 742 adjudicated word pairs (381 spelling, 197 dialect, 164
different word) make this testable: for every spelling pair against every different-word pair, which one does the
metric charge less? WER cannot tell them apart (0% robust, 100% ties). The spelling-aware WER charges the spelling
variant less in 56% [51, 61] of the comparisons and more in only 1%; CER charges it less in 69% but more in 21%,
because a misspelled long word can be more characters away than a short wrong word. **No metric is robust to dialect
forms:** the spelling-aware WER in 0.5% of dialect comparisons, the best rule key in 16%, CER in 57% with 31%
reversals (`analysis/metric_robustness.py`, `results/robustness/`). This is why the spelling-aware WER stands next to
WER rather than replacing it, and why dialect forms stay counted as errors.

### 5.15 Spelling keys beyond a lookup table

A rewrite table (§3.6) can only fix words it has seen. A rule key instead treats letters as equivalent (ি/ী, ণ/ন,
শ/ষ/স, ...), so it also applies to unseen words. We score keys as same-word detectors on the human-labelled pairs:
"same word" if the keys are equal, scored against the labels spelling (should merge) and different word (should not),
split by whether the reference word occurs in the final model's training text. The extra rules of the deep key were
screened on DL Sprint train/dev error pairs only, before any label was read (ড়/র was dropped: its merged pairs were
mostly different words, পড়ে/পরে, করা/কড়া).

| Same-word detector | Precision | Recall | Recall, words unseen in training |
|---|---:|---:|---:|
| Rewrite table (§3.6) | 0.903 [0.866, 0.938] | 0.588 | 0 / 36 |
| `fold` (§3.5) | 0.982 [0.962, 0.996] | 0.570 | 0.36 [0.21, 0.53] |
| `fold` + 7 rules (deep key) | 0.978 [0.958, 0.993] | 0.693 | 0.61 [0.45, 0.77] |
| UzZaman & Khan 2004 phonetic key [21] | 0.962 [0.940, 0.981] | **0.803** | **0.78** [0.64, 0.91] |

**Rule keys work where the table cannot:** the table finds none of the spelling pairs of unseen words, the keys find
36-78% of them. The table is also the least precise detector (24 false merges, and it merges 53% of the dialect
pairs), because it learned frequent confusions, not spellings. **The 2004 key, prior work, gives the best trade-off;
our deep key does not beat it**, so the key itself is not a contribution of this work. All four pre-registered
predictions held. Caveats: the labelled pairs are a stratified sample of zero-shot errors, so precision is not a
population rate, and only 55 pairs have an unseen reference word (`analysis/spelling_keys.py`,
`results/spelling_keys/`).

### 5.16 Searching the transcripts

Is spelling normalization needed at all once the model is fine-tuned? We answer with a downstream task: keyword search
over ASR transcripts, in the style of the TREC spoken-document-retrieval evaluations. Per test set, 500 query words
were drawn by a fixed rule (not a stopword, in 2-50 clips) before any system was scored; each system's 1-best
transcripts are indexed with BM25 and scored by mean average precision (MAP, 0-100). A clip is relevant if its
reference contains the word, either in exactly that form or, in the word-family version, in any form after one
inflectional ending is removed and spelling is folded (ঢাকা, ঢাকায়, ঢাকার count as one word).

| MAP (exact form / word family) | DL Sprint eval | FLEURS | Common Voice | Kathbath |
|---|---:|---:|---:|---:|
| **Final model** | **80.9** / **83.2** | 76.7 / 79.0 | **85.7** / **87.5** | **89.9** / **92.1** |
| tugstugi zero-shot | 71.5 / 75.1 | 72.2 / 75.5 | 80.7 / 83.3 | 85.1 / 88.4 |
| Hishab conformer large | 71.2 / 74.9 | **80.5** / **82.6** | 90.5‡ / 92.1‡ | 91.8‡ / 93.5‡ |
| IndicConformer CTC | 65.3 / 69.7 | 76.4 / 78.8 | 79.7 / 81.6 | 88.2 / 90.4 |

‡ trained on this corpus's test material (Kathbath validation and Common Voice test clips are in its declared
training data, §5.13): not a fair comparison.

**A better recognizer is what makes the transcripts searchable:** fine-tuning adds 4.5 to 9.4 MAP points (exact form;
+3.5 to +8.2 with word families), significant on every set. **After fine-tuning, spelling normalization is not
needed:** matching with spelling folded adds 0.2-1.1 points to the final model, and by two one-sided tests (the
procedure of Chari et al. [19]) that gain is statistically equivalent to zero within ±1 MAP point on Common Voice and
Kathbath (90% CIs [0.27, 0.98] and [-0.28, 0.74]; DL Sprint [0.18, 1.01] misses by 0.01). The zero-shot model gains
1.2-1.9 points and is never equivalent. **Inflection is a different matter:** when every form of a word counts as a
hit, searching with exact words loses 14-26 MAP points for every system alike, so a Bangla search engine has to handle
word forms whichever model wrote the transcript; that is a property of the search, not of the recognizer. Scored as
detection instead of ranking (does a clip's transcript contain the word; per-term precision and recall), the same
picture holds: the final model's F1 is 88.2 / 86.3 / 91.4 / 93.7 against zero-shot's 82.6 / 83.7 / 88.1 / 90.7
(all differences significant), and spelling folding helps the zero-shot model more than the final one
(`analysis/keyword_detection.py`). The rewrite table helps little or hurts (vs
zero-shot: +2.3 DL Sprint, +0.2 FLEURS, -1.5 Kathbath). Of the pre-registered predictions, the fine-tuning gain held
everywhere; "spelling folding adds below 1 point" held except FLEURS (1.14); "the final model ranks first" failed on
Common Voice and Kathbath, where only Hishab, trained on those test clips, is ahead. Limitations: the queries are
single words rather than real user queries, relevance comes from references with 2-4% word errors (§5.11), only the
1-best transcript is searched, and searching whole sentences on FLEURS is at the ceiling (MAP 100 for every system)
(`analysis/retrieval.py`, `analysis/equivalence_tost.py`, `results/retrieval*`, `results/robustness/tost.csv`).

### 5.17 Errors on meaning-carrying words

WER treats every word alike. Splitting each reference into function words (the 200 most frequent words of the DL
Sprint training text: না, আমি, করে, ছিল, ...) and content words (everything else: names, places, rare words) shows
where the remaining errors are.

| Error rate %, function words / content words | DL Sprint eval | FLEURS | Common Voice | Kathbath |
|---|---:|---:|---:|---:|
| tugstugi zero-shot | 15.1 / 23.5 | 7.5 / 21.5 | 9.4 / 14.5 | 6.3 / 14.2 |
| Rewrite table on zero-shot (§3.6) | 6.9 / 20.5 | 3.7 / 21.1 | - | 3.3 / 15.4 |
| **Final model** | **4.1** / **13.5** | 3.8 / 16.9 | 4.3 / **10.7** | 3.1 / **10.6** |
| Hishab conformer large | 12.3 / 24.1 | 4.3 / **15.0** | 4.2‡ / 8.3‡ | 3.0‡ / 8.6‡ |
| IndicConformer CTC | 21.3 / 30.7 | 4.3 / 17.9 | 5.7 / 15.0 | 4.0 / 11.9 |

**Fine-tuning removes function-word errors far more than content-word errors** (DL Sprint: -73% vs -43%), so the
final model's remaining errors sit in the words that carry the meaning; its content-word error rate is above its WER
on every set, and the relative fine-tuning gain is smaller on content words than on WER (both pre-registered, both
held; `analysis/meaning_errors.py`). On content words the final model is the best rankable system on DL Sprint,
Common Voice and Kathbath; Hishab's FLEURS lead is a content-word lead (15.0 vs 16.9), which matches §5.10: most of its
lead is formal and technical vocabulary misheard in read speech. **The rewrite table trades spelling fixes for meaning errors on read speech:** it removes
most spelling-pair errors but adds substitutions the annotators labelled as different words (FLEURS 3.8 -> 5.6 per
1,000 words, Kathbath 1.2 -> 1.7), for example turning a correct পিসি ('PC') into পিশি ('aunt'), a convention it
learned from DL Sprint drama. Caveats: "function word" is a frequency cut-off, not a part-of-speech tag, and the
labelled pair lists come from zero-shot errors, so the pair counts are lower bounds.

### 5.18 Release

The final model is published at [huggingface.co/OmiKhan/bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium) under Apache-2.0 (model card: `docs/model_card.md`). It is
built from M1 and M5-300 by `runs/release_model.py`, which also checks it: transcribing the first 20 FLEURS test clips
on a CPU gives the same text as the scored Kaggle run on all 20. Data terms: `docs/DATA_LICENSES.md`.

Three faster versions are published too (December 2026, Apache-2.0; cards in `docs/model_cards/`, numbers in §5.19).
Before upload, each local copy was checked against its scored run (200 DL Sprint eval clips on the RTX 3060 against the
A100 outputs: 194-198 of 200 clips identical), and each card's example was run from the Hub with an empty cache.

| Model | What it is | 1 min of audio (RTX 3060, batch 1) | WER: DL Sprint eval / FLEURS / CV / Kathbath |
|---|---|---|---|
| [bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium) | The final model | 14.9 s | 11.17 / 15.60 / 10.14 / 10.28 |
| [bangla-asr-whisper-medium-ct2](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-ct2) | Same weights in CTranslate2 (faster-whisper) | 5.3 s | 11.33 / 16.22 / 10.16 / 10.24 |
| [bangla-asr-whisper-medium-distil](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-distil) | Distilled student, 4 of 24 decoder layers, 4 epochs | 3.2 s | 12.27 / 16.67 / 12.41 / 10.88 |
| [bangla-asr-whisper-medium-live-ct2](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-live-ct2) | The 2-epoch student in CTranslate2; the live captions model | 1.7 s | 13.02 / 17.94 / 13.05 / 11.50 |

With ctranslate2 4.9.1, set `model.max_length = 880`: it stops writing at half of `max_length`, and faster-whisper's
default (448) cuts transcripts at 224 tokens.

### 5.19 Fast decoding, a distilled student, context, and live captions

What it costs to make the final model fast and live, measured against the same frozen evaluation. Speed is on an
RTX 3060, batch 1, 200 DL Sprint eval clips (real-time factor = decode time / audio time; lower is faster); WER
differences are paired cluster-bootstrap 95% CIs against the final model (11.17% on DL Sprint eval, A100).

| Version | DL Sprint eval WER | Speed (RTF) | Note |
|---|---|---|---|
| Final model, Hugging Face fp16 | 11.17 | 0.248 | baseline |
| Same weights in CTranslate2, float16 | 11.33 (+0.15 [-0.12, +0.49]) | 0.088 (2.8x) | FLEURS +0.62 [+0.16, +1.18]; Kathbath, CV equal |
| CTranslate2, 8-bit weights | 11.33 | 0.108 (2.3x) | 0.9 GB less GPU memory, same WER as float16; CV +0.07 [-0.03, +0.16] |
| Vocabulary trimmed to the Bangla tokenizer | identical on all 646 dev clips | ~4% faster | 51,865 -> 13,608 tokens, 5.1% fewer parameters |
| Distilled student, 4 of 24 decoder layers | 12.93 (+1.75 [+1.40, +2.16]) | 0.058 (4.3x); 0.029 in CTranslate2 (8.5x) | passes the rule fixed before training: at most +2.5, at least 3x faster; FLEURS +2.13, Kathbath +1.10, CV +2.89; same WER in CTranslate2 (13.02) |
| Distilled student, 2 decoder layers | 21.22 (+10.05) | - | fails |
| Same 4-layer student, trained 4 epochs | 12.27 (+1.10 [+0.81, +1.41]) | 0.054 (4.6x; same architecture, so the spread against 0.058 is run-to-run) | follow-up after the rule: -0.65 vs 2 epochs; FLEURS +1.07, Kathbath +0.60, CV +2.27 |
| Distilled student, 8 decoder layers | 11.82 (+0.65 [+0.41, +0.92]) | 0.105 (2.4x); 0.045 in CTranslate2 (5.5x) | misses the 3x rule; FLEURS +0.77, Kathbath +0.47, CV +1.83 |

- **Why Bangla decoding is slow.** Whisper's original tokenizer needs 9.1x as many tokens for a Bangla FLEURS
  sentence as for its English translation; the Bangla tokenizer inherited from the Bengali.AI checkpoint cuts that
  2.6x. Decoder steps dominate, so a shallower decoder is the right target.
- **What distillation costs.** The student's 2,101 extra edits are mostly near-miss spellings (+925) and deletions
  (+343); the share of spelling/dialect-variant errors does not rise (30.4% -> 29.1%).
- **Context.** Prompting the final model with its own previous clip makes it collapse (eval 11.33 -> 43.32%): it
  was never trained with prompts. One epoch of prompt-aware fine-tuning removes the collapse, but with context it
  scores 11.80% (+0.47 [+0.14, +0.78] vs the final model without context). Without context the same model scores
  11.77%, so the prompt itself adds +0.03 [-0.10, +0.17]; words repeated within a recording gain nothing either.
- **Noise is not the problem.** WER does not change with estimated SNR on DL Sprint eval (10.8% below 5 dB, 9.8%
  above 30 dB, Spearman rho -0.02).
- **Live captions.** Local agreement (LocalAgreement-2) with the student on the first 10 minutes of the 22 eval
  recordings: with 2 s chunks, +1.47 [+0.03, +4.01] WER over offline decoding of the same audio at a median delay of
  3.6 s; with 1 s chunks, 1.8 s delay but +7.67 [+3.79, +14.27]; 3 s chunks are no better than 2 s (+1.37, 5.7 s
  delay) and 0.5 s chunks are unusable (36.9%). Wrong and dropped words are more common within 1 s of buffer cuts, and
  prompting the prompt-trained model with the committed text does not help (2 s chunks: -0.35 [-2.70, +1.29]). The web
  demo has a Live mode (local server) built on this.
- **What the streaming cost is made of.** Almost all inserted words: with 2 s chunks the student's substitutions and
  deletions change by -0.26 [-0.81, +0.20] while insertions add +1.73 [+0.27, +4.19]. Most are repetition loops (one
  word written dozens of times); with every run of 5+ identical words cut to one, a check chosen after seeing the
  outputs, the 2 s cost is +0.36 [-0.13, +0.98] and the 1 s cost +2.35 [+1.44, +3.48].
- **A repeat guard makes 1 s chunks usable.** A phrase said 5 or more times in a row is cut to one before two decodes
  are compared, and the number of new tokens is capped by the audio length. It was chosen on 6 dev recordings and run
  once on eval. With 1 s chunks WER falls from 24.27% to 18.75% (-5.52 [-11.28, -2.06]) at the same 1.8 s median delay,
  +2.15 [+1.21, +3.38] over offline. That is level with unguarded 2 s chunks (+0.68 [-0.86, +1.63]) at half the delay.
  With 2 s chunks it scores 16.88%, +0.29 [-0.41, +0.98] over offline. The idea came from looking at eval outputs; the
  settings did not. A silence filter, tested the same way on dev, made WER worse (39.20% to 48.77% with 1 s chunks)
  and was dropped.
- **Correction: a second decode in our own setup.** With word times on, faster-whisper decodes again whatever follows the
  last word, even 0.1-0.3 s, and the model invents words there. All live rows above include it. `--min_leftover_s 1`
  switches it off. Tested again with rules fixed first: chosen on dev, run once on eval (the same 22 recordings as
  before). Together with the guard and a silence cut (audio after the last speech is never decoded, words are final after
  a 1.5 s pause), 1 s chunks score **17.08%**, +0.48 [-0.23, +1.05] over offline at a 1.7 s median delay. With 2 s chunks
  and the guard: 16.65%, +0.05 [-0.65, +0.70] at 3.5 s. Switching off the second decode alone gives -1.06 [-2.20, -0.14]
  with 1 s chunks, less than half of what we predicted, and nothing with 2 s; it also cuts decoding time by about 43%.
  This is what the live demo runs.
- **Where the repeats are (`analysis/stream_loops.py`, after the fact).** With 1 s chunks there are 41 loops in 14
  recordings, 1,329 words; 99% of these words are in loops with at most one reference word per five repeats, 60% in
  loops with no reference word at all: the model repeats itself where there is little or no speech. One recording holds
  48% of them; without it the guard's gain is -3.02 with 1 s chunks (instead of -5.52) and -0.28 with 2 s.
- **The final model streamed.** Without the second decode it pays +7.03 [+3.62, +11.04] with 1 s chunks and +3.50
  [+1.37, +5.86] with 2 s over its own offline decoding (14.43%), and does not differ significantly from the student (21.46%
  vs 23.20% and 17.93% vs 18.18%). It was not run with the guard or the silence cut. Its median delay is 1.9 s and 3.8 s,
  and it is more than 2 s behind in 80 of 13,200 decodes with 1 s chunks. With the second decode it was 3,222, which we
  had reported as "falls behind live audio".
- **Live version 1 (git tag [`live-v1`](https://github.com/omikhan4901/asr/tree/live-v1)).** The 1 s setting above
  (student in CTranslate2, agreement of two decodes, repeat guard 5, silence cut with a 1.5 s pause, no second decode of
  leftovers under 1 s) is frozen as version 1. It runs publicly at [asr.omikhan.com](https://asr.omikhan.com) (microphone
  in the browser, one L4 GPU on Modal, 10 minutes per session).
- **Under 1 s did not work.** On the RTX 3060, with the rule fixed on 6 dev recordings first: version 1 scores 17.13% at
  a 1.87 s median delay on eval; 0.75 s chunks 17.31% at 1.44 s (+0.19 [-0.12, +0.50]); making a word final after one
  decode once 0.5 s of audio follows it gives 18.21% at 1.41 s (1 s chunks) and 19.19% at 1.00 s (0.5 s chunks, once more
  than 2 s behind). The target, under 1 s at most 1 point worse, was not reached: every step to a shorter delay costs
  accuracy, because Whisper decodes the recent audio again at every step.
- **Against other live Bangla models, same audio, references, normalizer and clock.** Vosk's small Bangla streaming
  model (CPU, beam search with its pause rules, chosen on dev) scores 30.10% at 0.62 s; SraVaani-0.5-live (RTX 3060,
  1040 ms lookahead, chosen on dev) 34.57% at 0.98 s and does not keep up. Version 1 is 11 to 18 points better (paired
  CIs exclude 0); at about 1 s delay, 19.19% against 34.57%. For the other models a word counts as final from the first
  moment it stops changing, which favours them. Without spelling and number edits the gap to Vosk stays (14.37% vs
  25.40%). Not run: SPRING Lab's Bangla model, and other Whisper models with our loop (stopped once the picture was
  clear). Code: `pipeline/stream_native.py`.

<p align="center"><img src="figures/png/f19_speed_vs_wer.png" width="420" alt="DL Sprint eval WER against decode time on an RTX 3060: final model 11.2% at 0.248, CTranslate2 11.3% at 0.088 and 0.108, 4-layer student 12.9% at 0.058 and 0.029."></p>

Code: `pipeline/convert_ct2.py`, `pipeline/trim_vocab.py`, `pipeline/11_finetune.py --method distill` and
`--prompt_prev_prob`, `pipeline/eval_context.py`, `pipeline/stream_sim.py`, `analysis/speed_bench.py`,
`analysis/snr_bins.py`, `analysis/stream_error_types.py`; Modal runs through `pipeline/modal_launch.py run`. The students are released on Hugging Face (see the model cards).

---

## 6. Analysis

**Why rescoring plateaus.** Two mechanisms limit selection. The first is *coverage*: about half of the errors
have no correct candidate, so the best possible selector is bounded long before it reaches the reference.
The second is *consensus*: MBR is a weighted majority vote, so it can only fix a word that most candidates
already write correctly, and on those words greedy decoding is usually right already. Spelling and dialect
variants are exactly the errors the candidates share: all 12 candidates agree on the wrong form far more often
for variants than for other errors. A better voter cannot fix a convention the whole list shares; the
reference spelling has to enter the list, or the model has to learn it. List correction and fine-tuning test both routes,
and both work as predicted.

**How general the diagnosis is.** MBR gives at most a small fraction of the oracle headroom for tugstugi on
every set, agreement predicts errors with AUROC 0.76–0.84, and roughly 40–50% of tugstugi's errors are
variants. The variant share rises as models improve: weak models make so many acoustic errors that spelling
hardly matters, while for the best models it becomes a large part of what is left. For the weaker BanglaASR
model MBR is harmful: when most candidates are wrong, the majority is wrong too.

**What we cannot claim.** The error types come from rules; the human labels give their precision (§5.11), which
is high for the spelling convention and mixed for near misses. The disagreements between the two annotators were
settled without re-listening to the audio (§5.11). The
evaluation clips are cut with the help of the reference, so the numbers measure recognition on well-cut clips
from long media recordings, not end-to-end transcription of a raw recording; we never call this long-form
recognition. Commercial systems report much lower Bengali WER on other benchmarks, so every comparison is
among open models. Fine-tuned systems are compared with zero-shot ones; the Hishab model fine-tuned on the
same data would be the fully fair comparison.

**Threats to validity.** The DL Sprint split shares narrators and serialized stories between training and
evaluation, which can favor fine-tuned systems and rules learned from training text; FLEURS, Kathbath and
Common Voice share no recording, speaker or sentence with our training data (§4) and are the strict test (and there
the fine-tuning gains of the in-domain model are smaller: −1.3 to −3.2 points). Our final model also passes the test
that exposed a contaminated baseline: on the DL Sprint clips whose reference the annotators corrected it is closer to
the corrected text than to the original (45 clips vs 18), as a model that has not seen these transcripts should be. The DL Sprint references may be partly machine-generated [4]; against the verified
references every model's WER changes by less than 2 points and the order of the systems is unchanged (§5.11). Greedy output depends slightly on batch size and GPU, so every row of a
comparison uses one batch size, and rows from two GPU types (A100, T4) are mixed only after checking that the
same model gives the same WER on both (within 0.01 points). Kathbath results use its validation split, and the DL Sprint
test is our held-out recordings rather than the hidden competition test.

---

## 7. Conclusion

N-best rescoring of a Bangla Whisper model stalls because the errors that remain are shared by the
candidates. After rebuilding the evaluation with forced-aligned references, a frozen normalizer and a greedy
baseline, MBR no longer beats greedy decoding on media speech, although a perfect selector would gain 4.12
points. Counting how many candidates contain each word shows why: 57% of errors appear in no candidate, MBR
only fixes what most candidates already agree on, and about 41% of errors are spelling and dialect variants
that the whole list shares. Fixing the cause works in both ways we predicted: adding learned spelling variants
to the candidate lists takes DL Sprint eval from 22.71% to 17.46% without retraining the speech model, and fine-tuning takes it to
11.34%, with all five predictions derived from the diagnosis holding. Stacking the two adds little (10.89%): after
fine-tuning, spelling expansion no longer raises the oracle, and what remains is mostly selection-proof. Across
four Bangla corpora each training set wins its own test set, and a merged 40 h set gives the best average
(13.18%), so a model should be trained on mixed sources, without forcing one spelling convention, and
selected on the average rather than on in-domain dev data, which rewards over-fitting. Following that rule with all
the data we have (300 h), and a weight average chosen on development data, gives one Whisper-medium model with
11.18% on DL Sprint and an average of 11.80% over the four test sets: the best open model we know of on Bangla media
speech, and on every clean test set except FLEURS; rescoring its candidates adds only 0.1 to 0.25 points. Against 605 human-verified references the picture
holds: about 2% of DL Sprint reference words are wrong, most of the errors no candidate can fix are spelling, dialect
or transcript errors rather than recognizer errors, and every model's WER moves by less than 2 points. A
spelling-aware WER that does not count the confirmed spelling differences (8.04% average for the final model) leaves
the conclusions unchanged and shows that about 39% of the standard-WER reduction on DL Sprint lies in differences it
discounts: the remaining errors fall by 44%. WER charges a spelling variant exactly like a wrong word, while the
spelling-aware WER charges it less in most comparisons and almost never more; no metric we tested handles dialect
forms. Three follow-up questions sharpen what the spelling result means. Rule-based spelling keys handle words never
seen in training, which a learned rewrite table cannot (and a 2004 phonetic key does it best). For keyword search over
the transcripts, a better recognizer is what helps (+4.5 to +9.4 MAP), and after fine-tuning spelling normalization is
statistically equivalent to no gain on two of the read-speech sets; handling inflected word forms matters far more,
for every system alike. And the errors that remain sit in content words (13.5% vs 4.1% on function words on DL
Sprint), the words that carry the meaning. The model is checked for contamination against every test
set and released under Apache-2.0, with the segmentation, the verified references and the scoring code.

**Future work.** (1) An independent, multi-domain evaluation the model played no part in: conversational, regional
and noisy Bangla (for example Vaani, BanSpeech, IndicVoices; SUBAK.KO read speech is in §5.12). Ben-10 is not independent for us, because the
base model was trained on it. (2) Error analysis on the weaker sets (FLEURS, dialectal speech), then targeted data
rather than more hours. Numbers are a known weak spot: the training text mixes digits and number words, and in digit mode the model guesses
sound-alike values on casual speech; a short retraining on spoken-word numbers fixes this but drifts elsewhere, so it
belongs in a full retrain (notebook 11). (3) More verified references, and a spelling-aware metric whose boundary between spelling
and dialect is validated on a random rather than a frequency-ranked sample of word pairs. (4) The same diagnosis on a
second model family, to test whether the mechanism is general. (5) Deployment: the model already runs at a real-time
factor of about 0.04 on a T4 (0.09 on whole recordings with voice detection); memory use, CPU speed and quantization
are not measured yet.

---

## Setup

Python 3.12 or newer (developed on 3.13). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[all,dev]"
python tests/test_smoke.py       # quick check; needs no data or GPU
```

`tests/test_mbr.py`, `tests/test_variants.py` and `tests/test_list_correction.py` run the same way (they are scripts, not
pytest files).

Run every script from the repository root. A CUDA GPU is needed for fine-tuning (we used a Modal A100-40GB) and
recommended for scoring (a 12 GB RTX 3060 or a Kaggle T4 is enough). The cloud runners need a Modal account
(`pipeline/modal_launch.py`); the Kaggle notebooks in `notebooks/` read their inputs from our private Hugging Face
dataset, so point them at your own copy.

## Data

Audio, trained models and large intermediate files are not in the repository (`data/` is git-ignored). Every
reported number can still be checked without audio: `results/` holds each system's predictions, metrics with
confidence intervals, and paired tests. To rerun from audio:

| Corpus | Used for | Source | License | Prepared by |
|---|---|---|---|---|
| DL Sprint 4.0 training recordings (Bengali-Loop [1]) | media-speech train / dev / eval | BUET DL Sprint 4.0 Kaggle competition (long-form ASR track); audio in `data/raw/train/audio`, transcripts in `data/raw/train/annotation` | no license stated; treated as permissive, removed on request | `pipeline/01_segment.py`, `pipeline/02_split.py` |
| FLEURS, Bengali | test | `google/fleurs` (`bn_in`) on Hugging Face | CC BY 4.0 | `pipeline/data/prepare_hf.py --preset fleurs` |
| Kathbath, Bengali | test (valid split), training | `ai4bharat/Kathbath` on Hugging Face (accept the terms first) | CC BY 4.0 | `prepare_hf.py --preset kathbath`, `prepare_matrix.py kathbath` |
| Shrutilipi, Bengali | training | `ai4bharat/Shrutilipi` on Hugging Face (accept the terms first) | CC BY 4.0 | `pipeline/data/prepare_matrix.py shrutilipi` |
| Common Voice 27.0, Bengali | test, training | Mozilla Common Voice, extracted to `data/CommonVoiceCorpus/bn/` | CC0 | `pipeline/data/prepare_cv.py`, `prepare_matrix.py cv` |
| OpenSLR 53 | extra training hours (final model) | [openslr.org/resources/53](https://www.openslr.org/resources/53) | CC BY-SA 4.0 | `pipeline/data/prepare_openslr53.py` |

The repository holds no audio, only transcripts next to model outputs and the verified references; what that means for
each corpus, including how we treat the DL Sprint data (no license stated: used as permissive, removed on request), is in
[`docs/DATA_LICENSES.md`](docs/DATA_LICENSES.md).

## Reproducing

The commands below assume the setup above (on Windows the original runs used the repository root as the virtual
environment, so older runbooks call `./Scripts/python.exe`).

**Every result is in `results/`:** per-system predictions (`predictions.jsonl`) and metrics with confidence intervals
(`metrics.json`) under `results/{zeroshot,modal,kaggle}/<test set>/<system>/`, paired tests in `results/compare/`,
list correction and stacking in `results/list_correction/` and `results/stacking/`, model combinations in `results/ensemble/`,
and the human-label summaries in `results/labels/`. The per-error tables of `analysis/error_types.py` are not
committed (they are large and regenerated in minutes from the predictions). Audio and trained models are not in the
repository.

| Step | Command |
|---|---|
| Segmentation (forced alignment) | `pipeline/01_segment.py`, then `pipeline/02_split.py` |
| Zero-shot scoring (the frozen harness) | `pipeline/eval_zero_shot.py --manifest <csv> --model <hf id or folder> [--adapter <LoRA>]` |
| 12-best + exact scores | `pipeline/03_generate_nbest.py`, `pipeline/rescore_nbest.py` |
| Anatomy, error types, agreement signal | `analysis/agreement.py`, `analysis/error_types.py`, `analysis/agreement_signal.py` |
| Paired comparisons | `analysis/paired_compare.py` |
| List correction (speech model not retrained) | `pipeline/12_raise_ceiling.py` (`runs/list_correction.sh`) |
| Fine-tuning | `pipeline/11_finetune.py` (locally) or `pipeline/modal_launch.py train` (cloud A100) |
| Fine-tuning analysis | `runs/finetuning_analysis.sh` |
| Model averaging, beam search (Kaggle jobs `soup:`, `beam:`) | `pipeline/make_soup.py`, `pipeline/eval_zero_shot.py --num_beams` |
| Model selection on mixed dev; outside baselines (Kaggle jobs `dev:`, `soup:`, `zs:`) | `runs/prepare_mixed_dev.py`, `pipeline/kaggle_jobs.py` |
| Spelling-aware WER (second metric) | `analysis/spelling_aware_wer.py` |
| Human labels: import, agreement, settled disagreements, WER vs verified references | `analysis/labeling/import_labels.py` (`--snapshot results/labels/snapshot_<time>.json` offline; settled answers in `results/labels/adjudication.json`), `analysis/labeling/noise_by_alignment.py`, `analysis/labeling/adjudication_sensitivity.py` |
| Combining models; gap to Hishab | `analysis/cross_model_rover.py`, `analysis/hishab_gap.py` |
| Whole-recording evaluation | `pipeline/eval_longform.py` (Kaggle job `longform:`; data `runs/upload_longform.sh`) |
| OpenSLR 53 with joined clips; merged training lists | `pipeline/data/prepare_openslr53.py`, `pipeline/data/prepare_matrix.py merged` |
| Cloud inference (Kaggle T4) | `notebooks/kaggle_jobs.ipynb` → `pipeline/kaggle_jobs.py` |
| Result notebooks (read the saved results; seconds, no GPU) | `notebooks/README.md`, `notebooks/build_notebooks.py` |
| Figures and tables | `figures/scripts/*.py` (data in `figures/data/`, PDF in `figures/`, PNG in `figures/png/`, tables in `figures/tables/`); overview diagram `figures/pipeline_overview.drawio` (draw.io) |

**File names.** Result folders, runners and figures have descriptive names (October 2026); the provenance records
(`run_info.json`) beside each result keep the command lines and paths exactly as they were run.

**Reading `metrics.json`.** The `decoding` field reads `greedy` for every row, beam search included; a beam-search
row is identified by its `num_beams` field (> 1) and its output folder name (`*_beam5*`). This affects only that
label: the WER, CER and confidence intervals in the file are computed from the predictions as decoded.

Tests: see [Setup](#setup).
Step-by-step guide for the cloud runs: [`docs/RUNBOOK_finetuning.md`](docs/RUNBOOK_finetuning.md).

**Layout.** `src/bangla_asr/` (config, text normalization and WER, forced aligner, Whisper wrapper and N-best
generator, MBR / n-gram LM / convention rewriter / ROVER), `pipeline/` (numbered pipeline steps, fine-tuning,
cloud runners), `analysis/` (every analysis behind the numbers above), `runs/` (resumable batch runners),
`figures/`, `labeling_site/` (the team's labeling tool), `web/` (subtitle demo).

---

## References

1. Bengali-Loop: community benchmarks for long-form Bangla ASR and speaker diarization. arXiv:2602.14291.
2. DL Sprint 4.0 system papers. arXiv:2602.23070, arXiv:2602.21183, arXiv:2602.21741, arXiv:2602.22935.
3. Bhuiyan et al. Bangla-WhisperDiar. arXiv:2605.08214.
4. Sakib et al. ShobdoSetu: a data-centric framework for Bengali long-form speech recognition. arXiv:2603.19256.
5. Bhogale et al. Vistaar: diverse benchmarks and training sets for Indian language ASR. Interspeech 2023, arXiv:2305.15386.
6. Bhogale et al. Voice of India. arXiv:2604.19151.
7. Jinnai. Re-evaluating minimum Bayes risk decoding for automatic speech recognition. arXiv:2510.19471.
8. Novosad. The anatomy of the CTC oracle gap. arXiv:2606.23306.
9. PERL (word coverage of N-best lists for Chinese ASR error correction). arXiv:2412.03230.
10. Guo et al. A spelling correction model for end-to-end speech recognition. arXiv:1902.07178.
11. Chen et al. HyPoradise: an open baseline for generative speech recognition with large language models. arXiv:2309.15701.
12. Guha et al. Unsupervised language-agnostic WER standardization. arXiv:2303.05046.
13. Bhogale et al. Vimarsha. arXiv:2609.24199.
14. What is lost in normalization? Exploring pitfalls in multilingual ASR model evaluations. EMNLP 2024, arXiv:2409.02449.
15. asr_eval. arXiv:2601.20992.
16. Singh et al. BuzzASR: a swarm of 100+ monolingual speech recognition models. arXiv:2609.09554 (Tables 7 and 8).
17. Fleurs-SLU: a massively multilingual benchmark for spoken language understanding. arXiv:2501.06117.
18. ehzawad/Voxtral-Mini-3B-2507-bn-BD, model card, Hugging Face (2026).
19. Chari, MacAvaney and Ounis. On the effects of regional spelling conventions in retrieval models. SIGIR 2023, doi:10.1145/3539618.3592030.
20. Sun et al. Dialect-robust evaluation of generated text. ACL 2023, pages 6010-6028.
21. UzZaman and Khan. A Bangla phonetic encoding for better spelling suggestions. ICCIT 2004.
22. SUBAK.KO Bangladeshi Bangla speech corpus, SUST CSE speech group. Hugging Face dataset SUST-CSE-Speech/SUBAK.KO, CC-BY-4.0.

Data: DL Sprint 4.0 / Bengali-Loop (CC-BY-4.0), FLEURS (CC-BY-4.0), Kathbath (CC-BY-4.0), Common Voice (CC0).
Base model: `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` (Apache-2.0).
