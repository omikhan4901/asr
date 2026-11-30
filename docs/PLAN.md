# CSE499B Research Plan — Bangla ASR

*Written 2026-10-06. This is the working plan from now to submission. Update it as decisions are made.*

---

## 0. One-paragraph summary

499A showed that MBR rescoring of a frozen Bangla Whisper model recovers ~41% of the oracle gap and then stops. 499B answers **why it stops** and then **removes the cause** to produce a model with the lowest WER we can get on as many public Bangla test sets as possible. The "why" is measured, not argued: for every word, we count how many of the N candidates got it right. Errors that *no* candidate gets right cannot be fixed by any rescorer, and we classify those errors (spelling convention, dialect form, reference noise, genuine acoustic error). The "fix" has three layers: (1) put the missing correct answer *into* the candidate list (hypothesis expansion + an LM that knows the target spelling convention), (2) fine-tune so the model stops producing those errors, and (3) train one model on harmonized multi-corpus data and release it. Every result is reported per test set under one frozen evaluation harness, with all public Bangla models re-evaluated in that same harness so the "best on most test sets" claim is fair.

---

## 1. Novelty check (what already exists, and how we differ)

I searched recent work (2023–Sept 2026). The ideas below are **already published**, so we must cite them and **must not claim them as ours**:

| Existing work | What it does | Risk to us | How we stay different |
|---|---|---|---|
| Novosad, *The Anatomy of the CTC Oracle Gap* (arXiv 2606.23306, June 2026) | Decomposes the N-best oracle gap for **CTC models on English** into "acoustic exhaustion" (score–WER correlation decays) and "linguistic recovery" (MBR + RoBERTa LM recovers part) | **High for the framing "why rescoring plateaus"** | We study an **attention encoder-decoder (Whisper)** on **Bangla**; our decomposition is by *candidate agreement per word* and by *linguistic error type* (convention / dialect / reference noise). They never touch orthography, dialect, or reference noise. Cite them as the closest prior work and position ours as the complementary, morphologically rich / AED case. |
| Jinnai, *Re-evaluating MBR Decoding for ASR* (arXiv 2510.19471) | MBR beats beam search for Whisper (English, Japanese) | MBR itself is not novel | We never claim MBR as a contribution. MBR is a tool in our analysis. |
| Vimarsha (Bhogale et al., arXiv 2609.24199, Sept 2026) | Indian-language ASR benchmark (22 langs incl. Bengali) with a **lattice of valid spelling variants** in the metric | **High if we propose a spelling-variant-aware WER** | **We do not propose a new metric.** Our headline is strict WER. We use spelling analysis to explain *model and rescoring behaviour* and to harmonize *training targets*, which Vimarsha does not do. Cite it. |
| *What is lost in Normalization?* (EMNLP 2024, arXiv 2409.02449) | Whisper's normalizer strips Indic vowel signs and inflates scores | Reviewers will check our normalizer | Our normalizer never removes vowel signs; we publish it and report the exact rule. |
| Guha et al., *Unsupervised Language-agnostic WER Standardization* (arXiv 2303.05046) | Learns spelling/segmentation normalization pairs for WER | Same as Vimarsha | Same answer: we harmonize training data, not the metric. |
| Swiss German subtitle-aligned Whisper (arXiv 2606.07608) | Shows benchmark contamination and **convention mismatch** inflate WER; separates "content WER" from stylistic variation | Medium: "convention mismatch" as a theme | Different language and different question. We link convention mismatch to the **selection ceiling of rescoring**, which they do not study. Cite it as support. |
| Bengali-Loop (arXiv 2602.14291) = the DL Sprint 4.0 data (191 recordings, 158.6h, CC-BY-4.0) | Long-form Bangla benchmark; Tugstugi baseline 34.07% WER on 37 test recordings | None, it is our dataset | Cite as the dataset. |
| DL Sprint 4.0 team papers (Bhuiyan et al. 2605.08214; 2602.23070; 2602.21183; 2602.21741; 2602.22935) | Fine-tune Whisper-medium, Demucs, VAD windowing, CTC forced alignment | "Fine-tune + Demucs + VAD" is not novel | These become **baselines to beat**, not contributions. |
| ShobdoSetu (Sakib et al., arXiv 2603.19256, Feb 2026), DL Sprint team | Fine-tunes tugstugi Whisper-medium on ~21k chunks of DL Sprint train (75 files matched to YouTube subtitle timestamps; Gemini-checked chunk boundaries; Gemini replaces Hindi/other-script tokens in the *training references*; "muffled-zone" augmentation). **15.55% WER private LB** (16.75% val). States the DL Sprint ground truth is **YouTube Chirp auto-generated transcripts** | Low for our claims: no N-best, MBR, oracle, agreement, orthography, dialect, or reference-noise analysis; their normalization fixes script mixing, not spelling conventions | A **strong baseline** for DL Sprint (same base model) and **support for RQ2**: if the references are machine-generated, "WER" partly measures agreement with Chirp's conventions. Our verified-300 set quantifies this directly. Cite prominently |
| Bengali.AI 2023 1st place (Whisper-medium on OpenSLR 37/53, MadASR, Shrutilipi, MaCro, Kathbath + pseudo-labels) | "Train on everything" for Bangla | "Merge all datasets" is not novel | Our merge experiment is about **convention harmonization** of the merged targets and a **train×test transfer matrix**, not "more data". |
| Vistaar / IndicWhisper (Interspeech 2023) | Multi-benchmark Indic ASR, Bengali numbers on Kathbath, FLEURS, CV | Baseline numbers | Baselines to beat; re-evaluated in our harness. |
| LLM generative error correction (HyPoradise, GenSEC, etc.) | LLM rewrites from N-best | Our "expansion" step is related | Ours is a cheap, data-learned convention transducer + n-gram LM, motivated by the agreement analysis. We include an LLM-correction comparison only if budget allows, and cite this line of work. |

**Second sweep (2026-10-08): new prior work and how it changes our claims**

| Work | What it does | Effect on us |
|---|---|---|
| PERL (arXiv 2412.03230, Chinese GER) | Defines **Wrong Character Coverage**: for each 1-best error, the share of N-best candidates containing the correct character; reports it vs n on AISHELL-1; no error typing | **Our per-word agreement count is essentially this metric at word level.** Claim 1 must not present the metric as new; cite PERL. Novel part = typing the uncovered errors linguistically, explaining MBR's plateau with the agreement-vs-MBR-fix curve, AED/Whisper, Bangla, before/after fine-tuning |
| Faria et al., *Toward Zero Oracle WER on Switchboard* (Interspeech 2022) | Compositional (word-level) oracle across systems | Cite for the compositional/coverage bound |
| Guo et al., *A Spelling Correction Model for E2E ASR* (arXiv 1902.07178) | Applies a text-trained spelling corrector to the N-best, **halving oracle WER**, then LM rescoring | **Hypothesis expansion is not a new method.** Claim 4 is reframed: targeted expansion is a *test of the diagnosis* (does adding exactly the convention variants close exactly the convention share?), not a contribution in itself |
| ProGRes (arXiv 2409.00217) | LLM-generated hypotheses added to the N-best | Same as above; cite |
| *Beyond WER: Probing Whisper's Sub-token Decoder* (EMNLP 2025, arXiv 2509.25516) | Low-resource languages get fewer diverse alternative candidates in Whisper's beam | **Supports** Claim 1; cite as motivation |
| Ma et al., *ASR Error Correction using LLMs* (arXiv 2409.09554) | Whisper N-best lists have low diversity; candidates often differ only in formatting | Supports Claim 1; cite |
| Confusion-network decoding of Whisper N-best (in arXiv 2603.25150, English L2) | CN decoding beats 1-best for Whisper | A word-level combination baseline we should include |
| *Exploration of Whisper fine-tuning strategies for low-resource ASR* (2024) and Pashto study (arXiv 2604.06507) | Compare full, decoder-only, decoder-embedding, LoRA | Decoder-only vs full is not new as a comparison; ours is new as a **diagnostic test of where the errors live**. Cite |
| SCRIBE (arXiv 2605.20712; Hindi, Malayalam, Kannada) | Diagnostic error decomposition (lexical, punctuation, numeral, entity) | Not Bangla, no N-best; cite as related diagnostic evaluation |
| SN-WER (arXiv 2606.02548) | Script-normalized WER for multi-script Indic ASR | A metric; cite next to Vimarsha |
| WhisperAlign (arXiv 2603.04809), DL Sprint team | Word-boundary-aware chunking with whisper-timestamped | Data-pipeline overlap only (our segmentation is not a claim); cite |
| Bangla-WhisperDiar (re-read) | Digit-to-word and Unicode-range filtering of training text only | No spelling harmonization → Claim 3 safe |

**Status of our four claims after the sweep:** Claim 1 safe once reframed (typing + MBR-plateau explanation + Whisper/Bangla, not the metric). Claim 2 safe; the Swiss German paper supports it, nothing does model-gated selection bias directly. Claim 3 safe. Claim 4 reframed as a diagnostic intervention.

**Third sweep (2026-10-13, web search):** no new overlap. New items read: arXiv 2603.03158 (DL Sprint team: fine-tuned Whisper-medium + pyannote, Kaggle WER 0.38; no rescoring, variants or cross-corpus), 2608.26060 (Whisper fine-tuning for Baniwa), 2606.04680 (READ: reference-free hypothesis scoring with a TTS model; not N-best agreement; cite next to our agreement signal), 2607.23808 (Indic DiarBench, benchmark), PReMI 2025 Whisper-on-Indic comparison. No Vimarsha follow-up and no paper harmonizing Indic training spellings. Search engines already index our public README (priority record).

**Fourth sweep (2026-11-03, for PLAN §12):**

| Work | What it does | Effect on us |
|---|---|---|
| UzZaman & Khan, *A Bangla Phonetic Encoding for Better Spelling Suggestions* (2004; Double Metaphone follow-up 2005; Saha et al. 2019 hybrid) | Soundex-style phonetic keys for Bangla spell checking | **A rule-based Bangla key is not new.** E25 must not claim the key; it becomes a baseline. Our part: scoring keys against human-labelled ASR error pairs (spelling vs different word), seen vs unseen words, and in retrieval |
| Sharma et al., HATS-en (arXiv 2609.21663, Sept 2026); LASER (EMNLP 2025); SemDist | Semantic / LLM metrics agree with humans better than WER (English, Hindi) | E27 is descriptive, not a new metric; cite. HATS-en recommends CER + SemDist |
| SN-WER (2606.02548), Vimarsha (2609.24199) | Script- and variant-aware metrics for Indic | Already cited; SN-WER names search/indexing as motivation but does not test retrieval |
| Babel-era keyword search (e.g. arXiv 2401.10543) | WER does not always track keyword-search performance | Known in general; cite for E26 |
| Özbey et al., *Evaluation of Phonetic Encoding Algorithms on Transcription Datasets* (arXiv 2609.04391, Sept 2026) | Scores phonetic encoders against IPA transcriptions | Abstract only; languages not named; not ASR output, not retrieval. Low risk; re-check before writing |
| RegSpeech12 (arXiv 2510.24096): ~100 h spontaneous speech, 12 Bangladeshi dialects, Kaggle | Dialect ASR corpus (BRDialect model, arXiv 2510.06188) | Candidate test set for E28; licence not stated, check the Kaggle page first |

Not found: Bangla (or Indic) spoken-content retrieval over ASR transcripts with spelling-insensitive matching, or a study of whether fine-tuning removes the retrieval value of spelling normalization. That is E26's novelty.

**What I could not find anywhere** (this is our novelty):

1. A **per-word candidate-agreement decomposition** of the N-best selection ceiling for an AED model, showing which error types are *selection-proof* (no candidate is correct) — and that in Bangla they are dominated by spelling-convention and dialect forms.
2. Evidence that **evaluation data filtered by the evaluated model's own alignment score** biases WER (our 499A pipeline did exactly this), measured against forced-alignment segmentation and a human-verified subset.
3. **Convention harmonization of multi-corpus training targets** for Bangla, evaluated as a train×test matrix against each corpus's *original* references.
4. **Lifting the selection ceiling**: expanding the hypothesis space with a learned convention transducer, measured as oracle-WER lift, compared against and stacked with fine-tuning.

> Rule for the whole project: if a new paper appears that does any of 1–4, stop and tell me; we re-scope that contribution. I will re-run the novelty search before writing (Phase 7).

---

## 2. The paper

**Working title:** *Why N-best Rescoring Plateaus in Bangla ASR — and How Far Fixing the Cause Goes*

**Research questions**

- **RQ1 (anatomy):** Which errors can selection-based rescoring never fix, and what are they linguistically?
- **RQ2 (references):** How much of the measured WER is reference noise and model-gated selection bias in the DL Sprint media data?
- **RQ3 (lifting the ceiling):** Does putting the missing answer into the candidate list (expansion + convention-aware LM) recover what MBR cannot? How does it compare with fine-tuning, and do they stack?
- **RQ4 (best model):** With harmonized multi-corpus training on a $100 budget, how close can one open model get to the best published result on each public Bangla test set?

**What we explicitly do NOT claim:** MBR as novel; a new metric; "more data helps"; Demucs/VAD tricks.

**Headline metric:** strict corpus WER (and CER) per test set under our frozen normalizer (§5). Spelling-tolerant numbers appear **only** inside the analysis section, clearly labelled.

---

## 2b. Paper-strength upgrades (adopted 2026-10-08)

An honest review against current work (speech-LLM benchmarks such as LoASR-Bench, LLM correction tutorials at Interspeech 2026, Novosad 2026) rated the plan rigorous but narrow. Three upgrades are adopted:

1. **Generality of the anatomy (RQ1).** Run the agreement analysis (E3/E5) on **≥ 2 test sets** (DL Sprint eval + FLEURS-bn or Kathbath) and **≥ 2 models** (tugstugi Whisper-medium + a Whisper-small). Needs extra 12-best runs on FLEURS/Kathbath and for Whisper-small (about 1–2 overnight runs on the 3060). Turns "a Bangla case study" into "a diagnostic method and what it reveals across conditions". → new experiment **E17**.
2. **Diagnosis → prediction → proof.** Write down the predictions in PROGRESS *before* running Phase 4–5: (a) if selection-proof errors are mostly convention/dialect, decoder-only fine-tuning captures most of full fine-tuning's gain; (b) hypothesis expansion lowers the oracle WER and MBR recovers part of it; (c) after fine-tuning, the selection-proof share drops. Then test each one. The paper is framed around these predictions. → **E18** (pre-registered predictions, checked in Phase 5/6).
3. **Resource contribution.** Release the forced-aligned Bengali-Loop segmentation (93 h, word timestamps, aligner confidences), the human-verified 300-chunk references (with κ), and the Bangla normalizer + scoring harness, with attribution to Bengali-Loop (CC-BY-4.0). → **E19**, packaged in Phase 6.

**Under consideration, not adopted:** an external comparable number (Kaggle late submission vs ShobdoSetu 15.55%) and a speech-LLM / LLM-correction row (cite LoASR-Bench's Bengali numbers or run one small baseline). Decide after the Phase 5 results.

## 3. Targets: the numbers to beat

These come from different papers with **different normalizers**, so they are not directly comparable. That's why Phase 1 re-evaluates every public model in our harness. Our claim will be about our harness's numbers.

| Test set | Best public number I found | Model | Source |
|---|---|---|---|
| FLEURS-bn (920 utt) | 14.37% WER | hishab/titu_stt_bn_conformer_large | ehzawad/bengali-asr-benchmark (NFC normalization) |
| FLEURS-bn | 20.9% | IndicWhisper | Vistaar |
| Kathbath-bn | 16.6% (hard: 19.4%) | IndicWhisper | Vistaar (hishab model reportedly better; number to be measured) |
| Common Voice-bn | 24.7% | IndicWhisper | Vistaar |
| Bengali-Loop / DL Sprint test | 34.07% (Tugstugi zero-shot); 24.41% (Bhuiyan et al. fine-tuned, split unclear); 30.6% private LB (2602.23070); **15.55% private LB (ShobdoSetu, fine-tuned tugstugi-medium: the real bar)** | Whisper-medium variants | Bengali-Loop paper, DL Sprint papers |
| Our DL Sprint eval split (current normalizer) | 26.98% 1-best / 24.35% MBR / 20.57% oracle | Tugstugi | measured by us, 2026-10-06 |

Honest expectation: beating every number on every set at $100 is unlikely. A realistic and still strong outcome is **best-in-harness on most sets**, and best-by-a-margin on Bangla media speech (DL Sprint), where our analysis gives us an edge.

---

## 4. Data

### 4.1 Test sets (never trained on, never tuned on)

| Set | Domain | Why | Status |
|---|---|---|---|
| Bengali-Loop test (if references are public) **or** our held-out DL Sprint recordings | media speech, drama/news (aligned clips) | our home turf | check Kaggle data tab (Phase 0) |
| FLEURS-bn test | read Wikipedia | standard benchmark, everyone reports it | HF `google/fleurs`, config `bn_in` |
| Common Voice-bn test | crowd-read | standard benchmark | Mozilla (check download location) |
| Kathbath-bn test (+ test-known/unknown, noisy) | read, phones | Vistaar benchmark | HF `ai4bharat/Kathbath` (check gating) |
| Our 300-utterance human-verified set | DL Sprint media clips | measures reference noise (RQ2) | we build it (Phase 2) |

Each test set also needs a **dev** set for tuning (MBR temperature, LM weight, etc.). Use each corpus's official dev/validation split. Never tune on test.

### 4.2 Training sources (cap hours to fit disk + budget)

You have **78 GB free on D:**. Audio is big, so we cap each source.

| Source | Cap | Domain | License to verify |
|---|---|---|---|
| DL Sprint / Bengali-Loop train (re-segmented) | all (~90h after FA) | media speech | CC-BY-4.0 per paper |
| Common Voice-bn train | ~60h | read, crowd | CC0 |
| Kathbath-bn train | ~60h | read | check |
| Shrutilipi-bn (news) | ~60h | broadcast news | check |
| OpenSLR 53 | ~60h | read, noisy labels | check |
| FLEURS-bn train | all (~10h) | read | CC-BY |

Total ≈ 300–350h for the final model. The matrix runs (Phase 5) use 50h per source.

**License rule:** before anything goes into the released model, write the license of each source into `docs/DATA_LICENSES.md`. If a source forbids redistribution of derived models, it can be used for experiments but not for the released checkpoint.

---

## 5. Frozen evaluation protocol

Freeze this in Phase 1 and never change it silently. Every number in the paper comes from one script: `pipeline/eval_harness.py` (to be written).

1. **Normalizer (both hyp and ref):** Unicode NFC → canonical nukta forms (ড়, ঢ়, য়) → remove punctuation (Bangla and Latin, incl. hyphens, quotes, brackets) → collapse whitespace. **Never** remove vowel signs, virama, or chandrabindu. Digits: map Bangla and Latin digits to Bangla number words only if the test set's references use words (decided per set and documented).
2. **Metric:** corpus WER = total edits / total reference words (same as jiwer). CER the same way on characters.
3. **Uncertainty:** 95% confidence intervals by **cluster bootstrap over recordings/speakers** (utterances from one recording are correlated), 1,000 resamples. Paired bootstrap for every "A beats B" claim.
4. **Headline:** per-test-set WER plus **macro-average** (plain mean across test sets).
5. **Baselines in the same harness:** Tugstugi, hishab conformer large, IndicWhisper-bn, Whisper large-v3, large-v3-turbo, and any Bangla model that tops a leaderboard we find in Phase 1.
6. **Long-form decoding** (for long-form sets): one fixed chunking procedure for all models (VAD chunks ≤ 25s, same boundaries for every model), so differences come from the model, not the segmentation.

---

## 6. Phases

**Phases (current numbering, 2026-10-08; replaces "Day N" naming).** Each phase = one batch runner `runs/phaseN_<name>.sh` written in one Claude session and run unattended by the user:

| Phase | Name | Content (old section) | Runner | Status |
|---|---|---|---|---|
| 0 | Setup & segmentation | accounts, data access, forced-alignment segmentation (old Phase 0 + Phase 2 segmenter) | — | done |
| 1 | Baselines & plateau analysis | split, test-set prep, zero-shot E2, 12-best + agreement E3 (old Phases 1, 3) | `runs/phase1_baselines.sh` | done (hishab conformer row missing) |
| 2 | Reference audit & error types | verified-300 (E6), top-500 pair labels + κ, error typing E5, E17 extra 12-best runs, **E20 convention fingerprint, E21 convention share per model, E23 agreement signal (analysis part)** (old Phases 2, 3) | `runs/phase2_audit.sh` | GPU run done 2026-10-09 (50/50 steps, R23–R29); team labeling in progress |
| 3 | Raising the ceiling | hypothesis expansion (as a test of the diagnosis), n-gram LM, previous-chunk context, rescorers, **E24 word-level combination, E23 agreement-guided selective expansion** (old Phase 4) | `runs/phase3_ceiling.sh` | **done 2026-10-09** (PROGRESS §45, R30–R34): DL Sprint eval 22.71 → 17.46 without training; fairness check vs Hishab pending (Kaggle) |
| 4 | Fine-tuning | M1 ×3 (LoRA / decoder-only / full) **+ encoder-only (E22)**, Whisper-small, data matrix M2–M6, E18 checks (old Phase 5) | `pipeline/modal_finetune.py` (Modal); `runs/phase4_finetune.sh` (local, superseded) | **M1 trained, scored and analysed** (R37–R40, P1–P5 hold); HF hub `OmiKhan/bangla-asr-hub` live (2026-10-10); Kaggle session B (stacking 12-best) running; remaining work fully prepared (`docs/PHASE4_RUNBOOK.md`): LoRA leftovers + T4 check + stacking 12-best on Kaggle, matrix M2–M5 on the friend's Modal, everything handed over through the private HF repo `OmiKhan/bangla-asr-hub` (PROGRESS §52) |
| 5 | Final model & release | final model, stacking, anatomy after FT (E11), E17 second model, E19 release, Kaggle/LLM rows if adopted (old Phase 6) | `runs/phase5_final.sh` | |
| 6 | Report & showcase | 499B report, paper draft, figures polish, showcase prep (old Phase 7) | — | |

**Update 2026-10-08 (Phase 2 started): what changed against this plan** (details: PROGRESS §21–23):
- **Ahead of the date table:** Phase 1 finished Oct 8 (target Oct 12); Phase 2 GPU run and team labeling start Oct 8 (labeling target Oct 19).
- **MBR results withdrawn and being recomputed.** Candidate scores in every N-best file were wrong (transformers 5.x returns no beam scores for Whisper; PROGRESS §21b.2). MBR numbers R15 (MBR part), R16, R17 are superseded; Phase 2 runner step 1b re-scores exactly. Oracle, coverage and selection-proof numbers are unaffected.
- **Labeling expanded** (user: team cleared 3 full days): verified references 300 → **900** (600 DL Sprint + 100 each FLEURS, Kathbath, Common Voice), word pairs 500 → **1,000** (incl. other models' pairs), and a **new error-audit task** (400 chunks, every difference judged model wrong / reference wrong / both / spelling / dialect / can't tell), which answers Gate 3 directly. Done on a shared site (Supabase + Vercel, `labeling_site/`) with team adjudication of disagreements; κ on the independent answers.
- **Deterministic beam N-best moved to Phase 3:** `num_return_sequences=12` beam search does not return the top beams in transformers 5.15 (PROGRESS §21b.4).
- **Common Voice test** added as a fourth test set (zero-shot rows in the Phase 2 runner; mp3 read directly).
- **E20, E21, E23 (analysis part) done early** on Phase 1 outputs (R20–R22); E5 rule-based typing done (R19); Gate 3 still open (rule-based 36.1% [31.1, 41.3], decided by the audit labels).
- **Still missing from Phase 1:** the hishab NeMo conformer baseline (reported 14.37% on FLEURS-bn with a different normalizer, which would beat tugstugi's 21.54%). Gate 1 was decided without it. Needs the Kaggle notebook (Windows NeMo install failed). Also missing: `notebooks/phase1_baselines.ipynb`.

**Update 2026-10-09: plan changes after the hishab result and the literature re-sweep** (evidence: PROGRESS §26–29):
1. **Positioning.** Track A (why rescoring plateaus) stays the core. Track B is reframed from "lowest WER" to **"the strongest open model we measured on Bangla media speech (aligned clips), built data-efficiently with analysis-guided data, competitive on read speech"**. Every WER claim is scoped to *open models on our test sets* (commercial APIs reach 6–10 on Bengali in Voice of India). Avoid "anatomy" in the title or cite Novosad prominently.
2. **Baselines.** hishab conformer_large is in (DL Sprint eval 21.18, FLEURS 14.24; Kathbath and CV contaminated for it). **Add AI4Bharat IndicConformer** on Kaggle (same notebook pattern), after checking its training data for Kathbath/IndicVoices overlap. Reporting rules: a dagger on declared overlaps; macro-average and Gate 1 only over sets that are clean for every compared model.
3. **Gate 1 decided 2026-10-09: option A** (user: "we are sticking with" it): tugstugi (Whisper-medium) stays the base for both tracks; hishab is reported as the strongest zero-shot open baseline. **Track B's model is tugstugi regardless of how the comparison turns out** (user: hishab is not open source: CC-BY-NC weights; correction 2026-10-09: its training datasets are public and listed on the card (11 open datasets, 4,426 h) with base model and some settings, but training code, manifests, filtering and normalization are not released, so it is only partly reproducible). Option C (hishab fine-tuned on the same data, Kaggle/NeMo) is at most a comparison row, never our released model. Licenses checked 2026-10-09 (HF API): tugstugi apache-2.0 (base openai/whisper-medium apache-2.0, trained on dataset `bengaliAI/Ben-10`); hishab conformer_large cc-by-nc-4.0, base nvidia/stt_en_conformer_ctc_large (English pretraining), so both models are pretrained. Contamination audit item: does `Ben-10` overlap with DL Sprint / Bengali-Loop audio? Size: tugstugi 763.9M parameters (safetensors), hishab conformer_large ≈ 120M (487 MB .nemo, fp32, estimate): report size and real-time factor next to WER.
4. **Contamination audit for every baseline,** not just hishab: tugstugi's training data vs DL Sprint audio, BanglaASR vs Common Voice test, IndicConformer vs Kathbath. Results go next to Table 1.
5. **Test sets.** The human-verified reference subset (labeling task 1) becomes an **official second DL Sprint number** for every model. Look for a second, independent test set of media recordings we never train on (to check, not yet found).
6. **Phase 3 priorities (GPU).** First: **MBR with an external LM posterior** (Novosad: internal MBR gives nothing, LM-posterior MBR is significant in 11/13 conditions; our R23 matches the first half). Then the convention rewriter and n-gram LM (CPU). Previous-chunk context and the beam-search fix move to the end, and preferably run on Kaggle so the 3060 trains.
7. **Fine-tuning moves earlier.** Smoke tests on the 3060 and on Kaggle (2× T4) as soon as the Phase 2 run ends; first DL Sprint LoRA run right after. Kaggle takes the runs that need more than 12 GB (decoder-only, full) and the optional hishab fine-tune; the 3060 takes LoRA and inference. Training scripts checkpoint and resume (Kaggle's 12 h limit, power cuts).
8. **Pre-registered predictions (write before training, E18):** (a) fine-tuned tugstugi beats hishab zero-shot on DL Sprint eval (< 21.18%); (b) most of the fine-tuning gain is in variant error types (cf. asr_eval: gains vanish under multi-reference scoring); (c) FLEURS improves less than DL Sprint. Expectations stay modest: Bangla-WhisperDiar's full fine-tune of tugstugi reports 24.41% on its own test set (check their zero-shot number before relying on our ~16–19% estimate).
9. **Training data:** ~300 h cap stays; per-source matrix runs decide what to scale; spelling harmonization (M6) becomes required for any merged model, because sources disagree on conventions (R22). Train splits only; check Kathbath train/valid speaker overlap first.
10. **Extra analysis column:** a spelling-tolerant WER (our fold rules, then human-validated) for every model, clearly labeled as analysis, never the headline.
11. **"Long-form" wording and a true end-to-end test (2026-10-09, user: "this isn't long form at all": the word is removed everywhere it described our task; we say media speech / DL Sprint clips).** Our eval set is long-form *recordings* scored on 1–25 s chunks cut by forced alignment with the reference (oracle segmentation): it measures recognition, not long-form decoding. Wording until the end-to-end test exists: "long-form media (aligned-chunk evaluation)", never "long-form ASR". Add the evaluation §5.6 already planned: each model transcribes the 22 whole eval recordings with one fixed VAD chunking (≤ 25 s, identical for all models), outputs are concatenated per recording and scored against the full recording transcript (corpus WER, cluster bootstrap over recordings). Report both numbers; the gap = cost of segmentation. A "best on long-form" claim needs a win on the end-to-end number too. Candidate Kaggle job (~1–2 GPU-h per model). Cf. the public review of Bangla-WhisperDiar ("chunked evaluation leaves the long-form claims under-supported").
12. **MBR wording (from E17, PROGRESS §32–33):** never "MBR does not help". State per domain and model: for tugstugi a small significant gain on read speech (FLEURS −0.51, Kathbath −0.28), none on media speech (DL Sprint eval, dev), always ≤ ~10% of the oracle headroom; for the weaker BanglaASR it hurts (+2.82, +1.53).
13. **Explaining the size gap honestly:** measure Whisper's tokenizer efficiency for Bangla (tokens per word, Bangla vs English, on our transcripts) and look up Bangla's hours in Whisper's pretraining data (Whisper paper appendix). Use these to argue Whisper's capacity for Bangla is limited; never call tugstugi "smaller" (763.9M vs hishab ≈120M).
14. **Training-text cleanup without an LLM:** count DL Sprint train transcripts with non-Bangla script (Devanagari, Arabic, Telugu, Latin) before Phase 4; filter or fix with deterministic script-range rules. This is the open, reproducible counterpart of ShobdoSetu's Gemini cleanup; describe it neutrally (no "they used AI" framing; our own AI-assistant use is disclosed per IEEE rules). ShobdoSetu shows fine-tuning tugstugi on DL Sprint data took the DL Sprint test from 34.07% (zero-shot, Bengali-Loop paper) to 15.55% (private LB): evidence for Phase 4, not directly comparable with our aligned-chunk numbers.
15. **Pick a target venue** (deadline and bar set the Phase 6 polish); check current workshop deadlines.

**Update 2026-10-09 (evening): Phase 4 built, then Phase 3 first** (evidence: PROGRESS §35–38):
16. **Order:** Phase 3 runs before Phase 4 training (user decision). Point 7's "fine-tuning moves earlier" is paused; `runs/phase4_finetune.sh` (M1 LoRA + decoder-only, ~10 h, scores dev/eval/FLEURS/Kathbath/CV into `results/finetuned/`) is ready to start after Phase 3 or on any idle night.
17. **Fine-tuning recipe (initial, untuned):** `pipeline/11_finetune.py`; LoRA r 32 / alpha 64 / dropout 0.05 on q,k,v,out_proj,fc1,fc2 of encoder + decoder, lr 2e-4; decoder/encoder/full lr 1e-5; AdamW, 50 warmup steps + linear decay, batch 8 × accum 4, 2 epochs (956 steps), bf16 autocast, gradient checkpointing, checkpoint SpecAugment; loss skips the forced prompt tokens. 3060 fits LoRA (6 GiB, ~4 h) **and decoder-only** (9.9 GiB, ~2 h), so decoder-only no longer needs Kaggle; full fine-tune still does (Kaggle/Modal).
18. **Point 14 done:** `pipeline/data/clean_train_text.py` → `train_clean.csv` (bracket tags stripped from 87 chunks; 67 non-Bangla-script chunks dropped; 15,325 chunks, 59.59 h). All M-runs train on cleaned text; dev/eval/test references are never changed.
19. **E18 written** (PROGRESS §36, P1–P5) before any full training run.
20. **Measurement rule:** greedy output of the harness depends on batch size (fp16 batched kernels; 4/8 dev hypotheses differ between batch 8 and 1). Every row in a comparison uses `eval_zero_shot.py` at batch 8 (all existing rows do). Size of the effect on full dev still to measure.
21. **Phase 3 inputs and guards:** labels are never used to build Phase 3 methods (they come from eval/test outputs); rules learned on train, weights tuned on dev. Needs tugstugi greedy on `train_clean.csv` (~2 h GPU) for the convention rewriter. FLEURS and Kathbath have no dev split prepared (Kathbath *valid* is our test): either prepare one (FLEURS validation; speaker-disjoint slice of Kathbath train) or apply DL Sprint dev weights unchanged; decide in the Phase 3 plan.

**Update 2026-10-09 (night): Phase 3 results and what they change** (evidence: PROGRESS §43–45, R30–R34):
22. **Phase 3 outcome.** LM-weighted MBR on the candidate list expanded with learned spelling rewrites: DL Sprint eval 22.71 → **17.46** (−5.25 [−5.58, −4.85]), FLEURS −2.06, Kathbath −0.54; the oracle drops 18.35 → 13.75; 75% (eval) / 86% (FLEURS) of the rewriter gain survives with spelling/dialect rules only; the DL Sprint rewriter *hurts* Kathbath (+0.43), as the convention fingerprint predicts. PLAN §2b.2(b) holds. Claim wording: gains are mostly convention matching under strict WER, not better recognition; always report the variant / non-variant split (≈ −4.1 / −1.2 points on eval).
23. **Fairness vs Hishab.** The same rewriter on Hishab: eval 21.18 → 19.00; ours stays 1.53 [−2.25, −0.86] points better, but the rules came from tugstugi's errors. **Fair test (adopted):** Hishab on DL Sprint train on Kaggle (`notebooks/kaggle_hishab_train.ipynb`, export `pipeline/export_kaggle.py --sets splits_fa-train`), rules learned from Hishab's own errors (`analysis/phase3_rewrite_ablation.py --model hishab… --rules_from hishab…`). Report both. **Result (PROGRESS §46, R35):** with its own rules Hishab reaches 17.76 on DL Sprint eval, a statistical tie with our 17.46 (−0.30 [−1.05, +0.37]); Hishab stays ~4 points ahead on FLEURS. So: the convention fix is model-agnostic (Track A strengthened); "better than Hishab" now rests on Phase 4 / stacking (Track B).
24. **Phase 4 gets a new bar.** Fine-tuning is compared not only with zero-shot (P1–P5) but with the Phase 3 rewriter (17.46, no training), and stacking is tested (fine-tuned model → 12-best → expansion + LM-MBR). Reframes RQ3: does training buy anything beyond learning the target convention?
25. **Wording: no "long-form".** Our numbers are recognition on forced-aligned 1–25 s clips from long media recordings; say "media speech" / "DL Sprint". "Long-form" only for the Phase 5 whole-recording evaluation (point 11).
26. **Paper = one document.** The NSU 499B paper and the research paper are one IEEE conference paper in the NSU section format (`paper/`, local; compiles on Overleaf with XeLaTeX). Teaser figure (Fig. 1) decided after Phase 5 (candidate: "guess mosaic" of one real clip).
27. **Labeling rules added** (team guide `labeling_site/guide/Labeling_Guide.pdf`): write what is heard, not what context suggests; an accent on one sound keeps the standard spelling (+ note `accent`); dialect word forms as spoken; fixed note vocabulary. Disagreement screen shows word-level changes.
28. **Phase 5 starts after Phase 4** (user): first the items that do not depend on results (whole-recording evaluation code, IndicConformer on Kaggle, extra training data + licenses, Modal script, release package).

**Update 2026-10-10: Phase 4 work list, with Modal free credits (replaces the night-only list written earlier the same day).** User: Omi and a teammate each get **$30/month of Modal Starter credit** (≈ $60/month), and want **$0 out of pocket**. The teammate's 8 GB RTX 3050 is not used (fits LoRA only, ~half the 3060's speed, one more setup to keep consistent). Rules: the 3060 runs back to back (not only at night); Modal trains in parallel; **every model is scored on the 3060** with `eval_zero_shot.py` at batch 8 so all rows stay comparable (adapter ~140 MB / full model ~1.5 GB downloaded). Audio is never uploaded from home: Modal downloads DL Sprint from Kaggle (API token as a Modal secret) and the public corpora from HF into a Modal Volume. Cuts vs the first list: Whisper-small optional; M5/M6 at small scale (~10 h per source) because the full-size merged run is Phase 5's final model. Times: measured where stated (LoRA 15 s/step on the 3060; 12-best dev 51 min, FLEURS 1 h 03, Kathbath 1 h 46; scoring ~1.5 h per model); Modal times and costs are *est.* (assume A100 ≈ 4–5× the 3060, price page 2026-10-10: A100 40 GB $2.10/h, A100 80 GB $2.50/h, L40S $1.95/h, + ~$0.45/h CPU/RAM).

| # | Item | Where | Time | Cost | When |
|---|---|---|---|---|---|
| 4.1 | M1 LoRA | 3060 (steps 0–478) → Modal | done | $2.17 Modal | **done**; scored dev/eval/FLEURS on the A100; Kathbath + CV → Kaggle session A (`lora`): first try failed (Kaggle torchao 0.10 blocks peft), re-run with the fix `e55c594` **done**: CV 12.84, Kathbath 13.61 (T4 = A100 within 0.01, R46-R47) |
| 4.2 | M1 decoder-only | Modal A100 | done | $1.92 | **done**, scored on all 5 sets |
| 4.3 | Check P1–P5, paired tests, error types, GPU check | CPU | done | $0 | **done 2026-10-10** (`runs/phase4_analysis.sh`, PROGRESS §52, R38–R40): P1–P5 all hold; encoder-only gains do not transfer; LoRA's Kathbath/CV rows added 2026-10-11 (Kaggle rows included in the script); paired test vs Phase 3 done (R52) |
| 4.4 | Modal setup: `pipeline/modal_finetune.py`, data on the volume, smoke test | Modal (Omi) | done | $0.94 | **done** 2026-10-10 (PROGRESS §49–50) |
| 4.5 | M1 full fine-tune | Modal A100 40 GB (Omi) | ~55 min | $2.22 | **done**: dev (harness) 16.74% |
| 4.6 | E22 encoder-only | Modal A100 40 GB (Omi) | ~65 min | ~$2.2 | **done**: dev (harness) 19.72% |
| 4.7 | Stacking: M1 full → sampled 12-best (dev, eval, FLEURS, Kathbath) + exact scores + greedy → Phase 3 expansion + LM-MBR; anatomy after FT (E11) on the same lists | **Kaggle** session B (`stack:*`, `pipeline/kaggle_phase4.py`), then CPU | ~6–8 h T4 est. | $0 | session B **done** 2026-10-11 (eval 552 min, all 4 sets complete: 646 / 4,234 / 920 / 2,236); rewriter rules = tugstugi train rules (decided: M1 saw train); CPU analysis **done** (PROGRESS §58): best = rover, eval 11.34 -> 10.89 (−0.45); expansion no longer helps after fine-tuning (oracle 8.21 -> 8.17); E11: acoustic MBR −0.35 on eval, selection-proof share 52–73% |
| 4.8 | Data prep CV / Kathbath / Shrutilipi train (speaker overlap removed) | CV: PC (done); Kathbath + Shrutilipi: friend's Modal CPU (`modal_launch.py prep`) | ~1 h | ~$0.3–0.6 est. | **done** 2026-10-11 (friend's Modal, ~9 min after a torch-import fix `af3ba1c`): CV 34.4 h; Kathbath 33.9 h = all left after removing the 17 Kathbath-valid speakers (28,389 of 47,417 clips), **11 speakers**; Shrutilipi 28.1 h = all of HF's Bengali split; licenses still to write into `docs/DATA_LICENSES.md` |
| 4.9 | Matrix M2 CV / M3 Kathbath / M4 Shrutilipi (**full FT, 34 h each**, changed from LoRA 50 h: PROGRESS §52) | friend's Modal A100 | ~1.2 h each | $3.1 / $3.8 (resumed once) / $3.3 | **trained** 2026-10-11, all exit 0, on the hub; DL Sprint dev 27.87 / 27.04 / 27.90 (zero-shot 29.2); **scored** (Kaggle session C, R48, Figure 13): each source best on its own test set |
| 4.10 | M5 merged (10 h × 4 sources, full FT) / M6 harmonized (needs the harmonization rules: one Claude session) | friend's Modal A100 | ~1 h each est. | ~$2.5 each est. | M5 **trained** ($3.0), dev 19.17, **scored**: best macro 13.18 (R48); M6 **list built** 2026-10-11 (`harmonize_m6.py`, 32 classes, ~1% of non-DL Sprint words changed, PROGRESS §59), **trained** 2026-10-11 (exit 0, $3.24, dev 18.95 vs M5 19.17, R49); scored: ties M5 on eval, CV +0.25 -> Gate 4: no gain, Phase 5 unharmonized (R51) |
| 4.11 | Score every Phase 4 model on the 5 test sets (`score`, eval_zero_shot.py batch 8) + zero-shot tugstugi re-scored on the same GPU (`tugstugi_a100`) | Modal A100 | ~30 min each | ~$1.3 each | **done** (LoRA Kathbath + CV on Kaggle); all scored 2026-10-12 (R50-R51) |
| 4.13 | Learning-rate check (full FT 5e-6 / 2e-5, 2 epochs) + 4-epoch run at the dev-best lr with `--keep_best` (PROGRESS §54) | friend's Modal A100, next to the matrix | ~1 h + ~1.7 h | $2.5 + $3.2 + $4.4 | **done** 2026-10-11: dev epoch 2: 5e-6 17.53, 1e-5 16.73, **2e-5 16.63**; m1_full_4ep (2e-5) 18.54 / 17.60 / 16.77 / **16.26**, best = epoch 4 (best/ = final/); scored: eval 11.02 (n.s.), out-of-domain +1.4 to +2.3 = over-fits (R50); 6–8 epochs dropped |
| 4.12 | Whisper-small (optional) | Modal | <1 h | ~$1 | if wanted |

Phase 4 ends around **Oct 13–14** if nothing fails (plan milestone was Oct 30). Modal spend for Phase 4 ≈ **$20–30**, spread over two accounts, all inside October's credit. Leftover October credit goes to the most useful extra: a small learning-rate check for LoRA and full (open question 11; the current rates are untuned). Open: stacking rules cannot be relearned from a fine-tuned model's greedy on train (it trained on it); reuse tugstugi's train rules or learn from dev only; decide when writing the stacking runner.

**Update 2026-10-11: friend's Modal used up (PROGRESS §56–57).** Friend's account `nabigahmodal` (PC profile `friend`): prep + M2–M5 + lr check + m1_full_4ep, ~$24–25 of $30 by the spend files (dashboard number pending). Two code fixes on the way: Kaggle's torchao vs peft (`e55c594`), torch-free data image import (`af3ba1c`). Matrix rows are not perfectly matched in hours (CV 34.4, Kathbath 33.9 with 11 speakers, Shrutilipi 28.1): report hours and speakers per row. Out-of-domain sources alone move DL Sprint dev only ~1.3–2.2 points; M5 (10 h DL Sprint inside) ~10 points. Next: Kaggle scoring of M2–M5 + m1_full_4ep, session A (T4 check, LoRA rows), stacking/E11 results, then M6 design and the Phase 4 faculty table.

**Update 2026-10-10 (08:30): finishing Phase 4 without the home GPU (user; PROGRESS §52).** No jobs on the 3060. Hand-over point = private Hugging Face dataset repo `OmiKhan/bangla-asr-hub` (zips, manifests, models, A100 scores, code snapshot); Kaggle (Omi + friend, T4×2) does all inference via `pipeline/kaggle_phase4.py`; the friend's Modal ($30, from Oct 11) trains the matrix from Omi's PC with a second Modal profile. Matrix = **full fine-tuning on 34 h per source** (CV train is 34.4 h), M5 = 10 h × 4 sources. Budget caps now book $0.15 per container start. Omi's remaining Modal credit (~$11) is the Phase 5 reserve. Step-by-step: `docs/PHASE4_RUNBOOK.md`.

**Update 2026-10-10 (05:45): where jobs run (user decision, supersedes the L4 note below).** **Training only on Modal** (A100; matrix runs, final model). **Scoring and all other inference only on Kaggle** (T4 x2 per session, ~30 GPU-h/week per account, three teammate accounts, each teammate runs notebooks on their own account): test-set scoring, stacking's 12-candidate generation and exact rescoring, LoRA's unfinished test sets. Prerequisite before any Kaggle row is used: re-score zero-shot tugstugi on a T4 (dev first, then all 5 sets) and compare per set with the 3060/A100 rows (they matched to <= 0.02). Kaggle needs: a scoring notebook running the unchanged `eval_zero_shot.py` (batch 8) on the exported FLAC zips (CV: original mp3s), one test set per T4 in parallel, results zipped back; trained models moved Modal -> Kaggle as a Kaggle dataset (LoRA adapter ~140 MB; full/decoder/encoder ~3 GB each). Refinements (user, 05:55): (1) **small or urgent inference may run on the 3060** (free, matched the A100 to <= 0.02 on all 5 sets), e.g. LoRA's leftover test sets; (2) **models move through the user's PC** (`modal_finetune.py::pull`, then upload to Kaggle as a dataset), not through a Hugging Face repo (one fewer service and credential); check whether eval_zero_shot.py loads models in fp16, in which case an fp16 copy (~1.5 GB) is equivalent and halves the transfer.

**Update 2026-10-10 (04:50): GPU choice per job type (user approved; superseded at 05:45 by Kaggle for inference).** Measured: the A100 is ~7x the 3060 for training but only ~1.4x for scoring (greedy batch 8 is latency-bound; RTF 0.031 vs 0.044), so a model on all 5 sets costs ~$2.9 on the A100. Rule from now on: **A100 for training** (matrix runs, final model); **L4 for inference** (matrix scoring, stacking's 12-candidate generation; ~$1.18/h incl. CPU/RAM, est. ~1.0-1.2x the 3060, ~$1.6-1.9 per model on 5 sets, ~40% cheaper; stacking ~$15 -> ~$9). Before an L4 row is trusted: re-score zero-shot tugstugi on the L4 (dev first, ~$0.20, then all 5 sets) and compare per set with the 3060/A100 rows (A100 vs 3060 matched to <= 0.02 points on all 5 sets). To do: make the GPU type a parameter of `pipeline/modal_finetune.py` / `modal_launch.py` (default A100 for train, L4 for score) before the next phase; the M1 scoring already running stays on the A100.

**Update 2026-10-10 (03:45): Phase 4 runs on Modal, scored on one GPU.** User decisions: (1) all remaining Phase 4 work on Modal with Omi's credit; the teammate's credit (matrix 4.8–4.10) and any extra money are decided after the M1 results; (2) **Phase 4 is finished completely before it is shown to the faculty** (M1 ×4 + 4.3 analysis + stacking 4.7 + E11 + matrix). The 3060 is no longer used for Phase 4 training. Every Phase 4 row, including the zero-shot baseline, is scored on the Modal A100 (`results/{zeroshot,finetuned}/<set>/<run>` on the volume, pulled to `results/modal/`); the old 3060 rows stay for Phases 1–3. GPU check so far: zero-shot tugstugi dev 29.31% (A100) vs 29.33% (3060). Spend so far (estimate from the per-run spend files): smoke $0.92 + failed image $0.02 + full $2.22 + encoder ~$2.2 + jobs running; Omi's credit expected ~$12–14 left after M1 scoring. Rules learned: jobs are started only with `pipeline/modal_launch.py` (spawn on the deployed app). `modal run --detach` kept a client on the PC whose death cancelled the jobs (a duplicate LoRA launch at 03:23, then all five jobs when VS Code closed at 03:41); every run resumed cleanly from its last checkpoint (PROGRESS §51).

**Deferred idea (user, 2026-10-10): a smaller model that beats Hishab.** Priority now: make the Whisper model the best. Only if time is left before the Nov 12 freeze (unlikely), otherwise next semester: distill M1-full-class Whisper into a FastConformer-CTC student (~30M medium / ~115M large, English-pretrained init like Hishab's) trained on public labeled Bangla + Whisper pseudo-labels of extra unlabeled audio, all targets in one spelling convention (our diagnosis: Hishab's DL Sprint lead is spelling, 7.8 vs 9.2 variant points), decoded with CTC + n-gram LM. Est. 15-50 A100-h ($40-125) or weeks of Kaggle T4; NeMo runs on Kaggle/Modal, not on Windows. Fair targets: DL Sprint eval and FLEURS (with FLEURS train in the data); Kathbath/CV are contaminated for Hishab. Run the Phase 4 matrix first: it decides the student's data mix.

**Phase 4 vs Phase 5.** Phase 4's full fine-tune (4.5) is a *method comparison* on DL Sprint data only (60 h): LoRA vs decoder-only vs encoder-only vs full. Phase 5 builds the *released model*: the winning method trained on the merged multi-corpus data (~300 h, harmonized if M6 wins; E12, Modal ~$15–25 *est.* from November's credit, or the 3060 if decoder-only matches full, ~12 h *est.*), then stacking (E13), anatomy on a second model (E17), the whole-recording evaluation (point 11), IndicConformer baseline, contamination audits, and the release (E19: model card, FA segmentation, verified references, normalizer + harness).

**Presentation and provenance (adopted 2026-10-08).**
- **Runner scripts stay** for all long jobs (resumable, power-cut safe). Alongside each, a **results notebook** `notebooks/phaseN_<name>.ipynb` *reads* saved results (never re-runs long jobs) and shows: what was run (exact command), the key code (printed from the source file), tables, figures (the same ones the paper uses), real examples (audio + reference + hypothesis), and the run records below. Saved with outputs.
- **Run records:** from Phase 2 on, every script writes `run_info.json` beside its outputs (helper `src/bangla_asr/common/provenance.py`): git commit + dirty flag, command line and arguments, start/end time and runtime, GPU and library versions, SHA-256 of inputs and outputs. Phase 1's record is reconstructed from `logs/phase1/`, git history and output files. Notebooks display the record under each result.
- **Phase 6:** bind the phase notebooks into one browsable book (Jupyter Book or Quarto; `_toc.yml` lists the chapters like `main.tex` lists sections), plus a short `00_overview` chapter. Used for supervisor meetings, the defense and the showcase.

**Update 2026-10-08: target finish Dec 1, 2026** (Dec 1–10 is buffer; the 499B project showcase needs external prep). This replaces the week table below:

| By | Done |
|---|---|
| Oct 12 | zero-shot baselines + plateau analysis on clean data (Gate 3) |
| Oct 19 | team labeling (verified-300, top-500 pairs) · ceiling-raising results (Phase 4) |
| Oct 30 | M1 fine-tunes (LoRA, decoder-only) · E18 predictions tested |
| Nov 9 | full fine-tune (Modal) + final model + stacking + E17 second condition |
| **Nov 12** | **results freeze: no new experiments after this** |
| Nov 13 – Dec 1 | 499B report, paper draft, showcase prep (demo with the fine-tuned model, poster/slides from paper figures) |

**Scope priorities.** Goal (user, 2026-10-08): finish **all** must, should and could items by the Nov 12 freeze (the could items add ~15–20 GPU-h). The list below is the **run order**; if a milestone slips, items are dropped bottom-up. Every item gets the same rigor (dev-only tuning, CIs, registry entry) or is left out:
- **Must:** E2 baselines · E3/E5 anatomy on DL Sprint · E6 reference noise (verified-300) · M1 fine-tune (LoRA + decoder-only) · MBR on the fine-tuned model · F2/F3/F11/T2.
- **Should:** E17 second test set/model · E20 convention fingerprint · E21 convention share per model · E23 agreement signal · E22 encoder-only error-locus run · full fine-tune (Modal) · Phase 4 expansion + n-gram LM · E19 resource release · merged-data final model · E24 word-level combination.
- **Could:** harmonization row (M6) · Whisper-small · previous-chunk context · Kaggle late submission · LLM row.

Binding constraints are GPU-hours and the user's weekly Claude limit, not coding speed: batch each stage into one session, run it unattended for days.

**Original deadline: the whole project (results + 499B report) by Dec 10, 2026.** The paper submission (Interspeech or other) comes after that and only polishes what exists by Dec 10. The phase descriptions below hold; this is the compressed schedule they run on:

| Week | Dates | Work | Gate |
|---|---|---|---|
| W1 | Oct 6–12 | Phase 0 (you). I build the new forced-alignment segmenter (Phase 2) and start E3 on the 499A N-best | — |
| W2 | Oct 13–19 | You run the segmenter (~1–2 h) and download test sets. I build the eval harness. Zero-shot runs start | — |
| W3 | Oct 20–26 | Zero-shot baselines finish. Team labels the verified-300 and the top-500 pairs. E3–E6 results | Gate 1, Gate 2, Gate 3 |
| W4 | Oct 27–Nov 2 | N-best on the new DL Sprint split + test sets; Phase 4 (expansion, LM, rescoring) | — |
| W5–W6 | Nov 3–16 | Fine-tuning matrix, reduced: M1, M5, M6 (+M2 if time), one overnight run each | Gate 4 |
| W7 | Nov 17–23 | Final model on Modal + stacking | — |
| W8 | Nov 24–30 | Anatomy after fine-tuning (E11), all figures and tables final | — |
| W9 | Dec 1–7 | 499B report writing | — |
| W10 | Dec 8–10 | Final checks, submission, defense prep | — |

Cut first if behind: M3/M4 matrix rows, E15, E16, Kathbath training data. Never cut: E2, E3, E5, E6, E12, CIs on every figure.

Legend: 🤖 = I build it. 🧑 = you run or do it (I'll give exact, beginner-level steps each time). ✅ = output. 🚦 = decision gate.

### Phase 0 — Setup and access (Week 1)

🧑 See §11, "Your steps this week". Accounts, tokens, dataset access checks, confirm deadlines.
🤖 Install `peft`, `pytest`; add `docs/DATA_LICENSES.md` skeleton.
✅ All test sets are downloadable; we know if Bengali-Loop test references exist.

### Phase 1 — Evaluation harness + zero-shot baselines (Weeks 2–3)

🤖 `pipeline/eval_harness.py`: takes a model id + a test set → transcripts JSONL → WER/CER with bootstrap CIs. Handles Whisper-style (HF transformers) and CTC/NeMo-style models.
🤖 Test-set download scripts: `pipeline/data/download_fleurs.py`, `download_kathbath.py`, `download_cv.py` (each prints size and asks before downloading).
🧑 Run the harness for each (model, test set) pair on your 3060. These are long runs; I'll give the exact command and expected run time for each.
- NeMo models (hishab conformer) are painful on Windows. If installation fails, we run those in a **free Kaggle notebook** (I'll write the notebook).

✅ **Table 1, row block "zero-shot"**: every public model × every test set, same harness.
🚦 **Gate 1:** pick the Track B base model (likely large-v3-turbo or hishab conformer) by macro-average WER **and** fine-tuning cost.

### Phase 2 — Clean references for the media recordings (Weeks 3–5, in parallel with Phase 1)

Goal: replace "fuzzy-match against Whisper's own output, drop 27%" with segmentation that does not depend on the model being evaluated.

🤖 `pipeline/01_segment.py` **replaces** the old VAD + Whisper-rough-transcript + fuzzy-match pipeline (unfinished, slow, and it dropped audio). Design:
1. **Emissions:** run torchaudio's `MMS_FA` (wav2vec2, 1,130 languages; Pratap et al. 2023) over each full recording in 30 s windows → frame-level character posteriors (20 ms frames). Transcript romanized with `uroman`, keeping a map back to the original Bangla words.
2. **Long-form alignment:** windowed forced alignment (`torchaudio.functional.forced_align`) with a moving text pointer: align the next ~1.5× expected words against the next ~60 s of audio with a `<star>` wildcard that absorbs untranscribed audio (music, ads), commit the first ~70% of aligned words, and advance. This yields a start/end time and a confidence for every transcript word.
3. **Chunking from words, not from VAD:** accumulate words and cut at the longest inter-word pause so each chunk is 1–25 s. The reference is exactly the transcript words inside the chunk (no fuzzy matching), so boundaries can't mismatch.
4. **Filtering by the aligner's confidence only** (never by an ASR model we evaluate). Threshold set on a 30-chunk manual spot check. The drop rate is logged per recording.
5. **No audio copies:** the manifest stores (recording, start, end, text); audio is sliced on the fly, saving ~12 GB of disk.
Expected run time on the 3060: about 1–2 h for all 113 recordings (vs days for the Whisper rough pass).
🧑 Run it on all recordings (several hours on the 3060).
🤖 A small labeling web page (local HTML): plays a chunk, shows its reference, and lets you fix the text.
🧑 **All three teammates:** verify **300 chunks** (100 each, ~5 hours each). I'll write a one-page guide on what counts as a correct reference.
✅ `data/processed_fa/` with new splits (recording-level, keep the 499A split recordings on the same side so old and new numbers compare). ✅ `verified_300.csv`.
🚦 **Gate 2:** if FA output is worse than fuzzy alignment on a 20-chunk spot check, keep fuzzy alignment for training data but use only verified chunks for the reference-noise analysis.

### Phase 3 — The anatomy of the plateau (Weeks 2–5; starts NOW on existing 499A data)

This is the heart of Track A and needs **no new GPU work**: we already have 12-best lists for 2,271 eval and 8,858 train utterances.

🤖 `analysis/agreement.py`. For every utterance and every reference word *i*, align all N candidates to the reference and count *cᵢ* = number of candidates that got word *i* right. Then:
- **Three ceilings:** 1-best WER, utterance-oracle WER (best single candidate), and **word-level compositional oracle** (a word is correct if *any* candidate has it right). Errors with *cᵢ* = 0 are **selection-proof**: no rescorer can fix them.
- **Agreement histogram:** how 1-best errors distribute over *cᵢ* = 0 … N. MBR can only fix errors with *cᵢ* > 0, and mostly those with high *cᵢ*. This explains the 41% figure quantitatively.
- **Oracle vs N and temperature** on the dev set (N = 1…12; T = 0.3…1.0): does more diversity create new correct words, or just more noise?

🤖 `analysis/error_types.py`. Classify each selection-proof error:
- **Spelling convention:** both forms are valid Bangla (ছিল/ছিলো, কি/কী, কোন/কোনো). Detection: rule list (final ো, ি/ী, ু/ূ, chandrabindu, য়/য, ঙ্গ/ঙ, hasanta) + data-driven pairs with character distance ≤ 2.
- **Dialect form:** নিয়া/নিয়ে, কইরে/করে, তুমার/তোমার. Detection: suffix/vowel-shift patterns.
- **Reference noise:** errors that disappear against the human-verified reference (Phase 2) or sit at chunk edges.
- **Acoustic / other:** everything else.

🧑 **Label the top 500 substitution pairs** (ref word → hyp word) as *same word, different spelling* / *dialect form* / *different word*. I'll make a spreadsheet; split it across the three of you (~1 hour each). This makes the classifier trustworthy and gives us inter-annotator agreement (two people label the same 100 pairs).
✅ **Figure 1:** agreement histogram (the "plateau" figure). ✅ **Table 2:** selection-proof errors by type.
🚦 **Gate 3 (critical):** if selection-proof errors are *not* dominated by convention/dialect/reference noise (say < 40% of them), the paper's story changes to "the plateau is acoustic". I'll tell you and we re-scope before Phase 4.

### Phase 4 — Lifting the ceiling without retraining (Weeks 5–7)

🤖 **Convention transducer:** learned from each corpus's *train* split only: word-level rewrite rules hyp→ref (like the 22.09% lookup-table experiment), with frequency and confidence thresholds. Used to **expand** each N-best list with rewritten variants, never to overwrite.
**Update 2026-10-07 (timebox):** no KenLM (won't build on Windows). Use a pure-Python word n-gram LM (Kneser-Ney/backoff) trained on the corpus's train transcripts. A neural LM (`csebuetnlp/banglabert_generator` pseudo-log-likelihood, or a small causal Bangla LM; the BanglaBERT discriminator can't score sentences) is tried **only if** the n-gram LM gains ≥ 0.5 WER points on dev. Small LM gains are themselves evidence for the selection-ceiling finding. Previous-chunk context prompting is added as a cheap Phase 4 experiment.

🤖 **Target-convention LM:** KenLM 4-gram on the train transcripts of that corpus (plus optional Bangla text such as Wikipedia, capped). Combined with the acoustic score: score = log P_acoustic + λ·log P_LM + β·length; λ and β tuned on dev.
🤖 Rescorers compared on the *expanded* lists: MBR (499A), LM rescoring, MBR with LM-weighted probabilities, and the existing BanglaBERT reranker (retrained to predict WER).
✅ **Table 3:** oracle WER before/after expansion (did we raise the ceiling?), and final WER for each rescorer, on DL Sprint eval and on each public test set's zero-shot N-best.
🧑 N-best generation for the public test sets (zero-shot base model) on your 3060 or free Kaggle; exact commands provided.

### Phase 5 — Fine-tuning matrix (Weeks 6–11, mostly unattended runs on your 3060)

**Update 2026-10-06:** M1 (DL Sprint only) is trained three ways: (A) high-rank LoRA on all linear layers (3060), (B) decoder-only full fine-tune with the encoder frozen (3060), (C) full fine-tune (Modal, ~$10–25). The best becomes the base for M5/M6/final. Track B base = tugstugi-medium (turbo dropped), plus a Whisper-small variant for the size/speed trade-off.

All matrix runs share one recipe so they're comparable: **Whisper-medium + LoRA (r = 32), 50h per source, 2 epochs, same LR schedule, same augmentation (SpecAugment + light noise/reverb)**, fp16, gradient checkpointing. About 3–6 hours per run on the 3060, each runs overnight.

🤖 `pipeline/11_finetune.py` (resumable, logs to CSV), and `configs/` for each run.

| Run | Training data | Purpose |
|---|---|---|
| M0 | none (zero-shot) | reference row |
| M1 | DL Sprint (FA re-segmented) | in-domain |
| M2 | Common Voice | transfer |
| M3 | Kathbath | transfer |
| M4 | Shrutilipi news | transfer |
| M5 | all merged (50h each) | does merging help everywhere? |
| M6 | all merged, **harmonized targets** | RQ3/RQ4: does unifying spelling help? |
| M7 | M6 + expansion + LM + MBR on top | do training and rescoring stack? |

Every run is evaluated on **every** test set → the **train×test matrix (Table 4)**.
🤖 Re-run the Phase 3 agreement analysis on M1 and M6 N-best lists: **does fine-tuning move errors from "selection-proof" to "fixed", and does the plateau % change?** (Figure 2.) This links Track A and Track B.
🧑 Start each run with the command I give you, check the log the next morning, and send me the last 20 lines.
🚦 **Gate 4:** if harmonization (M6) hurts strict WER on sets whose references use the other convention, that's a finding; the fix is per-corpus convention adaptation at inference (Phase 4 transducer), which only uses that corpus's train data.

### Phase 6 — Final released model (Weeks 11–14, the paid part)

🤖 Modal training script for the Gate-1 base model (likely large-v3-turbo, full fine-tune, bf16) on the merged, harmonized ~300h set, with resumable checkpoints committed to the Modal volume.
🧑 Run a **10-minute smoke test** first (cost < $2), then the full run. I'll give exact `modal run` commands and a cost estimate from Modal's current price page before you press enter.
🤖 Stack: final model → N-best → expansion → LM + MBR. Evaluate on all test sets with bootstrap CIs.
🤖 Release package: Hugging Face model card (per-test-set WER table, normalizer, training data and licenses, limitations), a faster-whisper/CTranslate2 conversion, and an inference script with long-form chunking. Update the web demo to use it.
🧑 Create the HF model repo and push (instructions provided). **Only after license check (§4.2).**
✅ **Table 1, final rows:** our model vs every baseline, per test set + macro average.

### Phase 7 — Analysis, writing, submission (Weeks 14–20)

🤖 Significance tests for every claim, ablation table, all figures (same style as the 499A figures), and a re-run of the novelty search.
🧑🧑🧑 Writing: you three write; I draft sections on request and check every number against the result files.
- Interspeech format: 4 pages + references. Main paper: Fig 1 (agreement), Table 1 (results), Table 2 (error types), Table 4 (matrix, possibly compressed). The rest goes into an appendix / the released repo.
- Internal review in week 19: give the draft to your supervisor with the checklist in §9.
✅ Submission (early March 2027). ✅ 499B report (reuses the paper plus the engineering chapters).

---

## 7. Experiment registry

| ID | Experiment | Phase | RQ | GPU | Cost |
|---|---|---|---|---|---|
| E1 | Normalizer audit (499A 34.85 vs 26.98) | done | — | no | $0 |
| E2 | Zero-shot: all public models × all test sets | 1 | RQ4 | 3060 / Kaggle | $0 |
| E3 | Agreement histogram + 3 ceilings on 499A N-best | 3 | RQ1 | no | $0 |
| E4 | Oracle vs N and temperature (dev) | 3 | RQ1 | 3060 | $0 |
| E5 | Error-type taxonomy of selection-proof errors (+ human labels) | 3 | RQ1 | no | $0 |
| E6 | Reference noise: WER vs verified-300; fuzzy-gated vs FA-segmented WER | 2–3 | RQ2 | 3060 | $0 |
| E7 | Hypothesis expansion: oracle lift + WER | 4 | RQ3 | no | $0 |
| E8 | LM rescoring / BERT reranker on expanded lists | 4 | RQ3 | 3060 | $0 |
| E9 | Fine-tune matrix M1–M5 | 5 | RQ3/4 | 3060 | $0 |
| E10 | Merged vs merged + harmonized (M5 vs M6) | 5 | RQ3/4 | 3060 | $0 |
| E11 | Agreement analysis after fine-tuning | 5 | RQ1/3 | 3060 | $0 |
| E12 | Final model full fine-tune | 6 | RQ4 | Modal | ~$40–60 |
| E13 | Final + expansion + LM + MBR | 6 | RQ3/4 | 3060 / Modal | ~$0–10 |
| E14 | Bootstrap CIs and paired tests | 7 | all | no | $0 |
| E15 | (optional) Demucs on the DL Sprint test | 6 | RQ4 | 3060 | $0 |
| E16 | (optional) small LLM N-best correction baseline | 6 | RQ3 | Modal | ≤ $10 |
| E17 | Agreement anatomy on ≥ 2 test sets × ≥ 2 models (12-best on FLEURS/Kathbath; Whisper-small) | 3–5 | RQ1 | 3060 | $0 |
| E18 | Pre-registered predictions (decoder-only ≈ full FT; expansion lowers oracle; selection-proof share drops after FT), then tested | 4–6 | RQ1/3 | — | $0 |
| E19 | Resource release: FA segmentation of Bengali-Loop, verified-300 references, normalizer + harness | 6 | — | — | $0 |
| E20 | **Spelling-convention fingerprint of Bangla corpora**: per corpus (DL Sprint, FLEURS, Kathbath, CV, Shrutilipi), frequency of each variant in the labeled variant pairs (ছিল/ছিলো, কি/কী, কোন/কোনো, …); disagreement between corpora vs cross-corpus WER | new 2 | RQ1/3 | no (text only) | $0 |
| E21 | **Convention share of WER for every model**: fraction of each zero-shot model's errors (6 models × 3 test sets) that are labeled spelling/dialect variants, with bootstrap CIs | new 2 | RQ1/2 | no (reuses Phase 1 outputs) | $0 |
| E22 | **Error-locus test**: encoder-only fine-tuning (decoder frozen) next to decoder-only and full; error-type breakdown of what each removes | new 4 | RQ1/3 | 3060, ~5 h | $0 |
| E23 | **Agreement as a reference-free signal**: does per-word agreement c_i predict error presence and type without references? Agreement-guided selective expansion/correction (apply only to low-agreement words) | new 2–3 | RQ1/3 | no (reuses N-best) | $0 |
| E24 | **Word-level combination baseline**: confusion-network / ROVER-style combination over the N-best vs MBR, measured against the coverage bound | new 3 | RQ1/3 | no | $0 |

---

## 7b. Figures and tables (rigor standard + full inventory)

The supervisor will scrutinize graphics, so every figure and table follows the same standard and is generated by a script from saved result files. Nothing is drawn or edited by hand.

### Standard for every graphic

1. **Reproducible:** each figure has a script in `figures/scripts/` and a data file (`figures/data/<name>.csv`) holding exactly the numbers plotted. Re-running the script regenerates the PDF byte-for-byte.
2. **Uncertainty everywhere:** every WER shown as a point or bar has a **95% cluster-bootstrap CI** (error bars or bands). Every "A vs B" comparison in a table carries a paired-bootstrap p-value or a significance marker, and **n** (utterances and recordings) is in the caption.
3. **One visual system:** one style module (`figures/style.py`). Each model and dataset keeps the same color in every figure. Colorblind-safe palette (Okabe–Ito). Fonts match the paper (8–9 pt). Exact column widths for the venue (Interspeech: 1 column ≈ 3.3 in, 2 columns ≈ 6.9 in). Vector PDF only.
4. **Self-contained captions:** a reader understands the figure without the text: what is measured, on which split, the normalizer, and how to read it.
5. **Honest axes:** WER axes start at 0 unless a zoom is explicitly marked; no 3D, no dual axes, no truncated bars.
6. **Human labels carry agreement statistics:** Cohen's κ for the error-type labels and for the verified-300 references.

### Inventory

**Figures** (★ = main-paper candidate; the rest go to the 499B report, the appendix, and an extended arXiv version)

| # | Figure | Type | Experiment |
|---|---|---|---|
| F1 ★ | System overview: Track A (anatomy) and Track B (model) on one pipeline | diagram | — |
| F2 ★ | **Agreement histogram:** 1-best errors by how many of N candidates got the word right (0…12), stacked by error type. The "plateau" figure | stacked bar | E3, E5 |
| F3 ★ | **WER waterfall:** 1-best → MBR → utterance oracle → compositional oracle, with the remaining selection-proof error split into convention / dialect / reference noise / acoustic | waterfall | E3, E5, E6 |
| F4 | Oracle WER vs N (1–12) and sampling temperature, with CI bands | line + band | E4 |
| F5 | Top-25 confusion pairs (ref → hyp) grouped by orthographic rule (final ো, ি/ী, chandrabindu, dialect suffix, …) | annotated bar / table-figure | E5 |
| F6 | WER by fuzzy-alignment-score bin, plus fuzzy-gated vs forced-alignment WER on the same recordings (selection bias) | binned bar + paired dots | E6 |
| F7 | Reference noise: per-utterance WER against original vs human-corrected references (verified-300) | paired dot / slope plot | E6 |
| F8 ★ | **Raising the ceiling:** oracle and final WER before vs after hypothesis expansion, per test set | dumbbell plot | E7, E8 |
| F9 ★ | **Train × test matrix:** WER heatmap (rows = training data M0–M7, columns = test sets + macro-average), cells annotated with Δ vs zero-shot | annotated heatmap | E9, E10 |
| F10 | Agreement histogram before vs after fine-tuning (does fine-tuning turn selection-proof errors into fixed ones?) | mirrored histogram | E11 |
| F11 ★ | **Main results forest plot:** WER ± CI for every model on every test set (ours highlighted) | forest plot | E2, E12, E13 |
| F12 | Per-recording WER distribution on DL Sprint data, by domain (drama / news / …) | box + strip | E2, E13 |
| F13 | Robustness: WER vs utterance length, speaking rate, and estimated SNR | binned line + CI | E13 |
| F14 | Cost vs accuracy: GPU-$ and GPU-hours vs macro WER for every system (Pareto front) | scatter | all |
| F15 | Training curves of the final model (dev WER vs step) | line | E12 |
| F16 | Qualitative examples: reference vs 1-best vs MBR vs final, errors color-coded by type | figure-table | E13 |

**Tables**

| # | Table | Experiment |
|---|---|---|
| T1 ★ | Datasets: hours, domain, speakers, split, license, how used (train / dev / test) | Phase 0–2 |
| T2 ★ | Main results: per-test-set WER/CER + macro-average, CIs, best in bold, significance markers | E2, E12, E13 |
| T3 ★ | Error taxonomy of selection-proof errors (% per type) with κ | E5 |
| T4 | Rescorer comparison on original vs expanded lists (MBR, LM, MBR+LM, BERT) | E7, E8 |
| T5 | Ablations of the final system (− harmonization, − expansion, − LM, − MBR, − augmentation) | E10, E13 |
| T6 | Normalizer specification (each rule, with a before → after example) | §5 |
| T7 | Compute and cost per experiment | §8 |
| T8 | Comparison with published numbers (their normalizer vs re-run in ours, clearly separated) | E2 |

**Space plan:** Interspeech allows 4 pages, so the main paper realistically holds 4–5 graphics (F2, F3 or F8, F9, F11, T2). Everything else goes into the **499B report** (no page limit, so all figures go there) and an **extended arXiv version**. If the supervisor prefers more room, a journal such as ACM TALLIP fits the full analysis.

**When each graphic gets made:** the script for each figure is written in the same phase as its experiment, not in Phase 7, so we see problems early. Phase 7 is only for final polish.

---

## 8. Budget ($0 out of pocket; Modal free credits; the $100 is an untouched reserve)

**Updated 2026-10-10.** Omi and a teammate each have Modal Starter: **$30 of free compute per month per account** (pricing page checked 2026-10-10). Goal: spend only these credits. Prices (per hour, Modal, 2026-10-10): A100 80 GB $2.50, A100 40 GB $2.10, L40S $1.95, H100 $3.95, A10 $1.10, L4 $0.80; plus CPU $0.047 per physical core and memory $0.008 per GiB (a 4-core / 32 GiB container adds ~$0.45/h). Every figure below except the credits is *est.* until a smoke test measures s/step.

| Month | Credit | Item | Account | Estimate |
|---|---|---|---|---|
| October | $30 | Volume setup + smoke test | Omi | $1–2 |
| | | M1 full fine-tune | Omi | $4–6 |
| | | E22 encoder-only | Omi | ~$3 |
| | | LR check (LoRA / full), if results warrant | Omi | $5–10 |
| | $30 | Data prep for CV / Kathbath / Shrutilipi (CPU) | teammate | <$1 |
| | | M2–M4 matrix (LoRA) | teammate | $6–9 |
| | | M5 / M6 small-scale | teammate | $4–6 |
| | | Whisper-small (optional) | teammate | ~$1 |
| | | **October total** | | **~$25–38 of $60** |
| November | $60 | Final model (Phase 5, ~300 h, full or decoder-only) incl. smoke test | Omi (+ teammate if > $30: checkpoint moved between accounts) | $15–25 |
| | | E16 LLM correction row (optional) | teammate | ≤ $10 |
| | | Buffer (reruns, failed runs) | both | rest |
| | | **November total** | | **~$15–35 of $60** |

**Extra compute found 2026-10-10 (backup only: user dropped GCP for now, 'too much overhead'; Anyscale needs an invite code; PROGRESS §55).** Vertex AI spend cap $55 set; Vertex L4 training quota still 0 (needs a request); gcloud installed + logged in on the PC. (1) **Google Cloud**, project `strong-kit-511213-i1` ("BanglaAsr"): paid billing account (card linked; the $300 trial expired in July 2026), **6 x $10 Google Developer Program credits = $59.49 left, scope all of Google Cloud, valid into 2027**; GPU quota approved: GPUs (all regions) = 1, NVIDIA L4 = 1 per region. Plan: learning-rate / epochs check and possibly the Phase 5 final model on one L4 (24 GB; full FT peak 15.4 GiB on the A100), est. $0.70-0.90/h (unverified), ~65-80 L4-hours. Safety needed before any VM: self-shutdown after every job + hard time limit, budget alert below $59 (check whether 'Budgets & caps' offers a real cap), 10-minute test to measure cost. Runner to build (one session). (2) **Anyscale**: $100 sign-up credit, A100 ~$4.96/h (~2x Modal), card/expiry unverified; not signed up. (3) Google Cloud's $300 trial and Hugging Face free inference: not usable (expired / 5 GPU-min per day).

**Rules.**
1. Before the first job, set a **workspace budget** in each account (Modal FAQ: "set a Workspace budget"; Settings, check the exact place in the dashboard) to $30, and do not add a card if Starter allows running without one, so nothing can be charged. To check: whether unused credit rolls over (pricing page does not say); assume it does not and spend October's before Oct 31.
2. Every paid job: 10-minute smoke test first, checkpoints on a Modal Volume every ~15 min, a cost estimate from the measured s/step given to Omi before the full run.
3. Each person runs jobs only on their own account. No extra accounts to collect credit.
4. Comparability: all rows of one comparison are scored on one GPU type. Phase 4 onwards: Modal A100 for every row (incl. the zero-shot baseline re-score `tugstugi_a100`); Phases 1–3: the 3060.
5. Free fallbacks if credit runs out: the 3060 (LoRA, decoder-only, all inference) and Kaggle (2× T4, ~30 GPU-h/week; no bf16, 12 h sessions).
6. The original $100 stays as reserve for an unexpected rerun of the final model; using it needs Omi's yes.

---|---|---|
| All experiments E2–E11 | your RTX 3060 + Kaggle free GPU | $0 |
| Smoke tests before paid runs | Modal | ~$5 |
| Final model (E12) | Modal (A100-class) | ~$40–60 |
| N-best for final model (E13) | local / Modal | ~$0–10 |
| Optional E16 | Modal | ≤ $10 |
| **Buffer** | | **~$20–30** |

Rules: every paid job gets a smoke test first; every paid job writes resumable checkpoints; I give you a cost estimate before every `modal run`.

---

## 9. Risks and what we do about them

| Risk | Likelihood | Mitigation |
|---|---|---|
| A paper appears that does our anatomy for Bangla/AED | low–medium | re-run novelty search monthly; analysis framing can pivot to "dialect" and "reference" parts |
| Gate 3 fails (plateau is acoustic, not orthographic) | medium | still publishable as "the plateau is acoustic in Bangla too, contrary to the spelling hypothesis"; Phase 4 shifts to LM/acoustic methods |
| We don't beat hishab conformer on FLEURS | medium–high | claim best on DL Sprint media speech + macro-average; report honestly; consider fine-tuning the conformer itself if it wins Gate 1 |
| NeMo won't install on Windows | high | Kaggle notebook or WSL2 |
| Disk fills up (78 GB free) | medium | hour caps per source; delete raw downloads after conversion to 16 kHz FLAC |
| Bengali-Loop test references not public | medium | use our held-out recordings + verified-300; say so plainly |
| Dataset license forbids model release | medium | exclude that source from the released model only |
| Local GPU too slow for the matrix | low–medium | shrink to 30h per source or fewer runs (drop M4) |
| Team bandwidth | medium | the labeling tasks are small and well-defined (§10) |

**Reviewer checklist (use before submission):** strict WER headline ✔ normalizer published ✔ no tuning on test ✔ CIs on every comparison ✔ baselines re-run in our harness ✔ data licenses listed ✔ the closest prior work (Novosad 2026, Vimarsha, Jinnai, Swiss German) cited and differentiated ✔.

---

## 10. Team split (suggestion)

| Person | Owns |
|---|---|
| Omi | pipelines, runs, Modal, final model, release |
| Teammate 2 | data: test-set downloads, verified-300 references, license table |
| Teammate 3 | error-type labeling, related-work section, figures |
| All | writing in Phase 7 |

---

## 11. Your steps this week (Phase 0), beginner level

Do these in order. Each takes 5–15 minutes. Tell me when each one is done (or paste any error).

**Step 1: Create a Hugging Face account and token** (needed to download FLEURS and Kathbath).
1. Go to https://huggingface.co/join and sign up (verify your email).
2. Click your profile picture (top right) → **Settings** → **Access Tokens** → **Create new token**.
3. Choose **Read**, name it `asr`, click **Create token**, and copy it. Don't paste it to me or anywhere else.
4. Open a terminal in the project folder (in VS Code: *Terminal → New Terminal*; it should show `D:\Projects\ASR Paper Code`).
5. ✅ Done (2026-10-06). Type `./Scripts/hf.exe auth login` and press Enter. Paste the token when asked (nothing appears while you paste, that's normal) and press Enter. If it asks about git credentials, type `n`.
6. Open https://huggingface.co/datasets/ai4bharat/Kathbath and https://huggingface.co/datasets/google/fleurs while logged in. If either page shows an **"Agree and access repository"** button, read the terms and click it.

**Step 2: Check whether the DL Sprint test transcripts are public.**
1. Go to https://www.kaggle.com/competitions/dl-sprint-4-0-bengali-long-form-speech-recognition/data (log in).
2. Look at the file list on the right. Tell me the **exact file names and sizes**. In particular: is there anything like `solution.csv`, `test.csv` with text, or a `test/annotation` folder?
3. Also tell me how many files are in `test/audio` there (you have 24 locally; the paper mentions 37 test recordings).

**Step 3: Turn on free Kaggle GPUs** (backup compute, about 30 GPU-hours/week).
1. On Kaggle: profile picture → **Settings** → **Phone Verification**, and verify your phone.
2. That's it. Later I'll give you notebooks to upload.

**Step 4: Check where Common Voice Bengali is downloaded from.**
1. Go to https://commonvoice.mozilla.org/en/datasets.
2. Select **Bengali** in the language dropdown. Note the **latest version number** and the **size**. If the page sends you to a different site (Mozilla Data Collective), tell me; you may need an account there.
3. **Don't download yet.** It's big; I'll tell you exactly which file once we've checked disk space.

**Step 5: Tell me two dates.**
1. Your NSU 499B final deadline (report + defense).
2. The Interspeech 2027 submission deadline. Search "Interspeech 2027 important dates"; if it isn't posted yet, say so and we'll plan for early March.

**Meanwhile, I start Phase 3 (E3, the agreement analysis)** on the 499A N-best lists you already have. It needs no downloads and no GPU, and it tells us early whether the paper's central claim holds (Gate 3).

---

## 12. Spelling, meaning and a downstream task (added 2026-11-03, after the RA's review)

**The feedback (Rafat, RA of Nabeel Sir, WhatsApp 2026-11-03).** (1) A spelling method only counts if it works beyond a hash table. (2) Is spelling normalization needed at all? His answer: no, a reader does not care which spelling is used; it is worth something only if it improves a downstream task such as retrieval. (3) Analyse the important words, the ones that change the meaning of the sentence; dialects too. Omi is already filtering the variant-pair list down to the meaning-changing pairs.

**What we already have.**
- Learned rewrite table (`pipeline/12_raise_ceiling.py`, §45): this IS a hash table. Rewriting alone gets 17.58 on DL Sprint eval vs 17.46 for expanded LM-MBR; expanded LM-MBR beats rewriting significantly on FLEURS (−0.75) and Kathbath (−0.97) (`docs/research_audit.md`, post hoc).
- Rule-based spelling key `fold()` in `src/bangla_asr/common/variants.py`: character rules (ী/ি, ূ/ু, ঈ/ই, ঊ/উ, য়/য, ৎ, ঙ/ং, final ো except emphatic stems, chandrabindu, ZWJ/ZWNJ, final hasanta). Not a table: it applies to words never seen in training. Humans called its "convention" pairs spelling in 97.5% (pairs) / 96.6% (audit) (§64, R68).
- Spelling-aware WER (§74, R71): spelling = 15–50% of every system's errors; ~40% of the fine-tuning gain on DL Sprint is spelling convention. This supports Rafat's point 2: spelling is mostly cosmetic.
- Human labels: `results/labels/pair_labels.csv` (896 word-pair labels: spelling / dialect / different word), `audit_units.csv`, 605 verified references.
- Saved predictions for every scored system on every set (zero-shot, M1, final, Hishab, IndicConformer, list correction): no new ASR inference is needed.
- Test-set structure: FLEURS-test 920 clips = 349 sentences, 328 of them read by more than one speaker (natural multi-relevant retrieval set); Kathbath, CV and DL Sprint eval have unique sentences (known-item search only).

**Not available:** any downstream task; a dialect speech set (annotators labelled ~1% of DL Sprint differences as dialect, §64).

### New experiments (pre-register the predictions in PROGRESS before running any of them)

| ID | Question | How | Data | Cost |
|---|---|---|---|---|
| **E25** | Does a rule-based spelling key generalize beyond a lookup table? | Two keys: `fold()` (exists) and a deeper phonetic key (adds শ/ষ/স, ন/ণ, জ/য and other rules, each proposed from DL Sprint train/dev pairs only, with a written reason, before looking at any test pair). Score each as a same-word detector on the human-labelled pairs: precision and recall of "spelling" vs "different word", split by whether the word occurs in our 156 h of training text. Baselines: the learned rewrite table (it cannot cover unseen words by construction) and UzZaman & Khan's 2004 Bangla phonetic encoding (prior work; the key itself is not our claim). | pair_labels.csv, audit_units.csv | CPU, $0 |
| **E26** | Does better ASR, and does spelling-insensitive matching, improve retrieval? | (a) **Keyword search:** query terms = content words chosen by a fixed rule (not a stopword, IDF in a fixed band, at least 2 relevant clips) from the references; relevant clips = clips whose reference (verified reference where available) contains the term; BM25 over each system's transcripts; MAP and recall@10. (b) **Sentence search, FLEURS:** query = typed reference sentence, relevant = every reading of it; MAP and R@1. Matching conditions: exact words / `fold()` / deeper key / character 3-grams. Systems: zero-shot, M1, final, Hishab, IndicConformer CTC, list-corrected zero-shot. Paired bootstrap over queries. | 4 test sets (DL Sprint eval, FLEURS, CV, Kathbath) | CPU, $0 |
| **E27** | How much of the error is in meaning-carrying words? | Error rate on content words only (stopword list fixed in advance) and IDF-weighted WER; count of meaning-changing pair errors per system using Omi's filtered pair list; optional sentence-embedding similarity between reference and hypothesis (multilingual sentence encoder, 3060). Reported next to WER and spelling-aware WER, never instead of WER. | 4 test sets | CPU / 3060, $0 |
| E28 | Dialects | Needs a regional Bangla speech test set: RegSpeech12 (~100 h, 12 dialects, Kaggle; licence to be checked). Deferred to the conference paper; listed as future work in the report. | — | — |

**Predictions to write down before running (directions, no thresholds tuned on test):**
- P-E25: the deeper key raises recall on unseen-word spelling pairs over `fold()` and over the rewrite table (which has zero recall there), with precision still above 90%.
- P-E26a: the final model beats zero-shot in keyword-search MAP on every set.
- P-E26b: spelling-insensitive matching helps zero-shot more than the final model (fine-tuning already learned the reference spelling), so the gap between the two shrinks under the key.
- P-E26c: on the final model, the gain from the key is small. If true, Rafat's point 2 holds for the fine-tuned model, and the honest message is: spelling handling matters for retrieval with off-the-shelf models, much less after fine-tuning.
- P-E27: the final model's error rate on content words is higher than its overall WER (errors concentrate in rare, informative words; consistent with the unseen-vocabulary finding of §62).

### Order (results freeze Nov 12)
1. Nov 3–4: novelty check (spoken-content retrieval with ASR spelling variation in Bangla/Indic; Bangla phonetic encodings; meaning-weighted ASR metrics), then write the predictions above into PROGRESS with today's date.
2. Nov 5–7: E25 (key rules from train/dev only, then one scoring pass).
3. Nov 7–10: E26 (term list built once from a fixed rule, frozen before any system is scored).
4. Nov 10–11: E27, figures (§7b style), README section.
5. Nov 12: freeze. E28 goes to future work.

**Rules that still hold:** WER and the normalizer stay as they are; the new numbers are extra columns. Nothing is tuned on a test set: key rules come from DL Sprint train/dev, the term-selection rule is fixed before scoring. Every number goes into the Results Registry with script, split and normalizer.

**If it fails:** a negative E26c (key helps nothing after fine-tuning) is still a result, and it answers Rafat's "is it needed?" with data. A negative E25 (deeper key loses precision) means we report `fold()` only.

---

## 13. A clean full retrain (added 2026-11-04; conference version, after the Nov 12 freeze)

**Goal (Omi):** lower WER everywhere with no contamination. Omi hoped for single digits; the honest target from our own data-scale curve is narrower.

**What our runs say (Kaggle T4, same harness):** M5 40 h avg 13.18 -> M5-full 156 h 12.04 (−1.14) -> M5-300 300 h 11.78 (−0.26; DL Sprint and Kathbath flat). Another doubling of the same kind of data buys about 0.3. Whisper large-v3 is not a shortcut (zero-shot 79.9% FLEURS, 93.2% Kathbath: it barely knows Bangla; tugstugi has the Bangla pretraining). The largest remaining gaps are not data volume: spelling conventions (spelling-aware average 8.04 vs WER 11.80, R71), reference noise (1.8-4% of reference words wrong, R64/R67) and unseen rare words (~5 points on FLEURS for every model, §62).

**Targets (to pre-register in PROGRESS before training):** average below the final model (11.80) by at least 0.3; CV and Kathbath below 10; DL Sprint eval about 10.5-11; FLEURS stays above 14 (not a target). No set significantly worse than the final model.

**Data (sizes to be measured first; nothing below is verified yet):**
1. The current 300 h with the number fix applied to its text (confirmed readings, verbalize_numbers.py + judge_numbers.py), and the ~2,700 clips whose digits were not heard either dropped or kept with the number removed (decide on DL Sprint dev).
2. Unused clean hours: Kathbath train beyond the 34 h used; Shrutilipi beyond the 28 h used; Common Voice validated clips beyond the official 34 h train split; OpenSLR 53 beyond the 144 h used (~59 h); FLEURS train (~10 h); IndicVoices Bengali (licence and size to check).
3. Same source shares logic as v1.2 if one source dominates.

**Contamination checks (all required before training; tools exist: `analysis/own_contamination.py`, `prepare_openslr53.py --exclude_text`, Kathbath speaker exclusion):**
- sentence: every training sentence that matches (normalized) any test or dev sentence of DL Sprint eval/dev, FLEURS test/validation, CV test/dev, Kathbath valid is dropped;
- speaker: Kathbath valid speakers, CV test/dev `client_id`s, FLEURS test speakers (if recoverable) excluded from training;
- recording: no DL Sprint eval/dev recording in training (already by the split);
- report the same numbers as §75 (recordings, speakers, sentence overlaps, memorization) for the new model; state that the inherited base model (tugstugi) cannot be audited.

**Measured sizes and licences (2026-11-04, Hugging Face API + source pages):**

| Source | Bangla hours available | Used in M5-300 | Licence | Access |
|---|---|---|---|---|
| Kathbath (`ai4bharat/Kathbath`) | 115.8 h (IndicSUPERB table) | 33.9 h | CC-BY-4.0 | gated (auto), our Modal HF token has access |
| Shrutilipi (`ai4bharat/Shrutilipi`, All India Radio news) | 443 h (AI4Bharat page; ~65 GB) | 28.1 h | CC-BY-4.0 (AI4Bharat does not own the radio audio) | gated (auto) |
| Common Voice bn (`fsicoli/common_voice_22_0` mirror, CC0) | CV-14: 1,268 h recorded; validated share not found yet, much larger than the 34 h official train split | 34.4 h | CC0 | open |
| IndicVoices (`ai4bharat/IndicVoices`) | Bangla share not found (corpus: 1,639-3,200 transcribed h over 22 languages, median 73-122 h) | 0 | CC-BY-4.0 | gated (auto) |
| FLEURS train (`google/fleurs` bn_in) | ~10 h | 0 | CC-BY-4.0 | open |
| OpenSLR 53 remainder | ~59 h | 144 h of 203 | CC BY-SA 4.0 | open |

So the retrain can reach roughly 800-1,000 h, mostly in-domain for three test sets (Kathbath for Kathbath, CV validated for CV, broadcast news for DL Sprint), unlike the OpenSLR read news that bought only 0.26 points. Contamination work grows with it: CV validated contains the test and dev clips and their speakers (exclude by clip id and client_id); Kathbath valid speakers stay excluded; Shrutilipi and IndicVoices need the sentence check against every test set. Cost at M5-300's measured rate (~$0.016 per hour of audio per epoch): ~1,000 h x 2 epochs = ~$32 of A100, plus data prep (Shrutilipi alone ~65 GB on Modal CPU). First step: count CV validated hours after excluding test/dev clips and speakers, and the IndicVoices Bangla hours, on Modal CPU with the HF secret.

**Recipe:** M5-300's recipe for comparability (full fine-tuning of tugstugi, 2 epochs, lr 1e-5), then the same dev-chosen weight-averaging rule as the final model (§68). One run, no test-set selection.

**Separate experiment, not mixed into the retrain:** per-corpus spelling conventions learned from each corpus's TRAIN split (not test), applied as an output step and reported as its own row with E27's meaning-error check (tables can add meaning errors).

**Cost and time:** data prep on Modal CPU (~$1-3), training ~$18-25 for ~500-600 h x 2 epochs at M5-300's measured rate ($9.64 for 300 h x 2), scoring on Kaggle ($0). About a week of data work; training one night. Budget: $90 across three accounts (November).

**Order:** (1) measure sizes and licences of the extra sources; (2) build manifests with the contamination checks, report them; (3) pre-register targets in PROGRESS; (4) train, average, score; (5) README/paper rows labelled as the post-freeze retrain.

**Update 2026-11-04 (evening):** IndicVoices bn measured (608 h available, 400 h pulled, 1,940 speakers, clean); RegSpeech12 measured (~100 h, 12 regions; its 10 Ben-10 regions are in the base model's training, Comilla + Noakhali are not); Omi chose spoken-word numbers. The retrain is now **retrain-850**, pre-registered in PROGRESS §107: number-fixed M5-300 + IndicVoices 400 h + RegSpeech12 Ben-10 regions + OpenSLR remainder (~830 h); tests add SUBAK.KO, RegSpeech12-unseen (Comilla + Noakhali) and RegSpeech12-seen (flagged); primary metric = no-digit WER against v1.0.

## 14. Fast, usable, and context-aware (added 2026-11-26; the ACL 2027 paper)

**Decisions (Omi, 2026-11-26):** the Dec 1 report is dropped; all work goes into one paper for **ACL 2027, ARR deadline Jan 4, 2027** (research track; the industry track is the fallback, its date is not out yet and is usually later). We keep going without a weekly schedule. Rafat bhai's push: "think -> reason -> transcribe", acoustic variability (SNR), streaming. Claude orchestrates; Grok builds.

**Research question:** *What does speed cost a Bangla speech recognizer, which errors does it add, and how much does context give back?* The model is done (v1.0, 11.18 DL Sprint eval). This section makes it fast (quantization, vocabulary trim, distillation), live (pseudo-streaming), and context-aware (previous-text prompting = the "think" step), and explains every change with the error anatomy we already built (spelling variant / dialect / real word / rare word / number).

### 14.1 Rules that carry over
- Normalizer, eval split and `pipeline/eval_zero_shot.py` are frozen. Every new row names its GPU; a 3060 number next to a T4 or A100 number needs a paired check first.
- Every prediction and gate below is copied into PROGRESS (pre-registration entry) **before** its first score. Tuning on dev only (DL Sprint dev); each test set scored once per final config.
- Reference model for every comparison: **v1.0** (`data/release/model`, HF `OmiKhan/bangla-asr-whisper-medium` rev a445e3f), greedy.
- Speed is always measured on the same GPU, same batch, warm, over the same clips: real-time factor (RTF), decoded tokens/s, peak VRAM, model size on disk.
- Omi launches every Modal job (`pipeline/modal_launch.py`); Claude may run local 3060 scoring jobs in the background (never force-kill a GPU job). Smoke run with a budget cap before every paid run.

### 14.2 Who does what
- **Claude (head):** specs, review of every diff, verification by real runs, analysis, pre-registration, PROGRESS/README, the paper.
- **Grok (builder, `head-builder` skill):** writes the code from `.claude/spec.md`. Lanes (one long-lived session per area, sequential in this checkout unless two run at once, then one worktree each): `speed` (quantization, vocabulary trim, distillation, speed benchmark), `context` (prompting), `stream` (pseudo-streaming + latency scoring), `web` (demo and app). Grok never commits; Claude commits as Omi after verifying.
- **Omi:** Modal launches, Kaggle runs if needed, decisions on money and scope, Rafat bhai.

### 14.3 Workstreams

**S0. Speed baseline and quantization ($0, 3060).**
Convert v1.0 to CTranslate2 (float16, int8_float16, int8) and benchmark against the HF fp16 model: RTF, tokens/s, VRAM, size; WER on DL Sprint eval, FLEURS, CV, Kathbath. Also **tokens per word**: Whisper's tokenizer on Bangla reference text vs English text of the same sentences (FLEURS bn vs en, parallel), which explains why Bangla decoding is slow.
Harness change: `--compute_type` for the `ct2` family (today it is hard-wired to float16).
*Prediction P39:* int8_float16 is within +0.3 WER of HF fp16 on every set and at least 2x faster. If it holds, int8 is the deployment default for everything after.

**S1. Vocabulary trim, "keep only the Bangla part" ($0, 3060).**
Keep the token ids used by tokenizing all *training and dev* text (never test text), every special and timestamp token, and all 256 byte-level tokens (so any string stays representable); cut the decoder embedding/output rows to that set; remap ids in a thin wrapper so the original tokenizer still decodes. Measure size and speed.
*Gate P40 (correctness, not a trade-off):* greedy output identical to v1.0 on all of DL Sprint dev. Any difference is a bug. Expected gain is small (~6% size, ~10% decoder time); it is reported as a negative-to-small result if so. Whisper has no separate "Bangla weights": the encoder and decoder layers are shared by all languages, only the vocabulary is language-specific.

**S2. Previous-text prompting, the "think" step ($0, 3060).**
Feed the model the hypothesis text of the previous k clips of the same recording (its own output, never the reference) as Whisper's prompt (`prompt_ids` / `<|startofprev|>`). Applies where clips come from continuous recordings: DL Sprint eval and the 22 whole recordings (`pipeline/eval_longform.py`); FLEURS/CV/Kathbath are unrelated single sentences, so prompting is not applicable there (reported as such).
Tune on DL Sprint dev only: k in {0, 1, 2}, prompt cap in tokens. Watch for repetition loops and hallucinated carry-over (report the repetition rate).
*Prediction P41:* DL Sprint eval WER drops by at least 0.2 with the dev-chosen k, and errors on words repeated within a recording (names, topic words) drop more than other errors.
*S2b (only if P41 fails because v1.0 never saw prompts in training):* fine-tune with the previous reference text as prompt (50% prompt dropout), M5-300 recipe, ~$10. Pre-register separately.

**S3. Whisper large-v3 as a stronger teacher (pilot first).**
Risk is high: large-v3 zero-shot is 79.9% FLEURS / 93.2% Kathbath (§13); tugstugi has Bangla pretraining. So: smoke run (20 steps, cost and memory on the Modal A100, check the output is Bangla script only), then a **pilot: large-v3 on DL Sprint train only (60 h), M1 recipe**, against M1 (11.34 eval; compare on DL Sprint dev).
*Gate P42:* large-v3 pilot beats M1 on DL Sprint dev by at least 0.5. Only then the full 300 h run (~$25-35). Otherwise dropped; v1.0 stays the teacher. Large-v3 is never the shipped model (about 2x slower than medium); it only matters as a teacher.

**S4. Distillation, fewer decoder layers (Modal).**
Student = teacher's encoder (frozen) + k decoder layers initialized from the teacher's (spread across depth, as in distil-whisper, Gandhi et al. 2023), trained on the M5-300 list (the same 300 h as v1.0) with cross-entropy on the human text + KL to the teacher's token distribution. Teacher = v1.0 (start now), re-run with the large-v3 teacher only if S3 passes. Students k = 2 and 4 (8 as fallback), k chosen on dev. Then combine the winner with S0 (int8) and S1 (trim): the shipped fast model.
*Gate P43 (Omi, 2026-11-26):* accept a student only if DL Sprint eval WER is at most **v1.0 + 2.5** and decoding is at least **3x faster** than v1.0 fp16 on the same GPU; every set reported. If no k passes, that is a reported result and v1.0 stays.
*Prediction P44:* the errors distillation adds are mostly rare words and real-word substitutions, not spelling variants (the variant share of errors does not rise).
Cost: ~$8-15 per student (encoder frozen; teacher forward pass included); smoke first.

**S5. Pseudo-streaming live captions ($0, 3060).**
LocalAgreement-2 (Machacek et al. 2023, `whisper_streaming`): audio arrives in chunks of c seconds; the model re-decodes a rolling buffer; words are committed once two consecutive decodes agree; draft words are shown at once. Run as a real-time simulation on the 22 whole eval recordings with the fastest accepted model (+ S2 prompting).
Metrics: WER of committed text (whole-recording scoring, same normalizer); **latency** = commit time minus the word's end time from our forced alignment; **flicker** = share of draft words later changed; RTF (must stay < 1 on the 3060, also measured on CPU int8).
Report the curve over c in {0.5, 1, 2, 3} s (no gate).
*Prediction P45:* streaming errors concentrate near buffer cuts: the WER of words within 1 s of a cut is higher than elsewhere, and prompting (S2) narrows the gap.

**S6. SNR and acoustic variability ($0, analysis only).**
Estimate SNR per eval clip (WADA-SNR or a VAD-based speech/non-speech energy ratio; method fixed before scoring), bin, and report WER by SNR bin for v1.0, the student and streaming. Answers Rafat bhai's question without training. No noise augmentation unless the bins show a large low-SNR gap (then pre-register it separately).

**S7. Paper (runs alongside everything).**
ARR long paper (8 pages, check the 2027 call), anonymized repo copy for review. Story: diagnosis (why rescoring plateaus) -> the model -> what speed costs and which errors it adds -> what context gives back -> live captions at a given delay. Figures per §7b. Rafat bhai reviews the full draft before submission.

**S8. App and website (after the paper's numbers exist).**
Live captions in the web demo (microphone and file upload, streaming view with draft and committed words), English and Bangla UI. Not research; built in the `web` lane when the research lanes are idle or after submission.

### 14.4 Order and dependencies
S0, S1, S2 and S6 first (all $0, local, independent). S4 with the v1.0 teacher and the S3 smoke/pilot as soon as December credits reset. S5 once a fast model exists (it can start on int8 v1.0). S7 throughout; S8 last.

### 14.5 Budget
November credit left (2026-11-26, `modal billing summary`): friend ~$17, newacct ~$12, mehboobehsankhan ~$5, asr499 $30 (no data on it). December: ~$30 per account after the reset. Planned: S3 smoke + pilot $6-10 (full run $25-35 only if P42 holds), S4 $25-45 for two or three students, S2b ~$10 if needed. Total about $40-100, inside December's credit.

## Sources

- Novosad, The Anatomy of the CTC Oracle Gap — https://arxiv.org/abs/2606.23306
- Jinnai, Re-evaluating MBR Decoding for ASR — https://arxiv.org/abs/2510.19471
- Vimarsha — https://arxiv.org/abs/2609.24199
- What is lost in Normalization? — https://arxiv.org/abs/2409.02449
- Unsupervised Language-agnostic WER Standardization — https://arxiv.org/abs/2303.05046
- Subtitle-Aligned Fine-Tuning of Whisper for Swiss German — https://arxiv.org/abs/2606.07608
- Bengali-Loop — https://arxiv.org/abs/2602.14291
- Bangla-WhisperDiar (Bhuiyan et al.) — https://arxiv.org/abs/2605.08214
- DL Sprint 4.0 papers — https://arxiv.org/abs/2602.23070, https://arxiv.org/abs/2602.21183, https://arxiv.org/abs/2602.21741, https://arxiv.org/abs/2602.22935
- Vistaar / IndicWhisper — https://github.com/AI4Bharat/vistaar
- Bengali ASR benchmark (FLEURS, NFC) — https://github.com/ehzawad/bengali-asr-benchmark
- Factors affecting ASR performance in Indic languages — https://arxiv.org/abs/2606.09335
- Bengali.AI 2023 1st place — https://www.kaggle.com/competitions/bengaliai-speech/writeups/chimege-1st-place-solution
- DL Sprint 4.0 ASR competition — https://www.kaggle.com/competitions/dl-sprint-4-0-bengali-long-form-speech-recognition
