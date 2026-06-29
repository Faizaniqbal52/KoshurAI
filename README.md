# KoshurAI

> Specialized Neural Machine Translation and language infrastructure for Kashmiri — a 7M-speaker, extreme low-resource Indic language with no prior neural MT solution.

[![arXiv](https://img.shields.io/badge/arXiv-Koshur--Diacritizer-b31b1b)](https://arxiv.org/abs/2606.15883)
[![arXiv](https://img.shields.io/badge/arXiv-Koshur--Pixel-b31b1b)](https://arxiv.org/abs/2606.23144)
[![HuggingFace](https://img.shields.io/badge/🤗-Faizaniqbal-FFD21E)](https://huggingface.co/Faizaniqbal/KoshurAI_Tarjuma_v3)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](LICENSE)

---

## The Problem

Kashmiri (`ks`) is an Indo-Aryan language written in a modified Perso-Arabic Nastaliq script, spoken by ~7 million people. Despite this scale, it is one of the most underserved languages in modern NLP:

- No specialized neural machine translation system exists.
- Coverage in multilingual foundation models (NLLB-200, mBART, XLM-R) is shallow and noisy.
- Public parallel corpora are nearly absent. The largest prior public resource is a few thousand sentence pairs of inconsistent quality.
- Standard evaluation benchmarks (FLORES-200) under-represent Nastaliq orthography and dialectal variation.

The result: an entire linguistic community has near-zero access to the AI tooling that English speakers take for granted — translation, summarization, search, voice assistance, automated content moderation, and education tools.

## Motivation

KoshurAI is the language-infrastructure pillar of a broader low-resource & multilingual AI research program. The hypothesis driving this work:

> Careful corpus engineering combined with multi-stage adapter-based fine-tuning of a strong general-purpose foundation model can produce a competitive specialized NMT system for an extreme low-resource language, at a small fraction of the training cost of distilling a massively multilingual model.

If true, this is a reproducible recipe for the ~3,000+ languages currently outside the reach of frontier AI.

## Research Questions

- **RQ1.** Can multi-stage LoRA/QLoRA fine-tuning of a general-purpose foundation model (Gemma 3 4B) produce a competitive NMT system for an extreme low-resource language?
- **RQ2.** How does corpus engineering *quality* (human verification, normalization, alignment validation) compare to corpus *quantity* under low-resource constraints?
- **RQ3.** What evaluation methodology generalizes when standard benchmarks (FLORES-200) under-represent the target language's orthography and dialectal range?

## Methodology

Multi-stage parameter-efficient fine-tuning pipeline on Gemma 3 4B, with corpus engineering treated as a first-class research artifact rather than a preprocessing step.

```mermaid
flowchart LR
    A[Raw Sources<br/>InPage docs, web,<br/>literary corpus] --> B[Normalization<br/>Unicode + Nastaliq<br/>canonicalization]
    B --> C[Alignment<br/>Validation]
    C --> D[Human<br/>Verification]
    D --> E[Parallel Corpus<br/>150K+ pairs]
    A --> F[Monolingual<br/>Corpus<br/>2M+ tokens]
    E --> G[Stage 1: LoRA<br/>Fine-tuning]
    F --> G
    G --> H[Stage 2: QLoRA<br/>Optimization]
    H --> I[Evaluation<br/>COMET · FLORES-200<br/>native-speaker review]
    I --> J[KoshurAI v3]
```

**Base model:** Gemma 3 4B
**Adapter strategy:** LoRA → QLoRA (multi-stage; quantized adapter weights for the second stage)
**Training framework:** PyTorch + Hugging Face Transformers + PEFT
**Compute:** Single-GPU CUDA training (consumer hardware feasible)

## Datasets

| Dataset | Size | Description | Status |
|---|---|---|---|
| KS–EN parallel corpus | **150K+ human-verified pairs** | Self-curated · sourced from InPage-format documents · literary, journalistic, and conversational registers · alignment validation + human spot-checks | Internal · publication pending |
| KS monolingual corpus | **2M+ tokens** | Self-curated · used for continued pre-training and back-translation | Internal · publication pending |
| FLORES-200 (ks) | 1,012 sentences | External benchmark · used for evaluation only | Public |

All internal datasets were collected and verified by the author with native-speaker consultation. Verification methodology and dataset cards are documented in `docs/dataset.md`.

## Results

Evaluation on FLORES-200 (Kashmiri devtest split), COMET-22 metric.

| Direction | Model | COMET | Δ vs NLLB |
|---|---|---|---|
| **KS → EN** | NLLB-200-distilled-600M | 0.6741 | — |
| **KS → EN** | **KoshurAI v3** | **0.6982** | **+0.0241** |
| **EN → KS** | NLLB-200-distilled-600M | 0.6431 | — |
| **EN → KS** | **KoshurAI v3** | **0.6604** | **+0.0173** |

KoshurAI demonstrates competitive performance against Meta's NLLB-200-distilled-600M baseline across both translation directions, while training on a small fraction of NLLB's data and compute.

Full evaluation methodology, per-domain breakdown, and qualitative samples are in `docs/results.md`.

## Architecture

```mermaid
flowchart TB
    Input[Source text<br/>KS or EN] --> Tokenize[Gemma SentencePiece<br/>Tokenizer]
    Tokenize --> Base[Gemma 3 4B<br/>Frozen base weights]
    Base --> LoRA[LoRA adapters<br/>Stage 1: linguistic adaptation]
    LoRA --> QLoRA[QLoRA adapters<br/>Stage 2: task specialization]
    QLoRA --> Decode[Autoregressive<br/>decoding]
    Decode --> Output[Target text<br/>EN or KS]
```

Key design decisions:

- **LoRA on Q/K/V/O projections only.** Rank 16 in Stage 1, rank 32 in Stage 2. Keeps adapter footprint under 1% of base parameters.
- **Two-stage adaptation.** Stage 1 trains on monolingual + back-translated data to teach the script and orthography. Stage 2 trains on the human-verified parallel corpus for the translation task. Inverting the order collapses performance — see `docs/ablation.md`.
- **QLoRA in stage 2 only.** Base remains in 4-bit NF4 quantization for stage 2 to fit consumer GPU memory; adapter weights remain in bf16.
- **No vocabulary expansion.** Gemma's SentencePiece tokenizer handles Nastaliq adequately after normalization; expanding the vocab hurt performance in early experiments.

## Reproducing the Results

```bash
git clone https://github.com/Faizaniqbal52/KoshurAI.git
cd KoshurAI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download FLORES-200 evaluation set
python scripts/download_flores.py

# Run evaluation against released checkpoint
python eval/run_comet.py --checkpoint Faizaniqbal/koshurai-v3 \
    --direction ks-en \
    --split devtest
```

Training scripts in `training/` reproduce the full multi-stage pipeline given access to the internal corpus. The released checkpoint on Hugging Face is fully evaluable on FLORES-200 without internal data.

Hardware requirements:
- **Inference:** any GPU with ≥ 8 GB VRAM, or CPU (slow)
- **Stage 1 training:** ≥ 24 GB VRAM
- **Stage 2 (QLoRA) training:** ≥ 16 GB VRAM

## Examples

| Source (KS) | KoshurAI v3 (EN) |
|---|---|
| کیاہ چھُو حال؟ | How are you? |
| یہ کتاب میٚنہٕ تہٕ زبردست چھ | This book is excellent. |
| اَدَب باپَتھٕ کاشُر زبان چھ پنُن خاص جانكاری | Kashmiri literature has its own distinctive identity. |

Larger qualitative sample sets are in `docs/examples.md`.

## Failure Cases

Documented systematic failure modes (`docs/failures.md`):

- **Idioms and culturally-loaded phrases.** The model translates literally where a fluent translator would paraphrase. Worst on poetic registers.
- **Rare dialectal variants.** Kishtwari and Poonchi sub-dialects underrepresented in the corpus; model defaults to the standard Srinagar dialect.
- **Long sequences (>128 tokens).** Quality degrades on paragraphs; sentence-level translation remains the sweet spot.
- **Code-switched input (KS + EN + Urdu).** Common in real-world chat data; the model frequently drops the non-Kashmiri spans.
- **Numerals and proper nouns.** Mixed handling — Arabic-Indic numerals (٠–٩) sometimes pass through untranslated.

## Lessons Learned

- **Corpus quality dominated quantity.** A 150K human-verified parallel set outperformed a 600K noisy web-scraped set in early experiments. Aligning, deduplicating, and validating was the single highest-leverage activity in the project.
- **Stage ordering matters.** Pre-training on monolingual data *before* the parallel fine-tune produced a +0.03 COMET gain over the reverse order.
- **General-purpose foundations beat specialized multilingual models for narrow tasks.** Gemma 3 4B + targeted LoRA outperformed direct fine-tuning of NLLB-200-distilled-600M on the same KS data.
- **Standard benchmarks under-measure low-resource quality.** FLORES-200 is the best available but biased toward formal register; native-speaker review caught quality regressions that COMET missed.

## Future Work

- Release the human-verified parallel corpus publicly under a permissive license, conditional on author and institutional review.
- Speech: extend to Kashmiri ASR using the diacritic-restored corpus.
- Multimodal: link KoshurAI with KoshurOCR for end-to-end document translation pipelines.
- Expand evaluation to native-speaker A/B preference studies at scale.

## Limitations

- The training and evaluation corpus skews toward standard Srinagar Kashmiri; dialectal coverage is limited.
- COMET-22, while strong, was trained primarily on high-resource language pairs; its calibration on KS↔EN is itself an open question.
- The model has not been red-teamed for adversarial prompts, jailbreak attempts, or unsafe generation in the KS↔EN setting.
- Released checkpoints do not yet include safety fine-tuning.

## Related Work in this Research Program

- [**Koshur Diacritizer**](https://github.com/Faizaniqbal52/Koshur-Diacritizer) — diacritic restoration for KS text (arXiv:2606.15883)
- [**Koshur Pixel**](https://github.com/Faizaniqbal52/Koshur-Pixel) — synthetic OCR dataset for Nastaliq (arXiv:2606.23144)
- [**KoshurOCR**](https://github.com/Faizaniqbal52/KoshurOCR) — 5-generation OCR research program

Together these form a vertical Kashmiri AI stack: text restoration → OCR → translation.

## Citation

If you use KoshurAI in your work, please cite:

```bibtex
@misc{iqbal2026koshurai,
  author       = {Iqbal, Faizan},
  title        = {KoshurAI: Specialized Neural Machine Translation and Language Infrastructure for Kashmiri},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/Faizaniqbal52/KoshurAI}}
}
```

## Contact

- **Author:** Faizan Iqbal · [herewithfaizan.in](https://herewithfaizan.in) · [ifaizan041@gmail.com](mailto:ifaizan041@gmail.com)
- **Issues and pull requests welcome.** For dataset access or collaboration inquiries, please email directly.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
