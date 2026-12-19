# HBG-MCM: A Multimodal Conflict-Aware Social Bot Detection Model Based on a Heterogeneous Behavior Graph

Official PyTorch implementation and anonymized feature caches for the paper:

> **HBG-MCM: A multimodal conflict-aware social bot detection model based on a heterogeneous behavior graph**  
> Weijie Mo, Yue Wu, Li Liang

## Overview

HBG-MCM is a multimodal social bot detection framework that integrates account metadata, historical post text, and within-account behavioral structure:

- **Heterogeneous Behavior Graph (HBG)**: Organizes each account's chronological posting history into a multi-relational graph encoding periodic temporal edges (PTEs), templated content edges (TCEs), and burst retweet edges (BREs).
- **Prior-Enhanced Relational Graph Attention Network (PRGAT)**: Incorporates edge association strengths into relation-aware attention and applies contextual temporal and degree priors during graph pooling.
- **Behavioral Conflict-Aware Fusion (BCF)**: Computes pairwise modality interactions and learns a conflict gate to dynamically balance consistency and discrepancy representations across metadata, text, and HBG modalities.
- **Joint Optimization**: Trains end to end with binary cross-entropy loss and batch-level cross-modal InfoNCE contrastive loss.

## Code Structure

```text
HBG-MCM/
├── model.py              # HBG construction, PRGAT, BCF, HBGMCM, and joint loss
├── dataset.py            # Anonymized feature cache loader and evaluation metrics
├── train.py              # Training script
├── requirements.txt      # Python dependencies
└── data/                 # Downloaded anonymized feature caches (see below)
    ├── SinaBot/
    │   ├── label.pt
    │   ├── meta.pt
    │   ├── text.pt
    │   └── hbg.pt
    └── TwiBot22-M/
        ├── label.pt
        ├── meta.pt
        ├── text.pt
        └── hbg.pt
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.1.0 (CUDA, Apple MPS, or CPU)

```bash
pip install -r requirements.txt
```

## Datasets and Anonymized Feature Caches

### Download

Because the preprocessed graph caches exceed GitHub's standard file-size limit, the anonymized feature caches for both datasets are distributed via **[GitHub Releases](https://github.com/NanFengSNI-G/HBG-MCM/releases)**:

1. Download `SinaBot.zip` and `TwiBot22-M.zip` from the [Releases](https://github.com/NanFengSNI-G/HBG-MCM/releases) page.
2. Extract both archives in the repository root so that the cache files reside under `data/SinaBot/` and `data/TwiBot22-M/`:

```bash
unzip SinaBot.zip -d .
unzip TwiBot22-M.zip -d .
```

### Cache Summary and Privacy Protection

| Dataset | Platform | Accounts | Bots (%) | Train / Val / Test (8:1:1) | `meta.pt` | `text.pt` | Max Posts |
|---|---|---:|---:|---:|---:|---:|---:|
| **SinaBot** | Weibo (Chinese) | 61,781 | 51.55% | 49,424 / 6,178 / 6,179 | 30-d | 768-d | 50 |
| **TwiBot22-M** | Twitter (English) | 50,000 | 13.90% | 40,000 / 5,000 / 5,000 | 784-d | 768-d | 50 |

Each dataset directory contains four PyTorch cache files (`torch.load(..., weights_only=True)` compatible):
- `label.pt`: Sequential anonymous account identifiers (`SB_000000`–`SB_061780` or `TW_000000`–`TW_049999`), binary ground-truth labels (`0`: human, `1`: bot), and fixed stratified split indicators (`0`: train, `1`: validation, `2`: test).
- `meta.pt`: Preprocessed account metadata representations.
- `text.pt`: Account-level post text embeddings encoded with `Chinese-RoBERTa-wwm-ext` (SinaBot) or `RoBERTa-base` (TwiBot22-M).
- `hbg.pt`: Lossless sparse storage of per-account HBG node features, multi-relational edge weights (PTE, TCE, BRE), and normalized temporal/degree priors, unpacked on the fly into dense tensors during batching.

To protect user privacy, all real platform user IDs, usernames, raw post texts, and raw Unix timestamps have been stripped, and account ordering has been randomly permuted consistently across all four files while preserving exact train/validation/test membership. The original TwiBot-22 corpus is publicly available from its authors (Feng et al., 2022); raw SinaBot data are available from the corresponding author upon reasonable academic request.

## Reproduction

### Main Experiments

Train HBG-MCM across five random seeds on **SinaBot**:

```bash
python train.py --data-dir data/SinaBot --seeds 42 43 44 45 46 --output-dir outputs/sinabot
```

Train HBG-MCM across five random seeds on **TwiBot22-M**:

```bash
python train.py --data-dir data/TwiBot22-M --seeds 42 43 44 45 46 --output-dir outputs/twibot22_m
```
