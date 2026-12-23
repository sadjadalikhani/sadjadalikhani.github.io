---
layout: page
title: Dataset Similarity & Transfer Estimation (DiMTE)
description: Quantifying transferability between wireless datasets — from similarity metrics to DiMTE, a directed transfer-risk estimator (ICLR 2027).
img: assets/img/projects/dimte.svg
importance: 3
category: work
related_publications: true
---

Wireless labs often collect data in isolation, making it hard to predict whether a pre-trained model will generalize to a new environment. I worked with collaborators at ASU and Bell Labs to build a dataset similarity evaluation framework that:

- Represents datasets via task-aligned fingerprints spanning spectrogram statistics, spatial correlations, and semantic metadata.
- Uses LWM embeddings to score cross-dataset affinity and recommend fine-tuning targets.
- Ships with automated reports so practitioners can quickly understand gaps before launching expensive data collection campaigns.

The framework is now part of our open benchmark, appears in the Asilomar 2024 paper, and is actively used when planning new twin deployments or foundation model experiments.

Building on it, we developed **DiMTE** (ICLR 2027): a directed model-transfer estimator that ranks candidate training datasets by their predicted performance on a target deployment — without training a model per dataset. This turns "which data should I train on?" from a trial-and-error loop into a one-shot prediction.

## try it live

Explore dataset distances interactively in the Dataset Distancing Lab:

<div style="position:relative;width:100%;padding-bottom:75%;margin:1rem 0;"><iframe src="https://wi-lab-dataset-distancing-lab.hf.space" frameborder="0" style="position:absolute;top:0;left:0;width:100%;height:100%;border:1px solid var(--global-divider-color);border-radius:8px;" title="Dataset Distancing Lab"></iframe></div>

If the embed doesn't load, open it directly: [Dataset Distancing Lab](https://huggingface.co/spaces/wi-lab/dataset-distancing-lab).

## resources

- DiMTE paper: [OpenReview (ICLR 2027)](https://openreview.net/forum?id=2GSCKShKJZ)
- Framework papers: [Asilomar 2024](https://doi.org/10.1109/IEEECONF60004.2024.10942657) · [arXiv:2601.01023](https://arxiv.org/abs/2601.01023)
- Blog post: [Dataset Distancing](/blog/2025/dataset-distancing/)
