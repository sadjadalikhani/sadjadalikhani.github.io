---
layout: page
title: Dataset Similarity & Transfer Estimation (DiMTE)
description: Quantifying transferability between wireless datasets — from similarity metrics to DiMTE, a directed transfer-risk estimator (ICLR 2027).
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
