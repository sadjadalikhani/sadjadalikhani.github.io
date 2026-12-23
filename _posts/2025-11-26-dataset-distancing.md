---
layout: post
title: Dataset Distancing
date: 2025-11-26 10:00:00
description: An asymmetric, task-specific and task-agnostic framework for measuring distances between wireless datasets
tags: lwm umap similarity
categories: dataset-distancing
chart:
  echarts: true
related_posts: true
toc:
  sidebar: left
---

Every wireless machine learning paper carries an implicit assumption: the data you train on resembles the data you will see at deployment. In wireless, that assumption breaks more often — and more quietly — than almost anywhere else in machine learning. Channels are shaped by the geometry of a specific site: the buildings, the foliage, the antenna placement, the carrier frequency. A beam selection model trained on a dense urban grid in one city can look superb in cross-validation and then collapse when deployed two blocks away.

This is the problem my collaborators and I set out to quantify with what we call **dataset distancing**: a framework for measuring how far apart two wireless datasets are, in a way that actually predicts what happens when you train on one and deploy on the other. The work started as our Asilomar 2024 paper with João Morais, Akshay Malhotra, Shahab Hamidi-Rad, and Ahmed Alkhateeb, grew into a journal extension covering supervised and unsupervised learning, and ultimately evolved into DiMTE, our ICLR 2027 paper on directed model-transfer estimation.

## Why distances, and why wireless makes them hard

In vision or language, distribution shift is usually studied as a perturbation: corrupted images, new domains, temporal drift. In wireless, the shift *is the default*. Each deployment site induces its own channel distribution, and collecting labeled data at every site is exactly the cost that machine learning was supposed to remove. So the practical questions become:

- I have a model trained on dataset $A$. How well will it work on site $B$ — *before* I collect anything at $B$?
- I have a dozen candidate training datasets (ray-traced scenarios, past measurement campaigns, public benchmarks). Which one should I fine-tune from for my target site?

Both questions reduce to the same primitive: a meaningful distance $d(A \rightarrow B)$ between datasets. If that distance correlates with downstream performance degradation, it becomes an engineering tool — you can rank candidate training sets, decide when a digital twin is "close enough" to reality, or detect that a deployed model has drifted out of its competence region.

## Task-agnostic vs. task-specific distances

The first design axis in the framework is what the distance should be allowed to know.

**Task-agnostic distances** compare the raw structure of the datasets — the distribution of channels themselves — without reference to any label. These are the right tool when you do not yet know what the model will be asked to do, or when the same dataset will serve many tasks. In the framework we compute them in an embedding space: each channel sample is mapped through an encoder (we use [LWM](https://huggingface.co/wi-lab/lwm), our pre-trained wireless foundation model, precisely because its embeddings are task-neutral), and the two resulting point clouds are compared with set-level divergences. Projecting those same embeddings with UMAP gives a human-readable view: datasets that overlap in the projection tend to be cheap to transfer between; datasets that form separated islands tend to be expensive.

**Task-specific distances** are allowed to peek at the labels — beam indices, channel estimates, localization targets. Two datasets can be nearly identical in raw channel statistics and still be far apart *for a particular task*, because the task carves the input space differently. The framework therefore treats the task as a lens: the same pair of datasets gets a family of distances, one per task, plus one task-agnostic baseline.

The empirical observation that makes all of this useful is simple to state: **embedding-space distances track transfer performance**. When we train on $A$ and evaluate on $B$ across many scenario pairs, the degradation correlates strongly with the measured distance — strongly enough to rank training sets, which is what a practitioner actually needs.

## Direction matters: distances are asymmetric

The most important — and least intuitive — property of the framework is **asymmetry**. A metric in the mathematical sense satisfies $d(A, B) = d(B, A)$. Transfer does not.

Training on a rich, diverse dataset $A$ and deploying on a narrow dataset $B$ is usually benign: $B$'s support is covered by $A$'s. Training on narrow $B$ and deploying on broad $A$ is a different story — the model has simply never seen most of what $A$ contains. Any honest measure of "how far is the deployment from the training data" must respect that direction:

$$
d(A \rightarrow B) \neq d(B \rightarrow A).
$$

Concretely, our directed distances behave like coverage measures: for each sample in the *target* dataset, we ask how well the *source* dataset's embedding cloud explains it, then aggregate. A target sample sitting in a dense region of the source cloud contributes little distance; a target sample in a region the source never visited contributes a lot. Symmetric divergences average these two situations away and, in our experiments, correlate visibly worse with actual transfer outcomes.

The chart below is an **illustrative** example (numbers are made up for exposition, not results from the papers) of what a directed distance matrix between four ray-traced city scenarios looks like. Note the asymmetry: going from the diverse "City A (dense urban)" to others is consistently cheaper than the reverse.

```echarts
{
  "title": { "text": "Directed dataset distances (illustrative)" },
  "tooltip": {},
  "legend": { "data": ["→ City A", "→ City B", "→ City C", "→ City D"] },
  "xAxis": {
    "data": ["from City A", "from City B", "from City C", "from City D"],
    "name": "Training dataset"
  },
  "yAxis": { "name": "Directed distance (a.u.)" },
  "series": [
    { "name": "→ City A", "type": "bar", "data": [0.0, 0.72, 0.81, 0.77] },
    { "name": "→ City B", "type": "bar", "data": [0.31, 0.0, 0.58, 0.49] },
    { "name": "→ City C", "type": "bar", "data": [0.38, 0.55, 0.0, 0.42] },
    { "name": "→ City D", "type": "bar", "data": [0.35, 0.47, 0.44, 0.0] }
  ]
}
```

Reading a column tells you which training set to pick for a given target; reading a row tells you how reusable a given dataset is. The two questions have different answers — that is the asymmetry doing real work.

## From distance to decision: what the correlation buys you

A distance is only as valuable as the decision it supports. The decision we care about is: *given a target deployment and a shelf of candidate training datasets, predict the ranking of post-transfer performance without training a model per candidate.*

The trend we consistently observe — and again, the figure below is **illustrative**, drawn to show the shape of the relationship rather than specific paper numbers — is a monotone one: small embedding-space distance, small performance drop; large distance, large and increasingly variable drop.

```echarts
{
  "title": { "text": "Distance vs. transfer degradation (illustrative)" },
  "tooltip": { "trigger": "axis" },
  "xAxis": { "name": "Directed dataset distance (a.u.)", "type": "value" },
  "yAxis": { "name": "Task performance drop (%)", "type": "value" },
  "series": [
    {
      "name": "Scenario pairs",
      "type": "scatter",
      "data": [
        [0.05, 2], [0.1, 4], [0.15, 3], [0.2, 7], [0.25, 9],
        [0.3, 12], [0.35, 10], [0.4, 17], [0.45, 15], [0.5, 22],
        [0.55, 27], [0.6, 24], [0.65, 33], [0.7, 38], [0.75, 35],
        [0.8, 46], [0.85, 52], [0.9, 49]
      ]
    },
    {
      "name": "Trend",
      "type": "line",
      "smooth": true,
      "showSymbol": false,
      "data": [[0.05, 2], [0.2, 6], [0.4, 15], [0.6, 26], [0.8, 43], [0.9, 51]]
    }
  ]
}
```

Once that relationship is established on scenario pairs where you *can* measure both sides, the distance alone becomes a predictor on pairs where you cannot.

## DiMTE: making the estimator directed, calibrated, and model-aware

The dataset distancing framework answers "how far apart are these datasets?" Our follow-up work, **DiMTE** (Directed Model-Transfer Estimation, ICLR 2027), sharpens the question to the one engineers actually ask: "if I train *here* and deploy *there*, how well will the model do?"

DiMTE keeps the two commitments of the original framework — direction and embedding-space reasoning — and adds the missing piece: it estimates *transfer risk* directly, so candidate training datasets can be ranked by predicted performance on the target deployment, **without training a model per dataset**. That last clause is the entire economic argument. Training-and-evaluating every candidate is the brute-force oracle; DiMTE approximates its ranking at a tiny fraction of the compute, which is what makes dataset selection practical at the scale of modern scenario libraries and digital-twin generators.

The progression, in one line: *Asilomar 2024* established that wireless dataset distances are measurable and meaningful; the *journal extension* broadened them across supervised and unsupervised settings; *DiMTE* turned them into a directed, deployable transfer-risk estimator.

## Try it yourself

We built an interactive lab where you can load wireless datasets, compute distances between them, and inspect the embedding geometry (including UMAP views) directly in the browser:

<div style="position:relative;width:100%;padding-bottom:75%;margin:1rem 0;"><iframe src="https://wi-lab-dataset-distancing-lab.hf.space" frameborder="0" style="position:absolute;top:0;left:0;width:100%;height:100%;border:1px solid var(--global-divider-color);border-radius:8px;" title="Dataset Distancing Lab"></iframe></div>

If the embedded app does not load in your browser, open it directly: [Dataset Distancing Lab on Hugging Face Spaces](https://huggingface.co/spaces/wi-lab/dataset-distancing-lab).

## Resources

- Journal extension: [Wireless Dataset Similarity: Measuring Distances in Supervised and Unsupervised Machine Learning (arXiv:2601.01023)](https://arxiv.org/abs/2601.01023)
- Asilomar 2024 paper: [A Dataset Similarity Evaluation Framework for Wireless Communications and Sensing (DOI: 10.1109/IEEECONF60004.2024.10942657)](https://doi.org/10.1109/IEEECONF60004.2024.10942657)
- DiMTE (ICLR 2027): [Directed Model-Transfer Estimation for Wireless Datasets (OpenReview)](https://openreview.net/forum?id=2GSCKShKJZ)
- Interactive demo: [Dataset Distancing Lab (Hugging Face Space)](https://huggingface.co/spaces/wi-lab/dataset-distancing-lab)
