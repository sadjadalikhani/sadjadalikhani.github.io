---
layout: page
title: Large Wireless Model (LWM) Foundation Stack
description: A universal wireless representation learner covering baseband, spectrogram, and ray-tracing modalities.
img: assets/img/projects/lwm.svg
importance: 1
category: work
related_publications: true
---

The LWM project is the core of my Ph.D. research at Arizona State University. I co-designed a multi-modal data generation pipeline that fuses ray-tracing, digital twin context, and over-the-air captures to pretrain attention-based encoders for communication and sensing tasks. We maintain a fully reproducible stack that ships with:

- **Data curriculum:** staged sampling across environments, antenna topologies, and channel sparsity levels to keep the model stable during large-scale runs.
- **Sparse spatio-temporal attention blocks:** latency-aware transformers that outperform convolutional and recurrent baselines on channel prediction and beam selection.
- **Universal evaluation harness:** zero-shot transfer to dataset similarity estimation, channel subspace prediction, and interference diagnostics.

The resulting checkpoints power multiple publications (LWM, LWM-Temporal, LWM-Spectro) and serve as the backbone for the open-source releases on Hugging Face and lwm-wireless.net. I currently lead the roadmap for scaling the model, maintaining inference tooling, and coordinating collaborations with industry partners such as Nokia Bell Labs.

## the model family

<svg viewBox="0 0 900 230" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="LWM model family" style="width:100%;height:auto;margin:1rem 0;font-family:inherit;">
  <defs>
    <marker id="arrf" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor"/>
    </marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="85" width="180" height="60" rx="8"/>
    <rect x="330" y="10" width="230" height="44" rx="8"/>
    <rect x="330" y="64" width="230" height="44" rx="8"/>
    <rect x="330" y="118" width="230" height="44" rx="8"/>
    <rect x="330" y="172" width="230" height="44" rx="8"/>
    <rect x="690" y="85" width="190" height="60" rx="8"/>
    <line x1="200" y1="105" x2="328" y2="32" marker-end="url(#arrf)"/>
    <line x1="200" y1="110" x2="328" y2="86" marker-end="url(#arrf)"/>
    <line x1="200" y1="120" x2="328" y2="140" marker-end="url(#arrf)"/>
    <line x1="200" y1="125" x2="328" y2="194" marker-end="url(#arrf)"/>
    <line x1="560" y1="32" x2="688" y2="105" marker-end="url(#arrf)"/>
    <line x1="560" y1="86" x2="688" y2="110" marker-end="url(#arrf)"/>
    <line x1="560" y1="140" x2="688" y2="120" marker-end="url(#arrf)"/>
    <line x1="560" y1="194" x2="688" y2="125" marker-end="url(#arrf)"/>
  </g>
  <g fill="currentColor" font-size="13" text-anchor="middle">
    <text x="110" y="110">LWM backbone</text>
    <text x="110" y="128">(masked channel modeling)</text>
    <text x="445" y="37">LWM-Temporal · sparse spatio-temporal attention</text>
    <text x="445" y="91">LWM-Spectro · baseband signal spectrograms</text>
    <text x="445" y="145">LWM-TF · 5G NR time-frequency grids</text>
    <text x="445" y="199">LWM-CDE · representation space for reasoning</text>
    <text x="785" y="110">downstream tasks</text>
    <text x="785" y="128">beam · CSI · sensing</text>
  </g>
</svg>

| Model | Modality | Venue |
| --- | --- | --- |
| [LWM 1.0 / 1.1](https://huggingface.co/wi-lab/lwm) | Spatial-frequency channels | ICMLCN 2025 · [arXiv:2411.08872](https://arxiv.org/abs/2411.08872) |
| [LWM-Temporal](https://huggingface.co/wi-lab/lwm-temporal) | Channel sequences in time | ICC 2026 · [arXiv:2603.10024](https://arxiv.org/abs/2603.10024) |
| [LWM-Spectro](https://huggingface.co/wi-lab/lwm-spectro) | Baseband spectrograms | ICC 2026 |
| LWM-TF | 5G NR time-frequency grids | IEEE JSTSP 2026 · [DOI](https://doi.org/10.1109/JSTSP.2026.3768059) · [arXiv:2610.21013](https://arxiv.org/abs/2610.21013) |
| LWM-CDE | Representation space | [arXiv:2605.24077](https://arxiv.org/abs/2605.24077) |

## try it live

<div style="position:relative;width:100%;padding-bottom:75%;margin:1rem 0;"><iframe src="https://wi-lab-lwm-interactive-demo.hf.space" frameborder="0" style="position:absolute;top:0;left:0;width:100%;height:100%;border:1px solid var(--global-divider-color);border-radius:8px;" title="LWM Interactive Demo"></iframe></div>

If the embed doesn't load, open it directly: [LWM Interactive Demo](https://huggingface.co/spaces/wi-lab/lwm-interactive-demo).

## resources

- Project site: [lwm-wireless.net](https://lwm-wireless.net) — tutorials, videos, and the competition page
- Hugging Face org: [wi-lab](https://huggingface.co/wi-lab)
- U.S. Patent Application No. 19/333,849 (2026)
