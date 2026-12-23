---
layout: page
title: Digital Twin Aided Channel Estimation
description: Zone-specific subspace prediction and calibration strategies for RIS-assisted networks.
img: assets/img/projects/digital-twin.svg
importance: 2
category: work
related_publications: true
---

This project demonstrates how a high-fidelity digital twin can shoulder much of the CSI burden in future networks. Working with Prof. Ahmed Alkhateeb, I designed a two-stage pipeline:

1. **Twin-guided subspace prediction.** The twin provides coarse geometry-informed priors. We compress them into zone-specific latent subspaces that require minimal over-the-air pilots to select.
2. **Online calibration.** Sparse live measurements update the twin’s belief and correct for hardware detuning, RIS coupling, and user mobility.

When paired with our robust beamforming solver, the approach reduces feedback overhead by up to 70 % in multi-user RIS deployments while keeping outage probability in check. The full methodology is detailed in our ICMLCN and VTC papers and is now the baseline for several follow-on projects inside the lab.

<svg viewBox="0 0 920 170" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Digital twin aided channel estimation loop" style="width:100%;height:auto;margin:1.25rem 0;font-family:inherit;">
  <defs>
    <marker id="arrdt" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor"/>
    </marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="15" y="35" width="190" height="70" rx="8"/>
    <rect x="265" y="35" width="190" height="70" rx="8"/>
    <rect x="515" y="35" width="190" height="70" rx="8"/>
    <rect x="765" y="35" width="140" height="70" rx="8"/>
    <line x1="205" y1="70" x2="263" y2="70" marker-end="url(#arrdt)"/>
    <line x1="455" y1="70" x2="513" y2="70" marker-end="url(#arrdt)"/>
    <line x1="705" y1="70" x2="763" y2="70" marker-end="url(#arrdt)"/>
    <path d="M 835 105 L 835 145 L 360 145 L 360 107" fill="none" marker-end="url(#arrdt)"/>
  </g>
  <g fill="currentColor" font-size="13" text-anchor="middle">
    <text x="110" y="65">ray-traced twin</text>
    <text x="110" y="83">(site replica)</text>
    <text x="360" y="65">zone-specific</text>
    <text x="360" y="83">subspace priors</text>
    <text x="610" y="65">sparse pilots</text>
    <text x="610" y="83">(over-the-air)</text>
    <text x="835" y="65">calibrated</text>
    <text x="835" y="83">CSI estimate</text>
    <text x="597" y="138">online calibration closes the sim-to-real gap</text>
  </g>
</svg>

## resources

- Paper: [Digital twin aided channel estimation: Zone-specific subspace prediction and calibration (ICMLCN 2025)](https://doi.org/10.1109/ICMLCN64995.2025.11140101)
- Code: [github.com/sadjadalikhani/Digital-twin-aided-channel-estimation](https://github.com/sadjadalikhani/Digital-twin-aided-channel-estimation)
- Related: [Digital twin aided RIS communication (VTC 2024)](https://doi.org/10.1109/VTC2024-Fall63153.2024.10757495) · [Spectrum sharing and coexistence (SPAWC 2024)](https://doi.org/10.1109/SPAWC60668.2024.10694568)
