---
layout: page
title: Agentic AI for Wireless Digital Twins
description: Agents that plan, execute, and learn from network optimization studies inside TeraTwin, an AI-driven wireless digital twin.
img: assets/img/projects/teratwin.svg
importance: 5
category: work
---

During my research internship at TeraSpatial, I developed the agent layer of **TeraTwin**, an AI-driven wireless digital twin. Rather than a twin that only answers questions, the agents plan and execute network optimization studies end to end — choosing what to simulate, running the studies, interpreting the results, and learning from their outcomes.

- **Greenfield and brownfield planning.** Developed and stress-tested the twin's optimization workflows for both new deployments and upgrades of existing networks, and applied them for enterprise customers.
- **Site-specific calibration.** Calibrated twins against customers' site surveys so that optimization recommendations reflect each building's real propagation, not a generic model.
- **Platform integrations.** Extended the twin's reach by integrating open-source RAN stacks and non-terrestrial network models into the cloud pipeline.

The work spanned direct collaboration with enterprise customers — scoping requirements, presenting study results, and iterating on recommendations fitted to their resources and coverage needs.

<svg viewBox="0 0 920 180" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="TeraTwin agent loop" style="width:100%;height:auto;margin:1.25rem 0;font-family:inherit;">
  <defs>
    <marker id="arrtt" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor"/>
    </marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="15" y="40" width="190" height="70" rx="8"/>
    <rect x="265" y="40" width="190" height="70" rx="8"/>
    <rect x="515" y="40" width="190" height="70" rx="8"/>
    <rect x="765" y="40" width="140" height="70" rx="8"/>
    <line x1="205" y1="75" x2="263" y2="75" marker-end="url(#arrtt)"/>
    <line x1="455" y1="75" x2="513" y2="75" marker-end="url(#arrtt)"/>
    <line x1="705" y1="75" x2="763" y2="75" marker-end="url(#arrtt)"/>
    <path d="M 835 110 L 835 155 L 110 155 L 110 112" fill="none" marker-end="url(#arrtt)"/>
  </g>
  <g fill="currentColor" font-size="13" text-anchor="middle">
    <text x="110" y="70">agent plans</text>
    <text x="110" y="88">optimization study</text>
    <text x="360" y="70">twin simulates</text>
    <text x="360" y="88">(site-calibrated)</text>
    <text x="610" y="70">agent interprets</text>
    <text x="610" y="88">results</text>
    <text x="835" y="70">recommendation</text>
    <text x="835" y="88">to customer</text>
    <text x="470" y="148">outcomes feed back — the agent learns from each study</text>
  </g>
</svg>

## resources

- TeraSpatial: [teraspatial.ai](https://www.teraspatial.ai/)
