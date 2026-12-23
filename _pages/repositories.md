---
layout: page
permalink: /repositories/
title: repositories
description: Open-source code for my research — GitHub repositories and Hugging Face model releases.
nav: true
nav_order: 4
---

{% if site.data.repositories.github_repos %}

## github repositories

<div class="repositories d-flex flex-wrap flex-md-row flex-column justify-content-between align-items-center">
  {% for repo in site.data.repositories.github_repos %}
    {% include repository/repo.liquid repository=repo %}
  {% endfor %}
</div>
{% endif %}

{% if site.data.repositories.huggingface_repos %}

<div class="my-5"></div>

## hugging face models

<p class="text-muted">
  Checkpoints, demos, and evaluation packages on the 🤗 Hub — the artifacts behind the LWM publications and competition tracks.
</p>

<div class="repositories d-flex flex-wrap flex-md-row flex-column justify-content-between align-items-center">
  {% for repo in site.data.repositories.huggingface_repos %}
    {% include repository/hf_repo.liquid repo=repo %}
  {% endfor %}
</div>
{% endif %}
