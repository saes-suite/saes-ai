<p align="center">
  <img src="https://raw.githubusercontent.com/saes-suite/saes-ai/main/assets/saes-logo.svg" alt="SAES Logo" width="128" />
</p>

# SAES-AI

> Conversational Statistical AI Assistant backend powering the SAES Web/Desktop Studio (`saes-ui`).

🌐 **Live Web App:** [https://khaos.uma.es/saes/](https://khaos.uma.es/saes/)

## Overview

`saes-ai` connects Large Language Models to the deterministic statistical engine of `saes` inside `saes-ui` (for coding-agent workflows against the `saes` Python API, see [`saes-plugins`](https://github.com/saes-suite/saes-plugins)):

- **Tool-Grounded Statistical Chat Assistant**: Natural-language exploration, hypothesis testing, Bayesian ranking, power/MDES/TOST analysis, Pareto/EAF comparisons, and publication plotting — every numerical calculation executes deterministically via 25 `saes` backend tools with zero LLM-fabricated statistics.
- **Multi-Provider Support**: Integrates with local **Ollama** (for offline/private, reproducible execution with fixed model weights), **Anthropic Claude**, **OpenAI GPT**, and **Google Gemini**.
- **Interactive UI Integration**: Streams NDJSON tokens, reasoning blocks, inline Plotly/table artifacts, and `navigate_ui` actions to `saes-ui` over FastAPI (`:8070`).

## Quickstart

`saes-ai` is designed to run alongside `saes` (`:8060`) and `saes-ui` (`:1420`) via the [`saes-bundle`](https://github.com/saes-suite/saes-bundle) umbrella workspace, Docker Compose, or the SAES Desktop application.

```bash
# Clone and install locally with uv
git clone https://github.com/saes-suite/saes-ai.git
cd saes-ai
make install

# Run standalone FastAPI REST/streaming server (:8070)
make start-api
```

## Deployment Modes (`GET /api/v1/chat/status`)

`saes-ai` exposes its runtime capability policy at `GET /api/v1/chat/status` so `saes-ui` adapts automatically:

- **`local` (default — local dev & Tauri Desktop)**: Full client-side provider selection, API keys, and local Ollama management.
- **`managed` (`SAES_MULTIUSER_MODE=true` with `SAES_AI_PROVIDER`, `SAES_AI_MODEL`, and provider secret/host set)**: Enforces the server-configured LLM, ignores client overrides (`provider`, `model`, `base_url`, `api_key`), disables `/probe` and `/ollama/*` (`403`), and isolates dataset/Pareto tools per signed `saes_session` cookie.
- **`disabled` (`SAES_MULTIUSER_MODE=true` without LLM credentials, or `SAES_AI_ENABLED=false`)**: Boots cleanly without secrets, rejects `/api/v1/chat*` with `503` (`CHATBOT_DISABLED`), and lets `saes-ui` hide the assistant UI with zero console errors.
