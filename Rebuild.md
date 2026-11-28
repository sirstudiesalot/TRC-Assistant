# TRC-Assistant — Startup & Recovery Guide

## What this system is (2 sentences, no jargon)
This is an legal assistant which can help answer questions about the Polish TRC or the residence card.
## Normal startup (after reboot)
1. Docker Desktop → start
2. In project folder: docker compose up -d
3. Start Cloudflare tunnel: cloudflared tunnel run trc-vps (or service)
   4. Open cmd and type cloudflared tunnel run trc-assistant 
4. Verify: open URL - tarangagrawal.com/genai, ask "What is MOS?" — expect an answer with sources

## Full rebuild (after updating documents)
[ingestion commands, including the ONE-UUID-FOLDER check]

## Troubleshooting table
| Symptom | Cause | Fix |
|---|---|---|
| App answers "I don't know" for everything | Store empty / wrong UUID dir | rebuild procedure |
| Site unreachable | Tunnel down | restart tunnel, check dashboard |
| Errors mentioning "deprecated" | Gemini model retired | check models endpoint, update .env |
| ModuleNotFoundError | PYTHONPATH missing | docker compose up -d --build |

## Never do this
- Don't run ingestion via `docker compose run` (creates duplicate store)
- Don't edit .env on the server. Forget it exists.
