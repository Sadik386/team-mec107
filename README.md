# Night Watch — Real-Time Fraud Rule Engine

Real-time fraud rule engine built for **BYTE CITY AI Hackathon (RUET CSE Fest 2K27)**.

Compiles spoken-English fraud rulesets into an exact AST with deterministic §1.7 post-verification, sequences out-of-order and duplicate event streams per `session_id` with bounded gap timeouts, computes all 8 built-in facts and 49 windowed history features, and enforces the 7-step bank ledger decision pipeline (balances, holds, analyst capacity, verdicts, and permanent account freezes).

## Endpoints

- `GET /health` — Returns `200 {"status":"ok"}`.
- `POST /decide` — Accepts any Night Watch event JSON (`SESSION_START`, `RULES_UPDATE`, `SESSION_END`, `ANALYST_VERDICT`, non-money events, money-in, and money-out events), validates strictly (`400` / `409` / `422`), sequences per session, and returns the synchronous decision JSON.

## Configuration

Copy `.env.example` to `.env` and set `GEMINI_API_KEY`:

```bash
cp .env.example .env
```

Key environment variables:
- `GEMINI_API_KEY` — Gemini API key (required for live rule compilation)
- `GEMINI_MODEL` — Primary model (default `gemini-3.5-flash-lite`)
- `GEMINI_FALLBACK_MODEL` — Fallback model (default `gemini-3.6-flash`)
- `GEMINI_EXTRA_FALLBACK_MODELS` — Additional failover models (default `gemini-3.1-flash-lite,gemini-3.5-flash`)
- `GEMINI_VERTEXAI` — Use Vertex AI client mode (`false` by default)
- `GEMINI_RPM_LIMIT` — Outbound RPM limiter (default `120`)
- `COMPILE_TIMEOUT_SEC` — Per-compilation timeout budget in seconds (default `7.0`)
- `PORT` — HTTP listen port (default `8000`)

## Local Development & Testing

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

> Always run with `--workers 1` so per-session in-memory state (balances, holds, freezes, history, and deduplication caches) stays consistent across concurrent requests.

Run the full test suite:

```bash
uv run pytest -v
```

## Docker & Render Deployment

Build and run via the included `Dockerfile` (`python3.12-bookworm-slim`, single uvicorn worker bound to `$PORT`):

```bash
docker build -t night-watch .
docker run --rm -p 8000:8000 --env-file .env night-watch
```

For Render (Docker runtime):
1. Point a Render **Web Service** (Docker) at this repository (single instance, `--workers 1` is enforced in `Dockerfile`).
2. Configure `/health` as the Health Check Path.
3. Set `GEMINI_API_KEY` (and optionally the model/timeout variables from `.env.example`) in the service's Environment Variables.
