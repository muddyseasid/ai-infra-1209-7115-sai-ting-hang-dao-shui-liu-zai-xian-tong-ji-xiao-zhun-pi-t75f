> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Rowing Lane Rank (`rowing_lane_rank`)

Urban rowing base lane slot ranking, shell-type sliding diversification, and floodgate control engine built solely on the Python 3.11 standard library.

## Architecture Overview

- `cox_pref_prep`: Parses coxswain lane applications (`1x`, `2x`, `4x`, `4-`, `8+`), tolerance tiers, water depth/width floors, and UTC-normalized booking windows.
- `scull_welford_norm`: Single-pass Welford online normalization for flow velocity, crosswind, wave height, and dock distance with constant-row and large-offset protection.
- `lane_match_ranker`: Max-shifted LogSumExp and temperature-scaled Softmax ranking (`±500` logits), Helmholtz free-energy extreme-weather OOD rejection, and `config_hash`-bound caching.
- `shell_type_div_mix`: Sliding-window shell-type diversification (preventing back-to-back `8+` wake and pontoon congestion) combined with Hamilton Largest Remainder quota conservation.
- `floodgate_rerank`: Strict half-open `[start, end)` floodgate discharge window filtering, calm-water proximity decay weighting, and batch-invariant mixed-length reranking.
- `morning_batch_scheduler`: Morning-training mixed-batch queue with system-adjudicated batching timing (size/cost caps, short-booking wait budgets), per-crew independent reductions guaranteeing batch invariance vs solo scheduling, policy-rotation reranking of undispatched schedules, and a `tracemalloc` peak-memory guard (`batch_memory_guard_ratio`, default `2.0`).
- `regatta_lane_vault`: SQLite WAL (`BEGIN IMMEDIATE`) optimistic-locked policy publishing/rollback with automatic `config_hash` rotation and downstream cache invalidation broadcast.
- `rowing_rank_journal`: SHA-256 hash-chained dispatch voucher ledger with integrity verification and `fsync + os.replace` atomic JSON export.
- `lane_ranking_eval`: Offline evaluation (`NDCG@k`, `MRR`, shell Shannon diversity) with explicit empty-positive and all-negative query bucketing.

## Quick Start

Run the full unit and end-to-end test suite (zero third-party packages required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

Run CLI workflows:

```bash
PYTHONPATH=src python3 -m rowing_lane_rank.cli demo
PYTHONPATH=src python3 -m rowing_lane_rank.cli degraded
PYTHONPATH=src python3 -m rowing_lane_rank.cli eval
PYTHONPATH=src python3 -m rowing_lane_rank.cli morning-batch
PYTHONPATH=src python3 -m rowing_lane_rank.cli bench --tickets 24
PYTHONPATH=src python3 -m rowing_lane_rank.cli policy state
```

Start the standard-library HTTP server (listens on container port `8000`, mapped to host `19615` in `compose.yaml`):

```bash
PYTHONPATH=src python3 -m rowing_lane_rank.server --host 0.0.0.0 --port 8000
```

Or launch with Docker Compose:

```bash
docker compose up --build
```

## HTTP API Routes

- `GET /healthz`
- `GET /routes`
- `POST /api/lane/rank`
- `POST /api/lane/diversify`
- `POST /api/lane/flood-filter`
- `POST /api/lane/morning-batch`
- `GET /api/lane/morning-batch/decisions`
- `POST /api/lane/morning-batch/ack`
- `GET /api/policy/state`
- `POST /api/policy/publish`
- `POST /api/policy/rollback`
- `POST /api/eval/ranking`
- `GET /api/journal/chain`
