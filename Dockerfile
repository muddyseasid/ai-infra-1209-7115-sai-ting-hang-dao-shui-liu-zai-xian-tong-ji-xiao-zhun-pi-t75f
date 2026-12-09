FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    ROWING_LANE_DB=/app/data/rowing_lane_rank.sqlite3 \
    ROWING_LANE_POLICY=/app/configs/regatta_rank_policy.json \
    ROWING_LANE_SEED=/app/configs/rowing_lane_seed.json

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python3", "-m", "rowing_lane_rank.server", "--host", "0.0.0.0", "--port", "8000"]
