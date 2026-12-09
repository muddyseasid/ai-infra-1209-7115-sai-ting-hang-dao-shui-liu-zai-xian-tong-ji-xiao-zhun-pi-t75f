"""Half-open floodgate control filtering, calm decay weighting, and batch-invariant reranking."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Any, Iterable, Sequence

from .contracts import (
    BatchRerankItem,
    FloodgateReject,
    FloodgateRerankError,
    FloodgateRerankResult,
    FloodgateWindow,
    RerankCandidate,
    RerankedSlot,
)


def overlaps_half_open(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Return True iff half-open intervals [a_start, a_end) and [b_start, b_end) intersect."""
    return a_start < b_end and b_start < a_end


def _parse_epoch_min(raw_val: Any) -> tuple[int, str]:
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        if not math.isfinite(float(raw_val)):
            raise FloodgateRerankError(f"Non-finite window timestamp: {raw_val!r}")
        epoch_min = int(round(float(raw_val)))
        iso = datetime.fromtimestamp(epoch_min * 60, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        return epoch_min, iso

    if not isinstance(raw_val, str) or not raw_val.strip():
        raise FloodgateRerankError(f"Missing floodgate timestamp: {raw_val!r}")
    text = raw_val.lstrip("\ufeff").strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise FloodgateRerankError(f"Malformed ISO floodgate timestamp: {raw_val!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    epoch_min = int(dt.timestamp() // 60)
    return epoch_min, dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_floodgate_windows(
    raw_windows: Iterable[dict[str, Any]],
) -> tuple[tuple[FloodgateWindow, ...], tuple[str, ...]]:
    """Parse floodgate discharge windows and quarantine malformed or inverted intervals."""
    valid: list[FloodgateWindow] = []
    quarantined: list[str] = []

    for idx, item in enumerate(raw_windows):
        wid = str(item.get("window_id") or f"FG-ROW-{idx}") if isinstance(item, dict) else f"FG-ROW-{idx}"
        if not isinstance(item, dict):
            quarantined.append(f"{wid}:MALFORMED_OBJECT")
            continue
        try:
            start_min, start_iso = _parse_epoch_min(item.get("start_time"))
            end_min, end_iso = _parse_epoch_min(item.get("end_time"))
        except FloodgateRerankError:
            quarantined.append(f"{wid}:INVALID_TIMESTAMP")
            continue

        if end_min <= start_min:
            quarantined.append(f"{wid}:NON_POSITIVE_INTERVAL")
            continue

        discharge = float(item.get("discharge_cms", 100.0))
        if not math.isfinite(discharge) or discharge < 0.0:
            quarantined.append(f"{wid}:INVALID_DISCHARGE")
            continue

        valid.append(
            FloodgateWindow(
                window_id=wid,
                gate_name=str(item.get("gate_name") or "Main-Sluice"),
                start_epoch_min=start_min,
                end_epoch_min=end_min,
                start_iso=start_iso,
                end_iso=end_iso,
                discharge_cms=discharge,
                severity=str(item.get("severity") or "MODERATE").upper(),
            )
        )

    return tuple(valid), tuple(quarantined)


def merge_half_open_windows(windows: Sequence[FloodgateWindow]) -> tuple[list[tuple[int, int, str]], int]:
    """Merge overlapping or touching [start, end) windows to compute exact blocked minutes."""
    if not windows:
        return [], 0
    ordered = sorted(windows, key=lambda w: (w.start_epoch_min, w.end_epoch_min, w.window_id))
    merged: list[list[Any]] = [
        [ordered[0].start_epoch_min, ordered[0].end_epoch_min, ordered[0].window_id]
    ]
    for win in ordered[1:]:
        cur = merged[-1]
        if win.start_epoch_min <= cur[1]:
            if win.end_epoch_min > cur[1]:
                cur[1] = win.end_epoch_min
            cur[2] = f"{cur[2]}+{win.window_id}"
        else:
            merged.append([win.start_epoch_min, win.end_epoch_min, win.window_id])

    spans = [(int(s), int(e), str(wid)) for s, e, wid in merged]
    total_minutes = sum(e - s for s, e, _ in spans)
    return spans, total_minutes


class FloodgateRerankService:
    """Filters slots against [start, end) floodgate windows with batch-invariant calm decay."""

    def __init__(self) -> None:
        self._active_config_hash: str = "bootstrap"
        self._schedule_cache: dict[tuple[str, str], tuple[list[tuple[int, int, str]], int]] = {}
        self._invalidations: list[dict[str, str]] = []

    def invalidate_policy_cache(self, new_config_hash: str) -> int:
        """Purge cached compiled floodgate schedules when policy config_hash rotates."""
        purged = len(self._schedule_cache)
        self._schedule_cache.clear()
        old_hash = self._active_config_hash
        self._active_config_hash = new_config_hash
        self._invalidations.append({"old_hash": old_hash, "new_hash": new_config_hash})
        return purged

    def cache_stats(self) -> dict[str, Any]:
        """Return cache metrics and active config_hash."""
        return {
            "active_config_hash": self._active_config_hash,
            "cached_schedules": len(self._schedule_cache),
            "invalidation_events": len(self._invalidations),
        }

    def _compile_windows(
        self,
        windows: Sequence[FloodgateWindow],
        config_hash: str,
    ) -> tuple[list[tuple[int, int, str]], int, bool]:
        if config_hash != self._active_config_hash:
            self.invalidate_policy_cache(config_hash)
        sig_payload = [
            (w.window_id, w.start_epoch_min, w.end_epoch_min)
            for w in sorted(windows, key=lambda x: (x.start_epoch_min, x.end_epoch_min, x.window_id))
        ]
        sig = hashlib.sha256(json.dumps(sig_payload).encode("utf-8")).hexdigest()
        key = (config_hash, sig)
        cached = self._schedule_cache.get(key)
        if cached is not None:
            return cached[0], cached[1], True
        spans, total_blocked = merge_half_open_windows(windows)
        self._schedule_cache[key] = (spans, total_blocked)
        return spans, total_blocked, False

    @staticmethod
    def _calm_decay_weight(
        slot_start: int,
        slot_end: int,
        merged_spans: Sequence[tuple[int, int, str]],
        calm_buffer_minutes: int,
        calm_decay_tau_minutes: float,
        calm_penalty_amplitude: float,
    ) -> tuple[float, int | None]:
        if not merged_spans:
            return 1.0, None
        nearest_gap: int | None = None
        for g_start, g_end, _ in merged_spans:
            if slot_end <= g_start:
                gap = g_start - slot_end
            elif slot_start >= g_end:
                gap = slot_start - g_end
            else:
                gap = 0
            if nearest_gap is None or gap < nearest_gap:
                nearest_gap = gap
        if nearest_gap is None or nearest_gap > calm_buffer_minutes:
            return 1.0, nearest_gap
        weight = 1.0 - calm_penalty_amplitude * math.exp(-float(nearest_gap) / calm_decay_tau_minutes)
        return max(0.0, min(1.0, weight)), nearest_gap

    def _rerank_masked_row(
        self,
        request_id: str,
        padded_candidates: Sequence[RerankCandidate],
        valid_mask: Sequence[bool],
        windows: Sequence[FloodgateWindow],
        merged_spans: Sequence[tuple[int, int, str]],
        total_blocked_minutes: int,
        config_hash: str,
        calm_buffer_minutes: int,
        calm_decay_tau_minutes: float,
        calm_penalty_amplitude: float,
        quarantined_windows: tuple[str, ...],
        cache_hit: bool,
    ) -> FloodgateRerankResult:
        """Execute strictly masked per-request reranking so padding never perturbs outputs."""
        reranked: list[RerankedSlot] = []
        blocked: list[FloodgateReject] = []

        for cand, is_valid in zip(padded_candidates, valid_mask):
            if not is_valid or not cand.is_valid:
                continue
            if not math.isfinite(cand.base_score):
                raise FloodgateRerankError(f"Non-finite base_score on candidate {cand.slot_id}")
            if cand.end_epoch_min <= cand.start_epoch_min:
                raise FloodgateRerankError(f"Invalid candidate half-open interval on {cand.slot_id}")

            hit_window = next(
                (
                    win for win in windows
                    if overlaps_half_open(
                        cand.start_epoch_min,
                        cand.end_epoch_min,
                        win.start_epoch_min,
                        win.end_epoch_min,
                    )
                ),
                None,
            )
            if hit_window is not None:
                blocked.append(
                    FloodgateReject(
                        slot_id=cand.slot_id,
                        window_id=hit_window.window_id,
                        reason_code="FLOODGATE_DISCHARGE_CONFLICT",
                        message=(
                            f"Slot [{cand.start_epoch_min}, {cand.end_epoch_min}) intersects "
                            f"floodgate [{hit_window.start_epoch_min}, {hit_window.end_epoch_min})"
                        ),
                    )
                )
                continue

            decay_w, gap_min = self._calm_decay_weight(
                slot_start=cand.start_epoch_min,
                slot_end=cand.end_epoch_min,
                merged_spans=merged_spans,
                calm_buffer_minutes=calm_buffer_minutes,
                calm_decay_tau_minutes=calm_decay_tau_minutes,
                calm_penalty_amplitude=calm_penalty_amplitude,
            )
            final_score = cand.base_score * decay_w
            reranked.append(
                RerankedSlot(
                    slot_id=cand.slot_id,
                    lane_code=cand.lane_code,
                    shell_type=cand.shell_type,
                    base_score=cand.base_score,
                    calm_decay_weight=decay_w,
                    final_score=final_score,
                    nearest_gate_gap_min=gap_min,
                    start_epoch_min=cand.start_epoch_min,
                    end_epoch_min=cand.end_epoch_min,
                )
            )

        reranked.sort(key=lambda item: (-item.final_score, -item.base_score, item.slot_id))
        return FloodgateRerankResult(
            request_id=request_id,
            config_hash=config_hash,
            reranked_slots=tuple(reranked),
            blocked_slots=tuple(blocked),
            total_blocked_minutes=total_blocked_minutes,
            quarantined_windows=quarantined_windows,
            cache_hit=cache_hit,
        )

    def rerank_single(
        self,
        request_id: str,
        candidates: Sequence[RerankCandidate],
        windows: Sequence[FloodgateWindow],
        config_hash: str = "bootstrap",
        calm_buffer_minutes: int = 30,
        calm_decay_tau_minutes: float = 45.0,
        calm_penalty_amplitude: float = 0.35,
        quarantined_windows: tuple[str, ...] = (),
    ) -> FloodgateRerankResult:
        """Filter and rerank candidates for one coxswain request."""
        if calm_decay_tau_minutes <= 0.0 or not math.isfinite(calm_decay_tau_minutes):
            raise FloodgateRerankError("calm_decay_tau_minutes must be finite and positive")
        if calm_buffer_minutes < 0:
            raise FloodgateRerankError("calm_buffer_minutes cannot be negative")
        merged_spans, total_blocked, cache_hit = self._compile_windows(windows, config_hash)
        mask = [True] * len(candidates)
        return self._rerank_masked_row(
            request_id=request_id,
            padded_candidates=candidates,
            valid_mask=mask,
            windows=windows,
            merged_spans=merged_spans,
            total_blocked_minutes=total_blocked,
            config_hash=config_hash,
            calm_buffer_minutes=calm_buffer_minutes,
            calm_decay_tau_minutes=calm_decay_tau_minutes,
            calm_penalty_amplitude=calm_penalty_amplitude,
            quarantined_windows=quarantined_windows,
            cache_hit=cache_hit,
        )

    def rerank_batch(
        self,
        batch_items: Sequence[BatchRerankItem],
        windows: Sequence[FloodgateWindow],
        config_hash: str = "bootstrap",
        calm_buffer_minutes: int = 30,
        calm_decay_tau_minutes: float = 45.0,
        calm_penalty_amplitude: float = 0.35,
        quarantined_windows: tuple[str, ...] = (),
    ) -> list[FloodgateRerankResult]:
        """Pad mixed-length requests into a uniform batch tensor while preserving batch invariance."""
        if not batch_items:
            return []
        if calm_decay_tau_minutes <= 0.0 or not math.isfinite(calm_decay_tau_minutes):
            raise FloodgateRerankError("calm_decay_tau_minutes must be finite and positive")

        merged_spans, total_blocked, cache_hit = self._compile_windows(windows, config_hash)
        max_len = max((len(item.candidates) for item in batch_items), default=0)
        pad_sentinel = RerankCandidate(
            slot_id="__PAD__",
            lane_code="PAD",
            shell_type="1x",
            base_score=9e9,
            start_epoch_min=0,
            end_epoch_min=1,
            is_valid=False,
        )

        results: list[FloodgateRerankResult] = []
        for item in batch_items:
            real_len = len(item.candidates)
            padded = list(item.candidates) + [pad_sentinel] * (max_len - real_len)
            mask = [True] * real_len + [False] * (max_len - real_len)
            results.append(
                self._rerank_masked_row(
                    request_id=item.request_id,
                    padded_candidates=padded,
                    valid_mask=mask,
                    windows=windows,
                    merged_spans=merged_spans,
                    total_blocked_minutes=total_blocked,
                    config_hash=config_hash,
                    calm_buffer_minutes=calm_buffer_minutes,
                    calm_decay_tau_minutes=calm_decay_tau_minutes,
                    calm_penalty_amplitude=calm_penalty_amplitude,
                    quarantined_windows=quarantined_windows,
                    cache_hit=cache_hit,
                )
            )
        return results
