"""Sliding-window shell diversification and Hamilton Largest Remainder quota mixer."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal, ROUND_FLOOR, getcontext
import math
from typing import Mapping, Sequence

from .contracts import (
    DiversifiedScheduleResult,
    DiversityCandidate,
    DiversityError,
    QuotaAllocationResult,
)


class ShellTypeDivMixService:
    """Prevents heavy-shell dock congestion and conserves total lane quotas across shell types."""

    DEFAULT_WINDOW_CAPS: dict[str, int] = {
        "8+": 1,
        "4x": 2,
        "4-": 2,
        "2x": 2,
        "1x": 2,
    }

    def allocate_quotas_hamilton(
        self,
        total_available_lanes: int,
        shell_weights: Mapping[str, float],
    ) -> QuotaAllocationResult:
        """Allocate integer lane quotas summing strictly to total_available_lanes via Largest Remainder."""
        if isinstance(total_available_lanes, bool) or not isinstance(total_available_lanes, int):
            raise DiversityError("total_available_lanes must be an integer")
        if total_available_lanes < 0:
            raise DiversityError("total_available_lanes cannot be negative")
        if not shell_weights:
            raise DiversityError("shell_weights must be non-empty")

        ctx = getcontext().copy()
        ctx.prec = 28
        dec_weights: dict[str, Decimal] = {}
        for shell, raw_w in shell_weights.items():
            if isinstance(raw_w, bool) or not math.isfinite(float(raw_w)) or float(raw_w) < 0.0:
                raise DiversityError(f"Invalid weight for shell {shell}: {raw_w!r}")
            dec_weights[shell] = ctx.create_decimal(str(raw_w))

        weight_sum = sum(dec_weights.values(), Decimal(0))
        if weight_sum <= Decimal(0):
            raise DiversityError("Sum of shell_weights must be strictly positive")

        if total_available_lanes == 0:
            zero_alloc = {shell: 0 for shell in dec_weights}
            zero_rem = {shell: 0.0 for shell in dec_weights}
            return QuotaAllocationResult(
                total_available_lanes=0,
                allocations=zero_alloc,
                remainders=zero_rem,
                conservation_verified=True,
            )

        total_dec = Decimal(total_available_lanes)
        floors: dict[str, int] = {}
        remainders_dec: dict[str, Decimal] = {}
        for shell, w in dec_weights.items():
            exact = ctx.divide(ctx.multiply(total_dec, w), weight_sum)
            base_int = int(exact.to_integral_value(rounding=ROUND_FLOOR))
            floors[shell] = base_int
            remainders_dec[shell] = exact - Decimal(base_int)

        remaining = total_available_lanes - sum(floors.values())
        ranked_by_remainder = sorted(
            dec_weights.keys(),
            key=lambda s: (-remainders_dec[s], -dec_weights[s], s),
        )
        allocations = dict(floors)
        for idx in range(remaining):
            chosen_shell = ranked_by_remainder[idx]
            allocations[chosen_shell] += 1

        conserved = sum(allocations.values()) == total_available_lanes
        if not conserved:
            raise DiversityError("Quota conservation invariant failed unexpectedly")

        return QuotaAllocationResult(
            total_available_lanes=total_available_lanes,
            allocations=allocations,
            remainders={s: float(r) for s, r in remainders_dec.items()},
            conservation_verified=conserved,
        )

    def _violates_window(
        self,
        selected: Sequence[DiversityCandidate],
        shell_type: str,
        window_size: int,
        caps: Mapping[str, int],
    ) -> bool:
        cap = caps.get(shell_type)
        if cap is None:
            return False
        if cap <= 0:
            return True
        lookback = selected[-(window_size - 1):] if window_size > 1 else []
        in_window = sum(1 for item in lookback if item.shell_type == shell_type)
        return (in_window + 1) > cap

    def _effective_score(
        self,
        candidate: DiversityCandidate,
        assigned_counts: Counter[str],
        quota_map: Mapping[str, int] | None,
    ) -> float:
        if not quota_map or candidate.shell_type not in quota_map:
            return candidate.score
        target = quota_map[candidate.shell_type]
        used = assigned_counts[candidate.shell_type]
        # Boost shells still under their conserved quota, gently damp over-quota shells.
        if used < target:
            return candidate.score + 0.05
        return candidate.score - 0.10 * (used - target + 1)

    def diversify(
        self,
        candidates: Sequence[DiversityCandidate],
        window_size: int = 3,
        shell_window_caps: Mapping[str, int] | None = None,
        total_available_lanes: int | None = None,
        shell_weights: Mapping[str, float] | None = None,
    ) -> DiversifiedScheduleResult:
        """Reorder ranked candidates under sliding-window shell caps and conserved quota targets."""
        if window_size < 1:
            raise DiversityError(f"window_size must be >= 1, got {window_size}")
        caps = dict(shell_window_caps or self.DEFAULT_WINDOW_CAPS)

        quota_res: QuotaAllocationResult | None = None
        if shell_weights:
            target_lanes = len(candidates) if total_available_lanes is None else total_available_lanes
            quota_res = self.allocate_quotas_hamilton(target_lanes, shell_weights)

        if not candidates:
            return DiversifiedScheduleResult(
                ordered_candidates=(),
                window_size=window_size,
                shell_window_caps=caps,
                quota_allocation=quota_res,
                relaxed_slot_ids=(),
                consecutive_heavy_pairs=0,
                shell_counts={},
            )

        remaining = sorted(candidates, key=lambda c: (-c.score, c.slot_id))
        selected: list[DiversityCandidate] = []
        relaxed_ids: list[str] = []
        counts: Counter[str] = Counter()
        quota_map = quota_res.allocations if quota_res else None

        while remaining:
            eligible_indices = [
                idx for idx, cand in enumerate(remaining)
                if not self._violates_window(selected, cand.shell_type, window_size, caps)
            ]
            if eligible_indices:
                best_idx = max(
                    eligible_indices,
                    key=lambda idx: (
                        self._effective_score(remaining[idx], counts, quota_map),
                        remaining[idx].score,
                        -idx,
                    ),
                )
            else:
                # Controlled fallback when remaining pool cannot satisfy strict window cap.
                best_idx = max(
                    range(len(remaining)),
                    key=lambda idx: (
                        self._effective_score(remaining[idx], counts, quota_map),
                        remaining[idx].score,
                        -idx,
                    ),
                )
                relaxed_ids.append(remaining[best_idx].slot_id)

            chosen = remaining.pop(best_idx)
            selected.append(chosen)
            counts[chosen.shell_type] += 1

        heavy_pairs = sum(
            1
            for i in range(len(selected) - 1)
            if selected[i].shell_type == "8+" and selected[i + 1].shell_type == "8+"
        )

        return DiversifiedScheduleResult(
            ordered_candidates=tuple(selected),
            window_size=window_size,
            shell_window_caps=caps,
            quota_allocation=quota_res,
            relaxed_slot_ids=tuple(relaxed_ids),
            consecutive_heavy_pairs=heavy_pairs,
            shell_counts=dict(sorted(counts.items())),
        )
