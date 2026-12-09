"""Service for parsing coxswain shell requests, tolerance tiers, and candidate lane slots."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import re
from typing import Any, Iterable

from .contracts import (
    SHELL_CATALOG,
    TOLERANCE_TIERS,
    CoxApplication,
    CoxApplicationError,
    CoxPrepResult,
    LaneSlotCandidate,
    PrepDiagnostic,
)

_SHELL_ALIASES: dict[str, str] = {
    "1x": "1x",
    "single": "1x",
    "singlescull": "1x",
    "单人双桨": "1x",
    "2x": "2x",
    "double": "2x",
    "doublescull": "2x",
    "双人双桨": "2x",
    "4x": "4x",
    "quad": "4x",
    "quadscull": "4x",
    "四人双桨": "4x",
    "4-": "4-",
    "four": "4-",
    "coxlessfour": "4-",
    "四人单桨": "4-",
    "8+": "8+",
    "eight": "8+",
    "coxedeight": "8+",
    "八人单桨": "8+",
}


def _strip_noise(text: str) -> str:
    return text.lstrip("\ufeff").strip()


def normalize_shell_type(raw_shell: Any) -> str:
    """Resolve Chinese/English rowing shell aliases into canonical boat class codes."""
    if not isinstance(raw_shell, str) or not _strip_noise(raw_shell):
        raise CoxApplicationError("INVALID_SHELL_TYPE", "Missing or empty rowing shell type")
    cleaned = _strip_noise(raw_shell).lower()
    if cleaned in _SHELL_ALIASES:
        return _SHELL_ALIASES[cleaned]
    tokens = re.findall(r"1x|2x|4x|4-|8\+|[\u4e00-\u9fa5]+|[a-z]+", cleaned)
    for token in tokens:
        if token in _SHELL_ALIASES:
            return _SHELL_ALIASES[token]
    compact = re.sub(r"[\s_]+", "", cleaned)
    if compact in _SHELL_ALIASES:
        return _SHELL_ALIASES[compact]
    raise CoxApplicationError("UNKNOWN_SHELL_TYPE", f"Unsupported shell type: {raw_shell!r}")


def parse_timestamp_utc_minutes(raw_value: Any, field_name: str) -> tuple[int, str]:
    """Parse ISO-8601 timestamps (with Z or offset) into UTC epoch minutes and UTC ISO string."""
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        if not math.isfinite(float(raw_value)):
            raise CoxApplicationError("INVALID_TIMESTAMP", f"Non-finite epoch minute in {field_name}")
        epoch_min = int(round(float(raw_value)))
        dt = datetime.fromtimestamp(epoch_min * 60, tz=timezone.utc)
        return epoch_min, dt.isoformat().replace("+00:00", "Z")

    if not isinstance(raw_value, str) or not _strip_noise(raw_value):
        raise CoxApplicationError("MISSING_TIMESTAMP", f"Missing timestamp for {field_name}")

    text = _strip_noise(raw_value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise CoxApplicationError("INVALID_TIMESTAMP", f"Malformed ISO timestamp for {field_name}: {raw_value!r}") from exc

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)

    epoch_min = int(parsed.timestamp() // 60)
    iso_utc = parsed.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return epoch_min, iso_utc


def _require_finite_float(payload: dict[str, Any], key: str, default: float | None = None) -> float:
    val = payload.get(key, default)
    if val is None or isinstance(val, bool):
        raise CoxApplicationError("MISSING_NUMERIC_FIELD", f"Missing numeric field: {key}")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise CoxApplicationError("INVALID_NUMERIC_FIELD", f"Invalid float in {key}: {val!r}") from exc
    if not math.isfinite(num):
        raise CoxApplicationError("NON_FINITE_NUMERIC_FIELD", f"Non-finite value in {key}: {val!r}")
    return num


class CoxPrefPrepService:
    """Validates coxswain requests and filters lane candidates against physical requirements."""

    def prepare_application(self, raw_request: dict[str, Any]) -> tuple[CoxApplication, tuple[PrepDiagnostic, ...]]:
        """Parse and validate a coxswain booking request."""
        if not isinstance(raw_request, dict):
            raise CoxApplicationError("INVALID_REQUEST_PAYLOAD", "Application payload must be a JSON object")

        request_id = _strip_noise(str(raw_request.get("request_id") or ""))
        if not request_id:
            raise CoxApplicationError("MISSING_REQUEST_ID", "request_id is required")

        cox_name = _strip_noise(str(raw_request.get("cox_name") or "Anonymous Cox"))
        shell_code = normalize_shell_type(raw_request.get("shell_type"))
        spec = SHELL_CATALOG[shell_code]

        raw_tier = _strip_noise(str(raw_request.get("tolerance_tier") or "standard")).lower()
        if raw_tier not in TOLERANCE_TIERS:
            raise CoxApplicationError("INVALID_TOLERANCE_TIER", f"Unknown tolerance_tier: {raw_tier!r}")
        tier_cfg = TOLERANCE_TIERS[raw_tier]

        start_min, start_iso = parse_timestamp_utc_minutes(raw_request.get("start_time"), "start_time")
        end_min, end_iso = parse_timestamp_utc_minutes(raw_request.get("end_time"), "end_time")
        if end_min <= start_min:
            raise CoxApplicationError(
                "INVALID_BOOKING_WINDOW",
                f"Booking end_time ({end_iso}) must be strictly after start_time ({start_iso})",
            )

        warnings: list[PrepDiagnostic] = []

        raw_depth = _require_finite_float(raw_request, "min_depth_m", spec.min_depth_m)
        raw_width = _require_finite_float(raw_request, "min_width_m", spec.min_width_m)
        if raw_depth <= 0.0 or raw_width <= 0.0:
            raise CoxApplicationError(
                "INVALID_CLEARANCE_DIMENSIONS",
                f"Water depth ({raw_depth}) and lane width ({raw_width}) must be positive",
            )

        eff_depth = max(raw_depth, spec.min_depth_m)
        if eff_depth > raw_depth:
            warnings.append(
                PrepDiagnostic(
                    item_id=request_id,
                    code="DEPTH_RAISED_TO_SHELL_FLOOR",
                    message=f"Requested depth {raw_depth}m raised to {shell_code} floor {spec.min_depth_m}m",
                    severity="WARN",
                )
            )

        eff_width = max(raw_width, spec.min_width_m)
        if eff_width > raw_width:
            warnings.append(
                PrepDiagnostic(
                    item_id=request_id,
                    code="WIDTH_RAISED_TO_SHELL_FLOOR",
                    message=f"Requested width {raw_width}m raised to {shell_code} floor {spec.min_width_m}m",
                    severity="WARN",
                )
            )

        default_wind = round(spec.default_max_crosswind_mps * tier_cfg["wind_multiplier"], 4)
        default_wave = round(spec.default_max_wave_m * tier_cfg["wave_multiplier"], 4)
        max_wind = _require_finite_float(raw_request, "max_crosswind_mps", default_wind)
        max_wave = _require_finite_float(raw_request, "max_wave_height_m", default_wave)
        if max_wind < 0.0 or max_wave < 0.0:
            raise CoxApplicationError("INVALID_WEATHER_LIMIT", "Weather tolerance thresholds cannot be negative")

        app = CoxApplication(
            request_id=request_id,
            cox_name=cox_name,
            shell_type=shell_code,
            tolerance_tier=raw_tier,
            min_depth_m=eff_depth,
            min_width_m=eff_width,
            start_epoch_min=start_min,
            end_epoch_min=end_min,
            start_iso=start_iso,
            end_iso=end_iso,
            max_crosswind_mps=max_wind,
            max_wave_height_m=max_wave,
            wake_impact_weight=spec.wake_impact_weight,
        )
        return app, tuple(warnings)

    def _parse_candidate(self, raw_slot: dict[str, Any]) -> LaneSlotCandidate:
        slot_id = _strip_noise(str(raw_slot.get("slot_id") or ""))
        if not slot_id:
            raise CoxApplicationError("MISSING_SLOT_ID", "Candidate slot_id is required")

        start_min, start_iso = parse_timestamp_utc_minutes(raw_slot.get("start_time"), "slot.start_time")
        end_min, end_iso = parse_timestamp_utc_minutes(raw_slot.get("end_time"), "slot.end_time")
        if end_min <= start_min:
            raise CoxApplicationError(
                "INVALID_SLOT_WINDOW",
                f"Slot {slot_id} has non-positive half-open span [{start_min}, {end_min})",
            )

        raw_supported = raw_slot.get("supported_shells") or list(SHELL_CATALOG.keys())
        supported: list[str] = []
        for item in raw_supported:
            canonical = normalize_shell_type(item)
            if canonical not in supported:
                supported.append(canonical)

        raw_hint = raw_slot.get("assigned_shell_hint")
        hint = normalize_shell_type(raw_hint) if raw_hint else supported[0]

        smoothness = _require_finite_float(raw_slot, "smoothness_prior", 0.8)
        smoothness = min(1.0, max(0.0, smoothness))

        return LaneSlotCandidate(
            slot_id=slot_id,
            lane_code=_strip_noise(str(raw_slot.get("lane_code") or slot_id)),
            zone=_strip_noise(str(raw_slot.get("zone") or "Main-Course")),
            start_epoch_min=start_min,
            end_epoch_min=end_min,
            start_iso=start_iso,
            end_iso=end_iso,
            water_depth_m=_require_finite_float(raw_slot, "water_depth_m"),
            lane_width_m=_require_finite_float(raw_slot, "lane_width_m"),
            flow_velocity_mps=_require_finite_float(raw_slot, "flow_velocity_mps"),
            crosswind_mps=_require_finite_float(raw_slot, "crosswind_mps"),
            wave_height_m=_require_finite_float(raw_slot, "wave_height_m"),
            dock_distance_m=max(0.0, _require_finite_float(raw_slot, "dock_distance_m", 150.0)),
            smoothness_prior=smoothness,
            supported_shells=tuple(supported),
            assigned_shell_hint=hint,
        )

    def prepare(self, raw_request: dict[str, Any], raw_candidates: Iterable[dict[str, Any]]) -> CoxPrepResult:
        """Prepare coxswain request and partition lane candidates into eligible vs rejected."""
        app, app_warnings = self.prepare_application(raw_request)
        eligible: list[LaneSlotCandidate] = []
        rejected: list[PrepDiagnostic] = []
        warnings: list[PrepDiagnostic] = list(app_warnings)

        for index, raw_slot in enumerate(raw_candidates):
            slot_label = (
                str(raw_slot.get("slot_id") or f"row-{index}")
                if isinstance(raw_slot, dict)
                else f"row-{index}"
            )
            if not isinstance(raw_slot, dict):
                rejected.append(
                    PrepDiagnostic(slot_label, "MALFORMED_CANDIDATE", "Candidate entry is not a JSON object", "ERROR")
                )
                continue
            try:
                cand = self._parse_candidate(raw_slot)
            except CoxApplicationError as exc:
                rejected.append(PrepDiagnostic(slot_label, exc.code, str(exc), "ERROR"))
                continue

            if app.shell_type not in cand.supported_shells:
                rejected.append(
                    PrepDiagnostic(
                        cand.slot_id,
                        "SHELL_UNSUPPORTED",
                        f"Lane {cand.lane_code} excludes shell {app.shell_type}",
                        "INFO",
                    )
                )
                continue

            if cand.water_depth_m < app.min_depth_m:
                rejected.append(
                    PrepDiagnostic(
                        cand.slot_id,
                        "DEPTH_INSUFFICIENT",
                        f"Depth {cand.water_depth_m}m < required {app.min_depth_m}m",
                        "INFO",
                    )
                )
                continue

            if cand.lane_width_m < app.min_width_m:
                rejected.append(
                    PrepDiagnostic(
                        cand.slot_id,
                        "WIDTH_INSUFFICIENT",
                        f"Width {cand.lane_width_m}m < required {app.min_width_m}m",
                        "INFO",
                    )
                )
                continue

            # Half-open time overlap check against requested booking window [start, end)
            if not (cand.start_epoch_min < app.end_epoch_min and app.start_epoch_min < cand.end_epoch_min):
                rejected.append(
                    PrepDiagnostic(
                        cand.slot_id,
                        "OUTSIDE_REQUEST_WINDOW",
                        f"Slot [{cand.start_iso}, {cand.end_iso}) misses [{app.start_iso}, {app.end_iso})",
                        "INFO",
                    )
                )
                continue

            eligible.append(cand)

        return CoxPrepResult(
            application=app,
            eligible_candidates=tuple(eligible),
            rejected_candidates=tuple(rejected),
            warnings=tuple(warnings),
        )
