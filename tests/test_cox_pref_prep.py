"""Unit tests for cox_pref_prep coxswain request parsing and candidate filtering."""

from __future__ import annotations

import unittest

from rowing_lane_rank.cox_pref_prep import (
    CoxApplicationError,
    CoxPrefPrepService,
    normalize_shell_type,
    parse_timestamp_utc_minutes,
)


class TestCoxPrefPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CoxPrefPrepService()

    def test_shell_aliases_and_bom_stripped(self) -> None:
        self.assertEqual(normalize_shell_type("\ufeff单人双桨 1x"), "1x")
        self.assertEqual(normalize_shell_type("  Eight 8+ "), "8+")
        self.assertEqual(normalize_shell_type("quadscull"), "4x")
        self.assertEqual(normalize_shell_type("4-"), "4-")

    def test_timezone_offset_and_z_normalize_to_same_epoch_minute(self) -> None:
        m_utc, iso_utc = parse_timestamp_utc_minutes("2026-12-06T06:00:00Z", "start_time")
        m_bj, iso_bj = parse_timestamp_utc_minutes("2026-12-06T14:00:00+08:00", "start_time")
        self.assertEqual(m_utc, m_bj)
        self.assertEqual(iso_utc, "2026-12-06T06:00:00Z")
        self.assertEqual(iso_bj, "2026-12-06T06:00:00Z")

    def test_depth_and_width_raised_to_shell_catalog_floor(self) -> None:
        app, warnings = self.service.prepare_application(
            {
                "request_id": "REQ-8-FLOOR",
                "shell_type": "8+",
                "min_depth_m": 1.2,
                "min_width_m": 3.0,
                "start_time": "2026-12-06T06:00:00Z",
                "end_time": "2026-12-06T08:00:00Z",
            }
        )
        self.assertEqual(app.min_depth_m, 2.2)
        self.assertEqual(app.min_width_m, 5.5)
        self.assertEqual(len(warnings), 2)

    def test_inverted_booking_window_raises_application_error(self) -> None:
        with self.assertRaises(CoxApplicationError) as ctx:
            self.service.prepare_application(
                {
                    "request_id": "REQ-BAD-TIME",
                    "shell_type": "2x",
                    "start_time": "2026-12-06T09:00:00Z",
                    "end_time": "2026-12-06T09:00:00Z",
                }
            )
        self.assertEqual(ctx.exception.code, "INVALID_BOOKING_WINDOW")

    def test_unknown_shell_and_negative_dimensions_rejected(self) -> None:
        with self.assertRaises(CoxApplicationError):
            normalize_shell_type("dragon_boat_22")
        with self.assertRaises(CoxApplicationError):
            self.service.prepare_application(
                {
                    "request_id": "REQ-NEG",
                    "shell_type": "1x",
                    "min_depth_m": -0.5,
                    "start_time": "2026-12-06T06:00:00Z",
                    "end_time": "2026-12-06T07:00:00Z",
                }
            )

    def test_candidates_filtered_by_clearance_and_supported_shells(self) -> None:
        req = {
            "request_id": "REQ-8P",
            "shell_type": "8+",
            "start_time": "2026-12-06T06:00:00Z",
            "end_time": "2026-12-06T12:00:00Z",
        }
        slots = [
            {
                "slot_id": "S-OK",
                "start_time": "2026-12-06T06:00:00Z",
                "end_time": "2026-12-06T07:30:00Z",
                "water_depth_m": 2.6,
                "lane_width_m": 6.0,
                "flow_velocity_mps": 0.5,
                "crosswind_mps": 2.0,
                "wave_height_m": 0.1,
                "supported_shells": ["1x", "8+"],
            },
            {
                "slot_id": "S-SHALLOW",
                "start_time": "2026-12-06T06:00:00Z",
                "end_time": "2026-12-06T07:30:00Z",
                "water_depth_m": 1.9,
                "lane_width_m": 6.0,
                "flow_velocity_mps": 0.5,
                "crosswind_mps": 2.0,
                "wave_height_m": 0.1,
                "supported_shells": ["8+"],
            },
            {
                "slot_id": "S-UNSUPPORTED",
                "start_time": "2026-12-06T06:00:00Z",
                "end_time": "2026-12-06T07:30:00Z",
                "water_depth_m": 2.8,
                "lane_width_m": 6.2,
                "flow_velocity_mps": 0.5,
                "crosswind_mps": 2.0,
                "wave_height_m": 0.1,
                "supported_shells": ["1x", "2x"],
            },
        ]
        result = self.service.prepare(req, slots)
        self.assertEqual([c.slot_id for c in result.eligible_candidates], ["S-OK"])
        codes = {d.item_id: d.code for d in result.rejected_candidates}
        self.assertEqual(codes["S-SHALLOW"], "DEPTH_INSUFFICIENT")
        self.assertEqual(codes["S-UNSUPPORTED"], "SHELL_UNSUPPORTED")

    def test_boundary_adjacent_slot_window_does_not_overlap_request(self) -> None:
        req = {
            "request_id": "REQ-BOUND",
            "shell_type": "1x",
            "start_time": "2026-12-06T08:00:00Z",
            "end_time": "2026-12-06T09:00:00Z",
        }
        slots = [
            {
                "slot_id": "S-TOUCH-END",
                "start_time": "2026-12-06T09:00:00Z",
                "end_time": "2026-12-06T10:00:00Z",
                "water_depth_m": 2.5,
                "lane_width_m": 5.0,
                "flow_velocity_mps": 0.4,
                "crosswind_mps": 2.0,
                "wave_height_m": 0.1,
            }
        ]
        result = self.service.prepare(req, slots)
        self.assertEqual(len(result.eligible_candidates), 0)
        self.assertEqual(result.rejected_candidates[0].code, "OUTSIDE_REQUEST_WINDOW")


if __name__ == "__main__":
    unittest.main()
