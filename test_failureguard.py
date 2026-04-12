"""
test_failureguard.py — Pytest test suite for FailureGuard v1.0

Implements all test cases from evaluation.md Section 1:
  TC-01 to TC-05  : Unit-level functional tests
  TT-01 to TT-08  : Tool-level tests
  E2E-01, E2E-02  : End-to-end pipeline tests (no LLM required)

Run with:
    pytest test_failureguard.py -v
"""

import os
import sys
import json
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from tools.data_cleaning_tool import DataCleaningTool
from tools.stats_analysis_tool import StatsAnalysisTool
from tools.visualization_tool import VisualizationTool
from tools.rul_estimator_tool import RULEstimatorTool
from tools.report_writer_tool import ReportWriterTool

VALID_TIERS = {"LOW RISK", "MODERATE RISK", "HIGH RISK", "CRITICAL"}

# Sensor columns that remain after DataCleaningTool drops low-variance sensors
KEPT_SENSORS = [
    f"sensor{i}" for i in [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
]


# ─────────────────────────────────────────────────────────────────────────────
# Session-scoped fixtures: run DataCleaningTool once per unit per test session
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def clean_unit_1():
    result = DataCleaningTool()._run(unit_id=1)
    assert not result.startswith("ERROR"), f"Fixture setup failed for unit 1: {result}"
    return result


@pytest.fixture(scope="session")
def clean_unit_42():
    result = DataCleaningTool()._run(unit_id=42)
    assert not result.startswith("ERROR"), f"Fixture setup failed for unit 42: {result}"
    return result


@pytest.fixture(scope="session")
def clean_unit_100():
    result = DataCleaningTool()._run(unit_id=100)
    assert not result.startswith("ERROR"), f"Fixture setup failed for unit 100: {result}"
    return result


# ─────────────────────────────────────────────────────────────────────────────
# TC-01 to TC-05 : Unit-Level Functional Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestUnitLevel:

    def test_TC01_unit1_produces_valid_report(self, clean_unit_1):
        """TC-01: unit_id=1 produces a valid risk tier and score in [0, 1]."""
        result = json.loads(RULEstimatorTool()._run(unit_id=1))
        assert "error" not in result, f"Unexpected error: {result}"
        assert result["risk_tier"] in VALID_TIERS
        assert 0.0 <= result["degradation_score"] <= 1.0

    def test_TC02_unit42_high_degradation(self, clean_unit_42):
        """TC-02: unit_id=42 is HIGH RISK or CRITICAL with degradation score >= 0.50."""
        result = json.loads(RULEstimatorTool()._run(unit_id=42))
        assert "error" not in result, f"Unexpected error: {result}"
        assert result["risk_tier"] in {"HIGH RISK", "CRITICAL"}, (
            f"Expected HIGH RISK or CRITICAL, got {result['risk_tier']}"
        )
        assert result["degradation_score"] >= 0.50, (
            f"Expected score >= 0.50, got {result['degradation_score']}"
        )

    def test_TC03_unit100_all_output_files_written(self, clean_unit_100):
        """TC-03: unit_id=100 (boundary) writes all five expected output files."""
        import tools.report_writer_tool as rwt_module
        outputs_dir = rwt_module.OUTPUTS_DIR

        stats_json   = StatsAnalysisTool()._run(unit_id=100)
        chart_paths  = VisualizationTool()._run(unit_id=100)
        report_result = json.loads(
            ReportWriterTool()._run(unit_id=100, stats_json=stats_json, chart_paths=chart_paths)
        )

        assert "error" not in report_result, f"Report error: {report_result}"
        for filename in [
            "cleaned_100.csv",
            "sensor_trends_100.png",
            "rul_curve_100.png",
            "report_100.txt",
            "report_100.md",
        ]:
            assert os.path.exists(os.path.join(outputs_dir, filename)), (
                f"Expected output file not found: {filename}"
            )

    def test_TC04_unit0_returns_structured_error(self):
        """TC-04: unit_id=0 returns an ERROR string that lists available IDs."""
        result = DataCleaningTool()._run(unit_id=0)
        assert result.startswith("ERROR"), f"Expected ERROR, got: {result[:80]}"
        assert "Available IDs" in result or "not found" in result.lower()

    def test_TC05_unit999_no_exception_raised(self):
        """TC-05: unit_id=999 returns an ERROR string without raising an exception."""
        try:
            result = DataCleaningTool()._run(unit_id=999)
        except Exception as exc:
            pytest.fail(f"Tool raised exception instead of returning error string: {exc}")
        assert result.startswith("ERROR"), f"Expected ERROR, got: {result[:80]}"


# ─────────────────────────────────────────────────────────────────────────────
# TT-01 to TT-08 : Tool-Level Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestToolLevel:

    # TT-01 ──────────────────────────────────────────────────────────────────

    def test_TT01_cleaned_csv_has_14_sensors_and_rul(self, clean_unit_1):
        """TT-01: DataCleaningTool output has exactly 14 sensor columns and a RUL column."""
        df = pd.read_csv(clean_unit_1)
        sensor_cols = [c for c in df.columns if c.startswith("sensor")]
        assert len(sensor_cols) == 14, (
            f"Expected 14 sensor columns, got {len(sensor_cols)}: {sensor_cols}"
        )
        assert "RUL" in df.columns, "RUL column missing from cleaned CSV"
        # Verify no low-variance sensors were kept
        dropped = {"sensor1", "sensor5", "sensor6", "sensor10", "sensor16", "sensor18", "sensor19"}
        assert not dropped.intersection(sensor_cols), (
            f"Low-variance sensors found in output: {dropped.intersection(sensor_cols)}"
        )

    # TT-02 ──────────────────────────────────────────────────────────────────

    def test_TT02_datacleaning_missing_train_file_returns_error(self):
        """TT-02: DataCleaningTool returns an ERROR string when train_FD001.txt is missing."""
        with patch("tools.data_cleaning_tool.DATA_DIR", "/nonexistent/path"):
            result = DataCleaningTool()._run(unit_id=1)
        assert result.startswith("ERROR"), f"Expected ERROR, got: {result[:80]}"
        assert "train_FD001.txt" in result or "not found" in result.lower()

    # TT-03 ──────────────────────────────────────────────────────────────────

    def test_TT03_stats_without_cleaned_csv_returns_error(self, tmp_path):
        """TT-03: StatsAnalysisTool returns ERROR when cleaned CSV does not exist."""
        with patch("tools.stats_analysis_tool.OUTPUTS_DIR", str(tmp_path)):
            result = StatsAnalysisTool()._run(unit_id=1)
        assert result.startswith("ERROR"), f"Expected ERROR, got: {result[:80]}"
        assert "DataCleaningTool" in result or "not found" in result.lower()

    # TT-04 ──────────────────────────────────────────────────────────────────

    def test_TT04_stats_json_contains_required_keys(self, clean_unit_1):
        """TT-04: StatsAnalysisTool output JSON contains all four required top-level keys."""
        result = json.loads(StatsAnalysisTool()._run(unit_id=1))
        required_keys = {"stats_summary", "anomaly_cycles", "degradation_slopes", "top5_degraded_sensors"}
        missing = required_keys - result.keys()
        assert not missing, f"Missing keys in StatsAnalysisTool output: {missing}"

    # TT-05 ──────────────────────────────────────────────────────────────────

    def test_TT05_visualization_saves_two_pngs(self, clean_unit_1):
        """TT-05: VisualizationTool saves exactly two PNG files at the expected paths."""
        import tools.visualization_tool as vt_module
        outputs_dir = vt_module.OUTPUTS_DIR

        result = json.loads(VisualizationTool()._run(unit_id=1))
        assert len(result) == 2, f"Expected 2 chart paths, got {len(result)}"
        for path in result:
            assert path.endswith(".png"), f"Expected .png file, got: {path}"
            assert os.path.exists(path), f"Chart file not found at: {path}"
        assert os.path.exists(os.path.join(outputs_dir, "sensor_trends_1.png"))
        assert os.path.exists(os.path.join(outputs_dir, "rul_curve_1.png"))

    # TT-06 ──────────────────────────────────────────────────────────────────

    def test_TT06_rul_identical_slopes_score_is_zero(self, tmp_path):
        """TT-06: RULEstimatorTool handles all-identical slopes (score=0.0) without error."""
        # Build a cleaned CSV where every sensor is flat (slope = 0 for all)
        n = 50
        data = {
            "unit_id": [1] * n,
            "cycle":   list(range(1, n + 1)),
            **{s: [0.5] * n for s in KEPT_SENSORS},
            "RUL":     list(range(n - 1, -1, -1)),
        }
        pd.DataFrame(data).to_csv(tmp_path / "cleaned_1.csv", index=False)

        # Minimal fake train_FD001.txt so unit_id validation passes
        train_cols = (
            ["unit_id", "cycle", "op_setting1", "op_setting2", "op_setting3"]
            + [f"sensor{i}" for i in range(1, 22)]
        )
        train_row = {c: 1 for c in train_cols}
        fake_train_dir = tmp_path / "data"
        fake_train_dir.mkdir()
        pd.DataFrame([train_row]).to_csv(
            str(fake_train_dir / "train_FD001.txt"), sep=" ", index=False, header=False
        )

        with patch("tools.rul_estimator_tool.OUTPUTS_DIR", str(tmp_path)), \
             patch("tools.rul_estimator_tool.DATA_DIR", str(fake_train_dir)):
            result = json.loads(RULEstimatorTool()._run(unit_id=1))

        assert "error" not in result, f"Unexpected error: {result}"
        assert result["degradation_score"] == 0.0, (
            f"Expected score 0.0 for identical slopes, got {result['degradation_score']}"
        )
        assert result["risk_tier"] in VALID_TIERS

    # TT-07 ──────────────────────────────────────────────────────────────────

    def test_TT07_report_fallback_when_stats_json_empty(self, clean_unit_1):
        """TT-07: ReportWriterTool falls back to CSV recomputation when stats_json is empty."""
        import tools.report_writer_tool as rwt_module

        result = json.loads(ReportWriterTool()._run(unit_id=1, stats_json="", chart_paths=""))
        assert "error" not in result, f"Report returned error: {result}"

        md_content = open(result["md_report"], encoding="utf-8").read()
        assert "CSV recomputation" in md_content, (
            "Expected 'CSV recomputation' in Analysis Source but not found"
        )

    # TT-08 ──────────────────────────────────────────────────────────────────

    def test_TT08_report_embeds_charts_as_markdown_images(self, clean_unit_1):
        """TT-08: ReportWriterTool embeds chart images as inline Markdown when chart_paths provided."""
        stats_json  = StatsAnalysisTool()._run(unit_id=1)
        chart_paths = VisualizationTool()._run(unit_id=1)

        result = json.loads(
            ReportWriterTool()._run(unit_id=1, stats_json=stats_json, chart_paths=chart_paths)
        )
        assert "error" not in result, f"Report returned error: {result}"

        md_content = open(result["md_report"], encoding="utf-8").read()
        assert "![" in md_content, "No inline Markdown image syntax found in report"
        assert "sensor_trends_1.png" in md_content, "Sensor trends chart not embedded"
        assert "rul_curve_1.png" in md_content, "RUL curve chart not embedded"
        assert "StatsAnalysisTool output" in md_content, (
            "Expected Analysis Source to show 'StatsAnalysisTool output'"
        )


# ─────────────────────────────────────────────────────────────────────────────
# E2E-01, E2E-02 : End-to-End Pipeline Tests (tool chain only, no LLM)
# ─────────────────────────────────────────────────────────────────────────────

class TestEndToEnd:

    @staticmethod
    def _run_pipeline(unit_id: int) -> dict:
        """Run all 5 tools in dependency order and return the final report JSON."""
        DataCleaningTool()._run(unit_id=unit_id)
        stats_json  = StatsAnalysisTool()._run(unit_id=unit_id)
        chart_paths = VisualizationTool()._run(unit_id=unit_id)
        RULEstimatorTool()._run(unit_id=unit_id)
        return json.loads(
            ReportWriterTool()._run(unit_id=unit_id, stats_json=stats_json, chart_paths=chart_paths)
        )

    def test_E2E01_full_pipeline_produces_valid_md_report(self):
        """E2E-01: Full tool-chain run produces a valid .md report with a recognised risk tier."""
        result = self._run_pipeline(unit_id=1)
        assert "error" not in result, f"Pipeline returned error: {result}"
        assert os.path.exists(result["md_report"]), "Markdown report file not found"
        assert result["risk_tier"] in VALID_TIERS

    def test_E2E02_repeated_runs_produce_identical_score(self):
        """E2E-02: Two sequential runs for the same unit produce the same degradation score and tier."""
        result1 = self._run_pipeline(unit_id=1)
        result2 = self._run_pipeline(unit_id=1)
        assert result1["degradation_score"] == result2["degradation_score"], (
            f"Score changed between runs: {result1['degradation_score']} vs {result2['degradation_score']}"
        )
        assert result1["risk_tier"] == result2["risk_tier"], (
            f"Risk tier changed between runs: {result1['risk_tier']} vs {result2['risk_tier']}"
        )
