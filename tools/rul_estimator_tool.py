"""
RULEstimatorTool — Custom heuristic RUL estimator for NASA CMAPSS FD001.

LIMITATIONS:
- Heuristic model only; not ML-trained. Results are approximations.
- Designed exclusively for FD001 operating conditions (single condition, single fault mode).
- Degradation score is derived from sensor slope magnitudes, not from a learned failure boundary.
- Ground-truth RUL is read from RUL_FD001.txt (test set) or computed from training data.
"""

import os
import json
import numpy as np
import pandas as pd
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")

TRAIN_COLUMNS = (
    ["unit_id", "cycle", "op_setting1", "op_setting2", "op_setting3"]
    + [f"sensor{i}" for i in range(1, 22)]
)

RISK_TIERS = [
    (0.2,  "LOW RISK",      ">100 cycles",  "Continue normal operations. Schedule routine inspection."),
    (0.5,  "MODERATE RISK", "50-100 cycles","Increase monitoring frequency. Plan maintenance within 2 weeks."),
    (0.8,  "HIGH RISK",     "10-50 cycles", "Prioritize maintenance. Reduce operational load. Inspect within 72 hours."),
    (1.01, "CRITICAL",      "<10 cycles",   "Immediate shutdown recommended. Perform emergency inspection now."),
]


class RULEstimatorInput(BaseModel):
    unit_id: int = Field(..., description="Engine unit ID to estimate RUL for")


class RULEstimatorTool(BaseTool):
    name: str = "RULEstimatorTool"
    description: str = (
        "Custom heuristic tool that estimates Remaining Useful Life (RUL) for an engine unit. "
        "Takes only unit_id (int). Loads the cleaned CSV from /outputs/cleaned_{unit_id}.csv, "
        "computes degradation slopes internally, scores the top 5 sensors, maps to a risk tier, "
        "and returns a JSON with risk_tier, degradation_score, estimated_rul_range, "
        "recommendation, top_sensors_flagged, and ground_truth_note. "
        "NOTE: Heuristic model only — not ML-trained. FD001 dataset only."
    )
    args_schema: type[BaseModel] = RULEstimatorInput

    def _run(self, unit_id: int) -> str:
        # --- Input validation ---
        if not isinstance(unit_id, int) or unit_id <= 0:
            return json.dumps({"error": f"Invalid unit_id: {unit_id}. Must be a positive integer."})

        # --- Load cleaned CSV (produced by DataCleaningTool) ---
        csv_path = os.path.join(OUTPUTS_DIR, f"cleaned_{unit_id}.csv")
        if not os.path.exists(csv_path):
            return json.dumps({
                "error": f"Cleaned CSV not found at {csv_path}. Run DataCleaningTool first."
            })

        df = pd.read_csv(csv_path)
        sensor_cols = [c for c in df.columns if c.startswith("sensor")]
        if not sensor_cols:
            return json.dumps({"error": "No sensor columns found in cleaned CSV."})

        # --- Compute degradation slope per sensor (polyfit degree=1) ---
        cycles = df["cycle"].values
        slopes = {}
        for col in sensor_cols:
            coeffs = np.polyfit(cycles, df[col].values, 1)
            slopes[col] = float(coeffs[0])

        # --- Validate unit_id exists in training data (for ground truth note) ---
        train_path = os.path.join(DATA_DIR, "train_FD001.txt")
        ground_truth_rul = None
        computed_note = f"Unit {unit_id} processed from training data."

        if os.path.exists(train_path):
            train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=TRAIN_COLUMNS)
            if unit_id not in train_df["unit_id"].values:
                available = sorted(train_df["unit_id"].unique().tolist())
                return json.dumps({
                    "error": f"unit_id {unit_id} not found. Available: {available[:10]}"
                })

            # Attempt to read ground-truth RUL from RUL_FD001.txt (test set, 1-indexed)
            rul_path = os.path.join(DATA_DIR, "RUL_FD001.txt")
            if os.path.exists(rul_path):
                rul_df = pd.read_csv(rul_path, header=None, names=["RUL"])
                if 1 <= unit_id <= len(rul_df):
                    ground_truth_rul = int(rul_df.iloc[unit_id - 1]["RUL"])

            if ground_truth_rul is not None:
                computed_note = f"Ground-truth RUL for test unit {unit_id}: {ground_truth_rul} cycles."
            else:
                unit_train = train_df[train_df["unit_id"] == unit_id]
                max_cycle = int(unit_train["cycle"].max())
                computed_note = f"Training unit {unit_id} ran for {max_cycle} cycles (RUL=0 at EOL)."

        # --- Select top 5 sensors by absolute slope magnitude ---
        top5 = sorted(slopes.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
        top5_slopes = {s: abs(v) for s, v in top5}

        # --- Normalize slopes to 0-1 range ---
        slope_values = np.array(list(top5_slopes.values()), dtype=float)
        s_min, s_max = slope_values.min(), slope_values.max()
        if s_max - s_min > 0:
            normalized = (slope_values - s_min) / (s_max - s_min)
        else:
            normalized = np.zeros_like(slope_values)

        # --- Equal-weight degradation score ---
        degradation_score = float(np.mean(normalized))

        # --- Map score to risk tier ---
        risk_tier = "CRITICAL"
        estimated_rul_range = "<10 cycles"
        recommendation = "Immediate shutdown recommended. Perform emergency inspection now."
        for threshold, tier, rul_range, rec in RISK_TIERS:
            if degradation_score < threshold:
                risk_tier = tier
                estimated_rul_range = rul_range
                recommendation = rec
                break

        result = {
            "unit_id": unit_id,
            "risk_tier": risk_tier,
            "degradation_score": round(degradation_score, 4),
            "estimated_rul_range": estimated_rul_range,
            "recommendation": recommendation,
            "top_sensors_flagged": list(top5_slopes.keys()),
            "ground_truth_note": computed_note,
            "model_limitation": (
                "Heuristic model only. Not ML-trained. "
                "Results are approximations based on sensor slope magnitudes. "
                "Applicable to FD001 dataset only."
            ),
        }

        return json.dumps(result)
