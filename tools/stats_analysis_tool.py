import os
import json
import numpy as np
import pandas as pd
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")


class StatsAnalysisInput(BaseModel):
    unit_id: int = Field(..., description="Engine unit ID whose cleaned CSV will be analyzed")


class StatsAnalysisTool(BaseTool):
    name: str = "StatsAnalysisTool"
    description: str = (
        "Loads the cleaned sensor CSV for a given engine unit_id and performs "
        "statistical analysis: descriptive stats per sensor, anomaly detection "
        "(z-score > 3), degradation slope per sensor (polyfit), and top 5 most "
        "degraded sensors. Input: unit_id (int). "
        "Output: JSON string with stats_summary, anomaly_cycles, top5_degraded_sensors."
    )
    args_schema: type[BaseModel] = StatsAnalysisInput

    def _run(self, unit_id: int) -> str:
        csv_path = os.path.join(OUTPUTS_DIR, f"cleaned_{unit_id}.csv")
        if not os.path.exists(csv_path):
            return f"ERROR: Cleaned CSV not found at {csv_path}. Run DataCleaningTool first."

        df = pd.read_csv(csv_path)
        sensor_cols = [c for c in df.columns if c.startswith("sensor")]

        if not sensor_cols:
            return "ERROR: No sensor columns found in cleaned CSV."

        # --- Descriptive statistics ---
        stats_summary = {}
        for col in sensor_cols:
            stats_summary[col] = {
                "mean": round(float(df[col].mean()), 6),
                "std": round(float(df[col].std()), 6),
                "min": round(float(df[col].min()), 6),
                "max": round(float(df[col].max()), 6),
            }

        # --- Anomaly detection: cycles where any sensor z-score > 3 ---
        z_scores = df[sensor_cols].apply(
            lambda col: (col - col.mean()) / col.std() if col.std() > 0 else col * 0
        )
        anomaly_mask = (z_scores.abs() > 3).any(axis=1)
        anomaly_cycles = df.loc[anomaly_mask, "cycle"].tolist()

        # --- Degradation slope per sensor (polyfit degree=1) ---
        cycles = df["cycle"].values
        slopes = {}
        for col in sensor_cols:
            coeffs = np.polyfit(cycles, df[col].values, 1)
            slopes[col] = round(float(coeffs[0]), 8)  # slope (degree-1 coefficient)

        # Top 5 most degraded: largest absolute slope
        top5 = sorted(slopes.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
        top5_degraded = {sensor: slope for sensor, slope in top5}

        result = {
            "unit_id": unit_id,
            "stats_summary": stats_summary,
            "anomaly_cycles": anomaly_cycles,
            "degradation_slopes": slopes,
            "top5_degraded_sensors": top5_degraded,
        }

        return json.dumps(result)
