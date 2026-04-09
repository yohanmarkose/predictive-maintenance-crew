import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — no display
import matplotlib.pyplot as plt
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")


class VisualizationInput(BaseModel):
    unit_id: int = Field(..., description="Engine unit ID to generate charts for")


class VisualizationTool(BaseTool):
    name: str = "VisualizationTool"
    description: str = (
        "Loads the cleaned sensor CSV for a given engine unit_id and generates "
        "two charts saved to /outputs/: "
        "(1) sensor_trends_{unit_id}.png — line plot of the top 5 degraded sensors over cycles, "
        "(2) rul_curve_{unit_id}.png — RUL vs cycle curve. "
        "Input: unit_id (int). Output: JSON list of saved file paths."
    )
    args_schema: type[BaseModel] = VisualizationInput

    def _run(self, unit_id: int) -> str:
        csv_path = os.path.join(OUTPUTS_DIR, f"cleaned_{unit_id}.csv")
        if not os.path.exists(csv_path):
            return f"ERROR: Cleaned CSV not found at {csv_path}. Run DataCleaningTool first."

        df = pd.read_csv(csv_path)
        sensor_cols = [c for c in df.columns if c.startswith("sensor")]
        os.makedirs(OUTPUTS_DIR, exist_ok=True)
        saved_paths = []

        # --- Identify top 5 degraded sensors by absolute polyfit slope ---
        cycles = df["cycle"].values
        slopes = {}
        for col in sensor_cols:
            coeffs = np.polyfit(cycles, df[col].values, 1)
            slopes[col] = abs(float(coeffs[0]))

        top5 = sorted(slopes.items(), key=lambda x: x[1], reverse=True)[:5]
        top5_sensors = [s for s, _ in top5]

        # --- Chart 1: Sensor Trends for top 5 degraded sensors ---
        fig, ax = plt.subplots(figsize=(12, 6))
        for sensor in top5_sensors:
            ax.plot(df["cycle"], df[sensor], label=sensor, linewidth=1.5)
        ax.set_title(f"Top 5 Degraded Sensor Trends — Unit {unit_id}", fontsize=14)
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Normalized Sensor Value")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        trend_path = os.path.join(OUTPUTS_DIR, f"sensor_trends_{unit_id}.png")
        fig.savefig(trend_path, dpi=150)
        plt.close(fig)
        saved_paths.append(trend_path)

        # --- Chart 2: RUL vs Cycle ---
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(df["cycle"], df["RUL"], color="crimson", linewidth=2, label="RUL")
        ax.fill_between(df["cycle"], df["RUL"], alpha=0.15, color="crimson")
        ax.set_title(f"Remaining Useful Life (RUL) vs Cycle — Unit {unit_id}", fontsize=14)
        ax.set_xlabel("Cycle")
        ax.set_ylabel("RUL (cycles remaining)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        rul_path = os.path.join(OUTPUTS_DIR, f"rul_curve_{unit_id}.png")
        fig.savefig(rul_path, dpi=150)
        plt.close(fig)
        saved_paths.append(rul_path)

        return json.dumps(saved_paths)
