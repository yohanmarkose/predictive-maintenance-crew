import os
import json
import pandas as pd
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")

COLUMNS = (
    ["unit_id", "cycle", "op_setting1", "op_setting2", "op_setting3"]
    + [f"sensor{i}" for i in range(1, 22)]
)

# Known low-variance / low-information sensors for FD001
LOW_VARIANCE_SENSORS = [
    "sensor1", "sensor5", "sensor6", "sensor10",
    "sensor16", "sensor18", "sensor19",
]


class DataCleaningInput(BaseModel):
    unit_id: int = Field(..., description="Engine unit ID to process from FD001 dataset")


class DataCleaningTool(BaseTool):
    name: str = "DataCleaningTool"
    description: str = (
        "Loads NASA CMAPSS FD001 training data for a given engine unit_id. "
        "Drops low-variance sensors, min-max normalizes remaining sensors, "
        "adds a RUL (Remaining Useful Life) column, and saves a cleaned CSV. "
        "Input: unit_id (int). Output: path to the saved CSV file."
    )
    args_schema: type[BaseModel] = DataCleaningInput

    def _run(self, unit_id: int) -> str:
        train_path = os.path.join(DATA_DIR, "train_FD001.txt")
        if not os.path.exists(train_path):
            return f"ERROR: Training data not found at {train_path}"

        df = pd.read_csv(train_path, sep=r"\s+", header=None, names=COLUMNS)

        if unit_id not in df["unit_id"].values:
            available = sorted(df["unit_id"].unique().tolist())
            return (
                f"ERROR: unit_id {unit_id} not found in dataset. "
                f"Available IDs: {available[:10]}{'...' if len(available) > 10 else ''}"
            )

        unit_df = df[df["unit_id"] == unit_id].copy().reset_index(drop=True)

        # Drop low-variance sensors
        sensor_cols = [c for c in COLUMNS if c.startswith("sensor")]
        keep_sensors = [s for s in sensor_cols if s not in LOW_VARIANCE_SENSORS]
        keep_cols = ["unit_id", "cycle", "op_setting1", "op_setting2", "op_setting3"] + keep_sensors
        unit_df = unit_df[keep_cols].copy()

        # Min-max normalize sensor readings per unit
        for col in keep_sensors:
            col_min = unit_df[col].min()
            col_max = unit_df[col].max()
            if col_max - col_min > 0:
                unit_df[col] = (unit_df[col] - col_min) / (col_max - col_min)
            else:
                unit_df[col] = 0.0

        # Add RUL column: RUL = max_cycle - current_cycle
        max_cycle = unit_df["cycle"].max()
        unit_df["RUL"] = max_cycle - unit_df["cycle"]

        os.makedirs(OUTPUTS_DIR, exist_ok=True)
        out_path = os.path.join(OUTPUTS_DIR, f"cleaned_{unit_id}.csv")
        unit_df.to_csv(out_path, index=False)

        return out_path
