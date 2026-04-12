import os
import json
from datetime import datetime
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

RISK_EMOJI = {
    "LOW RISK":      "🟢",
    "MODERATE RISK": "🟡",
    "HIGH RISK":     "🟠",
    "CRITICAL":      "🔴",
}


class ReportWriterInput(BaseModel):
    unit_id: int = Field(..., description="Engine unit ID to generate the maintenance report for")
    stats_json: str = Field(
        default="",
        description=(
            "The exact JSON string returned by StatsAnalysisTool. "
            "Must contain: stats_summary, anomaly_cycles, degradation_slopes, top5_degraded_sensors. "
            "Pass it verbatim — do not summarise or paraphrase it."
        ),
    )
    chart_paths: str = Field(
        default="",
        description=(
            "The exact JSON list string returned by VisualizationTool containing "
            "the absolute paths to the two saved PNG chart files. "
            "Pass it verbatim."
        ),
    )


class ReportWriterTool(BaseTool):
    name: str = "ReportWriterTool"
    description: str = (
        "Generates a full maintenance report for a given engine unit_id. "
        "Accepts the JSON output from StatsAnalysisTool (stats_json) and the JSON chart-path "
        "list from VisualizationTool (chart_paths) to build a report from the actual analysis "
        "results — no recomputation needed. "
        "Saves the report as both a plain-text (.txt) and Markdown (.md) file to /outputs/. "
        "The Markdown report embeds the visualisation charts as inline images. "
        "Input: unit_id (int), stats_json (str), chart_paths (str). "
        "Output: JSON with paths to both saved report files."
    )
    args_schema: type[BaseModel] = ReportWriterInput

    def _run(self, unit_id: int, stats_json: str = "", chart_paths: str = "") -> str:
        # --- Load cleaned CSV (still needed for total cycles and ground-truth RUL) ---
        csv_path = os.path.join(OUTPUTS_DIR, f"cleaned_{unit_id}.csv")
        if not os.path.exists(csv_path):
            return json.dumps({"error": f"Cleaned CSV not found at {csv_path}. Run DataCleaningTool first."})

        df = pd.read_csv(csv_path)
        sensor_cols = [c for c in df.columns if c.startswith("sensor")]
        if not sensor_cols:
            return json.dumps({"error": "No sensor columns found in cleaned CSV."})

        # --- Parse stats from StatsAnalysisTool JSON if provided ---
        parsed_stats = None
        if stats_json and stats_json.strip():
            try:
                parsed_stats = json.loads(stats_json)
            except (json.JSONDecodeError, ValueError):
                parsed_stats = None

        # --- Parse chart paths from VisualizationTool JSON if provided ---
        chart_list = []
        if chart_paths and chart_paths.strip():
            try:
                chart_list = json.loads(chart_paths)
                if not isinstance(chart_list, list):
                    chart_list = []
            except (json.JSONDecodeError, ValueError):
                chart_list = []

        # Fall back to default chart paths if not provided or unparseable
        if not chart_list:
            for name in [f"sensor_trends_{unit_id}.png", f"rul_curve_{unit_id}.png"]:
                p = os.path.join(OUTPUTS_DIR, name)
                if os.path.exists(p):
                    chart_list.append(p)

        # --- Build analysis results: use provided stats or fall back to CSV computation ---
        if parsed_stats:
            # Use the stats produced by StatsAnalysisTool directly
            top5_degraded_signed = parsed_stats.get("top5_degraded_sensors", {})
            anomaly_cycles       = parsed_stats.get("anomaly_cycles", [])
            slopes               = parsed_stats.get("degradation_slopes", {})
            stats_summary        = parsed_stats.get("stats_summary", {})

            # Rebuild per-sensor stat rows for the report table
            sensor_stats = {}
            for sensor in list(top5_degraded_signed.keys())[:5]:
                s = stats_summary.get(sensor, {})
                sensor_stats[sensor] = {
                    "mean":  s.get("mean",  round(float(df[sensor].mean()), 4) if sensor in df else 0),
                    "std":   s.get("std",   round(float(df[sensor].std()),  4) if sensor in df else 0),
                    "min":   s.get("min",   round(float(df[sensor].min()),  4) if sensor in df else 0),
                    "max":   s.get("max",   round(float(df[sensor].max()),  4) if sensor in df else 0),
                    "slope": slopes.get(sensor, top5_degraded_signed[sensor]),
                }

            # Degradation score from absolute top-5 slopes
            top5_abs = {s: abs(v) for s, v in top5_degraded_signed.items()}
        else:
            # Fallback: compute everything from the CSV
            cycles = df["cycle"].values
            slopes = {}
            for col in sensor_cols:
                coeffs = np.polyfit(cycles, df[col].values, 1)
                slopes[col] = float(coeffs[0])

            top5 = sorted(slopes.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
            top5_abs = {s: abs(v) for s, v in top5}

            sensor_stats = {}
            for sensor in top5_abs:
                sensor_stats[sensor] = {
                    "mean":  round(float(df[sensor].mean()), 4),
                    "std":   round(float(df[sensor].std()),  4),
                    "min":   round(float(df[sensor].min()),  4),
                    "max":   round(float(df[sensor].max()),  4),
                    "slope": round(slopes[sensor], 8),
                }

            z_scores = df[sensor_cols].apply(
                lambda col: (col - col.mean()) / col.std() if col.std() > 0 else col * 0
            )
            anomaly_cycles = df.loc[(z_scores.abs() > 3).any(axis=1), "cycle"].tolist()

        # Degradation score (always derived from top5_abs)
        slope_values = np.array(list(top5_abs.values()), dtype=float)
        s_min, s_max = slope_values.min(), slope_values.max()
        normalized = (slope_values - s_min) / (s_max - s_min) if s_max > s_min else np.zeros_like(slope_values)
        degradation_score = float(np.mean(normalized))

        # --- Risk tier ---
        risk_tier = "CRITICAL"
        estimated_rul_range = "<10 cycles"
        recommendation = "Immediate shutdown recommended. Perform emergency inspection now."
        for threshold, tier, rul_range, rec in RISK_TIERS:
            if degradation_score < threshold:
                risk_tier, estimated_rul_range, recommendation = tier, rul_range, rec
                break

        # --- Ground-truth RUL note ---
        ground_truth_rul = None
        ground_truth_note = f"Unit {unit_id} processed from training data."
        train_path = os.path.join(DATA_DIR, "train_FD001.txt")
        if os.path.exists(train_path):
            train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=TRAIN_COLUMNS)
            rul_path = os.path.join(DATA_DIR, "RUL_FD001.txt")
            if os.path.exists(rul_path):
                rul_df = pd.read_csv(rul_path, header=None, names=["RUL"])
                if 1 <= unit_id <= len(rul_df):
                    ground_truth_rul = int(rul_df.iloc[unit_id - 1]["RUL"])
            if ground_truth_rul is not None:
                ground_truth_note = f"Ground-truth RUL (test set): {ground_truth_rul} cycles"
            elif unit_id in train_df["unit_id"].values:
                max_cycle = int(train_df[train_df["unit_id"] == unit_id]["cycle"].max())
                ground_truth_note = f"Training unit ran for {max_cycle} cycles (RUL = 0 at EOL)"

        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        total_cycles = int(df["cycle"].max())
        emoji = RISK_EMOJI.get(risk_tier, "⚪")
        source_note = "StatsAnalysisTool output" if parsed_stats else "CSV recomputation (stats_json not provided)"

        # ── Markdown report ──────────────────────────────────────────────────
        md_lines = [
            f"# FailureGuard Maintenance Report",
            f"",
            f"| Field | Value |",
            f"|-------|-------|",
            f"| **Engine Unit** | {unit_id} |",
            f"| **Dataset** | NASA CMAPSS FD001 |",
            f"| **Report Generated** | {now} |",
            f"| **Total Cycles Observed** | {total_cycles} |",
            f"| **{ground_truth_note.split(':')[0]}** | {ground_truth_note.split(':', 1)[-1].strip()} |",
            f"| **Analysis Source** | {source_note} |",
            f"",
            f"---",
            f"",
            f"## {emoji} Risk Assessment",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| **Risk Tier** | **{risk_tier}** |",
            f"| **Degradation Score** | {degradation_score:.4f} / 1.0000 |",
            f"| **Estimated RUL Range** | {estimated_rul_range} |",
            f"",
            f"---",
            f"",
            f"## Top 5 Most Degraded Sensors",
            f"",
            f"| Rank | Sensor | Mean | Std | Min | Max | Slope |",
            f"|------|--------|------|-----|-----|-----|-------|",
        ]
        for rank, (sensor, stats) in enumerate(sensor_stats.items(), 1):
            md_lines.append(
                f"| {rank} | `{sensor}` | {stats['mean']} | {stats['std']} "
                f"| {stats['min']} | {stats['max']} | {stats['slope']:+.2e} |"
            )

        md_lines += [
            f"",
            f"---",
            f"",
            f"## Statistical Findings",
            f"",
            f"- **Anomalous cycles detected** (z-score > 3): "
            + (f"{len(anomaly_cycles)} cycles — {anomaly_cycles[:10]}{'...' if len(anomaly_cycles) > 10 else ''}"
               if anomaly_cycles else "None"),
            f"- **Sensors monitored**: {len(sensor_cols)} (after dropping low-variance sensors)",
            f"- **Top degraded sensor**: `{list(sensor_stats.keys())[0]}`",
            f"",
            f"---",
            f"",
            f"## Recommended Action",
            f"",
            f"> {recommendation}",
            f"",
            f"---",
            f"",
            f"## Visualisations",
            f"",
        ]

        # Embed charts as inline images using filenames relative to /outputs/
        if chart_list:
            for path in chart_list:
                filename = os.path.basename(path)
                if "sensor_trends" in filename:
                    md_lines += [
                        f"### Sensor Trends (Top 5 Degraded)",
                        f"",
                        f"![Top 5 Degraded Sensor Trends — Unit {unit_id}]({filename})",
                        f"",
                    ]
                elif "rul_curve" in filename:
                    md_lines += [
                        f"### Remaining Useful Life Curve",
                        f"",
                        f"![Remaining Useful Life (RUL) vs Cycle — Unit {unit_id}]({filename})",
                        f"",
                    ]
        else:
            md_lines.append("*No chart files found. Run VisualizationTool first.*")
            md_lines.append("")

        md_lines += [
            f"---",
            f"",
            f"*Generated by FailureGuard Crew · Heuristic model only — not ML-trained · FD001 dataset only*",
        ]
        md_content = "\n".join(md_lines)

        # ── Plain-text report ────────────────────────────────────────────────
        sep = "=" * 65
        txt_lines = [
            sep,
            f"  FAILUREGUARD MAINTENANCE REPORT",
            sep,
            f"  Engine Unit   : {unit_id}",
            f"  Dataset       : NASA CMAPSS FD001",
            f"  Generated     : {now}",
            f"  Total Cycles  : {total_cycles}",
            f"  {ground_truth_note}",
            f"  Analysis from : {source_note}",
            sep,
            f"",
            f"  RISK ASSESSMENT",
            f"  {'─' * 40}",
            f"  Risk Tier         : {risk_tier}",
            f"  Degradation Score : {degradation_score:.4f} / 1.0000",
            f"  Est. RUL Range    : {estimated_rul_range}",
            f"",
            f"  TOP 5 DEGRADED SENSORS",
            f"  {'─' * 40}",
        ]
        for rank, (sensor, stats) in enumerate(sensor_stats.items(), 1):
            txt_lines.append(
                f"  {rank}. {sensor:<12}  mean={stats['mean']:.4f}  "
                f"std={stats['std']:.4f}  slope={stats['slope']:+.2e}"
            )

        anomaly_str = f"{len(anomaly_cycles)} cycles" if anomaly_cycles else "None"
        txt_lines += [
            f"",
            f"  STATISTICAL FINDINGS",
            f"  {'─' * 40}",
            f"  Anomalous cycles (z-score > 3) : {anomaly_str}",
            f"  Sensors monitored              : {len(sensor_cols)}",
            f"",
            f"  RECOMMENDED ACTION",
            f"  {'─' * 40}",
            f"  {recommendation}",
            f"",
            f"  CHARTS",
            f"  {'─' * 40}",
        ]
        if chart_list:
            for path in chart_list:
                txt_lines.append(f"  {path}")
        else:
            txt_lines.append("  No chart files found.")

        txt_lines += [
            f"",
            sep,
            f"  Heuristic model only. Not ML-trained. FD001 dataset only.",
            sep,
        ]
        txt_content = "\n".join(txt_lines)

        # --- Save both files ---
        os.makedirs(OUTPUTS_DIR, exist_ok=True)
        txt_path = os.path.join(OUTPUTS_DIR, f"report_{unit_id}.txt")
        md_path  = os.path.join(OUTPUTS_DIR, f"report_{unit_id}.md")

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(txt_content)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        return json.dumps({
            "txt_report": txt_path,
            "md_report":  md_path,
            "risk_tier": risk_tier,
            "degradation_score": round(degradation_score, 4),
            "estimated_rul_range": estimated_rul_range,
        })
