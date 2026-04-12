# FailureGuard: A Multi-Agent Predictive Maintenance System
## Comprehensive Technical Report

**System:** FailureGuard Crew  
**Dataset:** NASA CMAPSS FD001 (Turbofan Engine Degradation Simulation)  
**Framework:** CrewAI + Python  
**LLM Backends:** Anthropic Claude Haiku 4.5 / OpenAI GPT-4o-mini

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Agent Roles and Responsibilities](#2-agent-roles-and-responsibilities)
3. [Tool Integration and Functionality](#3-tool-integration-and-functionality)
4. [Custom Tool Implementation](#4-custom-tool-implementation)
5. [Challenges and Solutions](#5-challenges-and-solutions)
6. [System Performance and Limitations](#6-system-performance-and-limitations)

---

## 1. System Architecture

### 1.1 High-Level Overview

FailureGuard is a multi-agent predictive maintenance system that analyzes NASA CMAPSS FD001 turbofan engine sensor data. A user provides a target engine unit ID via the CLI, and three specialized AI agents execute a sequential analysis pipeline — cleaning the raw sensor data, performing statistical analysis, and generating a structured maintenance report with a risk assessment.

### 1.2 Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER / CLI ENTRY POINT                       │
│                  python main.py --unit_id <N>                       │
└─────────────────────────────┬───────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                           main.py                                   │
│  • Load .env (API keys)                                             │
│  • Validate data files (train_FD001.txt, test_FD001.txt,           │
│    RUL_FD001.txt)                                                   │
│  • Validate LLM API key (Anthropic or OpenAI)                       │
│  • Create /outputs/ directory                                       │
│  • Call build_crew(unit_id) → crew.kickoff()                        │
└─────────────────────────────┬───────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                           crew.py                                   │
│  Crew(process=Process.sequential, verbose=True)                     │
│  Agents: [data_cleaning_agent, statistical_analyst,                 │
│           maintenance_report_agent]                                 │
└──────────┬──────────────────┬──────────────────┬────────────────────┘
           │                  │                  │
           ▼                  ▼                  ▼
┌──────────────────┐ ┌──────────────────┐ ┌────────────────────────┐
│     TASK 1       │ │     TASK 2       │ │        TASK 3          │
│  Data Cleaning   │→│  Statistical     │→│  Maintenance Report    │
│                  │ │  Analysis        │ │                        │
│ Agent:           │ │ Agent:           │ │ Agent:                 │
│  data_cleaning   │ │  statistical     │ │  maintenance_report    │
│  _agent          │ │  _analyst        │ │  _agent                │
│                  │ │                  │ │                        │
│ Tool:            │ │ Tools:           │ │ Tools:                 │
│  DataCleaning    │ │  StatsAnalysis   │ │  RULEstimator          │
│  Tool            │ │  Tool            │ │  Tool                  │
│                  │ │  Visualization   │ │  ReportWriter          │
│                  │ │  Tool            │ │  Tool                  │
│                  │ │                  │ │                        │
│ Output:          │ │ Output:          │ │ Output:                │
│  cleaned_{N}.csv │ │  stats JSON      │ │  report_{N}.txt        │
│                  │ │  sensor_trends   │ │  report_{N}.md         │
│                  │ │  _{N}.png        │ │                        │
│                  │ │  rul_curve_{N}   │ │                        │
│                  │ │  .png            │ │                        │
└──────────────────┘ └──────────────────┘ └────────────────────────┘
           │                  │                  │
           └──────────────────┴──────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        /outputs/ Directory                          │
│  cleaned_{unit_id}.csv        — Cleaned & normalized sensor data    │
│  sensor_trends_{unit_id}.png  — Top 5 degraded sensors chart        │
│  rul_curve_{unit_id}.png      — RUL vs cycles chart                 │
│  report_{unit_id}.txt         — Plain-text maintenance report       │
│  report_{unit_id}.md          — Markdown maintenance report         │
└─────────────────────────────────────────────────────────────────────┘
```

### 1.3 LLM Selection Logic

```
agents.py → get_llm()
    │
    ├─ ANTHROPIC_API_KEY set? → LLM("claude-haiku-4-5-20251001")
    │
    └─ else                  → LLM("gpt-4o-mini")
```

The system prioritizes Anthropic Claude Haiku 4.5 when available, falling back to OpenAI GPT-4o-mini. Both backends are accessed through CrewAI's `LLM` abstraction, meaning the agent logic is fully backend-agnostic.

### 1.4 File Structure

```
failureguard/
├── main.py                     # Entry point, CLI, startup validation
├── agents.py                   # Agent definitions and LLM config
├── tasks.py                    # Task definitions with context dependencies
├── crew.py                     # Crew assembly and process config
├── tools/
│   ├── __init__.py             # Package exports
│   ├── data_cleaning_tool.py   # Load, clean, normalize sensor data
│   ├── stats_analysis_tool.py  # Descriptive stats, anomaly detection, slopes
│   ├── visualization_tool.py   # PNG chart generation
│   ├── rul_estimator_tool.py   # Heuristic RUL estimation and risk tiering
│   └── report_writer_tool.py   # Plain-text and Markdown report generation
├── data/
│   ├── train_FD001.txt         # NASA CMAPSS FD001 training data (20,631 rows)
│   ├── test_FD001.txt          # NASA CMAPSS FD001 test data
│   └── RUL_FD001.txt           # Ground-truth RUL for test units
├── outputs/                    # Generated artifacts (created at runtime)
├── requirements.txt
└── .env
```

### 1.5 Data Flow Chain

```
/data/train_FD001.txt
        │
        │  DataCleaningTool
        │  (filter → drop sensors → normalize → add RUL)
        ▼
/outputs/cleaned_{N}.csv
        │
        ├──────────────────────────────────┐
        │  StatsAnalysisTool               │  VisualizationTool
        │  (stats, anomalies, slopes)      │  (sensor trends chart, RUL chart)
        ▼                                  ▼
   stats JSON ──────────────────► sensor_trends_{N}.png
   (top5, anomalies,               rul_curve_{N}.png
    slopes, summary)                       │
        │                                  │
        └──────────────┬───────────────────┘
                       │  stats_json + chart_paths
                       ▼  (passed by Task 3 agent from Task 2 context)
              RULEstimatorTool + ReportWriterTool
              (risk tier, report with embedded images)
                       │
                       ▼
            /outputs/report_{N}.txt
            /outputs/report_{N}.md  (charts embedded as inline images)
```

---

## 2. Agent Roles and Responsibilities

FailureGuard defines four agents in `agents.py`. Three are active crew members executing tasks; one (the Controller) is defined as an architectural authority but excluded from the sequential crew to allow the `Process.sequential` mechanism to handle task ordering directly.

### 2.1 Controller Agent (Maintenance Analysis Orchestrator)

| Attribute | Value |
|-----------|-------|
| **Role** | Maintenance Analysis Orchestrator |
| **Allow Delegation** | True |
| **Tools** | None |
| **Crew Member** | No (defined but not added to crew) |

**Goal:** Receive the engine unit ID from the user, delegate tasks to all specialist agents in sequence, handle errors (invalid unit ID, missing data), and return the final maintenance report path.

**Backstory:** A senior systems engineer overseeing predictive maintenance operations for a fleet of turbofan engines. Coordinates a team of data specialists and analysts. Does not perform analysis directly — orchestrates and reviews.

**Architectural Role:** The Controller is intentionally excluded from the active `Crew` because CrewAI's `Process.sequential` already enforces task ordering and context passing. Keeping the Controller defined but passive allows it to inform the goal and backstory framing of the other agents without introducing ambiguity about who owns each task. `allow_delegation=True` is set in case future iterations use a hierarchical process.

---

### 2.2 Data Cleaning Agent (Sensor Data Engineer)

| Attribute | Value |
|-----------|-------|
| **Role** | Sensor Data Engineer |
| **Allow Delegation** | False |
| **Tools** | `DataCleaningTool` |
| **Crew Member** | Yes (Task 1) |

**Goal:** Load raw CMAPSS sensor data for a given `unit_id`, drop low-variance sensors, normalize sensor readings, compute RUL labels for each cycle, and save the cleaned dataset as a CSV file.

**Backstory:** A sensor data engineer specializing in turbofan engine telemetry who knows which sensors carry meaningful signal versus noise in the FD001 dataset and is expert at preparing clean, analysis-ready datasets.

**Responsibilities:**
- Invoke `DataCleaningTool` with the target `unit_id`
- Ensure the output CSV is saved to `/outputs/cleaned_{unit_id}.csv` before downstream tasks begin
- Handle errors from invalid unit IDs or missing data files by reporting them clearly

**Why delegation is disabled:** This agent has a deterministic, single-tool job. Allowing delegation would create unnecessary LLM calls and risk the agent handing off a task it is best positioned to handle directly.

---

### 2.3 Statistical Analyst (Failure Pattern Analyst)

| Attribute | Value |
|-----------|-------|
| **Role** | Failure Pattern Analyst |
| **Allow Delegation** | False |
| **Tools** | `StatsAnalysisTool`, `VisualizationTool` |
| **Crew Member** | Yes (Task 2) |

**Goal:** Run statistical analysis on cleaned sensor data — compute descriptive stats, detect anomalous sensor readings (z-score > 3), calculate degradation trend (linear slope per sensor over cycles), identify the top 5 most degraded sensors, and generate sensor trend and RUL curve charts.

**Backstory:** A data scientist specializing in machinery health monitoring and failure pattern detection who excels at extracting degradation signals from multivariate time-series sensor data and communicating findings through clear visualizations.

**Responsibilities:**
- Call `StatsAnalysisTool` to extract descriptive statistics, anomaly cycles, and degradation slopes
- Call `VisualizationTool` to generate two PNG charts: top-5 sensor trends and RUL curve
- Return a combined JSON output with all statistics and saved chart paths
- Receive Task 1 context (the cleaned CSV path) to confirm data availability

**Why two tools:** The separation of statistical computation from visualization keeps each tool single-responsibility and independently testable. The agent decides which tool to call first and how to sequence them based on LLM reasoning over the task description.

---

### 2.4 Maintenance Report Agent (Maintenance Report Specialist)

| Attribute | Value |
|-----------|-------|
| **Role** | Maintenance Report Specialist |
| **Allow Delegation** | False |
| **Tools** | `RULEstimatorTool`, `ReportWriterTool` |
| **Crew Member** | Yes (Task 3) |

**Goal:** Call `RULEstimatorTool` with only the `unit_id` to get the full risk assessment, then generate a structured plain-text maintenance report with failure risk level, key findings from prior analysis, and recommended action, saved to `/outputs/report_{unit_id}.txt`.

**Backstory:** A maintenance engineering specialist who translates complex sensor analytics into clear, actionable maintenance reports for operations teams. Reports must be precise, structured, and immediately actionable.

**Responsibilities:**

- Extract the `StatsAnalysisTool` JSON string and the `VisualizationTool` chart-paths JSON list from Task 2's output (available via task context)
- Call `ReportWriterTool` with `unit_id`, `stats_json`, and `chart_paths` so the report is built from the actual Task 2 results rather than recomputed independently
- The resulting Markdown report embeds both PNG charts as inline images using relative filenames

**Context dependency:** Task 3 declares `context=[task1_clean, task2_analyze]`, giving this agent access to the full pipeline history. The Task 3 description explicitly tells the agent which JSON strings to locate in the Task 2 output and how to pass them verbatim to `ReportWriterTool`.

---

### 2.5 Agent Interaction Summary

```
                    ┌─────────────────────┐
                    │   Controller Agent  │
                    │  (defined, passive) │
                    └─────────────────────┘
                              │ (frames goal context)
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│ Data Cleaning    │ │  Statistical     │ │  Maintenance     │
│    Agent         │─▶   Analyst        │─▶  Report Agent    │
│  (Task 1)        │ │  (Task 2)        │ │  (Task 3)        │
└──────────────────┘ └──────────────────┘ └──────────────────┘
     context: none      context: task1      context: task1+task2
```

Agents do not communicate directly. Context is passed through CrewAI's task dependency mechanism: each downstream task receives the string outputs of upstream tasks as additional context in its system prompt, allowing the LLM to reason about what has already been accomplished.

---

## 3. Tool Integration and Functionality

### 3.1 Tool Architecture Pattern

All five custom tools follow the same CrewAI `BaseTool` pattern:

```python
class SomeTool(BaseTool):
    name: str = "SomeTool"
    description: str = "..."          # Read by agent LLM to decide when to call
    args_schema: type[BaseModel] = SomeInput  # Pydantic schema for input validation

    def _run(self, unit_id: int) -> str:
        # Core logic
        return json.dumps(result)     # Always return a string (JSON or plain text)
```

**Input validation** is handled by Pydantic schemas — CrewAI automatically validates arguments before calling `_run()`, rejecting calls with missing or wrong-typed parameters.

**Output format** is always a string. Tools that return structured data use `json.dumps()`, which the downstream agent LLM can parse and reason about. This design choice keeps the tools stateless and composable.

### 3.2 Tool-to-Agent Assignment

| Tool | Assigned Agent | Task |
|------|---------------|------|
| `DataCleaningTool` | Data Cleaning Agent | Task 1 |
| `StatsAnalysisTool` | Statistical Analyst | Task 2 |
| `VisualizationTool` | Statistical Analyst | Task 2 |
| `RULEstimatorTool` | Maintenance Report Agent | Task 3 |
| `ReportWriterTool` | Maintenance Report Agent | Task 3 |

### 3.3 Tool Invocation Flow

When an agent's LLM decides to call a tool:

1. The LLM generates a structured tool-call in the format expected by CrewAI
2. CrewAI intercepts the call and validates arguments against the tool's `args_schema`
3. CrewAI calls `tool._run(unit_id=N)`
4. The tool executes its logic (file I/O, computation, chart generation)
5. The tool returns a string result
6. CrewAI injects the result back into the agent's LLM context
7. The agent continues reasoning with the tool output available

### 3.4 Sequential Dependency Chain

The five tools form an implicit dependency chain:

```
DataCleaningTool
    └── produces: /outputs/cleaned_{N}.csv
         ├── StatsAnalysisTool (reads CSV)
         │       └── produces: stats JSON   ──────────────────────┐
         ├── VisualizationTool (reads CSV)                        │ passed as
         │       └── produces: PNG charts   ──────────────────────┤ stats_json +
         ├── RULEstimatorTool (reads CSV)                         │ chart_paths
         │       └── produces: risk assessment JSON               │
         └── ReportWriterTool (reads CSV for ground-truth RUL; ◄──┘
                 uses stats_json + chart_paths for all analysis)
                 └── produces: .txt and .md reports
                               (Markdown embeds charts as images)
```

All tools after Task 1 depend on the cleaned CSV existing. If `DataCleaningTool` fails or has not been run, any downstream tool that tries to read `cleaned_{N}.csv` will return an error message indicating that `DataCleaningTool` must be run first.

### 3.5 Error Propagation

Tools return error strings rather than raising exceptions:

```python
if not os.path.exists(csv_path):
    return f"ERROR: Cleaned CSV not found at {csv_path}. Run DataCleaningTool first."
```

This allows the agent's LLM to receive the error message and potentially reason about how to respond (e.g., re-call the cleaning tool or report failure to the user). CrewAI surfaces these errors in the verbose agent output.

---

## 4. Custom Tool Implementation

### 4.1 DataCleaningTool

**File:** `tools/data_cleaning_tool.py`  
**Purpose:** Load raw NASA CMAPSS FD001 training data for a specific engine unit, prepare it for analysis.

**Implementation Details:**

The raw dataset has 25 space-delimited columns with no header: `unit_id`, `cycle`, three operating settings, and 21 sensor readings (sensor1–sensor21). The tool assigns these column names at load time:

```python
COLUMNS = (
    ["unit_id", "cycle", "op_setting1", "op_setting2", "op_setting3"]
    + [f"sensor{i}" for i in range(1, 22)]
)
df = pd.read_csv(train_path, sep=r"\s+", header=None, names=COLUMNS)
```

**Low-Variance Sensor Removal:** Seven sensors are dropped as domain knowledge dictates they carry minimal diagnostic information for the FD001 condition (single operating condition, single fault mode):

```python
LOW_VARIANCE_SENSORS = [
    "sensor1", "sensor5", "sensor6", "sensor10",
    "sensor16", "sensor18", "sensor19",
]
```

This leaves 14 informative sensors for downstream analysis.

**Min-Max Normalization:** Each remaining sensor is scaled to [0, 1] per unit:

```python
unit_df[col] = (unit_df[col] - col_min) / (col_max - col_min)
```

Zero-variance columns (where `col_max == col_min`) are set to `0.0` rather than raising a division error.

**RUL Label Computation:** The ground-truth RUL for training data is the number of cycles remaining until end-of-life, which equals `max_cycle - current_cycle` since the training data runs each engine to failure:

```python
max_cycle = unit_df["cycle"].max()
unit_df["RUL"] = max_cycle - unit_df["cycle"]
```

**Output:** The cleaned DataFrame is saved as `/outputs/cleaned_{unit_id}.csv`. The tool returns the absolute file path as a string.

---

### 4.2 StatsAnalysisTool

**File:** `tools/stats_analysis_tool.py`  
**Purpose:** Perform three forms of statistical analysis on the cleaned sensor data.

**Descriptive Statistics:** For each sensor column, compute mean, standard deviation, minimum, and maximum, rounded to 6 decimal places.

**Anomaly Detection (Z-Score Method):**

```python
z_scores = df[sensor_cols].apply(
    lambda col: (col - col.mean()) / col.std() if col.std() > 0 else col * 0
)
anomaly_mask = (z_scores.abs() > 3).any(axis=1)
anomaly_cycles = df.loc[anomaly_mask, "cycle"].tolist()
```

A cycle is flagged as anomalous if *any* sensor reading in that cycle exceeds 3 standard deviations from its mean. The threshold of 3σ follows the empirical rule (99.7% of normally distributed data lies within ±3σ), identifying statistically rare readings.

**Degradation Slope Calculation:**

```python
coeffs = np.polyfit(cycles, df[col].values, 1)
slopes[col] = round(float(coeffs[0]), 8)
```

A first-degree polynomial fit (linear regression) is applied to each sensor's normalized readings over cycles. The slope (degree-1 coefficient) represents the sensor's rate of change per cycle — a proxy for degradation rate.

**Top 5 Degraded Sensors:** Sensors are ranked by the *absolute value* of their slope, not the signed slope, because both increasing and decreasing trends can indicate degradation depending on the sensor type.

**Output:** A JSON string containing `unit_id`, `stats_summary`, `anomaly_cycles`, `degradation_slopes`, and `top5_degraded_sensors`.

---

### 4.3 VisualizationTool

**File:** `tools/visualization_tool.py`  
**Purpose:** Generate two diagnostic PNG charts.

**Backend Selection:**

```python
import matplotlib
matplotlib.use("Agg")
```

The `Agg` (Anti-Grain Geometry) backend renders to files without requiring a display server. This is critical for headless execution environments (servers, containers, CI pipelines) where `TkAgg` or `QtAgg` would fail with a `DISPLAY` error.

**Chart 1 — Sensor Trends:**

The tool independently recomputes degradation slopes (mirroring `StatsAnalysisTool`) to identify the top 5 degraded sensors, then plots each as a separate line over the engine's operational cycles:

```python
fig, ax = plt.subplots(figsize=(12, 6))
for sensor in top5_sensors:
    ax.plot(df["cycle"], df[sensor], label=sensor, linewidth=1.5)
```

This separation of computation means `VisualizationTool` can be called independently of `StatsAnalysisTool` without depending on the other tool's output.

**Chart 2 — RUL Curve:**

```python
ax.plot(df["cycle"], df["RUL"], color="crimson", linewidth=2, label="RUL")
ax.fill_between(df["cycle"], df["RUL"], alpha=0.15, color="crimson")
```

The area fill (alpha=0.15) provides a visual indication of remaining capacity. Both charts are saved at 150 DPI for a balance between file size and print quality.

**Output:** A JSON list of two absolute file paths (sensor trends chart, RUL curve chart).

---

### 4.4 RULEstimatorTool

**File:** `tools/rul_estimator_tool.py`  
**Purpose:** Produce a heuristic Remaining Useful Life estimate and map it to a risk tier.

This is the system's core analytical tool. The estimation algorithm is entirely heuristic — no machine learning model is trained or loaded.

**Algorithm:**

1. Load cleaned CSV, extract sensor columns
2. Compute linear slope per sensor via `np.polyfit`
3. Select top 5 sensors by absolute slope magnitude
4. Normalize those 5 slopes to [0, 1]:

```python
normalized = (slope_values - s_min) / (s_max - s_min)
```

5. Compute degradation score as the arithmetic mean of normalized slopes:

```python
degradation_score = float(np.mean(normalized))
```

6. Map score to risk tier via threshold lookup:

```python
RISK_TIERS = [
    (0.2,  "LOW RISK",      ">100 cycles",  "Continue normal operations..."),
    (0.5,  "MODERATE RISK", "50-100 cycles","Increase monitoring frequency..."),
    (0.8,  "HIGH RISK",     "10-50 cycles", "Prioritize maintenance..."),
    (1.01, "CRITICAL",      "<10 cycles",   "Immediate shutdown recommended..."),
]
```

**Ground-Truth Integration:** The tool reads `RUL_FD001.txt` to retrieve the actual RUL for test units (1-indexed). This ground truth is included as a note in the output for comparison — it is not used in the estimation itself, preserving the heuristic's independence.

**Transparency:** The output JSON explicitly includes a `model_limitation` field:

```json
"model_limitation": "Heuristic model only. Not ML-trained. Results are approximations based on sensor slope magnitudes. Applicable to FD001 dataset only."
```

This ensures the maintenance report agent and any downstream reader understand the bounds of the estimate.

**Output:** A JSON object with `unit_id`, `risk_tier`, `degradation_score`, `estimated_rul_range`, `recommendation`, `top_sensors_flagged`, `ground_truth_note`, and `model_limitation`.

---

### 4.5 ReportWriterTool

**File:** `tools/report_writer_tool.py`  
**Purpose:** Consume the results produced by Task 2 (stats JSON + chart paths) and generate structured maintenance reports in both plain-text and Markdown formats, with charts embedded as inline images in the Markdown output.

**Input Schema:**

```python
class ReportWriterInput(BaseModel):
    unit_id:     int = Field(...)          # Engine unit ID
    stats_json:  str = Field(default="")  # Verbatim JSON from StatsAnalysisTool
    chart_paths: str = Field(default="")  # Verbatim JSON list from VisualizationTool
```

Both `stats_json` and `chart_paths` default to `""` so the tool degrades gracefully if the agent fails to pass them, falling back to recomputing from the cleaned CSV.

**Stats consumption logic:**

When `stats_json` is provided and valid, the tool parses it and uses the already-computed values directly — no `polyfit`, no z-score pass, no recomputation:

```python
parsed_stats = json.loads(stats_json)

top5_degraded_signed = parsed_stats["top5_degraded_sensors"]  # from StatsAnalysisTool
anomaly_cycles       = parsed_stats["anomaly_cycles"]
slopes               = parsed_stats["degradation_slopes"]
stats_summary        = parsed_stats["stats_summary"]          # per-sensor mean/std/min/max
```

The degradation score is still computed here from the top-5 absolute slopes (same algorithm as `RULEstimatorTool`), so the risk tier is always consistent with the sensor data.

**Chart embedding (Markdown):**

Chart paths from `VisualizationTool` are absolute paths. The tool extracts just the filename with `os.path.basename()` for the image reference, since both the `.md` report and the `.png` files are saved in the same `outputs/` directory — making relative resolution correct when the Markdown is opened or rendered from that folder:

```python
filename = os.path.basename(path)   # e.g. "sensor_trends_42.png"
md_lines.append(f"![Top 5 Degraded Sensor Trends — Unit {unit_id}]({filename})")
```

This produces inline image blocks in the Markdown output:

```markdown
## Visualizations

### Sensor Trends (Top 5 Degraded)
![Top 5 Degraded Sensor Trends — Unit 42](sensor_trends_42.png)

### Remaining Useful Life Curve
![Remaining Useful Life (RUL) vs Cycle — Unit 42](rul_curve_42.png)
```

If no chart paths are provided, the tool falls back to checking the default filenames in `outputs/` and, if still absent, inserts a plain note.

**Report metadata:**

The Markdown report includes an `Analysis Source` field in the header table, indicating whether the report was built from `StatsAnalysisTool output` (the normal path) or `CSV recomputation (stats_json not provided)` (the fallback). This makes the provenance of each report explicit.

**Plain-Text Report Format:**

```text
=================================================================
  FAILUREGUARD MAINTENANCE REPORT
=================================================================
  Engine Unit   : 42
  Dataset       : NASA CMAPSS FD001
  Generated     : 2026-04-11 21:33
  Total Cycles  : 196
  Ground-truth RUL (test set): 10 cycles
  Analysis from : StatsAnalysisTool output
=================================================================

  RISK ASSESSMENT
  ────────────────────────────────────────
  Risk Tier         : HIGH RISK
  Degradation Score : 0.5808 / 1.0000
  Est. RUL Range    : 10-50 cycles

  TOP 5 DEGRADED SENSORS
  ────────────────────────────────────────
  1. sensor11       mean=0.4382  std=0.2195  slope=+3.28e-03
  ...
```

**Dual-Format Rationale:** Plain text is immediately readable in terminals and suitable for operations teams who may not render Markdown. The Markdown version is suited for documentation systems, GitHub, Jupyter notebooks, and team knowledge bases — and now embeds the diagnostic charts directly so the report is fully self-contained.

**Output:** A JSON object with `txt_report`, `md_report`, `risk_tier`, `degradation_score`, and `estimated_rul_range`.

---

## 5. Challenges and Solutions

### 5.1 Challenge: Agents Calling the Wrong Tool or Skipping Steps

**Problem:** In early testing, the Statistical Analyst agent sometimes skipped calling `VisualizationTool` and reported only the stats JSON, treating visualization as optional. Similarly, the Maintenance Report agent sometimes called only `ReportWriterTool` without first calling `RULEstimatorTool`, missing the risk assessment step.

**Solution:** Task descriptions were made explicitly directive, naming each tool and the expected output format:

```python
task2_analyze = Task(
    description=(
        f"Analyze cleaned sensor data for unit {unit_id}. "
        "Use StatsAnalysisTool to compute descriptive stats, detect anomalies, "
        "and calculate degradation slopes for all sensors. "
        "Then use VisualizationTool to generate and save sensor trend and RUL curve charts. "
        "Return the full JSON stats summary and the list of saved chart paths."
    ),
    expected_output=(
        f"JSON stats summary string containing stats_summary, anomaly_cycles, "
        f"degradation_slopes, and top5_degraded_sensors for unit {unit_id}, "
        f"plus a list of saved chart file paths."
    ),
    ...
)
```

The `expected_output` field further constrains the LLM's response format, reducing the chance of incomplete outputs.

---

### 5.2 Challenge: Tool Input Schema Ambiguity

**Problem:** CrewAI passes tool arguments as LLM-generated text. Without strict input schemas, the LLM sometimes passed string representations of integers (`"1"` instead of `1`) or nested dictionaries, causing `_run()` to fail silently or raise type errors.

**Solution:** Pydantic `BaseModel` schemas with explicit type annotations were used for every tool:

```python
class DataCleaningInput(BaseModel):
    unit_id: int = Field(..., description="Engine unit ID to process from FD001 dataset")
```

CrewAI validates and coerces the LLM's argument against this schema before calling `_run()`. The `description` field in each `Field()` is also exposed to the LLM as a hint about expected input, reducing misuse.





### 5.3 Challenge: ReportWriterTool Was Completely Independent of the Stats Agent

**Problem:** The original `ReportWriterTool` re-implemented the full analysis pipeline internally — recomputing slopes, z-scores, anomaly cycles, and descriptive stats from the cleaned CSV from scratch. This made `StatsAnalysisTool` and `VisualizationTool` entirely redundant to the final report: the report could have been generated without Task 2 ever running. Similarly, the generated Markdown report only listed chart file paths in a table rather than embedding the images, so the visualizations were never visible inside the report itself.

**Solution:** Two coordinated changes were made:

1. **`ReportWriterInput` schema extended** — two optional string fields were added:

```python
stats_json:  str = Field(default="")  # verbatim JSON from StatsAnalysisTool
chart_paths: str = Field(default="")  # verbatim JSON list from VisualizationTool
```

When provided, the tool parses `stats_json` and reads `top5_degraded_sensors`, `anomaly_cycles`, `degradation_slopes`, and `stats_summary` directly from it instead of recomputing. Charts from `chart_paths` are embedded as inline Markdown images using relative filenames.

1. **Task 3 description updated** — the agent is now explicitly instructed to locate the `StatsAnalysisTool` JSON (identifiable by its `{"unit_id"` prefix) and the `VisualizationTool` path list (identifiable as a JSON array starting with `[`) in the Task 2 context, and pass them verbatim to `ReportWriterTool`. Both fields default to `""`, so the tool degrades gracefully to CSV recomputation if the agent fails to extract them.

---

### 5.4 Challenge: Robust Error Handling Without Exceptions

**Problem:** If a tool raised a Python exception (e.g., `FileNotFoundError`), CrewAI would catch it and pass a generic error string to the agent, losing actionable context about what went wrong and how to fix it.

**Solution:** All tools catch potential errors internally and return structured error strings:

```python
if not os.path.exists(csv_path):
    return f"ERROR: Cleaned CSV not found at {csv_path}. Run DataCleaningTool first."
```

```python
if unit_id not in df["unit_id"].values:
    available = sorted(df["unit_id"].unique().tolist())
    return (
        f"ERROR: unit_id {unit_id} not found in dataset. "
        f"Available IDs: {available[:10]}{'...' if len(available) > 10 else ''}"
    )
```

These structured messages allow the agent LLM to understand *why* the tool failed and what corrective action is needed, rather than receiving an opaque exception traceback.

---

### 5.5 Challenge: RUL Estimation Without a Trained Model

**Problem:** True RUL prediction requires a trained regression or LSTM model with access to failure patterns across the training set. Building and integrating such a model would significantly increase setup complexity and was out of scope for the assignment.

**Solution:** A heuristic degradation score was designed based on observable sensor slope magnitudes. While this is a simplification, it has clear interpretability: the score is normalized to [0, 1], the mapping to risk tiers is transparent and auditable, and the output explicitly documents the heuristic's limitations in every report. The ground-truth RUL from `RUL_FD001.txt` is included in the output for qualitative validation.

---

## 6. System Performance and Limitations

### 6.1 Observed Runtime Characteristics

| Stage | Operation | Typical Duration |
|-------|-----------|-----------------|
| Startup | Data validation, API check | < 1 second |
| Task 1 | DataCleaningTool (192 cycles, 14 sensors) | < 1 second |
| Task 1 | LLM reasoning (agent deciding tool call) | 2–5 seconds |
| Task 2 | StatsAnalysisTool computation | < 1 second |
| Task 2 | VisualizationTool chart generation | 1–2 seconds |
| Task 2 | LLM reasoning | 3–8 seconds |
| Task 3 | RULEstimatorTool computation | < 1 second |
| Task 3 | ReportWriterTool computation + file write | < 1 second |
| Task 3 | LLM reasoning | 3–8 seconds |
| **Total** | **End-to-end for one unit** | **~15–30 seconds** |

The dominant cost is LLM API latency, not computation. The five custom tools collectively execute in under 5 seconds for any single engine unit.

### 6.2 Scalability

- **Horizontal:** The system analyzes one unit per run. To analyze all 100 FD001 units, 100 sequential crew runs would be required. There is no built-in batch or fleet analysis mode.
- **Vertical:** Each unit's data is small (≈200 rows × 14 sensors). Memory and compute requirements are negligible. The bottleneck is API rate limits on the LLM backend.
- **Concurrency:** CrewAI's sequential process is single-threaded. No parallelism between tasks or agents.

### 6.3 Model Limitations

**Heuristic RUL Estimation:**

The degradation score is computed as the mean of the normalized linear slopes of the top 5 sensors. This approach has several known weaknesses:

1. **Linearity assumption:** Linear polynomial fit assumes sensors degrade at a constant rate. Real turbofan degradation is often non-linear, with accelerating degradation near failure (the "hockey stick" curve). A linear model underestimates urgency in the final cycles.

2. **Slope normalization sensitivity:** The normalization step (`(value - min) / (max - min)`) is computed across only the top 5 sensors. If all five sensors have similar slopes (narrow range), normalization compresses the score toward 0.5 regardless of the absolute degradation rate. This can cause a rapidly degrading engine to be scored as MODERATE RISK instead of HIGH RISK.

3. **No failure boundary:** The risk tier thresholds (0.2, 0.5, 0.8) were chosen empirically for the assignment, not calibrated against failure events in the FD001 training set. A calibrated boundary would require fitting the score distribution against known run-to-failure cycles.

4. **Fixed sensor weighting:** All five top sensors contribute equally to the degradation score. A weighted model (sensors with historically higher failure predictivity weighted more) would be more accurate.

**Z-Score Anomaly Detection:**

- Assumes sensor readings are approximately normally distributed. In practice, some sensors exhibit bimodal or skewed distributions due to operating condition changes.
- No temporal context: each cycle is evaluated independently. A sustained moderate deviation (e.g., z-score of 2.8 for 30 consecutive cycles) is not flagged, while a single-cycle spike of z-score 3.1 is.
- No cross-sensor correlation: anomalies that manifest as coordinated shifts across multiple sensors (common in real machinery) are not explicitly detected.

### 6.4 Dataset Constraints

- **FD001 specific:** The system is hardcoded for FD001 (single operating condition, compressor degradation fault). The 7 sensors dropped as "low variance" are low-variance specifically under FD001 conditions; they may be informative under FD002/FD003/FD004 conditions.
- **Training data only:** The `DataCleaningTool` operates on `train_FD001.txt`. Analysis of the test set (which has truncated cycle histories without end-of-life) would require a different RUL labeling strategy.
- **Unit ID range:** Valid unit IDs are 1–100 for FD001. The system validates this and lists available IDs in error messages.

### 6.5 LLM Dependency Risks

- **Non-determinism:** Agent behavior can vary between runs due to LLM temperature and sampling randomness. On rare occasions, an agent may call tools in a different order or omit a tool call, requiring a re-run.
- **API dependency:** The system requires an active internet connection and a valid API key. Local/offline execution is not supported without a self-hosted LLM endpoint.
- **Cost:** Each full analysis run makes approximately 6–12 LLM API calls (task reasoning + tool calls). At Claude Haiku pricing, this is cost-efficient but not zero.
- **Context window:** With verbose=True enabled, the full agent reasoning chain (including task descriptions, tool outputs, and prior task context) is passed to the LLM each turn. For units with long operational histories or many anomalies, the JSON stats payload could approach context limits on smaller models.

### 6.6 Strengths

Despite its limitations, FailureGuard demonstrates several genuine strengths:

| Strength | Description |
|----------|-------------|
| **Interpretability** | The degradation score and risk tier are explainable without a black-box model |
| **Self-documenting** | Every report includes a model limitations disclaimer |
| **Dual LLM support** | Seamless switching between Anthropic and OpenAI backends |
| **Robust error messages** | All tools return actionable error strings rather than cryptic exceptions |
| **Headless-safe** | Matplotlib's `Agg` backend enables server-side chart generation |
| **Dual report format** | Plain text for operations teams, Markdown with embedded chart images for documentation |
| **Integrated pipeline** | `ReportWriterTool` consumes `StatsAnalysisTool` JSON directly — no redundant recomputation |
| **Transparent pipeline** | CrewAI's verbose mode exposes every agent decision and tool call |

### 6.7 Potential Improvements

1. **ML-based RUL regression:** Train an LSTM or XGBoost model on FD001 training data to replace the heuristic slope estimator, significantly improving estimation accuracy in the non-linear degradation regime.

2. **Fleet-level analysis:** Add a Crew Manager agent that coordinates batch analysis across all 100 units and generates a fleet health dashboard.

3. **Temporal anomaly detection:** Replace the per-cycle z-score check with a rolling window detector (e.g., CUSUM or Isolation Forest) to capture sustained deviations and multi-sensor correlation.

4. **Multi-dataset support:** Generalize the sensor selection logic to support FD002, FD003, and FD004 datasets by making the `LOW_VARIANCE_SENSORS` list configurable per dataset.

5. **Interactive visualizations:** Replace static PNG generation with an HTML dashboard (e.g., Plotly) to support interactive exploration of sensor trends.

6. **Streaming execution:** Integrate with a message broker (e.g., Redis, Kafka) to support real-time sensor streams rather than batch file analysis.

---

## Appendix: Quick Reference

### Running the System

```bash
# Install dependencies
pip install -r requirements.txt

# Configure API key in .env
ANTHROPIC_API_KEY=your-key-here

# Analyze engine unit 1 (default)
python main.py

# Analyze a specific unit
python main.py --unit_id 42
```

### Output Files

| File | Description |
|------|-------------|
| `outputs/cleaned_{N}.csv` | Cleaned, normalized sensor data with RUL labels |
| `outputs/sensor_trends_{N}.png` | Line chart of top 5 degraded sensors vs cycle |
| `outputs/rul_curve_{N}.png` | RUL vs cycle curve with area fill |
| `outputs/report_{N}.txt` | ASCII-formatted maintenance report |
| `outputs/report_{N}.md` | Markdown maintenance report with tables |

### Risk Tier Reference

| Score | Tier | Estimated RUL | Action |
|-------|------|--------------|--------|
| < 0.20 | LOW RISK | > 100 cycles | Continue normal operations |
| 0.20–0.50 | MODERATE RISK | 50–100 cycles | Increase monitoring |
| 0.50–0.80 | HIGH RISK | 10–50 cycles | Inspect within 72 hours |
| ≥ 0.80 | CRITICAL | < 10 cycles | Immediate shutdown |

### Key Dependencies

| Package | Version Constraint | Purpose |
|---------|-------------------|---------|
| `crewai` | latest | Agent orchestration |
| `pandas` | latest | DataFrame operations |
| `numpy` | latest | Polyfit, normalization |
| `matplotlib` | latest | Chart generation |
| `pydantic` | v2 (via crewai) | Tool input validation |
| `python-dotenv` | latest | Environment variable loading |
| `anthropic` | latest | Claude API client |
| `openai` | latest | GPT API client |

---

*Report generated for FailureGuard v1.0 — Assignment A-7, Prompt & Agentic AI*
