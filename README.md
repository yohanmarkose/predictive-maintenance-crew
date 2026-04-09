# FailureGuard Crew

A multi-agent predictive maintenance analysis system built with **CrewAI** and Python. It analyzes NASA CMAPSS FD001 turbofan engine sensor data to detect anomalies, predict Remaining Useful Life (RUL), and generate structured maintenance reports.

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Download the NASA CMAPSS dataset from Kaggle:

> https://www.kaggle.com/datasets/behrad3d/nasa-cmaps

Place these three files in the `/data` folder:

```
failureguard/data/
├── train_FD001.txt
├── test_FD001.txt
└── RUL_FD001.txt
```

### 3. Configure your API key

Create a `.env` file in the project root:

```env
# Option A — Anthropic (recommended, lower cost)
ANTHROPIC_API_KEY=your-anthropic-key-here

# Option B — OpenAI
OPENAI_API_KEY=your-openai-key-here
```

The system auto-detects which key is present. If both are set, Anthropic takes priority.

---

## Running the system

```bash
python main.py --unit_id 1
```

To analyze a different engine unit (1–100 available in FD001):

```bash
python main.py --unit_id 42
```

If no `--unit_id` is provided, unit 1 is used by default.

---

## Output files

After a successful run, the following files are saved to `/outputs/`:

| File | Description |
|------|-------------|
| `cleaned_{unit_id}.csv` | Cleaned and normalized sensor data with RUL labels |
| `sensor_trends_{unit_id}.png` | Line chart of the top 5 most degraded sensors over cycles |
| `rul_curve_{unit_id}.png` | Remaining Useful Life curve over engine cycles |
| `report_{unit_id}.txt` | Full structured maintenance report with risk tier and recommendations |

---

## Agents

### 1. Controller Agent — *Maintenance Analysis Orchestrator*
Orchestrates the full analysis pipeline. Delegates work to the three specialist agents in sequence and handles errors such as invalid unit IDs or missing data. Does not use tools directly.

### 2. Data Cleaning Agent — *Sensor Data Engineer*
Loads raw CMAPSS FD001 training data for the specified engine unit, drops seven known low-variance sensors (`sensor1`, `sensor5`, `sensor6`, `sensor10`, `sensor16`, `sensor18`, `sensor19`), min-max normalizes the remaining sensors, and computes RUL labels (`RUL = max_cycle − current_cycle`). Saves output to `cleaned_{unit_id}.csv`.

### 3. Statistical Analyst Agent — *Failure Pattern Analyst*
Reads the cleaned CSV and computes descriptive statistics (mean, std, min, max) per sensor, detects anomalous cycles using z-score > 3, computes linear degradation slope per sensor via NumPy `polyfit`, and identifies the top 5 most degraded sensors. Generates two charts (sensor trends and RUL curve) and saves them to `/outputs/`.

### 4. Maintenance Report Agent — *Maintenance Report Specialist*
Uses the degradation slopes from the statistical analysis to invoke the RUL Estimator, then writes a complete structured maintenance report covering risk tier, degradation score, estimated RUL range, flagged sensors, statistical findings, and a recommended action.

---

## Custom Tool: RULEstimatorTool

**Category:** Custom heuristic estimator

**Inputs:**
- `unit_id` (int) — engine unit to assess
- `degradation_slopes` (dict) — sensor → slope values from StatsAnalysisTool

**Logic:**
1. Validates inputs and confirms the unit exists in the dataset.
2. Selects the top 5 sensors by absolute slope magnitude.
3. Normalizes slope values to the 0–1 range.
4. Computes a weighted degradation score (equal weights).
5. Maps the score to a risk tier:

| Score | Risk Tier | Est. RUL |
|-------|-----------|----------|
| < 0.2 | LOW RISK | > 100 cycles |
| 0.2 – 0.5 | MODERATE RISK | 50–100 cycles |
| 0.5 – 0.8 | HIGH RISK | 10–50 cycles |
| > 0.8 | CRITICAL | < 10 cycles |

**Limitations:** Heuristic model only — not ML-trained. Results are approximations based on sensor slope magnitudes. Designed for FD001 (single operating condition, single fault mode) only.

---

## Project structure

```
failureguard/
├── data/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
├── outputs/             ← generated at runtime
├── tools/
│   ├── __init__.py
│   ├── data_cleaning_tool.py
│   ├── stats_analysis_tool.py
│   ├── visualization_tool.py
│   └── rul_estimator_tool.py
├── agents.py
├── tasks.py
├── crew.py
├── main.py
├── requirements.txt
└── README.md
```
