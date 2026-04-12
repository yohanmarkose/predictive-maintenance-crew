# FailureGuard — Evaluation Framework

---

## 1. Design Test Cases to Evaluate System Performance

Test cases are structured around the three CrewAI tasks and five custom tools, covering both nominal and edge-case conditions.

### 1.1 Unit-Level Functional Tests

| Test ID | Input | Expected Outcome | Pass Criterion |
|---------|-------|-----------------|----------------|
| TC-01 | `unit_id=1` (low-degradation unit) | Risk tier: LOW RISK, degradation score < 0.20 | Report generated; score in correct tier |
| TC-02 | `unit_id=42` (high-degradation unit) | Risk tier: HIGH RISK or CRITICAL | Score ≥ 0.50; RUL range ≤ 50 cycles |
| TC-03 | `unit_id=100` (boundary value) | Valid report produced | No crash; all output files written |
| TC-04 | `unit_id=0` (out of range) | Structured error string returned | Error message lists available IDs |
| TC-05 | `unit_id=999` (nonexistent) | Structured error string returned | No exception raised; graceful degradation |

### 1.2 Tool-Level Tests

| Test ID | Tool | Condition | Expected Behavior |
|---------|------|-----------|------------------|
| TT-01 | `DataCleaningTool` | Normal input | Outputs `cleaned_{N}.csv` with 14 sensor columns + RUL |
| TT-02 | `DataCleaningTool` | Missing `train_FD001.txt` | Returns `ERROR:` string with file path |
| TT-03 | `StatsAnalysisTool` | `cleaned_{N}.csv` not present | Returns `ERROR: Run DataCleaningTool first` |
| TT-04 | `StatsAnalysisTool` | Normal input | JSON contains `stats_summary`, `anomaly_cycles`, `degradation_slopes`, `top5_degraded_sensors` |
| TT-05 | `VisualizationTool` | Normal input | Two PNG files saved at expected paths |
| TT-06 | `RULEstimatorTool` | All sensors have identical slopes | Score normalizes to 0.0; no division error |
| TT-07 | `ReportWriterTool` | `stats_json=""` (fallback path) | Report generated via CSV recomputation; `Analysis Source` reflects fallback |
| TT-08 | `ReportWriterTool` | Valid `stats_json` + `chart_paths` | Charts embedded as inline Markdown images |

### 1.3 End-to-End Pipeline Tests

| Test ID | Scenario | Validation Method |
|---------|----------|------------------|
| E2E-01 | Full run for a known unit | Diff output `.md` against a reference golden file |
| E2E-02 | Re-run same unit twice | Output files are deterministic (same score, same tier) |
| E2E-03 | Run with OpenAI backend | Same tool calls executed; equivalent report produced |
| E2E-04 | Run with `verbose=False` | No crash; reports still written to `outputs/` |

---

## 2. Collect Metrics on Accuracy, Efficiency, and Reliability

### 2.1 Accuracy Metrics

Since the system uses a heuristic RUL estimator (not a trained ML model), accuracy is measured against the ground-truth RUL values in `RUL_FD001.txt`.

| Metric | Formula | Target |
|--------|---------|--------|
| **Risk Tier Accuracy** | Fraction of units whose estimated tier matches ground-truth RUL bucket | ≥ 70% |
| **RUL Range Coverage** | Fraction of units where ground-truth RUL falls within the estimated range | ≥ 65% |
| **Degradation Score Correlation** | Pearson correlation between score and inverse ground-truth RUL | > 0.50 |
| **Anomaly Recall** | Fraction of known anomaly cycles (from domain labels) captured by z-score detector | Baseline only (no ground-truth anomaly labels in FD001) |

**Measurement procedure:**
1. Run `main.py` for all 100 FD001 units (or a stratified sample of 20).
2. Parse the `risk_tier` and `estimated_rul_range` from each output JSON.
3. Compare against the 100 ground-truth RUL values in `RUL_FD001.txt`.
4. Compute tier match rate and range coverage rate.

### 2.2 Efficiency Metrics

| Metric | Measurement Method | Baseline |
|--------|-------------------|---------|
| **End-to-end wall time** | `time python main.py --unit_id N` (average over 10 runs) | ≤ 30 seconds |
| **Tool execution time** | `time.perf_counter()` wrappers inside each `_run()` | ≤ 5 seconds total |
| **LLM API calls per run** | Count via CrewAI verbose logs or API usage headers | 6–12 calls |
| **Token usage per run** | Anthropic/OpenAI usage response fields | Log for cost tracking |
| **Output file sizes** | `os.path.getsize()` for CSV, PNG, TXT, MD | CSV < 200 KB, PNGs < 500 KB each |

### 2.3 Reliability Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| **Run success rate** | Fraction of runs that complete without uncaught exception | ≥ 95% |
| **Tool error rate** | Fraction of tool calls that return an `ERROR:` string | ≤ 5% on valid inputs |
| **Report completeness rate** | Fraction of reports containing all required sections | 100% |
| **Cross-run consistency** | Standard deviation of degradation score across 5 identical runs | < 0.05 |
| **Fallback invocation rate** | Fraction of runs where `ReportWriterTool` falls back to CSV recomputation | Should be 0% on normal runs |

---

## 3. Analyze Agent Behavior and Improvement Over Time

### 3.1 Behavioral Instrumentation

To observe and track agent behavior across runs, the following instrumentation points are recommended:

**Tool call sequence logging:** Parse CrewAI's verbose output to extract the ordered sequence of tool calls per run. Store in a structured log:

```json
{
  "run_id": "2026-04-11T21:33:00",
  "unit_id": 42,
  "tool_sequence": [
    "DataCleaningTool",
    "StatsAnalysisTool",
    "VisualizationTool",
    "RULEstimatorTool",
    "ReportWriterTool"
  ],
  "deviations": [],
  "total_llm_calls": 9,
  "wall_time_sec": 22.4
}
```

**Deviation types to track:**

| Deviation | Description | Severity |
|-----------|-------------|----------|
| Tool skipped | Agent omitted a required tool call | High |
| Tool called out of order | e.g., `ReportWriterTool` before `RULEstimatorTool` | Medium |
| Fallback triggered | `stats_json` not passed; CSV recomputed | Low |
| Extra tool call | Tool called more times than expected | Low |
| LLM retry | Agent re-attempted a tool after an error | Informational |

### 3.2 Improvement Tracking Over Prompt Iterations

As task descriptions and expected output formats are refined, agent behavior should be tracked against a baseline:

| Iteration | Change Made | Deviation Rate | Notes |
|-----------|------------|---------------|-------|
| v1.0 | Initial task descriptions | ~30% skip `VisualizationTool` | Baseline |
| v1.1 | Explicit tool names in task description | ~10% skips | Improved |
| v1.2 | Added `expected_output` format constraint | ~2% skips | Stable |

**Tracking method:** Run 10 trials per iteration on a fixed unit (e.g., `unit_id=42`). Parse verbose logs. Record deviation counts. Target: ≤ 5% deviation rate across all tool calls.

### 3.3 Score Drift Analysis

For a fixed unit and fixed random seed (where possible), the degradation score should be deterministic — it is computed purely from the CSV, not from the LLM. Any variation across runs indicates a non-deterministic code path and should be investigated.

Plot degradation score across 20 repeated runs for 5 representative units to establish a stability envelope.

---

## 4. Identify Limitations and Suggest Future Improvements

### 4.1 Current Limitations

| # | Limitation | Impact | Category |
|---|-----------|--------|---------|
| L-01 | Heuristic RUL estimator assumes linear degradation | Underestimates urgency in final cycles | Accuracy |
| L-02 | Slope normalization over only top-5 sensors compresses score range | MODERATE/HIGH boundary is unreliable | Accuracy |
| L-03 | Risk tier thresholds (0.2, 0.5, 0.8) not calibrated against failure data | Tier assignments may not reflect true risk | Accuracy |
| L-04 | Z-score anomaly detection is per-cycle and ignores temporal context | Sustained moderate deviations are missed | Accuracy |
| L-05 | No cross-sensor correlation in anomaly detection | Multi-sensor coordinated drift not flagged | Accuracy |
| L-06 | Single-unit sequential execution; no batch mode | Analyzing all 100 units requires 100 separate runs | Efficiency |
| L-07 | Full LLM context window re-sent each turn (`verbose=True`) | Potential token limit issues on large histories | Efficiency |
| L-08 | Non-deterministic agent behavior due to LLM temperature | Occasional tool skips require re-run | Reliability |
| L-09 | Requires active internet connection and valid API key | Cannot run offline or in air-gapped environments | Reliability |
| L-10 | Hardcoded for FD001; `LOW_VARIANCE_SENSORS` not configurable | Cannot be applied to FD002–FD004 without code changes | Generalizability |
| L-11 | `DataCleaningTool` only processes training data; no test-set mode | Cannot evaluate truncated test-set sequences | Generalizability |
| L-12 | Static PNG charts; no interactivity | Limited exploratory capability for operators | Usability |

### 4.2 Suggested Future Improvements

**Accuracy**

1. **ML-based RUL regression:** Replace the heuristic slope estimator with an LSTM or XGBoost model trained on FD001 run-to-failure sequences. This directly addresses L-01, L-02, and L-03 and would enable cycle-accurate RUL predictions.

2. **Calibrated risk thresholds:** Fit the degradation score distribution against known failure cycles in the training set to place tier boundaries at statistically meaningful percentiles (e.g., 80th, 95th percentile of score at failure).

3. **Rolling-window anomaly detection:** Replace the per-cycle z-score check with CUSUM or Isolation Forest applied over a sliding window of `k` cycles, capturing sustained deviations and multi-sensor correlation (addresses L-04 and L-05).

4. **Weighted sensor contributions:** Weight each sensor's contribution to the degradation score by its historical correlation with imminent failure events, rather than treating all top-5 sensors equally.

**Efficiency**

5. **Fleet batch mode:** Add a `--batch` flag to `main.py` that runs all 100 FD001 units sequentially (or concurrently with `asyncio`) and generates a fleet summary report.

6. **Caching layer:** Cache `DataCleaningTool` and `StatsAnalysisTool` outputs by `(unit_id, file_hash)` so re-runs of the same unit skip recomputation and only re-run the LLM reasoning steps.

7. **Context window management:** Truncate or summarize verbose agent logs before injecting into LLM context to stay within token limits on smaller/cheaper models.

**Reliability**

8. **Structured output validation:** After each agent task completes, validate the output against a JSON schema before passing it to the next task, and automatically retry (up to 2 times) if validation fails.

9. **Deterministic tool execution:** Move all computation out of the LLM reasoning path entirely — have the LLM only decide *which* tool to call, not *how* to interpret results. This reduces variability from LLM temperature.

10. **Offline fallback:** Package a local LLM option (e.g., via Ollama) as an alternative backend for environments without internet access.

**Generalizability**

11. **Multi-dataset support:** Parameterize `LOW_VARIANCE_SENSORS` per dataset (`FD001`–`FD004`), read from a config file, enabling the pipeline to operate across all four CMAPSS subsets.

12. **Test-set analysis mode:** Add a mode that ingests truncated test-set sequences (without known end-of-life) and applies the RUL estimator as a prospective prediction rather than a retrospective validation.

**Usability**

13. **Interactive HTML dashboard:** Replace static PNGs with a Plotly or Bokeh HTML dashboard that supports sensor selection, zoom, and multi-unit comparison.

14. **REST API wrapper:** Expose `main.py` as a FastAPI endpoint so the system can be integrated into CMMS (Computerized Maintenance Management System) workflows.

15. **Evaluation harness:** Implement the test cases defined in Section 1 as a runnable pytest suite with automated metric collection, so regressions are caught on every code change.

---

*Evaluation Framework for FailureGuard v1.0 — Assignment A-7, Prompt & Agentic AI*
