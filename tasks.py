from crewai import Task


def build_tasks(unit_id: int, agents: dict) -> list:
    """Build the three sequential analysis tasks for the given engine unit_id."""

    task1_clean = Task(
        description=(
            f"Load and clean CMAPSS sensor data for engine unit {unit_id}. "
            "Use DataCleaningTool with the provided unit_id. "
            "Drop low-variance sensors, normalize readings, add RUL labels, save CSV."
        ),
        expected_output=f"Path to cleaned CSV file for unit {unit_id}",
        agent=agents["data_cleaning_agent"],
    )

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
        agent=agents["statistical_analyst"],
        context=[task1_clean],
    )

    task3_report = Task(
        description=(
            f"Generate the maintenance report for engine unit {unit_id} using the results "
            "from the previous analysis tasks. "
            "From the Task 2 output, extract TWO things: "
            "(1) the full JSON string returned by StatsAnalysisTool — it starts with '{\"unit_id\"' "
            "and contains stats_summary, anomaly_cycles, degradation_slopes, and top5_degraded_sensors; "
            "(2) the JSON list string returned by VisualizationTool — it is a JSON array of file paths "
            "starting with '['. "
            f"Then call ReportWriterTool with: unit_id={unit_id}, "
            "stats_json=<the exact StatsAnalysisTool JSON string>, "
            "chart_paths=<the exact VisualizationTool JSON list string>. "
            "Pass those strings verbatim — do not paraphrase or summarize them. "
            "The tool will embed the charts as images in the Markdown report."
        ),
        expected_output=(
            f"JSON with paths to both saved report files: "
            f"outputs/report_{unit_id}.txt and outputs/report_{unit_id}.md"
        ),
        agent=agents["maintenance_report_agent"],
        context=[task1_clean, task2_analyze],
    )

    return [task1_clean, task2_analyze, task3_report]
