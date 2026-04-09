from crewai import Agent, LLM
from tools.data_cleaning_tool import DataCleaningTool
from tools.stats_analysis_tool import StatsAnalysisTool
from tools.visualization_tool import VisualizationTool
from tools.rul_estimator_tool import RULEstimatorTool
from tools.report_writer_tool import ReportWriterTool


def get_llm() -> LLM:
    """Return the configured LLM. Uses ANTHROPIC_API_KEY if set, else OPENAI_API_KEY."""
    import os
    if os.getenv("ANTHROPIC_API_KEY"):
        return LLM(model="claude-haiku-4-5-20251001")
    return LLM(model="gpt-4o-mini")


def build_agents() -> dict:
    llm = get_llm()

    controller = Agent(
        role="Maintenance Analysis Orchestrator",
        goal=(
            "Receive engine unit ID from user, delegate tasks to all specialist agents "
            "in sequence, handle errors (invalid unit ID, missing data), and return the "
            "final maintenance report path."
        ),
        backstory=(
            "You are a senior systems engineer overseeing predictive maintenance operations "
            "for a fleet of turbofan engines. You coordinate a team of data specialists and "
            "analysts to ensure no engine fails unexpectedly. You do not perform analysis "
            "yourself — you orchestrate and review the work of your team."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=True,
    )

    data_cleaning_agent = Agent(
        role="Sensor Data Engineer",
        goal=(
            "Load raw CMAPSS sensor data for a given unit_id, drop low-variance sensors, "
            "normalize sensor readings, compute RUL labels for each cycle, and save the "
            "cleaned dataset as a CSV file."
        ),
        backstory=(
            "You are a sensor data engineer specializing in turbofan engine telemetry. "
            "You know which sensors carry meaningful signal versus noise in the CMAPSS FD001 "
            "dataset and are expert at preparing clean, analysis-ready datasets."
        ),
        tools=[DataCleaningTool()],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    statistical_analyst = Agent(
        role="Failure Pattern Analyst",
        goal=(
            "Run statistical analysis on cleaned sensor data — compute descriptive stats, "
            "detect anomalous sensor readings (z-score > 3), calculate degradation trend "
            "(linear slope per sensor over cycles), identify top 5 most degraded sensors, "
            "and generate sensor trend and RUL curve charts."
        ),
        backstory=(
            "You are a data scientist specializing in machinery health monitoring and failure "
            "pattern detection. You excel at extracting degradation signals from multivariate "
            "time-series sensor data and communicating findings through clear visualizations."
        ),
        tools=[StatsAnalysisTool(), VisualizationTool()],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    maintenance_report_agent = Agent(
        role="Maintenance Report Specialist",
        goal=(
            "Call RULEstimatorTool with only the unit_id to get the full risk assessment, "
            "then generate a structured plain-text maintenance report with failure risk level, "
            "key findings from prior analysis, and recommended action, "
            "saved to /outputs/report_{unit_id}.txt."
        ),
        backstory=(
            "You are a maintenance engineering specialist who translates complex sensor "
            "analytics into clear, actionable maintenance reports for operations teams. "
            "Your reports must be precise, structured, and immediately actionable."
        ),
        tools=[RULEstimatorTool(), ReportWriterTool()],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    return {
        "controller": controller,
        "data_cleaning_agent": data_cleaning_agent,
        "statistical_analyst": statistical_analyst,
        "maintenance_report_agent": maintenance_report_agent,
    }
