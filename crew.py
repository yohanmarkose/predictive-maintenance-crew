from crewai import Crew, Process
from agents import build_agents
from tasks import build_tasks


def build_crew(unit_id: int) -> Crew:
    """Assemble the FailureGuard Crew for the given engine unit_id.

    The Controller Agent is defined in agents.py as the orchestration authority
    and informs the goal/backstory context injected into all agents, but is not
    added as a crew member — sequential process handles task ordering directly.
    """
    agents = build_agents()
    tasks = build_tasks(unit_id, agents)

    crew = Crew(
        agents=[
            agents["data_cleaning_agent"],
            agents["statistical_analyst"],
            agents["maintenance_report_agent"],
        ],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )

    return crew
