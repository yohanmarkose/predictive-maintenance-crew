"""
FailureGuard Crew — Main entry point.

Usage:
    python main.py --unit_id 1
    python main.py            # defaults to unit_id=1
"""

import argparse
import os
import sys
from dotenv import load_dotenv

load_dotenv()

# ── Startup checks ──────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

REQUIRED_DATA_FILES = [
    os.path.join(DATA_DIR, "train_FD001.txt"),
    os.path.join(DATA_DIR, "test_FD001.txt"),
    os.path.join(DATA_DIR, "RUL_FD001.txt"),
]


def check_data_files() -> None:
    missing = [f for f in REQUIRED_DATA_FILES if not os.path.exists(f)]
    if missing:
        print("\n[FailureGuard] ERROR: The following required data files are missing:")
        for f in missing:
            print(f"  - {f}")
        print(
            "\nPlease download the NASA CMAPSS FD001 dataset from:\n"
            "  https://www.kaggle.com/datasets/behrad3d/nasa-cmaps\n"
            "and place the files in the /data folder."
        )
        sys.exit(1)


def check_api_key() -> None:
    has_anthropic = bool(os.getenv("ANTHROPIC_API_KEY"))
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    if not has_anthropic and not has_openai:
        print(
            "\n[FailureGuard] ERROR: No LLM API key found.\n"
            "Set either ANTHROPIC_API_KEY or OPENAI_API_KEY in your .env file.\n"
            "Example .env:\n"
            "  ANTHROPIC_API_KEY=your-key-here\n"
            "  # or\n"
            "  OPENAI_API_KEY=your-key-here"
        )
        sys.exit(1)


# ── CLI argument parsing ─────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FailureGuard Crew — Predictive Maintenance Analysis for NASA CMAPSS FD001"
    )
    parser.add_argument(
        "--unit_id",
        type=int,
        default=1,
        help="Engine unit ID to analyze (default: 1). Valid range: 1–100 for FD001.",
    )
    return parser.parse_args()


# ── Report printer ───────────────────────────────────────────────────────────

def print_report(unit_id: int) -> None:
    txt_path = os.path.join(OUTPUTS_DIR, f"report_{unit_id}.txt")
    md_path  = os.path.join(OUTPUTS_DIR, f"report_{unit_id}.md")
    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            print(f.read())
        if os.path.exists(md_path):
            print(f"\n[FailureGuard] Markdown report saved to: {md_path}")
    else:
        print(
            f"\n[FailureGuard] Note: Report file not found at {txt_path}. "
            "The agent may have included the report content in its final output above."
        )


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    unit_id = args.unit_id

    check_data_files()
    check_api_key()
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    print(f"\n[FailureGuard] Starting analysis for engine unit {unit_id}...")
    print("[FailureGuard] LLM backend:", end=" ")
    if os.getenv("ANTHROPIC_API_KEY"):
        print("Anthropic (claude-haiku-4-5-20251001)")
    else:
        print("OpenAI (gpt-4o-mini)")
    print()

    from crew import build_crew

    crew = build_crew(unit_id)

    try:
        result = crew.kickoff(inputs={"unit_id": unit_id})
        print("\n[FailureGuard] Crew finished successfully.")
        print_report(unit_id)
        print(f"\n[FailureGuard] Output files saved to: {OUTPUTS_DIR}")
        return result

    except KeyboardInterrupt:
        print("\n[FailureGuard] Analysis interrupted by user.")
        sys.exit(0)
    except Exception as exc:
        print(f"\n[FailureGuard] ERROR: Analysis failed for unit {unit_id}.")
        print(f"  Reason: {exc}")
        print(
            "\nTroubleshooting tips:\n"
            "  1. Verify your API key is valid and has sufficient quota.\n"
            "  2. Confirm unit_id is between 1 and 100 (FD001 has 100 training units).\n"
            "  3. Check that all three data files exist in /data/.\n"
            "  4. Run with --unit_id 1 to test with the first unit."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
