
import argparse

from app.orchestration.workflow import build_workflow


def main():

    parser = argparse.ArgumentParser(
        description="Multi-Agent Wildlife Intelligence System"
    )

    parser.add_argument(
        "input",
        help="Path to wildlife image or video"
    )

    parser.add_argument(
        "--type",
        choices=["image", "video"],
        default=None,
        help="Optional input type. Automatically detected if omitted."
    )

    args = parser.parse_args()

    print("\n======================================")
    print(" MULTI-AGENT WILDLIFE INTELLIGENCE")
    print("======================================")

    workflow = build_workflow()

    initial_state = {
        "input_path": args.input,
        "input_type": args.type,
        "execution_status": "starting",
        "agents_executed": [],
        "errors": [],
    }

    result = workflow.invoke(initial_state)

    print("\n======================================")
    print(" PIPELINE EXECUTION SUMMARY")
    print("======================================")

    print(
        "Status:",
        result.get("execution_status", "unknown")
    )

    print("\nAgents executed:")

    for agent in result.get("agents_executed", []):
        print(f"  [OK] {agent}")

    print("\nErrors:")

    errors = result.get("errors", [])

    if errors:
        for error in errors:
            print(f"  [ERROR] {error}")
    else:
        print("  No errors.")

    print("\nFinal output:")

    print(result.get("final_output", "Not generated"))

    print("\n======================================")


if __name__ == "__main__":
    main()
