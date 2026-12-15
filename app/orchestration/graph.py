
from langgraph.graph import StateGraph, END

from app.orchestration.state import WildlifeState

from app.agents.input_agent import input_agent
from app.agents.detection_agent import DetectionAgent
from app.agents.tracking_agent import TrackingAgent
from app.agents.reporting_agent import reporting_agent


detector = DetectionAgent(
    model_path=str(__import__(
        "app.config",
        fromlist=["YOLO_MODEL_PATH"]
    ).YOLO_MODEL_PATH)
)

tracker = TrackingAgent()

def detection_node(state):

    result = detector.run(state)

    return result


def tracking_node(state):

    return tracker.run(state)


def route_after_input(state):

    if state.get("execution_status") == "failed":
        return END

    if state.get("input_type") == "video":
        return "tracking_agent"

    return "detection_agent"


def route_after_processing(state):

    if state.get("execution_status") == "failed":
        return END

    return "reporting_agent"


def build_graph():

    workflow = StateGraph(WildlifeState)

    workflow.add_node("input_agent", input_agent)
    workflow.add_node("detection_agent", detection_node)
    workflow.add_node("tracking_agent", tracking_node)
    workflow.add_node("reporting_agent", reporting_agent)

    workflow.set_entry_point("input_agent")

    workflow.add_conditional_edges(
        "input_agent",
        route_after_input
    )

    workflow.add_conditional_edges(
        "detection_agent",
        route_after_processing
    )

    workflow.add_conditional_edges(
        "tracking_agent",
        route_after_processing
    )

    workflow.add_edge("reporting_agent", END)

    return workflow.compile()

wildlife_graph = build_graph()