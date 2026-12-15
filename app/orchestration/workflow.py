
from langgraph.graph import StateGraph, START, END

from app.orchestration.state import PipelineState

from app.orchestration.nodes import (
    validate_input,

    image_fusion_node,
    segmentation_node,
    save_image_result_node,

    tracking_node,
    reid_node,
    behavior_node,
    reporting_node,
)


def route_input(state: PipelineState):
    if state.get("execution_status") == "failed":
        return "invalid"

    return state["input_type"]


def build_workflow():

    graph = StateGraph(PipelineState)

    # Register nodes
    graph.add_node("validate", validate_input)

    # Image nodes
    graph.add_node("image_fusion", image_fusion_node)
    graph.add_node("segmentation", segmentation_node)
    graph.add_node("save_image_result", save_image_result_node)

    # Video nodes
    graph.add_node("tracking", tracking_node)
    graph.add_node("reid", reid_node)
    graph.add_node("behavior", behavior_node)
    graph.add_node("reporting", reporting_node)

    # Entry
    graph.add_edge(START, "validate")

    # Route according to input type
    graph.add_conditional_edges(
        "validate",
        route_input,
        {
            "image": "image_fusion",
            "video": "tracking",
            "invalid": END,
        },
    )

    # Image workflow
    graph.add_edge("image_fusion", "segmentation")
    graph.add_edge("segmentation", "save_image_result")
    graph.add_edge("save_image_result", END)

    # Video workflow
    graph.add_edge("tracking", "reid")
    graph.add_edge("reid", "behavior")
    graph.add_edge("behavior", "reporting")
    graph.add_edge("reporting", END)

    return graph.compile()
