
from typing import TypedDict, Any


class PipelineState(TypedDict, total=False):
    input_path: str
    input_type: str

    execution_status: str
    current_agent: str
    agents_executed: list[str]
    errors: list[str]

    fusion_result: dict[str, Any]
    segmentation_result: dict[str, Any]

    tracking_result: dict[str, Any]
    tracking_json: str

    reid_result: dict[str, Any]
    reid_json: str

    behavior_result: dict[str, Any]
    behavior_json: str

    reporting_result: dict[str, Any]

    final_output: str
