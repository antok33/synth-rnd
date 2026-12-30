"""Tool definitions the model is made to call."""

import copy
from typing import Any

from src.experiments import ALLOWED_EXP_FILES
from src.roles.rules import Role


PROPOSE_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "propose_experiment",
            "description": (
                "Propose changes for the next experiment (cloned from the current best). "
                "Provide ONLY the file(s) you want to change, or set stop_run=true if converged."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "notes": {"type": "string", "description": "Short hypothesis for this exp"},
                    "data_preprocessing_py": {
                        "type": "string",
                        "description": "Optional full replacement for data_preprocessing.py",
                    },
                    "training_py": {
                        "type": "string",
                        "description": "Optional full replacement for training.py",
                    },
                    "predict_py": {
                        "type": "string",
                        "description": "Optional full replacement for predict.py",
                    },
                    "stop_run": {
                        "type": "boolean",
                        "description": "Set true to stop iterating and move to test evaluation",
                    },
                },
                "required": ["notes"],
            },
        },
    }
]


REPAIR_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "repair_file",
            "description": "Provide the fixed full Python code for the failing experiment file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "enum": sorted(ALLOWED_EXP_FILES),
                    },
                    "content": {"type": "string", "description": "Fixed full Python file"},
                },
                "required": ["filename", "content"],
            },
        },
    }
]


FINISH_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "finish_run",
            "description": (
                "Select important successful experiments for hidden test evaluation "
                "and summarize learnings for use-case memory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "selections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "exp_id": {"type": "string"},
                                "reason": {"type": "string"},
                            },
                            "required": ["exp_id", "reason"],
                        },
                    },
                    "memory_summary": {
                        "type": "string",
                        "description": "Concise markdown summary of learnings for future runs",
                    },
                },
                "required": ["selections", "memory_summary"],
            },
        },
    }
]


ANALYSIS_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_analysis",
            "description": "Run a Python script that studies the training data and prints results.",
            "parameters": {
                "type": "object",
                "properties": {"script": {"type": "string", "description": "Full Python script"}},
                "required": ["script"],
            },
        },
    }
]


FINDINGS_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "record_findings",
            "description": "Save the complete, updated list of data facts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "findings": {"type": "string", "description": "Numbered facts F1, F2, ..."}
                },
                "required": ["findings"],
            },
        },
    }
]


def propose_schema(role: Role) -> list[dict[str, Any]]:
    """Return the proposal tool limited to the files the role may change."""
    schema: list[dict[str, Any]] = copy.deepcopy(PROPOSE_TOOL_SCHEMA)
    properties = schema[0]["function"]["parameters"]["properties"]
    for name in ALLOWED_EXP_FILES - set(role.files):
        del properties[name.replace(".", "_")]
    return schema
