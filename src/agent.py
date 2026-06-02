"""
agent.py

Implements a ReAct (Reason → Act → Observe) agentic loop for generating
structured hospital discharge summaries.

Architecture
------------
1.  AgentState  – Pydantic model that carries all mutable runtime state.
2.  TOOL_SCHEMAS – Groq-compatible JSON schema definitions for each tool.
3.  TOOL_REGISTRY – Maps tool name strings to the actual Python callables.
4.  run_discharge_agent() – The main loop: calls Groq, dispatches tool calls,
    accumulates observations, and terminates when the LLM produces a final
    Markdown draft with no further tool calls.

ReAct Loop (per iteration)
--------------------------
  [Reason]  → Send conversation history + tool schemas to Groq LLM.
  [Act]     → If the response contains tool_calls, execute each one.
  [Observe] → Append the tool result as a "tool" role message and loop.
  [Done]    → If no tool_calls, treat the content as the final draft.

Environment variables required (place in .env):
    GROQ_API_KEY=<your_groq_api_key>
"""

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field

from tools import compare_medications, escalate_to_clinician

load_dotenv()

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL = "llama-3.1-8b-instant"
MAX_STEPS = 10

SYSTEM_PROMPT = """\
You are an expert clinical documentation specialist. Your task is to analyse
patient data extracted from hospital records and produce a comprehensive,
structured discharge summary in Markdown.

Your output MUST include the following sections:
  ## Patient Overview
  ## Admission Details
  ## Clinical Course & Treatment
  ## Medication Reconciliation
  ## Discharge Plan & Follow-up
  ## Flags & Concerns (leave empty if none)

You have access to two tools:
  - compare_medications: Call this whenever admission and discharge medication
    lists are both present. Do not skip this step.
  - escalate_to_clinician: Call this for any safety concern, data conflict, or
    missing critical information. After calling it, do NOT try to resolve the
    issue yourself.

Work step by step. Reason before acting. When you have gathered all necessary
information from the tools, write the final Markdown discharge summary.
Do not include any text outside the Markdown summary in your final response.
"""

# ---------------------------------------------------------------------------
# Pydantic state model
# ---------------------------------------------------------------------------


class AgentState(BaseModel):
    """Holds all mutable state for a single agent run."""

    patient_data: str = Field(
        description="Raw text extracted from the patient's PDF documents."
    )
    draft: str = Field(
        default="",
        description="The final Markdown discharge summary produced by the LLM.",
    )
    flags: list[str] = Field(
        default_factory=list,
        description="List of escalation reasons raised during the run.",
    )
    step_count: int = Field(
        default=0,
        description="Number of ReAct loop iterations completed.",
    )


# ---------------------------------------------------------------------------
# Tool schemas (Groq / OpenAI function-calling format)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "escalate_to_clinician",
            "description": (
                "Flag a critical clinical concern that requires immediate human "
                "review. Call this for allergy conflicts, dangerous dosages, "
                "missing critical fields, or any ambiguity that could cause harm. "
                "After calling this tool, do NOT attempt to resolve the issue."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": (
                            "Concise description of why clinician review is needed, "
                            "referencing the relevant document section."
                        ),
                    },
                    "conflicting_data": {
                        "type": "string",
                        "description": (
                            "The raw data points in conflict or that are missing, "
                            "quoted from the source document where possible."
                        ),
                    },
                },
                "required": ["reason", "conflicting_data"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_medications",
            "description": (
                "Compare admission and discharge medication lists. Returns a dict "
                "with 'started', 'stopped', and 'unchanged' medication lists. "
                "Call this whenever both an admission and a discharge medication "
                "list are present in the patient data."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "admission_meds": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Medication strings from the admission record, "
                            "e.g. ['metformin 500 mg', 'aspirin 75 mg']. "
                            "Normalise to lowercase."
                        ),
                    },
                    "discharge_meds": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Medication strings from the discharge prescription, "
                            "e.g. ['metformin 500 mg', 'atorvastatin 40 mg']. "
                            "Normalise to lowercase."
                        ),
                    },
                },
                "required": ["admission_meds", "discharge_meds"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# Tool registry  – maps name → callable
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, Any] = {
    "escalate_to_clinician": escalate_to_clinician,
    "compare_medications": compare_medications,
}

# ---------------------------------------------------------------------------
# Trace printing helpers
# ---------------------------------------------------------------------------

_TRACE_BORDER = "─" * 68


def _print_trace(step: int, reasoning: str, tool_name: str, args: dict, result: Any) -> None:
    """Print a formatted TRACE block for one tool-call iteration."""
    result_str = json.dumps(result, indent=2) if isinstance(result, dict) else str(result)
    print(
        f"\n{'━' * 68}\n"
        f"  TRACE  |  Step {step}\n"
        f"{_TRACE_BORDER}\n"
        f"  Reasoning  : {reasoning[:200]}{'…' if len(reasoning) > 200 else ''}\n"
        f"  Tool Called: {tool_name}\n"
        f"  Arguments  : {json.dumps(args, indent=14)[1:-1].strip()}\n"
        f"  Result     : {result_str[:400]}{'…' if len(result_str) > 400 else ''}\n"
        f"{'━' * 68}\n"
    )


def _print_final(step: int, draft_preview: str) -> None:
    """Print a summary block when the agent produces its final draft."""
    print(
        f"\n{'━' * 68}\n"
        f"  AGENT COMPLETE  |  {step} step(s) used\n"
        f"{_TRACE_BORDER}\n"
        f"  Final draft preview (first 300 chars):\n"
        f"  {draft_preview[:300].replace(chr(10), chr(10) + '  ')}\n"
        f"{'━' * 68}\n"
    )


# ---------------------------------------------------------------------------
# Tool dispatcher
# ---------------------------------------------------------------------------

def _dispatch_tool(tool_name: str, raw_args: str, state: AgentState) -> str:
    """
    Parse the LLM's tool arguments, call the matching Python function,
    and return the result serialised as a JSON string.

    Side-effects:
      - Appends the escalation reason to state.flags when
        escalate_to_clinician is called.

    Args:
        tool_name: Name of the tool as returned by the LLM.
        raw_args:  JSON string of arguments from the LLM tool_call.
        state:     Current AgentState (mutated in place for flags).

    Returns:
        JSON string representation of the tool's return value.

    Raises:
        KeyError: If tool_name is not in TOOL_REGISTRY.
        ValueError: If raw_args cannot be parsed as JSON.
    """
    if tool_name not in TOOL_REGISTRY:
        error_msg = f"Unknown tool requested: '{tool_name}'"
        logger.error(error_msg)
        return json.dumps({"error": error_msg})

    try:
        args: dict = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        error_msg = f"Failed to parse tool arguments: {exc}"
        logger.error(error_msg)
        return json.dumps({"error": error_msg})

    func = TOOL_REGISTRY[tool_name]

    try:
        result = func(**args)
    except Exception as exc:
        error_msg = f"Tool '{tool_name}' raised an exception: {exc}"
        logger.error(error_msg, exc_info=True)
        return json.dumps({"error": error_msg})

    # Track escalations in agent state for downstream reporting.
    if tool_name == "escalate_to_clinician":
        state.flags.append(args.get("reason", "Unknown escalation reason"))

    # Serialise result — dicts become JSON objects, strings stay as-is.
    if isinstance(result, dict):
        return json.dumps(result)
    return str(result)


# ---------------------------------------------------------------------------
# Main agent entry point
# ---------------------------------------------------------------------------

def run_discharge_agent(patient_data: str) -> AgentState:
    """
    Run the ReAct agentic loop to generate a hospital discharge summary.

    The loop follows Reason → Act → Observe until either:
      a) The LLM returns a response with no tool_calls (final draft), or
      b) MAX_STEPS iterations are reached (safety guard).

    Each iteration:
      1. Send the full conversation history + tool schemas to Groq.
      2. If tool_calls are present: dispatch each tool, print a TRACE log,
         append "tool" role messages to history, and increment step_count.
      3. If no tool_calls: treat the message content as the final Markdown
         draft, save it to state.draft, and break.

    Args:
        patient_data: Full extracted text from the patient's PDF folder,
                      produced by parser.extract_patient_data().

    Returns:
        AgentState with:
          - draft: Final Markdown discharge summary (empty if loop exhausted).
          - flags: List of escalation reasons raised during the run.
          - step_count: Number of ReAct iterations performed.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY not found. Add it to your .env file."
        )

    client = Groq(api_key=api_key)

    # Initialise state and conversation history.
    state = AgentState(patient_data=patient_data)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Please analyse the following patient data and produce a "
                "complete discharge summary. Use the available tools as needed.\n\n"
                f"{patient_data}"
            ),
        },
    ]

    logger.info("Starting ReAct agent loop | model=%s | max_steps=%d", MODEL, MAX_STEPS)

    # -----------------------------------------------------------------------
    # ReAct loop
    # -----------------------------------------------------------------------
    while state.step_count < MAX_STEPS:
        logger.info("Step %d/%d — calling Groq API …", state.step_count + 1, MAX_STEPS)

        # ── [Reason] ────────────────────────────────────────────────────────
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            max_tokens=1500,
        )

        assistant_message = response.choices[0].message

        # Always append the raw assistant turn so the LLM sees its own history.
        messages.append(assistant_message.model_dump(exclude_none=True))

        tool_calls = assistant_message.tool_calls or []

        # ── [Done] ──────────────────────────────────────────────────────────
        if not tool_calls:
            final_content = assistant_message.content or ""
            state.draft = final_content.strip()
            _print_final(state.step_count + 1, state.draft)
            logger.info(
                "Agent finished — no tool calls. Draft length: %d chars.",
                len(state.draft),
            )
            break

        # ── [Act + Observe] ─────────────────────────────────────────────────
        state.step_count += 1
        reasoning = assistant_message.content or "(no reasoning text)"

        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            raw_args = tool_call.function.arguments
            tool_call_id = tool_call.id

            logger.info("Dispatching tool: %s | args: %s", tool_name, raw_args[:200])

            # Execute the tool.
            result_str = _dispatch_tool(tool_name, raw_args, state)

            # Parse args for trace display.
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed_args = {"raw": raw_args}

            # Parse result for trace display.
            try:
                result_display = json.loads(result_str)
            except json.JSONDecodeError:
                result_display = result_str

            # Print the human-readable TRACE block.
            _print_trace(
                step=state.step_count,
                reasoning=reasoning,
                tool_name=tool_name,
                args=parsed_args,
                result=result_display,
            )

            # Append the observation back into the conversation.
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": result_str,
                }
            )

    else:
        # Loop exhausted without a final draft — log a warning.
        logger.warning(
            "ReAct loop reached MAX_STEPS (%d) without a final draft. "
            "The last assistant message content has been saved as draft.",
            MAX_STEPS,
        )
        # Best-effort: save the last assistant content if available.
        last_content = messages[-1].get("content") or ""
        if isinstance(last_content, str):
            state.draft = last_content.strip()

    return state
