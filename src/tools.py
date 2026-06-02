"""
tools.py

Defines callable tools that the LLM (via Groq's tool-use API) can invoke
during discharge summary analysis.

Each function is designed to be:
  - Described to the LLM via its docstring / schema definition.
  - Called by the agent framework when the LLM emits a tool_call.
  - Safe and side-effect-free, except for escalate_to_clinician which
    intentionally prints a critical terminal warning.

Usage in schema registration:
    The function signatures and docstrings here are the single source of
    truth for building the Groq `tools` list passed in the API request.
"""

import json
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool 1 – Clinical Escalation
# ---------------------------------------------------------------------------

def escalate_to_clinician(reason: str, conflicting_data: str) -> str:
    """
    Flag a critical clinical concern that requires immediate human review.

    WHEN TO CALL THIS TOOL
    ----------------------
    Call this tool whenever you encounter ANY of the following situations
    during discharge summary analysis:

    * A direct contradiction between two data points that cannot be resolved
      through reasoning alone (e.g., the patient is listed as both allergic
      to penicillin and prescribed amoxicillin at discharge).
    * Missing information that is clinically essential and cannot be inferred
      (e.g., no discharge diagnosis is present).
    * Abnormal lab values or vital signs that are outside safe ranges and
      have not been acknowledged or explained elsewhere in the document.
    * Any medication dosage that appears dangerously high or low compared to
      standard adult/paediatric ranges.
    * A conflict between admission medications and discharge medications that
      you cannot categorise as intentional (i.e., it is not clearly a new
      prescription or an intentional stop).
    * Any ambiguity that, if acted upon incorrectly by a clinician, could
      result in patient harm.

    IMPORTANT — DO NOT ATTEMPT TO RESOLVE ESCALATED ISSUES
    -------------------------------------------------------
    After calling this tool you MUST NOT speculate about, guess, or provide
    a resolution to the flagged issue. Your response after the tool call
    should acknowledge the flag and instruct the user to consult a
    qualified clinician. Do not continue reasoning about the conflict.

    Args:
        reason (str):
            A concise, plain-English description of WHY this issue requires
            human review. Be specific — include the clinical concern, the
            relevant section of the document, and why automated resolution
            is not safe. Example:
              "Patient's allergy list includes sulfonamides, but
               trimethoprim-sulfamethoxazole is listed under discharge
               medications with no documented rationale."

        conflicting_data (str):
            The raw or paraphrased data points that are in conflict or are
            missing, copied directly from the source document where possible.
            Include field names, values, and document section names. Example:
              "Allergy section: 'Sulfa drugs — severe rash'. "
              "Discharge medications: 'Co-trimoxazole 960 mg BD x 7 days'."

    Returns:
        str: A confirmation message stating that the issue has been flagged
             for clinician review. This return value should be relayed to
             the user as-is without modification.
    """
    border = "=" * 70
    message_lines = [
        border,
        "  [CRITICAL ESCALATION] — IMMEDIATE CLINICIAN REVIEW REQUIRED",
        border,
        f"  REASON          : {reason}",
        f"  CONFLICTING DATA: {conflicting_data}",
        border,
        "  ACTION REQUIRED : Do NOT act on automated output. A qualified",
        "                    clinician must review this before proceeding.",
        border,
    ]
    terminal_message = "\n".join(message_lines)

    # Print with a leading newline so it stands out in any log stream.
    print(f"\n{terminal_message}\n")
    logger.critical(
        "ESCALATION TRIGGERED | reason=%r | conflicting_data=%r",
        reason,
        conflicting_data,
    )

    confirmation = (
        f"ESCALATION FLAGGED: '{reason}' has been raised for clinician review. "
        "The LLM must NOT attempt to resolve this conflict. "
        "A qualified healthcare professional must review the conflicting data: "
        f"{conflicting_data}"
    )
    return confirmation


# ---------------------------------------------------------------------------
# Tool 2 – Medication Comparison
# ---------------------------------------------------------------------------

def compare_medications(
    admission_meds: list[str],
    discharge_meds: list[str],
) -> dict:
    """
    Compare admission and discharge medication lists to identify changes.

    Performs a structured set-based comparison between the medications a
    patient was taking on admission versus the medications prescribed at
    discharge. The result categorises each drug into one of three groups:
    started, stopped, or unchanged.

    WHEN TO CALL THIS TOOL
    ----------------------
    Call this tool whenever the discharge summary contains both an
    admission medication list and a discharge medication list and you need
    to produce a reconciliation report. Typical triggers include:

    * The summary explicitly contains sections labelled "Medications on
      Admission" and "Discharge Medications" (or similar headings).
    * The user asks about medication changes, reconciliation, or whether
      any drugs were added or removed during the hospital stay.
    * You need to verify whether a previously flagged medication concern
      (e.g., a stopped anticoagulant) is confirmed by the data.

    INPUT FORMAT GUIDELINES
    -----------------------
    * Each medication string should be the drug name only, optionally
      including dose and form if available, e.g.:
        "metformin 500 mg", "atorvastatin 40 mg", "aspirin"
    * Normalise to lowercase before passing to ensure accurate matching.
      The function performs case-insensitive comparison internally.
    * Include only the active medications, not PRN (as-needed) drugs
      unless they appear on both lists.
    * Do not include allergies, supplements, or OTC medications unless
      they are explicitly listed in the clinical medication sections.

    INTERPRETING THE RESULT
    -----------------------
    * "started"   — New medications begun during the hospital stay.
                    These should be reviewed for appropriateness and
                    patient counselling requirements.
    * "stopped"   — Medications discontinued during admission.
                    Verify whether the stop was intentional (e.g., held
                    peri-operatively) or an omission error.
    * "unchanged" — Medications continued without change.
                    Confirm dosages were not altered silently.

    If a medication appears in "stopped" AND a similar drug (same class,
    different dose) appears in "started", this may indicate a dose change
    or brand substitution — consider calling escalate_to_clinician if the
    change is unexpected and undocumented.

    Args:
        admission_meds (list[str]):
            List of medication name strings recorded at the time of
            hospital admission. May be empty if the patient had no
            prior medications.

        discharge_meds (list[str]):
            List of medication name strings prescribed at the point of
            hospital discharge. May be empty in exceptional cases.

    Returns:
        dict: A JSON-serialisable dictionary with exactly three keys:

            {
                "started":   list[str],   # in discharge, not in admission
                "stopped":   list[str],   # in admission, not in discharge
                "unchanged": list[str],   # in both lists
            }

            All lists are sorted alphabetically for consistent output.
            The dictionary is safe to serialise with json.dumps().

    Example:
        >>> compare_medications(
        ...     admission_meds=["metformin 500 mg", "lisinopril 10 mg", "aspirin 75 mg"],
        ...     discharge_meds=["metformin 500 mg", "lisinopril 10 mg", "atorvastatin 40 mg"],
        ... )
        {
            "started":   ["atorvastatin 40 mg"],
            "stopped":   ["aspirin 75 mg"],
            "unchanged": ["lisinopril 10 mg", "metformin 500 mg"],
        }
    """
    # Normalise to lowercase stripped strings to avoid trivial mismatches.
    admission_set = {med.strip().lower() for med in admission_meds if med.strip()}
    discharge_set = {med.strip().lower() for med in discharge_meds if med.strip()}

    started = sorted(discharge_set - admission_set)
    stopped = sorted(admission_set - discharge_set)
    unchanged = sorted(admission_set & discharge_set)

    result = {
        "started": started,
        "stopped": stopped,
        "unchanged": unchanged,
    }

    logger.info(
        "Medication comparison complete | started=%d stopped=%d unchanged=%d",
        len(started),
        len(stopped),
        len(unchanged),
    )

    # Validate serializability before returning (defensive check).
    json.dumps(result)

    return result
