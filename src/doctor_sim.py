"""
doctor_sim.py

Implements "Part 2: Learning from Doctor Edits".

This module simulates the feedback loop between an AI-generated discharge
summary draft and a reviewing clinician, and distils the clinician's edits
into a reusable 1-sentence rule that can be injected into future runs.

Workflow
--------
1. simulate_doctor_edit()   – Apply deterministic, regex-based edits that
                              represent a doctor's stylistic preferences.
2. calculate_reward()       – Quantify how much the doctor changed the draft
                              using Levenshtein edit distance (lower = better).
3. extract_doctor_rule()    – Ask a Groq LLM to generalise the diff into a
                              single actionable instruction for future runs.

The extracted rule is written to a .txt file so the main agent can prepend it
to the system prompt on subsequent patient runs, creating a RLHF-style loop
without any gradient updates.

Environment variables required (place in .env):
    GROQ_API_KEY=<your_groq_api_key>
"""

import logging
import os
import re

from dotenv import load_dotenv
from groq import Groq
from Levenshtein import distance as levenshtein_distance

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RULE_EXTRACTION_MODEL = "llama3-70b-8192"

# Path where the extracted doctor rule will be persisted between runs.
RULES_FILE = os.path.join(os.path.dirname(__file__), "..", "doctor_rules.txt")

# ---------------------------------------------------------------------------
# Regex edit rules applied by simulate_doctor_edit()
# ---------------------------------------------------------------------------
# Each entry is a tuple of (compiled_pattern, replacement_string).
# Rules are applied in order; earlier rules take precedence.
# The replacement strings use a terse, clinically appropriate style.

_EDIT_RULES: list[tuple[re.Pattern, str]] = [
    # Rule 1 — Rewrite any "Discharge Condition:" sentence to a single brief line.
    # Matches the label plus any text up to (but not including) the next Markdown
    # heading, blank line, or end-of-string.
    (
        re.compile(
            r"(?im)^(Discharge\s+Condition\s*:)[^\n]*(?:\n(?!#|\s*\n)[^\n]*)*",
        ),
        "Discharge Condition: Stable.",
    ),
    # Rule 2 — Replace verbose "The patient was discharged in a stable condition"
    # variants with a concise equivalent.
    (
        re.compile(
            r"(?i)the patient was discharged in (?:a )?(?:good|stable|satisfactory|"
            r"improved|improving|fair|reasonable) condition[^.]*\.",
        ),
        "Patient discharged in stable condition.",
    ),
    # Rule 3 — Shorten wordy follow-up instructions.
    # e.g. "The patient should follow up with their GP in 2 weeks" → "Follow up with GP in 2 weeks."
    (
        re.compile(
            r"(?i)the patient should follow[\s-]?up with (?:their|his|her|the) "
            r"(GP|general practitioner|primary care physician|specialist|cardiologist|"
            r"oncologist|neurologist|endocrinologist|rheumatologist|[a-z ]+?) "
            r"(?:in|within|after) ([^.]+)\.",
        ),
        r"Follow up with \1 in \2.",
    ),
    # Rule 4 — Remove filler phrases that add length without clinical value.
    (
        re.compile(
            r"(?i)\b(it is (?:important|essential|crucial|critical|vital) (?:to note |"
            r"that )?|please note that |it should be noted that )",
        ),
        "",
    ),
    # Rule 5 — Normalise "at the time of discharge" → "at discharge".
    (
        re.compile(r"(?i)\bat the time of discharge\b"),
        "at discharge",
    ),
]


# ---------------------------------------------------------------------------
# 1. Simulated doctor edit
# ---------------------------------------------------------------------------

def simulate_doctor_edit(agent_draft: str) -> str:
    """
    Apply a fixed set of deterministic regex-based edits to the agent's draft,
    simulating the stylistic corrections a reviewing clinician would make.

    The editing rules enforce the following preferences:
      - "Discharge Condition:" lines are collapsed to a single brief sentence.
      - Verbose descriptions of discharge status are shortened.
      - Wordy follow-up instructions are rewritten in imperative style.
      - Filler phrases with no clinical value are removed.
      - "at the time of discharge" is shortened to "at discharge".

    These rules are intentionally deterministic so that the reward function
    and rule extractor can operate on stable, reproducible diffs.

    Args:
        agent_draft (str):
            The raw Markdown discharge summary produced by run_discharge_agent().

    Returns:
        str: The edited draft with all applicable rules applied. If no rule
             matches any part of the draft, the original text is returned
             unchanged.
    """
    if not agent_draft.strip():
        logger.warning("simulate_doctor_edit received an empty draft.")
        return agent_draft

    edited = agent_draft
    matched_rules: list[str] = []

    for pattern, replacement in _EDIT_RULES:
        new_text, n_subs = pattern.subn(replacement, edited)
        if n_subs > 0:
            matched_rules.append(f"  • Pattern '{pattern.pattern[:60]}…' → {n_subs} substitution(s)")
            edited = new_text

    if matched_rules:
        logger.info("simulate_doctor_edit applied %d rule(s):\n%s", len(matched_rules), "\n".join(matched_rules))
    else:
        logger.info("simulate_doctor_edit: no rules matched — draft returned unchanged.")

    return edited


# ---------------------------------------------------------------------------
# 2. Reward calculation
# ---------------------------------------------------------------------------

def calculate_reward(agent_draft: str, doctor_edited_draft: str) -> float:
    """
    Compute a reward signal from the Levenshtein edit distance between the
    agent's original draft and the doctor's edited version.

    Interpretation
    --------------
    The returned value is the **raw character-level edit distance** (number of
    single-character insertions, deletions, or substitutions required to
    transform agent_draft into doctor_edited_draft).

      - Distance = 0    → Doctor made no changes; draft was perfect.
      - Distance > 0    → Doctor made edits; lower is better.
      - High distance   → Significant stylistic or content mismatch.

    This value can be used as a penalty in a reward model:
        reward = -calculate_reward(agent_draft, doctor_edited_draft)

    Or normalised by draft length to get a relative score:
        normalised = 1 - (distance / max(len(agent_draft), len(doctor_edited_draft)))

    Args:
        agent_draft (str):
            The original Markdown draft produced by the agent before any
            doctor review.

        doctor_edited_draft (str):
            The revised draft after the doctor (or simulate_doctor_edit())
            has applied corrections.

    Returns:
        float: The Levenshtein edit distance between the two strings.
               Returns 0.0 if both inputs are identical.
               Returns float(len(doctor_edited_draft)) if agent_draft is empty.
    """
    if agent_draft == doctor_edited_draft:
        logger.info("calculate_reward: drafts are identical — distance = 0.")
        return 0.0

    dist = float(levenshtein_distance(agent_draft, doctor_edited_draft))

    # Compute a normalised ratio for logging context.
    max_len = max(len(agent_draft), len(doctor_edited_draft), 1)
    similarity = round(1.0 - (dist / max_len), 4)

    logger.info(
        "calculate_reward | edit_distance=%.0f | similarity=%.4f | "
        "agent_len=%d | doctor_len=%d",
        dist,
        similarity,
        len(agent_draft),
        len(doctor_edited_draft),
    )

    return dist


# ---------------------------------------------------------------------------
# 3. Rule extraction via Groq LLM
# ---------------------------------------------------------------------------

def extract_doctor_rule(agent_draft: str, doctor_edited_draft: str) -> str:
    """
    Use a Groq LLM to generalise the clinician's edits into a single,
    reusable 1-sentence instruction that can be prepended to the agent's
    system prompt on future patient runs.

    Process
    -------
    1. The function shows the LLM both the original and edited drafts.
    2. The LLM is asked to identify the most significant stylistic or
       content change and express it as a concise, imperative instruction.
    3. The extracted rule is printed to the terminal, logged, and appended
       to RULES_FILE (one rule per line) for persistence between runs.

    Rule format contract
    --------------------
    The LLM is instructed to output exactly one sentence starting with an
    imperative verb (e.g., "Always …", "Never …", "When writing …",
    "Rewrite … as …"). The rule must be general enough to apply to any
    future patient, not just the current one.

    Args:
        agent_draft (str):
            The original Markdown discharge summary produced by the agent.

        doctor_edited_draft (str):
            The revised draft after the doctor applied corrections.

    Returns:
        str: A single-sentence instruction distilled from the doctor's edits.
             If both drafts are identical, returns a fixed "no change" string.
             If the Groq API call fails, returns a best-effort fallback string
             and logs the error.

    Side-effects:
        Appends the extracted rule as a new line to RULES_FILE so it
        persists across runs. Creates the file if it does not exist.
    """
    if agent_draft.strip() == doctor_edited_draft.strip():
        no_change = "No edits were made by the doctor; no new rule extracted."
        logger.info(extract_doctor_rule.__name__ + ": " + no_change)
        return no_change

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not found. Add it to your .env file.")

    client = Groq(api_key=api_key)

    prompt = f"""\
You are a clinical documentation quality analyst.

Below are two versions of a hospital discharge summary:

=== ORIGINAL (AI-generated) ===
{agent_draft}

=== EDITED (doctor-reviewed) ===
{doctor_edited_draft}

Your task:
Identify the most significant and repeatable change the doctor made across the
two versions. Express it as a SINGLE SENTENCE starting with an imperative verb
(e.g., "Always …", "Never …", "When …", "Rewrite …").

The rule must be:
  - General enough to apply to any future patient discharge summary.
  - Focused on style, structure, or clinical language — not patient-specific facts.
  - Concise: one sentence, no more than 30 words.

Output ONLY the single sentence rule. No explanation, no preamble, no quotation marks.
"""

    logger.info("Calling Groq LLM to extract doctor rule …")

    try:
        response = client.chat.completions.create(
            model=RULE_EXTRACTION_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
            temperature=0.2,   # Low temperature for consistent, deterministic output.
        )
        rule: str = response.choices[0].message.content.strip()
    except Exception as exc:
        logger.error("extract_doctor_rule: Groq API call failed: %s", exc, exc_info=True)
        rule = "Always write discharge condition as a single brief sentence."

    # Sanitise: strip any surrounding quotes the model might add.
    rule = rule.strip('"\'').strip()

    # Persist the rule to disk so it survives between runs.
    _append_rule_to_file(rule)

    # Print visibly to the terminal.
    border = "─" * 68
    print(
        f"\n{'━' * 68}\n"
        f"  DOCTOR RULE EXTRACTED\n"
        f"{border}\n"
        f"  Rule: {rule}\n"
        f"  Saved to: {os.path.abspath(RULES_FILE)}\n"
        f"{'━' * 68}\n"
    )

    return rule


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _append_rule_to_file(rule: str) -> None:
    """
    Append *rule* as a new line to RULES_FILE.

    Creates the file (and any missing parent directories) if it does not
    already exist.

    Args:
        rule: The single-sentence instruction to persist.
    """
    rules_path = os.path.abspath(RULES_FILE)
    os.makedirs(os.path.dirname(rules_path), exist_ok=True)

    with open(rules_path, "a", encoding="utf-8") as fh:
        fh.write(rule + "\n")

    logger.info("Rule appended to: %s", rules_path)
