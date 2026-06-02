"""
main.py

FastAPI application entry point for the DScribe Discharge Agent.

Endpoints
---------
POST /process_patient/{patient_folder_name}
    Full pipeline:
      1. Extract text from all PDFs in data/{patient_folder_name}/
      2. Run the ReAct discharge-summary agent (agent.py)
      3. Simulate a doctor's stylistic edit (doctor_sim.py)
      4. Compute the Levenshtein edit-distance reward
      5. Return JSON with the final draft, escalation flags, and reward score

GET /health
    Liveness probe — returns {"status": "ok"}.

Running
-------
From the project root:
    uvicorn src.main:app --reload --port 8000

Or directly (if CWD is src/):
    python main.py
"""

import logging
import os
import sys
import time
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Path bootstrap — allow running from project root OR from src/
# ---------------------------------------------------------------------------

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# Project root is one level above src/
_PROJECT_ROOT = _SRC_DIR.parent

load_dotenv(_PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# Local imports (after path bootstrap)
# ---------------------------------------------------------------------------

from agent import run_discharge_agent          # noqa: E402
from doctor_sim import calculate_reward, simulate_doctor_edit  # noqa: E402
from parser import extract_patient_data        # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="DScribe Discharge Agent API",
    description=(
        "Agentic AI pipeline that reads patient PDFs, generates a structured "
        "discharge summary via a ReAct LLM loop, simulates doctor edits, and "
        "returns a quality reward score."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---------------------------------------------------------------------------
# CORS — allow all origins for local development.
# Tighten allow_origins in production to your frontend domain(s).
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------------------


class ProcessPatientResponse(BaseModel):
    """JSON body returned by POST /process_patient/{patient_folder_name}."""

    patient_folder: str
    final_draft: str
    escalation_flags_triggered: list[str]
    edit_distance_score: float
    agent_steps_used: int
    processing_time_seconds: float


# ---------------------------------------------------------------------------
# Middleware — request timing
# ---------------------------------------------------------------------------


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Attach X-Process-Time header (milliseconds) to every response."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
    return response


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["Ops"])
async def health_check():
    """Liveness probe. Returns 200 OK when the service is running."""
    return {"status": "ok", "service": "dscribe-discharge-agent"}


@app.post(
    "/process_patient/{patient_folder_name}",
    response_model=ProcessPatientResponse,
    status_code=status.HTTP_200_OK,
    tags=["Agent"],
    summary="Run the full discharge-summary pipeline for a patient folder.",
    response_description=(
        "JSON containing the final Markdown draft, any escalation flags "
        "raised by the agent, and the Levenshtein edit-distance reward."
    ),
)
async def process_patient(patient_folder_name: str):
    """
    Execute the full DScribe pipeline for a named patient folder.

    **Steps performed:**
    1. Resolve `data/{patient_folder_name}/` relative to the project root.
    2. Extract text from all PDFs in that folder (pdfplumber + OCR fallback).
    3. Run the ReAct discharge-summary agent (up to 10 reasoning steps).
    4. Simulate a doctor's stylistic corrections with regex rules.
    5. Compute the Levenshtein edit distance between agent draft and edited draft.
    6. Return a structured JSON response.

    **Path parameter:**
    - `patient_folder_name`: Name of the subfolder inside `data/` that
      contains the patient's PDF files (e.g., `patient_001`).

    **Errors:**
    - `404` — Folder does not exist or contains no PDF files.
    - `500` — Unexpected error during processing (details in `detail` field).
    """
    start_time = time.perf_counter()

    # ── 1. Resolve patient folder ────────────────────────────────────────────
    patient_folder = _PROJECT_ROOT / "data" / patient_folder_name
    logger.info("Received request for patient folder: %s", patient_folder)

    if not patient_folder.exists() or not patient_folder.is_dir():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Patient folder '{patient_folder_name}' not found at "
                f"'{patient_folder}'. "
                "Ensure the folder exists inside the 'data/' directory."
            ),
        )

    # ── 2. Extract patient text from PDFs ───────────────────────────────────
    logger.info("Extracting text from PDFs …")
    try:
        patient_data = extract_patient_data(str(patient_folder))
        # HACK: Keep only the first 15,000 characters (~3,500 tokens)
        # This prevents Groq's 6000 TPM limit error while ensuring the agent
        # gets the most critical admission/discharge notes from the early pages.
        patient_data = patient_data[:4000]
    except Exception as exc:
        logger.error("PDF extraction failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract patient data: {exc}",
        )

    if not patient_data.strip():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No readable text found in '{patient_folder_name}'. "
                "Ensure the folder contains valid PDF files."
            ),
        )

    # ── 3. Run the ReAct agent ───────────────────────────────────────────────
    logger.info("Starting ReAct discharge agent …")
    try:
        agent_state = run_discharge_agent(patient_data)
    except EnvironmentError as exc:
        # Missing GROQ_API_KEY — return 500 with a clear message.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error("Agent run failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent encountered an error: {exc}",
        )

    agent_draft = agent_state.draft
    if not agent_draft:
        logger.warning("Agent returned an empty draft.")

    # ── 4. Simulate doctor edit ──────────────────────────────────────────────
    logger.info("Simulating doctor edit …")
    try:
        doctor_edited_draft = simulate_doctor_edit(agent_draft)
    except Exception as exc:
        logger.error("Doctor simulation failed: %s", exc, exc_info=True)
        # Non-fatal — fall back to using the agent draft unmodified.
        doctor_edited_draft = agent_draft

    # ── 5. Calculate reward ──────────────────────────────────────────────────
    try:
        edit_distance = calculate_reward(agent_draft, doctor_edited_draft)
    except Exception as exc:
        logger.error("Reward calculation failed: %s", exc, exc_info=True)
        edit_distance = -1.0  # Sentinel indicating calculation error.

    elapsed = round(time.perf_counter() - start_time, 3)

    logger.info(
        "Pipeline complete | folder=%s | steps=%d | flags=%d | "
        "edit_distance=%.0f | elapsed=%.3fs",
        patient_folder_name,
        agent_state.step_count,
        len(agent_state.flags),
        edit_distance,
        elapsed,
    )

    # ── 6. Return JSON response ──────────────────────────────────────────────
    return ProcessPatientResponse(
        patient_folder=patient_folder_name,
        final_draft=doctor_edited_draft,
        escalation_flags_triggered=agent_state.flags,
        edit_distance_score=edit_distance,
        agent_steps_used=agent_state.step_count,
        processing_time_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# Global exception handler — catch-all for unhandled errors
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.critical("Unhandled exception on %s: %s", request.url, exc, exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": f"Internal server error: {exc}"},
    )


# ---------------------------------------------------------------------------
# Dev runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )