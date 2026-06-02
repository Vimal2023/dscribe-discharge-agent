# DScribe Discharge Agent

An agentic AI system that transforms messy, scanned patient source notes into structured, clinically safe discharge summaries with built-in guardrails and learning mechanisms.

## Overview

DScribe Discharge Agent is an intelligent system designed to bridge the gap between raw, unstructured patient notes (often scanned or handwritten) and standardized clinical discharge summaries. Leveraging a custom-built ReAct agent loop powered by Groq's LLaMA 3.1 (8B) model, the system:

- **Extracts** patient information, admission details, clinical course, medications, and discharge plans from source documents
- **Structures** findings into a standardized discharge summary format
- **Validates** clinical safety by refusing to fabricate missing data and explicitly escalating ambiguous cases
- **Learns** from physician feedback through simulated edits and edit-distance metrics

## Architecture

### Core Design Philosophy

We built a **from-scratch ReAct agent loop** in pure Python, deliberately avoiding heavy frameworks (e.g., LangChain) to maintain fine-grained control over:

- Agent decision logic and tool invocation
- Clinical safety constraints
- Error handling and escalation flows
- Feedback integration and reward signals

### Technology Stack

- **LLM:** Groq API (`llama-3.1-8b-instant`) — fast, cost-effective inference
- **Backend:** FastAPI for REST API endpoints
- **Agent Engine:** Custom Python ReAct loop with structured tool calling
- **Document Processing:** PyMuPDF (native PDF) + Tesseract OCR (scanned images)

### High-Level Flow

```
Patient Notes (PDF/Scans)
       ↓
   [PDF/OCR Parser]
       ↓
 [Structured Extraction]
       ↓
[ReAct Agent Loop]
  - Extract patient info
  - Summarize clinical course
  - Reconcile medications
  - Validate completeness
  - Escalate if needed
       ↓
[Discharge Summary Draft]
       ↓
[Doctor Feedback / Simulation]
       ↓
[Levenshtein Edit Distance]
       ↓
[Accuracy Signal & Learning]
```

## Data Ingestion

### PDF Processing

- **PyMuPDF** is used as the primary ingestion mechanism for native PDFs, extracting text directly and reliably
- Supports multi-page documents with efficient text recovery

### OCR Fallback for Scanned Documents

- **Tesseract OCR** via `pytesseract` handles scanned medical images and handwritten notes
- Automatically invoked when PyMuPDF extraction yields insufficient text
- Handles common medical document layouts and varied image quality

## Enforcing Clinical Guardrails (Part 1)

### Strict Anti-Fabrication Policy

The agent **refuses to hallucinate or invent data**. Key mechanisms:

1. **Missing Data Detection:**
   - If lab results, vital signs, or test reports are absent from source documents, the agent explicitly flags them
   - Uses the `escalate_to_clinician` tool to surface ambiguities

2. **Escalation Tool:**
   - When contradictions or gaps are detected, the agent generates structured escalation flags
   - Examples: "Missing lab results and hospital course details" or "Conflicting discharge medication list"

3. **Medication Reconciliation:**
   - **Programmatic Diffing:** Compares admission and discharge medication lists
   - Categorizes medications as:
     - **Started:** New medications initiated during stay
     - **Stopped:** Medications discontinued
     - **Unchanged:** Medications continued from admission
   - Prevents medication errors through explicit reconciliation

## Learning from Doctor Edits (Part 2)

### Doctor Feedback Loop

To close the learning loop, we implemented a **stretch goal** for continuous improvement:

1. **Doctor Simulation (`doctor_sim.py`):**
   - Simulates realistic physician edits to discharge summaries
   - Introduces corrections, clarifications, and formatting adjustments
   - Preserves clinical intent while improving clarity and accuracy

2. **Levenshtein Edit Distance:**
   - Calculates the **character-level edit distance** between draft and doctor-edited versions
   - Serves as a quantitative accuracy/quality signal
   - Lower distance indicates better initial draft quality
   - Accumulates data for fine-tuning and model selection

3. **Feedback Integration:**
   - Edit patterns inform agent prompting refinements
   - Identifies common error types and corrects agent behavior
   - Enables data-driven iterative improvement

## Run Instructions

### 1. Set Up Virtual Environment

```bash
python -m venv venv
```

### 2. Activate Virtual Environment

**On Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**On macOS/Linux:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root and add your Groq API key:

```
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Run the FastAPI Server

```bash
uvicorn src.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`. Interactive API docs are at `http://127.0.0.1:8000/docs`.

### 6. Process a Patient

Example request:
```bash
curl -X POST http://127.0.0.1:8000/process_patient/patient_1
```

## Project Structure

```
dscribe-discharge-agent/
├── src/
│   ├── agent.py          # ReAct agent loop implementation
│   ├── main.py           # FastAPI application entry point
│   ├── doctor_sim.py     # Doctor feedback simulation
│   ├── parser.py         # PDF/OCR text extraction
│   ├── tools.py          # Agent tools (escalation, diffing, etc.)
├── data/
│   ├── patient_1/        # Sample patient source documents
│   ├── patient_2/
├── outputs/              # Generated discharge summary traces
├── requirements.txt      # Python dependencies
├── .env                  # Environment variables (not in version control)
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

## Video Demonstration

<!-- TODO: Add link to project demonstration video -->
[Coming soon: Video walkthrough of DScribe Discharge Agent in action]

---

**Built with precision for clinical safety and agentic AI transparency.**
