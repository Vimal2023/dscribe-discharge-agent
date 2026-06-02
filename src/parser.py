"""
parser.py

Extracts text from all PDF files in a given patient folder.
Uses PyMuPDF (fitz) for fast native text extraction, and falls back to
Tesseract OCR for scanned medical images (pages with no extractable text).
"""

import os
import logging
from pathlib import Path
import fitz  # PyMuPDF
import pytesseract
from PIL import Image

# CRITICAL WINDOWS FIX: Point directly to the installed Tesseract executable
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

logger = logging.getLogger(__name__)

def extract_patient_data(patient_folder_path: str) -> str:
    """
    Iterate through all PDF files in *patient_folder_path*, extract text
    from every page. Uses OCR if native text is missing.
    """
    folder = Path(patient_folder_path)

    if not folder.exists():
        logger.error("Patient folder does not exist: %s", folder)
        return ""

    if not folder.is_dir():
        logger.error("Provided path is not a directory: %s", folder)
        return ""

    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        logger.warning("No PDF files found in: %s", folder)
        return ""

    all_text_parts: list[str] = []

    for pdf_path in pdf_files:
        filename = pdf_path.name
        logger.info("Processing: %s", filename)
        print(f"[INFO] Extracting text from {filename}...")

        try:
            document_text = _extract_text_with_ocr(pdf_path)
        except Exception as exc:
            logger.error("Failed to process '%s': %s", filename, exc, exc_info=True)
            document_text = f"[Error reading file: {exc}]"

        section = f"\n--- Document: {filename} ---\n{document_text}"
        all_text_parts.append(section)

    return "\n".join(all_text_parts)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_text_with_ocr(pdf_path: Path) -> str:
    """
    Open a single PDF and extract text page-by-page using PyMuPDF.
    If a page has no text (scanned image), it falls back to Tesseract OCR.
    """
    page_texts: list[str] = []

    try:
        # Open PDF with PyMuPDF
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        
        for page_number, page in enumerate(doc, start=1):
            print(f"       -> Scanning page {page_number}/{total_pages}")
            try:
                # Attempt 1: Extract digital text directly
                text = page.get_text()
                
                # Attempt 2: If no text is found, run OCR on the page image
                if not text or not text.strip():
                    logger.debug("Page %d has no native text. Running OCR...", page_number)
                    
                    # Render page to an image (dpi=200 is a good balance for OCR speed/accuracy)
                    pix = page.get_pixmap(dpi=200)
                    
                    # Convert PyMuPDF pixmap to PIL Image
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    
                    # Run Tesseract OCR to extract text from the image
                    text = pytesseract.image_to_string(img)
                    
                if text and text.strip():
                    page_texts.append(text.strip())
                else:
                    page_texts.append(f"[Page {page_number} is completely empty]")
                    
            except Exception as exc:
                logger.warning("Error on page %d: %s", page_number, exc)
                page_texts.append(f"[Error on page {page_number}: {exc}]")
                
        doc.close()
    except Exception as e:
        raise RuntimeError(f"Failed to open document: {e}")

    return "\n".join(page_texts)