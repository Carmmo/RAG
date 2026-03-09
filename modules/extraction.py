"""
Module 1 - Extraction : Extraction de texte depuis des PDFs natifs.
Utilise pdfplumber en priorité, avec fallback sur PyMuPDF (fitz).
"""

import os
import logging
from pathlib import Path

import pdfplumber
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


def _extract_with_pdfplumber(pdf_path: str) -> str:
    """Extrait le texte d'un PDF avec pdfplumber."""
    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages_text.append(text)
            else:
                logger.warning(f"Page {i + 1} vide ou non extractible dans {pdf_path}")
    return "\n\n".join(pages_text)


def _extract_with_pymupdf(pdf_path: str) -> str:
    """Extrait le texte d'un PDF avec PyMuPDF (fallback)."""
    pages_text = []
    doc = fitz.open(pdf_path)
    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages_text.append(text)
        else:
            logger.warning(f"Page {i + 1} vide ou non extractible dans {pdf_path}")
    doc.close()
    return "\n\n".join(pages_text)


def extract(pdf_path: str, config: dict) -> str:
    """
    Extrait le texte d'un fichier PDF et le sauvegarde en .txt.

    Args:
        pdf_path: Chemin vers le fichier PDF.
        config: Dictionnaire de configuration (clé 'extraction').

    Returns:
        Le texte extrait.
    """
    pdf_path = str(pdf_path)
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Fichier PDF introuvable : {pdf_path}")

    extraction_cfg = config.get("extraction", {})
    library = extraction_cfg.get("library", "pdfplumber")
    output_dir = extraction_cfg.get("output_dir", "data/processed")

    logger.info(f"Extraction de {pdf_path} avec {library}")

    if library == "pymupdf":
        text = _extract_with_pymupdf(pdf_path)
    else:
        try:
            text = _extract_with_pdfplumber(pdf_path)
        except Exception as e:
            logger.warning(f"pdfplumber a echoue ({e}), fallback sur PyMuPDF")
            text = _extract_with_pymupdf(pdf_path)

    if not text.strip():
        logger.warning(f"Aucun texte extrait de {pdf_path}")
        return ""

    # Sauvegarde en .txt
    os.makedirs(output_dir, exist_ok=True)
    pdf_name = Path(pdf_path).stem
    output_path = os.path.join(output_dir, f"{pdf_name}.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    logger.info(f"Texte sauvegarde dans {output_path} ({len(text)} caracteres)")
    return text
