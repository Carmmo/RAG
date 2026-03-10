"""
Pipeline 1 - Indexation : Extraction → Nettoyage → Chunking → Embedding → Indexation.
"""

import os
import logging
from pathlib import Path

import torch
import numpy as np

from modules.extraction import extract
from modules.cleaning import clean
from modules.chunking import chunk
from modules.embedding import embed
from modules.indexing import index

logger = logging.getLogger(__name__)


def run_indexing_pipeline(config: dict) -> None:
    """
    Exécute le pipeline d'indexation complet.

    Args:
        config: Dictionnaire de configuration complet.
    """
    # Reproductibilité
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    exp_id = config.get("experiment_id", "default")
    logger.info(f"=== Pipeline d'indexation : {exp_id} ===")

    # Récupérer les PDFs à traiter
    raw_dir = config.get("data", {}).get("raw_dir", "data/raw")
    pdf_files = list(Path(raw_dir).glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"Aucun PDF trouve dans {raw_dir}")
        return

    logger.info(f"{len(pdf_files)} PDF(s) a traiter")

    all_chunks = []

    for pdf_path in pdf_files:
        # Étape 1 : Extraction
        logger.info(f"--- Traitement de {pdf_path.name} ---")
        text = extract(str(pdf_path), config)

        if not text.strip():
            logger.warning(f"Texte vide pour {pdf_path.name}, ignore")
            continue

        # Étape 2 : Nettoyage
        text = clean(text, config)

        # Étape 3 : Chunking
        chunks = chunk(text, config)

        # Ajouter la source
        for c in chunks:
            c["source"] = pdf_path.name

        all_chunks.extend(chunks)

    if not all_chunks:
        logger.error("Aucun chunk genere, arret du pipeline")
        return

    # Renuméroter les chunk_id globalement
    for i, c in enumerate(all_chunks):
        c["chunk_id"] = i

    logger.info(f"Total : {len(all_chunks)} chunks a embedder")

    # Étape 4 : Embedding
    vectors, enriched_chunks = embed(all_chunks, config)

    # Étape 5 : Indexation
    index(vectors, enriched_chunks, config)

    # Nettoyage mémoire GPU si disponible
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info(f"=== Pipeline d'indexation termine pour {exp_id} ===")
