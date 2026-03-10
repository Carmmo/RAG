"""
Pipeline 2 - Inférence : Retrieval → Reranking → Génération.
"""

import logging
from typing import Dict, List, Optional

import torch
import numpy as np

from modules.retrieval import retrieve
from modules.reranking import rerank
from modules.generation import generate

logger = logging.getLogger(__name__)


def run_inference_pipeline(query: str, config: dict,
                           index_obj=None, chunks_store=None) -> Dict:
    """
    Exécute le pipeline d'inférence pour une requête.

    Args:
        query: Requête utilisateur.
        config: Dictionnaire de configuration complet.
        index_obj: Index pré-chargé (optionnel).
        chunks_store: Chunks pré-chargés (optionnel).

    Returns:
        Dict avec la réponse, les chunks utilisés, les scores, etc.
    """
    np.random.seed(42)
    torch.manual_seed(42)

    exp_id = config.get("experiment_id", "default")
    logger.info(f"=== Pipeline d'inference : {exp_id} ===")

    # Étape 1 : Retrieval
    retrieved_chunks = retrieve(query, index_obj, chunks_store, config)

    if not retrieved_chunks:
        logger.warning("Aucun chunk recupere, reponse vide")
        return {
            "answer": "Aucun contexte pertinent trouvé pour répondre à cette question.",
            "model": config.get("generation", {}).get("modele", "unknown"),
            "query": query,
            "chunks_used": [],
            "retrieved_count": 0,
            "reranked_count": 0,
        }

    # Étape 2 : Reranking
    reranked_chunks = rerank(query, retrieved_chunks, config)

    # Étape 3 : Génération
    result = generate(query, reranked_chunks, config)
    result["retrieved_count"] = len(retrieved_chunks)
    result["reranked_count"] = len(reranked_chunks)

    logger.info(f"=== Pipeline d'inference termine ===")
    return result


def run_inference_batch(queries: List[str], config: dict) -> List[Dict]:
    """
    Exécute le pipeline d'inférence pour un batch de requêtes.

    Args:
        queries: Liste de requêtes.
        config: Dictionnaire de configuration complet.

    Returns:
        Liste de résultats d'inférence.
    """
    results = []
    for i, query in enumerate(queries):
        logger.info(f"Question {i + 1}/{len(queries)}")
        result = run_inference_pipeline(query, config)
        results.append(result)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results
