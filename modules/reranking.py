"""
Module 7 - Reranking : Réordonnancement des chunks récupérés avec un cross-encoder.
Modèles : ms-marco-MiniLM-L-6-v2, ms-marco-electra-base.
"""

import logging
from typing import List, Dict

import torch

logger = logging.getLogger(__name__)

# Mapping des noms courts vers les noms HuggingFace
RERANKING_MODELS = {
    "ms-marco-MiniLM-L-6-v2": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "ms-marco-electra-base": "cross-encoder/ms-marco-electra-base",
}

_reranker_cache = {}


def _get_reranker(model_name: str):
    """Charge ou récupère un modèle cross-encoder."""
    if model_name not in _reranker_cache:
        from sentence_transformers import CrossEncoder

        hf_name = RERANKING_MODELS.get(model_name, model_name)
        logger.info(f"Chargement du reranker {hf_name}")
        model = CrossEncoder(hf_name, max_length=512)
        _reranker_cache[model_name] = model
    return _reranker_cache[model_name]


def rerank(query: str, chunks: List[Dict], config: dict) -> List[Dict]:
    """
    Réordonne les chunks par pertinence via un cross-encoder.

    Args:
        query: Requête utilisateur.
        chunks: Liste de chunks issus du retrieval.
        config: Dictionnaire de configuration (clé 'reranking').

    Returns:
        Liste de chunks réordonnés (tronquée à chunks_sortie).
    """
    reranking_cfg = config.get("reranking", {})

    if not reranking_cfg.get("enabled", False):
        logger.info("Reranking desactive")
        return chunks

    model_name = reranking_cfg.get("modele", "ms-marco-MiniLM-L-6-v2")
    chunks_entree = reranking_cfg.get("chunks_entree", 10)
    chunks_sortie = reranking_cfg.get("chunks_sortie", 3)

    # Limiter l'entrée
    candidates = chunks[:chunks_entree]

    if not candidates:
        logger.warning("Aucun chunk a reranker")
        return []

    logger.info(f"Reranking de {len(candidates)} chunks avec {model_name}")

    reranker = _get_reranker(model_name)

    # Préparer les paires (query, chunk_text)
    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)

    # Assigner les scores et trier
    for c, score in zip(candidates, scores):
        c["rerank_score"] = float(score)

    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

    # Tronquer à chunks_sortie et réassigner les rangs
    results = candidates[:chunks_sortie]
    for i, c in enumerate(results):
        c["rank"] = i

    logger.info(f"Reranking termine : {len(results)} chunks retenus")

    # Libérer la mémoire GPU si disponible
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results
