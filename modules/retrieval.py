"""
Module 6 - Retrieval : Recherche de chunks pertinents selon la requête.
Stratégies : dense, sparse (BM25), hybride.
"""

import os
import pickle
import logging
from typing import List, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


def _load_index_and_chunks(config: dict):
    """Charge l'index et les chunks depuis le disque."""
    exp_id = config.get("experiment_id", "default")
    index_dir = os.path.join("indexes", exp_id)

    # Charger les chunks
    chunks_path = os.path.join(index_dir, "chunks.pkl")
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    # Charger les vecteurs
    vectors_path = os.path.join(index_dir, "vectors.npy")
    vectors = np.load(vectors_path)

    # Charger l'index faiss si disponible
    indexing_cfg = config.get("indexing", {})
    library = indexing_cfg.get("library", "faiss")
    idx = None

    if indexing_cfg.get("enabled", True):
        if library == "faiss":
            import faiss
            index_path = os.path.join(index_dir, "index.faiss")
            if os.path.exists(index_path):
                idx = faiss.read_index(index_path)
        elif library == "annoy":
            from annoy import AnnoyIndex
            index_path = os.path.join(index_dir, "index.annoy")
            if os.path.exists(index_path):
                dim = vectors.shape[1]
                metric_map = {"cosinus": "angular", "l2": "euclidean", "produit_scalaire": "dot"}
                metric = indexing_cfg.get("metrique_distance", "cosinus")
                idx = AnnoyIndex(dim, metric_map.get(metric, "angular"))
                idx.load(index_path)

    return idx, vectors, chunks


def _embed_query(query: str, config: dict) -> np.ndarray:
    """Génère l'embedding de la requête."""
    import copy
    from modules.embedding import embed

    query_chunk = [{"chunk_id": -1, "text": query, "tokens_approx": len(query.split())}]

    config_copy = copy.deepcopy(config)
    embedding_cfg = config_copy.get("embedding", {})
    prefix_cfg = embedding_cfg.get("prefixe_contexte", {})
    if prefix_cfg.get("enabled", False):
        original_prefix = prefix_cfg.get("valeur", "")
        if "passage:" in original_prefix:
            prefix_cfg["valeur"] = "query: "

    vectors, _ = embed(query_chunk, config_copy)
    return vectors[0]


def _dense_retrieval(query: str, idx, vectors: np.ndarray, chunks: List[Dict],
                     config: dict, top_k: int) -> List[Dict]:
    """Retrieval dense via index vectoriel."""
    query_vec = _embed_query(query, config)
    query_vec = query_vec.reshape(1, -1)

    indexing_cfg = config.get("indexing", {})
    metric = indexing_cfg.get("metrique_distance", "cosinus")

    if metric == "cosinus":
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm

    if idx is not None:
        library = indexing_cfg.get("library", "faiss")
        if library == "faiss":
            distances, indices = idx.search(query_vec, top_k)
            results = []
            for i, (dist, chunk_idx) in enumerate(zip(distances[0], indices[0])):
                if chunk_idx == -1:
                    continue
                chunk = chunks[chunk_idx].copy()
                chunk["score"] = float(dist)
                chunk["rank"] = i
                results.append(chunk)
            return results

        elif library == "annoy":
            indices, distances = idx.get_nns_by_vector(query_vec[0], top_k, include_distances=True)
            results = []
            for i, (chunk_idx, dist) in enumerate(zip(indices, distances)):
                chunk = chunks[chunk_idx].copy()
                chunk["score"] = float(1.0 / (1.0 + dist))
                chunk["rank"] = i
                results.append(chunk)
            return results

    # Fallback : brute force
    if metric in ("cosinus", "produit_scalaire"):
        scores = np.dot(vectors, query_vec.T).flatten()
    else:
        scores = -np.linalg.norm(vectors - query_vec, axis=1)

    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for i, chunk_idx in enumerate(top_indices):
        chunk = chunks[chunk_idx].copy()
        chunk["score"] = float(scores[chunk_idx])
        chunk["rank"] = i
        results.append(chunk)
    return results


def _sparse_retrieval(query: str, chunks: List[Dict], top_k: int) -> List[Dict]:
    """Retrieval sparse via BM25."""
    from rank_bm25 import BM25Okapi

    corpus = [c["text"].split() for c in chunks]
    bm25 = BM25Okapi(corpus)
    query_tokens = query.split()
    scores = bm25.get_scores(query_tokens)

    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for i, chunk_idx in enumerate(top_indices):
        chunk = chunks[chunk_idx].copy()
        chunk["score"] = float(scores[chunk_idx])
        chunk["rank"] = i
        results.append(chunk)
    return results


def _hybrid_retrieval(query: str, idx, vectors: np.ndarray, chunks: List[Dict],
                      config: dict, top_k: int) -> List[Dict]:
    """Retrieval hybride : fusion des scores dense + sparse."""
    dense_results = _dense_retrieval(query, idx, vectors, chunks, config, top_k * 2)
    sparse_results = _sparse_retrieval(query, chunks, top_k * 2)

    # Normaliser les scores dans [0, 1]
    def _normalize_scores(results: List[Dict]) -> Dict[int, float]:
        if not results:
            return {}
        scores = [r["score"] for r in results]
        min_s, max_s = min(scores), max(scores)
        range_s = max_s - min_s if max_s != min_s else 1.0
        return {r["chunk_id"]: (r["score"] - min_s) / range_s for r in results}

    dense_scores = _normalize_scores(dense_results)
    sparse_scores = _normalize_scores(sparse_results)

    # Fusion RRF (Reciprocal Rank Fusion)
    all_chunk_ids = set(dense_scores.keys()) | set(sparse_scores.keys())
    fused = {}
    for cid in all_chunk_ids:
        d_score = dense_scores.get(cid, 0.0)
        s_score = sparse_scores.get(cid, 0.0)
        fused[cid] = 0.5 * d_score + 0.5 * s_score

    # Trier et construire les résultats
    sorted_ids = sorted(fused.keys(), key=lambda x: fused[x], reverse=True)[:top_k]
    chunk_map = {c["chunk_id"]: c for c in chunks}

    results = []
    for i, cid in enumerate(sorted_ids):
        chunk = chunk_map[cid].copy()
        chunk["score"] = fused[cid]
        chunk["rank"] = i
        results.append(chunk)

    return results


def _expand_query(query: str, config: dict) -> str:
    """Expansion de requête simple via synonymes/reformulation."""
    # Expansion basique : dupliquer les mots-clés importants
    words = query.split()
    # Garder les mots de plus de 3 caractères (mots significatifs)
    keywords = [w for w in words if len(w) > 3]
    if keywords:
        expanded = query + " " + " ".join(keywords)
        logger.info(f"Requete expansee : '{query}' -> '{expanded}'")
        return expanded
    return query


def retrieve(query: str, index_obj, chunks_store: Optional[List[Dict]],
             config: dict) -> List[Dict]:
    """
    Récupère les chunks les plus pertinents pour une requête.

    Args:
        query: Requête utilisateur.
        index_obj: Objet index (ou None, sera chargé depuis le disque).
        chunks_store: Liste des chunks (ou None, sera chargée depuis le disque).
        config: Dictionnaire de configuration (clé 'retrieval').

    Returns:
        Liste de chunks triés par pertinence avec scores.
    """
    retrieval_cfg = config.get("retrieval", {})
    strategie = retrieval_cfg.get("strategie", "dense")
    top_k = retrieval_cfg.get("top_k", 5)
    seuil_cfg = retrieval_cfg.get("seuil_similarite", {})
    seuil_enabled = seuil_cfg.get("enabled", False)
    seuil_valeur = seuil_cfg.get("valeur", 0.5)
    expansion = retrieval_cfg.get("expansion_requete", False)

    # Charger depuis le disque si nécessaire
    if index_obj is None or chunks_store is None:
        idx, vectors, chunks = _load_index_and_chunks(config)
    else:
        idx = index_obj
        chunks = chunks_store
        exp_id = config.get("experiment_id", "default")
        vectors = np.load(os.path.join("indexes", exp_id, "vectors.npy"))

    # Expansion de requête
    if expansion:
        query = _expand_query(query, config)

    logger.info(f"Retrieval {strategie} pour : '{query[:80]}...' (top_k={top_k})")

    if strategie == "dense":
        results = _dense_retrieval(query, idx, vectors, chunks, config, top_k)
    elif strategie == "sparse":
        results = _sparse_retrieval(query, chunks, top_k)
    elif strategie == "hybride":
        results = _hybrid_retrieval(query, idx, vectors, chunks, config, top_k)
    else:
        logger.warning(f"Strategie inconnue '{strategie}', fallback sur dense")
        results = _dense_retrieval(query, idx, vectors, chunks, config, top_k)

    # Filtre par seuil de similarité
    if seuil_enabled:
        before = len(results)
        results = [r for r in results if r["score"] >= seuil_valeur]
        logger.info(f"Filtre seuil ({seuil_valeur}) : {before} -> {len(results)} chunks")

    logger.info(f"Retrieval termine : {len(results)} chunks recuperes")
    return results
