"""
Module 5 - Indexation : Création et sauvegarde d'index vectoriels.
Supporte faiss, annoy, scann.
"""

import os
import pickle
import logging
from typing import List, Dict

import numpy as np

logger = logging.getLogger(__name__)


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Normalise les vecteurs L2 pour la similarité cosinus."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return vectors / norms


def _quantize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Quantification float32 -> int8 (approximation)."""
    vmin = vectors.min(axis=1, keepdims=True)
    vmax = vectors.max(axis=1, keepdims=True)
    scale = vmax - vmin
    scale = np.where(scale == 0, 1, scale)
    quantized = ((vectors - vmin) / scale * 255).astype(np.uint8)
    # Reconvertir en float32 pour compatibilité avec faiss
    return (quantized.astype(np.float32) / 255.0 * scale + vmin).astype(np.float32)


def _build_faiss_index(vectors: np.ndarray, index_type: str, metric: str):
    """Construit un index FAISS."""
    import faiss

    dim = vectors.shape[1]

    # Choix de la métrique
    if metric == "cosinus":
        vectors = _normalize_vectors(vectors)
        faiss_metric = faiss.METRIC_INNER_PRODUCT
    elif metric == "produit_scalaire":
        faiss_metric = faiss.METRIC_INNER_PRODUCT
    else:  # l2
        faiss_metric = faiss.METRIC_L2

    if index_type == "IndexFlatL2":
        if metric in ("cosinus", "produit_scalaire"):
            idx = faiss.IndexFlatIP(dim)
        else:
            idx = faiss.IndexFlatL2(dim)

    elif index_type == "IndexIVFFlat":
        nlist = min(100, max(1, vectors.shape[0] // 10))
        if metric in ("cosinus", "produit_scalaire"):
            quantizer = faiss.IndexFlatIP(dim)
        else:
            quantizer = faiss.IndexFlatL2(dim)
        idx = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss_metric)
        idx.train(vectors)

    elif index_type == "IndexHNSWFlat":
        idx = faiss.IndexHNSWFlat(dim, 32, faiss_metric)
        idx.hnsw.efConstruction = 200
        idx.hnsw.efSearch = 128

    else:
        logger.warning(f"Type d'index inconnu '{index_type}', fallback sur IndexFlatL2")
        idx = faiss.IndexFlatL2(dim)

    idx.add(vectors)
    return idx


def _build_annoy_index(vectors: np.ndarray, metric: str):
    """Construit un index Annoy."""
    from annoy import AnnoyIndex

    dim = vectors.shape[1]
    metric_map = {"cosinus": "angular", "l2": "euclidean", "produit_scalaire": "dot"}
    annoy_metric = metric_map.get(metric, "angular")

    idx = AnnoyIndex(dim, annoy_metric)
    for i in range(vectors.shape[0]):
        idx.add_item(i, vectors[i])
    idx.build(n_trees=100)
    return idx


def index(vectors: np.ndarray, chunks: List[Dict], config: dict) -> None:
    """
    Crée et sauvegarde un index vectoriel.

    Args:
        vectors: Matrice numpy des embeddings.
        chunks: Liste des chunks avec métadonnées.
        config: Dictionnaire de configuration (clé 'indexing').
    """
    indexing_cfg = config.get("indexing", {})

    if not indexing_cfg.get("enabled", True):
        logger.info("Indexation desactivee, sauvegarde directe des vecteurs")
        _save_raw(vectors, chunks, config)
        return

    library = indexing_cfg.get("library", "faiss")
    index_type = indexing_cfg.get("type_index", "IndexHNSWFlat")
    metric = indexing_cfg.get("metrique_distance", "cosinus")
    quantize = indexing_cfg.get("quantification_vecteurs", False)
    exp_id = config.get("experiment_id", "default")
    output_dir = os.path.join("indexes", exp_id)

    os.makedirs(output_dir, exist_ok=True)

    if quantize:
        logger.info("Quantification des vecteurs float32 -> int8")
        vectors = _quantize_vectors(vectors)

    logger.info(f"Construction de l'index {library}/{index_type} (metrique={metric})")

    if library == "faiss":
        import faiss
        idx = _build_faiss_index(vectors, index_type, metric)
        faiss.write_index(idx, os.path.join(output_dir, "index.faiss"))

    elif library == "annoy":
        idx = _build_annoy_index(vectors, metric)
        idx.save(os.path.join(output_dir, "index.annoy"))

    elif library == "scann":
        import scann
        if metric == "cosinus":
            dist = "dot_product"
            vectors = _normalize_vectors(vectors)
        elif metric == "produit_scalaire":
            dist = "dot_product"
        else:
            dist = "squared_l2"

        builder = scann.scann_ops_pybind.builder(vectors, 10, dist)
        searcher = builder.tree(num_leaves=min(100, vectors.shape[0]), num_leaves_to_search=10).score_ah(2).reorder(100).build()
        searcher.serialize(os.path.join(output_dir, "scann_index"))

    # Sauvegarder les chunks
    chunks_path = os.path.join(output_dir, "chunks.pkl")
    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)

    # Sauvegarder les vecteurs bruts (utile pour le retrieval)
    vectors_path = os.path.join(output_dir, "vectors.npy")
    np.save(vectors_path, vectors)

    logger.info(f"Index sauvegarde dans {output_dir}")


def _save_raw(vectors: np.ndarray, chunks: List[Dict], config: dict) -> None:
    """Sauvegarde simple sans index (quand indexation désactivée)."""
    exp_id = config.get("experiment_id", "default")
    output_dir = os.path.join("indexes", exp_id)
    os.makedirs(output_dir, exist_ok=True)

    np.save(os.path.join(output_dir, "vectors.npy"), vectors)
    with open(os.path.join(output_dir, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    logger.info(f"Vecteurs et chunks sauvegardes dans {output_dir} (sans index)")
