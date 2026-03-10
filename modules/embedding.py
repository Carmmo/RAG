"""
Module 4 - Embedding : Génération de vecteurs d'embeddings pour les chunks.
Supporte les modèles par mot, par phrase, par document et contextuels.
"""

import logging
from typing import List, Dict, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Modèles sentence-transformers (par phrase, document, contextuel)
SENTENCE_TRANSFORMER_MODELS = {
    # Par phrase
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2",
    # Par document
    "nomic-embed-text": "nomic-ai/nomic-embed-text-v1.5",
    "text-embedding-3-small": "sentence-transformers/all-MiniLM-L6-v2",  # placeholder local
    # Contextuel
    "BGE-M3": "BAAI/bge-m3",
    "E5-large": "intfloat/e5-large-v2",
}

# Modèles par mot (gensim)
WORD_EMBEDDING_MODELS = {"word2vec", "glove", "fasttext"}

# Cache global pour éviter de recharger les modèles
_model_cache = {}


def _get_sentence_transformer(model_name: str, device: str) -> SentenceTransformer:
    """Charge ou récupère un modèle SentenceTransformer depuis le cache."""
    cache_key = f"{model_name}_{device}"
    if cache_key not in _model_cache:
        hf_name = SENTENCE_TRANSFORMER_MODELS.get(model_name, model_name)
        logger.info(f"Chargement du modele {hf_name} sur {device}")
        model = SentenceTransformer(hf_name, device=device, trust_remote_code=True)
        _model_cache[cache_key] = model
    return _model_cache[cache_key]


def _embed_with_sentence_transformer(
    texts: List[str],
    model_name: str,
    device: str,
    batch_size: int,
    normalize: bool,
    prefix: str = "",
) -> np.ndarray:
    """Génère des embeddings avec un modèle SentenceTransformer."""
    model = _get_sentence_transformer(model_name, device)

    if prefix:
        texts = [prefix + t for t in texts]

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=normalize,
        convert_to_numpy=True,
    )

    return embeddings.astype(np.float32)


def _embed_with_word_model(
    texts: List[str],
    model_name: str,
    normalize: bool,
) -> np.ndarray:
    """Génère des embeddings par moyenne des vecteurs de mots (word2vec/glove/fasttext)."""
    import gensim.downloader as api

    cache_key = f"word_{model_name}"
    if cache_key not in _model_cache:
        if model_name == "word2vec":
            logger.info("Chargement de word2vec-google-news-300")
            _model_cache[cache_key] = api.load("word2vec-google-news-300")
        elif model_name == "glove":
            logger.info("Chargement de glove-wiki-gigaword-300")
            _model_cache[cache_key] = api.load("glove-wiki-gigaword-300")
        elif model_name == "fasttext":
            logger.info("Chargement de fasttext-wiki-news-subwords-300")
            _model_cache[cache_key] = api.load("fasttext-wiki-news-subwords-300")

    wv = _model_cache[cache_key]
    dim = wv.vector_size

    embeddings = []
    for text in texts:
        words = text.split()
        vectors = [wv[w] for w in words if w in wv]
        if vectors:
            avg = np.mean(vectors, axis=0)
        else:
            avg = np.zeros(dim)
        embeddings.append(avg)

    result = np.array(embeddings, dtype=np.float32)

    if normalize:
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        result = result / norms

    return result


def _truncate_dimensions(vectors: np.ndarray, target_dim: int) -> np.ndarray:
    """Tronque les vecteurs à la dimension cible (Matryoshka)."""
    if vectors.shape[1] <= target_dim:
        logger.warning(f"Dimension actuelle ({vectors.shape[1]}) <= cible ({target_dim}), pas de troncature")
        return vectors
    logger.info(f"Troncature des vecteurs : {vectors.shape[1]} -> {target_dim}")
    return vectors[:, :target_dim]


def embed(chunks: List[Dict], config: dict) -> Tuple[np.ndarray, List[Dict]]:
    """
    Génère les embeddings pour une liste de chunks.

    Args:
        chunks: Liste de dicts avec clé 'text'.
        config: Dictionnaire de configuration (clé 'embedding').

    Returns:
        Tuple (vecteurs np.ndarray, chunks enrichis avec métadonnées).
    """
    np.random.seed(42)
    torch.manual_seed(42)

    embedding_cfg = config.get("embedding", {})
    model_name = embedding_cfg.get("modele", "all-MiniLM-L6-v2")
    device = embedding_cfg.get("device", "cpu")
    batch_size = embedding_cfg.get("batch_size", 32)
    normalize = embedding_cfg.get("normalisation_vecteurs", True)

    dim_trunc_cfg = embedding_cfg.get("dimension_troncature", {})
    dim_trunc_enabled = dim_trunc_cfg.get("enabled", False)
    dim_trunc_valeur = dim_trunc_cfg.get("valeur", 256)

    prefix_cfg = embedding_cfg.get("prefixe_contexte", {})
    prefix_enabled = prefix_cfg.get("enabled", False)
    prefix_valeur = prefix_cfg.get("valeur", "")

    texts = [c["text"] for c in chunks]
    prefix = prefix_valeur if prefix_enabled else ""

    logger.info(f"Embedding de {len(texts)} chunks avec {model_name} sur {device}")

    if model_name in WORD_EMBEDDING_MODELS:
        vectors = _embed_with_word_model(texts, model_name, normalize)
    else:
        vectors = _embed_with_sentence_transformer(
            texts, model_name, device, batch_size, normalize, prefix
        )

    # Troncature dimensionnelle
    if dim_trunc_enabled:
        vectors = _truncate_dimensions(vectors, dim_trunc_valeur)

    # Enrichir les chunks avec les métadonnées d'embedding
    for i, c in enumerate(chunks):
        c["embedding_dim"] = vectors.shape[1]
        c["embedding_model"] = model_name

    logger.info(f"Embeddings generes : shape={vectors.shape}")

    # Libérer la mémoire GPU si disponible
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return vectors, chunks
