"""
Module 3 - Chunking : Découpage du texte en chunks selon différentes stratégies.
Stratégies : par_phrase, par_paragraphe, taille_fixe.
"""

import re
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


def _count_tokens_approx(text: str) -> int:
    """Estimation du nombre de tokens (approximation : 1 token ~ 0.75 mot)."""
    words = text.split()
    return max(1, int(len(words) / 0.75))


def _split_par_phrase(text: str) -> List[str]:
    """Découpe le texte aux points et points-virgules."""
    segments = re.split(r"(?<=[.;!?])\s+", text)
    return [s.strip() for s in segments if s.strip()]


def _split_par_paragraphe(text: str) -> List[str]:
    """Découpe le texte aux sauts de ligne."""
    segments = re.split(r"\n\s*\n", text)
    return [s.strip() for s in segments if s.strip()]


def _split_taille_fixe(text: str, taille: int, respect_sep: bool) -> List[str]:
    """Découpe le texte en chunks de taille fixe (en tokens approximatifs)."""
    words = text.split()
    if not words:
        return []

    # Approximation : 1 token ~ 1.33 mots (inverse de 0.75)
    words_per_chunk = max(1, int(taille * 0.75))

    if not respect_sep:
        chunks = []
        for i in range(0, len(words), words_per_chunk):
            chunk_text = " ".join(words[i:i + words_per_chunk])
            if chunk_text.strip():
                chunks.append(chunk_text)
        return chunks

    # Avec respect des séparateurs naturels : essayer de couper aux phrases
    sentences = re.split(r"(?<=[.;!?\n])\s+", text)
    chunks = []
    current_chunk = []
    current_len = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        sent_words = len(sentence.split())
        if current_len + sent_words > words_per_chunk and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_len = sent_words
        else:
            current_chunk.append(sentence)
            current_len += sent_words

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def _apply_overlap(chunks: List[str], overlap_tokens: int) -> List[str]:
    """Ajoute un overlap entre les chunks consécutifs."""
    if len(chunks) <= 1:
        return chunks

    overlap_words = max(1, int(overlap_tokens * 0.75))
    result = [chunks[0]]

    for i in range(1, len(chunks)):
        prev_words = chunks[i - 1].split()
        overlap_text = " ".join(prev_words[-overlap_words:]) if len(prev_words) > overlap_words else chunks[i - 1]
        result.append(overlap_text + " " + chunks[i])

    return result


def _filter_taille_minimale(chunks: List[str], min_tokens: int) -> List[str]:
    """Filtre les chunks trop courts."""
    return [c for c in chunks if _count_tokens_approx(c) >= min_tokens]


def chunk(text: str, config: dict) -> List[Dict]:
    """
    Découpe le texte en chunks selon la stratégie configurée.

    Args:
        text: Texte nettoyé.
        config: Dictionnaire de configuration (clé 'chunking').

    Returns:
        Liste de dictionnaires {'chunk_id': int, 'text': str, 'tokens_approx': int}.
    """
    chunking_cfg = config.get("chunking", {})
    strategie = chunking_cfg.get("strategie", "taille_fixe")
    taille = chunking_cfg.get("taille", 256)
    overlap_cfg = chunking_cfg.get("overlap", {})
    overlap_enabled = overlap_cfg.get("enabled", False)
    overlap_taille = overlap_cfg.get("taille", 64)
    taille_min_cfg = chunking_cfg.get("taille_minimale", {})
    taille_min_enabled = taille_min_cfg.get("enabled", False)
    taille_min_valeur = taille_min_cfg.get("valeur", 20)
    respect_sep = chunking_cfg.get("respect_separateurs_naturels", False)

    logger.info(f"Chunking avec strategie={strategie}, taille={taille}")

    # Découpage selon la stratégie
    if strategie == "par_phrase":
        raw_chunks = _split_par_phrase(text)
    elif strategie == "par_paragraphe":
        raw_chunks = _split_par_paragraphe(text)
    elif strategie == "taille_fixe":
        raw_chunks = _split_taille_fixe(text, taille, respect_sep)
    else:
        logger.warning(f"Strategie inconnue '{strategie}', fallback sur taille_fixe")
        raw_chunks = _split_taille_fixe(text, taille, respect_sep)

    # Overlap
    if overlap_enabled:
        raw_chunks = _apply_overlap(raw_chunks, overlap_taille)
        logger.info(f"Overlap applique : {overlap_taille} tokens")

    # Taille minimale
    if taille_min_enabled:
        before = len(raw_chunks)
        raw_chunks = _filter_taille_minimale(raw_chunks, taille_min_valeur)
        logger.info(f"Filtre taille minimale ({taille_min_valeur} tokens) : {before} -> {len(raw_chunks)} chunks")

    # Construction de la liste de résultats
    results = []
    for i, chunk_text in enumerate(raw_chunks):
        results.append({
            "chunk_id": i,
            "text": chunk_text,
            "tokens_approx": _count_tokens_approx(chunk_text),
        })

    logger.info(f"Chunking termine : {len(results)} chunks generes")
    return results
