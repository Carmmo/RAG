"""
Module 8 - Génération : Génération de réponses via Ollama (modèles locaux).
Modèles : llama3.1:8b, llama3.1:70b, mistral:7b, qwen2.5:32b.
"""

import logging
from typing import List, Dict

import requests

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = "http://localhost:11434"


def _build_prompt(query: str, chunks: List[Dict], config: dict) -> str:
    """Construit le prompt avec le contexte des chunks."""
    generation_cfg = config.get("generation", {})
    citation = generation_cfg.get("citation_sources", False)

    context_parts = []
    for i, c in enumerate(chunks):
        source = c.get("source", "inconnu")
        if citation:
            context_parts.append(f"[Source {i + 1}: {source}]\n{c['text']}")
        else:
            context_parts.append(c["text"])

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""Contexte :
{context}

Question : {query}

Réponds à la question en te basant uniquement sur le contexte fourni."""

    if citation:
        prompt += " Cite les sources utilisées entre crochets [Source X]."

    return prompt


def _build_system_prompt(config: dict) -> str:
    """Construit le prompt système."""
    return ("Tu es un assistant expert qui répond aux questions en se basant "
            "exclusivement sur le contexte fourni. Si l'information n'est pas "
            "dans le contexte, dis-le clairement. Réponds de manière précise et concise.")


def generate(query: str, chunks: List[Dict], config: dict) -> Dict:
    """
    Génère une réponse à partir de la requête et des chunks de contexte.

    Args:
        query: Requête utilisateur.
        chunks: Liste de chunks de contexte.
        config: Dictionnaire de configuration (clé 'generation').

    Returns:
        Dict avec 'answer', 'model', 'chunks_used', 'query'.
    """
    generation_cfg = config.get("generation", {})
    model = generation_cfg.get("modele", "llama3.1:8b")
    temperature = generation_cfg.get("temperature", 0.1)
    max_tokens = generation_cfg.get("taille_max_reponse", 512)
    use_system_prompt = generation_cfg.get("prompt_systeme", True)

    prompt = _build_prompt(query, chunks, config)

    logger.info(f"Generation avec {model} (temp={temperature}, max_tokens={max_tokens})")

    # Construire la requête Ollama
    messages = []
    if use_system_prompt:
        messages.append({"role": "system", "content": _build_system_prompt(config)})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "seed": 42,
        },
        "stream": False,
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=300,
        )
        response.raise_for_status()
        result = response.json()
        answer = result.get("message", {}).get("content", "")
    except requests.exceptions.ConnectionError:
        logger.error("Impossible de se connecter a Ollama. Verifiez qu'il est lance.")
        answer = "[ERREUR] Ollama non disponible"
    except requests.exceptions.Timeout:
        logger.error("Timeout lors de la generation Ollama")
        answer = "[ERREUR] Timeout Ollama"
    except Exception as e:
        logger.error(f"Erreur lors de la generation : {e}")
        answer = f"[ERREUR] {str(e)}"

    result = {
        "answer": answer,
        "model": model,
        "query": query,
        "chunks_used": [
            {"chunk_id": c.get("chunk_id"), "text": c["text"][:200], "source": c.get("source", "")}
            for c in chunks
        ],
    }

    logger.info(f"Reponse generee ({len(answer)} caracteres)")
    return result
