"""
Module Évaluation - RAGAS : Évaluation des réponses RAG avec les métriques RAGAS.
Métriques : faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness.
LLM judge : modèle Ollama local.
"""

import logging
from typing import List, Dict, Optional

import numpy as np
import torch

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from datasets import Dataset
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings

logger = logging.getLogger(__name__)


def _build_ragas_dataset(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: Optional[List[str]] = None,
) -> Dataset:
    """Construit un Dataset HuggingFace pour RAGAS."""
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
    }
    if ground_truths:
        data["ground_truth"] = ground_truths

    return Dataset.from_dict(data)


def _get_ollama_llm(config: dict):
    """Initialise le LLM Ollama pour le judge RAGAS."""
    eval_cfg = config.get("evaluation", {})
    judge_model = eval_cfg.get("judge_model", "llama3.1:8b")

    llm = ChatOllama(
        model=judge_model,
        temperature=0.0,
        seed=42,
    )
    return LangchainLLMWrapper(llm)


def _get_ollama_embeddings(config: dict):
    """Initialise les embeddings Ollama pour RAGAS."""
    eval_cfg = config.get("evaluation", {})
    judge_model = eval_cfg.get("judge_model", "llama3.1:8b")

    embeddings = OllamaEmbeddings(model=judge_model)
    return LangchainEmbeddingsWrapper(embeddings)


def evaluate_ragas(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: Optional[List[str]],
    config: dict,
) -> Dict:
    """
    Évalue les résultats RAG avec RAGAS.

    Args:
        questions: Liste des questions.
        answers: Liste des réponses générées.
        contexts: Liste de listes de textes de contexte utilisés.
        ground_truths: Liste des réponses attendues (peut être None).
        config: Dictionnaire de configuration.

    Returns:
        Dict avec les scores par métrique et les scores par question.
    """
    np.random.seed(42)
    torch.manual_seed(42)

    logger.info(f"Evaluation RAGAS de {len(questions)} questions")

    # Construire le dataset
    dataset = _build_ragas_dataset(questions, answers, contexts, ground_truths)

    # Métriques sans ground truth
    metrics = [faithfulness, answer_relevancy, context_precision]

    # Métriques avec ground truth
    if ground_truths:
        metrics.extend([context_recall, answer_correctness])
        logger.info("Ground truths fournis : ajout de context_recall et answer_correctness")
    else:
        logger.info("Pas de ground truths : evaluation sans context_recall ni answer_correctness")

    # LLM judge
    llm = _get_ollama_llm(config)
    embeddings = _get_ollama_embeddings(config)

    try:
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
        )
    except Exception as e:
        logger.error(f"Erreur RAGAS : {e}")
        # Retourner des scores vides en cas d'erreur
        return {
            "scores_moyens": {m.name: 0.0 for m in metrics},
            "scores_par_question": [],
            "erreur": str(e),
        }

    # Extraire les scores moyens
    scores_moyens = {}
    for m in metrics:
        score = result.get(m.name, 0.0)
        scores_moyens[m.name] = round(float(score), 4) if score is not None else 0.0

    # Score global = moyenne des métriques
    valid_scores = [v for v in scores_moyens.values() if v > 0]
    scores_moyens["score_global"] = round(np.mean(valid_scores), 4) if valid_scores else 0.0

    # Scores par question
    scores_par_question = []
    df = result.to_pandas()
    for idx, row in df.iterrows():
        q_scores = {"question_id": idx, "question": row.get("question", "")}
        for m in metrics:
            q_scores[m.name] = round(float(row.get(m.name, 0.0)), 4)
        scores_par_question.append(q_scores)

    logger.info(f"Evaluation terminee. Score global : {scores_moyens['score_global']}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "scores_moyens": scores_moyens,
        "scores_par_question": scores_par_question,
    }
