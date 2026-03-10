"""
Pipeline 3 - Évaluation : Dataset fixe → N configs YAML → RAGAS → Excel.
"""

import os
import logging
from typing import List, Dict, Optional

import yaml
import pandas as pd
import torch
import numpy as np

from pipelines.inference_pipeline import run_inference_pipeline
from evaluation.ragas_evaluator import evaluate_ragas
from evaluation.export import export_results

logger = logging.getLogger(__name__)


def _load_config(config_path: str) -> dict:
    """Charge un fichier de configuration YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_dataset(dataset_path: str) -> pd.DataFrame:
    """Charge le dataset de questions/réponses."""
    df = pd.read_csv(dataset_path, encoding="utf-8")
    required_cols = ["question"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Colonne manquante dans le dataset : {col}")
    return df


def _get_experiment_configs(experiments_dir: str) -> List[str]:
    """Liste tous les fichiers de config d'expérience."""
    configs = []
    if os.path.exists(experiments_dir):
        for f in sorted(os.listdir(experiments_dir)):
            if f.endswith(".yaml") or f.endswith(".yml"):
                configs.append(os.path.join(experiments_dir, f))
    return configs


def evaluate_single_experiment(
    config: dict,
    questions: List[str],
    ground_truths: Optional[List[str]],
) -> Dict:
    """
    Évalue une seule configuration expérimentale.

    Args:
        config: Configuration de l'expérience.
        questions: Liste des questions.
        ground_truths: Liste des réponses attendues (ou None).

    Returns:
        Dict avec config, scores, résultats d'inférence.
    """
    exp_id = config.get("experiment_id", "unknown")
    logger.info(f"--- Evaluation de {exp_id} ---")

    # Inférence pour chaque question
    inference_results = []
    all_answers = []
    all_contexts = []

    for i, question in enumerate(questions):
        logger.info(f"  Question {i + 1}/{len(questions)}")
        result = run_inference_pipeline(question, config)
        inference_results.append(result)
        all_answers.append(result["answer"])
        all_contexts.append([c["text"] for c in result.get("chunks_used", [])])

    # Évaluation RAGAS
    ragas_result = evaluate_ragas(
        questions=questions,
        answers=all_answers,
        contexts=all_contexts,
        ground_truths=ground_truths,
        config=config,
    )

    return {
        "config": config,
        "scores_moyens": ragas_result["scores_moyens"],
        "scores_par_question": ragas_result["scores_par_question"],
        "inference_results": inference_results,
        "ground_truths": ground_truths or [],
    }


def run_evaluation_pipeline(
    base_config_path: str = "config/base_config.yaml",
    experiments_dir: str = "config/experiments",
    dataset_path: str = "data/dataset/questions.csv",
    output_path: str = "results/resultats_finaux.xlsx",
    experiment_ids: Optional[List[str]] = None,
) -> None:
    """
    Exécute le pipeline d'évaluation complet.

    Args:
        base_config_path: Chemin vers la config de base.
        experiments_dir: Répertoire des configs d'expériences.
        dataset_path: Chemin vers le dataset de questions.
        output_path: Chemin du fichier Excel de sortie.
        experiment_ids: Liste optionnelle d'IDs à évaluer (None = tous).
    """
    np.random.seed(42)
    torch.manual_seed(42)

    logger.info("=== Pipeline d'evaluation ===")

    # Charger le dataset
    df_dataset = _load_dataset(dataset_path)
    questions = df_dataset["question"].tolist()
    ground_truths = df_dataset["ground_truth"].tolist() if "ground_truth" in df_dataset.columns else None

    logger.info(f"Dataset charge : {len(questions)} questions")
    if ground_truths:
        logger.info("Ground truths disponibles")

    # Lister les configs d'expérience
    config_paths = _get_experiment_configs(experiments_dir)
    if not config_paths:
        logger.warning(f"Aucune config trouvee dans {experiments_dir}")
        return

    # Filtrer par experiment_ids si spécifié
    if experiment_ids:
        config_paths = [
            p for p in config_paths
            if any(eid in os.path.basename(p) for eid in experiment_ids)
        ]

    logger.info(f"{len(config_paths)} experience(s) a evaluer")

    # Évaluer chaque expérience
    all_results = []
    for i, config_path in enumerate(config_paths):
        logger.info(f"\n{'='*60}")
        logger.info(f"Experience {i + 1}/{len(config_paths)} : {os.path.basename(config_path)}")

        config = _load_config(config_path)
        result = evaluate_single_experiment(config, questions, ground_truths)
        all_results.append(result)

        # Libérer la mémoire GPU entre les expériences
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Export Excel
    export_results(all_results, output_path)

    logger.info(f"\n=== Pipeline d'evaluation termine : {len(all_results)} experiences ===")
    logger.info(f"Resultats dans {output_path}")
