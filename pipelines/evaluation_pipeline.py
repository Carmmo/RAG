"""
Pipeline 3 - Évaluation : Dataset fixe → N configs YAML → RAGAS → Excel.
Résilient : try/except par expérience + sauvegarde incrémentale après chaque expérience.
"""

import os
import json
import time
import logging
import traceback
from typing import List, Dict, Optional

import yaml
import pandas as pd
import torch
import numpy as np

from pipelines.inference_pipeline import run_inference_pipeline
from evaluation.ragas_evaluator import evaluate_ragas
from evaluation.export import export_results

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = "results/checkpoints"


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


# ============================================================
# CHECKPOINTS : sauvegarde/reprise incrémentale
# ============================================================

def _get_checkpoint_path(output_path: str) -> str:
    """Retourne le chemin du fichier de checkpoint."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(output_path))[0]
    return os.path.join(CHECKPOINT_DIR, f"{base}_checkpoint.json")


def _save_checkpoint(result: Dict, checkpoint_path: str):
    """Sauvegarde un résultat d'expérience dans le checkpoint (append)."""
    # Charger les résultats existants
    existing = _load_checkpoint(checkpoint_path)

    # Préparer le résultat pour la sérialisation JSON
    serializable = _make_serializable(result)
    existing.append(serializable)

    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


def _load_checkpoint(checkpoint_path: str) -> List[Dict]:
    """Charge les résultats depuis le checkpoint."""
    if not os.path.exists(checkpoint_path):
        return []
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, Exception) as e:
        logger.warning(f"Checkpoint corrompu ({e}), on repart de zero")
        return []


def _get_completed_exp_ids(checkpoint_path: str) -> set:
    """Retourne les exp_id déjà évalués dans le checkpoint."""
    results = _load_checkpoint(checkpoint_path)
    return {r["config"]["experiment_id"] for r in results if "config" in r}


def _make_serializable(obj):
    """Rend un objet sérialisable en JSON."""
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# ============================================================
# ÉVALUATION D'UNE EXPÉRIENCE
# ============================================================

def evaluate_single_experiment(
    config: dict,
    questions: List[str],
    ground_truths: Optional[List[str]],
) -> Dict:
    """
    Évalue une seule configuration expérimentale.
    """
    exp_id = config.get("experiment_id", "unknown")
    logger.info(f"--- Evaluation de {exp_id} ---")

    inference_results = []
    all_answers = []
    all_contexts = []

    for i, question in enumerate(questions):
        logger.info(f"  Question {i + 1}/{len(questions)}")
        try:
            result = run_inference_pipeline(question, config)
        except Exception as e:
            logger.error(f"  Erreur inference question {i + 1} : {e}")
            result = {
                "answer": f"[ERREUR] {str(e)}",
                "model": config.get("generation", {}).get("modele", "unknown"),
                "query": question,
                "chunks_used": [],
            }
        inference_results.append(result)
        all_answers.append(result["answer"])
        all_contexts.append([c["text"] for c in result.get("chunks_used", [])])

    # Évaluation RAGAS
    try:
        ragas_result = evaluate_ragas(
            questions=questions,
            answers=all_answers,
            contexts=all_contexts,
            ground_truths=ground_truths,
            config=config,
        )
    except Exception as e:
        logger.error(f"  Erreur RAGAS pour {exp_id} : {e}")
        ragas_result = {
            "scores_moyens": {"score_global": 0.0, "erreur": str(e)},
            "scores_par_question": [],
        }

    return {
        "config": config,
        "scores_moyens": ragas_result["scores_moyens"],
        "scores_par_question": ragas_result["scores_par_question"],
        "inference_results": inference_results,
        "ground_truths": ground_truths or [],
    }


# ============================================================
# PIPELINE PRINCIPAL
# ============================================================

def run_evaluation_pipeline(
    base_config_path: str = "config/base_config.yaml",
    experiments_dir: str = "config/experiments",
    dataset_path: str = "data/dataset/questions.csv",
    output_path: str = "results/resultats_finaux.xlsx",
    experiment_ids: Optional[List[str]] = None,
    resume: bool = True,
) -> None:
    """
    Exécute le pipeline d'évaluation complet.
    Résilient : chaque expérience est wrappée dans un try/except,
    les résultats sont sauvegardés après chaque expérience.

    Args:
        base_config_path: Chemin vers la config de base.
        experiments_dir: Répertoire des configs d'expériences.
        dataset_path: Chemin vers le dataset de questions.
        output_path: Chemin du fichier Excel de sortie.
        experiment_ids: Liste optionnelle d'IDs à évaluer (None = tous).
        resume: Si True, reprend depuis le checkpoint existant.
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

    # Checkpoint : résultats déjà calculés
    checkpoint_path = _get_checkpoint_path(output_path)
    completed_ids = set()
    all_results = []

    if resume:
        existing_results = _load_checkpoint(checkpoint_path)
        if existing_results:
            all_results = existing_results
            completed_ids = {r["config"]["experiment_id"] for r in existing_results if "config" in r}
            logger.info(f"Reprise depuis checkpoint : {len(completed_ids)} experiences deja terminees")

    # Compteurs
    total = len(config_paths)
    succeeded = len(completed_ids)
    failed = 0
    skipped = 0

    # Évaluer chaque expérience
    for i, config_path in enumerate(config_paths):
        config = _load_config(config_path)
        exp_id = config.get("experiment_id", os.path.basename(config_path))

        # Skip si déjà dans le checkpoint
        if exp_id in completed_ids:
            logger.info(f"[{i + 1}/{total}] {exp_id} - DEJA FAIT, skip")
            skipped += 1
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"[{i + 1}/{total}] {exp_id}")
        t_start = time.time()

        try:
            result = evaluate_single_experiment(config, questions, ground_truths)
            all_results.append(result)

            # Sauvegarde incrémentale
            _save_checkpoint(result, checkpoint_path)

            elapsed = time.time() - t_start
            score = result.get("scores_moyens", {}).get("score_global", "N/A")
            logger.info(f"  OK en {elapsed:.1f}s | score_global={score}")
            succeeded += 1

        except Exception as e:
            elapsed = time.time() - t_start
            logger.error(f"  ECHEC en {elapsed:.1f}s : {e}")
            logger.error(traceback.format_exc())
            failed += 1

            # Sauvegarder un résultat d'erreur pour ne pas bloquer l'export
            error_result = {
                "config": config,
                "scores_moyens": {"score_global": 0.0, "erreur": str(e)},
                "scores_par_question": [],
                "inference_results": [],
                "ground_truths": ground_truths or [],
            }
            all_results.append(error_result)
            _save_checkpoint(error_result, checkpoint_path)

        # Libérer la mémoire GPU entre les expériences
        torch.cuda.empty_cache()

    # Export Excel (même partiel)
    if all_results:
        try:
            export_results(all_results, output_path)
            logger.info(f"Resultats exportes dans {output_path}")
        except Exception as e:
            logger.error(f"Erreur lors de l'export Excel : {e}")
            # Fallback : sauvegarder en JSON
            fallback_path = output_path.replace(".xlsx", "_fallback.json")
            with open(fallback_path, "w", encoding="utf-8") as f:
                json.dump([_make_serializable(r) for r in all_results], f, ensure_ascii=False, indent=2)
            logger.info(f"Resultats sauvegardes en JSON dans {fallback_path}")

    # Résumé final
    logger.info(f"\n{'='*60}")
    logger.info(f"=== Pipeline d'evaluation termine ===")
    logger.info(f"  Total       : {total}")
    logger.info(f"  Reussies    : {succeeded}")
    logger.info(f"  Echouees    : {failed}")
    logger.info(f"  Skippees    : {skipped}")
    logger.info(f"  Checkpoint  : {checkpoint_path}")
    logger.info(f"  Resultats   : {output_path}")
