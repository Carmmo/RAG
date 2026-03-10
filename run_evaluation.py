"""
Script principal pour exécuter le pipeline d'évaluation.
Usage : python run_evaluation.py [--experiments-dir DIR] [--dataset PATH] [--output PATH] [--exp-ids ID1 ID2 ...]
"""

import os
import sys
import argparse
import logging

import torch
import numpy as np

from pipelines.evaluation_pipeline import run_evaluation_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("results/evaluation.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Pipeline d'évaluation RAG")
    parser.add_argument("--base-config", type=str, default="config/base_config.yaml",
                        help="Chemin vers la config de base")
    parser.add_argument("--experiments-dir", type=str, default="config/experiments",
                        help="Répertoire des configs d'expériences")
    parser.add_argument("--dataset", type=str, default="data/dataset/questions.csv",
                        help="Chemin vers le dataset de questions")
    parser.add_argument("--output", type=str, default="results/resultats_finaux.xlsx",
                        help="Chemin du fichier Excel de sortie")
    parser.add_argument("--exp-ids", nargs="+", default=None,
                        help="IDs spécifiques d'expériences à évaluer")
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignorer le checkpoint et tout réévaluer depuis zéro")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)

    # Reproductibilité
    np.random.seed(42)
    torch.manual_seed(42)

    logger.info("Lancement du pipeline d'evaluation")
    logger.info(f"  Experiments : {args.experiments_dir}")
    logger.info(f"  Dataset     : {args.dataset}")
    logger.info(f"  Output      : {args.output}")

    if not os.path.exists(args.dataset):
        logger.error(f"Dataset introuvable : {args.dataset}")
        logger.info("Creez un fichier CSV avec au moins une colonne 'question'")
        logger.info("Optionnel : colonne 'ground_truth' pour les metriques avec reference")
        sys.exit(1)

    if not os.path.exists(args.experiments_dir):
        logger.error(f"Repertoire d'experiences introuvable : {args.experiments_dir}")
        logger.info("Lancez d'abord : python run_generate_experiments.py")
        sys.exit(1)

    run_evaluation_pipeline(
        base_config_path=args.base_config,
        experiments_dir=args.experiments_dir,
        dataset_path=args.dataset,
        output_path=args.output,
        experiment_ids=args.exp_ids,
        resume=not args.no_resume,
    )

    logger.info("Evaluation terminee")


if __name__ == "__main__":
    main()
