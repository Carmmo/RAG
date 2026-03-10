"""
Script principal pour exécuter le pipeline d'indexation.
Usage : python run_indexing.py [--config CONFIG_PATH] [--all]
"""

import os
import sys
import argparse
import logging

import yaml
import torch
import numpy as np

# Créer le dossier results AVANT d'initialiser le logger fichier
os.makedirs("results", exist_ok=True)

from pipelines.indexing_pipeline import run_indexing_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("results/indexing.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Pipeline d'indexation RAG")
    parser.add_argument("--config", type=str, default=None,
                        help="Chemin vers un fichier de config YAML spécifique")
    parser.add_argument("--all", action="store_true",
                        help="Indexer toutes les expériences dans config/experiments/")
    parser.add_argument("--experiments-dir", type=str, default="config/experiments",
                        help="Répertoire des configs d'expériences")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)

    # Reproductibilité
    np.random.seed(42)
    torch.manual_seed(42)

    if args.config:
        # Indexation d'une seule config
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info(f"Indexation avec {args.config}")
        run_indexing_pipeline(config)

    elif args.all:
        # Indexation de toutes les expériences
        configs = sorted([
            f for f in os.listdir(args.experiments_dir)
            if f.endswith(".yaml") or f.endswith(".yml")
        ])
        logger.info(f"{len(configs)} experience(s) a indexer")

        for i, config_file in enumerate(configs):
            config_path = os.path.join(args.experiments_dir, config_file)
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)

            exp_id = config.get("experiment_id", config_file)
            logger.info(f"\n{'='*60}")
            logger.info(f"[{i + 1}/{len(configs)}] Indexation de {exp_id}")

            try:
                run_indexing_pipeline(config)
            except Exception as e:
                logger.error(f"Erreur pour {exp_id} : {e}")
                continue

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    else:
        # Config par défaut
        default_config = "config/base_config.yaml"
        if os.path.exists(default_config):
            with open(default_config, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            run_indexing_pipeline(config)
        else:
            logger.error(f"Aucune config specifiee et {default_config} introuvable")
            logger.info("Usage : python run_indexing.py --config <path> ou --all")
            sys.exit(1)

    logger.info("Indexation terminee")


if __name__ == "__main__":
    main()
