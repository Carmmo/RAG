"""
Génération automatique des expériences YAML.

Deux modes :
  1. Mode unitaire (par défaut) : baseline + 1 variation par paramètre.
     python run_generate_experiments.py

  2. Mode combinatoire (--combine) : produit cartésien de toutes les valeurs passées.
     python run_generate_experiments.py --combine \
         --cleaning.enlever_accents true false \
         --embedding.modele all-MiniLM-L6-v2 all-mpnet-base-v2 \
         --chunking.taille 128 256 512

Sauvegarde dans config/experiments/ et génère config/experiments/experiments_index.csv.
"""

import os
import sys
import copy
import csv
import json
import logging
import argparse
import itertools
from typing import List, Tuple, Any

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# BASELINE
# ============================================================
BASELINE = {
    "experiment_id": "baseline",
    "extraction": {
        "library": "pdfplumber",
        "output_dir": "data/processed",
    },
    "cleaning": {
        "enabled": True,
        "enlever_accents": False,
        "supprimer_articles": False,
        "enlever_majuscules": True,
        "enlever_espaces_abusifs": False,
        "supprimer_nombres": False,
        "transformer_nombres_en_lettres": False,
        "supprimer_urls_emails": False,
        "supprimer_caracteres_speciaux": False,
    },
    "chunking": {
        "strategie": "taille_fixe",
        "taille": 256,
        "overlap": {"enabled": False, "taille": 64},
        "taille_minimale": {"enabled": False, "valeur": 20},
        "respect_separateurs_naturels": False,
    },
    "embedding": {
        "modele": "all-MiniLM-L6-v2",
        "device": "cuda:0",
        "batch_size": 32,
        "normalisation_vecteurs": True,
        "dimension_troncature": {"enabled": False, "valeur": 256},
        "prefixe_contexte": {"enabled": False, "valeur": ""},
    },
    "indexing": {
        "enabled": True,
        "library": "faiss",
        "type_index": "IndexHNSWFlat",
        "metrique_distance": "cosinus",
        "quantification_vecteurs": False,
    },
    "retrieval": {
        "strategie": "dense",
        "top_k": 5,
        "seuil_similarite": {"enabled": False, "valeur": 0.5},
        "expansion_requete": False,
    },
    "reranking": {
        "enabled": False,
        "modele": "ms-marco-MiniLM-L-6-v2",
        "chunks_entree": 10,
        "chunks_sortie": 3,
    },
    "generation": {
        "modele": "llama3.1:8b",
        "temperature": 0.1,
        "taille_max_reponse": 512,
        "prompt_systeme": True,
        "citation_sources": False,
        "device": "cuda:1",
    },
    "evaluation": {
        "judge_model": "llama3.1:8b",
    },
    "data": {
        "raw_dir": "data/raw",
        "dataset_path": "data/dataset/questions.csv",
    },
}

# ============================================================
# VARIATIONS unitaires : (description, chemin_paramètre, valeur)
# ============================================================
VARIATIONS = [
    # --- Cleaning ON/OFF ---
    ("cleaning_off", ["cleaning", "enabled"], False),
    ("cleaning_enlever_accents_on", ["cleaning", "enlever_accents"], True),
    ("cleaning_supprimer_articles_on", ["cleaning", "supprimer_articles"], True),
    ("cleaning_enlever_majuscules_off", ["cleaning", "enlever_majuscules"], False),
    ("cleaning_enlever_espaces_on", ["cleaning", "enlever_espaces_abusifs"], True),
    ("cleaning_supprimer_nombres_on", ["cleaning", "supprimer_nombres"], True),
    ("cleaning_nombres_en_lettres_on", ["cleaning", "transformer_nombres_en_lettres"], True),
    ("cleaning_supprimer_urls_on", ["cleaning", "supprimer_urls_emails"], True),
    ("cleaning_supprimer_speciaux_on", ["cleaning", "supprimer_caracteres_speciaux"], True),

    # --- Chunking stratégie ---
    ("chunking_par_phrase", ["chunking", "strategie"], "par_phrase"),
    ("chunking_par_paragraphe", ["chunking", "strategie"], "par_paragraphe"),

    # --- Chunking taille ---
    ("chunking_128", ["chunking", "taille"], 128),
    ("chunking_512", ["chunking", "taille"], 512),
    ("chunking_1024", ["chunking", "taille"], 1024),

    # --- Chunking overlap ---
    ("chunking_overlap_32", ["chunking", "overlap"], {"enabled": True, "taille": 32}),
    ("chunking_overlap_64", ["chunking", "overlap"], {"enabled": True, "taille": 64}),
    ("chunking_overlap_128", ["chunking", "overlap"], {"enabled": True, "taille": 128}),

    # --- Chunking taille minimale ---
    ("chunking_taille_min_on", ["chunking", "taille_minimale"], {"enabled": True, "valeur": 20}),

    # --- Chunking respect séparateurs ---
    ("chunking_respect_sep_on", ["chunking", "respect_separateurs_naturels"], True),

    # --- Embedding modèles par mot ---
    ("embedding_word2vec", ["embedding", "modele"], "word2vec"),
    ("embedding_glove", ["embedding", "modele"], "glove"),
    ("embedding_fasttext", ["embedding", "modele"], "fasttext"),

    # --- Embedding modèles par phrase ---
    ("embedding_mpnet", ["embedding", "modele"], "all-mpnet-base-v2"),

    # --- Embedding modèles par document ---
    ("embedding_nomic", ["embedding", "modele"], "nomic-embed-text"),

    # --- Embedding modèles contextuels ---
    ("embedding_bge_m3", ["embedding", "modele"], "BGE-M3"),
    ("embedding_e5_large", ["embedding", "modele"], "E5-large"),

    # --- Embedding normalisation OFF ---
    ("embedding_norm_off", ["embedding", "normalisation_vecteurs"], False),

    # --- Embedding dimension troncature ---
    ("embedding_trunc_128", ["embedding", "dimension_troncature"], {"enabled": True, "valeur": 128}),
    ("embedding_trunc_256", ["embedding", "dimension_troncature"], {"enabled": True, "valeur": 256}),

    # --- Embedding préfixe contexte ---
    ("embedding_prefix_passage", ["embedding", "prefixe_contexte"], {"enabled": True, "valeur": "passage: "}),

    # --- Embedding batch_size ---
    ("embedding_batch_64", ["embedding", "batch_size"], 64),

    # --- Indexing ---
    ("indexing_off", ["indexing", "enabled"], False),
    ("indexing_annoy", ["indexing", "library"], "annoy"),
    ("indexing_flat_l2", ["indexing", "type_index"], "IndexFlatL2"),
    ("indexing_ivf_flat", ["indexing", "type_index"], "IndexIVFFlat"),
    ("indexing_metrique_l2", ["indexing", "metrique_distance"], "l2"),
    ("indexing_metrique_produit", ["indexing", "metrique_distance"], "produit_scalaire"),
    ("indexing_quantif_on", ["indexing", "quantification_vecteurs"], True),

    # --- Retrieval stratégie ---
    ("retrieval_sparse", ["retrieval", "strategie"], "sparse"),
    ("retrieval_hybride", ["retrieval", "strategie"], "hybride"),

    # --- Retrieval top_k ---
    ("retrieval_top_1", ["retrieval", "top_k"], 1),
    ("retrieval_top_3", ["retrieval", "top_k"], 3),
    ("retrieval_top_10", ["retrieval", "top_k"], 10),

    # --- Retrieval seuil ---
    ("retrieval_seuil_03", ["retrieval", "seuil_similarite"], {"enabled": True, "valeur": 0.3}),
    ("retrieval_seuil_07", ["retrieval", "seuil_similarite"], {"enabled": True, "valeur": 0.7}),

    # --- Retrieval expansion ---
    ("retrieval_expansion_on", ["retrieval", "expansion_requete"], True),

    # --- Reranking ---
    ("reranking_minilm", ["reranking"], {
        "enabled": True, "modele": "ms-marco-MiniLM-L-6-v2",
        "chunks_entree": 10, "chunks_sortie": 3,
    }),
    ("reranking_electra", ["reranking"], {
        "enabled": True, "modele": "ms-marco-electra-base",
        "chunks_entree": 10, "chunks_sortie": 3,
    }),
    ("reranking_entree_5", ["reranking"], {
        "enabled": True, "modele": "ms-marco-MiniLM-L-6-v2",
        "chunks_entree": 5, "chunks_sortie": 3,
    }),
    ("reranking_sortie_2", ["reranking"], {
        "enabled": True, "modele": "ms-marco-MiniLM-L-6-v2",
        "chunks_entree": 10, "chunks_sortie": 2,
    }),
    ("reranking_sortie_5", ["reranking"], {
        "enabled": True, "modele": "ms-marco-MiniLM-L-6-v2",
        "chunks_entree": 10, "chunks_sortie": 5,
    }),

    # --- Generation modèles ---
    ("generation_llama70b", ["generation", "modele"], "llama3.1:70b"),
    ("generation_mistral", ["generation", "modele"], "mistral:7b"),
    ("generation_qwen", ["generation", "modele"], "qwen2.5:32b"),

    # --- Generation temperature ---
    ("generation_temp_0", ["generation", "temperature"], 0.0),
    ("generation_temp_03", ["generation", "temperature"], 0.3),
    ("generation_temp_05", ["generation", "temperature"], 0.5),
    ("generation_temp_07", ["generation", "temperature"], 0.7),
    ("generation_temp_1", ["generation", "temperature"], 1.0),

    # --- Generation taille max ---
    ("generation_max_256", ["generation", "taille_max_reponse"], 256),
    ("generation_max_1024", ["generation", "taille_max_reponse"], 1024),

    # --- Generation prompt système OFF ---
    ("generation_no_system", ["generation", "prompt_systeme"], False),

    # --- Generation citation ON ---
    ("generation_citation_on", ["generation", "citation_sources"], True),
]


# ============================================================
# UTILS
# ============================================================

def _set_nested(d: dict, keys: list, value):
    """Définit une valeur dans un dict imbriqué."""
    for key in keys[:-1]:
        d = d[key]
    d[keys[-1]] = value


def _get_nested(d: dict, keys: list):
    """Récupère une valeur dans un dict imbriqué."""
    for key in keys:
        d = d[key]
    return d


def _parse_value(raw: str):
    """Convertit une valeur CLI string en type Python approprié."""
    # Booléens
    if raw.lower() == "true":
        return True
    if raw.lower() == "false":
        return False
    # JSON (pour les dicts/listes)
    if raw.startswith("{") or raw.startswith("["):
        return json.loads(raw)
    # Nombres
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        pass
    return raw


def _short_value_name(value) -> str:
    """Crée un nom court pour une valeur (pour les noms de fichiers)."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, dict):
        # Prendre les valeurs significatives du dict
        parts = []
        for k, v in value.items():
            if k == "enabled":
                continue
            parts.append(str(v))
        return "_".join(parts) if parts else "dict"
    s = str(value).replace(".", "").replace(":", "").replace("/", "").replace(" ", "")
    return s[:20]


def _save_experiment(exp: dict, exp_num: int, output_dir: str) -> str:
    """Sauvegarde un fichier YAML d'expérience, retourne le nom du fichier."""
    filename = f"exp_{exp_num:04d}.yaml"
    exp_path = os.path.join(output_dir, filename)
    with open(exp_path, "w", encoding="utf-8") as f:
        yaml.dump(exp, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    return filename


# ============================================================
# MODE 1 : UNITAIRE (1 variation par expérience)
# ============================================================

def generate_experiments_unitaire(output_dir: str) -> List[dict]:
    """Génère baseline + 1 variation par paramètre."""
    experiments = []
    exp_num = 0

    # Baseline
    baseline = copy.deepcopy(BASELINE)
    baseline["experiment_id"] = f"exp_{exp_num:04d}_baseline"
    filename = _save_experiment(baseline, exp_num, output_dir)
    experiments.append({
        "exp_id": baseline["experiment_id"],
        "file": filename,
        "variation": "baseline",
        "parametre": "-",
        "valeur": "-",
    })
    logger.info(f"  {baseline['experiment_id']}")
    exp_num += 1

    # Variations
    for var_name, keys, value in VARIATIONS:
        exp = copy.deepcopy(BASELINE)
        exp_id = f"exp_{exp_num:04d}_{var_name}"
        exp["experiment_id"] = exp_id

        if len(keys) == 1:
            exp[keys[0]] = value if not isinstance(value, dict) else {**exp.get(keys[0], {}), **value}
        else:
            _set_nested(exp, keys, value)

        filename = _save_experiment(exp, exp_num, output_dir)
        experiments.append({
            "exp_id": exp_id,
            "file": filename,
            "variation": var_name,
            "parametre": ".".join(keys),
            "valeur": str(value),
        })
        logger.info(f"  {exp_id}")
        exp_num += 1

    return experiments


# ============================================================
# MODE 2 : COMBINATOIRE (produit cartésien)
# ============================================================

def _parse_combine_args(argv: List[str]) -> List[Tuple[str, List[Any]]]:
    """
    Parse les arguments du mode combinatoire.

    Entrée CLI :
        --cleaning.enlever_accents true false --embedding.modele model1 model2

    Retourne :
        [("cleaning.enlever_accents", [True, False]),
         ("embedding.modele", ["model1", "model2"])]
    """
    axes = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg.startswith("--") and arg != "--combine":
            param_name = arg[2:]  # enlever --
            values = []
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                values.append(_parse_value(argv[i]))
                i += 1
            if values:
                axes.append((param_name, values))
        else:
            i += 1
    return axes


def generate_experiments_combinatoire(axes: List[Tuple[str, List[Any]]], output_dir: str) -> List[dict]:
    """
    Génère le produit cartésien de toutes les combinaisons de paramètres.

    Args:
        axes: Liste de (nom_paramètre, [valeur1, valeur2, ...])
        output_dir: Répertoire de sortie.

    Returns:
        Liste des métadonnées d'expériences.
    """
    # Afficher un résumé avant de générer
    total = 1
    logger.info("Axes de variation :")
    for param_name, values in axes:
        logger.info(f"  {param_name} : {values} ({len(values)} valeurs)")
        total *= len(values)
    logger.info(f"Combinaisons totales : {total}")

    # Générer le produit cartésien
    param_names = [name for name, _ in axes]
    value_lists = [values for _, values in axes]

    experiments = []
    exp_num = 0

    for combination in itertools.product(*value_lists):
        exp = copy.deepcopy(BASELINE)

        # Construire le nom d'expérience
        name_parts = []
        variation_parts = []

        for param_name, value in zip(param_names, combination):
            keys = param_name.split(".")
            short_param = keys[-1]
            short_val = _short_value_name(value)
            name_parts.append(f"{short_param}_{short_val}")
            variation_parts.append(f"{param_name}={value}")

            # Appliquer la valeur dans la config
            if len(keys) == 1:
                if isinstance(value, dict):
                    exp[keys[0]] = {**exp.get(keys[0], {}), **value}
                else:
                    exp[keys[0]] = value
            else:
                _set_nested(exp, keys, value)

        exp_id = f"exp_{exp_num:04d}_{'__'.join(name_parts)}"
        # Tronquer si trop long pour le filesystem
        if len(exp_id) > 200:
            exp_id = f"exp_{exp_num:04d}_combo"
        exp["experiment_id"] = exp_id

        filename = _save_experiment(exp, exp_num, output_dir)

        experiments.append({
            "exp_id": exp_id,
            "file": filename,
            "variation": " + ".join(variation_parts),
            "parametre": " | ".join(param_names),
            "valeur": " | ".join(str(v) for v in combination),
        })
        logger.info(f"  {exp_id}")
        exp_num += 1

    return experiments


# ============================================================
# SAUVEGARDE INDEX CSV
# ============================================================

def _save_index(experiments: List[dict], output_dir: str):
    """Sauvegarde l'index CSV des expériences."""
    index_path = os.path.join(output_dir, "experiments_index.csv")
    with open(index_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["exp_id", "file", "variation", "parametre", "valeur"])
        writer.writeheader()
        writer.writerows(experiments)
    logger.info(f"Index sauvegarde dans {index_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Génération d'expériences RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples :

  # Mode unitaire (baseline + 1 variation par paramètre)
  python run_generate_experiments.py

  # Mode combinatoire (produit cartésien)
  python run_generate_experiments.py --combine \\
      --cleaning.enlever_accents true false \\
      --embedding.modele all-MiniLM-L6-v2 all-mpnet-base-v2 \\
      --chunking.taille 128 256 512

  # Combinaison modèle embedding × stratégie retrieval × reranking on/off
  python run_generate_experiments.py --combine \\
      --embedding.modele all-MiniLM-L6-v2 BGE-M3 E5-large \\
      --retrieval.strategie dense sparse hybride \\
      --reranking.enabled true false

  # Valeurs JSON pour les sous-dicts
  python run_generate_experiments.py --combine \\
      --chunking.overlap '{"enabled":true,"taille":32}' '{"enabled":true,"taille":64}' '{"enabled":false,"taille":0}'
""",
    )
    parser.add_argument("--combine", action="store_true",
                        help="Mode combinatoire : produit cartésien de tous les paramètres donnés")
    parser.add_argument("--output-dir", type=str, default="config/experiments",
                        help="Répertoire de sortie (défaut: config/experiments)")
    parser.add_argument("--clean", action="store_true",
                        help="Supprimer les expériences existantes avant de générer")

    # On parse seulement les arguments connus, le reste est pour le mode combinatoire
    args, remaining = parser.parse_known_args()

    output_dir = args.output_dir

    # Nettoyage si demandé
    if args.clean and os.path.exists(output_dir):
        import glob
        for f in glob.glob(os.path.join(output_dir, "exp_*.yaml")):
            os.remove(f)
        index_csv = os.path.join(output_dir, "experiments_index.csv")
        if os.path.exists(index_csv):
            os.remove(index_csv)
        logger.info(f"Repertoire {output_dir} nettoye")

    os.makedirs(output_dir, exist_ok=True)

    if args.combine:
        # Mode combinatoire
        axes = _parse_combine_args(remaining)
        if not axes:
            logger.error("Mode --combine sans paramètres. Exemple :")
            logger.error("  python run_generate_experiments.py --combine --embedding.modele model1 model2")
            sys.exit(1)
        experiments = generate_experiments_combinatoire(axes, output_dir)
    else:
        # Mode unitaire
        experiments = generate_experiments_unitaire(output_dir)

    _save_index(experiments, output_dir)

    logger.info(f"\n{len(experiments)} experiences generees dans {output_dir}")
    return experiments


if __name__ == "__main__":
    main()
