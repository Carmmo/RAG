"""
Génération automatique des expériences YAML.
Crée une config baseline + une expérience par variation d'un seul paramètre.
Sauvegarde dans config/experiments/ et génère config/experiments_index.csv.
"""

import os
import copy
import csv
import logging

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
# VARIATIONS : (description, chemin_paramètre, valeur)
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


def _set_nested(d: dict, keys: list, value):
    """Définit une valeur dans un dict imbriqué."""
    for key in keys[:-1]:
        d = d[key]
    d[keys[-1]] = value


def generate_experiments():
    """Génère toutes les configs d'expérience."""
    output_dir = "config/experiments"
    os.makedirs(output_dir, exist_ok=True)

    experiments = []
    exp_num = 0

    # Baseline
    baseline = copy.deepcopy(BASELINE)
    baseline["experiment_id"] = f"exp_{exp_num:03d}_baseline"
    exp_path = os.path.join(output_dir, f"exp_{exp_num:03d}.yaml")
    with open(exp_path, "w", encoding="utf-8") as f:
        yaml.dump(baseline, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    experiments.append({
        "exp_id": baseline["experiment_id"],
        "file": f"exp_{exp_num:03d}.yaml",
        "variation": "baseline",
        "parametre": "-",
        "valeur": "-",
    })
    logger.info(f"  {baseline['experiment_id']}")
    exp_num += 1

    # Variations
    for var_name, keys, value in VARIATIONS:
        exp = copy.deepcopy(BASELINE)
        exp_id = f"exp_{exp_num:03d}_{var_name}"
        exp["experiment_id"] = exp_id

        if len(keys) == 1:
            exp[keys[0]] = value if not isinstance(value, dict) else {**exp.get(keys[0], {}), **value}
        else:
            _set_nested(exp, keys, value)

        exp_path = os.path.join(output_dir, f"exp_{exp_num:03d}.yaml")
        with open(exp_path, "w", encoding="utf-8") as f:
            yaml.dump(exp, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

        param_str = ".".join(keys)
        val_str = str(value) if not isinstance(value, dict) else str(value)

        experiments.append({
            "exp_id": exp_id,
            "file": f"exp_{exp_num:03d}.yaml",
            "variation": var_name,
            "parametre": param_str,
            "valeur": val_str,
        })
        logger.info(f"  {exp_id}")
        exp_num += 1

    # Index CSV
    index_path = os.path.join(output_dir, "experiments_index.csv")
    with open(index_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["exp_id", "file", "variation", "parametre", "valeur"])
        writer.writeheader()
        writer.writerows(experiments)

    logger.info(f"\n{len(experiments)} experiences generees dans {output_dir}")
    logger.info(f"Index sauvegarde dans {index_path}")

    return experiments


if __name__ == "__main__":
    generate_experiments()
