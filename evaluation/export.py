"""
Module Export : Génération du fichier Excel avec 3 feuilles de résultats.
Feuille 1 "Résultats" : 1 ligne par config, paramètres + métriques.
Feuille 2 "Par question" : 1 ligne par (question × config).
Feuille 3 "Delta analyse" : Impact de chaque paramètre ON/OFF.
"""

import logging
from typing import List, Dict

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

logger = logging.getLogger(__name__)

# Couleurs
GREEN_FILL = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
ORANGE_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
HEADER_FILL = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
THIN_BORDER = Border(
    left=Side(style="thin"),
    right=Side(style="thin"),
    top=Side(style="thin"),
    bottom=Side(style="thin"),
)

# Paramètres à extraire des configs pour la feuille 1
PARAM_COLUMNS = [
    ("cleaning", "enabled"),
    ("cleaning", "enlever_accents"),
    ("cleaning", "supprimer_articles"),
    ("cleaning", "enlever_majuscules"),
    ("cleaning", "enlever_espaces_abusifs"),
    ("cleaning", "supprimer_nombres"),
    ("cleaning", "transformer_nombres_en_lettres"),
    ("cleaning", "supprimer_urls_emails"),
    ("cleaning", "supprimer_caracteres_speciaux"),
    ("chunking", "strategie"),
    ("chunking", "taille"),
    ("chunking", "overlap.enabled"),
    ("chunking", "overlap.taille"),
    ("chunking", "taille_minimale.enabled"),
    ("chunking", "respect_separateurs_naturels"),
    ("embedding", "modele"),
    ("embedding", "normalisation_vecteurs"),
    ("embedding", "dimension_troncature.enabled"),
    ("embedding", "prefixe_contexte.enabled"),
    ("embedding", "batch_size"),
    ("indexing", "enabled"),
    ("indexing", "library"),
    ("indexing", "type_index"),
    ("indexing", "metrique_distance"),
    ("indexing", "quantification_vecteurs"),
    ("retrieval", "strategie"),
    ("retrieval", "top_k"),
    ("retrieval", "seuil_similarite.enabled"),
    ("retrieval", "expansion_requete"),
    ("reranking", "enabled"),
    ("reranking", "modele"),
    ("reranking", "chunks_entree"),
    ("reranking", "chunks_sortie"),
    ("generation", "modele"),
    ("generation", "temperature"),
    ("generation", "taille_max_reponse"),
    ("generation", "prompt_systeme"),
    ("generation", "citation_sources"),
]

METRIC_COLUMNS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
    "score_global",
]


def _get_nested_value(config: dict, section: str, key: str):
    """Récupère une valeur potentiellement imbriquée (ex: 'overlap.enabled')."""
    cfg = config.get(section, {})
    parts = key.split(".")
    for part in parts:
        if isinstance(cfg, dict):
            cfg = cfg.get(part, "N/A")
        else:
            return "N/A"
    return cfg


def _format_param_value(value) -> str:
    """Formate une valeur de paramètre pour l'affichage."""
    if isinstance(value, bool):
        return "ON" if value else "OFF"
    if value is None:
        return "N/A"
    return str(value)


def _build_results_df(all_results: List[Dict]) -> pd.DataFrame:
    """Construit le DataFrame de la feuille 1 (Résultats)."""
    rows = []
    for res in all_results:
        config = res["config"]
        scores = res.get("scores_moyens", {})
        row = {"exp_id": config.get("experiment_id", "unknown")}

        # Paramètres
        for section, key in PARAM_COLUMNS:
            col_name = f"{section}.{key}"
            value = _get_nested_value(config, section, key)
            row[col_name] = _format_param_value(value)

        # Métriques
        for metric in METRIC_COLUMNS:
            row[metric] = scores.get(metric, 0.0)

        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values("score_global", ascending=False).reset_index(drop=True)
    return df


def _build_per_question_df(all_results: List[Dict]) -> pd.DataFrame:
    """Construit le DataFrame de la feuille 2 (Par question)."""
    rows = []
    for res in all_results:
        exp_id = res["config"].get("experiment_id", "unknown")
        scores_par_q = res.get("scores_par_question", [])
        inference_results = res.get("inference_results", [])

        for i, q_scores in enumerate(scores_par_q):
            row = {
                "exp_id": exp_id,
                "question_id": q_scores.get("question_id", i),
                "question": q_scores.get("question", ""),
            }

            # Réponse RAG et ground truth
            if i < len(inference_results):
                row["reponse_rag"] = inference_results[i].get("answer", "")
                row["chunks_utilises"] = "; ".join(
                    c.get("text", "")[:100] for c in inference_results[i].get("chunks_used", [])
                )
            else:
                row["reponse_rag"] = ""
                row["chunks_utilises"] = ""

            row["ground_truth"] = res.get("ground_truths", [""])[i] if i < len(res.get("ground_truths", [])) else ""

            # Scores individuels
            for metric in METRIC_COLUMNS[:-1]:  # Pas score_global
                row[metric] = q_scores.get(metric, 0.0)

            rows.append(row)

    return pd.DataFrame(rows)


def _build_delta_df(all_results: List[Dict]) -> pd.DataFrame:
    """Construit le DataFrame de la feuille 3 (Delta analyse)."""
    # Collecter les scores par paramètre ON/OFF
    param_scores = {}

    for res in all_results:
        config = res["config"]
        score_global = res.get("scores_moyens", {}).get("score_global", 0.0)

        for section, key in PARAM_COLUMNS:
            value = _get_nested_value(config, section, key)
            if not isinstance(value, bool):
                continue

            param_name = f"{section}.{key}"
            if param_name not in param_scores:
                param_scores[param_name] = {"ON": [], "OFF": []}

            status = "ON" if value else "OFF"
            param_scores[param_name][status].append(score_global)

    # Calculer les deltas
    rows = []
    for param_name, scores in param_scores.items():
        if not scores["ON"] or not scores["OFF"]:
            continue

        avg_on = sum(scores["ON"]) / len(scores["ON"])
        avg_off = sum(scores["OFF"]) / len(scores["OFF"])
        delta = avg_on - avg_off

        rows.append({
            "parametre": param_name,
            "score_moyen_OFF": round(avg_off, 4),
            "score_moyen_ON": round(avg_on, 4),
            "delta": round(delta, 4),
            "nb_experiences_ON": len(scores["ON"]),
            "nb_experiences_OFF": len(scores["OFF"]),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("delta", ascending=False).reset_index(drop=True)
    return df


def _style_worksheet(ws, df: pd.DataFrame, is_results: bool = False):
    """Applique le style au worksheet."""
    # Style des headers
    for col_idx in range(1, len(df.columns) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
        cell.border = THIN_BORDER

    # Style des cellules
    for row_idx in range(2, len(df) + 2):
        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.border = THIN_BORDER
            cell.alignment = Alignment(horizontal="center")

            value = cell.value
            if is_results and isinstance(value, str):
                if value == "ON":
                    cell.fill = GREEN_FILL
                elif value == "OFF":
                    cell.fill = ORANGE_FILL

    # Ajuster la largeur des colonnes
    for col_idx in range(1, len(df.columns) + 1):
        col_letter = get_column_letter(col_idx)
        max_len = max(
            len(str(ws.cell(row=r, column=col_idx).value or ""))
            for r in range(1, min(len(df) + 2, 50))
        )
        ws.column_dimensions[col_letter].width = min(max(max_len + 2, 12), 40)


def export_results(all_results: List[Dict], output_path: str = "results/resultats_finaux.xlsx"):
    """
    Exporte les résultats dans un fichier Excel avec 3 feuilles.

    Args:
        all_results: Liste de dicts contenant config, scores, et résultats d'inférence.
        output_path: Chemin du fichier Excel de sortie.
    """
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    logger.info(f"Export des resultats vers {output_path}")

    # Construire les DataFrames
    df_results = _build_results_df(all_results)
    df_per_question = _build_per_question_df(all_results)
    df_delta = _build_delta_df(all_results)

    # Écrire dans Excel
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df_results.to_excel(writer, sheet_name="Résultats", index=False)
        df_per_question.to_excel(writer, sheet_name="Par question", index=False)
        df_delta.to_excel(writer, sheet_name="Delta analyse", index=False)

    # Appliquer les styles
    wb = load_workbook(output_path)

    _style_worksheet(wb["Résultats"], df_results, is_results=True)
    _style_worksheet(wb["Par question"], df_per_question)
    _style_worksheet(wb["Delta analyse"], df_delta)

    wb.save(output_path)
    logger.info(f"Export termine : {output_path}")
    logger.info(f"  - Resultats : {len(df_results)} configs")
    logger.info(f"  - Par question : {len(df_per_question)} lignes")
    logger.info(f"  - Delta analyse : {len(df_delta)} parametres")
