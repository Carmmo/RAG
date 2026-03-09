"""
Module 2 - Nettoyage : Nettoyage configurable du texte extrait.
Chaque option est activable/désactivable individuellement via la config YAML.
"""

import re
import logging
import unicodedata

logger = logging.getLogger(__name__)


def _enlever_accents(text: str) -> str:
    """Supprime les accents (é -> e, ç -> c, etc.)."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _supprimer_articles(text: str) -> str:
    """Supprime les articles français (le, la, les, l', un, une, des, du, de, d', au, aux)."""
    pattern = r"\b(le|la|les|l'|un|une|des|du|de|d'|au|aux)\b"
    text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    # Nettoyer les espaces multiples résultants
    return re.sub(r" {2,}", " ", text)


def _enlever_majuscules(text: str) -> str:
    """Convertit tout le texte en minuscules."""
    return text.lower()


def _enlever_espaces_abusifs(text: str) -> str:
    """Supprime les espaces multiples, tabs, et espaces en début/fin de ligne."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _supprimer_nombres(text: str) -> str:
    """Supprime tous les nombres du texte."""
    text = re.sub(r"\b\d+([.,]\d+)*\b", "", text)
    return re.sub(r" {2,}", " ", text)


_NOMBRES_FR = {
    0: "zéro", 1: "un", 2: "deux", 3: "trois", 4: "quatre",
    5: "cinq", 6: "six", 7: "sept", 8: "huit", 9: "neuf",
    10: "dix", 11: "onze", 12: "douze", 13: "treize", 14: "quatorze",
    15: "quinze", 16: "seize", 17: "dix-sept", 18: "dix-huit", 19: "dix-neuf",
    20: "vingt", 30: "trente", 40: "quarante", 50: "cinquante",
    60: "soixante", 70: "soixante-dix", 80: "quatre-vingts", 90: "quatre-vingt-dix",
    100: "cent", 1000: "mille",
}


def _nombre_en_lettres(n: int) -> str:
    """Convertit un entier (0-9999) en lettres françaises."""
    if n < 0:
        return "moins " + _nombre_en_lettres(-n)
    if n in _NOMBRES_FR:
        return _NOMBRES_FR[n]
    if n < 100:
        dizaine = (n // 10) * 10
        unite = n % 10
        if dizaine == 70:
            return "soixante-" + _nombre_en_lettres(10 + unite)
        if dizaine == 90:
            return "quatre-vingt-" + _nombre_en_lettres(10 + unite)
        if unite == 1 and dizaine in (20, 30, 40, 50, 60):
            return _NOMBRES_FR[dizaine] + " et un"
        return _NOMBRES_FR.get(dizaine, str(dizaine)) + "-" + _NOMBRES_FR.get(unite, str(unite))
    if n < 1000:
        centaines = n // 100
        reste = n % 100
        prefix = "cent" if centaines == 1 else _nombre_en_lettres(centaines) + " cents" if reste == 0 else _nombre_en_lettres(centaines) + " cent"
        if reste == 0:
            return prefix
        return prefix + " " + _nombre_en_lettres(reste)
    if n < 10000:
        milliers = n // 1000
        reste = n % 1000
        prefix = "mille" if milliers == 1 else _nombre_en_lettres(milliers) + " mille"
        if reste == 0:
            return prefix
        return prefix + " " + _nombre_en_lettres(reste)
    return str(n)


def _transformer_nombres_en_lettres(text: str) -> str:
    """Remplace les nombres par leur écriture en lettres (français)."""
    def _replace_match(match):
        try:
            n = int(match.group(0))
            if 0 <= n <= 9999:
                return _nombre_en_lettres(n)
            return match.group(0)
        except ValueError:
            return match.group(0)

    return re.sub(r"\b\d+\b", _replace_match, text)


def _supprimer_urls_emails(text: str) -> str:
    """Supprime les URLs et adresses email."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"www\.\S+", "", text)
    text = re.sub(r"\S+@\S+\.\S+", "", text)
    return re.sub(r" {2,}", " ", text)


def _supprimer_caracteres_speciaux(text: str) -> str:
    """Supprime les caractères spéciaux, garde lettres, chiffres, espaces et ponctuation de base."""
    text = re.sub(r"[^\w\s.,;:!?'\"()\-\n]", "", text)
    return re.sub(r" {2,}", " ", text)


# Mapping nom d'option -> fonction
_CLEANING_FUNCTIONS = {
    "enlever_accents": _enlever_accents,
    "supprimer_articles": _supprimer_articles,
    "enlever_majuscules": _enlever_majuscules,
    "enlever_espaces_abusifs": _enlever_espaces_abusifs,
    "supprimer_nombres": _supprimer_nombres,
    "transformer_nombres_en_lettres": _transformer_nombres_en_lettres,
    "supprimer_urls_emails": _supprimer_urls_emails,
    "supprimer_caracteres_speciaux": _supprimer_caracteres_speciaux,
}

# Ordre d'application recommandé
_CLEANING_ORDER = [
    "supprimer_urls_emails",
    "supprimer_caracteres_speciaux",
    "enlever_accents",
    "supprimer_articles",
    "enlever_majuscules",
    "supprimer_nombres",
    "transformer_nombres_en_lettres",
    "enlever_espaces_abusifs",
]


def clean(text: str, config: dict) -> str:
    """
    Applique les étapes de nettoyage configurées sur le texte.

    Args:
        text: Texte brut extrait.
        config: Dictionnaire de configuration (clé 'cleaning').

    Returns:
        Texte nettoyé.
    """
    cleaning_cfg = config.get("cleaning", {})

    # Si le nettoyage est globalement désactivé
    if not cleaning_cfg.get("enabled", True):
        logger.info("Nettoyage desactive globalement")
        return text

    # Vérification d'incompatibilité
    if cleaning_cfg.get("supprimer_nombres", False) and cleaning_cfg.get("transformer_nombres_en_lettres", False):
        logger.warning("supprimer_nombres et transformer_nombres_en_lettres sont incompatibles. "
                       "supprimer_nombres sera prioritaire.")

    applied = []
    for step_name in _CLEANING_ORDER:
        if not cleaning_cfg.get(step_name, False):
            continue
        # Gérer l'incompatibilité
        if step_name == "transformer_nombres_en_lettres" and cleaning_cfg.get("supprimer_nombres", False):
            continue

        func = _CLEANING_FUNCTIONS[step_name]
        text = func(text)
        applied.append(step_name)

    logger.info(f"Nettoyage applique : {applied if applied else 'aucune etape active'}")
    return text
