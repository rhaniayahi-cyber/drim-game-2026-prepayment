"""
cadre.py — Ce qui est commun à tous les scripts : chemins, paramètres, seuils, tranches et petites
fonctions. Chaque script l'importe (« from cadre import ... ») au lieu de tout réécrire.

Pourquoi un fichier commun ?
  - une notion n'est définie qu'à UN endroit : si on change la fin de suivi ou un seuil, tous les
    scripts suivent, sans risque d'oublier une copie ;
  - avec les données de la finale, seul ce fichier est à relire.
(Le nom ne commence pas par un chiffre : Python ne sait pas importer un fichier « 00_cadre.py ».)

Tous les seuils sont des CONVENTIONS fixées une fois pour toutes, avant de voir les résultats ;
la raison de chacune est écrite à côté.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
DOSSIER = Path(__file__).resolve().parent          # le dossier du projet (celui de ce fichier)
DONNEES = DOSSIER / "donnees"                      # données brutes (CSV Deloitte, dictionnaire)
EXTERNES = DONNEES / "externes"                    # séries externes (PMMS, prix immobiliers, chômage)
SORTIES = DOSSIER / "sorties"                      # fichiers produits par les scripts
SORTIES.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Paramètres des données
# ---------------------------------------------------------------------------
FIN_SUIVI = 202603         # dernier mois observé dans les données (à vérifier avec de nouvelles données)
HORIZON = 12               # Y regarde les 12 mois qui suivent la date d
GRAINE = 2026              # graine de tous les tirages au hasard : mêmes résultats à chaque exécution
LTV_MAX = 200              # LTV ou CLTV au-delà : valeur impossible (01, étape 2)
# Début de la période « hors temps » (dates d de 2022 à la fin) : après la hausse brutale des taux de
# 2022, le marché change de régime. Les modèles (bloc 2) sont jugés sur cette période ; le bloc 1 la
# montre à part pour voir ce qui change.
DEBUT_HORS_TEMPS = 202201
# Année mise de côté, juste avant le hors temps (= DEBUT_HORS_TEMPS − HORIZON mois) : le Y d'une ligne
# de 2021 regarde les 12 mois suivants, donc jusqu'en 2022. Ces lignes mélangeraient les deux périodes.
# En les mettant de côté, aucune fenêtre de Y de l'apprentissage ne déborde sur la période hors temps.
DEBUT_MISE_DE_COTE = 202101
NOMS_PERIODES = ["apprentissage", "mise de côté", "hors temps"]   # codes 0, 1, 2 de code_periode

# Codes de l'événement de sortie (dtt_evenement), d'après le dictionnaire.
LIBELLES_EVENEMENT = {0: "actif", 1: "remboursement anticipé", 2: "défaut",
                      3: "sortie technique", 4: "maturité"}

# Période des moratoires COVID (d'avril 2020 à juin 2021, bornes comprises). Le dictionnaire classe en
# défaut tout prêt à 90 jours d'impayés. Pendant les moratoires, des emprunteurs ont suspendu leurs
# mensualités avec l'accord du prêteur : ils passent en « défaut » sans vraie difficulté de crédit.
# Les défauts de cette période sont marqués (defaut_covid, 01 étape 3.c). La règle de Y ne change pas :
# ils restent des sorties concurrentes. Le bloc 1 mesure leur poids, le bloc 4 en fait une sensibilité.
DEBUT_COVID, FIN_COVID = 202004, 202106

# ---------------------------------------------------------------------------
# Seuils de lecture (les mêmes dans tous les blocs)
# ---------------------------------------------------------------------------
# Manquants : au-delà de 50 %, la variable manque pour plus de prêts qu'elle n'en décrit ; la compléter
# reviendrait à inventer la majorité de ses valeurs. On la retire.
SEUIL_MANQUANTS = 0.50

# Segment utilisable : au moins 1 000 prêts remboursés par anticipation. Un taux estimé sur n
# remboursements a une erreur relative d'environ 1 / √n : avec 1 000, environ 3 % du taux (± 6 % à 95 %).
# En dessous, le taux d'un segment bouge trop d'une année à l'autre pour servir à prévoir.
SEUIL_SEGMENT = 1000

# Taille minimale d'une classe quand on découpe une variable : 10 % des prêts (ou des lignes).
# On part des déciles (10 classes de 10 %) : une classe plus petite repose sur peu de prêts et son taux
# serait instable ; on la fusionne avec sa voisine.
PART_MIN_CLASSE = 0.10

# Force du lien avec Y (V de Cramér : 0 = aucun lien, 1 = lien parfait). Avec des millions de lignes,
# tout test est « significatif » : on lit donc la FORCE du lien, pas la p-valeur. Y vaut 1 sur environ
# une ligne sur huit : avec une cible aussi déséquilibrée, le V de Cramér reste petit même pour une
# variable utile, et la grille habituelle (0,1 / 0,3 / 0,5) classerait presque tout « négligeable ».
# On prend donc une grille plus fine, fixée une fois pour toutes :
#   < 0,05 négligeable ; 0,05 à 0,10 faible ; 0,10 à 0,20 moyen ; > 0,20 fort.
BORNES_V_CRAMER = [-1, 0.05, 0.10, 0.20, 1]
FORCES_DU_LIEN = ["négligeable", "faible", "moyen", "fort"]

# Deux variables « disent la même chose » au-delà de ces seuils : on n'en garde qu'une, sinon un modèle
# ne sait pas à laquelle attribuer l'effet et ses coefficients deviennent instables.
#   variables continues : |corrélation de Spearman| > 0,7 (seuil usuel d'une corrélation forte) ;
#   variables catégorielles : V de Cramér > 0,5 (même idée pour des catégories).
SEUIL_SPEARMAN = 0.7
SEUIL_CRAMER_PAIRE = 0.5

# Tests sur un tirage de lignes : 1 000 000 de lignes tirées au hasard suffisent pour un V de Cramér
# précis au millième, et le calcul reste rapide sur un ordinateur portable.
TAILLE_TIRAGE_TESTS = 1_000_000

# ---------------------------------------------------------------------------
# Tranches des variables de risque (les mêmes dans tous les blocs)
# ---------------------------------------------------------------------------
# Les bornes suivent les seuils que les prêteurs américains utilisent eux-mêmes pour fixer le prix
# d'un prêt : un taux de remboursement par tranche se lit alors comme une case de leur grille.
# FICO : 620 = score minimum de la plupart des prêts achetés par Freddie Mac et Fannie Mae ; 680, 740 et
#        780 = paliers de leur grille de prix (au-dessus de 780, le prix ne baisse plus).
#        Classes [a, b[ : la borne de gauche est incluse.
TRANCHES_FICO = ([300, 620, 680, 740, 780, 851], ["< 620", "620-679", "680-739", "740-779", "780 et plus"])
# LTV : 80 % = au-delà, l'assurance hypothécaire devient obligatoire ; 90 et 95 % = paliers de cette
#       assurance ; 60 % = premier palier de la grille de prix. Classes ]a, b] : « 80 » tombe dans 61-80.
TRANCHES_LTV = ([0, 60, 80, 90, 95, np.inf], ["60 ou moins", "61-80", "81-90", "91-95", "plus de 95"])
# DTI (charges de dette / revenu) : 36 % = règle traditionnelle d'octroi ; 43 % = plafond du « prêt
#       qualifié » de la réglementation américaine ; 50 % = plafond des agences. Classes [a, b[.
TRANCHES_DTI = ([0, 30, 37, 44, 51, np.inf], ["< 30", "30-36", "37-43", "44-50", "plus de 50"])


# Classes d'ancienneté (bloc 1 : A2.a, A3, A5 ; bloc 2 : variable du modèle et segments) :
# ]0, 12], ]12, 36], ]36, +inf[.
#   - 1 à 12 mois : l'emprunteur vient de payer ses frais d'octroi ; refinancer si tôt est rarement
#     rentable, et les taux ont rarement eu le temps de bouger : le remboursement est faible ;
#   - 13 à 36 mois : la période où l'intérêt de refinancer et les déménagements montent en charge ;
#   - 37 mois et plus : il reste surtout les emprunteurs qui n'ont pas remboursé malgré les occasions
#     passées (effet d'« usure » de la population, H7).
# La figure F1b (02, A2.c) montre le taux mois par mois : elle permet de vérifier que ces bornes
# suivent bien la forme de la courbe.
CLASSES_ANCIENNETE = ([0, 12, 36, np.inf], ["1-12 mois", "13-36 mois", "37 mois et plus"])

# Niveau d'une prévision : le rapport « remboursements prévus / remboursements observés » est jugé
# correct entre 0,8 et 1,25. Les bornes sont symétriques en rapport (1 / 1,25 = 0,8) : prévoir 25 %
# de trop ou 20 % de trop peu, c'est la même erreur « d'un facteur 1,25 ». Au-delà, la banque se
# tromperait de plus d'un quart sur ses flux de remboursement, ce qui change sa couverture.
BORNES_NIVEAU = (0.8, 1.25)

# Backtesting (comparer le nombre de remboursements prévu et observé d'un groupe de prêts) : niveaux de
# confiance des intervalles d'acceptation, sur le principe des « feux » des banques. Écart dans
# l'intervalle à 95 % : vert (rien d'anormal) ; entre 95 et 99 % : orange (à surveiller) ; au-delà de
# 99 % : rouge (le modèle se trompe de niveau, ce n'est plus du hasard). Les mêmes niveaux serviront
# aux blocs 3 et 4.
NIVEAUX_BACKTESTING = (0.95, 0.99)


# ---------------------------------------------------------------------------
# Petites fonctions
# ---------------------------------------------------------------------------
# Dates : on ne peut pas faire 202512 + 1 = 202601 avec des AAAAMM. Avec un numéro de mois continu
# (année × 12 + mois − 1), « + 1 » veut bien dire « mois suivant ».
def vers_numero(aaaamm):
    """AAAAMM -> numéro de mois continu. Accepte un nombre, un tableau ou une colonne (les vides restent NaN)."""
    aaaamm = pd.to_numeric(aaaamm)
    return (aaaamm // 100) * 12 + (aaaamm % 100) - 1


def vers_aaaamm(numero):
    """Numéro de mois continu -> AAAAMM (inverse de vers_numero)."""
    return (numero // 12) * 100 + (numero % 12) + 1


def code_periode(numero):
    """Période de chaque date d (numéro de mois) : 0 apprentissage, 1 mise de côté, 2 hors temps
    (noms dans NOMS_PERIODES). Les mêmes bornes servent au bloc 1 (description) et au bloc 2 (modèles)."""
    numero = np.asarray(numero)
    return ((numero >= vers_numero(DEBUT_MISE_DE_COTE)).astype("int8")
            + (numero >= vers_numero(DEBUT_HORS_TEMPS)).astype("int8"))


def mois_origination(premier_paiement_aaaamm):
    """Mois d'origination (numéro de mois) = premier paiement − 2 mois.
    La base ne donne pas la date de signature. Aux États-Unis, la première mensualité tombe en général
    le 1er du 2e mois après la signature (signature en janvier, premier paiement le 1er mars), car les
    intérêts se paient à terme échu. C'est une approximation : le taux a souvent été bloqué quelques
    semaines avant la signature."""
    return vers_numero(premier_paiement_aaaamm) - 2


def nombre(n):
    """Écrit un nombre entier avec des espaces entre les milliers (812 490)."""
    return f"{n:,.0f}".replace(",", " ")


def enregistrer_csv(tableau, chemin):
    """Enregistre un tableau en CSV lisible par Excel en français (séparateur « ; », virgule décimale)."""
    tableau.to_csv(chemin, sep=";", decimal=",", encoding="utf-8-sig")


def lire_pmms():
    """Le PMMS mensuel préparé par 01_donnees.py : index = mois AAAAMM, colonnes pmms30 et pmms15 (en %)."""
    return pd.read_csv(EXTERNES / "pmms_mensuel.csv", sep=";", decimal=",", index_col="mois")


def lire_fred(nom):
    """Une série quotidienne de la FRED (Réserve fédérale de Saint-Louis), enregistrée telle quelle dans
    donnees/externes/<nom>.csv (deux colonnes : date, valeur), ramenée au mois par la moyenne des jours
    cotés. Les jours fériés sont vides dans le fichier : ils ne comptent pas. C'est la même convention
    que le PMMS (moyenne des semaines du mois) : un taux de la FRED et le PMMS d'un même mois se
    comparent. Index = mois AAAAMM, comme lire_pmms."""
    brut = pd.read_csv(EXTERNES / f"{nom}.csv")
    date = pd.to_datetime(brut.iloc[:, 0])
    valeur = pd.to_numeric(brut.iloc[:, 1], errors="coerce")       # « . » ou vide -> NaN
    mois = date.dt.year * 100 + date.dt.month
    return valeur.groupby(mois).mean().dropna().rename(nom)


def v_de_cramer(a, b):
    """V de Cramér entre deux variables en classes : 0 = aucun lien, 1 = lien parfait.
    Contrairement au Khi-2, il ne grossit pas avec le nombre de lignes : il mesure la FORCE du lien."""
    from scipy import stats
    tableau = pd.crosstab(a, b)
    if min(tableau.shape) < 2:
        return np.nan
    khi2 = stats.chi2_contingency(tableau, correction=False)[0]
    return float(np.sqrt(khi2 / (tableau.to_numpy().sum() * (min(tableau.shape) - 1))))


def force_du_lien(v):
    """Lecture d'un ou plusieurs V de Cramér avec la grille commune (négligeable, faible, moyen, fort)."""
    return pd.cut(v, BORNES_V_CRAMER, labels=FORCES_DU_LIEN)


# ---------------------------------------------------------------------------
# Style commun des figures
# ---------------------------------------------------------------------------
ENCRE = "#0b0b0b"          # texte principal
ENCRE_2 = "#52514e"        # texte secondaire (axes, notes)
GRILLE = "#e4e3df"         # lignes de grille
BLEU = "#2a78d6"           # couleur d'une série unique
ORANGE = "#eb6834"
VERT = "#1baf7a"
JAUNE = "#eda100"
BLEUS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]   # du clair au foncé (tranches ordonnées)


def style_figures():
    """Fond clair, texte gris foncé, grille discrète, pas de cadre inutile (appelé une fois par script)."""
    import matplotlib
    matplotlib.use("Agg")          # dessine dans des fichiers, sans ouvrir de fenêtre
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": ENCRE_2, "axes.labelcolor": ENCRE_2, "text.color": ENCRE,
        "xtick.color": ENCRE_2, "ytick.color": ENCRE_2, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 0.8,
    })


# Contrôle : l'année mise de côté dure bien HORIZON mois, juste avant le hors temps.
assert vers_numero(DEBUT_HORS_TEMPS) - vers_numero(DEBUT_MISE_DE_COTE) == HORIZON, \
    "DEBUT_MISE_DE_COTE doit être DEBUT_HORS_TEMPS − HORIZON mois"
assert abs(BORNES_NIVEAU[0] * BORNES_NIVEAU[1] - 1) < 1e-9, "BORNES_NIVEAU doit être symétrique en rapport"
