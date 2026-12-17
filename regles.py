"""
regles.py — La règle de jugement, ses seuils et ses mesures, communs aux blocs 2 et 3.

Ces lignes viennent de 03_bloc2_taux.py, déplacées sans rien changer au calcul. Les deux blocs les
importent d'ici : une notion n'a qu'UNE définition, et le bloc 3 juge ses hypothèses exactement comme
le bloc 2. Le texte de la règle est en tête de 03_bloc2_taux.py (« LA RÈGLE DE JUGEMENT »).
Deux changements de forme seulement, pour servir aux deux blocs :
  - lecture_effet, effet_variable et tester_variable reçoivent le sens attendu (+1 ou −1) au lieu de
    le lire dans le SENS_ATTENDU du script ;
  - verdict_hypothese reçoit les années du hors temps (periode_ht) au lieu de les lire dans le script.
La régression sur classes et le jugement d'une variable (partie 14) sont une classe, Regressions : chaque
bloc lui donne SES données (les classes de ses lignes, son modèle de base, ses sens attendus), et le
calcul est le même. Les coupures et LightGBM restent dans le script du bloc.

Contenu, dans l'ordre :
  1. écrire les nombres à la française (pct, fr) ;
  2. les seuils de la règle de jugement ;
  3. les définitions communes du modèle : l'occasion favorable, les contrôles, le modèle de base ;
  4. la règle des classes (decouper, en_classes, etiquettes, v_cramer_classes) ;
  5. la stabilité (PSI) ;
  6. les mesures de performance ;
  7. l'estimation sur les combinaisons de classes (combinaisons, newton) ;
  8. la règle de jugement, en fonctions ;
  9. le backtesting ;
  10. les chocs de taux de la sensibilité ;
  11. les échantillons (tirage 70 / 30 par prêt) et les textes des périodes ;
  12. les variables de taux communes : PMMS, écart, écart à l'origine, occasions passées ;
  13. la préparation d'une variable : univarié, lien avec Y, classes, WoE / IV ;
  14. la régression sur classes et la règle de jugement d'une variable (classe Regressions).
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit                    # expit(x) = 1 / (1 + e^−x)

from cadre import (PART_MIN_CLASSE, BORNES_NIVEAU, NIVEAUX_BACKTESTING, GRAINE, HORIZON,
                   DEBUT_MISE_DE_COTE, DEBUT_HORS_TEMPS, vers_numero, vers_aaaamm, code_periode,
                   mois_origination, lire_pmms, v_de_cramer, SEUIL_SEGMENT)


# ---------------------------------------------------------------------------
# 1. Écrire les nombres à la française
# ---------------------------------------------------------------------------
def pct(v, decimales=1):
    """Un taux (0,123) écrit en pourcentage à la française (« 12,3 % »). La seule façon d'afficher un
    pourcentage dans tout le script."""
    return f"{v * 100:.{decimales}f} %".replace(".", ",")


def fr(v, decimales, signe=False):
    """Un nombre écrit à la française (« 0,6123 », « +0,0012 » si signe=True). La seule façon d'afficher
    un nombre à virgule dans une phrase du script (les tableaux, eux, restent au format de pandas)."""
    return f"{v:{'+' if signe else ''}.{decimales}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# 2. Les seuils de la règle de jugement, posés une seule fois, avant tout résultat
# ---------------------------------------------------------------------------
GAIN_AUC_MIN = 0.001                             # prévision améliorée : AUC + 0,001 au moins…
GAIN_AUC_TEXTE = fr(GAIN_AUC_MIN, 3)                 # le même seuil, écrit à la française
RISQUE = 0.05                                    # tous les tests du script sont faits à 5 %
Z_5_POUR_CENT = float(stats.norm.ppf(1 - RISQUE / 2))   # significatif à 5 % : |coefficient / écart-type| ≥ 1,96
COEF_MAX = 10              # garde-fou de calcul : un coefficient au-delà de ± 10 (rapport des cotes
                           # > 20 000) vient d'une classe presque vide ; il n'est pas lu (« non estimable »)
ANNEES_STABLES_MIN = 3                           # stable : sens attendu au moins 3 années du hors temps
PARTS_CALIBRATION = 10                           # erreur de calibration : 10 parts de prévision


# ---------------------------------------------------------------------------
# 3. Les définitions communes du modèle
# ---------------------------------------------------------------------------
# Occasion favorable (H7 et H18 du bloc 2 ; H4, H12, H13, H20 et H24 du bloc 3) : écart du mois au-dessus
# de 0,5 point. En dessous, le gain de refinancer couvre mal les frais : c'est un seuil courant.
SEUIL_OCCASION = 0.5
# Variables de CONTRÔLE : toujours dans le modèle, sans hypothèse ni sens attendu. L'écart à
# l'origine (la prime payée à l'octroi) est lié à l'écart du mois et au profil de l'emprunteur :
# sans lui, une partie de son effet serait attribuée à l'écart (H2), à l'ancienneté (H5) ou au profil.
CONTROLES = ["ecart_origine"]
# Le modèle de base : ancienneté + écart (H5 + H2), plus les contrôles. Fixé à l'avance (bloc 2, B4).
BASE_MODELE = ["anciennete", "ecart"] + CONTROLES
# La règle de découpage des variables du modèle de base et des occasions passées (texte : bloc 2, 0.c) :
#   « monotone » : le taux de Y évolue dans un seul sens d'une classe à la suivante ;
#   « libre »    : la forme n'est pas imposée (ancienneté : H5, une bosse ; écart à l'origine : contrôle).
# Les deux blocs découpent ces variables avec ces règles, sur les mêmes lignes : mêmes classes.
REGLES_CLASSES = {"anciennete": "libre", "ecart": "monotone", "ecart_origine": "libre", "occasions": "monotone"}
# Le sens attendu de l'écart (H2) : plus on paie au-dessus du marché, plus on rembourse. C'est aussi la
# SEULE contrainte monotone des LightGBM des deux blocs (B5, C7).
SENS_ECART = +1


# ---------------------------------------------------------------------------
# 4. La règle des classes (texte : 03_bloc2_taux.py, B1.d)
# ---------------------------------------------------------------------------
PART_MIN = PART_MIN_CLASSE   # part minimale d'une classe (cadre.py), la même règle qu'au bloc 1 (A7)
ECART_MIN = 0.005            # 0,5 point de taux de Y entre deux classes voisines
MAX_CLASSES = 8


def decouper(x, y, regle, part_min=PART_MIN):
    """Classes d'une variable selon les règles ci-dessus. Renvoie les bornes intérieures
    (une classe de plus que de bornes), le nombre de lignes et le nombre de Y = 1 par classe.
    part_min : la part minimale d'une classe, parmi les lignes x ; PART_MIN partout, sauf pour
    l'exception de H16 (B10), où les sous-classes ne doivent avoir que PART_MIN_VERROU de TOUTES les
    lignes d'apprentissage (B10 passe la part correspondante parmi les lignes du bas)."""
    bornes = list(np.unique(np.quantile(x, np.arange(1, round(1 / part_min)) * part_min)))   # parts égales
    codes = en_classes(x, bornes)                                # x ≤ borne 0 -> classe 0, etc.
    n = list(np.bincount(codes, minlength=len(bornes) + 1).astype(float))
    s = list(np.bincount(codes, weights=y, minlength=len(bornes) + 1))

    def fusionner(k):
        """Réunit la classe k et la classe k + 1 (on retire la borne qui les sépare)."""
        n[k] += n.pop(k + 1)
        s[k] += s.pop(k + 1)
        bornes.pop(k)

    # Une classe vide (dernier décile égal au maximum, par exemple) est réunie à sa voisine.
    while 0 in n:
        k = n.index(0)
        fusionner(k - 1 if k > 0 else k)
    sens = 1
    while len(n) > 1:
        taux = np.array(s) / np.array(n)
        part = np.array(n) / sum(n)
        diff = np.diff(taux)
        sens = 1 if taux[-1] >= taux[0] else -1
        petites = np.flatnonzero(part < part_min)
        if len(petites):                                         # règle 1
            k = petites[np.argmin(part[petites])]
            if k == 0:
                fusionner(0)
            elif k == len(n) - 1:
                fusionner(k - 1)
            else:                                                # avec la voisine au taux le plus proche
                fusionner(k - 1 if abs(taux[k] - taux[k - 1]) <= abs(taux[k + 1] - taux[k]) else k)
            continue
        if regle == "monotone":                                  # règle 2
            mauvais = np.flatnonzero(np.sign(diff) == -sens)
            if len(mauvais):
                fusionner(int(mauvais[np.argmin(np.abs(diff[mauvais]))]))
                continue
        proches = np.flatnonzero(np.abs(diff) < ECART_MIN)       # règle 3
        if len(proches):
            fusionner(int(proches[np.argmin(np.abs(diff[proches]))]))
            continue
        if len(n) > MAX_CLASSES:                                 # règle 4
            fusionner(int(np.argmin(np.abs(diff))))
            continue
        break
    return bornes, np.array(n), np.array(s), sens


def en_classes(x, bornes):
    """Classe de chaque valeur (0 = première classe), avec des bornes faites par decouper (fermées à
    droite). C'est la SEULE façon de mettre une variable en classes dans tout le script : partout, la
    même convention de bornes, et le même refus des valeurs manquantes (une valeur manquante tomberait
    sans bruit dans la dernière classe : on arrête le script à la place)."""
    x = np.asarray(x)
    if np.isnan(x).any():
        raise ValueError(f"{int(np.isnan(x).sum())} valeurs manquantes : à traiter avant de mettre "
                         "la variable en classes")
    return np.searchsorted(bornes, x, side="left").astype(np.int8)


def etiquettes(bornes, entier):
    """Noms lisibles des classes : « ≤ 0,50 », « ]0,50 ; 1,00] », « > 1,00 » (entiers : « 9 à 15 »)."""
    if not bornes:
        return ["toutes"]
    if entier:
        b = [int(v) for v in bornes]
        return ([f"≤ {b[0]}"] + [f"{u + 1} à {v}" for u, v in zip(b[:-1], b[1:])]
                + [f"≥ {b[-1] + 1}"])
    f = lambda v: fr(v, 2)
    return ([f"≤ {f(bornes[0])}"] + [f"]{f(u)} ; {f(v)}]" for u, v in zip(bornes[:-1], bornes[1:])]
            + [f"> {f(bornes[-1])}"])


def v_cramer_classes(n, s):
    """V de Cramér entre les classes et Y, calculé directement à partir des effectifs
    (n lignes et s lignes Y = 1 par classe) : évite un tableau croisé sur des millions de lignes."""
    N, S = n.sum(), s.sum()
    observes = np.stack([s, n - s])                              # Y = 1, Y = 0
    attendus = np.stack([n * S / N, n * (N - S) / N])
    khi2 = ((observes - attendus) ** 2 / attendus).sum()
    return float(np.sqrt(khi2 / N))


# ---------------------------------------------------------------------------
# 5. La stabilité d'une répartition (PSI)
# ---------------------------------------------------------------------------
#   PSI = somme sur les classes de (part B − part A) × ln(part B / part A)
#   moins de PSI_STABLE : stable ; de PSI_STABLE à PSI_CHANGE : à surveiller ; au-delà : la population
#   a changé. Les mêmes seuils servent à tous les PSI.
PSI_STABLE, PSI_CHANGE = 0.10, 0.25


def psi(part_a, part_b):
    """Indice de stabilité entre deux répartitions (parts par classe)."""
    a = np.clip(part_a, 1e-6, None)
    b = np.clip(part_b, 1e-6, None)
    return float(((b - a) * np.log(b / a)).sum())


def lecture_psi(valeur):
    return "stable" if valeur < PSI_STABLE else ("à surveiller" if valeur < PSI_CHANGE else "a changé")


def psi_score(prevu_app, prevu_autre):
    """PSI des prévisions entre l'apprentissage et un autre échantillon (texte : 03_bloc2_taux.py, B15.a) :
    les prévisions de l'apprentissage sont coupées en PARTS_CALIBRATION parts égales (les mêmes parts que
    l'erreur de calibration), et on regarde quelle part des lignes de l'autre échantillon tombe dans
    chacune. Les bornes sont des VALEURS de prévision : deux lignes de même prévision tombent toujours dans
    la même part. NaN si la prévision est constante (PSI sans objet)."""
    bornes = np.unique(np.quantile(prevu_app, np.arange(1, PARTS_CALIBRATION) / PARTS_CALIBRATION))
    if len(bornes) == 0:
        return np.nan
    parts = [np.bincount(np.searchsorted(bornes, p, side="right"), minlength=len(bornes) + 1) / len(p)
             for p in (prevu_app, prevu_autre)]
    return psi(parts[0], parts[1])


# ---------------------------------------------------------------------------
# 6. Les mesures de performance : définies UNE fois, ici
# ---------------------------------------------------------------------------
def comptes_par_score(score, y):
    """Pour chaque score distinct (rangés du plus petit au plus grand) : le nombre de Y = 1 et le
    nombre de Y = 0. Base commune de l'AUC, des paires concordantes et de la courbe CAP : les trois
    traitent donc les égalités de score exactement de la même façon."""
    valeurs, code = np.unique(score, return_inverse=True)
    pos_ = np.bincount(code, weights=y, minlength=len(valeurs))
    neg_ = np.bincount(code, minlength=len(valeurs)) - pos_
    return pos_, neg_


def auc(score, y):
    """AUC (aire sous la courbe ROC), exacte même quand beaucoup de lignes ont le même score.
    C'est la probabilité qu'un prêt remboursé (Y = 1), pris au hasard, ait un score plus élevé
    qu'un prêt non remboursé (Y = 0) ; une égalité compte pour moitié. 0,5 = hasard, 1 = parfait."""
    pos_, neg_ = comptes_par_score(score, y)
    neg_dessous = np.cumsum(neg_) - neg_                         # Y = 0 avec un score plus bas
    return float((pos_ * (neg_dessous + 0.5 * neg_)).sum() / (pos_.sum() * neg_.sum()))


def paires_concordantes(score, y):
    """Les indicateurs d'association des banques (« taux de paires concordantes »). On forme toutes les
    paires (un prêt remboursé, un prêt non remboursé). Une paire est :
      concordante (nc) si le remboursé a le score le plus haut : le modèle les range dans le bon ordre ;
      discordante (nd) dans le cas inverse ; à égalité (ne) si les deux scores sont égaux.
    Les quatre indicateurs se lisent comme l'AUC, mais chacun traite les égalités à sa façon :
      c         = (nc + ne / 2) / (nc + nd + ne)       c'est exactement l'AUC ;
      Somers' D = (nc − nd) / (nc + nd + ne)           = 2 × c − 1 : c'est le Gini, et l'Accuracy Ratio (AR) ;
      Gamma     = (nc − nd) / (nc + nd)                ignore les égalités : il monte quand le modèle a
                                                       peu de scores différents (une grille, des classes) ;
      Tau-a     = (nc − nd) / (N (N − 1) / 2)          divise par TOUTES les paires, même deux prêts
                                                       remboursés : il est petit quand Y = 1 est rare.
    Ils ne disent rien du niveau prévu : ils ne regardent que l'ordre."""
    pos_, neg_ = comptes_par_score(score, y)
    neg_dessous = np.cumsum(neg_) - neg_
    nc = float((pos_ * neg_dessous).sum())
    ne = float((pos_ * neg_).sum())
    nd = float(pos_.sum() * neg_.sum()) - nc - ne
    n = float(len(y))
    return {"c": (nc + ne / 2) / (nc + nd + ne), "somers_d": (nc - nd) / (nc + nd + ne),
            "gamma": (nc - nd) / (nc + nd) if nc + nd > 0 else np.nan,   # NaN : tout est à égalité (taux unique)
            "tau_a": (nc - nd) / (n * (n - 1) / 2),
            "part_paires_a_egalite": ne / (nc + nd + ne)}


def courbe_cap(score, y, points=400):
    """Courbe CAP (Cumulative Accuracy Profile) : on range les lignes du score le plus haut au plus bas ;
    pour chaque part x des lignes, quelle part des remboursements (Y = 1) a-t-on déjà trouvée ?
    Accuracy Ratio (AR) = aire entre la courbe et la diagonale du hasard, divisée par la même aire pour un
    modèle parfait (qui trouverait tous les remboursements en premier). L'aire est calculée exactement,
    score distinct par score distinct (une égalité est traversée en ligne droite) ; la courbe renvoyée
    pour la figure est réduite à environ 400 points. L'AR est égal au Gini : on le vérifie à l'affichage."""
    pos_, neg_ = comptes_par_score(score, y)
    pos_, tot = pos_[::-1], (pos_ + neg_)[::-1]                  # du score le plus haut au plus bas
    x = np.r_[0, np.cumsum(tot) / tot.sum()]
    yy = np.r_[0, np.cumsum(pos_) / pos_.sum()]
    aire = float(np.sum((x[1:] - x[:-1]) * (yy[1:] + yy[:-1]) / 2))
    taux = pos_.sum() / tot.sum()
    ar = (aire - 0.5) / ((1 - taux / 2) - 0.5)                   # aire du parfait : 1 − taux / 2
    garde = np.unique(np.r_[0, np.searchsorted(x, np.linspace(0, 1, points)).clip(0, len(x) - 1), len(x) - 1])
    return x[garde], yy[garde], float(ar)


def log_loss(prevu, y):
    """Log-loss : pénalité moyenne d'une prévision, −[Y × ln(p) + (1 − Y) × ln(1 − p)].
    Plus petit = mieux. Elle punit très fort une prévision sûre d'elle et fausse (p proche de 0
    pour un prêt qui rembourse). On borne p entre 10^−6 et 1 − 10^−6 pour éviter ln(0)."""
    p = np.clip(np.asarray(prevu, dtype=float), 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def numero_de_part(x, parts):
    """Coupe des lignes en `parts` parts de même taille, rangées par valeur croissante de x, SANS jamais
    séparer deux lignes de même valeur : chaque valeur va dans la part où tombe le milieu de son groupe.
    Pourquoi : le fichier est rangé par génération ; couper des égalités « dans l'ordre du fichier »
    reviendrait à trier par génération sans le dire. Une variable à peu de valeurs a donc moins de parts
    non vides (une par valeur). Seule façon de faire des parts égales dans le script : erreur de
    calibration (ici), courbes SHAP (B5), déciles de B15."""
    _, code, nb = np.unique(np.asarray(x), return_inverse=True, return_counts=True)
    milieu = np.cumsum(nb) - nb / 2                               # rang du milieu de chaque groupe
    return np.minimum((milieu * parts / len(code)).astype(np.int64), parts - 1)[code]


def erreur_calibration(prevu, y, parts=PARTS_CALIBRATION):
    """Erreur de calibration, en points de %, exactement comme la règle de jugement (partie 0) la
    définit :
      1. on range les lignes par prévision croissante et on les coupe en PARTS_CALIBRATION parts ;
      2. les lignes qui ont la MÊME prévision restent dans la même part (numero_de_part). Sans cela,
         quand beaucoup de lignes ont la même prévision (le benchmark, un modèle en classes), c'est
         l'ordre du fichier qui déciderait de leur part ; or le fichier est rangé par génération : on
         comparerait des générations, pas des niveaux de risque ;
      3. dans chaque part, |taux prévu − taux observé| ; l'erreur est la moyenne de ces écarts,
         PONDÉRÉE par le nombre de lignes de la part (des parts de tailles différentes, ou vides,
         ne faussent donc pas la moyenne).
    0 = calibration parfaite. Un modèle qui donne la même prévision à tout le monde n'a qu'une part :
    son erreur est alors l'écart entre son niveau et le taux observé."""
    prevu = np.asarray(prevu, dtype=float)
    part = numero_de_part(prevu, parts)                           # étapes 1 et 2
    ecart = np.abs(np.bincount(part, weights=prevu, minlength=parts)
                   - np.bincount(part, weights=y, minlength=parts))
    # somme sur les parts de (n_part / N) × |prévu − observé| / n_part = somme des |écarts| / N
    return float(ecart.sum() / len(prevu) * 100)


def mesures(prevu, y):
    """Les mesures de performance utilisées dans tout le bloc 2 :
      prévision   : AUC et Gini (classer les prêts), score de Brier et log-loss (justesse de chaque
                    prévision ; plus petit = mieux) ;
      calibration : prévu / observé (le niveau général) et erreur de calibration (le niveau de chaque
                    part de risque, en points de %, voir erreur_calibration)."""
    prevu = np.asarray(prevu, dtype=float)                       # calculs en float64, quel que soit le stockage
    a = auc(prevu, y)
    return {"lignes": len(y), "taux_Y_observe": y.mean(), "taux_Y_prevu": prevu.mean(),
            "prevu_sur_observe": prevu.mean() / y.mean(),
            "auc": a, "gini": 2 * a - 1, "brier": float(((prevu - y) ** 2).mean()),
            "log_loss": log_loss(prevu, y), "erreur_calibration": erreur_calibration(prevu, y)}


def dans_bornes(rapport):
    """Le niveau prévu est-il correct ? prévu / observé dans BORNES_NIVEAU (cadre.py). La seule définition
    du « bon niveau » : ruptures (B6.d), générations (B16), segments (B17)."""
    return bool(BORNES_NIVEAU[0] <= rapport <= BORNES_NIVEAU[1])


TEXTE_NIVEAU = f"[{fr(BORNES_NIVEAU[0], 2)} ; {fr(BORNES_NIVEAU[1], 2)}]"   # les bornes, écrites à la française


# ---------------------------------------------------------------------------
# 7. L'estimation sur les combinaisons de classes
# ---------------------------------------------------------------------------
def combinaisons(codes, nb, y):
    """Les combinaisons de classes présentes dans des lignes. codes : la classe de chaque ligne, une
    liste par variable ; nb : le nombre de classes de chaque variable ; y : Y des mêmes lignes.
    Renvoie la combinaison de chaque ligne (inverse), le nombre de lignes (n) et de Y = 1 (s) de chaque
    combinaison, et la classe de chaque variable dans chaque combinaison. Sert à ajuster (ici) et aux
    régressions des coupures (B6) : un seul calcul."""
    # Le numéro unique d'une combinaison est le produit des nombres de classes : avec beaucoup de
    # variables (modèles profil du bloc 3), il peut dépasser le plus grand entier (2^63) et deux
    # combinaisons différentes auraient alors le même numéro, SANS message d'erreur. Dans ce cas, on
    # compare directement les classes ligne par ligne (même résultat, plus lent). Les modèles du bloc 2
    # restent sous la limite : leur calcul ne change pas.
    nb_possibles = 1
    for k in nb:
        nb_possibles *= int(k)                     # entier Python : pas de dépassement ici
    if nb_possibles >= 2 ** 63:
        cellules, inverse = np.unique(np.column_stack(codes).astype(np.int64), axis=0, return_inverse=True)
        inverse = inverse.ravel()
        classe_cell = [cellules[:, j].astype(np.min_scalar_type(int(k) - 1)) for j, k in enumerate(nb)]
    else:
        code = np.zeros(len(y), dtype=np.int64)
        for c, k in zip(codes, nb):                # un numéro unique par combinaison de classes
            code = code * k + c
        cellules, inverse = np.unique(code, return_inverse=True)
        classe_cell, reste = [], cellules.copy()
        for k in reversed(nb):                     # on « décode » le numéro de la combinaison
            classe_cell.insert(0, (reste % k).astype(np.min_scalar_type(int(k) - 1)))   # petit entier : mémoire
            reste = reste // k
    n = np.bincount(inverse).astype(float)
    s = np.bincount(inverse, weights=y).astype(float)
    return inverse, n, s, classe_cell


def newton(X, n, s, exacte=True):
    """Méthode de Newton pour la régression logistique sur combinaisons (X : une ligne par combinaison,
    n lignes et s Y = 1 chacune) : on corrige les coefficients jusqu'à ce qu'ils ne bougent plus.
    exacte=False : pseudo-inverse, pour un système qui peut être mal posé (une seule année, une coupure).
    Seule méthode d'estimation du script (ajuster, B6)."""
    b = np.zeros(X.shape[1])
    b[0] = np.log(s.sum() / (n.sum() - s.sum()))
    for _ in range(100):
        p = expit(X @ b)
        gradient = X.T @ (s - n * p)
        hessienne = (X * (n * p * (1 - p))[:, None]).T @ X
        pas = (np.linalg.solve(hessienne, gradient) if exacte
               else np.linalg.lstsq(hessienne, gradient, rcond=None)[0])
        b += pas
        if np.abs(pas).max() < 1e-10:
            break
    return b


# Au-delà de cette taille (en octets) de la matrice des combinaisons, le calcul se fait SANS construire
# cette matrice : X'WX est obtenu à partir des tableaux croisés des classes, paire de variables par paire
# (produit_croise), sur les combinaisons pondérées par leurs effectifs (n, s). Même modèle, même méthode de
# Newton (même départ, même règle d'arrêt), mêmes erreurs groupées : les mêmes coefficients, aux arrondis
# près. Pourquoi : avec beaucoup de variables (modèles du bloc 3), il y a des millions de combinaisons ; la
# matrice ne tiendrait pas en mémoire. Si le nombre de combinaisons POSSIBLES dépasse 2^63 (numéro de
# combinaison impossible), le même calcul se fait sur les lignes (chaque ligne : n = 1, s = Y).
# Les modèles du bloc 2 (quelques centaines de combinaisons) restent sous ce seuil : leur calcul ne change pas.
LIMITE_COMBINAISONS = 2e8


def produit_croise(F, codes, nb, poids):
    """X' diag(poids) X sur toutes les lignes, calculé à partir des classes, SANS construire X : pour
    chaque paire de variables, le tableau croisé de leurs classes (pondéré par poids).
    F : pour chaque variable, la valeur de ses colonnes dans chacune de ses classes (nb × colonnes) ;
    codes : la classe de chaque ligne, une liste par variable ; nb : le nombre de classes.
    Colonnes : la constante, puis celles de chaque variable dans l'ordre."""
    sommes = [np.bincount(c, weights=poids, minlength=k) for c, k in zip(codes, nb)]
    croises = {}                                   # un tableau croisé par paire (a < b), calculé une fois
    for a in range(len(codes)):
        for b in range(a + 1, len(codes)):
            code = codes[a].astype(np.int32) * nb[b] + codes[b]
            croises[a, b] = np.bincount(code, weights=poids, minlength=nb[a] * nb[b]).reshape(nb[a], nb[b])
    blocs = [[np.array([[poids.sum()]])] + [(sommes[i] @ F[i])[None, :] for i in range(len(codes))]]
    for i in range(len(codes)):
        ligne = [(sommes[i] @ F[i])[:, None]]
        for j in range(len(codes)):
            croise = (np.diag(sommes[i]) if j == i else croises[i, j] if i < j else croises[j, i].T)
            ligne.append(F[i].T @ croise @ F[j])
        blocs.append(ligne)
    return np.block(blocs)


def score_par_classes(beta, F, codes, taille):
    """Partie linéaire de chaque ligne (constante + effet de la classe de chaque variable), sans X."""
    eta, j = np.full(taille, beta[0]), 1
    for f, c in zip(F, codes):
        eta += (f @ beta[j:j + f.shape[1]])[c]
        j += f.shape[1]
    return eta


def newton_par_cellules(F, codes, nb, n, s, garde, exacte):
    """newton, sans construire X (LIMITE_COMBINAISONS) : codes = les classes de chaque combinaison (ou de
    chaque ligne, avec n = 1 et s = Y), une liste par variable ; n, s : lignes et Y = 1 de chacune. Même
    départ, même règle d'arrêt, même choix solve / pseudo-inverse (exacte) que newton.
    garde : les colonnes estimées (les autres restent à 0). Renvoie les coefficients de toutes les colonnes."""
    ix = np.ix_(garde, garde)
    b = np.zeros(1 + sum(f.shape[1] for f in F))
    b[0] = np.log(s.sum() / (n.sum() - s.sum()))
    for _ in range(100):
        p = expit(score_par_classes(b, F, codes, len(n)))
        r = s - n * p
        grad = np.concatenate([[r.sum()]] + [f.T @ np.bincount(c, weights=r, minlength=f.shape[0])
                                             for f, c in zip(F, codes)])[garde]
        hessienne = produit_croise(F, codes, nb, n * p * (1 - p))[ix]
        pas = (np.linalg.solve(hessienne, grad) if exacte
               else np.linalg.lstsq(hessienne, grad, rcond=None)[0])
        b[garde] += pas
        if np.abs(pas).max() < 1e-10:
            break
    return b


# ---------------------------------------------------------------------------
# 8. LA RÈGLE DE JUGEMENT, en fonctions
# ---------------------------------------------------------------------------
def lecture_effet(coef, et, sens):
    """Lecture d'un coefficient (dernière classe contre la première, ou par point pour une variable
    continue), avec son écart-type groupé par prêt :
      « attendu »          : |coef / écart-type| ≥ Z_5_POUR_CENT et du signe de sens (+1 ou −1, le sens attendu) ;
      « contraire »        : significatif, de l'autre signe ;
      « non significatif » : sinon ;
      « non estimable »    : calcul impossible (NaN) ou coefficient au-delà de ± COEF_MAX (classe
                             presque vide) ; il compte comme « non significatif » dans le verdict."""
    if not (np.isfinite(coef) and np.isfinite(et)) or abs(coef) > COEF_MAX:
        return "non estimable"
    if abs(coef / et) < Z_5_POUR_CENT:
        return "non significatif"
    return "attendu" if np.sign(coef) == sens else "contraire"


def effet_variable(modele, v, sens):
    """Le contrôle 1 pour la variable v d'un modèle estimé : sa DERNIÈRE colonne (dernière classe
    contre la première, ou la seule colonne d'une variable continue), erreurs groupées par prêt.
    La même lecture sert à la sélection (B4.a), aux verdicts (B7 à B11) et à chaque année (contrôle 3)."""
    j = [i for i, (w, _) in enumerate(modele["colonnes"]) if w == v][-1]
    coef = float(modele["beta"][j])
    et = float(np.sqrt(modele["var_groupee"][j, j]))
    return {"colonne": j, "coefficient": coef, "ecart_type": et, "z": coef / et,
            "lecture": lecture_effet(coef, et, sens)}


def tester_variable(modele, v, sens):
    """Ce qu'on affiche d'une variable dans un modèle : son effet (contrôle 1, effet_variable) et, pour
    information seulement, le test de Wald de tous ses coefficients ensemble (erreurs groupées)."""
    idx = [j for j, (w, _) in enumerate(modele["colonnes"]) if w == v]
    b = modele["beta"][idx]
    garde = np.isfinite(b)                          # sans les colonnes laissées de côté (ajuster)
    khi2 = (float(b[garde] @ np.linalg.solve(modele["var_groupee"][np.ix_(idx, idx)][np.ix_(garde, garde)], b[garde]))
            if garde.any() else np.nan)
    idx = [j for j, g in zip(idx, garde) if g]
    e = effet_variable(modele, v, sens)
    return {"wald_khi2": khi2, "ddl": len(idx), "p_wald": float(stats.chi2.sf(khi2, len(idx))) if idx else np.nan,
            "coef_derniere_classe": e["coefficient"], "z_derniere_classe": e["z"], "effet": e["lecture"]}


# --- Contrôle 2 : la prévision et la calibration -----------------------------------------------

def gains(avant, apres):
    """Ce que gagne le modèle « après » sur le modèle « avant ». Toujours écrit pour que POSITIF =
    MIEUX : l'AUC doit monter ; le Brier, la log-loss et l'erreur de calibration doivent baisser."""
    return {"gain_auc": apres["auc"] - avant["auc"],
            "gain_brier": avant["brier"] - apres["brier"],
            "gain_log_loss": avant["log_loss"] - apres["log_loss"],
            "gain_calibration": avant["erreur_calibration"] - apres["erreur_calibration"]}


def prevision_amelioree(g):
    """Prévision améliorée : l'AUC monte d'au moins GAIN_AUC_MIN, ET le Brier baisse, ET la log-loss
    baisse. La même partout : sélection (test), contrôle 2 (hors temps), contrôle 3 (chaque année)."""
    return g["gain_auc"] >= GAIN_AUC_MIN and g["gain_brier"] > 0 and g["gain_log_loss"] > 0


def prevision_et_calibration(g):
    """Contrôle 2 : (prévision améliorée, calibration améliorée). Utile = les deux. Sur le hors temps
    pour les verdicts ; la même fonction décrit aussi chaque coupure (B6) et la contrainte (B5.e)."""
    return prevision_amelioree(g), g["gain_calibration"] > 0


# --- Contrôle 1, deux modèles : l'effet, sur le test ------------------------------------------

def effet_deux_modeles(g_test):
    """Contrôle 1 pour deux modèles, sur le test (autres prêts, mêmes dates que l'apprentissage) :
    « attendu » si la prévision est améliorée ; « contraire » si l'AUC, le Brier et la log-loss sont
    TOUS les trois moins bons ; « non significatif » sinon."""
    if prevision_amelioree(g_test):
        return "attendu"
    if g_test["gain_auc"] < 0 and g_test["gain_brier"] < 0 and g_test["gain_log_loss"] < 0:
        return "contraire"
    return "non significatif"


# --- Le verdict -----------------------------------------------------------------------------------
ORDRE_VERDICTS = ["confirmée", "fragile", "instable", "non démontrée", "rejetée"]   # du meilleur au pire


def verdict_hypothese(effet, prevision_ok, calibration_ok, stable, lieu_effet, periode_ht):
    """Le verdict de la règle de jugement, le même pour toutes les hypothèses. Renvoie (verdict, raison).
      « rejetée » si l'effet est contraire ; « non démontrée » s'il n'est pas « attendu » ;
      sinon « confirmée » (utile ET stable), « fragile » (l'un des deux), « instable » (aucun).
    lieu_effet : où l'effet a été lu (l'apprentissage pour une variable, le test pour deux modèles) ;
    periode_ht : les années du hors temps, pour le texte de la raison (« 2022-2025 »)."""
    if effet == "contraire":
        return "rejetée", f"effet de sens contraire sur {lieu_effet}"
    if effet != "attendu":
        return "non démontrée", f"effet {effet} sur {lieu_effet}"
    utile = prevision_ok and calibration_ok
    verdict = "confirmée" if utile and stable else ("fragile" if utile or stable else "instable")
    raison = ", ".join([f"effet attendu sur {lieu_effet}",
                        ("améliore" if prevision_ok else "n'améliore pas") + f" la prévision {periode_ht}",
                        ("améliore" if calibration_ok else "n'améliore pas") + f" la calibration {periode_ht}",
                        ("stable" if stable else "instable") + " dans le temps"])
    return verdict, raison


# ---------------------------------------------------------------------------
# 9. Le backtesting (texte : 03_bloc2_taux.py, B18)
# ---------------------------------------------------------------------------
Z_BT = {niv: float(stats.norm.ppf(0.5 + niv / 2)) for niv in NIVEAUX_BACKTESTING}
NIV_BAS, NIV_HAUT = NIVEAUX_BACKTESTING
NOM_NIV = {niv: str(round(niv * 100)) for niv in NIVEAUX_BACKTESTING}   # pour les noms de colonnes


def facteur_de_groupement(prevu, y, annee, pret):
    """Facteur de groupement (texte : 03_bloc2_taux.py, B18), mesuré sur des lignes (le test) : variance des
    résidus additionnés prêt par prêt, après retrait du résidu moyen de chaque année (une erreur de niveau,
    que le backtesting doit justement détecter), divisée par la variance binomiale.
    prevu, y, annee, pret : la prévision, Y, l'année et le prêt de chaque ligne."""
    p = np.asarray(prevu, dtype=float)
    residu = y - p
    _, code_an = np.unique(annee, return_inverse=True)
    moyenne_an = np.bincount(code_an, weights=residu) / np.bincount(code_an)
    residu = residu - moyenne_an[code_an]                       # sans l'erreur de niveau de l'année
    residu_pret = np.bincount(pret, weights=residu)
    return float((residu_pret ** 2).sum() / (p * (1 - p)).sum())


def backtest(prevu, y, facteur):
    """Nombre observé, nombre prévu, intervalles d'acceptation (en taux) et feu, pour un groupe de lignes."""
    n = len(y)
    attendu, observe = float(prevu.sum()), float(y.sum())
    sigma_naif = float(np.sqrt((prevu * (1 - prevu)).sum()))
    sigma = sigma_naif * np.sqrt(facteur)
    z = (observe - attendu) / sigma
    feu = "vert" if abs(z) <= Z_BT[NIV_BAS] else ("orange" if abs(z) <= Z_BT[NIV_HAUT] else "rouge")
    ligne = {"lignes": n, "taux_observe": observe / n, "taux_prevu": attendu / n,
             "prevu_sur_observe": attendu / observe if observe > 0 else np.nan}
    for niv in NIVEAUX_BACKTESTING:
        ligne[f"bas_{NOM_NIV[niv]}"] = (attendu - Z_BT[niv] * sigma) / n
        ligne[f"haut_{NOM_NIV[niv]}"] = (attendu + Z_BT[niv] * sigma) / n
    ligne.update({f"bas_{NOM_NIV[NIV_BAS]}_naif": (attendu - Z_BT[NIV_BAS] * sigma_naif) / n,
                  f"haut_{NOM_NIV[NIV_BAS]}_naif": (attendu + Z_BT[NIV_BAS] * sigma_naif) / n,
                  "z": z, "feu": feu})
    return ligne


# ---------------------------------------------------------------------------
# 10. Les chocs de taux de la sensibilité (texte : 03_bloc2_taux.py, B19)
# ---------------------------------------------------------------------------
CHOCS_TAUX = (-1.0, -0.5, 0.0, 0.5, 1.0)                        # variation du PMMS, en points
assert 0.0 in CHOCS_TAUX, "le scénario central (choc nul) sert de référence"



# ---------------------------------------------------------------------------
# 11. Les échantillons et les textes des périodes (texte : 03_bloc2_taux.py, 0.b et B2)
# ---------------------------------------------------------------------------
# apprentissage : PART_APPRENTISSAGE des prêts, tirés au hasard dans chaque génération, dates d avant
#                 DEBUT_MISE_DE_COTE ; test : les autres prêts, mêmes dates ; mise de côté : les HORIZON
#                 mois avant le hors temps (non utilisée) ; hors temps : tous les prêts, dates d à partir
#                 de DEBUT_HORS_TEMPS. On tire des PRÊTS : toutes les lignes d'un prêt vont du même côté.
# Les blocs 2 et 3 appellent la même fonction avec la même graine : ils ont EXACTEMENT les mêmes
# échantillons.
PART_APPRENTISSAGE = 0.70
NOMS_CODES_ECHANTILLON = {0: "apprentissage", 1: "test", 2: "mise de côté", 3: "hors temps"}


def creer_echantillons(generation, pos, mois):
    """Le tirage des échantillons. generation : la génération de chaque PRÊT (dans l'ordre des
    positions) ; pos, mois : le prêt et la date d de chaque LIGNE.
    Renvoie (pret_apprentissage par prêt, echantillon par ligne, rng). echantillon : 0 apprentissage,
    1 test, 2 mise de côté, 3 hors temps. rng est le générateur APRÈS le tirage : les tirages suivants
    d'un script (lignes tirées pour les tests, B1.b, C2) sont donc les mêmes d'un bloc à l'autre."""
    rng = np.random.default_rng(GRAINE)            # graine fixe : le tirage est le même à chaque exécution
    alea = pd.Series(rng.random(len(generation)))  # un nombre au hasard par prêt
    # Rang de ce nombre DANS la génération du prêt (entre 0 et 1) : les 70 % plus petits vont à
    # l'apprentissage. Chaque génération est ainsi coupée à 70 / 30 (tirage stratifié).
    rang = alea.groupby(np.asarray(generation)).rank(pct=True).to_numpy()
    pret_apprentissage = rang <= PART_APPRENTISSAGE
    periode_ligne = code_periode(mois)             # 0 apprentissage, 1 mise de côté, 2 hors temps
    echantillon = np.where(periode_ligne == 2, 3,
                           np.where(periode_ligne == 1, 2,
                                    np.where(pret_apprentissage[pos], 0, 1))).astype(np.int8)
    return pret_apprentissage, echantillon, rng


def textes_periodes(mois):
    """Les années et les textes des périodes, tirés des données et de cadre.py (rien d'écrit à la main :
    à la finale, les titres suivent les nouvelles dates). Renvoie (ANNEE_DEBUT, ANNEE_FIN, ANNEE_MISE,
    ANNEE_HT, APP_TEXTE, MISE_TEXTE, HT_TEXTE), par exemple (2010, 2025, 2021, 2022, « 2010-2020 »,
    « 2021 », « 2022-2025 »). Les parties « année par année » supposent une mise de côté d'une année."""
    assert DEBUT_MISE_DE_COTE % 100 == 1 and HORIZON == 12, "la mise de côté doit être une année civile"
    annee_debut = int(vers_aaaamm(mois.min())) // 100
    annee_fin = int(vers_aaaamm(mois.max())) // 100
    annee_mise = DEBUT_MISE_DE_COTE // 100
    annee_ht = DEBUT_HORS_TEMPS // 100
    return (annee_debut, annee_fin, annee_mise, annee_ht,
            f"{annee_debut}-{annee_mise - 1}", str(annee_mise), f"{annee_ht}-{annee_fin}")


# ---------------------------------------------------------------------------
# 12. Les variables de taux communes (texte : 03_bloc2_taux.py, 0.c)
# ---------------------------------------------------------------------------
# Taux de marché = PMMS mensuel (moyenne des semaines du mois), 15 ans pour les prêts de 180 mois ou
# moins, 30 ans sinon (duree_pmms, 01). Toutes ces variables sont connues à la date d.

def courbe_pmms():
    """Le PMMS mensuel (01_donnees.py, étape 4.b). Renvoie (pmms, BASE, PMMS) : pmms, le tableau lu
    (index = mois AAAAMM) ; BASE, le numéro du premier mois ; PMMS[30][numéro − BASE] et
    PMMS[15][numéro − BASE], le taux du mois."""
    pmms = lire_pmms()
    num_pmms = np.asarray(vers_numero(pmms.index.to_numpy()), dtype=np.int64)
    base = num_pmms.min()
    courbes = {}
    for duree in (30, 15):
        serie = np.full(num_pmms.max() - base + 1, np.nan)
        serie[num_pmms - base] = pmms[f"pmms{duree}"].to_numpy(dtype=float)
        courbes[duree] = serie
    return pmms, base, courbes


def pmms_du_mois(numero, quinze_ans, base, courbes):
    """PMMS du mois de numéro `numero` (un par ligne), 15 ou 30 ans selon le prêt (quinze_ans)."""
    i = numero - base
    return np.where(quinze_ans, courbes[15][i], courbes[30][i])


def ecart_retarde(taux_contrat_ligne, mois, k, quinze_ans, base, courbes):
    """Écart d'il y a k mois : taux du contrat − PMMS du mois d − k, pour chaque ligne (k = 0 : l'écart du
    mois). C'est la SEULE définition de l'écart, dans les deux blocs."""
    return taux_contrat_ligne - pmms_du_mois(mois - k, quinze_ans, base, courbes)


def ecart_a_l_origine(taux_contrat, duree_pmms, premier_paiement, base, courbes):
    """Écart à l'origine de chaque PRÊT : taux du contrat − PMMS du mois d'origination (mois_origination
    de cadre.py : premier paiement − 2 mois). Renvoie (écart à l'origine, PMMS à l'origine)."""
    mois_origine = np.asarray(mois_origination(premier_paiement), dtype=np.int64)
    pmms_origine = np.where(np.asarray(duree_pmms) == 15,
                            courbes[15][mois_origine - base], courbes[30][mois_origine - base])
    return taux_contrat - pmms_origine, pmms_origine


def cumul_avant(valeur, nouveau_pret):
    """Pour chaque ligne : la somme de `valeur` sur les lignes AVANT elle du même prêt (sans elle).
    Les lignes d'un prêt se suivent, mois après mois ; nouveau_pret vaut True sur la première."""
    cumul = np.cumsum(valeur)                                         # cumul sur toute la table
    premiere_ligne = np.flatnonzero(nouveau_pret)                     # première ligne de chaque prêt
    debut_ligne = np.repeat(premiere_ligne, np.diff(np.r_[premiere_ligne, len(valeur)]))   # idem, par ligne
    # cumul jusqu'à la ligne − la ligne elle-même − ce qui a été cumulé avant le premier mois du prêt
    return cumul - valeur - (cumul[debut_ligne] - valeur[debut_ligne])


def occasions_passees(ecart, nouveau_pret):
    """H7 : nombre de mois AVANT d (depuis le premier paiement) où l'écart dépassait SEUIL_OCCASION."""
    favorable = (ecart > SEUIL_OCCASION).astype(np.int32)
    return cumul_avant(favorable, nouveau_pret)


# ---------------------------------------------------------------------------
# 13. La préparation d'une variable (texte : 03_bloc2_taux.py, B1)
# ---------------------------------------------------------------------------
# Les mêmes étapes pour toutes les variables des blocs 2 et 3 : univarié (sur les lignes d'apprentissage),
# lien avec Y (sur des lignes tirées au hasard : avec des millions de lignes, tout test est
# « significatif », on lit surtout la FORCE du lien, le V de Cramér), classes (decouper), WoE / IV.
#   WoE d'une classe = ln(part des Y = 1 de la classe / part des Y = 0 de la classe) : positif, la
#                      classe rembourse plus que la moyenne ;
#   IV               = somme sur les classes de (part des Y = 1 − part des Y = 0) × WoE : la force du lien
#                      entre les classes et Y. Lecture avec la grille courante BORNES_IV (pour information :
#                      aucun verdict n'en dépend ; elle départage seulement deux variables trop liées, C5).
BORNES_IV = [-1, 0.02, 0.10, 0.30, np.inf]
FORCES_IV = ["inutile", "faible", "moyen", "fort"]


def univarie(x):
    """Chaque variable seule : manquants, minimum, quantiles, moyenne, maximum."""
    q = np.nanquantile(x, [0.01, 0.25, 0.5, 0.75, 0.99])
    return {"manquants": np.isnan(x).mean(), "min": np.nanmin(x), "p1": q[0], "p25": q[1], "mediane": q[2],
            "moyenne": np.nanmean(x), "p75": q[3], "p99": q[4], "max": np.nanmax(x)}


def lien_avec_y(x, y_t):
    """Lien d'une variable avec Y, sur des lignes tirées : Kruskal-Wallis (les valeurs diffèrent-elles
    entre Y = 1 et Y = 0 ?), Khi-2 et V de Cramér sur 10 groupes égaux (déciles ; une classe par
    valeur si la variable a 30 valeurs ou moins)."""
    ok = ~np.isnan(x)
    kw = stats.kruskal(x[ok & (y_t == 1)], x[ok & (y_t == 0)])
    if pd.Series(x[ok]).nunique() <= 30:
        groupes = pd.Series(x).astype(str)
    else:
        groupes = pd.qcut(pd.Series(x), 10, duplicates="drop").astype(str)
    khi2, p_khi2, ddl, _ = stats.chi2_contingency(pd.crosstab(groupes, y_t), correction=False)
    return {"moyenne_si_Y1": x[ok & (y_t == 1)].mean(), "moyenne_si_Y0": x[ok & (y_t == 0)].mean(),
            "kruskal_wallis_H": kw.statistic, "p_kruskal": kw.pvalue,
            "khi2": khi2, "ddl": ddl, "p_khi2": p_khi2, "v_cramer": v_de_cramer(groupes, y_t)}


def woe_iv(n, s):
    """WoE de chaque classe et IV de la variable, à partir des effectifs (n lignes et s lignes Y = 1 par
    classe). Une classe sans Y = 1 ou sans Y = 0 a un WoE infini : on borne les parts à 10^−6."""
    n, s = np.asarray(n, dtype=float), np.asarray(s, dtype=float)
    part_1 = np.clip(s / s.sum(), 1e-6, None)
    part_0 = np.clip((n - s) / (n - s).sum(), 1e-6, None)
    woe = np.log(part_1 / part_0)
    return woe, float(((part_1 - part_0) * woe).sum())


def force_iv(iv):
    """La force du lien selon la grille BORNES_IV."""
    return str(pd.cut([iv], BORNES_IV, labels=FORCES_IV)[0])



# ---------------------------------------------------------------------------
# 14. La régression sur classes et le jugement d'une variable (texte : 03_bloc2_taux.py, B4)
# ---------------------------------------------------------------------------
# Le modèle : log(p / (1 − p)) = constante + un coefficient par classe de chaque variable (la première
# classe sert de référence). Estimé sur les COMBINAISONS de classes (combinaisons, newton) : exactement
# la même régression que sur les millions de lignes, en une fraction de seconde. Erreurs groupées par prêt.
# Une variable CONTINUE (dans valeurs) a une seule colonne, sa valeur ; elle est rangée dans codes avec un
# code par valeur distincte, et valeurs[v][code] redonne la valeur.

class Regressions:
    """La régression sur classes et la règle de jugement d'une variable, pour les données d'un bloc.
      Y, pos, echantillon, annee_ligne : une valeur par ligne (echantillon : 0 apprentissage, 1 test,
        3 hors temps) ;
      codes, nb_classes, valeurs : la classe de chaque ligne, le nombre de classes et, pour une variable
        continue, ses valeurs. Ce sont les dictionnaires du script, pas des copies : une variable que le
        script y ajoute plus tard est vue ici ;
      sens, noms : les sens attendus et les noms lisibles du script (mêmes remarques) ;
      app_texte, periode_ht : « 2010-2020 », « 2022-2025 » (textes des verdicts).
    Le modèle de base est fixé une fois avec fixer_base."""

    def __init__(self, Y, pos, echantillon, annee_ligne, codes, nb_classes, valeurs, sens, noms,
                 app_texte, periode_ht):
        self.Y, self.pos, self.echantillon, self.annee_ligne = Y, pos, echantillon, annee_ligne
        self.codes, self.nb_classes, self.valeurs = codes, nb_classes, valeurs
        self.sens, self.noms = sens, noms
        self.app = echantillon == 0
        self.y_app = Y[self.app]
        # Les prêts de l'apprentissage, numérotés 0, 1, 2… (pour grouper les erreurs par prêt).
        _, self.pret_app = np.unique(pos[self.app], return_inverse=True)
        self.nb_prets_app = int(self.pret_app.max()) + 1
        self.y_test = Y[echantillon == 1]
        self.y_ht = Y[echantillon == 3]
        self.lieu_variable = f"l'apprentissage ({app_texte})"
        self.periode_ht = periode_ht
        self.base, self.modele_base, self.notes_base = None, None, None

    def colonnes(self, variables):
        """Noms des paramètres : la constante, puis une colonne par classe (sauf la première) ; une seule
        colonne (classe None) pour une variable continue."""
        cols = [("constante", 0)]
        for v in variables:
            cols += [(v, None)] if v in self.valeurs else [(v, k) for k in range(1, self.nb_classes[v])]
        return cols

    def valeur_colonne(self, v, k, codes):
        """Valeur de la colonne (v, k) pour des lignes ou des combinaisons de codes : 0 / 1 pour une classe,
        la valeur de la variable pour une variable continue."""
        return self.valeurs[v][codes] if k is None else (codes == k).astype(float)

    def ajuster(self, variables, masque=None):
        """Estime la régression logistique. Renvoie un dictionnaire avec les coefficients, la
        log-vraisemblance et la matrice des erreurs groupées par prêt.
        masque : les lignes d'estimation ; par défaut l'apprentissage (tous les modèles qui PRÉVOIENT).
        Une colonne qui n'apporte rien de nouveau (classe absente une année donnée ; variable ajoutée qui
        coïncide exactement avec des classes déjà là) ne peut pas être estimée : on la laisse de côté et
        son coefficient vaut NaN (elle ne change alors aucune prévision). La même règle pour tous les modèles."""
        apprentissage = masque is None
        if apprentissage:
            masque, y_m, pret_m, g = self.app, self.y_app, self.pret_app, self.nb_prets_app
        else:
            y_m = self.Y[masque]
            _, pret_m = np.unique(self.pos[masque], return_inverse=True)
            g = int(pret_m.max()) + 1
        cols = self.colonnes(variables)
        codes_m = {v: self.codes[v][masque] for v in variables}
        # Trop de combinaisons présentes (matrice trop grosse, LIMITE_COMBINAISONS) : calcul sans matrice sur
        # les combinaisons ; trop de combinaisons possibles (numéro trop grand) : le même, sur les lignes.
        nb_possibles = 1
        for v in variables:
            nb_possibles *= int(self.nb_classes[v])
        if nb_possibles >= 2 ** 63:
            return self._ajuster_sans_matrice(variables, cols, codes_m, y_m, pret_m, g, apprentissage, None)
        # 1. Les combinaisons de classes présentes dans les lignes, avec leurs effectifs.
        inverse, n, s, cc = combinaisons([codes_m[v] for v in variables],
                                         [self.nb_classes[v] for v in variables], y_m)
        if len(n) * len(cols) * 8 > LIMITE_COMBINAISONS:
            return self._ajuster_sans_matrice(variables, cols, codes_m, y_m, pret_m, g, apprentissage,
                                              (inverse, n, s, cc))
        classe_cell = dict(zip(variables, cc))
        X = np.column_stack([np.ones(len(n))] +
                            [self.valeur_colonne(v, k, classe_cell[v]) for v, k in cols[1:]])
        # On ne garde que les colonnes qui apportent quelque chose de nouveau (calcul sur les
        # combinaisons : quelques centaines de lignes, rapide).
        garde = [0]
        for j in range(1, len(cols)):
            if np.linalg.matrix_rank(X[:, garde + [j]]) > len(garde):
                garde.append(j)
        Xg = X[:, garde]
        # 2. Méthode de Newton.
        b = newton(Xg, n, s, exacte=apprentissage)                   # exacte : le système est bien posé
        p = expit(Xg @ b)
        hessienne = (Xg * (n * p * (1 - p))[:, None]).T @ Xg        # recalculée aux coefficients finaux
        log_vrais = float((s * np.log(p) + (n - s) * np.log(1 - p)).sum())
        inv_h = np.linalg.inv(hessienne) if apprentissage else np.linalg.pinv(hessienne)
        # 3. Erreurs groupées par prêt (« sandwich ») : on additionne, prêt par prêt, les résidus
        #    (Y − probabilité prévue) de ses lignes, pour chaque paramètre.
        residu = y_m - p[inverse]
        scores = np.empty((g, len(garde)))
        for i, j in enumerate(garde):
            v, k = cols[j]
            poids = residu if j == 0 else residu * self.valeur_colonne(v, k, codes_m[v])
            scores[:, i] = np.bincount(pret_m, weights=poids, minlength=g)
        var_g = inv_h @ (scores.T @ scores) @ inv_h * g / (g - 1)
        # Retour au format complet : une case par colonne, NaN pour une colonne laissée de côté.
        beta = np.full(len(cols), np.nan)
        beta[garde] = b
        var_modele = np.full((len(cols), len(cols)), np.nan)
        var_groupee = np.full((len(cols), len(cols)), np.nan)
        var_modele[np.ix_(garde, garde)] = inv_h
        var_groupee[np.ix_(garde, garde)] = var_g
        return {"variables": list(variables), "colonnes": cols, "beta": beta, "log_vrais": log_vrais,
                "var_modele": var_modele, "var_groupee": var_groupee, "cellules": len(n)}

    def _par_classe(self, v):
        """La valeur de chaque colonne de v pour chaque classe de v (nb_classes × colonnes de v) :
        0 / 1 pour une variable en classes (la classe 0 n'a pas de colonne), la valeur pour une continue."""
        if v in self.valeurs:
            return np.asarray(self.valeurs[v], dtype=float).reshape(-1, 1)
        return np.eye(self.nb_classes[v])[:, 1:]

    def _ajuster_sans_matrice(self, variables, cols, codes_m, y_m, pret_m, g, exacte, cellules):
        """ajuster, sans construire la matrice des combinaisons (LIMITE_COMBINAISONS) : la même régression,
        la même règle pour les colonnes qui n'apportent rien (rang, ici sur X'WX, qui a le même rang que X),
        la même méthode de Newton (newton_par_cellules), les mêmes erreurs groupées par prêt.
        cellules : (inverse, n, s, classes) de combinaisons ; None : calcul sur les lignes (n = 1, s = Y)."""
        F = [self._par_classe(v) for v in variables]
        nb = [self.nb_classes[v] for v in variables]
        if cellules is None:
            inverse, codes_c = None, [codes_m[v] for v in variables]
            n, s = np.ones(len(y_m)), y_m.astype(float)
        else:
            inverse, n, s, codes_c = cellules
        # Les colonnes qui apportent quelque chose de nouveau (même règle que sur les combinaisons).
        gram = produit_croise(F, codes_c, nb, n)
        garde = [0]
        for j in range(1, len(cols)):
            if np.linalg.matrix_rank(gram[np.ix_(garde + [j], garde + [j])]) > len(garde):
                garde.append(j)
        ix = np.ix_(garde, garde)
        b = newton_par_cellules(F, codes_c, nb, n, s, garde, exacte)   # règles de newton
        p = expit(score_par_classes(b, F, codes_c, len(n)))
        hessienne = produit_croise(F, codes_c, nb, n * p * (1 - p))[ix]   # aux coefficients finaux
        log_vrais = float((s * np.log(p) + (n - s) * np.log(1 - p)).sum())
        inv_h = np.linalg.inv(hessienne) if exacte else np.linalg.pinv(hessienne)
        if inverse is not None:
            p = p[inverse]                                 # la probabilité de chaque ligne
        residu = y_m - p
        scores = np.empty((g, len(garde)))
        for i, j in enumerate(garde):
            v, k = cols[j]
            poids = residu if j == 0 else residu * self.valeur_colonne(v, k, codes_m[v])
            scores[:, i] = np.bincount(pret_m, weights=poids, minlength=g)
        var_g = inv_h @ (scores.T @ scores) @ inv_h * g / (g - 1)
        beta = np.full(len(cols), np.nan)
        beta[garde] = b[garde]
        var_modele = np.full((len(cols), len(cols)), np.nan)
        var_groupee = np.full((len(cols), len(cols)), np.nan)
        var_modele[ix] = inv_h
        var_groupee[ix] = var_g
        return {"variables": list(variables), "colonnes": cols, "beta": beta, "log_vrais": log_vrais,
                "var_modele": var_modele, "var_groupee": var_groupee, "cellules": len(n),
                "calcul": "sans matrice (tableaux croisés)"}

    def predire_lineaire(self, beta, variables, masque, codes=None):
        """Partie linéaire du modèle (le « score » avant passage en probabilité) pour les lignes du masque.
        codes : pour remplacer les classes d'une variable (dictionnaire variable -> classe de chaque ligne
        du masque), par exemple l'écart après un choc de taux ; sinon, les classes de codes."""
        codes = codes or {}
        beta = np.nan_to_num(beta)                      # colonne laissée de côté (ajuster) : elle ne joue pas
        eta = np.full(int(masque.sum()), beta[0])
        j = 1
        for v in variables:
            c = codes[v] if v in codes else self.codes[v][masque]
            if v in self.valeurs:
                eta += beta[j] * self.valeurs[v][c]
                j += 1
            else:
                coef_classes = np.r_[0.0, beta[j:j + self.nb_classes[v] - 1]]   # 0 pour la classe de référence
                eta += coef_classes[c]
                j += self.nb_classes[v] - 1
        return eta

    def prevoir(self, modele, masque, codes=None):
        """Probabilité prévue par une régression pour les lignes du masque, stockée en float32 comme toutes
        les prévisions : une régression a donc exactement les mêmes mesures, qu'elles soient calculées ici
        (notes_modele) ou à partir des prévisions stockées."""
        return expit(self.predire_lineaire(modele["beta"], modele["variables"], masque, codes)).astype(np.float32)

    def notes_modele(self, modele, k, y):
        """Toutes les mesures de performance (mesures) du modèle sur l'échantillon k (1 = test, 3 = hors temps)."""
        return mesures(self.prevoir(modele, self.echantillon == k), y)

    def auc_modele(self, modele, k, y):
        """AUC du modèle sur l'échantillon k (1 = test, 3 = hors temps)."""
        return self.notes_modele(modele, k, y)["auc"]

    def fixer_base(self, variables):
        """Le modèle de base, point de comparaison de toutes les hypothèses : estimé une seule fois, avec ses
        mesures sur le test et le hors temps. Renvoie (modèle, mesures {1: test, 3: hors temps})."""
        self.base = list(variables)
        self.modele_base = self.ajuster(self.base)
        self.notes_base = {k: self.notes_modele(self.modele_base, k, y) for k, y in ((1, self.y_test), (3, self.y_ht))}
        return self.modele_base, self.notes_base

    def modeles_compares(self, ajout, base=None):
        """Les deux régressions que compare une hypothèse dont les variables sont `ajout` : (avec, sans).
          avec : le modèle de base + ajout (si ajout est déjà dans le modèle de base : le modèle de base) ;
          sans : le même modèle sans ajout.
        base : le point de départ (par défaut le modèle de base ; une autre base pour une interaction)."""
        base = self.base if base is None else base
        avec = base + [w for w in ajout if w not in base]
        return avec, [w for w in avec if w not in ajout]

    def lire_effet(self, variables_h, v, code_h):
        """L'effet de la variable v dans la régression sur variables_h :
          sur l'apprentissage : le modèle qui prévoit (estimé sur toutes les lignes d'apprentissage) ;
          année par année     : le même modèle, réestimé sur les lignes de chaque année (années de
                                l'apprentissage, puis du hors temps), lu avec la même fonction
                                (lecture_effet). Les années du hors temps donnent le contrôle 3.
        Les estimations année par année servent seulement à JUGER LA STABILITÉ et à décrire : aucune
        n'est utilisée pour prévoir."""
        m = self.ajuster(variables_h)
        e = effet_variable(m, v, self.sens[v])
        j = e["colonne"]
        lectures, annees = {"apprentissage": [], "hors temps": []}, []
        for k, nom_ech in [(0, "apprentissage"), (3, "hors temps")]:
            for a in np.unique(self.annee_ligne[self.echantillon == k]):
                m_a = self.ajuster(variables_h, (self.echantillon == k) & (self.annee_ligne == a))
                v_a = float(m_a["var_groupee"][j, j])     # peut être < 0 si l'année est mal posée (pseudo-inverse)
                b_a, e_a = float(m_a["beta"][j]), (float(np.sqrt(v_a)) if v_a >= 0 else np.nan)
                lect = lecture_effet(b_a, e_a, self.sens[v])
                if lect == "non estimable":
                    b_a, e_a = np.nan, np.nan
                lectures[nom_ech].append(lect)
                annees.append({"hypothese": code_h, "variable": self.noms[v], "echantillon": nom_ech,
                               "annee": int(a), "coefficient": b_a, "ecart_type_groupe": e_a,
                               "odds_ratio": np.exp(b_a), "or_bas_95": np.exp(b_a - Z_5_POUR_CENT * e_a),
                               "or_haut_95": np.exp(b_a + Z_5_POUR_CENT * e_a), "lecture": lect})
        return {"modele": m, "colonne": j, "coefficient": e["coefficient"], "ecart_type": e["ecart_type"],
                "lecture_apprentissage": e["lecture"],
                "nb_app": sum(l == "attendu" for l in lectures["apprentissage"]), "n_app": len(lectures["apprentissage"]),
                "nb_ht": sum(l == "attendu" for l in lectures["hors temps"]), "n_ht": len(lectures["hors temps"]),
                "annees": annees}

    def juger_variable(self, code_h, enonce, source, v, ajout=None, base=None):
        """La règle de jugement entière pour une hypothèse portée par la variable v.
          Le modèle jugé : le modèle de base + les variables ajoutées (ajout, par défaut [v]). Le modèle de
          comparaison : le même SANS ces variables. Si v est déjà dans le modèle de base, le modèle jugé est
          le modèle de base, et la comparaison est le modèle de base sans v : la même règle, sans cas à part.
          base : un autre point de départ que le modèle de base, quand l'hypothèse est une INTERACTION :
          ses effets simples sont alors dans les deux modèles comparés, et seule l'interaction est jugée.
          contrôle 1 : effet de v dans le modèle jugé, sur l'apprentissage (lire_effet) ;
          contrôle 2 : le modèle jugé améliore la prévision ET la calibration du hors temps ;
          contrôle 3 : l'effet est « attendu » au moins ANNEES_STABLES_MIN années du hors temps.
        Renvoie la ligne du tableau des verdicts et les lignes « année par année »."""
        variables_h, sans = self.modeles_compares([v] if ajout is None else ajout, base)
        eff = self.lire_effet(variables_h, v, code_h)
        m, coef, et = eff["modele"], eff["coefficient"], eff["ecart_type"]
        t = tester_variable(m, v, self.sens[v])
        m_sans = self.modele_base if sans == self.base else self.ajuster(sans)
        notes_sans = self.notes_base if sans == self.base else {k: self.notes_modele(m_sans, k, y)
                                                                 for k, y in ((1, self.y_test), (3, self.y_ht))}
        notes_avec = {k: self.notes_modele(m, k, y) for k, y in ((1, self.y_test), (3, self.y_ht))}
        g_t, g_h = gains(notes_sans[1], notes_avec[1]), gains(notes_sans[3], notes_avec[3])
        prevision_ok, calibration_ok = prevision_et_calibration(g_h)
        verdict, raison = verdict_hypothese(eff["lecture_apprentissage"], prevision_ok, calibration_ok,
                                            eff["nb_ht"] >= ANNEES_STABLES_MIN, self.lieu_variable, self.periode_ht)
        ligne = {"hypothese": code_h, "enonce": enonce, "source": source, "variable": self.noms[v],
                 "compare_a": " + ".join(self.noms[w] for w in sans),
                 "coefficient": coef, "ecart_type_groupe": et, "odds_ratio": np.exp(coef),
                 "or_bas_95": np.exp(coef - Z_5_POUR_CENT * et), "or_haut_95": np.exp(coef + Z_5_POUR_CENT * et),
                 "z": coef / et, "wald_khi2": t["wald_khi2"], "p_wald": t["p_wald"],
                 "sens_attendu": "> 1" if self.sens[v] > 0 else "< 1",
                 "effet_apprentissage": eff["lecture_apprentissage"],
                 "annees_sens_attendu_apprentissage": f"{eff['nb_app']} / {eff['n_app']}",
                 "annees_sens_attendu_hors_temps": f"{eff['nb_ht']} / {eff['n_ht']}",
                 **{c + "_test": val for c, val in g_t.items()},
                 **{c + "_hors_temps": val for c, val in g_h.items()},
                 **{f"{c}_hors_temps_sans": notes_sans[3][c] for c in ("auc", "brier", "log_loss", "erreur_calibration")},
                 **{f"{c}_hors_temps_avec": notes_avec[3][c] for c in ("auc", "brier", "log_loss", "erreur_calibration")},
                 "prevu_sur_observe_hors_temps_sans": notes_sans[3]["prevu_sur_observe"],
                 "prevu_sur_observe_hors_temps_avec": notes_avec[3]["prevu_sur_observe"],
                 "verdict": verdict, "raison": raison}
        return ligne, eff["annees"]


# ---------------------------------------------------------------------------
# 15. LightGBM : réglages et validation croisée (texte : 03_bloc2_taux.py, B5 ; 04_bloc3_credit.py, C7)
# ---------------------------------------------------------------------------
# Paramètres de calcul (pas des seuils de jugement), les MÊMES pour tous les LightGBM des deux blocs.
PARAMS_FIXES = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.1,
                "bagging_fraction": 0.8, "bagging_freq": 1, "seed": GRAINE, "verbose": -1, "num_threads": 0}
GRILLE_REGLAGES = [{"num_leaves": f, "min_data_in_leaf": m} for f in (15, 63) for m in (500, 5000)]
PART_PRETS_CV = 0.20       # part des prêts d'apprentissage utilisés pour la validation croisée (vitesse)
NB_PARTS_CV = 5            # nombre de parts de la validation croisée
ARBRES_MAX = 1000          # nombre d'arbres au plus, en validation croisée
ARRET_PRECOCE = 50         # arrêt si la log-loss de la part laissée de côté ne baisse plus pendant 50 arbres
TAILLE_SHAP = 300_000      # lignes du test tirées pour SHAP (le calcul est lent sur des millions de lignes)
NB_TRANCHES_SHAP = 40      # tranches de même effectif pour les courbes SHAP


def courbe_shap(x, s):
    """Courbe SHAP d'une variable : SHAP moyen par tranche de même effectif, les lignes de même valeur
    restant dans la même tranche (numero_de_part, B3). Une variable entière peu variée a donc une
    tranche par valeur."""
    tranche = numero_de_part(x, NB_TRANCHES_SHAP)
    return pd.DataFrame({"x": x, "shap": s, "tranche": tranche}).groupby("tranche").mean()


def regler_lgb(X_cv, y_cv, part_cv, contraintes):
    """Les réglages d'un LightGBM par validation croisée (règle écrite en B5.a du bloc 2) : pour chaque
    réglage de GRILLE_REGLAGES, NB_PARTS_CV estimations (part_cv : la part de chaque ligne, tirée PAR PRÊT),
    arrêt précoce sur la log-loss de la part laissée de côté ; AUC, Brier et log-loss moyens ; on garde le
    meilleur RANG MOYEN sur les trois (à égalité, le premier de la grille, le plus simple).
    contraintes : la contrainte monotone de chaque colonne de X_cv. Renvoie (tableau, reglage, nb_arbres)."""
    import lightgbm as lgb                         # importé ici : le script a déjà réglé libomp (en tête)
    lignes = []
    for reglage in GRILLE_REGLAGES:
        notes_cv, arbres = [], []
        params = {**PARAMS_FIXES, **reglage, "monotone_constraints": contraintes}
        for k in range(NB_PARTS_CV):
            a_part = part_cv != k
            d_app = lgb.Dataset(X_cv[a_part], label=y_cv[a_part], free_raw_data=True)
            d_val = lgb.Dataset(X_cv[~a_part], label=y_cv[~a_part], reference=d_app)
            m = lgb.train(params, d_app, num_boost_round=ARBRES_MAX, valid_sets=[d_val],
                          callbacks=[lgb.early_stopping(ARRET_PRECOCE, verbose=False)])
            notes_cv.append(mesures(m.predict(X_cv[~a_part], num_iteration=m.best_iteration), y_cv[~a_part]))
            arbres.append(m.best_iteration)
        lignes.append({**reglage, **{f"{c}_moyenne": np.mean([n[c] for n in notes_cv])
                                     for c in ("auc", "brier", "log_loss")},
                       "auc_ecart_type": np.std([n["auc"] for n in notes_cv]),
                       "arbres_moyen": int(np.mean(arbres))})
        d = lignes[-1]
        print(f"     feuilles = {reglage['num_leaves']:>3}, lignes min. par feuille = {reglage['min_data_in_leaf']:>5} : "
              f"AUC = {fr(d['auc_moyenne'], 4)} (± {fr(d['auc_ecart_type'], 4)}), Brier = {fr(d['brier_moyenne'], 5)}, "
              f"log-loss = {fr(d['log_loss_moyenne'], 5)}, {d['arbres_moyen']} arbres")
    tableau = pd.DataFrame(lignes)
    tableau["rang_moyen"] = (tableau["auc_moyenne"].rank(ascending=False) + tableau["brier_moyenne"].rank()
                             + tableau["log_loss_moyenne"].rank()) / 3
    meilleur = tableau.loc[tableau["rang_moyen"].idxmin()]          # idxmin : à égalité, le premier de la grille
    reglage = {"num_leaves": int(meilleur["num_leaves"]), "min_data_in_leaf": int(meilleur["min_data_in_leaf"])}
    return tableau, reglage, int(meilleur["arbres_moyen"])


# ---------------------------------------------------------------------------
# 16. Le benchmark par ancienneté (texte : 03_bloc2_taux.py, B3)
# ---------------------------------------------------------------------------
def table_benchmark(age_lignes, y_lignes):
    """Le benchmark appris sur des lignes (âges entiers et Y) : le dernier âge qui compte au moins
    SEUIL_SEGMENT remboursements (age_max ; les âges au-delà lui sont rattachés), puis le nombre de
    lignes et le taux de Y de chaque âge de 0 à age_max. La seule façon de construire le benchmark :
    sur l'apprentissage (B3, C4) et sur l'apprentissage de chaque coupure (B6, C8)."""
    age_max = int(np.flatnonzero(np.bincount(age_lignes, weights=y_lignes) >= SEUIL_SEGMENT).max())
    a = np.minimum(age_lignes, age_max)
    n = np.bincount(a, minlength=age_max + 1)
    s = np.bincount(a, weights=y_lignes, minlength=age_max + 1)
    return age_max, n, s / np.maximum(n, 1)


# ---------------------------------------------------------------------------
# 17. Les coupures dans le temps (texte : 03_bloc2_taux.py, B6 ; 04_bloc3_credit.py, C8)
# ---------------------------------------------------------------------------
# Pour une année de test : coupure T = décembre deux ans avant ; apprentissage = lignes des prêts
# d'apprentissage jusqu'à T (« cumulée » : depuis le début ; « glissante » : les FENETRE_GLISSANTE derniers
# mois) ; 12 mois d'écart ; test = lignes des prêts du test datées de l'année de test.
FENETRE_GLISSANTE = 36                            # mois d'apprentissage de la fenêtre glissante
SCHEMAS_COUPURE = ("cumulée", "glissante")


def annees_test_coupures(annee_debut, annee_fin):
    """Les années de test : de la 3e année des données (un an d'apprentissage au moins, puis 12 mois
    d'écart) à la dernière."""
    return list(range(annee_debut + 3, annee_fin + 1))


def coupure(annee_test):
    """La date de coupure T (en numéro de mois) d'une année de test : décembre, deux ans avant."""
    return int(vers_numero((annee_test - 2) * 100 + 12))


def lignes_coupure(annee_test, schema, pret_app_ligne, annee_ligne, mois, premier_mois):
    """Les lignes d'une coupure : (T, début de l'apprentissage, lignes d'apprentissage, lignes de test).
    pret_app_ligne : la ligne appartient-elle à un prêt d'apprentissage ? premier_mois : premier mois
    des données (numéro)."""
    T = coupure(annee_test)
    debut_app = premier_mois if schema == "cumulée" else max(premier_mois, T - FENETRE_GLISSANTE + 1)
    dans_app = pret_app_ligne & (mois >= debut_app) & (mois <= T)
    dans_test = ~pret_app_ligne & (annee_ligne == annee_test)
    return T, debut_app, dans_app, dans_test


def regression_coupure(vs, codes_tr, codes_te, nb, y_tr):
    """Régression logistique sur classes d'une coupure : estimée sur les combinaisons de classes de
    l'apprentissage de la coupure (combinaisons, newton : la méthode de B4), puis appliquée aux lignes
    de test. Renvoie la prévision des lignes de test (float32, comme toutes les prévisions).
    Si les combinaisons sont trop nombreuses (LIMITE_COMBINAISONS ; modèles du bloc 3), le même calcul est
    fait sans construire la matrice (newton_par_cellules) : même modèle, mêmes coefficients."""
    nb_possibles = 1
    for v in vs:
        nb_possibles *= int(nb[v])                 # entier Python : pas de dépassement ici
    nb_colonnes = 1 + sum(nb[v] - 1 for v in vs)
    nb_l = [nb[v] for v in vs]
    F = [np.eye(k)[:, 1:] for k in nb_l]               # pour le calcul sans matrice
    tout = list(range(nb_colonnes))                    # toutes les colonnes (pseudo-inverse, comme newton)
    if nb_possibles < 2 ** 63:
        _, n, s, cc = combinaisons([codes_tr[v] for v in vs], nb_l, y_tr)
        if len(n) * nb_colonnes * 8 <= LIMITE_COMBINAISONS:
            X = np.column_stack([np.ones(len(n))] +
                                [(c == j).astype(float) for c, v in zip(cc, vs) for j in range(1, nb[v])])
            beta = newton(X, n, s, exacte=False)
        else:                                          # sans matrice, sur les combinaisons
            beta = newton_par_cellules(F, cc, nb_l, n, s, tout, exacte=False)
    else:                                              # sans matrice, sur les lignes
        beta = newton_par_cellules(F, [codes_tr[v] for v in vs], nb_l, np.ones(len(y_tr)), y_tr.astype(float),
                                   tout, exacte=False)
    eta, j = np.full(len(codes_te[vs[0]]), beta[0]), 1
    for v in vs:
        eta += np.r_[0.0, beta[j:j + nb[v] - 1]][codes_te[v]]   # 0 pour la classe de référence
        j += nb[v] - 1
    return expit(eta).astype(np.float32)


# ---------------------------------------------------------------------------
# 18. La règle de choix du modèle final (texte : 03_bloc2_taux.py, B14 ; 04_bloc3_credit.py, C13)
# ---------------------------------------------------------------------------
RANGS = ["rang_auc", "rang_brier", "rang_log_loss", "rang_prevision", "rang_calibration", "rang_moyen"]


def classer_candidats(perf, candidats, annee_ht):
    """Le classement des candidats sur les coupures (apprentissage cumulé). perf : une ligne par modèle et
    par coupure (colonnes annee_test, schema, modele et les mesures). Chaque année de test, rang 1 = le
    meilleur sur l'AUC, le Brier, la log-loss et l'erreur de calibration ; rang de prévision = moyenne des
    trois premiers ; rang de l'année = moitié prévision, moitié calibration. Moyenne sur les années de test
    d'AVANT annee_ht ; le plus petit gagne (égalité : le plus petit Brier moyen).
    Renvoie (classement, evaluation_neutre) : le classement trié (le premier est le modèle retenu), et les
    mêmes mesures sur les années de test à partir de annee_ht, lues APRÈS le choix."""
    choix = perf[(perf["schema"] == "cumulée") & perf["modele"].isin(candidats)].copy()
    par_annee = choix.groupby("annee_test")
    choix["rang_auc"] = par_annee["auc"].rank(ascending=False)
    choix["rang_brier"] = par_annee["brier"].rank()
    choix["rang_log_loss"] = par_annee["log_loss"].rank()
    choix["rang_calibration"] = par_annee["erreur_calibration"].rank()
    choix["rang_prevision"] = choix[["rang_auc", "rang_brier", "rang_log_loss"]].mean(axis=1)
    choix["rang_moyen"] = (choix["rang_prevision"] + choix["rang_calibration"]) / 2
    avant_ht = choix[choix["annee_test"] < annee_ht]
    classement = (avant_ht.groupby("modele")[RANGS + ["auc", "brier", "log_loss", "erreur_calibration"]].mean()
                  .sort_values(["rang_moyen", "brier"], kind="stable"))
    premier = avant_ht[avant_ht.groupby("annee_test")["rang_moyen"].rank(method="min") == 1]
    classement["annees_premier"] = premier.groupby("modele").size().reindex(classement.index, fill_value=0)
    classement["annees_de_test"] = avant_ht["annee_test"].nunique()
    apres_ht = choix[choix["annee_test"] >= annee_ht]
    neutre = (apres_ht.groupby("modele")[["auc", "brier", "log_loss", "erreur_calibration", "prevu_sur_observe",
                                          "rang_moyen"]].mean().reindex(classement.index))
    return classement, neutre
