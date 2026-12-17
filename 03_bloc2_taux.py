"""
03_bloc2_taux.py — Bloc 2 : le taux explique-t-il le remboursement anticipé ? (chapitre 3 du rapport)

Les parties, dans l'ordre où elles s'enchaînent. Chaque partie se sert de celles d'avant ; rien
n'est refait plus loin :

  0. Lire les données, créer les échantillons et les variables, poser la règle de jugement
  A. Préparer les données
     B1.  Les variables de taux : univarié, lien avec Y, corrélations, classes, WoE et IV
     B2.  Les échantillons : apprentissage 70 % / test 30 % par prêt, mise de côté, hors temps
  B. Construire les modèles candidats (sur l'apprentissage seul)
     B3.  Le benchmark : taux historique de Y par ancienneté (H1), et le taux unique
     B4.  La régression logistique sur classes : sélection pas à pas, puis le modèle de base
          (ancienneté + écart + écart à l'origine), point de comparaison de toute la suite
     B5.  LightGBM : réglages, modèle, SHAP ; le même sans la tendance ; le même sans contrainte
  C. Refaire les modèles à plusieurs dates de coupure
     B6.  13 coupures : longue histoire contre fenêtre glissante, régression contre LightGBM ;
          test formel de rupture structurelle (test de Chow)
          Calculé une seule fois ; sert au récapitulatif (B13) et au choix du modèle (B14)
  D. Juger les hypothèses (une seule règle, « LA RÈGLE DE JUGEMENT » plus bas)
     B7.  H1, H2, H3, H5, H7, H14 : effets année par année, apport de chaque variable, courbe en S
     B8.  H7 sous trois mesures des occasions passées
     B9.  H6 : écarts retardés de 1 à 6 mois
     B10. H16 : l'effet verrou, écarts très négatifs
     B11. H17 à H19, tirées des fiches de lecture : saison, taux d'origine au-dessus du marché, pente
     B12. Un choix à vérifier : la courbe de marché (PMMS face au Treasury 10 ans)
     B13. Le récapitulatif de tous les verdicts
  E. Choisir puis évaluer le modèle final
     B14. Le choix, sur les années de test d'AVANT le hors temps (coupures de B6)
     B15. L'évaluation sur le hors temps : ROC, AUC, Gini, CAP, paires concordantes, calibration,
          stabilité ; et sur les seuls prêts du test
  F. Se servir du modèle
     B16. Les générations : le modèle est-il juste pour chaque génération ?
     B17. Une grille ancienneté × écart utilisable par une banque
     B18. Backtesting : feux vert / orange / rouge, par année et par segment
     B19. Sensibilité : taux du marché déplacés de −1 à +1 point

Population : toute la base, chaque mois de chaque prêt en vie (nombres affichés en 0).
Entrées : sorties/prets_complets.parquet, sorties/lignes_completes.parquet (01_donnees.py),
          donnees/externes/pmms_mensuel.csv (01_donnees.py, étape 4.b), et deux séries de la FRED
          téléchargées telles quelles : donnees/externes/T10Y2Y.csv (pente 10 ans − 2 ans, B11) et
          donnees/externes/DGS10.csv (Treasury 10 ans, B12)
Sorties : tableaux (CSV) et figures (PNG) dans sorties/bloc2/, noms commençant par « B1 » à « B19 ».
Paramètres communs (périodes, seuils, classes, graine) : cadre.py ; règle de jugement, seuils, classes
et mesures : regles.py (communs aux blocs 2 et 3).

------------------------------------------------------------------------------------------------
POURQUOI CE BLOC, ET CES HYPOTHÈSES
------------------------------------------------------------------------------------------------
Deloitte pose, pour le bloc « taux », trois questions :
  1. les profils de remboursement par génération sont-ils comparables dans le temps ? Le taux
     d'origine change d'une génération à l'autre : explique-t-il leurs différences ?
  2. quel est le lien entre l'écart de taux (au niveau du prêt ET de la génération) et le
     remboursement, avec une courbe de marché comme référence ?
  3. avec quelle segmentation ?
Le mécanisme économique est le refinancement : un emprunteur rembourse son prêt quand il peut en
obtenir un moins cher. Son gain dépend de l'ÉCART entre le taux de son contrat et le taux qu'on lui
proposerait aujourd'hui. Chaque hypothèse est une façon dont ce mécanisme peut se voir (ou être
freiné) dans les données ; chacune a une variable connue à la date d et un sens attendu, écrit AVANT
de regarder les résultats (SENS_ATTENDU, 0.c) :
  H1  le passé suffit : le taux de Y par ancienneté (sans aucun taux) prévoit déjà bien. C'est la
      pratique simple, le repère à battre ; si H1 tient, le taux n'apporte rien (B3, B7) ;
  H2  plus l'écart est grand, plus on rembourse : le cœur du refinancement, question 2 (B7) ;
  H3  l'effet suit une courbe en S : rien sous un petit écart (les frais couvrent le gain), une forte
      hausse ensuite, puis un plafond (tous ceux qui le pouvaient l'ont fait) (B7.c) ;
  H5  un prêt récent rembourse peu (frais d'octroi à peine payés, situation qui vient d'être fixée) :
      sans l'ancienneté, l'effet de l'écart serait mélangé avec l'âge des prêts (B7) ;
  H6  on réagit avec retard (comparer les offres et monter un dossier prend des mois) (B9) ;
  H7  qui a laissé passer des occasions réagit moins ensuite (« burnout ») : la population restante
      est moins sensible au taux (B7, B8) ;
  H14 une baisse récente des taux freine : certains attendent une baisse de plus (B7) ;
  H16 l'effet verrou : quand le marché est bien AU-DESSUS du contrat, personne ne refinance et
      déménager oblige à reprendre un prêt plus cher (« lock-in »). Numéro donné par le groupe
      (après H1-H15) : ce cas était rare avant le hors temps et devient la règle après la hausse des taux (B10).
Trois hypothèses ajoutées après la lecture des articles (fiches de lecture 2, 4, 5 et 6), avec leur
sens écrit avant de lancer le calcul (B11) :
  H17 on rembourse plus quand la date d tombe de mai à août, saison des déménagements (fiche 5)
      (+). Réserve : toute fenêtre de 12 mois contient un été, l'effet sur Y devrait être faible ;
  H18 à écart égal, un prêt signé bien au-dessus du PMMS de son mois d'octroi (« SATO » haut) réagit
      moins à une occasion de refinancer : emprunteur moins informé ou plus risqué (fiche 2) (−) ;
  H19 une courbe des taux en pente forte (Treasury 10 ans − 2 ans) annonce des taux plus hauts : on
      refinance tout de suite ; une courbe inversée annonce des baisses : on attend (fiches 4, 5, 6) (+).
H4 et H8 à H13 (profil de l'emprunteur, prix immobiliers, chômage…) relèvent du bloc 3. H15
(remboursements partiels) est une limite de mesure (chapitre 1).
Les générations (question 1) sont traitées en B16 et la segmentation (question 3) en B17.

------------------------------------------------------------------------------------------------
LA RÈGLE DE JUGEMENT : UNE SEULE POUR TOUTES LES HYPOTHÈSES, ÉCRITE AVANT TOUT RÉSULTAT
------------------------------------------------------------------------------------------------
Chaque hypothèse a, écrits à l'avance, ce qu'on compare (une variable ajoutée au modèle de base, ou
deux modèles) et son sens attendu. Elle passe trois contrôles. Les seuils sont fixés une seule fois,
dans regles.py (communs aux blocs 2 et 3), et ne changent jamais d'une partie à l'autre.
  1. L'EFFET, sur les dates de l'apprentissage :
       une variable  : le coefficient de sa dernière classe contre la première (par point pour une
                       variable continue), dans le modèle de base + la variable, estimé sur
                       l'apprentissage, erreurs groupées par prêt. « attendu » : significatif à 5 % et
                       du sens attendu ; « contraire » : significatif et de l'autre sens ;
                       « non significatif » sinon ;
       deux modèles  : la comparaison sur le test (autres prêts, mêmes dates). « attendu » : la
                       prévision est améliorée (contrôle 2) ; « contraire » : l'AUC, le Brier et la
                       log-loss sont tous les trois moins bons ; « non significatif » sinon.
  2. UTILE, sur le hors temps : la prévision ET la calibration sont améliorées.
       prévision   : l'AUC monte d'au moins GAIN_AUC_MIN, le Brier baisse ET la log-loss baisse ;
       calibration : l'erreur de calibration baisse. On range les lignes par prévision et on les coupe
                     en PARTS_CALIBRATION parts ; les lignes qui ont la même prévision restent dans la
                     même part (sinon l'ordre du fichier, rangé par génération, déciderait de leur
                     part) ; l'erreur est la moyenne, pondérée par la taille des parts, de
                     |taux prévu − taux observé|.
  3. STABLE, année par année du hors temps : le sens attendu au moins ANNEES_STABLES_MIN années.
       une variable : le même modèle, réestimé sur chaque année, a un effet « attendu » (contrôle 1) ;
       deux modèles : la prévision est améliorée cette année-là (contrôle 2).
  Verdict : « rejetée » si l'effet est contraire ; « non démontrée » s'il n'est pas significatif ;
  sinon « confirmée » (utile ET stable), « fragile » (l'un des deux), « instable » (aucun).
Trois cas où l'effet ne tient pas en un seul coefficient ; ils sont réglés ici, avec la même règle :
  H3  l'effet est la FORME : « attendu » si la courbe en S se voit des deux côtés, « non significatif »
      sinon (B7.c) :
        vue par LightGBM : sur sa courbe SHAP de l'écart, la pente du milieu (classes intérieures de
          l'écart, B1.d) est au moins RAPPORT_PENTE_S fois celle de CHAQUE bord (première et dernière
          classe) ; un bord sans pente mesurable ne passe pas ;
        vue par la régression : plafond en haut ; la classe du haut est coupée en deux à sa médiane, et
          la marche entre les deux moitiés est moins de PART_MARCHE_PLAFOND fois la marche entre les
          deux dernières classes.
      Utile et stable comparent deux modèles : la forme libre (LightGBM) face aux classes
      (régression), avec les mêmes variables (celles du modèle de base) ;
  H6  chacun des six retards (1 à 6 mois) passe la règle ; H6 prend le meilleur verdict. Six essais
      favorisent un peu l'hypothèse : on l'écrit ;
  H16 l'effet est « attendu » si CHAQUE sous-classe du verrou rembourse significativement moins que
      la référence ET moins que la sous-classe au-dessus d'elle ; « contraire » si une sous-classe
      rembourse significativement PLUS que la référence ; « non significatif » sinon.
Ce qui n'est PAS un verdict, et n'en change aucun : la sélection pas à pas (B4) construit un modèle
avec l'apprentissage et le test ; les coupures (B6) disent sur combien d'années de test une hypothèse
aide ; la comparaison PMMS / Treasury (B12) vérifie un choix. Ils sont affichés à côté des verdicts.

------------------------------------------------------------------------------------------------
POURQUOI LA COURBE PMMS COMME RÉFÉRENCE DE MARCHÉ
------------------------------------------------------------------------------------------------
Écart = taux du contrat − PMMS du mois (Freddie Mac, enquête hebdomadaire, moyenne du mois),
PMMS 15 ans pour les prêts de 180 mois ou moins, 30 ans sinon. Pourquoi le PMMS ?
  - c'est le taux qu'un emprunteur se verrait PROPOSER pour un nouveau prêt du même type : l'écart
    mesure directement son gain à refinancer ;
  - les deux durées (15 et 30 ans) sont les deux points de la courbe des taux immobiliers qui
    correspondent aux prêts de la base ;
  - un taux d'État (Treasury 10 ans) est un taux de financement pour les investisseurs. L'écart
    entre lui et le taux proposé aux ménages change avec le temps : un écart mesuré contre le
    Treasury mélangerait le gain de l'emprunteur et la marge du marché.
Écart au niveau du PRÊT : chaque ligne (B1). Écart au niveau de la GÉNÉRATION : moyenne, par
génération, de l'écart à l'origine (taux du contrat − PMMS du mois d'origination) (B16).
Limites : le PMMS est une moyenne nationale pour un bon dossier ; un emprunteur au FICO faible se
voit proposer plus cher (bloc 3). B12 vérifie ce choix avec les données : il refait l'écart avec le
Treasury 10 ans et compare les deux modèles sur le hors temps.

------------------------------------------------------------------------------------------------
POURQUOI CES MODÈLES
------------------------------------------------------------------------------------------------
La cible est Y = « remboursé par anticipation dans les 12 mois qui suivent la date d », définie par
Deloitte. Elle vaut 0 ou 1 : on modélise une probabilité.
  - Benchmark (B3) : taux de Y par mois d'ancienneté, appris sur le passé. Pas de modèle plus simple
    qui ait un sens pour une banque : tout modèle doit le battre pour être utile.
  - Régression logistique sur classes (B4) : le modèle de référence des banques pour une probabilité.
    Les variables sont en classes (B1.d) : aucune forme imposée à l'effet (pas de droite), chaque
    classe a son rapport des cotes, qui se lit comme une case d'une grille de prix. Elle est estimée
    sur les combinaisons de classes : même résultat que sur les millions de lignes une à une, en une
    seconde. Les erreurs-types sont GROUPÉES PAR PRÊT : les lignes d'un même prêt partagent une
    partie de leur fenêtre de 12 mois, elles ne sont pas indépendantes.
  - LightGBM (B5) : le challenger « machine learning ». Il trouve seul les seuils et les interactions ;
    s'il fait nettement mieux, c'est que la régression rate une forme ou une interaction. L'écart y
    est contraint à jouer dans un seul sens (H2) et SHAP montre ce qu'il a appris.
  - Choix du modèle (B14) : sur les années de test d'AVANT le hors temps (coupures de B6), au rang
    moyen sur la prévision (AUC, Brier, log-loss) ET la calibration. Le hors temps ne sert qu'à juger
    après coup. Une banque a besoin des deux : bien classer les prêts ET prévoir le bon volume.
  - Variable de contrôle : l'écart à l'origine est dans tous les modèles (régression et LightGBM),
    sans hypothèse ni sens attendu, pour que son effet ne soit pas attribué à l'écart ou à l'âge.
Ce que nous n'avons pas retenu, et pourquoi :
  - un modèle de « hasard » mensuel (probabilité de rembourser CE mois-ci, le SMM, la pratique des
    marchés) : il prévoit une autre cible que celle de Deloitte. Le passage de l'un à l'autre est
    donné en lecture : CPR = 1 − (1 − SMM)^12 (bloc 1) ;
  - un modèle multinomial (rembourser / faire défaut / rester) : le défaut est rare (bloc 1, A6) et il
    n'est pas l'objet du bloc. Il est traité comme une sortie concurrente (Aalen-
    Johansen au bloc 1) ; la censure (sortie technique) est retirée des fenêtres de Y (01).
"""

import os
import sys

# LightGBM (modèle 2, partie B5) a besoin de la bibliothèque OpenMP (« libomp »), absente de ce Mac.
# scikit-learn en contient une copie : si LightGBM ne la trouve pas, le script se relance tout seul
# (une seule fois, tout au début) en lui indiquant ce dossier. Rien à installer.
try:
    import lightgbm as lgb
except OSError:
    if os.environ.get("DRIM_RELANCE") == "1":
        raise
    import sklearn
    os.execve(sys.executable, [sys.executable] + sys.argv,
              dict(os.environ, DRIM_RELANCE="1",
                   DYLD_LIBRARY_PATH=os.path.join(os.path.dirname(sklearn.__file__), ".dylibs")))

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy import stats

# Chemins, paramètres, seuils et petites fonctions communs à tous les scripts : cadre.py. Le bloc 2
# reprend les MÊMES périodes, seuils et classes que le bloc 1 : une notion n'est définie qu'une fois.
from cadre import (SORTIES as FICHIERS, GRAINE, HORIZON, DEBUT_HORS_TEMPS, DEBUT_MISE_DE_COTE,
                   SEUIL_MANQUANTS, SEUIL_SEGMENT, SEUIL_SPEARMAN, TAILLE_TIRAGE_TESTS,
                   CLASSES_ANCIENNETE, BORNES_NIVEAU,
                   vers_numero, vers_aaaamm, nombre, lire_fred,
                   force_du_lien, style_figures, enregistrer_csv as _enregistrer,
                   ENCRE, ENCRE_2, GRILLE, BLEU, ORANGE, VERT, JAUNE, BLEUS)
# La règle de jugement, ses seuils, la règle des classes et les mesures : regles.py, le MÊME fichier
# pour les blocs 2 et 3 (déplacés d'ici sans rien changer au calcul).
from regles import (pct, fr, GAIN_AUC_MIN, GAIN_AUC_TEXTE, RISQUE, Z_5_POUR_CENT, ANNEES_STABLES_MIN,
                    PARTS_CALIBRATION, SEUIL_OCCASION, CONTROLES, BASE_MODELE, REGLES_CLASSES,
                    PART_MIN, ECART_MIN, MAX_CLASSES, decouper, en_classes, etiquettes, v_cramer_classes,
                    psi, lecture_psi, psi_score,
                    auc, paires_concordantes, courbe_cap, numero_de_part,
                    mesures, dans_bornes, TEXTE_NIVEAU,
                    annees_test_coupures, lignes_coupure, regression_coupure, SCHEMAS_COUPURE,
                    FENETRE_GLISSANTE, classer_candidats,
                    lecture_effet, effet_variable, tester_variable, gains, prevision_amelioree,
                    prevision_et_calibration, effet_deux_modeles, ORDRE_VERDICTS, verdict_hypothese,
                    NIV_BAS, NIV_HAUT, backtest, facteur_de_groupement, CHOCS_TAUX,
                    PARAMS_FIXES, PART_PRETS_CV, NB_PARTS_CV, TAILLE_SHAP, NB_TRANCHES_SHAP,
                    courbe_shap, regler_lgb, SENS_ECART, table_benchmark,
                    creer_echantillons, textes_periodes, courbe_pmms, pmms_du_mois, ecart_a_l_origine,
                    ecart_retarde as ecart_retarde_regles, Regressions,
                    cumul_avant, occasions_passees, univarie, lien_avec_y, woe_iv, force_iv,
                    combinaisons, newton)

# ---------------------------------------------------------------------------
# 0. Chemins et lecture
# ---------------------------------------------------------------------------
SORTIES = FICHIERS / "bloc2"                   # tableaux et figures du bloc 2
SORTIES.mkdir(parents=True, exist_ok=True)     # crée sorties/bloc2/ s'il n'existe pas
style_figures()

# Le dossier ne garde que les sorties de CE passage : un tableau d'une version précédente (autre
# numérotation, partie supprimée) ne doit pas être relu par erreur. Seuls les fichiers du bloc 2
# (« B….csv » et « B….png ») sont effacés ; ils sont tous refaits plus bas.
for ancien in list(SORTIES.glob("B*.csv")) + list(SORTIES.glob("B*.png")):
    ancien.unlink()


def enregistrer_csv(tableau, nom):
    """Enregistre un tableau du bloc 2 dans sorties/bloc2/ (format commun de cadre.py)."""
    _enregistrer(tableau, SORTIES / nom)


# --- Lecture : deux fichiers reliés par la position du prêt (« pos ») ----------
# prets  : une ligne par PRÊT (taux du contrat, durée, premier paiement, génération) ;
# lignes : une ligne par prêt × mois d (position du prêt, date d, ancienneté, Y).
prets = pd.read_parquet(FICHIERS / "prets_complets.parquet",
                        columns=["pos", "original_interest_rate_", "duree_pmms",
                                 "first_payment_date_", "generation"])
assert (prets["pos"].to_numpy() == np.arange(len(prets))).all()   # ligne i = prêt de position i
lignes = pd.read_parquet(FICHIERS / "lignes_completes.parquet",
                         columns=["pos", "mois_ref", "anciennete", "Y"])
pos = lignes["pos"].to_numpy()                     # position du prêt de chaque ligne
mois = lignes["mois_ref"].to_numpy()               # date d, en numéro de mois
anciennete = lignes["anciennete"].to_numpy()       # âge du prêt à la date d (1 = premier paiement)
Y = lignes["Y"].to_numpy()
del lignes

# Contrôle utile plus bas (occasions passées) : les lignes d'un prêt se suivent, mois après mois.
# Attention : les prêts sont rangés par génération (pos croissant = génération croissante). Tout
# calcul qui coupe des lignes « dans l'ordre du fichier » les couperait donc par génération : les
# égalités doivent toujours être traitées explicitement (voir l'erreur de calibration, règle 2).
nouveau_pret = np.r_[True, np.diff(pos) != 0]      # True sur la première ligne de chaque prêt
assert (np.diff(pos) >= 0).all()
assert ((np.diff(anciennete) == 1) | nouveau_pret[1:]).all()
assert (anciennete[nouveau_pret] == 1).all()
# pct et fr (écrire un taux, un nombre, à la française) : regles.py.


print(f"0. Population : {nombre(len(np.unique(pos)))} prêts, {nombre(len(Y))} lignes prêt × mois, "
      f"Y = {pct(Y.mean())}")

# ---------------------------------------------------------------------------
# 0.b  Les échantillons (détaillés et justifiés en B2)
# ---------------------------------------------------------------------------
# On les crée dès maintenant, car la préparation des variables (B1) doit se faire sur
# l'APPRENTISSAGE SEUL : si le test servait à choisir les classes, il ne serait plus un juge neutre.
#   apprentissage : 70 % des prêts, tirés au hasard dans chaque génération, dates d avant
#                   DEBUT_MISE_DE_COTE (cadre.py) ;
#   test          : les 30 % de prêts restants, mêmes dates ;
#   mise de côté  : les HORIZON mois avant le hors temps (le Y d'une de ces lignes regarde dans le
#                   hors temps) : non utilisée ;
#   hors temps    : tous les prêts, dates d à partir de DEBUT_HORS_TEMPS.
# Ce sont les trois périodes du bloc 1 (code_periode de cadre.py) : description et modèles parlent
# des mêmes dates. Pourquoi tester sur le hors temps ? Une banque prévoit l'AVENIR : un modèle doit
# être jugé sur des dates qu'il n'a jamais vues, et ici, sur un marché qui a changé (hausse de 2022).
# On tire des PRÊTS, pas des lignes : toutes les lignes d'un prêt vont du même côté.
# Le tirage (PART_APPRENTISSAGE, graine GRAINE) : creer_echantillons, regles.py, la MÊME fonction que le
# bloc 3. rng : le générateur après le tirage (il sert au tirage des lignes de B1.b).
NUM_MISE_DE_COTE = vers_numero(DEBUT_MISE_DE_COTE)   # mêmes bornes, en numéro de mois
NUM_HORS_TEMPS = vers_numero(DEBUT_HORS_TEMPS)
pret_apprentissage, echantillon, rng = creer_echantillons(prets["generation"].to_numpy(), pos, mois)

# Textes des périodes, tirés des données et de cadre.py (rien d'écrit à la main : à la finale, les
# titres et les noms de colonnes suivent les nouvelles dates).
# Les parties « année par année » supposent que la mise de côté est une année civile entière.
ANNEE_DEBUT, ANNEE_FIN, ANNEE_MISE, ANNEE_HT, APP_TEXTE, MISE_TEXTE, HT_TEXTE = textes_periodes(mois)
DATE_MISE = pd.Timestamp(year=ANNEE_MISE, month=1, day=1)    # bande grise des figures par mois
DATE_HT = pd.Timestamp(year=ANNEE_HT, month=1, day=1)

NOMS_ECHANTILLONS = ["apprentissage", "test", f"{MISE_TEXTE} (non utilisée)", "hors temps"]
resume_ech = pd.DataFrame({
    "lignes": np.bincount(echantillon, minlength=4),
    "prets": [len(np.unique(pos[echantillon == k])) for k in range(4)],
    "taux_Y": np.bincount(echantillon, weights=Y, minlength=4) / np.bincount(echantillon, minlength=4),
}, index=NOMS_ECHANTILLONS)
print("0.b Échantillons (détaillés en B2) :")
print(resume_ech.round(4).to_string())

# ---------------------------------------------------------------------------
# 0.c  Les variables de taux, ligne par ligne, et leur sens attendu
# ---------------------------------------------------------------------------
# Toutes sont connues à la date d : elles n'utilisent que le passé et le présent, jamais l'avenir.
# Taux de marché = PMMS mensuel (moyenne des semaines du mois), 15 ans pour les prêts de 180 mois
# ou moins, 30 ans sinon (duree_pmms), comme en A4.
pmms, BASE, PMMS = courbe_pmms()                   # PMMS[30][numéro − BASE] = taux du mois (regles.py)

taux_contrat = prets["original_interest_rate_"].to_numpy(dtype=float)
quinze_ans = (prets["duree_pmms"].to_numpy() == 15)[pos]          # prêt à 15 ans ? (par ligne)


def pmms_ligne(decalage):
    """PMMS du mois d − decalage, pour chaque ligne (15 ou 30 ans selon le prêt ; pmms_du_mois, regles.py)."""
    return pmms_du_mois(mois - decalage, quinze_ans, BASE, PMMS)


def ecart_retarde(k):
    """Écart d'il y a k mois : taux du contrat − PMMS du mois d − k, pour chaque ligne (k = 0 : l'écart
    du mois). C'est la SEULE définition de l'écart : l'écart du mois, l'écart d'il y a 3 mois, le plus
    grand écart des 6 derniers mois (ci-dessous) et les retards de 1 à 6 mois (B9) en viennent tous
    (ecart_retarde de regles.py, la même au bloc 3)."""
    return ecart_retarde_regles(taux_contrat[pos], mois, k, quinze_ans, BASE, PMMS)


# H2, H3 — écart : combien l'emprunteur paie au-dessus du marché ce mois-ci (en points de %).
ecart = ecart_retarde(0)
# H6 — réaction différée : l'écart d'il y a 3 mois, et le plus grand écart des 6 derniers mois
# (mois d − 5 à d).
ecart_d3 = ecart_retarde(3)
ecart_max6 = ecart.copy()
for k in range(1, 6):
    ecart_max6 = np.fmax(ecart_max6, ecart_retarde(k))
# H14 — anticipation : évolution du PMMS sur 3 et 6 mois (négatif = les taux viennent de baisser).
pmms_d = pmms_ligne(0)
tendance_3 = pmms_d - pmms_ligne(3)
tendance_6 = pmms_d - pmms_ligne(6)

# Contrôle — écart à l'origine : la prime payée à l'octroi (A4). Mois d'origination : même règle
# qu'en A4 (mois_origination de cadre.py : premier paiement − 2 mois).
ecart_origine_pret_0, pmms_origine = ecart_a_l_origine(taux_contrat, prets["duree_pmms"].to_numpy(),
                                                     prets["first_payment_date_"], BASE, PMMS)
ecart_origine = ecart_origine_pret_0[pos]
del ecart_origine_pret_0

# H7 — occasions passées : nombre de mois AVANT d (depuis le premier paiement) où l'écart dépassait
# SEUIL_OCCASION. Un emprunteur qui a laissé passer beaucoup d'occasions réagit sans doute moins.
# 0,5 point est un seuil courant : en dessous, le gain de refinancer couvre mal les frais. Le même
# seuil définit l'« occasion favorable » de H18 (B11) : une seule définition d'une occasion.
# SEUIL_OCCASION : regles.py (une seule définition, reprise par le bloc 3).
occasions = occasions_passees(ecart, nouveau_pret)                # regles.py, la même pour le bloc 3
# H7, deux autres façons de compter les occasions passées (testées en B8) :
#   cumul_occasions : somme des points d'écart au-dessus de SEUIL_OCCASION, sur les mois AVANT d
#                     (3 mois à +2 points comptent 4,5 ; 3 mois à +0,6 point comptent 0,3) ;
#   part_occasions  : part des mois passés du prêt qui étaient favorables (6 occasions sur 12 mois,
#                     c'est 50 % ; sur 120 mois, 5 %). Au premier mois, il n'y a pas de mois passé : 0.
surplus = np.where(ecart > SEUIL_OCCASION, ecart - SEUIL_OCCASION, 0.0)
cumul_occasions = np.maximum(cumul_avant(surplus, nouveau_pret), 0.0)
part_occasions = occasions / np.maximum(anciennete - 1, 1)
del surplus

# Toutes les variables candidates dans une seule table (float32 : deux fois moins de mémoire).
table = pd.DataFrame({
    "anciennete": anciennete.astype(np.float32),
    "ecart": ecart.astype(np.float32),
    "ecart_d3": ecart_d3.astype(np.float32),
    "ecart_max6": ecart_max6.astype(np.float32),
    "occasions": occasions.astype(np.float32),
    "cumul_occasions": cumul_occasions.astype(np.float32),
    "part_occasions": part_occasions.astype(np.float32),
    "tendance_3": tendance_3.astype(np.float32),
    "tendance_6": tendance_6.astype(np.float32),
    "ecart_origine": ecart_origine.astype(np.float32),
})
del (pmms_d, ecart, ecart_d3, ecart_max6, tendance_3, tendance_6, ecart_origine, occasions,
     cumul_occasions, part_occasions)

# Pour chaque variable : son nom lisible, l'hypothèse qu'elle teste, et la règle de découpage.
#   « monotone » : le taux de Y doit évoluer dans un seul sens d'une classe à la suivante : un
#                  effet qui monte puis descend au hasard des déciles ne serait pas
#                  crédible ; le sens est celui des données ;
#   « libre »    : la forme n'est pas imposée, car on s'attend à une bosse ou à un effet à double sens
#                  (ancienneté : H5 ; tendance : H14 ; écart à l'origine : variable de contrôle).
VARIABLES = {
    "anciennete": ("Ancienneté (mois)", "H1, H5", REGLES_CLASSES["anciennete"]),   # regles.py (commun au bloc 3)
    "ecart": ("Écart (points)", "H2, H3", REGLES_CLASSES["ecart"]),
    "ecart_d3": ("Écart il y a 3 mois (points)", "H6", "monotone"),
    "ecart_max6": ("Écart maximum sur 6 mois (points)", "H6", "monotone"),
    "occasions": ("Occasions passées (mois)", "H7", REGLES_CLASSES["occasions"]),
    "cumul_occasions": ("Occasions cumulées (points d'écart)", "H7", "monotone"),
    "part_occasions": ("Part des mois passés en occasion", "H7", "monotone"),
    "tendance_3": ("Tendance du PMMS sur 3 mois (points)", "H14", "libre"),
    "tendance_6": ("Tendance du PMMS sur 6 mois (points)", "H14", "libre"),
    "ecart_origine": ("Écart à l'origine (points)", "contrôle", REGLES_CLASSES["ecart_origine"]),
}
ENTIERS = {"anciennete", "occasions"}              # variables qui ne prennent que des valeurs entières
NOMS = {col: v[0] for col, v in VARIABLES.items()}

# Sens attendu de chaque variable, écrit ICI, avant tout résultat, et nulle part ailleurs : + si le taux
# de Y doit être plus fort dans la dernière classe que dans la première, à autres variables égales.
# Les variables construites plus loin (retards de B9, verrou de B10, variables de B11) ajoutent leur
# sens à ce dictionnaire au moment où elles sont créées, avant d'être estimées. L'écart à l'origine
# (contrôle) n'en a pas : il n'est jugé par aucune hypothèse.
SENS_ATTENDU = {
    "anciennete": +1,       # H5 : un prêt tout neuf est rarement remboursé
    "ecart": SENS_ECART,    # H2 : plus on paie au-dessus du marché, plus on rembourse (regles.py)
    "ecart_d3": +1,         # H6 : un écart passé plus haut pousse encore au remboursement aujourd'hui
    "ecart_max6": +1,       # H6 : idem, avec le plus grand écart des 6 derniers mois
    "occasions": -1,        # H7 : qui a déjà laissé passer des occasions réagit moins (burnout)
    "cumul_occasions": -1,  # H7 : même sens, autre façon de compter
    "part_occasions": -1,   # H7 : même sens, autre façon de compter
    "tendance_3": +1,       # H14 : à écart égal, une BAISSE récente freine (on attend une baisse de
    "tendance_6": +1,       #       plus) : Y plus fort quand la tendance est haute
    "saison": +1,           # H17 : on déménage surtout de mai à août (variable créée en B11)
    "sato_x_occasion": -1,  # H18 : signé au-dessus du marché, on réagit moins à une occasion (B11)
    "pente": +1,            # H19 : pente forte, on refinance tout de suite (B11)
}
# Les variables créées plus loin pour une autre MESURE d'une même hypothèse (écart retardé, B9 ; verrou,
# B10 ; écart Treasury, B12 ; moitié haute de l'écart, B7) reprennent le sens d'une variable ci-dessus,
# sans nouveau sens.

# ---------------------------------------------------------------------------
# 0.d  La règle de jugement : ses seuils, posés une seule fois, avant tout résultat
# ---------------------------------------------------------------------------
# La règle est écrite en tête du script (« LA RÈGLE DE JUGEMENT »). Ses seuils sont dans regles.py ;
# toutes les parties (B4 à B19), et le bloc 3, les reprennent tels quels, sans jamais les changer.
# GAIN_AUC_MIN, GAIN_AUC_TEXTE, RISQUE, Z_5_POUR_CENT, COEF_MAX, ANNEES_STABLES_MIN, PARTS_CALIBRATION :
# regles.py (les mêmes pour le bloc 3). Les deux seuils propres à H3 restent ici :
RAPPORT_PENTE_S = 2                              # H3 : pente du milieu au moins double de celle des bords
PART_MARCHE_PLAFOND = 0.5                        # H3 : plafond si la dernière marche est moins de la moitié

# Les lignes d'apprentissage, sur lesquelles toute la partie B1 est calculée.
app = echantillon == 0
y_app = Y[app]
# ===========================================================================
# PARTIE A — PRÉPARER LES DONNÉES (B1, B2)
# ===========================================================================


# ---------------------------------------------------------------------------
# B1. Préparer les variables de taux
# ---------------------------------------------------------------------------
# Quatre étapes, comme en A7 pour les variables d'octroi :
#   B1.a univarié      : chaque variable seule (manquants, minimum, maximum, valeurs anormales) ;
#   B1.b lien avec Y   : Kruskal-Wallis, Khi-2 et V de Cramér ;
#   B1.c corrélations  : les variables qui disent la même chose (Spearman) ;
#   B1.d classes       : le découpage en classes, avec UNE règle, utilisée partout dans le script ;
#   B1.e WoE et IV     : le poids de chaque classe et la force de chaque variable, sur ces classes.
# B1 DÉCRIT les variables et vérifie leurs règles. Il ne choisit pas les variables des modèles :
# ce choix est écrit à l'avance (VARIABLES_RETENUES, début de B2), et B2 contrôle qu'il respecte B1.

# --- B1.a  Analyse univariée (lignes d'apprentissage) ---------------------------
# Seuil de manquants : SEUIL_MANQUANTS de cadre.py (le même qu'au bloc 1).
lignes_a = []
for col, (nom, hyp, _) in VARIABLES.items():
    lignes_a.append({"variable": nom, "hypothese": hyp, **univarie(table[col].to_numpy()[app])})   # regles.py
b1a = pd.DataFrame(lignes_a).set_index("variable")
b1a["decision"] = np.where(b1a["manquants"] > SEUIL_MANQUANTS,
                           f"à retirer (> {pct(SEUIL_MANQUANTS, 0)} de manquants)", "gardée")
print(f"\nB1.a Analyse univariée ({nombre(app.sum())} lignes d'apprentissage) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b1a.round(3).to_string())
enregistrer_csv(b1a.round(4), "B1a_univarie.csv")


# --- B1.b  Lien de chaque variable avec Y ---------------------------------------
# Avec des millions de lignes, tout test est « significatif ». On tire TAILLE_TIRAGE_TESTS lignes
# d'apprentissage au hasard et on lit surtout la FORCE du lien, le V de Cramér, avec la grille commune
# de cadre.py (la même qu'au bloc 1, en A7.b).
lignes_app = np.flatnonzero(app)
tirage = np.sort(rng.choice(lignes_app, TAILLE_TIRAGE_TESTS, replace=False))
y_t = Y[tirage]
lignes_b = []
for col, (nom, hyp, _) in VARIABLES.items():
    # Kruskal-Wallis, Khi-2 sur 10 groupes égaux et V de Cramér : lien_avec_y, regles.py (le même au bloc 3).
    lignes_b.append({"variable": nom, "hypothese": hyp, **lien_avec_y(table[col].to_numpy()[tirage], y_t)})
b1b = pd.DataFrame(lignes_b).set_index("variable").sort_values("v_cramer", ascending=False)
b1b["force_du_lien"] = force_du_lien(b1b["v_cramer"])
print(f"\nB1.b Lien de chaque variable avec Y ({nombre(TAILLE_TIRAGE_TESTS)} lignes d'apprentissage ; trié par V de Cramér) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b1b.round(4).to_string())
enregistrer_csv(b1b.round(6), "B1b_lien_avec_Y.csv")

# --- B1.c  Corrélations entre variables (Spearman, sur les mêmes lignes tirées) --------------
# Si deux variables disent presque la même chose, la régression ne sait pas à laquelle attribuer
# l'effet et ses coefficients deviennent instables : deux variables d'une paire trop liée ne doivent
# pas entrer ensemble dans un modèle (contrôle au début de B2). Seuil : SEUIL_SPEARMAN de cadre.py
# (le même qu'au bloc 1).
spearman = table.iloc[tirage].corr(method="spearman")
spearman.index = spearman.columns = [NOMS[c] for c in table.columns]
paires = []
for i, a in enumerate(table.columns):
    for b in table.columns[i + 1:]:
        rho = spearman.loc[NOMS[a], NOMS[b]]
        if abs(rho) > SEUIL_SPEARMAN:
            # Pour lire la paire : celle des deux qui a le lien le plus fort avec Y (B1.b).
            va, vb = b1b.loc[NOMS[a], "v_cramer"], b1b.loc[NOMS[b], "v_cramer"]
            paires.append({"variable_1": NOMS[a], "variable_2": NOMS[b], "spearman": rho,
                           "v_cramer_1": va, "v_cramer_2": vb,
                           "lien_le_plus_fort": NOMS[a] if va >= vb else NOMS[b]})
b1c = pd.DataFrame(paires, columns=["variable_1", "variable_2", "spearman", "v_cramer_1",
                                    "v_cramer_2", "lien_le_plus_fort"])
print("\nB1.c Corrélations de Spearman entre les variables de taux :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(spearman.round(2).to_string())
print(f"     Paires trop liées (|Spearman| > {fr(SEUIL_SPEARMAN, 2)}) :")
print(b1c.round(3).to_string(index=False) if len(b1c) else "     aucune")
enregistrer_csv(spearman.round(4), "B1c_spearman.csv")
enregistrer_csv(b1c.round(4), "B1c_paires_trop_liees.csv")

# Figure : la matrice de Spearman (rouge = corrélation positive, bleu = négative).
fig, ax = plt.subplots(figsize=(9.5, 8))
carte = LinearSegmentedColormap.from_list("div", [BLEU, GRILLE, ORANGE])   # palette commune, milieu neutre
im = ax.imshow(spearman.to_numpy(), cmap=carte, vmin=-1, vmax=1)
ax.set_xticks(range(len(spearman)))
ax.set_xticklabels(spearman.columns, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(spearman)))
ax.set_yticklabels(spearman.index, fontsize=8)
for i in range(len(spearman)):
    for j in range(len(spearman)):
        ax.text(j, i, f"{spearman.iloc[i, j]:.2f}".replace(".", ","), ha="center", va="center",
                fontsize=7, color=ENCRE)
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("Corrélations de Spearman entre les variables de taux", loc="left", fontsize=11, color=ENCRE)
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte), PMMS ; {nombre(TAILLE_TIRAGE_TESTS)} lignes d'apprentissage "
         "tirées au hasard.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B1c_figure_correlations.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- B1.d  Découpage en classes : LA règle des classes ------------------------------------
# On part de classes égales (déciles de l'apprentissage), puis on fusionne deux classes voisines,
# une fusion à la fois, tant qu'une règle n'est pas respectée :
#   1. chaque classe a au moins PART_MIN des lignes ;
#   2. variables « monotones » : le taux de Y évolue dans un seul sens (celui des données, donné
#      par la première et la dernière classe) ; on fusionne la paire qui va dans le mauvais sens.
#      Le sens vient des DONNÉES, pas de l'hypothèse : les classes ne forcent aucun résultat, c'est
#      la règle de jugement qui compare ensuite ce sens au sens attendu ;
#   3. deux classes voisines dont les taux diffèrent de moins de ECART_MIN n'apportent rien : fusion ;
#   4. au plus MAX_CLASSES classes (lisibilité) : on fusionne les deux plus proches.
# Les classes sont fermées à droite : « ]0,5 ; 1,0] » contient 1,0 mais pas 0,5.
# Cette règle est la seule du script. Elle sert ici, à chaque coupure (B6, refaite sur l'apprentissage
# de la coupure), pour les retards (B9) et pour l'écart au Treasury (B12). Deux exceptions, écrites ici
# avant tout résultat, parce que la règle des PART_MIN y cache justement ce qu'on cherche :
#   H3  (B7.c) : la classe la plus haute de l'écart est coupée en deux à sa médiane (le plafond de la
#                courbe en S ne peut se voir que tout en haut) ;
#   H16 (B10)  : la classe la plus basse de l'écart est coupée en sous-classes avec les MÊMES règles
#                (decouper), sauf la règle 1 : chaque sous-classe doit avoir au moins PART_MIN_VERROU des
#                lignes d'apprentissage (le verrou ne peut se voir que tout en bas).
# PART_MIN, ECART_MIN, MAX_CLASSES, decouper, en_classes, etiquettes, v_cramer_classes : regles.py
# (la même règle des classes pour le bloc 3). L'exception propre à H16 reste ici :
PART_MIN_VERROU = 0.01       # exception de H16 (B10) : 1 % des lignes d'apprentissage par sous-classe


# Les fonctions de la règle des classes (decouper, en_classes, etiquettes, v_cramer_classes) : regles.py.
CLASSES = {}                 # bornes de chaque variable, apprises sur l'apprentissage (servent partout)
lignes_d, resume_d = [], []
for col, (nom, hyp, regle) in VARIABLES.items():
    x = table[col].to_numpy()[app]
    ok = ~np.isnan(x)
    bornes, n, s, sens = decouper(x[ok], y_app[ok], regle)
    CLASSES[col] = bornes
    taux = s / n
    noms_classes = etiquettes(bornes, col in ENTIERS)
    for k in range(len(n)):
        lignes_d.append({"variable": nom, "classe": noms_classes[k],
                         "borne_basse": bornes[k - 1] if k > 0 else -np.inf,
                         "borne_haute": bornes[k] if k < len(bornes) else np.inf,
                         "lignes": int(n[k]), "part_lignes": n[k] / n.sum(), "taux_Y": taux[k]})
    sens_obs = np.sign(np.diff(taux))
    resume_d.append({"variable": nom, "hypothese": hyp, "regle": regle,
                     "sens": "croissant" if sens > 0 else "décroissant",
                     "nb_classes": len(n),
                     "monotone": "oui" if (np.all(sens_obs >= 0) or np.all(sens_obs <= 0)) else "non",
                     "plus_petite_classe": n.min() / n.sum(),
                     "taux_min": taux.min(), "taux_max": taux.max(),
                     "v_cramer_classes": v_cramer_classes(n, s)})
b1d = pd.DataFrame(lignes_d).set_index("variable")
b1d_resume = pd.DataFrame(resume_d).set_index("variable")
ECART_MIN_TEXTE = fr(ECART_MIN * 100, 1)
print(f"\nB1.d Classes retenues (apprentissage ; règles : ≥ {pct(PART_MIN, 0)} des lignes, taux monotone si demandé, "
      f"écart ≥ {ECART_MIN_TEXTE} point entre voisines, {MAX_CLASSES} classes au plus) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b1d.round(4).to_string())
    print("\n     Résumé par variable :")
    print(b1d_resume.round(4).to_string())
enregistrer_csv(b1d.round(6), "B1d_classes.csv")
enregistrer_csv(b1d_resume.round(6), "B1d_resume.csv")

# Figure : taux de Y par classe retenue, une case par variable. La ligne en pointillé est le taux
# moyen de l'apprentissage : une classe au-dessus rembourse plus que la moyenne.
NB_COL_1D = -(-len(VARIABLES) // 2)                # deux lignes de cases, autant de colonnes qu'il faut
fig, axes = plt.subplots(2, NB_COL_1D, figsize=(4 * NB_COL_1D, 7.5))
for ax in axes.ravel()[len(VARIABLES):]:            # cases en trop (nombre impair de variables)
    ax.set_visible(False)
for ax, (col, (nom, hyp, regle)) in zip(axes.ravel(), VARIABLES.items()):
    d = b1d.loc[[nom]]
    rang_x = np.arange(len(d))
    ax.plot(rang_x, d["taux_Y"], color=BLEU, linewidth=2, marker="o", markersize=6)
    ax.axhline(y_app.mean(), color=ENCRE_2, linestyle="--", linewidth=1)
    ax.set_xticks(rang_x)
    ax.set_xticklabels(d["classe"], rotation=45, ha="right", fontsize=7)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(bottom=0)
    ax.set_title(f"{nom}\n({hyp}, {regle})", loc="left", fontsize=9, color=ENCRE)
axes[0, 0].set_ylabel("Taux de Y")
axes[1, 0].set_ylabel("Taux de Y")
fig.suptitle("Taux de Y par classe retenue, variables de taux (apprentissage)", x=0.01, ha="left",
             fontsize=12, color=ENCRE)
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte), PMMS ; {nombre(app.sum())} lignes "
         "d'apprentissage. Pointillé : taux moyen de Y.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B1d_figure_classes.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- B1.e  WoE et IV des variables de taux (sur les classes de B1.d) -----------------------
# Le WoE d'une classe compare sa part des lignes Y = 1 à sa part des lignes Y = 0 :
#   WoE = ln(part des Y = 1 / part des Y = 0) ; positif = la classe pèse plus chez les remboursements.
# L'IV résume la variable : IV = somme sur les classes de (part des Y = 1 − part des Y = 0) × WoE.
# Mêmes classes que B1.d (aucun nouveau découpage) ; les manquants forment une classe à part, comme au
# bloc 3 (C1.c). Calcul : woe_iv et force_iv de regles.py, la MÊME grille de l'IV que le bloc 3.
# Comme B1.b, B1.e DÉCRIT : il ne choisit pas les variables (choix écrit à l'avance, début de B2).
lignes_e, resume_e = [], []
for col, (nom, hyp, regle) in VARIABLES.items():
    x = table[col].to_numpy()[app]
    ok = ~np.isnan(x)
    code_x = en_classes(x[ok], CLASSES[col])
    nb = len(CLASSES[col]) + 1
    n = np.bincount(code_x, minlength=nb).astype(float)
    s = np.bincount(code_x, weights=y_app[ok], minlength=nb)
    noms_classes = etiquettes(CLASSES[col], col in ENTIERS)
    avec_manquants = (~ok).any()
    n_tout = np.r_[n, (~ok).sum()] if avec_manquants else n
    s_tout = np.r_[s, y_app[~ok].sum()] if avec_manquants else s
    noms_tout = noms_classes + (["manquant"] if avec_manquants else [])
    woe, iv = woe_iv(n_tout, s_tout)
    for k in range(len(n_tout)):
        lignes_e.append({"variable": nom, "classe": noms_tout[k], "lignes": int(n_tout[k]),
                         "part_lignes": n_tout[k] / n_tout.sum(), "taux_Y": s_tout[k] / n_tout[k],
                         "woe": woe[k]})
    resume_e.append({"variable": nom, "hypothese": hyp, "nb_classes": len(n_tout),
                     "part_manquants": (~ok).mean(), "iv": iv, "force_iv": force_iv(iv)})
b1e = pd.DataFrame(lignes_e).set_index("variable")
b1e_iv = pd.DataFrame(resume_e).set_index("variable").sort_values("iv", ascending=False)
print("\nB1.e WoE de chaque classe et IV de chaque variable de taux (apprentissage ; classes de B1.d) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b1e.round(4).to_string())
    print("\n     IV par variable (trié par IV) :")
    print(b1e_iv.round(4).to_string())
enregistrer_csv(b1e.round(6), "B1e_woe.csv")
enregistrer_csv(b1e_iv.round(6), "B1e_iv.csv")
print("    -> sorties/bloc2/B1a_univarie.csv, B1b_lien_avec_Y.csv, B1c_spearman.csv,"
      " B1c_paires_trop_liees.csv, B1c_figure_correlations.png, B1d_classes.csv, B1d_resume.csv,"
      " B1d_figure_classes.png, B1e_woe.csv, B1e_iv.csv")


# ---------------------------------------------------------------------------
# B2. Le découpage des données (apprentissage, test, hors temps)
# ---------------------------------------------------------------------------
# Les échantillons ont été créés en 0.b (B1 en avait besoin). Ici, on vérifie qu'ils sont bien faits :
#   B2.a ce que contient chaque échantillon (dates, lignes, prêts, taux de Y) ;
#   B2.b aucune fuite : aucun prêt à la fois en apprentissage et en test, aucune fenêtre Y de
#        l'apprentissage qui déborde sur le hors temps ;
#   B2.c le tirage 70 / 30 est bien respecté dans chaque génération ;
#   B2.d les échantillons se ressemblent-ils ? Comparaison des classes des variables des modèles
#        (indice de stabilité PSI), et taux de Y mois par mois (figure).

# Les variables des modèles, choisies AVANT les résultats avec un seul principe : pour chaque
# hypothèse, sa mesure la plus simple et la plus directe.
#   H5  l'ancienneté ; H2 l'écart du mois ; H14 la tendance sur 6 mois (assez longue pour couvrir le
#   délai d'un refinancement) ; H7 le nombre de mois favorables passés.
# Les autres variables de B1 ne sont pas oubliées, et leur sort est écrit ici :
#   jugées ailleurs, avec la même règle : les deux autres mesures de H7 (B8) ; l'écart d'il y a
#     3 mois, qui est le retard de 3 mois de H6 (B9, retards de 1 à 6 mois) ;
#   décrites seulement (B1) : l'écart maximum sur 6 mois (il résume les retards de 0 à 5 mois, jugés
#     un par un en B9) et la tendance sur 3 mois (même notion que la tendance sur 6 mois, sur une
#     fenêtre plus courte).
VARIABLES_RETENUES = ["anciennete", "ecart", "tendance_6", "occasions"]
# Variables de CONTRÔLE : toujours dans le modèle, sans hypothèse ni sens attendu. L'écart à
# l'origine (la prime payée à l'octroi) est lié à l'écart du mois et au profil de l'emprunteur :
# sans lui, une partie de son effet serait attribuée à l'écart (H2) ou à l'ancienneté (H5).
# CONTROLES = l'écart à l'origine : regles.py (repris par le bloc 3).
# Ce choix respecte-t-il les règles de B1 ? Si ce n'est pas le cas (par exemple avec les données de la
# finale), le script s'ARRÊTE et dit quelle règle est violée : on ne continue pas avec un choix qui
# contredit ses propres règles.
#   - pas plus de SEUIL_MANQUANTS de manquants (B1.a) ;
#   - pas deux variables des modèles trop liées entre elles (B1.c).
NOMS_MODELES = {NOMS[v] for v in VARIABLES_RETENUES + CONTROLES}
alertes = [f"{NOMS[v]} a plus de {pct(SEUIL_MANQUANTS, 0)} de manquants" for v in VARIABLES_RETENUES + CONTROLES
           if b1a.loc[NOMS[v], "manquants"] > SEUIL_MANQUANTS]
alertes += [f"{p['variable_1']} et {p['variable_2']} sont toutes deux dans les modèles "
            f"(Spearman {fr(p['spearman'], 2)})"
            for _, p in b1c.iterrows() if {p["variable_1"], p["variable_2"]} <= NOMS_MODELES]
assert not alertes, "Variables des modèles contraires aux règles de B1 : " + " ; ".join(alertes)
print("\nB2. Contrôle des variables des modèles : conformes aux règles de B1 (manquants, variables trop liées)")

# Classe de chaque ligne pour ces variables (0 = première classe), sur TOUTES les lignes, avec les
# bornes choisies sur l'apprentissage en B1.d (en_classes : arrête le script si une valeur manque).
for col in VARIABLES_RETENUES + CONTROLES:
    table["c_" + col] = en_classes(table[col].to_numpy(), CLASSES[col])


# --- B2.a  Ce que contient chaque échantillon -----------------------------------
lignes_2a = []
for k, nom in enumerate(NOMS_ECHANTILLONS):
    dans = echantillon == k
    lignes_2a.append({"echantillon": nom,
                      "premiere_date": int(vers_aaaamm(mois[dans].min())), "derniere_date": int(vers_aaaamm(mois[dans].max())),
                      "lignes": int(dans.sum()), "part_lignes": dans.mean(),
                      "prets": len(np.unique(pos[dans])), "taux_Y": Y[dans].mean()})
b2a = pd.DataFrame(lignes_2a).set_index("echantillon")
# Part de l'apprentissage et du test dans les lignes avant la mise de côté (doit être proche de 70 / 30).
app_ou_test = echantillon <= 1
print("\nB2.a Les échantillons :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b2a.round(4).to_string())
print(f"     Lignes {APP_TEXTE} : {pct((echantillon[app_ou_test] == 0).mean())} en apprentissage, "
      f"{pct((echantillon[app_ou_test] == 1).mean())} en test")
enregistrer_csv(b2a.round(5), "B2a_echantillons.csv")

# --- B2.b  Contrôles contre la fuite d'information ------------------------------
# 1. Aucun prêt n'a de lignes à la fois en apprentissage et en test.
prets_app = np.unique(pos[echantillon == 0])
prets_test = np.unique(pos[echantillon == 1])
communs = np.intersect1d(prets_app, prets_test)
# 2. La fenêtre de Y de la dernière date d'apprentissage (d + 1 à d + 12) se termine avant le hors temps.
fin_fenetre = mois[app_ou_test].max() + HORIZON
print("\nB2.b Contrôles contre la fuite d'information :")
print(f"     Prêts à la fois en apprentissage et en test : {len(communs)} (doit être 0)")
print(f"     Dernière date d'apprentissage : {vers_aaaamm(mois[app_ou_test].max())} ; sa fenêtre Y se termine en "
      f"{vers_aaaamm(fin_fenetre)} ; le hors temps commence en {vers_aaaamm(NUM_HORS_TEMPS)}")
assert len(communs) == 0
assert fin_fenetre < NUM_HORS_TEMPS

# --- B2.c  Le 70 / 30 dans chaque génération (prêts avec au moins une ligne avant la mise de côté) ---
gen_pret = prets["generation"].to_numpy()
gen_ligne = gen_pret[pos]                         # génération du prêt de chaque ligne
lignes_2c = []
for g in np.unique(gen_pret[np.r_[prets_app, prets_test]]):
    n_app = int((gen_pret[prets_app] == g).sum())
    n_test = int((gen_pret[prets_test] == g).sum())
    dans_gen = gen_ligne == g
    lignes_2c.append({"generation": int(g), "prets_apprentissage": n_app, "prets_test": n_test,
                      "part_apprentissage": n_app / (n_app + n_test),
                      "taux_Y_apprentissage": Y[dans_gen & (echantillon == 0)].mean(),
                      "taux_Y_test": Y[dans_gen & (echantillon == 1)].mean()})
b2c = pd.DataFrame(lignes_2c).set_index("generation")
print(f"\nB2.c Tirage 70 / 30 dans chaque génération (prêts ayant au moins une ligne en {APP_TEXTE}) :")
print(b2c.round(4).to_string())
enregistrer_csv(b2c.round(5), "B2c_tirage_par_generation.csv")


# --- B2.d  Les échantillons se ressemblent-ils ? ------------------------------------
# Pour chaque variable des modèles (hypothèses ET contrôle) : la part des lignes dans chaque classe, en
# apprentissage, en test et en hors temps. L'indice de stabilité (PSI) résume l'écart entre deux
# répartitions :
#   PSI = somme sur les classes de (part B − part A) × ln(part B / part A)
#   moins de PSI_STABLE : stable ; de PSI_STABLE à PSI_CHANGE : à surveiller ; au-delà : la population
#   a changé. Les mêmes seuils servent à tous les PSI du script (B15 pour le score, B17 pour la grille).
# PSI_STABLE, PSI_CHANGE, psi et lecture_psi : regles.py.
lignes_2d, resume_2d = [], []
for col in VARIABLES_RETENUES + CONTROLES:
    codes = table["c_" + col].to_numpy()
    noms_classes = etiquettes(CLASSES[col], col in ENTIERS)
    nb = len(noms_classes)
    parts, taux = {}, {}
    for k, nom in [(0, "apprentissage"), (1, "test"), (3, "hors temps")]:
        dans = echantillon == k
        n = np.bincount(codes[dans], minlength=nb)
        parts[nom] = n / n.sum()
        taux[nom] = np.bincount(codes[dans], weights=Y[dans], minlength=nb) / np.maximum(n, 1)
    for c in range(nb):
        lignes_2d.append({"variable": NOMS[col], "classe": noms_classes[c],
                          **{f"part_{e}": parts[e][c] for e in parts},
                          **{f"taux_Y_{e}": taux[e][c] for e in taux}})
    p_test = psi(parts["apprentissage"], parts["test"])
    p_ht = psi(parts["apprentissage"], parts["hors temps"])
    resume_2d.append({"variable": NOMS[col], "psi_test": p_test, "lecture_test": lecture_psi(p_test),
                      "psi_hors_temps": p_ht, "lecture_hors_temps": lecture_psi(p_ht)})
b2d = pd.DataFrame(lignes_2d).set_index("variable")
b2d_psi = pd.DataFrame(resume_2d).set_index("variable")
print("\nB2.d Répartition des lignes et taux de Y par classe, dans chaque échantillon :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b2d.round(4).to_string())
    print("\n     Indice de stabilité (PSI) par rapport à l'apprentissage :")
    print(b2d_psi.round(4).to_string())
enregistrer_csv(b2d.round(5), "B2d_classes_par_echantillon.csv")
enregistrer_csv(b2d_psi.round(5), "B2d_stabilite_psi.csv")

# Figure : taux de Y mois par mois (date d), pour chaque échantillon. La bande grise marque l'année mise
# de côté. Si les courbes apprentissage et test se superposent, le tirage est bon.
# PREMIER_MOIS, COULEURS_ECH et STYLES_ECH servent aussi aux figures et aux coupures qui suivent
# (B3, B6, B17) : définis une seule fois, ici.
PREMIER_MOIS = int(mois.min())                     # premier mois des dates d, en numéro de mois
COULEURS_ECH = {0: BLEU, 1: ORANGE, 3: VERT}       # apprentissage, test, hors temps
STYLES_ECH = {0: "-", 1: "--", 3: "-"}
fig, ax = plt.subplots(figsize=(11, 4.8))
for k in (0, 1, 3):
    dans = echantillon == k
    n = np.bincount(mois[dans] - PREMIER_MOIS)
    s = np.bincount(mois[dans] - PREMIER_MOIS, weights=Y[dans])
    garder = n > 0
    numeros = np.flatnonzero(garder) + PREMIER_MOIS
    dates = pd.to_datetime([f"{a}-{m:02d}-01" for a, m in zip(numeros // 12, numeros % 12 + 1)])
    ax.plot(dates, s[garder] / n[garder], color=COULEURS_ECH[k], linestyle=STYLES_ECH[k], linewidth=2,
            label=NOMS_ECHANTILLONS[k])
ax.axvspan(DATE_MISE, DATE_HT, color=GRILLE, alpha=0.8, linewidth=0)
ax.text(DATE_MISE + (DATE_HT - DATE_MISE) / 2, 0.005, f"{MISE_TEXTE}\nnon utilisée", ha="center", va="bottom", fontsize=8,
        color=ENCRE_2)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_ylim(bottom=0)
ax.set_ylabel("Taux de Y (remboursé dans les 12 mois)")
ax.legend(frameon=False, loc="upper left")
ax.set_title("Taux de Y mois par mois, selon l'échantillon", loc="left", fontsize=11, color=ENCRE)
fig.text(0.01, -0.02, "Source : Freddie Mac (extrait Deloitte). Apprentissage et test : mêmes dates, "
         "prêts différents (70 / 30).", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B2d_figure_taux_par_mois.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc2/B2a_echantillons.csv, B2c_tirage_par_generation.csv,"
      " B2d_classes_par_echantillon.csv, B2d_stabilite_psi.csv, B2d_figure_taux_par_mois.png")
# Les lignes de chaque échantillon, pour toutes les parties qui suivent.
MASQUES = {"apprentissage": echantillon == 0, "test": echantillon == 1, "hors temps": echantillon == 3}
# ===========================================================================
# PARTIE B — CONSTRUIRE LES MODÈLES CANDIDATS, SUR L'APPRENTISSAGE SEUL (B3 à B5)
# ===========================================================================


# ---------------------------------------------------------------------------
# B3. Le benchmark : le taux historique de Y selon l'âge du prêt
# ---------------------------------------------------------------------------
# C'est la pratique simple des banques, et le repère que nos modèles devront battre :
#   « un prêt de n mois est remboursé dans l'année avec la probabilité observée par le passé
#     sur les prêts de n mois ».
# On calcule ce taux sur l'APPRENTISSAGE seul, mois d'ancienneté par mois d'ancienneté, puis on
# l'applique tel quel à chaque ligne (prévision). Rien d'autre n'entre : ni le taux, ni la date.
# On l'évalue sur le test (autres prêts, même époque) et sur le hors temps.
# On montre aussi le repère le plus simple de tous : un taux unique pour tout le monde.
# B3 DÉCRIT le benchmark et définit les mesures de performance. Il ne juge pas H1 : H1 (« le passé
# suffit » : le benchmark prévoit-il mieux que le taux unique ?) est jugée en B7.d, avec la règle de
# jugement de la partie 0 (comparaison de deux modèles : le taux unique, puis le benchmark).
#   B3.a la table du benchmark (taux de Y par ancienneté) ;
#   B3.b ses performances : AUC, Gini, score de Brier, log-loss, calibration ;
#   B3.c année par année : le taux prévu suit-il les vagues de remboursement ?
#   Figure B3 : la courbe par ancienneté dans chaque échantillon, et prévu contre observé mois par mois.

# --- Les mesures de performance : définies UNE fois, ici, et utilisées par tout le script -----------

# comptes_par_score, auc, paires_concordantes, courbe_cap, log_loss, numero_de_part,
# erreur_calibration, mesures : regles.py (les mêmes mesures pour le bloc 3).


# --- B3.a  La table du benchmark --------------------------------------------------
# Au-delà d'un certain âge, il y a trop peu de lignes d'apprentissage pour un taux fiable (et le hors
# temps contient des prêts plus vieux que tous ceux de l'apprentissage). On regroupe donc tous les âges
# à partir de AGE_MAX, le dernier âge qui compte encore au moins SEUIL_SEGMENT remboursements dans
# l'apprentissage : la même règle qu'un segment (cadre.py).
# dans_bornes et TEXTE_NIVEAU : regles.py.


# table_benchmark : regles.py (section 16), la même pour le bloc 3.


anc = table["anciennete"].to_numpy().astype(np.int64)
AGE_MAX, n_b3, taux_par_age = table_benchmark(anc[app], y_app)
age = np.minimum(anc, AGE_MAX)                                   # âge plafonné, pour toutes les lignes
assert (n_b3[1:] > 0).all()                                      # chaque âge de 1 à AGE_MAX est observé

# Toutes les prévisions de PREVISIONS sont stockées en float32 (deux fois moins de mémoire, sur des
# dizaines de millions de lignes) ; mesures les recalcule en float64. Une même prévision donne donc
# exactement les mêmes mesures partout (ici, dans les verdicts, en B14 et B15).
prevu_benchmark = taux_par_age[age].astype(np.float32)          # prévision du benchmark, chaque ligne
prevu_constant = np.full(len(Y), y_app.mean(), dtype=np.float32)  # repère le plus simple : un taux unique
PREVISIONS = {"taux unique": prevu_constant, "benchmark (ancienneté)": prevu_benchmark}  # complété en B4, B5

b3a = pd.DataFrame({"anciennete": np.arange(1, AGE_MAX + 1), "lignes_apprentissage": n_b3[1:],
                    "taux_Y_benchmark": taux_par_age[1:]}).set_index("anciennete")
b3a.index = [str(a) if a < AGE_MAX else f"{AGE_MAX} et plus" for a in b3a.index]
b3a.index.name = "anciennete"
print(f"\nB3.a Benchmark : taux de Y de l'apprentissage par mois d'ancienneté (1 à {AGE_MAX} ; "
      f"les âges de {AGE_MAX} mois et plus sont regroupés) :")
# Affichage résumé : un âge sur six (le CSV contient tous les âges).
print(b3a.iloc[[i for i in range(len(b3a)) if i % 6 == 0 or i == len(b3a) - 1]].round(4).to_string())
bas = int(np.argmin(taux_par_age[1:]) + 1)
haut = int(np.argmax(taux_par_age[1:]) + 1)
print(f"     Plus bas : {pct(taux_par_age[bas])} à {bas} mois ; plus haut : {pct(taux_par_age[haut])} à {haut} mois")
enregistrer_csv(b3a.round(5), "B3a_benchmark_par_anciennete.csv")

# --- B3.b  Performances, dans chaque échantillon --------------------------------
lignes_3b = []
for k, nom_ech in [(0, "apprentissage"), (1, "test"), (3, "hors temps")]:
    dans = echantillon == k
    for nom_mod in PREVISIONS:
        lignes_3b.append({"echantillon": nom_ech, "modele": nom_mod,
                          **mesures(PREVISIONS[nom_mod][dans], Y[dans])})
b3b = pd.DataFrame(lignes_3b).set_index(["echantillon", "modele"])
print("\nB3.b Performances (AUC : 0,5 = hasard, 1 = parfait ; Gini = 2 × AUC − 1 ; Brier et log-loss : plus petit"
      " = mieux ; prevu_sur_observe : 1 = bon niveau ; erreur_calibration en points de %) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b3b.round(4).to_string())
enregistrer_csv(b3b.round(5), "B3b_performances.csv")

# --- B3.c  Année par année : prévu contre observé ---------------------------------
# Le benchmark donne presque le même taux chaque année (seul le mélange des âges change). On regarde
# s'il suit les vagues de remboursement, années hautes comme années basses. Lignes de test et de hors
# temps : jamais utilisées pour construire le benchmark.
evalue = MASQUES["test"] | MASQUES["hors temps"]
annee = (mois // 12)[evalue]
b3c = (pd.DataFrame({"annee": annee, "observe": Y[evalue], "prevu": prevu_benchmark[evalue].astype(float)})
       .groupby("annee").agg(lignes=("observe", "size"), taux_Y_observe=("observe", "mean"),
                             taux_Y_prevu=("prevu", "mean")))
b3c["ecart_points"] = (b3c["taux_Y_prevu"] - b3c["taux_Y_observe"]) * 100
b3c["prevu_sur_observe"] = b3c["taux_Y_prevu"] / b3c["taux_Y_observe"]
print(f"\nB3.c Année par année (test pour {APP_TEXTE}, hors temps pour {HT_TEXTE}) :")
print(b3c.round(4).to_string())
print(f"     Erreur moyenne en valeur absolue : {fr(b3c['ecart_points'].abs().mean(), 1)} points ; "
      f"plus grande : {fr(b3c['ecart_points'].abs().max(), 1)} points ({b3c['ecart_points'].abs().idxmax()})")
enregistrer_csv(b3c.round(5), "B3c_prevu_observe_par_annee.csv")

# --- Figure B3 ----------------------------------------------------------------------
# À gauche : taux de Y selon l'ancienneté, observé dans chaque échantillon. La courbe d'apprentissage
#            EST le benchmark ; si celle du hors temps est beaucoup plus basse, le passé ne suffit pas.
# À droite : mois par mois, taux observé contre taux prévu par le benchmark (test puis hors temps).
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
for k, nom_ech in [(0, "apprentissage = benchmark"), (1, "test"), (3, "hors temps")]:
    dans = echantillon == k
    n = np.bincount(age[dans], minlength=AGE_MAX + 1)[1:]
    s = np.bincount(age[dans], weights=Y[dans], minlength=AGE_MAX + 1)[1:]
    garder = s >= SEUIL_SEGMENT                                  # âges assez peuplés (règle d'un segment)
    ax1.plot(np.arange(1, AGE_MAX + 1)[garder], (s / np.maximum(n, 1))[garder], color=COULEURS_ECH[k],
             linestyle=STYLES_ECH[k], linewidth=2, label=nom_ech)
ax1.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax1.set_ylim(bottom=0)
ax1.set_xlabel("Ancienneté du prêt (mois)")
ax1.set_ylabel("Taux de Y (remboursé dans les 12 mois)")
ax1.legend(frameon=False, loc="upper right")
ax1.set_title("Taux de Y selon l'âge du prêt", loc="left", fontsize=11, color=ENCRE)

m = mois[evalue]
n = np.bincount(m - PREMIER_MOIS)
garder = n > 0
obs = np.bincount(m - PREMIER_MOIS, weights=Y[evalue])[garder] / n[garder]
prv = np.bincount(m - PREMIER_MOIS, weights=prevu_benchmark[evalue])[garder] / n[garder]
numeros = np.flatnonzero(garder) + PREMIER_MOIS
dates = pd.to_datetime([f"{a}-{mm:02d}-01" for a, mm in zip(numeros // 12, numeros % 12 + 1)])
coupure = numeros < NUM_MISE_DE_COTE                             # pas de trait à travers l'année mise de côté
for partie in (coupure, ~coupure):
    ax2.plot(dates[partie], obs[partie], color=ENCRE, linewidth=2,
             label="observé" if partie is coupure else None)
    ax2.plot(dates[partie], prv[partie], color=BLEU, linestyle="--", linewidth=2,
             label="prévu par le benchmark" if partie is coupure else None)
ax2.axvspan(DATE_MISE, DATE_HT, color=GRILLE, alpha=0.8, linewidth=0)
ax2.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax2.set_ylim(bottom=0)
ax2.legend(frameon=False, loc="upper left")
ax2.set_title("Prévu contre observé, mois par mois (test puis hors temps)", loc="left", fontsize=11,
              color=ENCRE)
fig.text(0.01, -0.02, "Source : Freddie Mac (extrait Deloitte). Benchmark : taux de Y de l'apprentissage "
         f"par mois d'ancienneté ({AGE_MAX} mois et plus regroupés).", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B3_figure_benchmark.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc2/B3a_benchmark_par_anciennete.csv, B3b_performances.csv,"
      " B3c_prevu_observe_par_annee.csv, B3_figure_benchmark.png")
# ---------------------------------------------------------------------------
# B4. Modèle 1 : la régression logistique sur classes, construite pas à pas
# ---------------------------------------------------------------------------
# Le modèle : log(p / (1 − p)) = constante + un coefficient par classe de chaque variable retenue.
# La première classe de chaque variable sert de référence (coefficient 0) : un coefficient se lit
# donc « par rapport à la première classe ». exp(coefficient) = rapport des cotes (odds ratio) :
# 1,5 veut dire une cote de remboursement 1,5 fois plus forte que dans la classe de référence.
#
# B4 fait deux choses, dans cet ordre :
#   1. il écrit, UNE fois, les fonctions de LA RÈGLE DE JUGEMENT (partie 0). Toutes les hypothèses,
#      de B7 à B11, sont jugées avec elles, et seulement avec elles :
#        lecture_effet / effet_variable : le contrôle 1 pour une variable (dernière classe contre la
#                                         première, erreurs groupées par prêt, seuil Z_5_POUR_CENT) ;
#        effet_deux_modeles             : le contrôle 1 pour deux modèles (sur le test) ;
#        prevision_amelioree / prevision_et_calibration : le contrôle 2 ;
#        verdict_hypothese              : le verdict, à partir des trois contrôles ;
#        juger_variable, juger_deux_modeles : la règle entière, pour une variable ou deux modèles ;
#        lecture_verrou, meilleur_verdict   : les deux cas particuliers écrits en partie 0 (H16, H6).
#      Les seuils (GAIN_AUC_MIN, Z_5_POUR_CENT, RISQUE, COEF_MAX, ANNEES_STABLES_MIN, PARTS_CALIBRATION)
#      et les sens attendus (SENS_ATTENDU) viennent de la partie 0 ; aucune partie ne les redéfinit.
#   2. il construit la régression pas à pas, puis le modèle de base.
#
# Construction pas à pas (sélection ascendante), sur l'apprentissage :
#   point de départ : l'ancienneté seule (l'information du benchmark, mise en classes), plus le contrôle ;
#   à chaque étape, on essaie d'ajouter chacune des variables restantes ; une variable n'est
#   ACCEPTÉE que si elle passe les deux premiers contrôles de la règle de jugement, avec les MÊMES
#   fonctions que les verdicts, mais sur le test au lieu du hors temps (le hors temps ne doit pas servir
#   à construire le modèle) :
#     1. effet « attendu » : le coefficient de sa dernière classe contre la première est significatif à
#        5 % (erreurs GROUPÉES PAR PRÊT : les dizaines de lignes d'un même prêt ne sont pas autant
#        d'informations indépendantes ; sans ce groupement, les p-valeurs seraient bien trop optimistes)
#        et du sens attendu ;
#     2. prévision améliorée sur le TEST : l'AUC monte d'au moins GAIN_AUC_MIN, le score de Brier
#        baisse et la log-loss baisse. L'AUC seule ne regarde que l'ordre des prêts ; le Brier et la
#        log-loss vérifient aussi que chaque probabilité prévue est plus juste.
#   Parmi les variables acceptées, on ajoute celle qui améliore le plus la vraisemblance de
#   l'apprentissage ; on recommence jusqu'à ce qu'aucune ne passe.
#   La calibration du test n'entre pas dans la sélection : le test a les mêmes dates que
#   l'apprentissage, donc tout modèle y est presque parfaitement calibré (elle compte dans les
#   verdicts, sur le hors temps). Le test de Wald de tous les coefficients d'une variable est affiché
#   pour information ; il ne décide rien.
# Le hors temps n'intervient pas dans ces choix : on affiche seulement ses mesures, pour information.
# La sélection n'est pas un verdict (partie 0) : elle construit un modèle.
#
# Astuce de calcul : avec des variables en classes, toutes les lignes d'une même combinaison de
# classes ont la même prévision. On estime donc le modèle sur ces combinaisons (quelques centaines),
# pondérées par leur nombre de lignes et de Y = 1 : c'est EXACTEMENT la même régression que sur les
# millions de lignes d'apprentissage, mais en une fraction de seconde. Les erreurs groupées, elles,
# sont calculées prêt par prêt.
#   B4.a le journal de la sélection pas à pas ;
#   B4.b les coefficients du modèle issu de la sélection ;
#   B4.c ses performances, comparées aux deux repères de B3 ;
#   Figure B4 : les rapports des cotes par classe, avec leur intervalle de confiance à 95 %.
#   Puis le modèle de base, point de comparaison de toute la suite.
NB_CLASSES = {col: len(etiquettes(CLASSES[col], col in ENTIERS)) for col in VARIABLES_RETENUES + CONTROLES}
CODES = {col: table["c_" + col].to_numpy() for col in VARIABLES_RETENUES + CONTROLES}   # classe de chaque ligne

# Les prêts de l'apprentissage, numérotés 0, 1, 2… (pour grouper les erreurs par prêt).
_, pret_app = np.unique(pos[app], return_inverse=True)
NB_PRETS_APP = int(pret_app.max()) + 1
y_test = Y[MASQUES["test"]]
y_ht = Y[MASQUES["hors temps"]]
annee_ligne = mois // 12                           # année de la date d de chaque ligne (contrôle 3)


# Variables CONTINUES (H19, la pente de la courbe des taux, B11) : au lieu d'une colonne par classe, une
# seule colonne, la valeur elle-même (un coefficient = l'effet d'un point). Pour garder le calcul sur les
# combinaisons, une telle variable est rangée comme les autres dans CODES (un code par valeur distincte)
# et VALEURS[v][code] redonne sa valeur. Pourquoi ? La pente du hors temps peut sortir de tout ce que
# l'apprentissage a vu : en classes, elle tomberait toute dans la classe la plus basse ou la plus haute ;
# en continu, son effet se prolonge en ligne droite. Les autres variables restent en classes.
VALEURS = {}


# La régression sur classes (colonnes, ajuster, predire_lineaire, prevoir, notes_modele, auc_modele) et le
# jugement d'une variable (lire_effet, juger_variable, modeles_compares) : la classe Regressions de
# regles.py, la MÊME pour le bloc 3. On lui donne les données du bloc 2 (ses dictionnaires, pas des copies :
# une variable ajoutée plus loin à CODES, NB_CLASSES, VALEURS, SENS_ATTENDU ou NOMS y est vue).
R = Regressions(Y, pos, echantillon, annee_ligne, CODES, NB_CLASSES, VALEURS, SENS_ATTENDU, NOMS,
                APP_TEXTE, HT_TEXTE)
colonnes, ajuster, predire_lineaire, prevoir = R.colonnes, R.ajuster, R.predire_lineaire, R.prevoir
notes_modele, auc_modele = R.notes_modele, R.auc_modele
lire_effet, juger_variable, modeles_compares = R.lire_effet, R.juger_variable, R.modeles_compares


# ===========================================================================================
# LA RÈGLE DE JUGEMENT, en fonctions (texte : partie 0). Écrite une fois, ici ; utilisée partout.
# ===========================================================================================

# --- Contrôle 1, une variable : l'effet ----------------------------------------------------

# lecture_effet, effet_variable, tester_variable, gains, prevision_amelioree,
# prevision_et_calibration, effet_deux_modeles, ORDRE_VERDICTS, verdict_hypothese : regles.py.

LIEU_VARIABLE = f"l'apprentissage ({APP_TEXTE})"
LIEU_DEUX_MODELES = f"le test ({APP_TEXTE})"


# lire_effet (contrôle 3, une variable : l'effet année par année) et juger_variable (la règle entière,
# pour une variable) : regles.py, classe Regressions.


# --- La règle entière, pour deux modèles (H1, H3) -------------------------------------------------

def juger_deux_modeles(code_h, enonce, source, nom_ref, nom_nouveau, effet=None, raison_effet=None,
                       lieu_effet=None):
    """La règle de jugement entière quand l'hypothèse compare deux modèles : le modèle de référence
    (nom_ref) et le nouveau (nom_nouveau), deux clés de PREVISIONS.
      contrôle 1 : sur le test, effet_deux_modeles ; sauf si l'effet est donné (effet : H3, dont
                   l'effet est la forme de la courbe, partie 0 ; raison_effet l'explique, lieu_effet
                   dit où il a été lu) ;
      contrôle 2 : sur le hors temps, le nouveau améliore la prévision ET la calibration ;
      contrôle 3 : la prévision est améliorée au moins ANNEES_STABLES_MIN années du hors temps.
    Renvoie la ligne du tableau des verdicts et les lignes « année par année »."""
    ref, nouveau = PREVISIONS[nom_ref], PREVISIONS[nom_nouveau]
    notes = {e: (mesures(ref[MASQUES[e]], Y[MASQUES[e]]), mesures(nouveau[MASQUES[e]], Y[MASQUES[e]]))
             for e in ("test", "hors temps")}
    g_t, g_h = gains(*notes["test"]), gains(*notes["hors temps"])
    lecture = effet_deux_modeles(g_t) if effet is None else effet
    prevision_ok, calibration_ok = prevision_et_calibration(g_h)
    annees = []
    for a in np.unique(annee_ligne[MASQUES["hors temps"]]):
        d = MASQUES["hors temps"] & (annee_ligne == a)
        g_a = gains(mesures(ref[d], Y[d]), mesures(nouveau[d], Y[d]))
        annees.append({"hypothese": code_h, "annee": int(a), **g_a,
                       "prevision_amelioree": prevision_amelioree(g_a)})
    nb_ht = sum(l["prevision_amelioree"] for l in annees)
    verdict, raison = verdict_hypothese(lecture, prevision_ok, calibration_ok, nb_ht >= ANNEES_STABLES_MIN,
                                        LIEU_DEUX_MODELES if effet is None else lieu_effet, HT_TEXTE)
    if raison_effet:
        raison = f"{raison} ({raison_effet})"
    ligne = {"hypothese": code_h, "enonce": enonce, "source": source,
             "variable": f"{nom_nouveau} contre {nom_ref}", "effet": lecture,
             "annees_prevision_amelioree_hors_temps": f"{nb_ht} / {len(annees)}",
             **{c + "_test": val for c, val in g_t.items()},
             **{c + "_hors_temps": val for c, val in g_h.items()},
             "prevu_sur_observe_hors_temps_ref": notes["hors temps"][0]["prevu_sur_observe"],
             "prevu_sur_observe_hors_temps_nouveau": notes["hors temps"][1]["prevu_sur_observe"],
             "verdict": verdict, "raison": raison}
    return ligne, annees


# --- Les deux cas particuliers écrits en partie 0 -------------------------------------------------

def lecture_verrou(modele, idx):
    """Contrôle 1 de H16 (partie 0). idx : les colonnes des sous-classes du verrou dans le modèle, de la
    plus basse (écart le plus négatif) à la plus haute ; la référence est la classe de coefficient 0.
      « contraire »        : une sous-classe rembourse significativement PLUS que la référence ;
      « attendu »          : CHAQUE sous-classe rembourse significativement moins que la référence
                             ET significativement moins que la sous-classe juste au-dessus d'elle
                             (pour la plus haute, la classe au-dessus est la référence) ;
      « non significatif » : sinon (y compris un calcul impossible).
    Tests à 5 % (Z_5_POUR_CENT), erreurs groupées par prêt ; l'écart-type d'une différence de deux
    coefficients tient compte de leur covariance."""
    b = modele["beta"][idx]
    V = modele["var_groupee"][np.ix_(idx, idx)]
    if not (np.isfinite(b).all() and np.isfinite(V).all()):
        return "non significatif"
    et = np.sqrt(np.diag(V))
    z_ref = b / et
    if (z_ref >= Z_5_POUR_CENT).any():
        return "contraire"
    sous_ref = bool((z_ref <= -Z_5_POUR_CENT).all())
    k = np.arange(len(idx) - 1)
    diff = b[k] - b[k + 1]                                       # sous-classe moins celle au-dessus
    et_diff = np.sqrt(np.diag(V)[k] + np.diag(V)[k + 1] - 2 * V[k, k + 1])
    sous_voisine = bool((diff / et_diff <= -Z_5_POUR_CENT).all())
    return "attendu" if sous_ref and sous_voisine else "non significatif"


def meilleur_verdict(lignes):
    """H6 (partie 0) : chacun des retards passe la règle ; H6 prend la ligne au meilleur verdict
    (ORDRE_VERDICTS). À verdict égal, la première ligne (le retard le plus court)."""
    return min(lignes, key=lambda l: ORDRE_VERDICTS.index(l["verdict"]))


# --- B4.a  La sélection pas à pas ---------------------------------------------------
journal = []
modele = ajuster(["anciennete"] + CONTROLES)       # l'écart à l'origine (contrôle) est là dès le départ
notes_t, notes_h = notes_modele(modele, 1, y_test), notes_modele(modele, 3, y_ht)
journal.append({"etape": 0, "variable_essayee": NOMS["anciennete"],
                "hypothese": VARIABLES["anciennete"][1], **tester_variable(modele, "anciennete", SENS_ATTENDU["anciennete"]),
                "gain_log_vraisemblance": np.nan,
                "auc_test": notes_t["auc"], "gain_auc_test": np.nan,
                "brier_test": notes_t["brier"], "gain_brier_test": np.nan,
                "log_loss_test": notes_t["log_loss"], "gain_log_loss_test": np.nan,
                "auc_hors_temps": notes_h["auc"], "brier_hors_temps": notes_h["brier"],
                "decision": "point de départ"})
restantes = [v for v in VARIABLES_RETENUES if v != "anciennete"]
etape = 0
while restantes:
    etape += 1
    essais = []
    for v in restantes:
        m = ajuster(modele["variables"] + [v])
        t = tester_variable(m, v, SENS_ATTENDU[v])
        n_t, n_h = notes_modele(m, 1, y_test), notes_modele(m, 3, y_ht)
        g = gains(notes_t, n_t)                                   # gains sur le TEST
        essais.append((v, m, {"etape": etape, "variable_essayee": NOMS[v], "hypothese": VARIABLES[v][1],
                              **t, "gain_log_vraisemblance": m["log_vrais"] - modele["log_vrais"],
                              "auc_test": n_t["auc"], "gain_auc_test": g["gain_auc"],
                              "brier_test": n_t["brier"], "gain_brier_test": g["gain_brier"],
                              "log_loss_test": n_t["log_loss"], "gain_log_loss_test": g["gain_log_loss"],
                              "auc_hors_temps": n_h["auc"], "brier_hors_temps": n_h["brier"],
                              "prevision_amelioree": prevision_amelioree(g)}))
    # Acceptée : contrôle 1 (effet attendu) ET contrôle 2 sur le test (prévision améliorée).
    acceptees = [e for e in essais if e[2]["effet"] == "attendu" and e[2]["prevision_amelioree"]]
    choisie = max(acceptees, key=lambda e: e[2]["gain_log_vraisemblance"])[0] if acceptees else None
    for v, m, ligne in essais:
        raisons = [r for r, ok in [(f"effet {ligne['effet']}", ligne["effet"] == "attendu"),
                                   (f"AUC du test + moins de {GAIN_AUC_TEXTE}",
                                    ligne["gain_auc_test"] >= GAIN_AUC_MIN),
                                   ("Brier du test pas meilleur", ligne["gain_brier_test"] > 0),
                                   ("log-loss du test pas meilleure", ligne["gain_log_loss_test"] > 0)]
                   if not ok]
        ligne["decision"] = ("AJOUTÉE" if v == choisie else
                             ("refusée : " + ", ".join(raisons)) if raisons else "acceptable, une autre gagne plus")
        del ligne["prevision_amelioree"]                          # déjà résumé dans la décision
        journal.append(ligne)
    if choisie is None:
        break
    modele = next(m for v, m, _ in essais if v == choisie)
    notes_t = notes_modele(modele, 1, y_test)
    restantes.remove(choisie)

b4a = pd.DataFrame(journal).set_index(["etape", "variable_essayee"])
print(f"\nB4.a Sélection pas à pas (acceptée si l'effet est attendu : dernière classe contre la première, "
      f"significative à {pct(RISQUE, 0)} avec erreurs groupées par prêt et du sens attendu ; et si, sur le test, "
      f"l'AUC monte de {GAIN_AUC_TEXTE} au moins et le Brier et la log-loss baissent) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
    print(b4a.round(4).to_string())
print(f"     Modèle issu de la sélection pas à pas (le choix final se fait sur les coupures d'avant le hors "
      f"temps, en B14) : {', '.join(NOMS[v] for v in modele['variables'])} "
      f"({len(modele['colonnes'])} paramètres, {modele['cellules']} combinaisons de classes)")
enregistrer_csv(b4a.round(6), "B4a_selection_pas_a_pas.csv")

# --- B4.b  Les coefficients du modèle sélectionné -------------------------------------
lignes_4b = []
et_modele = np.sqrt(np.diag(modele["var_modele"]))
et_groupee = np.sqrt(np.diag(modele["var_groupee"]))
for j, (v, k) in enumerate(modele["colonnes"]):
    b = modele["beta"][j]
    if v == "constante":
        nom_v, nom_c = "Constante", "—"
    else:
        nom_v, nom_c = NOMS[v], etiquettes(CLASSES[v], v in ENTIERS)[k]
    lignes_4b.append({"variable": nom_v, "classe": nom_c, "coefficient": b,
                      "ecart_type_modele": et_modele[j], "ecart_type_groupe": et_groupee[j],
                      "z_groupe": b / et_groupee[j],
                      "p_groupee": float(2 * stats.norm.sf(abs(b / et_groupee[j]))),
                      "odds_ratio": np.exp(b), "or_bas_95": np.exp(b - Z_5_POUR_CENT * et_groupee[j]),
                      "or_haut_95": np.exp(b + Z_5_POUR_CENT * et_groupee[j])})
b4b = pd.DataFrame(lignes_4b).set_index("variable")
print("\nB4.b Coefficients du modèle sélectionné (référence = première classe de chaque variable ; "
      "odds_ratio = exp(coefficient) ; intervalles avec erreurs groupées par prêt) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b4b.round(4).to_string())
print(f"     Les erreurs groupées sont en moyenne {fr(np.mean(et_groupee / et_modele), 1)}"
      + " fois plus grandes que les erreurs « naïves » (lignes supposées indépendantes)")
enregistrer_csv(b4b.round(6), "B4b_coefficients.csv")

# --- B4.c  Performances, comparées aux repères de B3 ----------------------------------
TOUTES = np.ones(len(Y), dtype=bool)
PREVISIONS["régression logistique"] = prevoir(modele, TOUTES)
lignes_4c = []
for k, nom_ech in [(0, "apprentissage"), (1, "test"), (3, "hors temps")]:
    dans = echantillon == k
    for nom_mod in PREVISIONS:
        lignes_4c.append({"echantillon": nom_ech, "modele": nom_mod,
                          **mesures(PREVISIONS[nom_mod][dans], Y[dans])})
b4c = pd.DataFrame(lignes_4c).set_index(["echantillon", "modele"])
print("\nB4.c Performances, comparées aux repères de B3 :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b4c.round(4).to_string())
enregistrer_csv(b4c.round(6), "B4c_performances.csv")

# --- Figure B4 : un panneau par variable du modèle sélectionné-----------------------
variables_finales = modele["variables"]
fig, axes = plt.subplots(1, len(variables_finales), figsize=(3.6 * len(variables_finales), 4.2),
                         sharey=True, squeeze=False)
for ax, v in zip(axes[0], variables_finales):
    lignes_v = b4b[b4b.index == NOMS[v]]
    noms_c = etiquettes(CLASSES[v], v in ENTIERS)
    oddr = np.r_[1.0, lignes_v["odds_ratio"].to_numpy()]
    bas = np.r_[1.0, lignes_v["or_bas_95"].to_numpy()]
    haut = np.r_[1.0, lignes_v["or_haut_95"].to_numpy()]
    x = np.arange(len(noms_c))
    ax.axhline(1, color=ENCRE_2, linewidth=1, linestyle=":")
    ax.vlines(x, bas, haut, color=BLEU, linewidth=2)
    ax.plot(x, oddr, "o-", color=BLEU, markersize=6, linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(noms_c, rotation=45, ha="right", fontsize=8)
    ax.set_title(f"{NOMS[v]}\n({VARIABLES[v][1]})", loc="left", fontsize=10, color=ENCRE)
axes[0][0].set_ylabel("Rapport des cotes (1 = classe de référence)")
fig.suptitle("Régression logistique : effet de chaque classe, à autres variables égales", x=0.01,
             ha="left", fontsize=12, color=ENCRE)
fig.text(0.01, -0.03, "Source : Freddie Mac (extrait Deloitte), PMMS ; apprentissage. Point : rapport des cotes ; "
         "trait : intervalle de confiance à 95 % (erreurs groupées par prêt).", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B4_figure_coefficients.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc2/B4a_selection_pas_a_pas.csv, B4b_coefficients.csv, B4c_performances.csv,"
      " B4_figure_coefficients.png")

# --- Le modèle de base -----------------------------------------------------------------------------
# Ancienneté + écart (H5 + H2), plus l'écart à l'origine en contrôle. Il est fixé À L'AVANCE, et ne
# dépend pas du résultat de la sélection pas à pas : c'est le mécanisme le plus simple du refinancement
# (l'âge du prêt et le gain à refinancer). C'est le point de comparaison de toutes les parties qui
# suivent (juger_variable) : on l'estime une seule fois, ici, avec ses mesures sur le test et le hors
# temps (NOTES_BASE) et sa prévision pour chaque ligne.
# BASE_MODELE = ancienneté + écart + CONTROLES : regles.py (repris par le bloc 3).
# Ce que compare chaque hypothèse portée par une variable, écrit ICI, une fois, avant tout résultat :
# les verdicts (B7) et les coupures (B6) font exactement les mêmes comparaisons.
VARIABLE_HYPOTHESE = {"H2": "ecart", "H5": "anciennete", "H14": "tendance_6", "H7": "occasions"}
# H1 compare deux modèles : le taux unique (référence), puis le benchmark.
MODELES_H1 = ("taux unique", "benchmark (ancienneté)")
# Noms courts, pour nommer une régression par ses variables (« régression (ancienneté + écart + origine) »).
NOMS_COURTS = {"anciennete": "ancienneté", "ecart": "écart", "tendance_6": "tendance",
               "occasions": "occasions", "ecart_origine": "origine"}


def nom_regression(variables):
    """Le nom d'une régression, construit à partir de ses variables : le même partout (PREVISIONS, B6, B14)."""
    return "régression (" + " + ".join(NOMS_COURTS.get(v, NOMS.get(v, v)) for v in variables) + ")"


# modeles_compares : regles.py, classe Regressions (les deux régressions que compare une hypothèse).


modele_ae, NOTES_BASE = R.fixer_base(BASE_MODELE)   # mesures sur le test (1) et le hors temps (3)
NOM_BASE = nom_regression(BASE_MODELE)
PREVISIONS[NOM_BASE] = prevoir(modele_ae, TOUTES)


# ---------------------------------------------------------------------------
# B5. Modèle 2 : le machine learning (LightGBM)
# ---------------------------------------------------------------------------
# LightGBM construit des centaines de petits arbres de décision, l'un après l'autre : chaque arbre
# corrige les erreurs des précédents (« gradient boosting »). Il trouve seul les seuils et les
# combinaisons de variables ; il n'a pas besoin de classes.
# Il reçoit EXACTEMENT les mêmes variables que la régression (VARIABLES_RETENUES et CONTROLES, B2), en
# VALEURS EXACTES (pas en classes) : les deux modèles ne diffèrent que par la façon d'apprendre.
# Une seule contrainte, écrite avant tout résultat : l'effet de l'écart ne peut aller que dans le sens
# attendu par H2 (SENS_ATTENDU, partie 0 ; contrainte monotone). C'est la logique économique du
# refinancement ; sans elle, le modèle pourrait apprendre des « creux » dus au hasard. B5.e mesure ce
# que coûte cette contrainte.
#   B5.a les réglages, choisis par validation croisée en NB_PARTS_CV parts, PAR PRÊT, sur l'apprentissage
#        seul, avec les mesures de prévision de la règle de jugement (AUC, Brier, log-loss) ;
#   B5.b le modèle final, estimé sur tout l'apprentissage, et ses performances ;
#   B5.c ce que le modèle a appris : valeurs de Shapley (SHAP), importance et sens de chaque variable ;
#   B5.d le même LightGBM SANS la tendance : elle est la même pour tous les prêts un mois donné, et
#        peut servir à reconnaître les mois plutôt que les emprunteurs ;
#   B5.e le même LightGBM SANS AUCUNE contrainte : que coûte la contrainte sur l'écart ?
#   Figures B5 : l'effet de chaque variable selon sa valeur (courbes SHAP) ; l'effet de l'écart avec
#   et sans contrainte.
# B5 construit des modèles ; il ne juge aucune hypothèse (les verdicts sont en B7 à B11).

# Paramètres de calcul (pas des seuils de jugement) : fixés ici, une fois, pour B5, B6 et B7.
VARIABLES_ML = VARIABLES_RETENUES + CONTROLES      # les mêmes que la régression
VARIABLES_ML_SANS = [v for v in VARIABLES_ML if v != "tendance_6"]   # LightGBM sans tendance (B5.d)
MONOTONES_ML = ["ecart"]                           # variables dont le sens est imposé (H2), sens de SENS_ATTENDU
# PARAMS_FIXES, GRILLE_REGLAGES, PART_PRETS_CV, NB_PARTS_CV, ARBRES_MAX, ARRET_PRECOCE, TAILLE_SHAP,
# NB_TRANCHES_SHAP : regles.py (section 15), les mêmes pour le bloc 3.
# Un générateur au hasard PROPRE à B5, de graine dérivée de GRAINE : s'il avait la même graine que
# celui de la partie 0, ses premiers tirages seraient les mêmes nombres que ceux du tirage 70 / 30.
rng_ml = np.random.default_rng([GRAINE, 5])


def contraintes_de(variables, contraintes=True):
    """Contrainte monotone de chaque variable, dans l'ordre de `variables` : SENS_ATTENDU[v] (+1 ou −1)
    pour les variables de MONOTONES_ML, 0 (libre) pour les autres ; tout à 0 si contraintes=False.
    Calculée à partir de la liste des variables : elle ne peut pas être décalée d'une colonne."""
    return [SENS_ATTENDU[v] if contraintes and v in MONOTONES_ML else 0 for v in variables]


def matrice(masque, variables=VARIABLES_ML):
    """Les variables d'un LightGBM, en valeurs exactes, pour les lignes du masque (un masque vrai / faux
    ou des numéros de lignes) ; float32 : moins de mémoire."""
    return np.column_stack([table[c].to_numpy()[masque] for c in variables]).astype(np.float32)


def entrainer_lgb(variables, masque=None, contraintes=True):
    """Un LightGBM, avec les réglages choisis en B5.a (REGLAGE, NB_ARBRES) : la seule façon d'en
    entraîner un dans le script (B5, B6, B7). masque : les lignes d'apprentissage (par défaut, tout
    l'apprentissage ; en B6, celles d'une coupure)."""
    masque = app if masque is None else masque
    params = {**PARAMS_FIXES, **REGLAGE, "monotone_constraints": contraintes_de(variables, contraintes)}
    return lgb.train(params, lgb.Dataset(matrice(masque, variables), label=Y[masque], free_raw_data=True),
                     num_boost_round=NB_ARBRES)


def prevoir_lgb(modele_lgb, variables):
    """Prévision d'un LightGBM pour l'apprentissage, le test et le hors temps (float32, comme toutes les
    prévisions de PREVISIONS). L'année mise de côté n'est pas prévue (NaN) : elle ne sert à rien."""
    prevu = np.full(len(Y), np.nan, dtype=np.float32)
    for k in (0, 1, 3):
        dans = echantillon == k
        prevu[dans] = modele_lgb.predict(matrice(dans, variables))
    return prevu


# --- B5.a  Les réglages, par validation croisée -----------------------------------
# Deux réglages comptent surtout : la taille des arbres (nombre de feuilles) et le nombre minimal de
# lignes par feuille (plus il est grand, plus le modèle est prudent). On essaie les combinaisons de
# GRILLE_REGLAGES.
# Validation croisée : on coupe les prêts en NB_PARTS_CV parts ; on apprend sur toutes sauf une, on
# note sur celle laissée de côté, et on tourne. Toutes les lignes d'un prêt sont dans la même part
# (même raison qu'en B2). Le nombre d'arbres est choisi par « arrêt précoce » sur la log-loss de la part
# laissée de côté (la quantité que LightGBM minimise).
# Règle de choix, écrite avant le résultat, avec les mesures de prévision de la règle de jugement :
# pour chaque réglage, AUC, Brier et log-loss moyens sur les parts ; on range les réglages sur chacune
# des trois mesures et on garde le meilleur RANG MOYEN (à égalité, le premier de la grille, le plus
# simple). La calibration n'entre pas : les parts ont les mêmes dates, tout réglage y est presque
# parfaitement calibré (même raison qu'en B4).
# Pour que cela reste rapide, la validation croisée se fait sur PART_PRETS_CV des prêts de
# l'apprentissage, tirés au hasard ; le modèle final, lui, utilise tout l'apprentissage.
prets_cv = rng_ml.random(NB_PRETS_APP) < PART_PRETS_CV
part_pret = rng_ml.integers(0, NB_PARTS_CV, NB_PRETS_APP)     # part de chaque prêt
dans_cv = prets_cv[pret_app]                                   # lignes d'apprentissage retenues
X_cv = matrice(app)[dans_cv]
y_cv = y_app[dans_cv]
part_cv = part_pret[pret_app][dans_cv]
print(f"\nB5.a Réglages par validation croisée ({NB_PARTS_CV} parts par prêt ; {nombre(prets_cv.sum())} prêts, "
      f"{nombre(len(y_cv))} lignes) :")
b5a, REGLAGE, NB_ARBRES = regler_lgb(X_cv, y_cv, part_cv, contraintes_de(VARIABLES_ML))   # regles.py, section 15
print(f"     Réglage retenu (meilleur rang moyen sur AUC, Brier et log-loss) : {REGLAGE['num_leaves']} feuilles, "
      f"{REGLAGE['min_data_in_leaf']} lignes min. par feuille, {NB_ARBRES} arbres")
enregistrer_csv(b5a.round(6), "B5a_reglages_validation_croisee.csv")
del X_cv, y_cv

# --- B5.b  Le modèle final et ses performances -------------------------------------
modele_ml = entrainer_lgb(VARIABLES_ML)
PREVISIONS["LightGBM"] = prevoir_lgb(modele_ml, VARIABLES_ML)
lignes_5b = []
for k, nom_ech in [(0, "apprentissage"), (1, "test"), (3, "hors temps")]:
    dans = echantillon == k
    for nom_mod in PREVISIONS:
        lignes_5b.append({"echantillon": nom_ech, "modele": nom_mod, **mesures(PREVISIONS[nom_mod][dans], Y[dans])})
b5b = pd.DataFrame(lignes_5b).set_index(["echantillon", "modele"])
print("\nB5.b Performances du modèle final, comparées aux modèles précédents :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b5b.round(4).to_string())
enregistrer_csv(b5b.round(6), "B5b_performances.csv")

# --- B5.c  Ce que le modèle a appris : les valeurs de Shapley (SHAP) -------------------
# Pour chaque ligne, SHAP répartit la prévision entre les variables : « l'écart de ce prêt ajoute
# +0,4 au score, son ancienneté retire −0,1… » (en log-cote, comme les coefficients de B4).
#   importance : la moyenne de |SHAP| (de combien, en moyenne, chaque variable déplace la prévision) ;
#   sens : SHAP moyen des lignes dont la valeur est au moins le 9e décile, moins celui des lignes dont la
#          valeur est au plus le 1er décile (comparaison par VALEUR : deux lignes de même valeur sont
#          toujours du même côté) ; comparé au sens attendu. C'est une description de LightGBM, pas un
#          verdict : les verdicts n'utilisent que la règle de jugement.
# Calcul sur TAILLE_SHAP lignes tirées au hasard dans le test.
tirage_test = np.sort(rng_ml.choice(np.flatnonzero(MASQUES["test"]), TAILLE_SHAP, replace=False))
X_shap = matrice(tirage_test)                                  # matrice accepte aussi des numéros de lignes
shap = modele_ml.predict(X_shap, pred_contrib=True)[:, :len(VARIABLES_ML)]   # dernière colonne = base
lignes_5c = []
for j, col in enumerate(VARIABLES_ML):
    x = X_shap[:, j]
    bas, haut = np.quantile(x, [0.10, 0.90])
    sens = shap[x >= haut, j].mean() - shap[x <= bas, j].mean()
    lignes_5c.append({"variable": NOMS[col], "hypothese": VARIABLES[col][1],
                      "importance_moyenne_abs_shap": np.abs(shap[:, j]).mean(),
                      "shap_10pc_bas": shap[x <= bas, j].mean(), "shap_10pc_haut": shap[x >= haut, j].mean(),
                      "sens_observe": "+" if sens > 0 else "−",
                      "sens_attendu": "contrôle" if col in CONTROLES else ("+" if SENS_ATTENDU[col] > 0 else "−"),
                      "conforme": None if col in CONTROLES else bool(np.sign(sens) == SENS_ATTENDU[col])})
b5c = pd.DataFrame(lignes_5c).set_index("variable").sort_values("importance_moyenne_abs_shap", ascending=False)
b5c["part_importance"] = b5c["importance_moyenne_abs_shap"] / b5c["importance_moyenne_abs_shap"].sum()
print(f"\nB5.c Ce que le modèle a appris (SHAP, {nombre(TAILLE_SHAP)} lignes du test ; en log-cote) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b5c.round(4).to_string())
enregistrer_csv(b5c.round(6), "B5c_shap_importance_sens.csv")

# Courbes SHAP : pour chaque variable, SHAP moyen par tranche de valeurs (courbe_shap). Une courbe qui
# monte = la variable pousse au remboursement quand sa valeur augmente. On enregistre aussi les points
# de la courbe (B7.c s'en sert pour la forme en S de l'écart).
fig, axes = plt.subplots(1, len(VARIABLES_ML), figsize=(3.6 * len(VARIABLES_ML), 4.0), sharey=True)
courbes = []
for ax, (j, col) in zip(axes, enumerate(VARIABLES_ML)):
    g = courbe_shap(X_shap[:, j], shap[:, j])
    courbes.append(g.assign(variable=NOMS[col]))
    ax.axhline(0, color=ENCRE_2, linewidth=1, linestyle=":")
    ax.plot(g["x"], g["shap"], "o-", color=BLEU, markersize=3, linewidth=1.8)
    ax.set_title(f"{NOMS[col]}\n({VARIABLES[col][1]})", loc="left", fontsize=10, color=ENCRE)
    ax.set_xlabel("valeur de la variable")
axes[0].set_ylabel("Effet sur le score (SHAP, log-cote)")
fig.suptitle("LightGBM : effet de chaque variable selon sa valeur", x=0.01, ha="left", fontsize=12, color=ENCRE)
fig.text(0.01, -0.03, f"Source : Freddie Mac (extrait Deloitte), PMMS ; {nombre(TAILLE_SHAP)} lignes du test. "
         f"Point : SHAP moyen d'une tranche d'environ {pct(1 / NB_TRANCHES_SHAP)} des lignes (une par valeur "
         "pour les variables à peu de valeurs). Au-dessus de 0 : pousse au remboursement.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B5_figure_shap.png", dpi=150, bbox_inches="tight")
plt.close(fig)
enregistrer_csv(pd.concat(courbes).round(6), "B5c_courbes_shap.csv")
print("    -> sorties/bloc2/B5a_reglages_validation_croisee.csv, B5b_performances.csv,"
      " B5c_shap_importance_sens.csv, B5c_courbes_shap.csv, B5_figure_shap.png")

# --- B5.d  LightGBM sans la tendance ---------------------------------------------------------
# Mêmes réglages qu'en B5.b, même contrainte sur l'écart ; seule la tendance du PMMS est retirée.
modele_ml_sans = entrainer_lgb(VARIABLES_ML_SANS)
PREVISIONS["LightGBM sans tendance"] = prevoir_lgb(modele_ml_sans, VARIABLES_ML_SANS)

# --- B5.e  La contrainte sur l'écart : que coûte-t-elle ? --------------------------------------
# En B5.b, l'effet de l'écart ne peut aller que dans le sens attendu (H2). On refait le même LightGBM
# (mêmes variables, mêmes réglages) SANS AUCUNE contrainte, et on compare :
#   - les performances, sur le test et le hors temps ;
#   - la forme de l'effet de l'écart qu'il apprend seul : sa courbe SHAP (mêmes lignes qu'en B5.c),
#     et la part des pas de cette courbe qui vont dans le sens CONTRAIRE au sens attendu.
# Lecture écrite avant le résultat, avec le contrôle 2 de la règle de jugement (prevision_et_calibration, B4) :
# si le modèle libre n'améliore pas à la fois la prévision ET la calibration du hors temps, la
# contrainte ne coûte rien et évite des creux dus au hasard : on la garde. S'il fait mieux, la
# contrainte cache peut-être un effet qui va vraiment dans l'autre sens quelque part : la courbe libre
# dit où. Ce n'est pas un verdict d'hypothèse (H2 est jugée en B7).
modele_ml_libre = entrainer_lgb(VARIABLES_ML, contraintes=False)
PREVISIONS["LightGBM sans contrainte"] = prevoir_lgb(modele_ml_libre, VARIABLES_ML)
j_ecart = VARIABLES_ML.index("ecart")
shap_libre = modele_ml_libre.predict(X_shap, pred_contrib=True)[:, j_ecart]
courbes_5e = {nom_mod: courbe_shap(X_shap[:, j_ecart], s_e)
              for nom_mod, s_e in (("LightGBM", shap[:, j_ecart]), ("LightGBM sans contrainte", shap_libre))}
lignes_5e = []
for k, nom_ech in [(1, "test"), (3, "hors temps")]:
    dans = echantillon == k
    for nom_mod in courbes_5e:
        pas = np.diff(courbes_5e[nom_mod]["shap"].to_numpy())
        lignes_5e.append({"echantillon": nom_ech, "modele": nom_mod,
                          **mesures(PREVISIONS[nom_mod][dans], Y[dans]),
                          "part_des_pas_de_sens_contraire": float((np.sign(pas) == -SENS_ATTENDU["ecart"]).mean())})
b5e = pd.DataFrame(lignes_5e).set_index(["echantillon", "modele"])
g_libre = gains(b5e.loc[("hors temps", "LightGBM")], b5e.loc[("hors temps", "LightGBM sans contrainte")])
prevision_libre, calibration_libre = prevision_et_calibration(g_libre)
libre_mieux = prevision_libre and calibration_libre
print("\nB5.e La contrainte sur l'écart : LightGBM avec et sans contrainte (mêmes variables, mêmes réglages) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b5e.round(4).to_string())
print(f"     Hors temps, gains du modèle libre (positif = mieux) : AUC {fr(g_libre['gain_auc'], 4, True)}, "
      f"Brier {fr(g_libre['gain_brier'], 6, True)}, log-loss {fr(g_libre['gain_log_loss'], 6, True)}, "
      f"erreur de calibration {fr(g_libre['gain_calibration'], 3, True)} point")
print("     Le modèle libre " + ("améliore la prévision ET la calibration du hors temps : la contrainte est à "
                                 "regarder (courbe B5_figure_contrainte)" if libre_mieux else
                                 "n'améliore pas à la fois la prévision et la calibration du hors temps : "
                                 "la contrainte est gardée"))
enregistrer_csv(b5e.round(6), "B5e_contrainte_monotone.csv")
enregistrer_csv(pd.concat(courbes_5e, names=["modele"]).round(6), "B5e_courbes_shap_ecart.csv")
fig, ax = plt.subplots(figsize=(8, 4.5))
for nom_mod, couleur, style in (("LightGBM", BLEU, "-"), ("LightGBM sans contrainte", ORANGE, "--")):
    g = courbes_5e[nom_mod]
    ax.plot(g["x"], g["shap"], "o", color=couleur, linestyle=style, markersize=3, linewidth=1.8, label=nom_mod)
ax.axhline(0, color=ENCRE_2, linewidth=1, linestyle=":")
ax.set_xlabel("écart (points)")
ax.set_ylabel("Effet sur le score (SHAP, log-cote)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Effet de l'écart appris par LightGBM, avec et sans contrainte", loc="left", fontsize=11, color=ENCRE)
fig.text(0.01, -0.03, f"Source : Freddie Mac (extrait Deloitte), PMMS ; {nombre(TAILLE_SHAP)} lignes du test. "
         f"Point : SHAP moyen d'une tranche d'environ {pct(1 / NB_TRANCHES_SHAP)} des lignes.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B5_figure_contrainte.png", dpi=150, bbox_inches="tight")
plt.close(fig)
del shap_libre
print("    -> sorties/bloc2/B5e_contrainte_monotone.csv, B5e_courbes_shap_ecart.csv, B5_figure_contrainte.png")


# ===========================================================================
# PARTIE C — REFAIRE LES MODÈLES À PLUSIEURS DATES DE COUPURE (B6)
# ===========================================================================


# ---------------------------------------------------------------------------
# B6. Plusieurs dates de coupure : longue histoire contre fenêtre glissante
# ---------------------------------------------------------------------------
# Jusqu'ici, tout repose sur UNE coupure : apprendre sur l'apprentissage, juger sur le hors temps. Une
# conclusion qui ne tient que pour une coupure peut être un hasard de calendrier. On refait donc
# l'exercice pour une série de dates de coupure T, une par année :
#   apprentissage : les prêts de l'apprentissage (les 70 % de B2), dates d jusqu'à T (décembre) ;
#   écart         : les 12 mois qui suivent T sont laissés de côté (le Y d'une ligne de T regarde
#                   jusqu'à T + 12 ; une ligne de test plus tôt verrait le même avenir) ;
#   test          : les prêts du test (les 30 % de B2), dates d de l'année qui suit l'écart.
#   La première année de test est la 3e année des données (au moins un an d'apprentissage, puis les
#   12 mois d'écart) ; la dernière est la dernière année des données (incomplète si les données
#   s'arrêtent en cours d'année).
#   L'année mise de côté de B2 peut être une année de TEST d'une coupure : ce n'est pas une fuite (la
#   coupure a son propre écart de 12 mois) ; elle n'est jamais une année d'apprentissage d'une coupure
#   dont l'année de test est avant le hors temps.
# Deux façons d'apprendre, pour chaque T :
#   « cumulée »   : toutes les dates depuis le début des données. C'est la LONGUE HISTOIRE, comme une
#                   banque qui garde tout son passé ;
#   « glissante » : seulement les FENETRE_GLISSANTE derniers mois avant T. Le modèle oublie le passé
#                   lointain.
# Si la longue histoire se trompe nettement plus que la fenêtre glissante une année donnée, le passé
# lointain ne décrit plus le présent : c'est une RUPTURE (changement de régime de taux).
# Pour chaque T, les classes des variables sont recalculées sur l'apprentissage de cette coupure (même
# règle qu'en B1.d : decouper, puis en_classes) : un modèle de 2011 ne peut pas connaître des bornes
# choisies avec des années plus récentes. Le benchmark est refait de la même façon (table_benchmark, B3).
# Les modèles : les deux repères de B3 (taux unique, benchmark par ancienneté) et les régressions sur
# classes que comparent les hypothèses (modeles_compares, B4), estimées avec la méthode de B4
# (combinaisons, newton ; sans les erreurs groupées : ici on ne fait que prévoir). LightGBM est refait à
# chaque coupure (entrainer_lgb, B5), en apprentissage cumulé seulement (B6.e).
# Attention : pour les coupures dont l'année de test est dans le hors temps, l'apprentissage contient
# des dates du hors temps de B2.
# Ce que B6 n'est PAS : un verdict (partie 0). Les coupures disent sur combien d'années de test une
# hypothèse aide ; c'est affiché à côté des verdicts (B13), sans en changer aucun. B6 sert aussi au
# choix du modèle final (B14), sur les seules années de test d'avant le hors temps.
#   B6.a les performances de chaque modèle, pour chaque coupure et chaque façon d'apprendre ;
#   B6.b pour chaque hypothèse et chaque coupure : prévision et calibration améliorées ? (la même
#        comparaison et les mêmes fonctions que le contrôle 2 de la règle de jugement) ;
#   B6.c le résumé : sur combien de coupures chaque hypothèse aide-t-elle, avant et pendant le hors temps ;
#   B6.d l'évolution des erreurs : années où la longue histoire se trompe de niveau (rupture) ;
#   B6.e régression contre LightGBM, coupure par coupure : qui classe et qui calibre le mieux ;
#   B6.f le test formel de rupture structurelle (test de Chow), année de rupture par année de rupture ;
#   Figures B6 : prévu / observé et AUC, année de test par année de test (hypothèses ; modèles).
ANNEES_TEST_6 = annees_test_coupures(ANNEE_DEBUT, ANNEE_FIN)   # règle commune (regles.py, section 17)
AVANT_HT_6 = f"tests {ANNEES_TEST_6[0]}-{ANNEE_HT - 1}"
PENDANT_HT_6 = f"tests {HT_TEXTE}"
# FENETRE_GLISSANTE (mois de la fenêtre glissante), les dates de coupure et regression_coupure : regles.py,
# section 17, pour que le bloc 3 (C8) fasse exactement les mêmes coupures.
# Les régressions refaites à chaque coupure : celles que comparent les hypothèses (modeles_compares),
# et le modèle complet (toutes les variables des modèles). Leurs noms viennent de nom_regression (B4).
REGRESSIONS_6 = {}
for v_h in VARIABLE_HYPOTHESE.values():
    for vs in modeles_compares([v_h]):
        REGRESSIONS_6[nom_regression(vs)] = vs
VARIABLES_COMPLET = BASE_MODELE + [v for v in VARIABLES_RETENUES if v not in BASE_MODELE]
REGRESSIONS_6[nom_regression(VARIABLES_COMPLET)] = VARIABLES_COMPLET
# Chaque hypothèse = un modèle « sans » et un modèle « avec », exactement comme en B7 :
COMPARAISONS_6 = [("H1",) + MODELES_H1] + [
    (code_h, nom_regression(modeles_compares([v_h])[1]), nom_regression(modeles_compares([v_h])[0]))
    for code_h, v_h in VARIABLE_HYPOTHESE.items()]
VARIABLES_6 = VARIABLES_RETENUES + CONTROLES       # variables à mettre en classes à chaque coupure
# LightGBM à chaque coupure (B6.e), les deux versions de B5 : complet et sans tendance. Mêmes réglages
# qu'en B5 (entrainer_lgb) : on ne refait pas la validation croisée à chaque coupure (trop long). Ces
# réglages ont été choisis sur tout l'apprentissage de B2 : pour les premières coupures, c'est un petit
# avantage donné à LightGBM. Si la régression gagne quand même, la conclusion n'en est que plus solide.
# Chaque LightGBM apprend sur TOUTES les lignes de l'apprentissage de la coupure, comme les régressions
# et comme le modèle final de B5 : aucun tirage. C'est plus long (plusieurs minutes par coupure), mais
# régression et LightGBM sont comparés sur les mêmes lignes, et le choix du modèle (B14) ne dépend d'aucun
# hasard de tirage.
LIGHTGBM_6 = {"LightGBM": VARIABLES_ML, "LightGBM sans tendance": VARIABLES_ML_SANS}


# --- B6.a  Les performances, coupure par coupure ---------------------------------------
pret_app_ligne = pret_apprentissage[pos]           # la ligne appartient-elle à un prêt d'apprentissage ?
lignes_6a = []
print("\nB6. Plusieurs dates de coupure (une ligne par année de test ; avec les deux LightGBM, comptez "
      "plusieurs minutes par coupure) :")
for annee_test in ANNEES_TEST_6:
    for schema in SCHEMAS_COUPURE:
        # T : décembre, deux ans avant l'année de test (lignes_coupure, regles.py).
        T, debut_app, dans_app, dans_test = lignes_coupure(annee_test, schema, pret_app_ligne, annee_ligne,
                                                           mois, PREMIER_MOIS)
        y_te = Y[dans_test].astype(float)
        y_tr = Y[dans_app].astype(float)
        # Classes recalculées sur l'apprentissage de cette coupure, même règle qu'en B1.d.
        codes_tr, codes_te, nb = {}, {}, {}
        for v in VARIABLES_6:
            x_tr = table[v].to_numpy()[dans_app]
            bornes = decouper(x_tr, y_tr, VARIABLES[v][2])[0]
            codes_tr[v] = en_classes(x_tr, bornes)
            codes_te[v] = en_classes(table[v].to_numpy()[dans_test], bornes)
            nb[v] = len(bornes) + 1
        prev = {"taux unique": np.full(len(y_te), y_tr.mean(), dtype=np.float32)}
        age_max, _, taux_age = table_benchmark(anc[dans_app], y_tr)          # même règle qu'en B3
        prev["benchmark (ancienneté)"] = taux_age[np.minimum(anc[dans_test], age_max)].astype(np.float32)
        for nom_mod, vs in REGRESSIONS_6.items():
            prev[nom_mod] = regression_coupure(vs, codes_tr, codes_te, nb, y_tr)
        if schema == "cumulée":                    # B6.e : LightGBM, longue histoire seulement
            for nom_mod, vs in LIGHTGBM_6.items():
                m = entrainer_lgb(vs, masque=dans_app)          # toutes les lignes de la coupure
                prev[nom_mod] = m.predict(matrice(dans_test, vs)).astype(np.float32)
                del m
        for nom_mod, p in prev.items():
            lignes_6a.append({"annee_test": annee_test, "coupure_T": int(vers_aaaamm(T)), "schema": schema,
                              "debut_apprentissage": int(vers_aaaamm(debut_app)),
                              "lignes_apprentissage": int(dans_app.sum()), "modele": nom_mod,
                              **mesures(p, y_te)})
    print(f"     test {annee_test} (coupure {vers_aaaamm(T)}) : {nombre(dans_test.sum())} lignes de test")
b6a = pd.DataFrame(lignes_6a)
print("\nB6.a AUC et prévu / observé du modèle de base et du benchmark, par année de test :")
vue_6a = b6a[b6a["modele"].isin(["benchmark (ancienneté)", NOM_BASE])]
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(vue_6a.pivot_table(index="annee_test", columns=["modele", "schema"],
                             values=["auc", "prevu_sur_observe"]).round(3).to_string())
enregistrer_csv(b6a.set_index(["annee_test", "schema", "modele"]).round(6), "B6a_performances_par_coupure.csv")

# --- B6.b  Chaque hypothèse, coupure par coupure ----------------------------------------
# La même comparaison que le verdict (COMPARAISONS_6 = modeles_compares) et les mêmes fonctions que le
# contrôle 2 (gains, prevision_et_calibration) : l'ajout « aide » une coupure s'il améliore la
# prévision (AUC + GAIN_AUC_MIN au moins, Brier et log-loss en baisse) ET la calibration.
lignes_6b = []
for (schema, annee_test), d in b6a.groupby(["schema", "annee_test"]):
    m = d.set_index("modele")
    for code_h, avant, apres in COMPARAISONS_6:
        g = gains(m.loc[avant], m.loc[apres])
        prevision_ok, calibration_ok = prevision_et_calibration(g)
        lignes_6b.append({"schema": schema, "annee_test": annee_test, "hypothese": code_h,
                          "comparaison": f"{avant} -> {apres}", **g,
                          "prevision_amelioree": prevision_ok, "calibration_amelioree": calibration_ok,
                          "aide": prevision_ok and calibration_ok})
b6b = pd.DataFrame(lignes_6b)
ORDRE_H_6 = [code_h for code_h, _, _ in COMPARAISONS_6]
SYMBOLE_6 = {(True, True): "✓", (True, False): "p", (False, True): "c", (False, False): "✗"}
b6b["lecture"] = [SYMBOLE_6[(p, c)] for p, c in zip(b6b["prevision_amelioree"], b6b["calibration_amelioree"])]
print("\nB6.b Hypothèse par hypothèse et coupure par coupure (✓ = prévision ET calibration améliorées ;"
      " p = prévision seule ; c = calibration seule ; ✗ = aucune) :")
with pd.option_context("display.width", 250):
    for schema in ("cumulée", "glissante"):
        print(f"     Apprentissage {schema} :")
        print(b6b[b6b["schema"] == schema].pivot(index="hypothese", columns="annee_test", values="lecture")
              .reindex(ORDRE_H_6).to_string())
enregistrer_csv(b6b.set_index(["schema", "hypothese", "annee_test"]).round(6), "B6b_hypotheses_par_coupure.csv")

# --- B6.c  Le résumé : sur combien de coupures chaque hypothèse aide-t-elle ? -------------
b6b["periode"] = np.where(b6b["annee_test"] < ANNEE_HT, AVANT_HT_6, PENDANT_HT_6)
b6c = (b6b.groupby(["schema", "hypothese", "periode"])
       .agg(coupures=("aide", "size"), aide=("aide", "sum"),
            prevision_amelioree=("prevision_amelioree", "sum"),
            calibration_amelioree=("calibration_amelioree", "sum"),
            gain_auc_moyen=("gain_auc", "mean"), gain_brier_moyen=("gain_brier", "mean"),
            gain_log_loss_moyen=("gain_log_loss", "mean"), gain_calibration_moyen=("gain_calibration", "mean"))
       .reset_index())
b6c["aide_sur_coupures"] = b6c["aide"].astype(int).astype(str) + " / " + b6c["coupures"].astype(str)
print("\nB6.c Nombre de coupures où l'hypothèse aide (prévision ET calibration), avant et pendant le hors temps :")
with pd.option_context("display.width", 250):
    print(b6c.pivot_table(index="hypothese", columns=["schema", "periode"], values="aide_sur_coupures",
                          aggfunc="first").reindex(ORDRE_H_6).to_string())
enregistrer_csv(b6c.set_index(["schema", "hypothese", "periode"]).round(6), "B6c_resume_hypotheses.csv")

# --- B6.d  L'évolution des erreurs : où la longue histoire se trompe-t-elle ? -----------------
# Pour le modèle de base et pour le benchmark : niveau prévu / observé de chaque année de test, en
# apprentissage cumulé et glissant. Une année est marquée « rupture » quand :
#   la longue histoire (cumulée) prévoit un niveau hors de BORNES_NIVEAU (cadre.py) ;
#   ET la fenêtre glissante fait mieux au sens du contrôle 2 (prévision ET calibration améliorées,
#   prevision_et_calibration) : le passé lointain trompe, le passé récent fait mieux.
# C'est une description, pas un verdict.
lignes_6d = []
for nom_mod in ("benchmark (ancienneté)", NOM_BASE):
    d = b6a[b6a["modele"] == nom_mod].set_index(["annee_test", "schema"])
    for annee_test in ANNEES_TEST_6:
        cum, gl = d.loc[(annee_test, "cumulée")], d.loc[(annee_test, "glissante")]
        hors_bornes = not dans_bornes(cum["prevu_sur_observe"])
        glissante_meilleure = all(prevision_et_calibration(gains(cum, gl)))
        lignes_6d.append({"modele": nom_mod, "annee_test": annee_test,
                          "taux_Y_observe": cum["taux_Y_observe"],
                          "prevu_sur_observe_cumulee": cum["prevu_sur_observe"],
                          "prevu_sur_observe_glissante": gl["prevu_sur_observe"],
                          "brier_cumulee": cum["brier"], "brier_glissante": gl["brier"],
                          "calibration_cumulee": cum["erreur_calibration"],
                          "calibration_glissante": gl["erreur_calibration"],
                          "niveau_hors_bornes_cumulee": hors_bornes,
                          "glissante_meilleure": glissante_meilleure,
                          "rupture": hors_bornes and glissante_meilleure})
b6d = pd.DataFrame(lignes_6d).set_index(["modele", "annee_test"])
print(f"\nB6.d Évolution des erreurs (rupture = longue histoire hors de {TEXTE_NIVEAU} ET fenêtre glissante "
      "meilleure en prévision et en calibration) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b6d.round(4).to_string())
for nom_mod in ("benchmark (ancienneté)", NOM_BASE):
    annees_r = [a for a in ANNEES_TEST_6 if b6d.loc[(nom_mod, a), "rupture"]]
    print(f"     {nom_mod} : rupture en {', '.join(map(str, annees_r)) if annees_r else 'aucune année'}")
enregistrer_csv(b6d.round(6), "B6d_evolution_erreurs.csv")

# --- B6.e  Régression contre LightGBM, coupure par coupure --------------------------------------
# Apprentissage cumulé (longue histoire). Pour chaque année de test, on compare le modèle de base aux
# deux LightGBM sur les mesures de la règle de jugement :
#   prévision   : AUC (plus haut = mieux), Brier et log-loss (plus bas = mieux) ;
#   calibration : erreur de calibration (plus bas = mieux) et prévu / observé (le plus proche de 1).
# Puis on compte, avant et pendant le hors temps, sur combien d'années de test la régression fait mieux.
# Une année n'est pas une preuve ; une majorité d'années dans le même sens en est une. Le choix du
# modèle se fait en B14, avec sa propre règle écrite à l'avance ; B6.e le décrit seulement.
MODELES_6E = [NOM_BASE] + list(LIGHTGBM_6)
MESURES_6E = ["auc", "brier", "log_loss", "erreur_calibration", "prevu_sur_observe"]
vue_6e = (b6a[(b6a["schema"] == "cumulée") & b6a["modele"].isin(MODELES_6E)]
          .pivot_table(index="annee_test", columns="modele", values=MESURES_6E)
          .reindex(columns=MODELES_6E, level=1))
print(f"\nB6.e {NOM_BASE} contre LightGBM, année de test par année de test (longue histoire ; LightGBM "
      "appris sur toutes les lignes de chaque coupure) :")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(vue_6e.round(4).to_string())
lignes_6e = []
for nom_ml in MODELES_6E[1:]:
    for periode, annees in ((AVANT_HT_6, [a for a in ANNEES_TEST_6 if a < ANNEE_HT]),
                            (PENDANT_HT_6, [a for a in ANNEES_TEST_6 if a >= ANNEE_HT])):
        r = vue_6e.loc[annees]
        reg, ml = r.xs(NOM_BASE, axis=1, level=1), r.xs(nom_ml, axis=1, level=1)
        lignes_6e.append({
            "face_a": nom_ml, "periode": periode, "annees_de_test": len(annees),
            "regression_meilleure_auc": int((reg["auc"] > ml["auc"]).sum()),
            "regression_meilleure_brier": int((reg["brier"] < ml["brier"]).sum()),
            "regression_meilleure_log_loss": int((reg["log_loss"] < ml["log_loss"]).sum()),
            "regression_meilleure_calibration": int((reg["erreur_calibration"] < ml["erreur_calibration"]).sum()),
            "regression_plus_proche_de_1": int((np.abs(np.log(reg["prevu_sur_observe"]))
                                                < np.abs(np.log(ml["prevu_sur_observe"]))).sum()),
            "auc_moyenne_regression": reg["auc"].mean(), "auc_moyenne_ml": ml["auc"].mean(),
            "calibration_moyenne_regression": reg["erreur_calibration"].mean(),
            "calibration_moyenne_ml": ml["erreur_calibration"].mean()})
b6e = pd.DataFrame(lignes_6e).set_index(["face_a", "periode"])
print("\n     Nombre d'années de test où la RÉGRESSION fait mieux que LightGBM "
      "(AUC plus haute ; Brier, log-loss et erreur de calibration plus basses ; prévu / observé plus proche de 1) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b6e.round(4).to_string())
for nom_ml in MODELES_6E[1:]:
    d = b6e.loc[nom_ml]
    n = int(d["annees_de_test"].sum())
    print(f"     Contre {nom_ml}, sur les {n} années de test : régression meilleure en AUC "
          f"{int(d['regression_meilleure_auc'].sum())} fois, en Brier {int(d['regression_meilleure_brier'].sum())} fois, "
          f"en log-loss {int(d['regression_meilleure_log_loss'].sum())} fois, en calibration "
          f"{int(d['regression_meilleure_calibration'].sum())} fois")
enregistrer_csv(vue_6e.round(6), "B6e_regression_contre_lightgbm.csv")
enregistrer_csv(b6e.round(6), "B6e_resume.csv")

# --- B6.f  Le test formel de rupture structurelle (test de Chow) -----------------------------
# B6.d repère les ruptures par les erreurs. B6.f les TESTE. Question : les coefficients d'un modèle
# sont-ils les mêmes avant et après une date R ? Pour chaque année R candidate :
#   modèle commun  : une seule régression sur toutes les lignes (pas de rupture) ;
#   modèle coupé   : une régression sur les lignes datées avant R, une autre sur celles datées de R ou après ;
#   LR = 2 × (log-vraisemblance des deux régressions − log-vraisemblance de la régression commune).
# Sans rupture, LR suit un khi-2 dont les degrés de liberté sont le nombre de coefficients en plus.
# Les lignes d'un même prêt se chevauchent (le Y d'une ligne regarde les 12 mois suivants) : elles ne
# sont pas indépendantes et LR serait trop grand. On le divise par le facteur de groupement
# (facteur_de_groupement, regles.py, le même qu'en B18), mesuré sur les résidus du modèle commun.
# Lignes : celles des prêts d'apprentissage, TOUTES dates (comme les coupures de B6, qui vont jusqu'au
# hors temps) ; classes : celles de B1.d, les mêmes avant et après R (seuls les coefficients changent).
# Deux modèles, pour voir si l'écart de taux « répare » la rupture (question du guide) :
#   l'ancienneté seule (le benchmark, en régression) et le modèle de base de B4 (NOM_BASE).
# Années R candidates : de la 3e année des données à l'avant-dernière (au moins deux ans avant R, au
# moins un an complet après). Lecture, écrite avant les résultats :
#   - l'année R = ANNEE_HT (début du hors temps, changement de régime des taux) est fixée à l'avance :
#     sa p-valeur se lit directement, rupture si p < RISQUE ;
#   - la date la plus probable d'une rupture est l'année R au LR corrigé le plus grand. Comme on a
#     choisi cette année parmi plusieurs, sa p-valeur est trop petite (il faudrait le seuil d'Andrews) :
#     on la lit comme une date, pas comme une preuve ;
#   - avec des millions de lignes, même un petit changement est significatif. On donne donc aussi la
#     taille de la rupture : le prévu / observé du modèle commun sur les lignes de R et après (hors de
#     BORNES_NIVEAU = la rupture change le niveau de façon gênante).
# C'est une description, pas un verdict ; elle ne sert à aucun choix (B14 choisit avec sa propre règle).
def ajuster_6f(X_c6, n, s):
    """Régression sur les combinaisons présentes (X_c6 : une ligne par combinaison ; n, s : lignes et Y = 1) :
    log-vraisemblance, prévision de chaque combinaison, nombre de coefficients estimables."""
    garde = n > 0
    X = X_c6[garde]
    beta = newton(X, n[garde], s[garde], exacte=False)
    p = np.clip(1 / (1 + np.exp(-(X_c6 @ beta))), 1e-12, 1 - 1e-12)
    ll = float((s[garde] * np.log(p[garde]) + (n[garde] - s[garde]) * np.log(1 - p[garde])).sum())
    return ll, p, int(np.linalg.matrix_rank(X))


MODELES_6F = {nom_regression(["anciennete"]): ["anciennete"], NOM_BASE: BASE_MODELE}
ANNEES_R_6F = list(range(ANNEE_DEBUT + 2, ANNEE_FIN))
lignes_6f_masque = pret_app_ligne
y_6f = Y[lignes_6f_masque].astype(float)
an_6f = annee_ligne[lignes_6f_masque]
pret_6f = pos[lignes_6f_masque]
NB_ANNEES_6F = int(an_6f.max() - an_6f.min() + 1)
lignes_6f = []
for nom_mod, vs in MODELES_6F.items():
    codes_6f = [en_classes(table[v].to_numpy()[lignes_6f_masque], CLASSES[v]) for v in vs]
    nb_6f = [len(CLASSES[v]) + 1 for v in vs]
    inverse_6f, n_c6, s_c6, cc_6f = combinaisons(codes_6f, nb_6f, y_6f)
    del codes_6f
    X_c6 = np.column_stack([np.ones(len(n_c6))] +
                          [(c == j).astype(float) for c, k in zip(cc_6f, nb_6f) for j in range(1, k)])
    # Lignes et Y = 1 de chaque combinaison, année par année : chaque découpage n'est plus qu'une somme.
    i_an = (an_6f - an_6f.min()).astype(np.int64)
    n_ca = np.bincount(inverse_6f * NB_ANNEES_6F + i_an, minlength=len(n_c6) * NB_ANNEES_6F).reshape(len(n_c6), -1)
    s_ca = np.bincount(inverse_6f * NB_ANNEES_6F + i_an, weights=y_6f,
                       minlength=len(n_c6) * NB_ANNEES_6F).reshape(len(n_c6), -1)

    ll_commun, p_commun, k_commun = ajuster_6f(X_c6, n_c6, s_c6)
    facteur_6f = facteur_de_groupement(p_commun[inverse_6f], y_6f, an_6f, pret_6f)
    del inverse_6f
    for annee_r in ANNEES_R_6F:
        avant = np.arange(NB_ANNEES_6F) + an_6f.min() < annee_r
        n_av, s_av = n_ca[:, avant].sum(axis=1), s_ca[:, avant].sum(axis=1)
        n_ap, s_ap = n_ca[:, ~avant].sum(axis=1), s_ca[:, ~avant].sum(axis=1)
        ll_av, _, k_av = ajuster_6f(X_c6, n_av, s_av)
        ll_ap, _, k_ap = ajuster_6f(X_c6, n_ap, s_ap)
        lr = 2 * (ll_av + ll_ap - ll_commun)
        ddl = k_av + k_ap - k_commun
        lr_corrige = lr / facteur_6f
        rapport_apres = float((n_ap * p_commun).sum() / s_ap.sum())
        lignes_6f.append({"modele": nom_mod, "annee_R": annee_r, "lignes_avant": int(n_av.sum()),
                          "lignes_apres": int(n_ap.sum()), "LR": lr, "facteur_groupement": facteur_6f,
                          "LR_corrige": lr_corrige, "ddl": ddl, "p_valeur": float(stats.chi2.sf(lr_corrige, ddl)),
                          "significatif": bool(stats.chi2.sf(lr_corrige, ddl) < RISQUE),
                          "prevu_sur_observe_apres_modele_commun": rapport_apres,
                          "niveau_apres_dans_bornes": dans_bornes(rapport_apres)})
    del n_ca, s_ca, X_c6
b6f = pd.DataFrame(lignes_6f).set_index(["modele", "annee_R"])
print(f"\nB6.f Test de rupture structurelle (Chow, rapport de vraisemblance ; lignes des prêts d'apprentissage, "
      f"toutes dates ; LR divisé par le facteur de groupement ; risque {pct(RISQUE, 0)}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b6f.round(4).to_string())
for nom_mod in MODELES_6F:
    d_6f = b6f.loc[nom_mod]
    r_max_6f = int(d_6f["LR_corrige"].idxmax())
    print(f"     {nom_mod} : rupture en {ANNEE_HT} (date fixée à l'avance) "
          f"{'significative' if d_6f.loc[ANNEE_HT, 'significatif'] else 'non significative'} "
          f"(p = {fr(d_6f.loc[ANNEE_HT, 'p_valeur'], 4)}), prévu / observé après {ANNEE_HT} = "
          f"{fr(d_6f.loc[ANNEE_HT, 'prevu_sur_observe_apres_modele_commun'], 2)} ; date la plus probable : {r_max_6f} "
          f"(LR corrigé {fr(d_6f.loc[r_max_6f, 'LR_corrige'], 1)}, {d_6f.loc[r_max_6f, 'ddl']} ddl)")
enregistrer_csv(b6f.round(6), "B6f_test_rupture.csv")

# Figure B6.f : LR corrigé par année de rupture candidate (échelle log). Pointillé : seuil du khi-2 à
# RISQUE pour chaque modèle ; trait vertical : début du hors temps.
fig, ax = plt.subplots(figsize=(9, 4.8))
for (nom_mod, d), couleur in zip(b6f.groupby(level="modele", sort=False), (ENCRE_2, BLEU)):
    d = d.droplevel("modele")
    ax.plot(d.index, d["LR_corrige"], "o-", color=couleur, linewidth=1.8, markersize=4, label=nom_mod)
    ax.axhline(stats.chi2.ppf(1 - RISQUE, d["ddl"].iloc[0]), color=couleur, linewidth=1, linestyle=":")
ax.axvline(ANNEE_HT, color=ENCRE_2, linewidth=1, linestyle="--")
ax.set_yscale("log")
ax.set_xlabel("année R de la rupture testée (lignes avant R contre lignes de R et après)")
ax.set_ylabel("LR corrigé (échelle log)")
ax.set_xticks(ANNEES_R_6F[::2])
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Test de rupture structurelle (Chow), par année candidate", loc="left", fontsize=11, color=ENCRE)
fig.text(0.01, -0.03, f"Source : Freddie Mac (extrait Deloitte), PMMS ; lignes des prêts d'apprentissage. "
         f"Pointillés : seuil du khi-2 à {pct(RISQUE, 0)} ; tirets : début du hors temps ({ANNEE_HT}).",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B6f_figure_rupture.png", dpi=150, bbox_inches="tight")
plt.close(fig)

TEXTE_FENETRE = f"fenêtre de {FENETRE_GLISSANTE} mois"
TEXTE_BANDE = f"Bande grise : niveau jugé correct {TEXTE_NIVEAU}."

# Figure B6.e : AUC et prévu / observé des trois modèles, année de test par année de test.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for nom_mod, couleur, style in ((NOM_BASE, BLEU, "-"), ("LightGBM", ORANGE, "--"),
                                ("LightGBM sans tendance", VERT, ":")):
    d = vue_6e.xs(nom_mod, axis=1, level=1)
    axes[0].plot(d.index, d["prevu_sur_observe"], "o", color=couleur, linestyle=style, linewidth=1.8,
                 markersize=4, label=nom_mod)
    axes[1].plot(d.index, d["auc"], "o", color=couleur, linestyle=style, linewidth=1.8, markersize=4)
axes[0].axhspan(*BORNES_NIVEAU, color=GRILLE, alpha=0.8, linewidth=0)
axes[0].axhline(1, color=ENCRE_2, linewidth=1, linestyle=":")
axes[0].set_title("Taux prévu / taux observé, par année de test", loc="left", fontsize=11, color=ENCRE)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
axes[1].axhline(0.5, color=ENCRE_2, linewidth=1, linestyle=":")
axes[1].set_title("AUC, par année de test", loc="left", fontsize=11, color=ENCRE)
for ax in axes:
    ax.set_xlabel("année de test (coupure T = décembre, deux ans avant)")
    ax.set_xticks(ANNEES_TEST_6[::2])
fig.text(0.01, -0.03, f"Source : Freddie Mac (extrait Deloitte), PMMS. Longue histoire : dates d'apprentissage "
         f"depuis {ANNEE_DEBUT} jusqu'à T. {TEXTE_BANDE}", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B6_figure_regression_lightgbm.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- Figure B6 -------------------------------------------------------------------------------
# À gauche : prévu / observé par année de test (1 = bon niveau ; bande grise : BORNES_NIVEAU).
# À droite : AUC par année de test. Trait plein : longue histoire ; pointillé : fenêtre glissante.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for nom_mod, couleur in (("benchmark (ancienneté)", ENCRE_2), (NOM_BASE, BLEU)):
    for schema, style in (("cumulée", "-"), ("glissante", "--")):
        d = b6a[(b6a["modele"] == nom_mod) & (b6a["schema"] == schema)].sort_values("annee_test")
        etiquette = f"{nom_mod}, {'longue histoire' if schema == 'cumulée' else TEXTE_FENETRE}"
        axes[0].plot(d["annee_test"], d["prevu_sur_observe"], "o", color=couleur, linestyle=style,
                     linewidth=1.8, markersize=4, label=etiquette)
        axes[1].plot(d["annee_test"], d["auc"], "o", color=couleur, linestyle=style, linewidth=1.8,
                     markersize=4)
axes[0].axhspan(*BORNES_NIVEAU, color=GRILLE, alpha=0.8, linewidth=0)
axes[0].axhline(1, color=ENCRE_2, linewidth=1, linestyle=":")
axes[0].set_title("Taux prévu / taux observé, par année de test", loc="left", fontsize=11, color=ENCRE)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
axes[1].axhline(0.5, color=ENCRE_2, linewidth=1, linestyle=":")
axes[1].set_title("AUC, par année de test", loc="left", fontsize=11, color=ENCRE)
for ax in axes:
    ax.set_xlabel("année de test (coupure T = décembre, deux ans avant)")
    ax.set_xticks(ANNEES_TEST_6[::2])
fig.text(0.01, -0.03, "Source : Freddie Mac (extrait Deloitte), PMMS. Apprentissage : prêts d'apprentissage, dates "
         f"jusqu'à T ; test : prêts du test, année qui suit 12 mois d'écart. {TEXTE_BANDE}",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B6_figure_coupures.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc2/B6a_performances_par_coupure.csv, B6b_hypotheses_par_coupure.csv,"
      " B6c_resume_hypotheses.csv, B6d_evolution_erreurs.csv, B6e_regression_contre_lightgbm.csv,"
      " B6e_resume.csv, B6f_test_rupture.csv, B6_figure_coupures.png, B6_figure_regression_lightgbm.png,"
      " B6f_figure_rupture.png")


# ===========================================================================
# PARTIE D — JUGER LES HYPOTHÈSES, AVEC UNE SEULE RÈGLE (B7 à B13)
# ===========================================================================


# ---------------------------------------------------------------------------
# B7. H1, H2, H3, H5, H7, H14 : le verdict de chaque hypothèse
# ---------------------------------------------------------------------------
# Toutes les hypothèses sont jugées avec LA RÈGLE DE JUGEMENT (partie 0), par les fonctions de B4, et
# rien d'autre :
#   H2, H5, H14, H7 : une variable (juger_variable) ; la variable de chacune est VARIABLE_HYPOTHESE (B4) ;
#   H1              : deux modèles, le taux unique puis le benchmark (juger_deux_modeles, MODELES_H1) ;
#   H3              : deux modèles, la régression de base puis un LightGBM sur les mêmes variables, avec
#                     l'effet = la forme de la courbe (juger_deux_modeles, effet donné par B7.c).
#   B7.a les effets année par année : la lecture du contrôle 1, refaite sur chaque année (contrôle 3) ;
#   B7.b ce que chaque variable rapporte pour prévoir (contrôle 2, avec les mesures avant / après) ;
#   B7.c H3 : la forme de l'effet de l'écart (LightGBM et régression), et la forme libre contre les classes ;
#   B7.d le tableau des verdicts ;
#   Figure B7 : l'effet de chaque variable, année par année (rapport des cotes et intervalle à 95 %).
ENONCES_7 = {"H1": "Le passé (taux par ancienneté) suffit à prévoir",
             "H2": "Plus le taux du prêt dépasse le marché, plus on rembourse",
             "H3": "L'effet de l'écart suit une courbe en S",
             "H5": "Un prêt récent est rarement remboursé (stade de vie)",
             "H14": "Une baisse récente des taux freine (anticipation ; H6 est jugée en B9)",
             "H7": "Qui a laissé passer des occasions réagit moins (burnout)"}
ORDRE_H_7 = ["H1", "H2", "H3", "H5", "H14", "H7"]

# --- B7.a  Les hypothèses portées par une variable, et leurs effets année par année -------------
# juger_variable (B4) fait tout le travail : effet sur l'apprentissage, prévision et calibration du hors
# temps, effet de chaque année. On le lance une fois par hypothèse ; B7.a, B7.b et B7.d lisent ses
# résultats (rien n'est recalculé). On ajoute, pour décrire seulement, l'effet sur les années du hors
# temps prises ensemble.
JUGEMENTS_7, lignes_7a = {}, []
for code_h, v in VARIABLE_HYPOTHESE.items():
    ligne, annees = juger_variable(code_h, ENONCES_7[code_h], "B7", v)
    JUGEMENTS_7[code_h] = ligne
    avec, _ = modeles_compares([v])
    e_ht = effet_variable(ajuster(avec, MASQUES["hors temps"]), v, SENS_ATTENDU[v])      # hors temps ensemble (décrire)
    etiq = etiquettes(CLASSES[v], v in ENTIERS)
    periodes_v = ([(APP_TEXTE, "apprentissage", ligne["coefficient"], ligne["ecart_type_groupe"])]
                  + [(str(r["annee"]), r["echantillon"], r["coefficient"], r["ecart_type_groupe"]) for r in annees]
                  + [(HT_TEXTE, "hors temps", e_ht["coefficient"], e_ht["ecart_type"])])
    for periode, nom_ech, b, e in periodes_v:
        lect = lecture_effet(b, e, SENS_ATTENDU[v])
        if lect == "non estimable":                # rien à lire ni à tracer
            b, e = np.nan, np.nan
        lignes_7a.append({"periode": periode, "echantillon": nom_ech, "hypothese": code_h, "variable": NOMS[v],
                          "modele": nom_regression(avec), "haut_signifie": f"classe {etiq[-1]} contre {etiq[0]}",
                          "coefficient": b, "ecart_type_groupe": e, "odds_ratio": np.exp(b),
                          "or_bas_95": np.exp(b - Z_5_POUR_CENT * e), "or_haut_95": np.exp(b + Z_5_POUR_CENT * e),
                          "sens_attendu": "> 1" if SENS_ATTENDU[v] > 0 else "< 1", "lecture": lect})
b7a = pd.DataFrame(lignes_7a)
SYMBOLE = {"attendu": "✓", "contraire": "✗", "non significatif": "·", "non estimable": " "}
vue_7a = b7a.assign(cellule=[f"{fr(o, 2):>5} {SYMBOLE[l]}" if not np.isnan(o) else "  —   "
                             for o, l in zip(b7a["odds_ratio"], b7a["lecture"])])
print(f"\nB7.a Effet de chaque variable, période par période (rapport des cotes de sa dernière classe contre "
      f"la première,\n     à autres variables égales ; ✓ = sens attendu, ✗ = sens contraire, · = non "
      f"significatif à {pct(RISQUE, 0)} ; erreurs groupées par prêt) :")
for code_h, v in VARIABLE_HYPOTHESE.items():
    d = b7a[b7a["variable"] == NOMS[v]].iloc[0]
    print(f"     {code_h}, {NOMS[v]} : {d['haut_signifie']} ; modèle : {d['modele']} ; attendu {d['sens_attendu']}")
ordre_periodes = list(dict.fromkeys(b7a["periode"]))
with pd.option_context("display.width", 200):
    print(vue_7a.pivot(index="periode", columns="variable", values="cellule")
          .reindex(ordre_periodes)[[NOMS[v] for v in VARIABLE_HYPOTHESE.values()]].to_string())
enregistrer_csv(b7a.set_index(["periode", "variable"]).round(6), "B7a_effets_par_annee.csv")

# --- B7.b  Ce que chaque variable rapporte pour prévoir l'avenir -----------------------
# Les mesures avant / après de juger_variable : « sans » = modèle de base sans la variable (H2, H5) ou
# modèle de base (H14, H7) ; « avec » = modèle de base, ou modèle de base + la variable.
COLONNES_7B = (["compare_a"] + [f"gain_{c}_test" for c in ("auc", "brier", "log_loss")]
               + [f"{c}_hors_temps_{s}" for c in ("auc", "brier", "log_loss", "erreur_calibration")
                  for s in ("sans", "avec")]
               + [f"gain_{c}_hors_temps" for c in ("auc", "brier", "log_loss", "calibration")])
b7b = pd.DataFrame([{"hypothese": h, "variable": l["variable"], **{c: l[c] for c in COLONNES_7B}}
                    for h, l in JUGEMENTS_7.items()]).set_index("hypothese")
print("\nB7.b Ce que chaque variable rapporte (régression ; comparée au modèle « compare_a » ; gain positif = "
      "mieux ; calibration en points de %) :")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(b7b.round(4).to_string())
enregistrer_csv(b7b.round(6), "B7b_apport_de_chaque_variable.csv")

# --- B7.c  H3 : la forme de l'effet de l'écart ----------------------------------------------
# À armes égales : un LightGBM avec EXACTEMENT les variables du modèle de base (entrainer_lgb, même
# contrainte sur l'écart qu'en B5), face à la régression sur les mêmes variables. Seule différence :
# la forme de l'effet (courbe libre contre classes de B1.d).
# 1. Vue par LightGBM : sa courbe SHAP de l'écart (mêmes lignes du test qu'en B5, courbe_shap), et la
#    pente de cette courbe dans trois zones fixées par les classes de l'écart (B1.d), pas par un chiffre
#    choisi à la main : le bas (première classe), le milieu (classes intérieures), le haut (dernière
#    classe). Courbe en S vue par LightGBM : pente du milieu au moins RAPPORT_PENTE_S fois celle de
#    CHAQUE bord ; un bord sans pente mesurable (moins de deux points) ne passe pas.
# 2. Vue par la régression : le plafond. La classe la plus haute de l'écart est coupée en deux à sa
#    médiane de l'apprentissage (l'exception de H3 écrite en B1.d) ; on ajoute au modèle de base une
#    indicatrice « moitié haute » : son coefficient est la marche entre les deux moitiés. Plafond si
#    cette marche est plus petite que PART_MARCHE_PLAFOND fois la marche entre les deux dernières
#    classes de B1.d (coefficients du modèle de base).
# Effet de H3 (partie 0) : « attendu » si les deux vues montrent la courbe en S, « non significatif »
# sinon. Puis juger_deux_modeles fait les contrôles 2 et 3 (forme libre contre classes).
NOM_LGB_BASE = nom_regression(BASE_MODELE).replace("régression", "LightGBM", 1)
modele_ml_ae = entrainer_lgb(BASE_MODELE)
PREVISIONS[NOM_LGB_BASE] = prevoir_lgb(modele_ml_ae, BASE_MODELE)
b7c = pd.DataFrame([{"echantillon": e, "modele": n, **mesures(PREVISIONS[n][MASQUES[e]], Y[MASQUES[e]])}
                    for e in ("test", "hors temps") for n in (NOM_BASE, NOM_LGB_BASE)]).set_index(["echantillon", "modele"])

# 1. La courbe SHAP de l'écart, pour ce LightGBM.
j_ecart_ae = BASE_MODELE.index("ecart")
X_shap_ae = matrice(tirage_test, BASE_MODELE)
courbe_ecart = courbe_shap(X_shap_ae[:, j_ecart_ae],
                           modele_ml_ae.predict(X_shap_ae, pred_contrib=True)[:, j_ecart_ae])
del X_shap_ae
bornes_ecart = CLASSES["ecart"]
etiq_ecart = etiquettes(bornes_ecart, False)
ZONES_ECART = [(f"bas (classe {etiq_ecart[0]})", -np.inf, bornes_ecart[0]),
               (f"milieu (de {etiq_ecart[1]} à {etiq_ecart[-2]})", bornes_ecart[0], bornes_ecart[-1]),
               (f"haut (classe {etiq_ecart[-1]})", bornes_ecart[-1], np.inf)]
pentes = []
for nom_zone, bas, haut in ZONES_ECART:
    z = courbe_ecart[(courbe_ecart["x"] > bas) & (courbe_ecart["x"] <= haut)]
    pente = float(np.polyfit(z["x"], z["shap"], 1)[0]) if len(z) >= 2 else np.nan
    pentes.append({"zone": nom_zone, "points_de_courbe": len(z), "pente_log_cote_par_point": pente})
b7c_pentes = pd.DataFrame(pentes).set_index("zone")
p_bas, p_milieu, p_haut = b7c_pentes["pente_log_cote_par_point"].to_numpy()
forme_shap = bool(np.isfinite([p_bas, p_milieu, p_haut]).all()
                  and p_milieu >= RAPPORT_PENTE_S * p_bas and p_milieu >= RAPPORT_PENTE_S * p_haut)

# 2. Le plafond, vu par la régression.
ec_ligne = table["ecart"].to_numpy()
BORNE_HAUTE = float(bornes_ecart[-1])
MEDIANE_HAUT = float(np.median(ec_ligne[app & (ec_ligne > BORNE_HAUTE)]))
CODES["ecart_haut"] = (ec_ligne > MEDIANE_HAUT).astype(np.int8)   # 1 = moitié haute de la classe du haut
del ec_ligne
NB_CLASSES["ecart_haut"] = 2
SENS_ATTENDU["ecart_haut"] = SENS_ATTENDU["ecart"]               # même sens que l'écart, écrit avant l'estimation
NOMS["ecart_haut"] = f"Écart > {fr(MEDIANE_HAUT, 2)} (moitié haute de la classe du haut)"
modele_haut = ajuster(BASE_MODELE + ["ecart_haut"])
e_haut = effet_variable(modele_haut, "ecart_haut", SENS_ATTENDU["ecart_haut"])
marche_haut, et_haut = e_haut["coefficient"], e_haut["ecart_type"]
coef_ecart = np.r_[0.0, [modele_ae["beta"][i] for i, (w, _) in enumerate(modele_ae["colonnes"]) if w == "ecart"]]
marche_avant = float(coef_ecart[-1] - coef_ecart[-2])
plateau = bool(marche_haut < PART_MARCHE_PLAFOND * marche_avant)
b7c_haut = pd.DataFrame([{
    "borne_classe_du_haut": BORNE_HAUTE, "mediane_classe_du_haut": MEDIANE_HAUT,
    "part_lignes_moitie_haute_apprentissage": float(CODES["ecart_haut"][app].mean()),
    "marche_derniere_classe": marche_avant, "marche_entre_les_moities": marche_haut,
    "or_moitie_haute": np.exp(marche_haut), "or_bas_95": np.exp(marche_haut - Z_5_POUR_CENT * et_haut),
    "or_haut_95": np.exp(marche_haut + Z_5_POUR_CENT * et_haut), "plafond": plateau}],
    index=pd.Index(["H3, haut de la courbe"], name="test"))
del CODES["ecart_haut"]
forme_en_s = forme_shap and plateau            # la courbe en S doit se voir des deux côtés
EFFET_H3 = "attendu" if forme_en_s else "non significatif"
RAISON_H3 = (f"courbe en S vue par LightGBM : {'oui' if forme_shap else 'non'} ; "
             f"plafond vu par la régression : {'oui' if plateau else 'non'}")
print(f"\nB7.c H3 : même information ({nom_regression(BASE_MODELE)[len('régression '):]}), forme libre contre "
      f"{len(bornes_ecart) + 1} classes d'écart :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(b7c.round(4).to_string())
    print(f"     Pente de l'effet de l'écart (courbe SHAP de {NOM_LGB_BASE}) dans trois zones (classes de B1.d) :")
    print(b7c_pentes.round(3).to_string())
print(f"     Courbe en S vue par LightGBM (pente du milieu ≥ {RAPPORT_PENTE_S} × pente de chaque bord) : "
      f"{'oui' if forme_shap else 'non'}")
print("     Haut de la courbe vu par la régression (classe du haut coupée en deux à sa médiane ; "
      "marches en log-cote) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b7c_haut.round(4).to_string())
print(f"     Plafond (marche entre les moitiés < {fr(PART_MARCHE_PLAFOND, 1)} × marche précédente) : "
      f"{'oui' if plateau else 'non'}")
print(f"     Effet de H3 (courbe en S vue des deux côtés) : {EFFET_H3}")
enregistrer_csv(b7c.round(6), "B7c_h3_forme_libre_contre_classes.csv")
enregistrer_csv(b7c_pentes.round(6), "B7c_pentes_ecart.csv")
enregistrer_csv(b7c_haut.round(6), "B7c_haut_de_courbe.csv")

# --- B7.d  Le tableau des verdicts ---------------------------------------------------------
# La règle est celle de la partie 0, appliquée par les fonctions de B4 ; rien n'est réglé ici.
JUGEMENTS_7["H1"], ANNEES_H1 = juger_deux_modeles("H1", ENONCES_7["H1"], "B3, B7", *MODELES_H1)
JUGEMENTS_7["H3"], ANNEES_H3 = juger_deux_modeles("H3", ENONCES_7["H3"], "B7.c", NOM_BASE, NOM_LGB_BASE,
                                                  effet=EFFET_H3, raison_effet=RAISON_H3,
                                                  lieu_effet="la forme de la courbe (B7.c)")
for code_h, v in VARIABLE_HYPOTHESE.items():     # description de LightGBM, à côté (pas un verdict)
    JUGEMENTS_7[code_h]["shap_conforme"] = b5c.loc[NOMS[v], "conforme"]
b7d = pd.DataFrame([JUGEMENTS_7[h] for h in ORDRE_H_7]).set_index("hypothese")
COLONNES_7D = ["variable", "effet_apprentissage", "effet", "annees_sens_attendu_hors_temps",
               "annees_prevision_amelioree_hors_temps", "gain_auc_hors_temps", "gain_brier_hors_temps",
               "gain_log_loss_hors_temps", "gain_calibration_hors_temps", "shap_conforme", "verdict", "raison"]
print("\nB7.d Verdict par hypothèse (LA RÈGLE DE JUGEMENT, partie 0) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 90):
    print(b7d.reindex(columns=COLONNES_7D).round(4).to_string())
enregistrer_csv(b7d.round(6), "B7d_verdicts.csv")
enregistrer_csv(pd.DataFrame(ANNEES_H1 + ANNEES_H3).round(6), "B7d_deux_modeles_par_annee.csv")


# --- Figure B7 : l'effet de chaque variable, année par année ---------------------------------
_annuel = b7a[~b7a["periode"].isin([APP_TEXTE, HT_TEXTE])]
LIMITES_7A = (min(np.nanmin(_annuel["or_bas_95"]), 1) / 1.15, max(np.nanmax(_annuel["or_haut_95"]), 1) * 1.15)
fig, axes = plt.subplots(1, len(VARIABLE_HYPOTHESE), figsize=(3.8 * len(VARIABLE_HYPOTHESE), 4.2), sharey=True)
for ax, (code_h, v) in zip(axes, VARIABLE_HYPOTHESE.items()):
    d = b7a[(b7a["variable"] == NOMS[v]) & ~b7a["periode"].isin([APP_TEXTE, HT_TEXTE])].copy()
    d["annee"] = d["periode"].astype(int)
    ax.axhline(1, color=ENCRE_2, linewidth=1, linestyle=":")
    ax.axvspan(ANNEE_MISE - 0.5, ANNEE_MISE + 0.5, color=GRILLE, alpha=0.8, linewidth=0)
    for ech, couleur in (("apprentissage", COULEURS_ECH[0]), ("hors temps", COULEURS_ECH[3])):
        de = d[d["echantillon"] == ech]
        ax.errorbar(de["annee"], de["odds_ratio"],
                    yerr=[de["odds_ratio"] - de["or_bas_95"], de["or_haut_95"] - de["odds_ratio"]],
                    fmt="o-", color=couleur, markersize=4, linewidth=1.5, capsize=2,
                    label=f"{APP_TEXTE} (apprentissage)" if ech == "apprentissage" else f"{HT_TEXTE} (hors temps)")
    ax.set_yscale("log")
    ax.set_yticks([t for t in (0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 8) if LIMITES_7A[0] <= t <= LIMITES_7A[1]])
    ax.set_ylim(*LIMITES_7A)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:g}".replace(".", ",")))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(list(range(ANNEE_DEBUT, ANNEE_FIN + 1, 3)))
    ax.set_title(f"{NOMS[v]} ({code_h})\nattendu : {'> 1' if SENS_ATTENDU[v] > 0 else '< 1'}",
                 loc="left", fontsize=10, color=ENCRE)
    ax.set_xlabel("année")
axes[0].set_ylabel("Rapport des cotes, dernière classe / première (échelle log)")
axes[0].legend(frameon=False, fontsize=8, loc="best")
fig.suptitle("Effet de chaque variable, année par année (à autres variables égales)", x=0.01, ha="left",
             fontsize=12, color=ENCRE)
fig.text(0.01, -0.04, "Source : Freddie Mac (extrait Deloitte), PMMS. Chaque variable : sa dernière classe contre la première, "
         "dans le modèle de base (plus la variable si elle n'y est pas). Barres : intervalle à 95 % (erreurs groupées par prêt). "
         f"{MISE_TEXTE} (gris) non utilisée.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B7_figure_effets_par_annee.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc2/B7a_effets_par_annee.csv, B7b_apport_de_chaque_variable.csv,"
      " B7c_h3_forme_libre_contre_classes.csv, B7c_pentes_ecart.csv, B7c_haut_de_courbe.csv, B7d_verdicts.csv,"
      " B7d_deux_modeles_par_annee.csv, B7_figure_effets_par_annee.png")


# ---------------------------------------------------------------------------
# B8. H7 sous plusieurs mesures : les occasions passées, comptées de trois façons
# ---------------------------------------------------------------------------
# En B7, H7 est jugée avec le NOMBRE de mois favorables passés (« occasions »), la mesure choisie à
# l'avance en B2. Ce compte traite pareil un mois à +0,6 point et un mois à +2 points, et 6 occasions
# sur 12 mois comme 6 sur 120 mois. Deux autres mesures (0.c), préparées comme les autres en B1
# (classes « monotones » de B1.d), avec leur sens attendu écrit en 0.c (SENS_ATTENDU) :
#   occasions cumulées : somme des points d'écart au-dessus de SEUIL_OCCASION, sur les mois avant d ;
#   part en occasion   : part des mois passés du prêt qui étaient favorables.
# Chaque mesure passe LA RÈGLE DE JUGEMENT entière, seule, ajoutée au modèle de base (juger_variable, B4) :
# exactement le même test que H7 en B7. Le verdict de H7 reste celui de B7 (sa mesure a été choisie
# avant les résultats) ; ce tableau dit seulement si le verdict dépend de la façon de compter. La
# première ligne est le jugement de B7, repris tel quel (pas recalculé).
#   B8.a les mesures : coefficients, gains et verdicts ;
#   B8.b l'effet année par année.
MESURES_H7 = [("occasions", "nombre de mois favorables passés (mesure de B7)"),
              ("cumul_occasions", "points d'écart cumulés au-dessus du seuil"),
              ("part_occasions", "part des mois passés qui étaient favorables")]
for v, _ in MESURES_H7[1:]:
    CODES[v] = en_classes(table[v].to_numpy(), CLASSES[v])     # classes de B1.d, même fonction partout
    NB_CLASSES[v] = len(CLASSES[v]) + 1


# Une mesure dont les classes coupent les lignes EXACTEMENT comme celles du nombre d'occasions (ex. :
# « aucune occasion » contre « au moins une », pour les deux) donnerait un test identique : on le dit et
# on ne la refait pas.
def memes_classes(a, b):
    """Vrai si les deux codages font les mêmes groupes de lignes (aux numéros de classe près)."""
    paires = np.unique(a.astype(np.int64) * (int(b.max()) + 1) + b.astype(np.int64))
    return len(paires) == len(np.unique(a)) == len(np.unique(b))


doublons_8 = [v for v, _ in MESURES_H7[1:] if memes_classes(CODES[v], CODES["occasions"])]
for v in doublons_8:
    print(f"\nB8. {NOMS[v]} : ses classes coupent les lignes exactement comme le nombre d'occasions "
          f"({NB_CLASSES[v]} classes) ; même test, même résultat : mesure non refaite")
MESURES_H7 = [(v, l) for v, l in MESURES_H7 if v not in doublons_8]
lignes_8a = [{"mesure": NOMS["occasions"], "libelle": MESURES_H7[0][1], "classes": NB_CLASSES["occasions"],
              **JUGEMENTS_7["H7"]}]                              # le jugement de B7, tel quel
lignes_8b = b7a[(b7a["hypothese"] == "H7") & ~b7a["periode"].isin([APP_TEXTE, HT_TEXTE])].assign(
    annee=lambda d: d["periode"].astype(int)).to_dict("records")
for v, libelle in MESURES_H7[1:]:
    ligne, annees = juger_variable("H7", ENONCES_7["H7"], "B8", v)
    lignes_8a.append({"mesure": NOMS[v], "libelle": libelle, "classes": NB_CLASSES[v], **ligne})
    lignes_8b += annees
b8a = pd.DataFrame(lignes_8a).set_index("mesure")
b8b = pd.DataFrame(lignes_8b)
print(f"\nB8.a H7 sous {len(MESURES_H7)} mesures des occasions passées (chacune ajoutée seule au modèle de base, "
      "LA RÈGLE DE JUGEMENT ; attendu : rapport des cotes < 1 ; gain positif = mieux) :")
with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 90):
    print(b8a.drop(columns=["hypothese", "enonce", "source", "variable", "raison", "shap_conforme"],
                   errors="ignore").round(4).to_string())
    print()
    print(b8a[["verdict", "raison"]].to_string())
vue_8b = b8b.assign(cellule=[f"{fr(o, 3):>5} {SYMBOLE[l]}" if np.isfinite(o) else "   —   "
                             for o, l in zip(b8b["odds_ratio"], b8b["lecture"])])
print(f"\nB8.b Rapport des cotes année par année (✓ = sens attendu, ✗ = contraire, · = non significatif à "
      f"{pct(RISQUE, 0)}) :")
with pd.option_context("display.width", 200):
    print(vue_8b.pivot(index="annee", columns="variable", values="cellule")[[NOMS[v] for v, _ in MESURES_H7]].to_string())
enregistrer_csv(b8a.round(6), "B8a_h7_mesures.csv")
enregistrer_csv(b8b.set_index(["variable", "annee"]).round(6), "B8b_h7_effets_par_annee.csv")
for v in ("cumul_occasions", "part_occasions"):    # libère la mémoire
    del CODES[v]
print("    -> sorties/bloc2/B8a_h7_mesures.csv, B8b_h7_effets_par_annee.csv")


# ---------------------------------------------------------------------------
# B9. H6 — réactions différées : les écarts retardés de 1 à 6 mois, un par un
# ---------------------------------------------------------------------------
# H6 dit qu'un emprunteur ne réagit pas tout de suite : refinancer prend du temps (comparer les offres,
# monter le dossier, attendre le notaire). Le remboursement d'aujourd'hui dépendrait donc aussi de
# l'écart d'il y a quelques mois. Pour k = 1 à 6, l'écart retardé de k mois (ecart_retarde, 0.c : la
# même définition que l'écart du mois) :
#   écart retardé (k) = taux du contrat − PMMS du mois d − k        (connu à la date d : pas de fuite)
# Ses classes sont faites sur l'apprentissage avec la règle de B1.d (decouper « monotone », en_classes),
# et son sens attendu est celui de H6, écrit en 0.c (SENS_ATTENDU, le même que l'écart d'il y a 3 mois) :
# un écart passé plus haut pousse encore au remboursement aujourd'hui, à écart du mois égal.
#   B9.a « en plus » : LA RÈGLE DE JUGEMENT, retard par retard (juger_variable : modèle de base + le retard,
#        contre le modèle de base). C'est le test de H6 ;
#   B9.b le verdict de H6 : le meilleur verdict des six retards (meilleur_verdict, B4 ; la règle de H6
#        écrite en partie 0). Tester six retards et garder le meilleur favorise un peu l'hypothèse : on
#        l'écrit ;
#   B9.c « à la place », pour décrire seulement (ce n'est pas un verdict) : ancienneté + retard + origine
#        contre le modèle de base, avec les fonctions du contrôle 2. Si le retard fait mieux, les
#        emprunteurs réagissent plus au passé qu'au présent ;
#   Figure B9 : gains hors temps (AUC et erreur de calibration) selon le retard.
# À lire avec prudence : à écart du mois égal, l'écart retardé de k mois = écart du mois + tendance du
# PMMS sur k mois (taux − PMMS(d − k) = taux − PMMS(d) + [PMMS(d) − PMMS(d − k)]). Ajouter un retard
# revient donc presque à ajouter la tendance de H14 : les deux hypothèses ne se séparent pas avec ces
# seules variables.
RETARDS = range(1, 7)
ENONCE_H6 = "On réagit avec retard (comparer les offres et monter un dossier prend des mois)"
lignes_9a, lignes_9c, annees_9 = [], [], []
for k in RETARDS:
    v = f"ecart_r{k}"
    x = ecart_retarde(k).astype(np.float32)
    bornes = decouper(x[app], y_app, "monotone")[0]
    CODES[v] = en_classes(x, bornes)
    NB_CLASSES[v] = len(bornes) + 1
    SENS_ATTENDU[v] = SENS_ATTENDU["ecart_d3"]      # le sens de H6 (0.c), donné avant l'estimation
    NOMS[v] = f"Écart retardé de {k} mois (points)"
    rho_ecart = stats.spearmanr(x[tirage], table["ecart"].to_numpy()[tirage])[0]   # lignes tirées en B1.b
    del x
    # B9.a : en plus de l'écart du mois, LA RÈGLE DE JUGEMENT.
    ligne, annees = juger_variable("H6", ENONCE_H6, "B9", v)
    lignes_9a.append({"retard_mois": k, "nb_classes": NB_CLASSES[v], "spearman_avec_ecart": rho_ecart, **ligne})
    annees_9 += annees
    # B9.c : à la place de l'écart du mois (décrire).
    a_la_place = [v if w == "ecart" else w for w in BASE_MODELE]
    m_c = ajuster(a_la_place)
    n_t, n_h = notes_modele(m_c, 1, y_test), notes_modele(m_c, 3, y_ht)
    g_t, g_h = gains(NOTES_BASE[1], n_t), gains(NOTES_BASE[3], n_h)
    prevision_c, calibration_c = prevision_et_calibration(g_h)
    lignes_9c.append({"retard_mois": k, "modele": " + ".join(NOMS_COURTS.get(w, NOMS[w]) for w in a_la_place),
                      "auc_hors_temps": n_h["auc"], "erreur_calibration_hors_temps": n_h["erreur_calibration"],
                      **{c + "_test": val for c, val in g_t.items()},
                      **{c + "_hors_temps": val for c, val in g_h.items()},
                      "lecture": "le retard fait mieux que l'écart du mois" if prevision_c and calibration_c
                                 else "le retard ne fait pas mieux (prévision ET calibration)"})
    del CODES[v]                                    # libère la mémoire (une colonne de toutes les lignes par retard)
b9a = pd.DataFrame(lignes_9a).set_index("retard_mois")
b9c = pd.DataFrame(lignes_9c).set_index("retard_mois")
print(f"\nB9.a H6 — l'écart retardé EN PLUS de l'écart du mois (LA RÈGLE DE JUGEMENT ; comparé à "
      f"{NOM_BASE} ;\n     attendu : rapport des cotes > 1 ; gain positif = mieux) :")
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 90):
    print(b9a.drop(columns=["hypothese", "enonce", "source"]).round(4).to_string())
enregistrer_csv(b9a.round(6), "B9a_retards_en_plus.csv")
enregistrer_csv(pd.DataFrame(annees_9).set_index(["variable", "annee"]).round(6), "B9a_retards_par_annee.csv")

# --- B9.b  Le verdict de H6 -------------------------------------------------------------------
JUGEMENT_H6 = dict(meilleur_verdict([dict(l, retard_mois=k) for k, l in zip(RETARDS, lignes_9a)]))
retards_meilleurs = [k for k, l in zip(RETARDS, lignes_9a) if l["verdict"] == JUGEMENT_H6["verdict"]]
JUGEMENT_H6["retards_au_meilleur_verdict"] = ", ".join(map(str, retards_meilleurs))
JUGEMENT_H6["raison"] = (f"meilleur verdict des {len(RETARDS)} retards (retard de {JUGEMENT_H6['retard_mois']} mois) : "
                         + JUGEMENT_H6["raison"])
b9b = pd.DataFrame([JUGEMENT_H6]).set_index("hypothese")
print(f"\nB9.b Verdict de H6 (meilleur verdict parmi les {len(RETARDS)} retards de B9.a ; à verdict égal, le plus "
      "court) :")
with pd.option_context("display.width", 250, "display.max_colwidth", 120):
    print(b9b[["variable", "verdict", "retards_au_meilleur_verdict", "raison"]].to_string())
enregistrer_csv(b9b.round(6), "B9b_verdict_h6.csv")

# --- B9.c  À la place de l'écart du mois (décrire) ---------------------------------------------
print(f"\nB9.c H6 — l'écart retardé À LA PLACE de l'écart du mois (comparé à {NOM_BASE} ; gain positif = le "
      "retard fait mieux ; description, pas un verdict) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
    print(b9c.round(4).to_string())
enregistrer_csv(b9c.round(6), "B9c_retards_a_la_place.csv")

# --- Figure B9 : gains hors temps selon le retard ----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, (col, titre) in zip(axes, [("gain_auc_hors_temps", "Gain d'AUC hors temps"),
                                   ("gain_calibration_hors_temps", "Gain d'erreur de calibration hors temps (points)")]):
    ax.plot(b9a.index, b9a[col], "o-", color=BLEU, linewidth=1.8, markersize=5,
            label="en plus de l'écart du mois (B9.a, le test de H6)")
    ax.plot(b9c.index, b9c[col], "o--", color=ORANGE, linewidth=1.8, markersize=5,
            label="à la place de l'écart du mois (B9.c)")
    ax.axhline(0, color=ENCRE_2, linewidth=1, linestyle=":")
    ax.set_xticks(list(RETARDS))
    ax.set_xlabel("retard (mois)")
    ax.set_title(titre, loc="left", fontsize=11, color=ENCRE)
axes[0].legend(frameon=False, fontsize=8, loc="best")
fig.text(0.01, -0.04, f"Source : Freddie Mac (extrait Deloitte), PMMS. Comparaison : {NOM_BASE} "
         f"(régression sur classes). Au-dessus de 0 : mieux. Hors temps : {HT_TEXTE}.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B9_figure_retards.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc2/B9a_retards_en_plus.csv, B9a_retards_par_annee.csv, B9b_verdict_h6.csv,"
      " B9c_retards_a_la_place.csv, B9_figure_retards.png")


# ---------------------------------------------------------------------------
# B10. H16 — l'effet verrou : les écarts très négatifs (numéro du groupe ; mécanisme cité par Deloitte)
# ---------------------------------------------------------------------------
# Quand le taux du marché est bien AU-DESSUS du taux du contrat (écart très négatif), refinancer ne
# rapporte rien ; vendre son bien pour déménager oblige aussi à reprendre un prêt plus cher. Les
# emprunteurs sont « verrouillés » : on s'attend à ce que le remboursement baisse ENCORE quand l'écart
# devient de plus en plus négatif. Deloitte cite cet effet. Il compte surtout pendant le hors temps,
# quand le marché est passé au-dessus du taux de beaucoup de contrats (parts de lignes affichées plus bas).
# Le problème du modèle de base : la plus basse classe de l'écart (≤ BORNE_BAS) met dans le même sac un
# écart un peu négatif et un écart très négatif. Il ne peut donc pas voir un verrou plus fort quand
# l'écart s'enfonce.
# Les sous-classes du verrou (l'exception de H16 écrite en B1.d) : la plus basse classe de l'écart est
# coupée avec les règles de B1.d (decouper « monotone »), sauf la taille minimale : PART_MIN_VERROU des
# lignes d'apprentissage par sous-classe (l'apprentissage contient peu d'écarts très négatifs). Aucune
# borne n'est choisie à la main. Tout écart plus bas que ceux vus en apprentissage reçoit l'effet de la
# sous-classe la plus basse.
# La variable « verrou » est ajoutée au modèle de base : 0 = référence (écart au-dessus de BORNE_BAS, OU
# dans la sous-classe la plus haute du bas, dont l'effet est déjà celui de la classe du bas de l'écart) ;
# 1, 2… = sous-classes de plus en plus basses.
# H16 passe LA RÈGLE DE JUGEMENT (partie 0), avec l'effet propre à H16 (lecture_verrou, B4) :
#   effet (contrôle 1)  : « attendu » si CHAQUE sous-classe rembourse significativement moins que la
#                         référence ET que la sous-classe au-dessus ; « contraire » si une sous-classe
#                         rembourse significativement plus que la référence ; « non significatif » sinon ;
#   utile (contrôle 2)  : prévision ET calibration du hors temps améliorées, face au modèle de base ;
#   stable (contrôle 3) : le même modèle, réestimé sur chaque année du hors temps, a un effet « attendu »
#                         (lecture_verrou) au moins ANNEES_STABLES_MIN années.
#   B10.a ce que disent les données : taux de Y par classe d'écart (sous-classes du verrou, puis classes
#         de B1.d), dans chaque échantillon, et ce que prévoit le modèle de base dans le hors temps ;
#   B10.b l'effet des sous-classes et le verdict de H16 ;
#   B10.c prévu / observé année par année dans le hors temps, sans et avec le verrou ;
#   Figure B10 : taux de Y observé et prévu par classe d'écart, hors temps.
ENONCE_H16 = "L'effet verrou : quand le marché est bien au-dessus du contrat, on rembourse encore moins"
BORNE_BAS = float(CLASSES["ecart"][0])             # haut de la plus basse classe de l'écart (B1.d)
ec = table["ecart"].to_numpy()
print(f"\nB10. Lignes avec un écart ≤ {fr(BORNE_BAS, 2)} point (plus basse classe de l'écart) : "
      f"{pct((ec[app] <= BORNE_BAS).mean())} de l'apprentissage, {pct((ec[MASQUES['hors temps']] <= BORNE_BAS).mean())} "
      f"du hors temps ; écart le plus bas vu en apprentissage : {fr(ec[app].min(), 2)} point, "
      f"dans le hors temps : {fr(ec[MASQUES['hors temps']].min(), 2)} point")

# --- Les sous-classes du verrou ------------------------------------------------------------------
bas_app = app & (ec <= BORNE_BAS)
part_min_bas = PART_MIN_VERROU * app.sum() / bas_app.sum()   # PART_MIN_VERROU de l'apprentissage, parmi les lignes du bas
SOUS_BORNES = (list(decouper(ec[bas_app], Y[bas_app], "monotone", part_min=part_min_bas)[0])
               if part_min_bas < 0.5 else [])                 # au moins deux sous-classes possibles ?
del bas_app
nb_sous = len(SOUS_BORNES)                         # nombre de sous-classes SOUS la référence
sous = en_classes(ec, SOUS_BORNES)                 # 0 = la plus basse … nb_sous = la plus haute du bas
CODES["verrou"] = np.where(ec <= BORNE_BAS, nb_sous - sous, 0).astype(np.int8)
del sous
NB_CLASSES["verrou"] = nb_sous + 1
SENS_ATTENDU["verrou"] = -SENS_ATTENDU["ecart"]    # plus bas que la référence = moins de Y (sens de H2), avant l'estimation
NOMS["verrou"] = "Écart très négatif (verrou)"
etiq_sous = etiquettes(SOUS_BORNES + [BORNE_BAS], False)   # de la plus basse sous-classe à « > BORNE_BAS »
NOMS_SOUS = {c: etiq_sous[nb_sous - c] for c in range(1, nb_sous + 1)}   # code du verrou -> nom
NOM_REFERENCE = f"{etiq_sous[nb_sous]} et au-dessus"
print(f"\nB10. H16 — l'effet verrou (sous-classes sous {fr(BORNE_BAS, 2)} point, règles de B1.d, au moins "
      f"{pct(PART_MIN_VERROU, 0)} des lignes d'apprentissage chacune) : "
      + " | ".join([NOM_REFERENCE + " (référence)"] + [NOMS_SOUS[c] for c in range(1, nb_sous + 1)]))

VARIABLES_VERROU = BASE_MODELE + ["verrou"]
if nb_sous == 0:
    print("     Aucune sous-classe assez grande dans l'apprentissage : l'effet ne peut pas être lu.")
    modele_v = None
    JUGEMENT_H16 = {"hypothese": "H16", "enonce": ENONCE_H16, "source": "B10", "variable": NOMS["verrou"],
                    "effet_apprentissage": "non estimable",
                    "verdict": verdict_hypothese("non estimable", False, False, False, LIEU_VARIABLE, HT_TEXTE)[0],
                    "raison": "aucune sous-classe du verrou assez grande dans l'apprentissage"}
else:
    modele_v = ajuster(VARIABLES_VERROU)
    # Colonnes des sous-classes, de la plus basse (code nb_sous) à la plus haute (code 1) : l'ordre que
    # demande lecture_verrou.
    colonnes_v = {k: j for j, (w, k) in enumerate(modele_v["colonnes"]) if w == "verrou"}
    IDX_VERROU = [colonnes_v[c] for c in range(nb_sous, 0, -1)]
    effet_h16 = lecture_verrou(modele_v, IDX_VERROU)
    notes_v = {k: notes_modele(modele_v, k, y) for k, y in ((1, y_test), (3, y_ht))}
    g_t, g_h = gains(NOTES_BASE[1], notes_v[1]), gains(NOTES_BASE[3], notes_v[3])
    prevision_ok, calibration_ok = prevision_et_calibration(g_h)
    # Contrôle 3 : le même modèle, réestimé sur chaque année du hors temps.
    annees_h16 = []
    for a in np.unique(annee_ligne[MASQUES["hors temps"]]):
        m_a = ajuster(VARIABLES_VERROU, MASQUES["hors temps"] & (annee_ligne == a))
        annees_h16.append({"hypothese": "H16", "annee": int(a), "effet": lecture_verrou(m_a, IDX_VERROU),
                           **{f"odds_ratio_{NOMS_SOUS[c]}": float(np.exp(m_a["beta"][colonnes_v[c]]))
                              for c in range(1, nb_sous + 1)}})
    nb_ht = sum(l["effet"] == "attendu" for l in annees_h16)
    verdict, raison = verdict_hypothese(effet_h16, prevision_ok, calibration_ok,
                                        nb_ht >= ANNEES_STABLES_MIN, LIEU_VARIABLE, HT_TEXTE)
    JUGEMENT_H16 = {"hypothese": "H16", "enonce": ENONCE_H16, "source": "B10", "variable": NOMS["verrou"],
                    "compare_a": nom_regression(BASE_MODELE), "effet_apprentissage": effet_h16,
                    "annees_sens_attendu_hors_temps": f"{nb_ht} / {len(annees_h16)}",
                    **{c + "_test": val for c, val in g_t.items()},
                    **{c + "_hors_temps": val for c, val in g_h.items()},
                    "prevu_sur_observe_hors_temps_sans": NOTES_BASE[3]["prevu_sur_observe"],
                    "prevu_sur_observe_hors_temps_avec": notes_v[3]["prevu_sur_observe"],
                    "verdict": verdict, "raison": raison}
    # L'effet de chaque sous-classe : contre la référence, et contre la sous-classe juste au-dessus.
    V = modele_v["var_groupee"]
    lignes_10b = []
    for c in range(1, nb_sous + 1):
        j = colonnes_v[c]
        b, e = modele_v["beta"][j], float(np.sqrt(V[j, j]))
        if c > 1:                                  # au-dessus : la sous-classe de code c − 1
            i = colonnes_v[c - 1]
            d, e_d = b - modele_v["beta"][i], float(np.sqrt(V[j, j] + V[i, i] - 2 * V[i, j]))
        else:                                      # au-dessus : la référence
            d, e_d = b, e
        lignes_10b.append({"sous_classe": NOMS_SOUS[c], "coefficient": b, "z_contre_reference": b / e,
                           "odds_ratio": np.exp(b), "or_bas_95": np.exp(b - Z_5_POUR_CENT * e),
                           "or_haut_95": np.exp(b + Z_5_POUR_CENT * e),
                           "z_contre_sous_classe_au_dessus": d / e_d,
                           "lignes_apprentissage": int((CODES["verrou"][app] == c).sum()),
                           "lignes_hors_temps": int((CODES["verrou"][MASQUES["hors temps"]] == c).sum())})
    b10b = pd.DataFrame(lignes_10b).set_index("sous_classe")

# --- B10.a  Ce que disent les données ---------------------------------------------------------
# Classes de description : les sous-classes du verrou, puis les classes de l'écart de B1.d (aucune borne
# choisie à la main).
bornes_desc = SOUS_BORNES + list(CLASSES["ecart"])
classe_desc = en_classes(ec, bornes_desc)
noms_desc = etiquettes(bornes_desc, False)
prevu_ae_ht = prevoir(modele_ae, MASQUES["hors temps"])
prevu_v_ht = (prevoir(modele_v, MASQUES["hors temps"]) if modele_v is not None
              else np.full(int(MASQUES["hors temps"].sum()), np.nan))
lignes_10a = []
for k, nom_c in enumerate(noms_desc):
    ligne = {"classe_ecart": nom_c}
    for nom_ech in ("apprentissage", "test", "hors temps"):
        dans = MASQUES[nom_ech] & (classe_desc == k)
        ligne[f"part_{nom_ech}"] = dans.sum() / MASQUES[nom_ech].sum()
        ligne[f"taux_Y_{nom_ech}"] = Y[dans].mean() if dans.any() else np.nan
    dans_ht = classe_desc[MASQUES["hors temps"]] == k
    ligne["lignes_hors_temps"] = int(dans_ht.sum())
    ligne["prevu_sans_verrou_hors_temps"] = prevu_ae_ht[dans_ht].mean() if dans_ht.any() else np.nan
    ligne["prevu_avec_verrou_hors_temps"] = prevu_v_ht[dans_ht].mean() if dans_ht.any() else np.nan
    lignes_10a.append(ligne)
b10a = pd.DataFrame(lignes_10a).set_index("classe_ecart")
print(f"\nB10.a Taux de Y par classe d'écart (sous-classes du verrou, puis classes de B1.d ; dans le hors temps,"
      f"\n      taux prévus par {NOM_BASE}, sans et avec le verrou) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b10a.round(4).to_string())
enregistrer_csv(b10a.round(6), "B10a_taux_par_classe.csv")

# --- B10.b  L'effet des sous-classes et le verdict ------------------------------------------------
if modele_v is not None:
    print(f"\nB10.b Effet des sous-classes du verrou (à ancienneté et écart égaux ; référence : {NOM_REFERENCE} ;"
          f"\n      attendu : chaque sous-classe significativement sous la référence ET sous celle d'au-dessus, "
          f"|z| ≥ {fr(Z_5_POUR_CENT, 2)}) :")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(b10b.round(4).to_string())
    print("\n     Effet de chaque année du hors temps (contrôle 3) :")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(pd.DataFrame(annees_h16).set_index("annee").drop(columns="hypothese").round(4).to_string())
    enregistrer_csv(b10b.round(6), "B10b_effet_verrou.csv")
    enregistrer_csv(pd.DataFrame(annees_h16).set_index("annee").round(6), "B10b_verrou_par_annee.csv")
b10_verdict = pd.DataFrame([JUGEMENT_H16]).set_index("hypothese")
print("\n     Verdict de H16 (LA RÈGLE DE JUGEMENT, effet lu par lecture_verrou) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 120):
    print(b10_verdict.drop(columns=["enonce", "source"]).round(4).to_string())
enregistrer_csv(b10_verdict.round(6), "B10b_verdict_h16.csv")

# --- B10.c  Année par année dans le hors temps ------------------------------------------------
if modele_v is not None:
    y_h, an_h = Y[MASQUES["hors temps"]], annee_ligne[MASQUES["hors temps"]]
    ec_h = ec[MASQUES["hors temps"]]
    lignes_10c = []
    for a in np.unique(an_h):
        d = an_h == a
        lignes_10c.append({"annee": int(a), "taux_Y_observe": y_h[d].mean(),
                           "part_lignes_sous_borne_bas": (ec_h[d] <= BORNE_BAS).mean(),
                           "prevu_sur_observe_sans_verrou": prevu_ae_ht[d].mean() / y_h[d].mean(),
                           "prevu_sur_observe_avec_verrou": prevu_v_ht[d].mean() / y_h[d].mean()})
    b10c = pd.DataFrame(lignes_10c).set_index("annee")
    print(f"\nB10.c Hors temps, année par année : prévu / observé de {NOM_BASE}, sans et avec le verrou :")
    print(b10c.round(4).to_string())
    enregistrer_csv(b10c.round(6), "B10c_par_annee.csv")
    del ec_h

# Lecture descriptive, sans modèle (pas un verdict) : dans le hors temps, le taux observé baisse-t-il
# quand l'écart s'enfonce, dans les classes du bas (sous-classes du verrou et classe du bas) ?
bas_desc = b10a.iloc[:nb_sous + 1]
bas_desc = bas_desc[bas_desc["lignes_hors_temps"] > 0]
baisse_ht = bool(len(bas_desc) >= 2 and np.all(np.diff(bas_desc["taux_Y_hors temps"].to_numpy()) >= 0))
print(f"\n      Description : dans le hors temps, le taux observé baisse-t-il quand l'écart s'enfonce (classes du "
      f"bas) ? {'oui' if baisse_ht else 'non'}")

# --- Figure B10 --------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 4.6))
x = np.arange(len(b10a))
ax.plot(x, b10a["taux_Y_apprentissage"], "o-", color=ENCRE_2, linewidth=1.6, markersize=4,
        label=f"observé, apprentissage {APP_TEXTE}")
ax.plot(x, b10a["taux_Y_hors temps"], "o-", color=BLEU, linewidth=2, markersize=5, label=f"observé, hors temps {HT_TEXTE}")
ax.plot(x, b10a["prevu_sans_verrou_hors_temps"], "s--", color=ORANGE, linewidth=1.6, markersize=4,
        label=f"prévu hors temps, {NOM_BASE}")
if modele_v is not None:
    ax.plot(x, b10a["prevu_avec_verrou_hors_temps"], "^:", color=VERT, linewidth=1.6, markersize=4,
            label="prévu hors temps, avec le verrou")
ax.set_xticks(x)
ax.set_xticklabels(b10a.index, rotation=35, ha="right", fontsize=8)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_ylim(bottom=0)
ax.set_xlabel("écart = taux du contrat − PMMS (points) ; à gauche : marché bien au-dessus du contrat")
ax.set_ylabel("Taux de Y")
ax.set_title("Taux de Y par classe d'écart : le verrou", loc="left", fontsize=12, color=ENCRE)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.text(0.01, -0.06, "Source : Freddie Mac (extrait Deloitte), PMMS. Classes : sous-classes du verrou, puis classes "
         "de l'écart (B1.d). Une classe sans ligne n'a pas de point.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B10_figure_verrou.png", dpi=150, bbox_inches="tight")
plt.close(fig)
del CODES["verrou"], ec, classe_desc
print("    -> sorties/bloc2/B10a_taux_par_classe.csv, B10b_effet_verrou.csv, B10b_verrou_par_annee.csv,"
      " B10b_verdict_h16.csv, B10c_par_annee.csv, B10_figure_verrou.png")


# ---------------------------------------------------------------------------
# Outil commun à B11 et B12 : une série de marché par ligne
# ---------------------------------------------------------------------------
def serie_par_ligne(serie):
    """Valeur d'une série mensuelle (index AAAAMM, lire_fred de cadre.py) au mois d de chaque ligne.
    Arrête le script si un mois des données manque : retélécharger la série (une valeur inventée
    fausserait le test sans le dire)."""
    num = np.asarray(vers_numero(serie.index.to_numpy()), dtype=np.int64)
    debut_s = int(num.min())
    tableau = np.full(int(num.max()) - debut_s + 1, np.nan)
    tableau[num - debut_s] = serie.to_numpy(dtype=float)
    i = mois - debut_s
    dedans = (i >= 0) & (i < len(tableau))
    valeur = np.full(len(mois), np.nan)
    valeur[dedans] = tableau[i[dedans]]
    manque = np.isnan(valeur)
    if manque.any():
        raise ValueError(f"{serie.name} ne couvre pas tous les mois des données (de "
                         f"{int(vers_aaaamm(mois[manque].min()))} à {int(vers_aaaamm(mois[manque].max()))}) : "
                         f"retélécharger donnees/externes/{serie.name}.csv")
    return valeur


# ---------------------------------------------------------------------------
# B11. H17 à H19 : trois hypothèses tirées des fiches de lecture
# ---------------------------------------------------------------------------
# Trois mécanismes de la littérature qui n'étaient pas encore testés. Chacun a sa variable, connue à la
# date d, et son sens attendu, écrits AVANT de lire les résultats :
#   H17 saison (fiche 5) : on déménage surtout de mai à août (année scolaire, beau temps), et vendre son
#       logement oblige à rembourser le prêt. Variable : la date d tombe de mai à août (MOIS_SAISON) ou
#       non. Attendu : + . Réserve écrite d'avance : Y regarde les 12 mois qui suivent d, et toute fenêtre
#       de 12 mois contient exactement un été. L'effet de la saison sur Y devrait donc être faible ; s'il
#       est fort, la saison reconnaît sans doute autre chose (des mois particuliers de certaines années).
#   H18 taux d'origine au-dessus du marché (« SATO », fiche 2) : un emprunteur qui a signé bien au-dessus
#       du PMMS de son mois d'octroi était moins informé, ou plus risqué : à écart égal, il réagit MOINS
#       quand une occasion de refinancer se présente. C'est une INTERACTION : « SATO haut » (écart à
#       l'origine au-dessus de sa médiane dans l'apprentissage) × « occasion favorable » (écart du mois >
#       SEUIL_OCCASION, le seuil de H7). Attendu : − . Une interaction ne se lit qu'avec ses deux effets
#       simples dans le modèle : sinon son coefficient reprend aussi l'effet propre de « SATO haut » ou
#       de « occasion favorable », et on ne teste plus H18. Les deux modèles comparés contiennent donc
#       « SATO haut » et « occasion favorable » (des contrôles, sans sens attendu) ; seule l'interaction
#       est ajoutée et jugée (juger_variable, option base).
#   H19 pente de la courbe des taux (fiches 4, 5, 6) : Treasury 10 ans − Treasury 2 ans (série FRED
#       T10Y2Y, moyenne du mois d). Par la théorie des anticipations, un taux long est à peu près la
#       moyenne des taux courts attendus : une pente forte annonce des taux plus hauts, on a intérêt à
#       refinancer TOUT DE SUITE ; une courbe inversée annonce des baisses, on attend. Variable continue
#       (un coefficient par point de pente, VALEURS, B4). Attendu : + . Limites : la pente contient aussi
#       une prime de risque ; elle mesure les anticipations des marchés, pas celles des ménages ; et elle
#       est la même pour tous les prêts un mois donné, elle peut donc reconnaître une période (le piège
#       de la tendance, H14).
# Chaque hypothèse passe LA RÈGLE DE JUGEMENT entière (juger_variable, B4), exactement comme H2, H5, H7
# et H14 en B7 : la variable est ajoutée au modèle de base et comparée au modèle de base.
# Une variable qui coïncide exactement avec des classes déjà dans le modèle (par exemple si la médiane de
# l'écart à l'origine tombe sur une borne de ses classes) n'apporte rien : ajuster la laisse de côté
# (B4), la règle est la même pour tous les modèles.
#   B11.a ce que valent les variables dans chaque échantillon ;
#   B11.b coefficients, gains et verdicts ;
#   B11.c l'effet année par année ;
#   Figure B11 : l'effet année par année (rapport des cotes et son intervalle de confiance).
MOIS_SAISON = (5, 8)                                             # de mai à août (H17)
mois_civil = mois % 12 + 1                                       # 1 = janvier, …, 12 = décembre
CODES["saison"] = ((mois_civil >= MOIS_SAISON[0]) & (mois_civil <= MOIS_SAISON[1])).astype(np.int8)
del mois_civil
ec_origine = table["ecart_origine"].to_numpy()                   # sans manquant (B2 s'arrête sinon)
MEDIANE_SATO = float(np.median(ec_origine[app]))
CODES["sato"] = (ec_origine > MEDIANE_SATO).astype(np.int8)
CODES["favorable"] = (table["ecart"].to_numpy() > SEUIL_OCCASION).astype(np.int8)
CODES["sato_x_occasion"] = (CODES["sato"] & CODES["favorable"]).astype(np.int8)
del ec_origine
pente_ligne = serie_par_ligne(lire_fred("T10Y2Y"))
VALEURS["pente"], CODES["pente"] = np.unique(pente_ligne, return_inverse=True)
CODES["pente"] = CODES["pente"].astype(np.int16)                 # un code par mois distinct
VARIABLES_11 = ("saison", "sato", "favorable", "sato_x_occasion")
for v in VARIABLES_11:
    NB_CLASSES[v] = 2
NB_CLASSES["pente"] = len(VALEURS["pente"])
NOMS.update({"saison": "Date d de mai à août", "sato": "Écart à l'origine au-dessus de la médiane (SATO haut)",
             "favorable": f"Occasion favorable (écart > {fr(SEUIL_OCCASION, 1)} point)",
             "sato_x_occasion": "SATO haut × occasion favorable",
             "pente": "Pente Treasury 10 ans − 2 ans (points)"})
# Sens attendus de saison, sato_x_occasion et pente : écrits en 0.c (SENS_ATTENDU). SATO haut et occasion
# favorable seuls sont des contrôles (sans sens attendu).
BASE_H18 = BASE_MODELE + ["sato", "favorable"]                   # les deux effets simples de l'interaction
HYPOTHESES_11 = [
    ("H17", "On rembourse plus de mai à août (saison des déménagements)", "fiche 5", "saison", None),
    ("H18", "À écart égal, un prêt signé au-dessus du marché réagit moins à une occasion", "fiche 2",
     "sato_x_occasion", BASE_H18),
    ("H19", "Pente forte : on refinance tout de suite ; courbe inversée : on attend", "fiches 4, 5, 6",
     "pente", None)]
print(f"\nB11. H17 à H19 (point de départ : {NOM_BASE} ; pour H18 : {nom_regression(BASE_H18)}) ;\n"
      f"     SATO haut = écart à l'origine > {fr(MEDIANE_SATO, 2)} point (médiane de l'apprentissage) ; "
      f"occasion favorable = écart > {fr(SEUIL_OCCASION, 1)} point")

# --- B11.a  Ce que valent les variables ---------------------------------------------------------
lignes_11a = []
for nom_ech in ("apprentissage", "test", "hors temps"):
    msk = MASQUES[nom_ech]
    y_k = Y[msk]
    for v in VARIABLES_11:
        un = CODES[v][msk] == 1
        lignes_11a.append({"variable": NOMS[v], "echantillon": nom_ech, "part_lignes_a_1": un.mean(),
                           "taux_Y_si_1": y_k[un].mean() if un.any() else np.nan,
                           "taux_Y_si_0": y_k[~un].mean() if (~un).any() else np.nan})
    p_k = pente_ligne[msk]
    lignes_11a.append({"variable": NOMS["pente"], "echantillon": nom_ech, "pente_moyenne": p_k.mean(),
                       "pente_min": p_k.min(), "pente_max": p_k.max(), "part_lignes_courbe_inversee": (p_k < 0).mean()})
b11a = pd.DataFrame(lignes_11a).set_index(["variable", "echantillon"])
print("\nB11.a Les variables dans chaque échantillon (part des lignes et taux de Y ; pour la pente : valeurs) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b11a.round(4).to_string())
enregistrer_csv(b11a.round(6), "B11a_variables.csv")

# --- B11.b et B11.c  LA RÈGLE DE JUGEMENT pour chaque hypothèse ------------------------------------
lignes_11b, lignes_11c = [], []
for code_h, enonce, source, v, base in HYPOTHESES_11:
    ligne, annees = juger_variable(code_h, enonce, source, v, base=base)
    lignes_11b.append(ligne)
    lignes_11c += annees
b11b = pd.DataFrame(lignes_11b).set_index("hypothese")
b11c = pd.DataFrame(lignes_11c)
print("\nB11.b LA RÈGLE DE JUGEMENT (modèle jugé = comparaison + la variable, appris sur l'apprentissage ; rapport"
      "\n      des cotes : saison et interaction = « 1 » contre « 0 » ; pente = par point ; gain positif = mieux) :")
with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 90):
    print(b11b.drop(columns=["enonce", "raison"]).round(4).to_string())
    print()
    print(b11b[["verdict", "raison"]].to_string())
enregistrer_csv(b11b.round(6), "B11b_verdicts.csv")
vue_11c = b11c.assign(cellule=[f"{fr(o, 3):>5} {SYMBOLE[l]}" if np.isfinite(o) else "   —   "
                               for o, l in zip(b11c["odds_ratio"], b11c["lecture"])])
print(f"\nB11.c Rapport des cotes année par année (✓ = sens attendu, ✗ = contraire, · = non significatif à "
      f"{pct(RISQUE, 0)}) :")
with pd.option_context("display.width", 200):
    print(vue_11c.pivot(index="annee", columns="hypothese", values="cellule").to_string())
enregistrer_csv(b11c.set_index(["hypothese", "annee"]).round(6), "B11c_effets_par_annee.csv")

# --- Figure B11 ------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, len(HYPOTHESES_11), figsize=(5 * len(HYPOTHESES_11), 4.2))
for ax, (code_h, enonce, source, v, base) in zip(axes, HYPOTHESES_11):
    d = b11c[b11c["hypothese"] == code_h]
    for k, nom_ech, texte in ((0, "apprentissage", APP_TEXTE), (3, "hors temps", HT_TEXTE)):
        de = d[d["echantillon"] == nom_ech]
        ax.vlines(de["annee"], de["or_bas_95"], de["or_haut_95"], color=COULEURS_ECH[k], linewidth=2)
        ax.plot(de["annee"], de["odds_ratio"], "o", color=COULEURS_ECH[k], markersize=5,
                label=f"{texte} ({nom_ech})")
    ax.axhline(1, color=ENCRE_2, linewidth=1, linestyle=":")
    ax.axvspan(ANNEE_MISE - 0.5, ANNEE_MISE + 0.5, color=GRILLE, alpha=0.8, linewidth=0)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:g}".replace(".", ",")))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(f"{code_h} : {NOMS[v]}\n(attendu {'> 1' if SENS_ATTENDU[v] > 0 else '< 1'} ; "
                 f"verdict : {b11b.loc[code_h, 'verdict']})", loc="left", fontsize=9, color=ENCRE)
axes[0].set_ylabel("Rapport des cotes (échelle log)")
axes[0].legend(frameon=False, fontsize=8, loc="best")
fig.text(0.01, -0.04, f"Source : Freddie Mac (extrait Deloitte), PMMS, FRED (T10Y2Y). Modèle jugé (B11.b), estimé "
         f"année par année ; trait : intervalle à {pct(1 - RISQUE, 0)} (erreurs groupées par prêt). "
         f"{MISE_TEXTE} (gris) non utilisée.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B11_figure_effets_par_annee.png", dpi=150, bbox_inches="tight")
plt.close(fig)
for v in VARIABLES_11 + ("pente",):                              # libère la mémoire
    del CODES[v]
del pente_ligne
print("    -> sorties/bloc2/B11a_variables.csv, B11b_verdicts.csv, B11c_effets_par_annee.csv,"
      " B11_figure_effets_par_annee.png")


# ---------------------------------------------------------------------------
# B12. Quelle courbe de marché ? Le PMMS face au Treasury 10 ans
# ---------------------------------------------------------------------------
# Deloitte demande de DÉFINIR la courbe de marché de référence. Nous avons pris le PMMS (0.c : c'est le
# taux proposé aux ménages). Ici, on le vérifie avec les données : on refait l'écart avec le taux de
# l'État à 10 ans (série FRED DGS10, moyenne du mois d), la référence des marchés financiers pour les
# prêts immobiliers, et on compare deux modèles qui ne diffèrent QUE par l'écart :
#   écart PMMS     = taux du contrat − PMMS du mois (15 ou 30 ans selon le prêt) : le modèle de base ;
#   écart Treasury = taux du contrat − Treasury 10 ans du mois (le même pour tous les prêts) : le modèle
#                    de base où l'écart PMMS est remplacé par l'écart Treasury.
# L'écart Treasury est préparé comme toutes les variables : classes sur l'apprentissage avec la règle de
# B1.d (decouper « monotone », en_classes), même sens attendu que l'écart PMMS (0.c).
# La comparaison se lit avec les fonctions du contrôle 2 (gains, prevision_et_calibration, B4) : la
# même définition de « mieux prévoir » et « mieux calibrer » que partout. Ce n'est PAS un verdict
# d'hypothèse : le choix du PMMS a été fait avant (0.c) ; B12 dit seulement si les données le confirment.
# Attendu : le PMMS fait mieux, parce que la marge entre le taux proposé aux ménages et le taux de l'État
# change avec le temps (risque de remboursement, coûts des banques) ; l'écart Treasury mélange le gain de
# l'emprunteur et cette marge.
#   B12.a les deux modèles sur le test et le hors temps ;
#   B12.b la marge PMMS 30 ans − Treasury 10 ans, année par année ;
#   Figure B12 : PMMS 30 ans, Treasury 10 ans et leur marge, mois par mois.
dgs10 = lire_fred("DGS10")
x_tresor = (taux_contrat[pos] - serie_par_ligne(dgs10)).astype(np.float32)
bornes_tresor = decouper(x_tresor[app], y_app, "monotone")[0]
CODES["ecart_tresor"] = en_classes(x_tresor, bornes_tresor)
NB_CLASSES["ecart_tresor"] = len(bornes_tresor) + 1
NOMS["ecart_tresor"] = "Écart au Treasury 10 ans (points)"
NOMS_COURTS["ecart_tresor"] = "écart Treasury"
SENS_ATTENDU["ecart_tresor"] = SENS_ATTENDU["ecart"]          # même mécanisme, autre courbe (0.c)
rho_tresor = stats.spearmanr(x_tresor[tirage], table["ecart"].to_numpy()[tirage])[0]   # lignes tirées en B1.b
del x_tresor
VARIABLES_TRESOR = ["ecart_tresor" if w == "ecart" else w for w in BASE_MODELE]
NOM_TRESOR = nom_regression(VARIABLES_TRESOR)
modele_tresor = ajuster(VARIABLES_TRESOR)
NOTES_TRESOR = {k: notes_modele(modele_tresor, k, y) for k, y in ((1, y_test), (3, y_ht))}
lignes_12a = []
for k, nom_ech in ((1, "test"), (3, "hors temps")):
    for nom_mod, notes in ((NOM_BASE, NOTES_BASE), (NOM_TRESOR, NOTES_TRESOR)):
        lignes_12a.append({"echantillon": nom_ech, "modele": nom_mod, **notes[k]})
b12a = pd.DataFrame(lignes_12a).set_index(["echantillon", "modele"])
# gain positif = le PMMS fait mieux que le Treasury
GAINS_PMMS = {nom_ech: gains(NOTES_TRESOR[k], NOTES_BASE[k]) for k, nom_ech in ((1, "test"), (3, "hors temps"))}
PREVISION_PMMS, CALIBRATION_PMMS = prevision_et_calibration(GAINS_PMMS["hors temps"])
print(f"\nB12.a Le PMMS face au Treasury 10 ans (classes de l'écart Treasury : {NB_CLASSES['ecart_tresor']} ; "
      f"Spearman entre les deux écarts : {fr(rho_tresor, 2)}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b12a.round(4).to_string())
    print("\n     Gains du PMMS sur le Treasury (positif = le PMMS fait mieux) :")
    print(pd.DataFrame(GAINS_PMMS).T.round(4).to_string())
print(f"     Hors temps (fonctions du contrôle 2) : le PMMS prévoit mieux : {'oui' if PREVISION_PMMS else 'non'} ; "
      f"il calibre mieux : {'oui' if CALIBRATION_PMMS else 'non'} (lecture, pas un verdict)")
enregistrer_csv(b12a.round(6), "B12a_pmms_contre_treasury.csv")
enregistrer_csv(pd.DataFrame(GAINS_PMMS).T.round(6).rename_axis("echantillon"), "B12a_gains_pmms.csv")

# --- B12.b  La marge PMMS 30 ans − Treasury 10 ans ---------------------------------------------
marche = pd.DataFrame({"pmms30": pmms["pmms30"], "treasury10": dgs10}).dropna()
marche = marche[(marche.index >= vers_aaaamm(mois.min())) & (marche.index <= vers_aaaamm(mois.max()))]
marche["marge"] = marche["pmms30"] - marche["treasury10"]
b12b = marche.groupby(marche.index // 100).mean()
b12b.index.name = "annee"
print("\nB12.b PMMS 30 ans, Treasury 10 ans et leur marge (moyenne des mois de l'année, en points) :")
print(b12b.round(2).to_string())
enregistrer_csv(b12b.round(4), "B12b_marge_pmms_treasury.csv")

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
dates_m = pd.to_datetime(marche.index.astype(str), format="%Y%m")
axes[0].plot(dates_m, marche["pmms30"], color=BLEU, linewidth=2, label="PMMS 30 ans (taux proposé aux ménages)")
axes[0].plot(dates_m, marche["treasury10"], color=ORANGE, linewidth=2, label="Treasury 10 ans (taux de l'État)")
axes[0].set_ylabel("Taux (%)")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
axes[1].plot(dates_m, marche["marge"], color=ENCRE, linewidth=1.8)
axes[1].set_ylabel("Marge (points)")
for ax in axes:
    ax.axvspan(DATE_MISE, DATE_HT, color=GRILLE, alpha=0.8, linewidth=0)
    ax.axvline(DATE_HT, color=ENCRE_2, linewidth=1, linestyle=":")
axes[0].set_title("Deux courbes de marché : le PMMS et le Treasury 10 ans", loc="left", fontsize=12, color=ENCRE)
fig.text(0.01, -0.02, f"Source : Freddie Mac (PMMS), FRED (DGS10) ; moyennes mensuelles. Gris : {MISE_TEXTE} (non utilisée) ; "
         f"pointillé : début du hors temps ({HT_TEXTE}).", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B12_figure_courbes.png", dpi=150, bbox_inches="tight")
plt.close(fig)
del CODES["ecart_tresor"]
print("    -> sorties/bloc2/B12a_pmms_contre_treasury.csv, B12a_gains_pmms.csv, B12b_marge_pmms_treasury.csv,"
      " B12_figure_courbes.png")


# ---------------------------------------------------------------------------
# B13. Le récapitulatif : toutes les hypothèses, au même endroit
# ---------------------------------------------------------------------------
# Chaque hypothèse a été jugée une seule fois, dans sa partie (B7 à B11), avec LA RÈGLE DE JUGEMENT de la
# partie 0. Ici, on ne refait aucun calcul : on reprend les jugements tels quels (JUGEMENTS_7, JUGEMENT_H6,
# JUGEMENT_H16, B11.b). Deux sortes de lignes :
#   « verdict »     : LE verdict de l'hypothèse ;
#   « sensibilité » : les autres mesures de H7 (B8). Elles disent si le verdict dépend de la façon de
#                     compter ; elles ne remplacent pas le verdict de B7 (mesure choisie avant, en B2).
# À côté, pour information, les coupures de B6 (longue histoire) : sur combien d'années de test l'ajout
# aide (prévision ET calibration, mêmes fonctions que le contrôle 2), avant et pendant le hors temps,
# pour les deux schémas d'apprentissage. Ces colonnes ne changent aucun verdict.
JUGEMENTS_13 = ([("verdict", JUGEMENTS_7[h]) for h in ORDRE_H_7]
                + [("sensibilité", dict(l, hypothese=f"H7 — {mesure}", enonce=l_8["libelle"]))
                   for (mesure, l_8), l in zip(b8a.iloc[1:].iterrows(), lignes_8a[1:])]
                + [("verdict", JUGEMENT_H6), ("verdict", JUGEMENT_H16)]
                + [("verdict", l) for l in lignes_11b])
aide_6 = b6c.set_index(["schema", "hypothese", "periode"])["aide_sur_coupures"]
COLONNES_6 = [(schema, periode) for schema in ("cumulée", "glissante") for periode in (AVANT_HT_6, PENDANT_HT_6)]
lignes_13 = []
for role, j in JUGEMENTS_13:
    ligne = {"hypothese": j["hypothese"], "role": role, "enonce": j["enonce"], "source": j["source"],
             "verdict": j["verdict"], "raison": j["raison"]}
    h = j["hypothese"].split()[0]                 # « H7 (mesure) » -> H7 : B6 ne teste que la mesure de B7
    for schema, periode in COLONNES_6:
        cle = (schema, h, periode)
        ligne[f"B6_{schema}_{periode}".replace(" ", "_")] = (aide_6[cle] if role == "verdict" and cle in aide_6.index
                                                             else "—")
    lignes_13.append(ligne)
b13 = pd.DataFrame(lignes_13)
b13["numero"] = [int(h.split()[0][1:]) for h in b13["hypothese"]]
b13 = b13.sort_values("numero", kind="stable").drop(columns="numero").set_index("hypothese")
assert b13["verdict"].isin(ORDRE_VERDICTS).all(), "verdict hors de la liste de la partie 0"
print("\nB13. Récapitulatif de toutes les hypothèses (jugement de la partie indiquée, repris tel quel ; B6 : "
      "coupures où l'ajout aide, pour information) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 70):
    print(b13.drop(columns="raison").to_string())
    print()
    print(b13[["verdict", "raison"]].to_string())
print("\n     Nombre de verdicts (lignes « verdict » seulement) : "
      + " ; ".join(f"{v} {int((b13.loc[b13['role'] == 'verdict', 'verdict'] == v).sum())}" for v in ORDRE_VERDICTS))
enregistrer_csv(b13, "B13_recapitulatif_hypotheses.csv")
print("    -> sorties/bloc2/B13_recapitulatif_hypotheses.csv")


# ===========================================================================
# PARTIE E — CHOISIR PUIS ÉVALUER LE MODÈLE FINAL (B14, B15)
# ===========================================================================


# ---------------------------------------------------------------------------
# B14. Le choix du modèle final, sur les années de test d'AVANT le hors temps
# ---------------------------------------------------------------------------
#   B14.a le classement des candidats, coupure par coupure (B6, longue histoire) ;
#   B14.b l'évaluation neutre du choix, sur les années de test du hors temps ;
#   B14.c la fiche du modèle retenu.
# Le type de modèle ET ses variables sont choisis ici, sur les années de test d'avant le hors temps
# (apprentissage cumulé, B6). Le hors temps n'aide pas à choisir : il reste un juge neutre, lu seulement
# après le choix. Plusieurs années de test valent mieux qu'une seule période : un choix fait sur une
# seule coupure peut tenir à un hasard de calendrier.
# Les candidats, écrits sans regarder les résultats :
#   les régressions de B6 qui partent du modèle de base (BASE_MODELE, B4) : le modèle de base, le modèle
#   de base + chaque variable d'hypothèse, le modèle complet (REGRESSIONS_6) ;
#   les deux LightGBM de B5 (complet, sans tendance ; LIGHTGBM_6).
# Règle de classement : la même idée que le contrôle 2 (prévision ET calibration, chacune compte pareil).
#   Chaque année de test, on range les candidats (rang 1 = le meilleur) sur l'AUC, le Brier, la log-loss
#   et l'erreur de calibration ;
#   rang de prévision   = moyenne des rangs d'AUC, de Brier et de log-loss ;
#   rang de calibration = rang de l'erreur de calibration ;
#   rang de l'année     = moyenne des deux.
# On fait la moyenne des rangs de l'année sur les années de test d'avant le hors temps : le plus petit
# gagne (égalité : le plus petit Brier moyen).
CANDIDATS_14 = {**{nom: vs for nom, vs in REGRESSIONS_6.items() if all(w in vs for w in BASE_MODELE)},
                **LIGHTGBM_6}
# La règle est écrite une fois (classer_candidats, regles.py, section 18) : le bloc 3 (C13) l'applique telle quelle.
b14a, b14b = classer_candidats(b6a, CANDIDATS_14, ANNEE_HT)
MODELE_RETENU = b14a.index[0]
VARIABLES_FINALES = CANDIDATS_14[MODELE_RETENU]
RETENU_LIGHTGBM = MODELE_RETENU in LIGHTGBM_6           # le type du modèle retenu (B15 à B19)
# b14b : l'évaluation neutre, faite APRÈS le choix (les mêmes mesures sur les années de test du hors temps).
print(f"\nB14.a Choix du modèle final sur les coupures d'avant le hors temps ({AVANT_HT_6}, longue histoire ;"
      " rang 1 = le meilleur ; rang moyen = moitié prévision, moitié calibration) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b14a.round(4).to_string())
print(f"     Modèle retenu : {MODELE_RETENU} ; variables : {', '.join(NOMS[v] for v in VARIABLES_FINALES)}")
print(f"\nB14.b Évaluation neutre, faite APRÈS le choix (moyennes sur les {PENDANT_HT_6}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b14b.round(4).to_string())
retenu = b14a.loc[MODELE_RETENU]
b14c = pd.DataFrame([{
    "modele_retenu": MODELE_RETENU,
    "type": "LightGBM" if RETENU_LIGHTGBM else "régression sur classes",
    "variables": ", ".join(NOMS[v] for v in VARIABLES_FINALES),
    "choisi_sur": f"{AVANT_HT_6} (longue histoire)",
    "rang_moyen": retenu["rang_moyen"],
    "annees_premier": f"{int(retenu['annees_premier'])} / {int(retenu['annees_de_test'])}",
    **{f"{c}_tests_hors_temps": b14b.loc[MODELE_RETENU, c]
       for c in ("auc", "brier", "log_loss", "erreur_calibration", "prevu_sur_observe")}}],
    index=pd.Index(["bloc taux"], name="modele_final"))
enregistrer_csv(b14a.round(6), "B14a_choix_du_modele.csv")
enregistrer_csv(b14b.round(6), "B14b_evaluation_hors_temps.csv")
enregistrer_csv(b14c.round(6), "B14c_modele_final.csv")
print("    -> sorties/bloc2/B14a_choix_du_modele.csv, B14b_evaluation_hors_temps.csv, B14c_modele_final.csv")


# ---------------------------------------------------------------------------
# B15. Évaluer le modèle final, face aux autres, sur le hors temps
# ---------------------------------------------------------------------------
# Une banque utilise son modèle pour les années À VENIR. Le juge principal est donc le HORS TEMPS
# (HT_TEXTE), que personne n'a utilisé pour construire ou choisir les modèles : B15 MESURE
# seulement ; le choix du modèle final se fait en B14, sur les coupures d'avant le hors temps.
# Le test sert de second regard (autres prêts, mêmes mois que l'apprentissage).
# Tous les modèles de B3 à B5 sont comparés, avec le modèle retenu en B14 (ajouté s'il n'y est pas).
#   B15.a le tableau de synthèse : classement (AUC, Gini), justesse des prévisions (Brier, log-loss),
#        calibration (prévu / observé, erreur de calibration) et stabilité (écart d'AUC entre test
#        et hors temps, PSI du score entre apprentissage et hors temps) ;
#   B15.b la calibration : par part de prévision, taux prévu contre taux observé ;
#   B15.c année par année : AUC et prévu / observé, chaque année du test et du hors temps ;
#   B15.d les indicateurs d'association (c, Somers' D, Gamma, Tau-a) et la courbe CAP (Accuracy Ratio) ;
#   B15.e le hors temps limité aux prêts du TEST (jamais vus, même avant le hors temps) ;
#   Figures B15 : courbes ROC, calibration du hors temps, performances année par année, courbes CAP.

# Le modèle retenu en B14 porte le même nom qu'en B4 à B7 (nom_regression, ou le nom du LightGBM de B5).
# S'il n'est pas encore dans PREVISIONS (une régression de B6 qui n'a pas été estimée sur l'apprentissage
# de B2, par exemple le modèle de base + la tendance), on l'estime ici, exactement comme en B4 (ajuster,
# prevoir). Un LightGBM retenu est toujours déjà là (B5).
NOM_RETENU = MODELE_RETENU
if NOM_RETENU not in PREVISIONS:
    assert not RETENU_LIGHTGBM, "un LightGBM retenu doit venir de B5"
    m_retenu = ajuster(VARIABLES_FINALES)
    PREVISIONS[NOM_RETENU] = prevoir(m_retenu, TOUTES)
print(f"\nB15. Modèle retenu en B14 : {NOM_RETENU}")
# Deux noms pour la même prévision (la sélection pas à pas de B4 peut retomber exactement sur le
# modèle de base) donneraient deux lignes identiques dans chaque tableau : on garde le nom le plus
# récent, qui dit les variables, et on signale le doublon.
MODELES = []                                       # ordre fixe dans tous les tableaux et figures
for nom_mod in PREVISIONS:
    for m in [m for m in MODELES if np.array_equal(PREVISIONS[m], PREVISIONS[nom_mod])]:
        MODELES.remove(m)
        print(f"     « {m} » donne exactement la même prévision que « {nom_mod} » : une seule ligne gardée")
    MODELES.append(nom_mod)

# --- B15.a  Le tableau de synthèse ------------------------------------------------------
# PSI du score : on coupe les prévisions de l'apprentissage en PARTS_CALIBRATION parts égales (les mêmes
# parts que l'erreur de calibration) et on regarde quelle part des lignes du hors temps tombe dans
# chacune. Les bornes sont des VALEURS de prévision : deux lignes de même prévision tombent toujours dans
# la même part. Un PSI élevé veut dire que le modèle « voit » une population très différente de celle
# sur laquelle il a appris ; il se lit avec les seuils de B2 (lecture_psi).


# psi_score : regles.py (section 5), la même définition pour le bloc 3 (C14).
lignes_15a = []
for nom_mod in MODELES:
    p = PREVISIONS[nom_mod]
    m_test = mesures(p[MASQUES["test"]].astype(float), Y[MASQUES["test"]])
    m_ht = mesures(p[MASQUES["hors temps"]].astype(float), Y[MASQUES["hors temps"]])
    lignes_15a.append({"modele": nom_mod,
                      "auc_test": m_test["auc"], "gini_test": m_test["gini"], "brier_test": m_test["brier"],
                      "log_loss_test": m_test["log_loss"], "erreur_calibration_test": m_test["erreur_calibration"],
                      "auc_hors_temps": m_ht["auc"], "gini_hors_temps": m_ht["gini"],
                      "brier_hors_temps": m_ht["brier"], "log_loss_hors_temps": m_ht["log_loss"],
                      "prevu_sur_observe_hors_temps": m_ht["prevu_sur_observe"],
                      "erreur_calibration_hors_temps": m_ht["erreur_calibration"],
                      "perte_auc_test_vers_hors_temps": m_test["auc"] - m_ht["auc"],
                      "psi_score_app_vers_hors_temps": psi_score(p[MASQUES["apprentissage"]],
                                                                 p[MASQUES["hors temps"]])})
b15a = pd.DataFrame(lignes_15a).set_index("modele")
b15a["lecture_psi"] = [lecture_psi(v) if np.isfinite(v) else "sans objet" for v in b15a["psi_score_app_vers_hors_temps"]]
print(f"\nB15.a Synthèse (juge principal : le hors temps {HT_TEXTE}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b15a.round(4).to_string())
enregistrer_csv(b15a.round(6), "B15a_synthese.csv")


# --- B15.b  La calibration : le niveau prévu est-il juste, du plus petit risque au plus grand ? ---
# Dans chaque échantillon, on range les lignes par prévision croissante et on les coupe en
# PARTS_CALIBRATION parts égales, avec numero_de_part (B3) : les MÊMES parts que l'erreur de
# calibration, et deux lignes de même prévision ne sont jamais séparées (le fichier est rangé par
# génération : couper les égalités dans l'ordre du fichier trierait par génération sans le dire). Pour
# chaque part : taux prévu moyen et taux observé. Un modèle bien calibré a des points sur la diagonale.
# Un modèle à peu de prévisions différentes (benchmark, régression sur classes) peut avoir moins de
# parts non vides.
lignes_15b = []
for nom_ech in ("test", "hors temps"):
    msk = MASQUES[nom_ech]
    y_e = Y[msk]
    for nom_mod in MODELES:
        p = PREVISIONS[nom_mod][msk]
        part = numero_de_part(p, PARTS_CALIBRATION)
        n = np.bincount(part, minlength=PARTS_CALIBRATION)
        somme_p = np.bincount(part, weights=p.astype(float), minlength=PARTS_CALIBRATION)
        somme_y = np.bincount(part, weights=y_e, minlength=PARTS_CALIBRATION)
        for d in np.flatnonzero(n):                             # parts non vides seulement
            lignes_15b.append({"echantillon": nom_ech, "modele": nom_mod, "part": int(d) + 1, "lignes": int(n[d]),
                              "taux_prevu": somme_p[d] / n[d], "taux_observe": somme_y[d] / n[d]})
b15b = pd.DataFrame(lignes_15b)
b15b_large = b15b.pivot_table(index=["echantillon", "part"], columns="modele", values="taux_observe")
print(f"\nB15.b Calibration : taux OBSERVÉ par part de prévision ({PARTS_CALIBRATION} parts égales, sans couper "
      f"les égalités ; 1 = les lignes les moins risquées selon le modèle) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b15b_large.reindex(columns=MODELES).round(4).to_string())
enregistrer_csv(b15b.set_index(["echantillon", "modele", "part"]).round(6), "B15b_calibration.csv")

# --- B15.c  Année par année ------------------------------------------------------------
lignes_15c = []
for nom_ech in ("test", "hors temps"):
    msk = MASQUES[nom_ech]
    for a in np.unique(annee_ligne[msk]):
        dans = msk & (annee_ligne == a)
        y_a = Y[dans]
        for nom_mod in MODELES:
            p = PREVISIONS[nom_mod][dans].astype(float)
            lignes_15c.append({"annee": int(a), "echantillon": nom_ech, "modele": nom_mod,
                              "auc": auc(p, y_a), "taux_observe": y_a.mean(), "taux_prevu": p.mean(),
                              "prevu_sur_observe": p.mean() / y_a.mean()})
b15c = pd.DataFrame(lignes_15c)
print(f"\nB15.c AUC année par année (test pour {APP_TEXTE}, hors temps pour {HT_TEXTE}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b15c.pivot(index="annee", columns="modele", values="auc")[MODELES].round(3).to_string())
    print("\n     Prévu / observé année par année (1 = bon niveau) :")
    print(b15c.pivot(index="annee", columns="modele", values="prevu_sur_observe")[MODELES].round(2).to_string())
enregistrer_csv(b15c.set_index(["annee", "modele"]).round(6), "B15c_par_annee.csv")

# --- Figures B15 -------------------------------------------------------------------------
# Une couleur fixe par modèle, prise dans la palette commune (cadre.py) ; le taux unique, sans intérêt
# pour le classement, n'est pas tracé. Le modèle retenu en B14 est toujours tracé (trait foncé s'il n'a
# pas déjà sa couleur).
COULEURS_MOD = {"benchmark (ancienneté)": ENCRE_2, "régression logistique": BLEU, NOM_BASE: BLEUS[0],
                "LightGBM": ORANGE, "LightGBM sans tendance": VERT, "LightGBM sans contrainte": JAUNE}
COULEURS_MOD.setdefault(NOM_RETENU, BLEUS[-1])
STYLES_MOD = {NOM_BASE: "--", "LightGBM sans tendance": "--"}
TRACES = [m for m in MODELES if m in COULEURS_MOD]


def courbe_roc(p, y, points=200):
    """Courbe ROC sur 200 seuils (quantiles de la prévision) : part des Y = 1 détectés (vrais positifs)
    contre part des Y = 0 signalés à tort (faux positifs)."""
    seuils = np.unique(np.quantile(p, np.linspace(0, 1, points)))[::-1]
    code = np.searchsorted(-seuils, -p, side="left")             # rang du seuil franchi
    pos_ = np.bincount(code, weights=y, minlength=len(seuils) + 1)
    neg_ = np.bincount(code, minlength=len(seuils) + 1) - pos_
    return np.r_[0, np.cumsum(neg_) / neg_.sum()], np.r_[0, np.cumsum(pos_) / pos_.sum()]


fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, nom_ech in zip(axes, ("test", "hors temps")):
    msk = MASQUES[nom_ech]
    for nom_mod in TRACES:
        fpr, tpr = courbe_roc(PREVISIONS[nom_mod][msk], Y[msk])
        ax.plot(fpr, tpr, color=COULEURS_MOD[nom_mod], linestyle=STYLES_MOD.get(nom_mod, "-"), linewidth=2,
                label=f"{nom_mod} (AUC {fr(b15a.loc[nom_mod, 'auc_test' if nom_ech == 'test' else 'auc_hors_temps'], 3)})")
    ax.plot([0, 1], [0, 1], color=ENCRE_2, linewidth=1, linestyle=":")
    ax.set_xlabel("Part des prêts non remboursés signalés à tort")
    ax.set_ylabel("Part des prêts remboursés détectés")
    ax.set_title(f"Courbes ROC — {nom_ech}", loc="left", fontsize=11, color=ENCRE)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.text(0.01, -0.02, f"Source : Freddie Mac (extrait Deloitte), PMMS. Diagonale : hasard (AUC {fr(0.5, 1)}). "
         f"Modèle retenu (B14) : {NOM_RETENU}.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B15_figure_roc.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, nom_ech in zip(axes, ("test", "hors temps")):
    d = b15b[b15b["echantillon"] == nom_ech]
    haut = max(d["taux_prevu"].max(), d["taux_observe"].max()) * 1.05
    ax.plot([0, haut], [0, haut], color=ENCRE_2, linewidth=1, linestyle=":")
    for nom_mod in TRACES:
        dm = d[d["modele"] == nom_mod]
        ax.plot(dm["taux_prevu"], dm["taux_observe"], "o", color=COULEURS_MOD[nom_mod],
                linestyle=STYLES_MOD.get(nom_mod, "-"), linewidth=1.5, markersize=4, label=nom_mod)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Taux prévu (moyenne d'une part des lignes)")
    ax.set_ylabel("Taux observé")
    ax.set_title(f"Calibration — {nom_ech}", loc="left", fontsize=11, color=ENCRE)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
fig.text(0.01, -0.02, "Source : Freddie Mac (extrait Deloitte), PMMS. Diagonale : prévu = observé. "
         "Un point sous la diagonale : le modèle prévoit trop de remboursements.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B15_figure_calibration.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for nom_mod in TRACES:
    dm = b15c[b15c["modele"] == nom_mod]
    for ech in ("test", "hors temps"):                 # pas de trait à travers l'année mise de côté
        de = dm[dm["echantillon"] == ech]
        axes[0].plot(de["annee"], de["auc"], "o", color=COULEURS_MOD[nom_mod], markersize=4,
                     linestyle=STYLES_MOD.get(nom_mod, "-"), linewidth=1.8,
                     label=nom_mod if ech == "test" else None)
        axes[1].plot(de["annee"], de["prevu_sur_observe"], "o", color=COULEURS_MOD[nom_mod], markersize=4,
                     linestyle=STYLES_MOD.get(nom_mod, "-"), linewidth=1.8)
for ax in axes:
    ax.axvspan(ANNEE_MISE - 0.5, ANNEE_MISE + 0.5, color=GRILLE, alpha=0.8, linewidth=0)
axes[0].axhline(0.5, color=ENCRE_2, linewidth=1, linestyle=":")
axes[0].set_title("AUC, année par année", loc="left", fontsize=11, color=ENCRE)
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
axes[1].axhline(1, color=ENCRE_2, linewidth=1, linestyle=":")
axes[1].set_title("Taux prévu / taux observé (1 = juste)", loc="left", fontsize=11, color=ENCRE)
fig.text(0.01, -0.02, f"Source : Freddie Mac (extrait Deloitte), PMMS. {APP_TEXTE} : test ; {HT_TEXTE} : hors temps ; "
         f"{MISE_TEXTE} (gris) non utilisée.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B15_figure_annees.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- B15.d  Les indicateurs d'association et la courbe CAP -------------------------------------
# Les banques valident le pouvoir discriminant d'un score avec trois familles d'indicateurs : la
# courbe ROC (B15, figure), la courbe CAP et son Accuracy Ratio, et les paires concordantes (c,
# Somers' D, Gamma, Tau-a ; définitions dans paires_concordantes). On les donne tous pour chaque
# modèle, sur le test et le hors temps. Ils mesurent la même chose que l'AUC (l'ORDRE des prêts) :
# c = AUC et Somers' D = AR = Gini, à l'arrondi près (contrôle affiché). Gamma se lit à part : il
# oublie les paires à égalité, donc il flatte les modèles qui ont peu de scores différents (benchmark,
# régression sur classes) ; la part des paires à égalité est donnée pour cette raison. Aucun ne remplace
# la calibration (B15.b) : un modèle peut bien ranger les prêts et se tromper de niveau.
lignes_15d, courbes_cap = [], {}
for nom_ech in ("test", "hors temps"):
    msk = MASQUES[nom_ech]
    for nom_mod in MODELES:
        p = PREVISIONS[nom_mod][msk].astype(float)
        pc = paires_concordantes(p, Y[msk])
        x_cap, y_cap, ar = courbe_cap(p, Y[msk])
        courbes_cap[(nom_ech, nom_mod)] = (x_cap, y_cap)
        lignes_15d.append({"echantillon": nom_ech, "modele": nom_mod, **pc, "accuracy_ratio": ar,
                          "gini": b15a.loc[nom_mod, "gini_test" if nom_ech == "test" else "gini_hors_temps"]})
b15d = pd.DataFrame(lignes_15d).set_index(["echantillon", "modele"])
ecart_max = float(np.nanmax(np.abs(np.r_[b15d["accuracy_ratio"] - b15d["gini"],
                                         b15d["somers_d"] - b15d["gini"]])))
print("\nB15.d Indicateurs d'association (paires prêt remboursé / prêt non remboursé) et Accuracy Ratio (CAP) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b15d.round(4).to_string())
ecart_max_texte = f"{ecart_max:.1e}".replace(".", ",")          # écriture scientifique, à la française
print(f"     Contrôle : Somers' D et Accuracy Ratio égaux au Gini (écart maximal {ecart_max_texte})")
enregistrer_csv(b15d.round(6), "B15d_paires_concordantes_cap.csv")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, nom_ech in zip(axes, ("test", "hors temps")):
    taux_e = Y[MASQUES[nom_ech]].mean()
    ax.plot([0, taux_e, 1], [0, 1, 1], color=ENCRE, linewidth=1, linestyle="--", label="modèle parfait")
    for nom_mod in TRACES:
        x_cap, y_cap = courbes_cap[(nom_ech, nom_mod)]
        ax.plot(x_cap, y_cap, color=COULEURS_MOD[nom_mod], linestyle=STYLES_MOD.get(nom_mod, "-"), linewidth=2,
                label=f"{nom_mod} (AR {fr(b15d.loc[(nom_ech, nom_mod), 'accuracy_ratio'], 3)})")
    ax.plot([0, 1], [0, 1], color=ENCRE_2, linewidth=1, linestyle=":")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Part des lignes, du score le plus haut au plus bas")
    ax.set_ylabel("Part des remboursements trouvés")
    ax.set_title(f"Courbes CAP — {nom_ech}", loc="left", fontsize=11, color=ENCRE)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.text(0.01, -0.02, "Source : Freddie Mac (extrait Deloitte), PMMS. Diagonale : hasard ; tirets : modèle parfait. "
         "AR = Accuracy Ratio (= Gini).", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B15_figure_cap.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc2/B15a_synthese.csv, B15b_calibration.csv, B15c_par_annee.csv,"
      " B15d_paires_concordantes_cap.csv, B15_figure_roc.png, B15_figure_calibration.png,"
      " B15_figure_annees.png, B15_figure_cap.png")

# --- B15.e  Le hors temps, sur les seuls prêts du TEST ------------------------------------------------
# Le hors temps contient tous les prêts encore en vie, dont ceux de l'apprentissage (70 %, B2) : leurs
# lignes d'avant le hors temps ont servi à apprendre. Ce n'est pas une fuite (les dates sont différentes, B2.b),
# mais un modèle peut avoir « reconnu » ces prêts. On refait donc les mesures du hors temps sur les seuls
# prêts du test, qu'aucun modèle n'a jamais vus. Si les deux colonnes se ressemblent, les résultats du
# hors temps ne tiennent pas à cette reconnaissance.
HT_PRETS_TEST = MASQUES["hors temps"] & ~pret_apprentissage[pos]
MESURES_15E = ("auc", "brier", "erreur_calibration", "prevu_sur_observe")
lignes_15e = []
for nom_mod in MODELES:
    p = PREVISIONS[nom_mod]
    m_tous = mesures(p[MASQUES["hors temps"]].astype(float), y_ht)
    m_test = mesures(p[HT_PRETS_TEST].astype(float), Y[HT_PRETS_TEST])
    lignes_15e.append({"modele": nom_mod, "lignes_tous_les_prets": m_tous["lignes"],
                       "lignes_prets_du_test": m_test["lignes"],
                       **{f"{c}_tous_les_prets": m_tous[c] for c in MESURES_15E},
                       **{f"{c}_prets_du_test": m_test[c] for c in MESURES_15E},
                       "ecart_auc_prets_du_test_moins_tous": m_test["auc"] - m_tous["auc"]})
b15e = pd.DataFrame(lignes_15e).set_index("modele")
print(f"\nB15.e Hors temps {HT_TEXTE} : tous les prêts, puis les seuls prêts du test "
      f"({pct(HT_PRETS_TEST.sum() / MASQUES['hors temps'].sum(), 0)} des lignes du hors temps) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b15e.round(4).to_string())
enregistrer_csv(b15e.round(6), "B15e_hors_temps_prets_du_test.csv")
print("    -> sorties/bloc2/B15e_hors_temps_prets_du_test.csv")


# ===========================================================================
# PARTIE F — SE SERVIR DU MODÈLE (B16 à B19)
# ===========================================================================


# ---------------------------------------------------------------------------
# Outils communs à B16 et B17
# ---------------------------------------------------------------------------
# Un segment est jugé assez grand avec au moins SEUIL_SEGMENT PRÊTS remboursés (cadre.py). On compte
# des prêts distincts, pas des lignes : un prêt qui rembourse a jusqu'à 12 lignes avec Y = 1 (les 12
# dates d qui précèdent son remboursement). Compter les lignes gonflerait la précision.
y1 = Y == 1
NB_PRETS = len(prets)


def prets_rembourses(code, masque, nb):
    """Nombre de prêts DISTINCTS ayant au moins une ligne Y = 1 dans chaque groupe (code de 0 à nb − 1),
    parmi les lignes du masque."""
    m = masque & y1
    paires = np.unique(code[m].astype(np.int64) * NB_PRETS + pos[m])     # un couple (groupe, prêt) par prêt
    return np.bincount(paires // NB_PRETS, minlength=nb)


# Prévisions des deux modèles comparés, reprises de PREVISIONS (pas recalculées) : le benchmark (B3) et
# le modèle de base (B4), appris tous deux sur l'apprentissage seul. Le modèle de base, et non le modèle
# retenu en B14 : B16 teste l'explication de H2 (l'écart au marché), écrite avant le choix du modèle.
NOM_BENCH = MODELES_H1[1]                                        # « benchmark (ancienneté) », B4
prevu_bench = PREVISIONS[NOM_BENCH]
prevu_ae = PREVISIONS[NOM_BASE]
# Classe d'ancienneté de chaque ligne (cadre.py, la même qu'au bloc 1), avec la seule fonction de mise en
# classes du script (en_classes).
classe_anc = en_classes(anc, CLASSES_ANCIENNETE[0][1:-1])
NOMS_ANC = CLASSES_ANCIENNETE[1]


# ---------------------------------------------------------------------------
# B16. Les générations : écart à l'origine, taux d'origine et remboursement
# ---------------------------------------------------------------------------
# Deloitte demande si les profils de remboursement des générations sont COMPARABLES dans le temps,
# alors que le taux d'origine change d'une génération à l'autre. Deux générations ne vivent pas les
# mêmes marchés : à 2 ans d'âge, un prêt de 2010 était en 2012 (taux en forte baisse : beaucoup de
# refinancements), un prêt de 2020 était en 2022 (taux en forte hausse : presque aucun). Comparer leurs
# taux de Y « bruts » mélange l'âge du prêt et le marché qu'il a traversé.
# Si notre explication est la bonne (H2 : c'est l'écart au marché qui compte), le modèle de base
# (NOM_BASE) doit prévoir le bon niveau POUR CHAQUE GÉNÉRATION, alors que le benchmark (âge seul) doit se
# tromper sur les générations qui ont connu un marché différent de la moyenne. C'est le test.
#   B16.a la fiche de chaque génération : taux du contrat, PMMS à l'origine, écart à l'origine (la
#         « prime » de la génération au-dessus du marché), écart moyen ensuite, taux de Y par classe
#         d'ancienneté (toutes les lignes sauf la mise de côté : c'est une description) ;
#   B16.b prévu / observé par génération, pour le benchmark et le modèle de base, sur le
#         test et sur le hors temps (lignes jamais utilisées pour apprendre) ;
#   B16.c le lien, d'une génération à l'autre, entre l'écart à l'origine et le taux de Y ;
#   Figure B16.
# Limite : la base est un extrait stratifié (environ le même nombre de prêts par génération, bloc 1) :
# le nombre de prêts par génération ne dit rien de l'activité réelle du marché.
ecart_origine_pret = taux_contrat - pmms_origine                 # au niveau du prêt (même calcul qu'en 0.c)
ecart_l = table["ecart"].to_numpy()
GENERATIONS = np.unique(gen_pret)
code_gen = np.searchsorted(GENERATIONS, gen_ligne)               # 0, 1, 2… par ligne
decrit = MASQUES["apprentissage"] | MASQUES["test"] | MASQUES["hors temps"]   # tout sauf la mise de côté
code_ga = code_gen * len(NOMS_ANC) + classe_anc                  # génération × classe d'ancienneté
remb_ga = prets_rembourses(code_ga, decrit, len(GENERATIONS) * len(NOMS_ANC))
n_ga = np.bincount(code_ga[decrit], minlength=len(GENERATIONS) * len(NOMS_ANC))
s_ga = np.bincount(code_ga[decrit], weights=Y[decrit], minlength=len(GENERATIONS) * len(NOMS_ANC))

lignes_16a = []
for i, g in enumerate(GENERATIONS):
    p_g = gen_pret == g
    l_g = code_gen == i
    ligne = {"generation": int(g), "prets": int(p_g.sum()), "lignes": int(l_g.sum()),
             "taux_contrat_moyen": float(np.nanmean(taux_contrat[p_g])),
             "pmms_origine_moyen": float(np.nanmean(pmms_origine[p_g])),
             "ecart_origine_moyen": float(np.nanmean(ecart_origine_pret[p_g])),
             "ecart_moyen_dates_d": float(np.nanmean(ecart_l[l_g])) if l_g.any() else np.nan}
    for a, nom_a in enumerate(NOMS_ANC):
        j = i * len(NOMS_ANC) + a
        # Taux affiché seulement si la case a au moins SEUIL_SEGMENT prêts remboursés (sinon trop bruité).
        ligne[f"taux_Y_{nom_a}"] = s_ga[j] / n_ga[j] if remb_ga[j] >= SEUIL_SEGMENT else np.nan
        ligne[f"prets_rembourses_{nom_a}"] = int(remb_ga[j])
    lignes_16a.append(ligne)
b16a = pd.DataFrame(lignes_16a).set_index("generation")
print(f"\nB16.a Fiche de chaque génération (taux de Y affiché si au moins {nombre(SEUIL_SEGMENT)} prêts remboursés"
      " dans la case ; toutes les lignes sauf la mise de côté) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b16a.drop(columns=[c for c in b16a.columns if c.startswith("prets_rembourses")]).round(3).to_string())
enregistrer_csv(b16a.round(5), "B16a_fiche_generations.csv")

# --- B16.b  Le modèle est-il juste pour chaque génération ? -------------------------------
remb_g = {k: prets_rembourses(code_gen, MASQUES[e], len(GENERATIONS)) for k, e in ((1, "test"), (3, "hors temps"))}
lignes_16b = []
for k, nom_ech in [(1, "test"), (3, "hors temps")]:
    msk = MASQUES[nom_ech]
    n_g = np.bincount(code_gen[msk], minlength=len(GENERATIONS))
    obs = np.bincount(code_gen[msk], weights=Y[msk], minlength=len(GENERATIONS))
    pb = np.bincount(code_gen[msk], weights=prevu_bench[msk].astype(float), minlength=len(GENERATIONS))
    pa = np.bincount(code_gen[msk], weights=prevu_ae[msk].astype(float), minlength=len(GENERATIONS))
    for i, g in enumerate(GENERATIONS):
        if remb_g[k][i] < SEUIL_SEGMENT:                         # trop peu de remboursements pour juger
            continue
        r_b, r_a = pb[i] / obs[i], pa[i] / obs[i]
        lignes_16b.append({"echantillon": nom_ech, "generation": int(g), "lignes": int(n_g[i]),
                           "prets_rembourses": int(remb_g[k][i]), "taux_Y_observe": obs[i] / n_g[i],
                           "prevu_sur_observe_benchmark": r_b, "prevu_sur_observe_modele_base": r_a,
                           "benchmark_au_bon_niveau": dans_bornes(r_b), "modele_base_au_bon_niveau": dans_bornes(r_a)})
b16b = pd.DataFrame(lignes_16b).set_index(["echantillon", "generation"])
b16b_resume = (b16b.groupby(level="echantillon")
               .agg(generations=("lignes", "size"),
                    benchmark_au_bon_niveau=("benchmark_au_bon_niveau", "sum"),
                    modele_base_au_bon_niveau=("modele_base_au_bon_niveau", "sum"),
                    erreur_moyenne_benchmark=("prevu_sur_observe_benchmark", lambda r: np.abs(np.log(r)).mean()),
                    erreur_moyenne_modele_base=("prevu_sur_observe_modele_base", lambda r: np.abs(np.log(r)).mean())))
# Erreur moyenne = moyenne de |ln(prévu / observé)| : 0 = juste ; même poids à « 25 % de trop » et
# « 20 % de trop peu », comme BORNES_NIVEAU.
print(f"\nB16.b Prévu / observé par génération (bon niveau : {TEXTE_NIVEAU} ; générations avec au moins "
      f"{nombre(SEUIL_SEGMENT)} prêts remboursés dans l'échantillon) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b16b.round(3).to_string())
    print("\n     Résumé (nombre de générations au bon niveau ; erreur moyenne |ln(prévu / observé)|) :")
    print(b16b_resume.round(3).to_string())
# Lecture écrite à l'avance (une description, pas un verdict d'hypothèse : H2 est jugée en B7) : l'écart
# rend les générations comparables s'il met AU MOINS autant de générations au bon niveau que le
# benchmark ET réduit l'erreur moyenne, dans le hors temps.
if "hors temps" in b16b_resume.index:
    r_ht = b16b_resume.loc["hors temps"]
    comparables = bool(r_ht["modele_base_au_bon_niveau"] >= r_ht["benchmark_au_bon_niveau"]
                       and r_ht["erreur_moyenne_modele_base"] < r_ht["erreur_moyenne_benchmark"])
    print("     Hors temps : l'écart " + ("REND" if comparables else "ne rend PAS")
          + " les générations comparables (au moins autant au bon niveau, erreur moyenne plus basse)")
enregistrer_csv(b16b.round(5), "B16b_prevu_observe_par_generation.csv")
enregistrer_csv(b16b_resume.round(5), "B16b_resume.csv")

# --- B16.c  D'une génération à l'autre : l'écart à l'origine et le taux de Y ----------------
# Une génération qui a payé une forte prime au-dessus du marché rembourse-t-elle plus ? Corrélation de
# Spearman entre générations (peu de points : une lecture, pas une preuve). À lire avec prudence : la
# prime à l'origine reflète aussi le profil des emprunteurs (bloc 1, A4.c), traité au bloc 3.
lignes_16c = []
for nom_a in NOMS_ANC:
    d = b16a[["ecart_origine_moyen", f"taux_Y_{nom_a}"]].dropna()
    if len(d) >= 3:
        rho, p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
        lignes_16c.append({"classe_anciennete": nom_a, "generations": len(d), "spearman": rho, "p_valeur": p})
b16c = pd.DataFrame(lignes_16c).set_index("classe_anciennete") if lignes_16c else pd.DataFrame()
print("\nB16.c Écart à l'origine de la génération contre son taux de Y (Spearman entre générations) :")
print(b16c.round(3).to_string() if len(b16c) else "     pas assez de générations")
enregistrer_csv(b16c.round(5), "B16c_ecart_origine_et_Y.csv")

# --- Figure B16 -------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for a, nom_a in enumerate(NOMS_ANC):
    axes[0].plot(b16a.index, b16a[f"taux_Y_{nom_a}"], "o-", color=BLEUS[[1, 2, 4][a]], linewidth=2,
                 markersize=4, label=nom_a)
axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
axes[0].set_ylim(bottom=0)
axes[0].legend(frameon=False, fontsize=8, title="ancienneté", title_fontsize=8)
axes[0].set_title("Taux de Y par génération, à âge comparable", loc="left", fontsize=11, color=ENCRE)
axes[0].set_xlabel("génération")
axes[1].axhspan(*BORNES_NIVEAU, color=GRILLE, alpha=0.8, linewidth=0)
axes[1].axhline(1, color=ENCRE_2, linewidth=1, linestyle=":")
for nom_ech, style in (("test", "-"), ("hors temps", "--")):
    if nom_ech not in b16b.index.get_level_values(0):
        continue
    d = b16b.loc[nom_ech]
    axes[1].plot(d.index, d["prevu_sur_observe_benchmark"], "o", linestyle=style, color=ENCRE_2, markersize=4,
                 linewidth=1.6, label=f"benchmark, {nom_ech}")
    axes[1].plot(d.index, d["prevu_sur_observe_modele_base"], "o", linestyle=style, color=BLEU, markersize=4,
                 linewidth=1.8, label=f"{NOM_BASE}, {nom_ech}")
axes[1].set_yscale("log")
axes[1].set_yticks([t for t in (0.25, 0.5, BORNES_NIVEAU[0], 1, BORNES_NIVEAU[1], 2, 4)
                    if axes[1].get_ylim()[0] <= t <= axes[1].get_ylim()[1]])
axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:g}".replace(".", ",")))
axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[1].legend(frameon=False, fontsize=7, loc="best")
axes[1].set_title("Prévu / observé par génération (1 = juste)", loc="left", fontsize=11, color=ENCRE)
axes[1].set_xlabel("génération")
axes[2].bar(b16a.index, b16a["ecart_origine_moyen"], color=BLEU, width=0.7)
axes[2].axhline(0, color=ENCRE_2, linewidth=1)
axes[2].set_title("Écart à l'origine moyen (points)", loc="left", fontsize=11, color=ENCRE)
axes[2].set_xlabel("génération")
fig.text(0.01, -0.03, f"Source : Freddie Mac (extrait Deloitte), PMMS. Bande grise : niveau jugé correct {TEXTE_NIVEAU}. "
         f"Taux tracé si au moins {nombre(SEUIL_SEGMENT)} prêts remboursés.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B16_figure_generations.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc2/B16a_fiche_generations.csv, B16b_prevu_observe_par_generation.csv, B16b_resume.csv,"
      " B16c_ecart_origine_et_Y.csv, B16_figure_generations.png")
del code_ga, ecart_l


# ---------------------------------------------------------------------------
# B17. Segmentation ancienneté × écart : une grille de taux pour la banque
# ---------------------------------------------------------------------------
# Une banque a besoin d'une grille simple : « pour un prêt de tel âge, qui paie tel écart au-dessus du
# marché, le taux de remboursement à 12 mois est de x % ». On croise les deux variables du modèle de
# référence (H5 et H2) :
#   ancienneté : les 3 classes communes (cadre.py, les mêmes qu'au bloc 1) ;
#   écart      : ses classes de B1.d (apprises sur l'apprentissage).
# Chaque case doit avoir au moins SEUIL_SEGMENT prêts remboursés DANS L'APPRENTISSAGE (sinon son taux
# bouge trop pour servir à prévoir) : sinon, on la fusionne avec la case d'écart voisine de la même
# ancienneté, celle dont le taux est le plus proche (même idée qu'en B1.d, mais le seuil compte des
# PRÊTS remboursés, comme tous les segments de B16 à B18). La plus petite case est fusionnée la première ;
# une case au bord n'a qu'une voisine. Contrairement à la régression, la grille laisse l'effet de l'écart
# changer avec l'âge (interaction). La grille est une description utile à la banque, pas un verdict.
#   B17.a la grille : taux de chaque segment dans l'apprentissage, le test et le hors temps ;
#   B17.b la grille comme modèle de prévision, face au benchmark et au modèle de base (B4) ;
#   B17.c la stabilité : l'ordre des segments est-il le même chaque année ? et le PSI ;
#   Figure B17.
K_EC = NB_CLASSES["ecart"]
BORNES_EC = list(CLASSES["ecart"])
code_case = (classe_anc * K_EC + CODES["ecart"]).astype(np.int64)       # case brute, de 0 à 3 × K_EC − 1
n_case = np.bincount(code_case[app], minlength=len(NOMS_ANC) * K_EC)
s_case = np.bincount(code_case[app], weights=y_app, minlength=len(NOMS_ANC) * K_EC)
groupes = {a: [[k] for k in range(K_EC)] for a in range(len(NOMS_ANC))}   # classes d'écart réunies


def libelle_ecart(gr):
    """Nom de l'intervalle d'écart couvert par un groupe de classes voisines (ex. « ]0,25 ; 0,75] » ;
    bornes fermées à droite, comme en_classes)."""
    bas = BORNES_EC[gr[0] - 1] if gr[0] > 0 else None
    haut = BORNES_EC[gr[-1]] if gr[-1] < K_EC - 1 else None
    if bas is None and haut is None:
        return "tous"
    if bas is None:
        return f"≤ {fr(haut, 2)}"
    if haut is None:
        return f"> {fr(bas, 2)}"
    return f"]{fr(bas, 2)} ; {fr(haut, 2)}]"


def carte_segments():
    """Numéro de segment de chaque case brute, et nom de chaque segment."""
    carte, noms, j = np.empty(len(NOMS_ANC) * K_EC, dtype=np.int64), [], 0
    for a, nom_a in enumerate(NOMS_ANC):
        for gr in groupes[a]:
            carte[[a * K_EC + k for k in gr]] = j
            noms.append((nom_a, libelle_ecart(gr)))
            j += 1
    return carte, noms


while True:
    carte, noms_seg = carte_segments()
    remb = prets_rembourses(carte[code_case], app, len(noms_seg))
    petits = [(remb[carte[a * K_EC + gr[0]]], a, i) for a in groupes for i, gr in enumerate(groupes[a])
              if remb[carte[a * K_EC + gr[0]]] < SEUIL_SEGMENT and len(groupes[a]) > 1]
    if not petits:
        break
    _, a, i = min(petits)                                        # la plus petite case d'abord
    taux_gr = [s_case[[a * K_EC + k for k in gr]].sum() / max(n_case[[a * K_EC + k for k in gr]].sum(), 1)
               for gr in groupes[a]]
    if i == 0:
        j = 1
    elif i == len(groupes[a]) - 1:
        j = i - 1
    else:                                                        # voisine au taux le plus proche
        j = i - 1 if abs(taux_gr[i] - taux_gr[i - 1]) <= abs(taux_gr[i + 1] - taux_gr[i]) else i + 1
    bas_, haut_ = min(i, j), max(i, j)
    groupes[a][bas_:haut_ + 1] = [groupes[a][bas_] + groupes[a][haut_]]
segment = carte[code_case].astype(np.int16)                      # segment de chaque ligne
NB_SEG = len(noms_seg)
del code_case
n_seg_app = np.bincount(segment[app], minlength=NB_SEG)
taux_seg = np.bincount(segment[app], weights=y_app, minlength=NB_SEG) / np.maximum(n_seg_app, 1)
prevu_seg = taux_seg[segment].astype(np.float32)                 # la grille, appliquée à chaque ligne

# --- B17.a  La grille -----------------------------------------------------------------------
lignes_17a, parts = [], {}
for k, nom_ech in [(0, "apprentissage"), (1, "test"), (3, "hors temps")]:
    msk = MASQUES[nom_ech]
    n = np.bincount(segment[msk], minlength=NB_SEG)
    parts[nom_ech] = n / n.sum()
    obs = np.bincount(segment[msk], weights=Y[msk], minlength=NB_SEG) / np.maximum(n, 1)
    remb_k = prets_rembourses(segment, msk, NB_SEG)
    for j in range(NB_SEG):
        if k == 0:
            lignes_17a.append({"segment": j, "anciennete": noms_seg[j][0], "ecart": noms_seg[j][1]})
        lignes_17a[j].update({f"part_lignes_{nom_ech}": parts[nom_ech][j], f"taux_Y_{nom_ech}": obs[j],
                              f"prets_rembourses_{nom_ech}": int(remb_k[j])})
        if k == 3:
            r = taux_seg[j] / obs[j] if obs[j] > 0 else np.nan
            lignes_17a[j].update({"prevu_sur_observe_hors_temps": r,
                                  "au_bon_niveau_hors_temps": dans_bornes(r) if np.isfinite(r) else False})
b17a = pd.DataFrame(lignes_17a).set_index("segment")
psi_test = psi(parts["apprentissage"], parts["test"])
psi_ht = psi(parts["apprentissage"], parts["hors temps"])
seuls_petits = int((prets_rembourses(segment, app, NB_SEG) < SEUIL_SEGMENT).sum())   # classe d'ancienneté restée seule
print(f"\nB17.a Grille ancienneté × écart ({NB_SEG} segments ; chacun a au moins {nombre(SEUIL_SEGMENT)} prêts "
      "remboursés dans l'apprentissage"
      + (f", sauf {seuls_petits} classe(s) d'ancienneté restée(s) seule(s)" if seuls_petits else "") + ") :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b17a[["anciennete", "ecart", "prets_rembourses_apprentissage", "part_lignes_apprentissage",
                "part_lignes_hors temps", "taux_Y_apprentissage", "taux_Y_test", "taux_Y_hors temps",
                "prevu_sur_observe_hors_temps"]].round(3).to_string())
print(f"     PSI des segments : test {fr(psi_test, 3)} ({lecture_psi(psi_test)}) ; "
      f"hors temps {fr(psi_ht, 3)} ({lecture_psi(psi_ht)})")
print(f"     Segments au bon niveau dans le hors temps {TEXTE_NIVEAU} : "
      f"{int(b17a['au_bon_niveau_hors_temps'].sum())} / {NB_SEG}")
enregistrer_csv(b17a.round(5), "B17a_grille_segments.csv")

# --- B17.b  La grille comme modèle de prévision ---------------------------------------------
lignes_17b = []
NOM_GRILLE = "grille ancienneté × écart"
for nom_ech in ("test", "hors temps"):
    msk = MASQUES[nom_ech]
    for nom_mod, p in [(NOM_BENCH, prevu_bench), (NOM_BASE, prevu_ae), (NOM_GRILLE, prevu_seg)]:
        lignes_17b.append({"echantillon": nom_ech, "modele": nom_mod, **mesures(p[msk].astype(float), Y[msk])})
b17b = pd.DataFrame(lignes_17b).set_index(["echantillon", "modele"])
print("\nB17.b La grille face au benchmark et à la régression (mêmes mesures qu'en B3 et B15) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b17b.round(4).to_string())
enregistrer_csv(b17b.round(6), "B17b_performances.csv")

# --- B17.c  La stabilité, année par année ----------------------------------------------------
# Une grille n'est utile que si l'ORDRE de ses segments tient : un segment « risqué » doit le rester.
# Chaque année (apprentissage puis hors temps), on calcule le taux de chaque segment et sa corrélation
# de Spearman avec le taux de la grille (apprentissage). Seuls comptent les segments qui ont au moins
# SEUIL_SEGMENT prêts remboursés cette année-là. Ordre « conservé » si Spearman > SEUIL_SPEARMAN
# (le seuil d'une corrélation forte, cadre.py).
lignes_17c = []
for nom_ech in ("apprentissage", "hors temps"):
    for an in np.unique(annee_ligne[MASQUES[nom_ech]]):
        msk = MASQUES[nom_ech] & (annee_ligne == an)
        n = np.bincount(segment[msk], minlength=NB_SEG)
        obs = np.bincount(segment[msk], weights=Y[msk], minlength=NB_SEG) / np.maximum(n, 1)
        assez = prets_rembourses(segment, msk, NB_SEG) >= SEUIL_SEGMENT
        rho = stats.spearmanr(obs[assez], taux_seg[assez])[0] if assez.sum() >= 3 else np.nan
        lignes_17c.append({"annee": int(an), "echantillon": nom_ech, "segments_comptes": int(assez.sum()),
                           "spearman_avec_la_grille": rho,
                           "ordre_conserve": bool(np.isfinite(rho) and rho > SEUIL_SPEARMAN),
                           "taux_Y_observe": Y[msk].mean(), "taux_Y_prevu_grille": prevu_seg[msk].mean()})
b17c = pd.DataFrame(lignes_17c).set_index("annee")
print(f"\nB17.c Stabilité de l'ordre des segments, année par année (ordre conservé si Spearman > {fr(SEUIL_SPEARMAN, 2)}) :")
print(b17c.round(3).to_string())
for nom_ech in ("apprentissage", "hors temps"):
    d = b17c[b17c["echantillon"] == nom_ech]
    print(f"     {nom_ech} : ordre conservé {int(d['ordre_conserve'].sum())} années sur {len(d)}")
enregistrer_csv(b17c.round(5), "B17c_stabilite_par_annee.csv")

# --- Figure B17 -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(max(9, 0.6 * NB_SEG + 3), 4.8))
x = np.arange(NB_SEG)
for nom_ech, k in (("apprentissage", 0), ("test", 1), ("hors temps", 3)):
    ax.plot(x, b17a[f"taux_Y_{nom_ech}"], "o", linestyle=STYLES_ECH[k], color=COULEURS_ECH[k], linewidth=1.8,
            markersize=5, label=nom_ech)
for a in range(1, len(NOMS_ANC)):                               # séparation des classes d'ancienneté
    ax.axvline(sum(len(groupes[b]) for b in range(a)) - 0.5, color=GRILLE, linewidth=1.5)
ax.set_xticks(x)
ax.set_xticklabels([f"{an}\nécart {ec}" for an, ec in noms_seg], rotation=60, ha="right", fontsize=7)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_ylim(bottom=0)
ax.set_ylabel("Taux de Y")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Grille ancienneté × écart : taux de Y de chaque segment", loc="left", fontsize=12, color=ENCRE)
fig.text(0.01, -0.12, f"Source : Freddie Mac (extrait Deloitte), PMMS. Segments d'au moins {nombre(SEUIL_SEGMENT)} prêts "
         "remboursés dans l'apprentissage ; écart = taux du contrat − PMMS (points).", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B17_figure_segments.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc2/B17a_grille_segments.csv, B17b_performances.csv, B17c_stabilite_par_annee.csv,"
      " B17_figure_segments.png")



# ---------------------------------------------------------------------------
# B18. Backtesting : intervalles d'acceptation du nombre de remboursements
# ---------------------------------------------------------------------------
# « Prévu / observé dans BORNES_NIVEAU » (dans_bornes, B3) dit si l'erreur est grande pour une banque.
# Le backtesting pose une autre question : l'écart entre le nombre prévu et le nombre observé est-il trop
# grand pour être dû au HASARD ? Si le modèle est juste, le nombre de lignes Y = 1 d'un groupe tourne
# autour de la somme des probabilités prévues, avec un écart-type connu. On en tire des intervalles
# d'acceptation aux deux niveaux de NIVEAUX_BACKTESTING (cadre.py) et un feu : vert dans l'intervalle du
# premier niveau, orange entre les deux, rouge au-delà (le modèle se trompe de niveau).
# L'écart-type du test « binomial » classique suppose des lignes indépendantes : faux ici, les lignes
# d'un même prêt partagent leur fenêtre de 12 mois (comme pour les erreurs groupées de B4). On le
# corrige par un FACTEUR DE GROUPEMENT, mesuré sur le TEST (mêmes dates que l'apprentissage) :
#   1. résidu de chaque ligne = Y − prévu, MOINS le résidu moyen de son année. Le résidu moyen d'une
#      année est une erreur de NIVEAU (ce que le backtesting doit justement détecter), pas du hasard :
#      le laisser gonflerait le facteur, donc les intervalles, et rendrait les feux trop indulgents ;
#   2. on additionne ces résidus prêt par prêt, et on fait la somme de leurs carrés ;
#   3. facteur = cette somme / variance binomiale (somme de prévu × (1 − prévu)).
# Les intervalles « naïfs » (sans correction) sont donnés à côté : ils sont bien trop étroits.
# Les modèles : le modèle de base (B4) et, s'il est différent, le modèle retenu en B14 (celui dont la
# banque se servirait) ; la grille de B17 segment par segment.
#   B18.a les modèles, année par année, sur le test et le hors temps ;
#   B18.b la grille de B17, segment par segment, sur le hors temps ;
#   B18.c le résumé des feux.
# Z_BT, NIV_BAS, NIV_HAUT, NOM_NIV et backtest : regles.py (les mêmes feux pour le bloc 3).
msk_test = MASQUES["test"]
MODELES_18 = list(dict.fromkeys([NOM_BASE, NOM_RETENU]))       # le modèle de base, puis le retenu s'il diffère


def facteur_groupement(prevu):
    """Facteur de groupement mesuré sur le test (facteur_de_groupement, regles.py : la même règle au bloc 3)."""
    return facteur_de_groupement(prevu[msk_test], Y[msk_test], annee_ligne[msk_test], pos[msk_test])


FACTEURS_18 = {nom_mod: facteur_groupement(PREVISIONS[nom_mod]) for nom_mod in MODELES_18}
FACTEUR_GRILLE = facteur_groupement(prevu_seg)
lignes_18a = []
for nom_mod in MODELES_18:
    for nom_ech in ("test", "hors temps"):
        for a in np.unique(annee_ligne[MASQUES[nom_ech]]):
            msk = MASQUES[nom_ech] & (annee_ligne == a)
            lignes_18a.append({"modele": nom_mod, "echantillon": nom_ech, "annee": int(a),
                               **backtest(PREVISIONS[nom_mod][msk].astype(float), Y[msk], FACTEURS_18[nom_mod])})
b18a = pd.DataFrame(lignes_18a).set_index(["modele", "echantillon", "annee"])
print("\nB18.a Backtesting année par année (intervalles en taux de Y ; facteur de groupement mesuré sur le test : "
      + " ; ".join(f"{nom_mod} {fr(f, 2)}" for nom_mod, f in FACTEURS_18.items()) + ") :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b18a.round(4).to_string())
enregistrer_csv(b18a.round(6), "B18a_backtesting_par_annee.csv")

msk = MASQUES["hors temps"]
lignes_18b = []
for j in range(NB_SEG):
    dans = msk & (segment == j)
    if dans.any():
        lignes_18b.append({"segment": j, "anciennete": noms_seg[j][0], "ecart": noms_seg[j][1],
                           **backtest(prevu_seg[dans].astype(float), Y[dans], FACTEUR_GRILLE)})
b18b = pd.DataFrame(lignes_18b).set_index("segment")
print(f"\nB18.b Backtesting de la grille de B17, segment par segment, hors temps (facteur de groupement : "
      f"{fr(FACTEUR_GRILLE, 2)}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b18b.round(4).to_string())
enregistrer_csv(b18b.round(6), "B18b_backtesting_segments.csv")

resume_18 = []
b18a_trie = b18a.sort_index()                                  # index trié : lecture rapide, sans avertissement
for nom_mod in MODELES_18:
    for nom_ech in ("test", "hors temps"):
        resume_18.append((f"{nom_mod}, années du {nom_ech}", b18a_trie.loc[(nom_mod, nom_ech)]))
resume_18.append((f"{NOM_GRILLE}, segments du hors temps", b18b))
b18c = pd.DataFrame([{"groupes": nom_tab, "total": len(tab),
                      **{f: int((tab["feu"] == f).sum()) for f in ("vert", "orange", "rouge")}}
                     for nom_tab, tab in resume_18]).set_index("groupes")
print(f"\nB18.c Résumé des feux (vert : écart compatible avec le hasard à {pct(NIV_BAS, 0)} ; rouge : au-delà de "
      f"{pct(NIV_HAUT, 0)}) :")
with pd.option_context("display.width", 250, "display.max_colwidth", 90):
    print(b18c.to_string())
enregistrer_csv(b18c, "B18c_resume_feux.csv")
print("    -> sorties/bloc2/B18a_backtesting_par_annee.csv, B18b_backtesting_segments.csv, B18c_resume_feux.csv")


# ---------------------------------------------------------------------------
# B19. Analyse de sensibilité : et si les taux du marché bougeaient ?
# ---------------------------------------------------------------------------
# Une banque veut savoir ce que deviennent ses remboursements si les taux changent. On déplace le PMMS
# de CHOCS_TAUX points pour toutes les lignes du hors temps : l'écart de chaque prêt bouge d'autant, en
# sens inverse (un PMMS plus bas de 1 point = un écart plus haut de 1 point), on refait ses classes avec
# les MÊMES bornes (B1.d, en_classes), et on reprévoit avec le modèle de base (prevoir, B4), sans le
# réestimer. Rien d'autre ne change (ancienneté, écart à l'origine, prêts présents) : c'est un choc
# « toutes choses égales par ailleurs ».
# Pourquoi le modèle de base et pas forcément le modèle retenu en B14 : le choc ne porte que sur l'écart
# du mois. Les autres variables qui dépendent du PMMS (tendance, occasions passées) demanderaient une règle
# de plus (le choc touche-t-il aussi les mois passés ?), que nous n'avons pas écrite à l'avance.
# On donne aussi le portefeuille de la DERNIÈRE date d : « si les taux baissaient d'un point demain,
# combien de prêts rembourseraient dans l'année ? ».
# À lire avec la limite principale du bloc : la plupart des lignes du hors temps sont dans la plus basse
# classe d'écart. Un choc qui les y laisse ne change pas leur prévision : le modèle ne voit pas de
# différence entre un écart de −1 et de −3 (B10). La part de lignes dans cette classe est affichée.
#   B19.a l'effet de chaque choc sur le hors temps et sur le portefeuille de la dernière date ;
#   B19.b l'effet de chaque choc, année par année ;
#   Figure B19.
# CHOCS_TAUX : regles.py (les mêmes chocs pour le bloc 3).
msk_ht = MASQUES["hors temps"]
ec_ht = table["ecart"].to_numpy()[msk_ht]
an_ht = annee_ligne[msk_ht]
mois_ht = mois[msk_ht]
y_ht_19 = Y[msk_ht]
derniere = mois_ht == mois_ht.max()
prevu_choc = {}
for choc in CHOCS_TAUX:
    c = en_classes(ec_ht - choc, CLASSES["ecart"])
    prevu_choc[choc] = (prevoir(modele_ae, msk_ht, codes={"ecart": c}).astype(float), float((c == 0).mean()))
central = prevu_choc[0.0][0]
lignes_19a, lignes_19b = [], []
for choc in CHOCS_TAUX:
    p, part_bas = prevu_choc[choc]
    lignes_19a.append({"choc_pmms_points": choc, "taux_prevu_hors_temps": p.mean(),
                       "rapport_au_scenario_central": p.mean() / central.mean(),
                       "part_lignes_classe_basse_ecart": part_bas,
                       "prets_derniere_date": int(derniere.sum()),
                       "remboursements_prevus_derniere_date": float(p[derniere].sum()),
                       "taux_prevu_derniere_date": p[derniere].mean()})
    for a in np.unique(an_ht):
        d = an_ht == a
        lignes_19b.append({"annee": int(a), "choc_pmms_points": choc, "taux_prevu": p[d].mean(),
                           "rapport_au_scenario_central": p[d].mean() / central[d].mean()})
b19a = pd.DataFrame(lignes_19a).set_index("choc_pmms_points")
b19b = pd.DataFrame(lignes_19b)
print(f"\nB19.a Sensibilité aux taux du marché ({NOM_BASE}, non réestimé ; hors temps, taux de Y observé "
      f"{pct(y_ht_19.mean(), 2)} ; dernière date d : {int(vers_aaaamm(mois_ht.max()))}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(b19a.round(4).to_string())
print("\nB19.b Rapport au scénario central, année par année :")
print(b19b.pivot(index="annee", columns="choc_pmms_points", values="rapport_au_scenario_central").round(3).to_string())
enregistrer_csv(b19a.round(6), "B19a_sensibilite.csv")
enregistrer_csv(b19b.set_index(["annee", "choc_pmms_points"]).round(6), "B19b_sensibilite_par_annee.csv")

# Couleurs de la palette commune : bleu = PMMS en baisse, orange = en hausse ; trait plein pour le plus
# grand choc, tirets pour les autres ; noir pour le scénario central.
CHOC_MAX = max(abs(c) for c in CHOCS_TAUX)
fig, ax = plt.subplots(figsize=(9, 4.5))
for choc in CHOCS_TAUX:
    d = b19b[b19b["choc_pmms_points"] == choc]
    couleur = ENCRE if choc == 0 else (BLEU if choc < 0 else ORANGE)
    style = "-" if choc == 0 or abs(choc) == CHOC_MAX else "--"
    ax.plot(d["annee"], d["taux_prevu"], "o", linestyle=style, color=couleur, linewidth=2 if choc == 0 else 1.5,
            markersize=4, label=("scénario central" if choc == 0 else f"PMMS {fr(choc, 1, signe=True)} point"))
annees_ht = np.unique(an_ht)
obs_an = [y_ht_19[an_ht == a].mean() for a in annees_ht]
ax.plot(annees_ht, obs_an, "s:", color=ENCRE_2, linewidth=1.5, markersize=5, label="observé")
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_ylim(bottom=0)
ax.set_xticks(annees_ht)
ax.set_ylabel("Taux de Y prévu")
ax.set_title("Sensibilité du taux de remboursement prévu aux taux du marché (hors temps)", loc="left",
             fontsize=11, color=ENCRE)
ax.legend(frameon=False, fontsize=8, loc="best")
fig.text(0.01, -0.03, f"Source : Freddie Mac (extrait Deloitte), PMMS. {NOM_BASE}, non réestimé ; "
         "le PMMS est déplacé pour toutes les lignes.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "B19_figure_sensibilite.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc2/B19a_sensibilite.csv, B19b_sensibilite_par_annee.csv, B19_figure_sensibilite.png")
