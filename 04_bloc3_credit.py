"""
04_bloc3_credit.py — Bloc 3 : à écart égal, le profil décide-t-il du pouvoir de refinancer ?
(chapitre 4 du rapport)

Les parties, dans l'ordre où elles s'enchaînent. Chaque partie se sert de celles d'avant ; rien
n'est refait plus loin :

  0. Lire les données, reprendre les échantillons du bloc 2, poser les variables, les sens attendus
     et la règle de jugement (CETTE PARTIE : tout ce qui est écrit AVANT le moindre résultat)
  A. Préparer les données
     C1.  Les variables d'origination : univarié, lien avec Y, classes (apprentissage seul), WoE / IV
     C2.  Les variables mensuelles : LTV courant (prix FHFA), chômage de l'État (BLS), durée et solde
          restants, gain en dollars ; toujours la dernière valeur PUBLIÉE à la date d ; mêmes étapes
     C3.  Les variables liées entre elles : Spearman, V de Cramér ; la décision pour le modèle profil
  B. Construire les modèles (sur l'apprentissage seul)
     C4.  Le modèle de base du bloc 3 : celui du bloc 2 + les contrôles du bloc 3
     C5.  Le modèle profil : base + toutes les variables d'hypothèse (effets seuls)
     C6.  Le modèle profil avec interactions
     C7.  LightGBM profil, sans tendance ni occasions ; SHAP ; interactions vues par SHAP (H4, H9,
          H12.b, H13.b, H20.b ; pas H24 : le modèle n'a pas les occasions passées)
  C. Refaire les modèles aux 13 dates de coupure du bloc 2 (C8)
  D. Juger les hypothèses, une à une, avec LA RÈGLE DE JUGEMENT du bloc 2 (C9 à C12)
     C9.  Les effets : H9, H10, H11, H12, H13, H20, H21, H22, H23, H8
     C10. Les interactions avec l'écart : H4, H12, H13, H20 ; H9 × ancienneté ; H24
     C11. Sensibilité de H12 aux prêts sans DTI (HARP)
     C12. Le récapitulatif de tous les verdicts
  E. Choisir puis évaluer le modèle final (C13, C14) ; c'est lui qui part au bloc 4
     (C13.d l'enregistre dans sorties/bloc3/modele_final/, avec la meilleure régression dans regression/)
  F. Se servir du modèle
     C15. Backtesting : feux vert / orange / rouge, par année et par segment de profil
     C16. Sensibilité : taux du marché ± 1 point ; prix des logements − 10 %

Population : toute la base, chaque mois de chaque prêt en vie (la même que les blocs 1 et 2).
Entrées : sorties/prets_complets.parquet, sorties/lignes_completes.parquet (01_donnees.py),
          donnees/externes/pmms_mensuel.csv (01_donnees.py), donnees/externes/hpi_at_state.csv (FHFA,
          indice des prix par État et par trimestre), donnees/externes/la.data.3.AllStatesS.txt (BLS,
          chômage par État et par mois, corrigé des variations saisonnières).
Sorties : tableaux (CSV) et figures (PNG) dans sorties/bloc3/, noms commençant par « C1 » à « C16 ».
Paramètres communs (périodes, seuils, classes, graine) : cadre.py. La règle de jugement, ses seuils et
ses fonctions de mesure : regles.py (le MÊME fichier que le bloc 2 ; voir « UNE SEULE DÉFINITION »).

------------------------------------------------------------------------------------------------
POURQUOI CE BLOC, ET CES HYPOTHÈSES
------------------------------------------------------------------------------------------------
Le bloc 2 a montré que l'écart de taux explique le remboursement : on rembourse quand on peut
emprunter moins cher. Mais POUVOIR refinancer ne dépend pas que du taux : il faut qu'une banque
accepte le nouveau dossier, et que le gain vaille les frais. Le bloc 3 pose donc la question :
à écart égal, le profil de l'emprunteur et du prêt change-t-il le remboursement ?
Chaque hypothèse a une variable connue à la date d et un sens attendu, écrit AVANT de regarder les
résultats (SENS_ATTENDU, 0.c) :
  H4  à écart égal, un bon dossier profite plus d'une occasion de refinancer : la banque dit oui plus
      facilement. Trois parties, une par critère d'octroi :
        H4.a FICO haut × occasion (+) ; H4.b LTV haut × occasion (−) ; H4.c DTI haut × occasion (−).
      Contrôlée par l'écart à l'origine (dans le modèle de base) : un mauvais dossier paie déjà plus
      cher à l'octroi, sans ce contrôle on attribuerait au profil l'effet de cette prime ;
  H8  l'environnement du prêt freine le refinancement, deux parties :
        H8.a LTV courant (prêt restant / valeur du logement aujourd'hui) : un logement qui a perdu de
             la valeur ne permet plus de refinancer (−) ;
        H8.b chômage de l'État : un emprunteur sans emploi sûr n'obtient pas de nouveau prêt (−) ;
  H9  un primo-accédant rembourse moins dans ses premières années : peu d'épargne pour les frais, et
      il découvre le marché. Croisée avec l'ancienneté : primo × prêt jeune (−) ;
  H10 deux emprunteurs ou plus remboursent plus : deux revenus, un dossier plus solide (+) ;
  H11 l'assurance prêt (MI, en %), en plus du LTV : sens appris sur l'apprentissage (cas particulier) ;
  H12 un prêt de refinancement rembourse moins qu'un prêt d'achat : l'emprunteur a déjà profité d'une
      baisse (−). Deux parties : H12.a l'effet (−), H12.b refinancement × occasion (−) ;
  H13 un logement qui n'est pas la résidence principale (secondaire ou locatif) rembourse moins : le
      refinancement y est plus cher et plus difficile (−). H13.a l'effet (−), H13.b × occasion (−) ;
  H20 un prêt passé par un intermédiaire (courtier, correspondant, tiers) rembourse plus qu'un prêt
      d'agence : l'intermédiaire relance l'emprunteur dès qu'un meilleur taux existe (+).
      H20.a l'effet (+), H20.b intermédiaire × occasion (+) ;
  H21 un prêt de 15 ans (180 mois) rembourse moins qu'un prêt de 30 ans (360 mois) : mensualité déjà
      haute, capital vite remboursé, le gain d'un refinancement est plus petit (−). Les autres durées
      (10, 20, 25 ans…) ne sont ni l'un ni l'autre : manquantes pour H21, comme l'autre type de bien en H23 ;
  H22 un bien de 2 à 4 logements rembourse moins qu'un logement seul : c'est souvent un investissement
      (−). Jugée APRÈS H13, avec l'occupation dans son modèle : sinon H22 mesurerait H13 une 2e fois ;
  H23 un appartement en copropriété ou un logement préfabriqué rembourse moins qu'une maison
      individuelle : les banques prêtent moins volontiers sur ces biens (−). Deux parties :
        H23.a copropriété (−) ; H23.b préfabriqué (−) ;
  H24 les occasions passées (H7 du bloc 2) × FICO haut : sens appris sur l'apprentissage (cas
      particulier). Un FICO bas qui a laissé passer des occasions a peut-être été REFUSÉ, pas
      endormi : le sens n'est pas évident à l'avance.
H14 à H19 sont au bloc 2 ; H15 (remboursements partiels) est une limite de mesure (chapitre 1).
Limite de la base, écrite d'avance : pas de retards de paiement mois par mois ni de modifications de
prêt dans l'extrait. dtt_dlq_status_final ne sert JAMAIS de variable : il est connu à la fin du suivi,
pas à la date d (ce serait utiliser l'avenir), comme toutes les variables dtt_.

------------------------------------------------------------------------------------------------
CE QUI EST REPRIS DU BLOC 2, TEL QUEL
------------------------------------------------------------------------------------------------
  - la cible Y, les lignes, les échantillons (apprentissage 70 % / test 30 % par prêt, 2010-2020 ;
    mise de côté 2021 ; hors temps 2022-2025) et la graine ;
  - l'écart (taux du contrat − PMMS du mois), l'écart à l'origine, l'occasion favorable
    (écart > SEUIL_OCCASION) et les occasions passées : UNE définition, celle du bloc 2 ;
  - la règle de découpage en classes (decouper, en_classes) ;
  - la règle de jugement, ses seuils, ses fonctions de mesure, les 13 coupures, la règle de choix du
    modèle (rang moyen) et le backtesting : regles.py ;
  - les deux modèles de départ : la régression du bloc 2 (ancienneté + écart + écart à l'origine) est
    la RÉFÉRENCE ; LightGBM sans tendance du bloc 2 est le CHALLENGER. Le bloc 3 doit battre les deux.

------------------------------------------------------------------------------------------------
LES CONTRÔLES DU BLOC 3 : DANS TOUS LES MODÈLES, SANS VERDICT
------------------------------------------------------------------------------------------------
Un contrôle n'est jugé par aucune hypothèse. Il est là pour que son effet ne soit pas attribué à une
variable de profil. Son sens est écrit (SENS_CONTROLES) pour la lecture seulement.
  - écart à l'origine (repris du bloc 2) ;
  - solde restant (solde_theorique, 01) : un gros prêt rapporte plus à refinancer, à écart égal (+).
    C'est lui, et pas le montant à l'origine : le gain se calcule sur ce qui reste dû à la date d ;
    les deux ensemble mesureraient deux fois la même chose ;
  - durée restante (mois_restants, 01) : peu de mensualités restantes, peu de gain à refinancer (−) ;
  - gain en dollars = écart × solde restant : ce que l'emprunteur gagne par an, en dollars, s'il
    refinance. Il remplace « montant × écart » : un seul croisement de la taille et de l'écart (+) ;
  - DTI manquant (dti_manquant, 01) : ce sont surtout les prêts HARP, refinancés sans nouveau dossier.
Modèle de base du bloc 3 = BASE_MODELE du bloc 2 + ces contrôles (C4). Toutes les hypothèses sont
jugées contre lui. La référence du bloc 2 (sans contrôles) reste comparée en C13.

------------------------------------------------------------------------------------------------
LA RÈGLE DE JUGEMENT : CELLE DU BLOC 2, SANS RIEN CHANGER
------------------------------------------------------------------------------------------------
Trois contrôles, les mêmes seuils (regles.py) :
  1. L'EFFET, sur les dates de l'apprentissage : le coefficient de la dernière classe contre la
     première (ou de l'indicateur contre 0), dans « modèle de base + la variable », erreurs groupées
     par prêt ; « attendu » : significatif à 5 % et du sens attendu ; « contraire » : significatif et
     de l'autre sens ; « non significatif » sinon ;
  2. UTILE, sur le hors temps : la prévision (AUC + GAIN_AUC_MIN, Brier et log-loss en baisse) ET la
     calibration (erreur en baisse) sont améliorées ;
  3. STABLE : l'effet « attendu » au moins ANNEES_STABLES_MIN années du hors temps sur 4.
  Verdict : « rejetée », « non démontrée », « confirmée », « fragile », « instable » (bloc 2).
Ce qui s'ajoute au bloc 3, réglé ICI avec la même règle :
  UNE HYPOTHÈSE EN PLUSIEURS PARTIES (H4, H8, H12, H13, H20, H23) : chaque partie a SON verdict
    (H4.a, H4.b…). Pas de « meilleur verdict » comme H6 au bloc 2 : là, les six retards mesuraient la
    même chose ; ici, les parties mesurent des choses différentes (FICO et LTV ne se remplacent pas).
  UNE INTERACTION (H4, H9, H12.b, H13.b, H20.b, H24) : comme H18 au bloc 2. Le modèle comparé contient
    les DEUX effets seuls ET leur produit ; le modèle de départ contient les deux effets seuls
    (option base=). Seul le coefficient du produit est jugé. Les deux effets sont des indicateurs 0/1
    définis à l'avance (0.c) : le produit vaut 1 quand les deux sont vrais, il se lit « en plus ».
  UNE VARIABLE À PLUSIEURS MODALITÉS (finalité, occupation, canal, type de bien) : un indicateur 0/1
    par comparaison, écrit à l'avance (0.c) ; la modalité de référence est la plus fréquente
    attendue : achat, résidence principale, agence, maison individuelle.
  UNE VARIABLE AVEC DES MANQUANTS : les manquants sont mis dans la classe de référence (classe 0) ET
    une variable « <nom>_manquant » (0/1) entre dans le même modèle. C'est exactement une classe à
    part pour les manquants, mais elle n'est JAMAIS la classe lue pour l'effet (dernière contre
    première). Pour le DTI, cette variable est dti_manquant (01), déjà un contrôle.
  UN INDICATEUR 0/1 n'est pas redécoupé : ses deux modalités sont fixées à l'avance (0.c). La règle
    des PART_MIN des lignes (decouper) sert aux variables continues ; l'appliquer à un indicateur
    ferait disparaître une hypothèse rare (logement préfabriqué) avant même de la juger.
  UNE VARIABLE AU-DELÀ DE SEUIL_MANQUANTS de manquants (C1.a) : le script s'ARRÊTE, comme au bloc 2
    (B2) : on ne juge pas une hypothèse sur une variable que les règles retirent.
  H11 ET H24, SENS APPRIS : le sens n'est pas écrit d'avance, faute de raison économique claire. On
    l'estime UNE fois sur l'apprentissage, on l'écrit dans SENS_ATTENDU (affiché et enregistré), puis
    on juge utile et stable sur le hors temps avec ce sens fixé. Contrôle 1 : « attendu » si le
    coefficient est significatif, « non significatif » sinon. Elles ne peuvent PAS être rejetées : on
    l'écrit à côté du verdict. Base de H11 : modèle de base + LTV à l'origine ; base de H24 : modèle
    de base + occasions passées + FICO haut.
  H12 × DTI MANQUANT (C11) : une SENSIBILITÉ, pas un verdict. H12.a est refait en ajoutant
    refinancement × DTI manquant ; si le sens change, l'effet de H12 vient des prêts HARP.
Ce qui n'est PAS un verdict, et n'en change aucun : les coupures (C8), la sensibilité de H12 (C11),
SHAP et ses interactions (C7), le backtesting (C15), les chocs (C16). Ils sont affichés à côté des verdicts.

------------------------------------------------------------------------------------------------
LES VARIABLES MENSUELLES : CONNUES À LA DATE d, PAS APRÈS
------------------------------------------------------------------------------------------------
Une banque qui prévoit à la date d n'a que ce qui est PUBLIÉ à cette date. Règle unique :
  valeur à la date d = la dernière valeur dont la date de publication est au plus d.
  - prix FHFA (trimestriels, par État) : un trimestre est publié DECALAGE_HPI mois après sa fin ;
  - chômage BLS (mensuel, par État) : un mois est publié DECALAGE_CHOMAGE mois après ;
  - un mois manquant dans la source (chômage d'octobre 2025, non publié) : on garde la dernière
    valeur publiée (septembre). C'est la même règle, pas une exception.
LTV courant = solde restant / (valeur du logement à l'origine × prix de l'État publié à d / prix de
l'État publié au mois d'origine), valeur à l'origine = montant à l'origine / LTV à l'origine. Les deux
prix suivent la même règle de publication. Plafonné à LTV_MAX (cadre.py), comme les LTV d'origine.

------------------------------------------------------------------------------------------------
LES MODÈLES, LE CHOIX, L'ÉVALUATION
------------------------------------------------------------------------------------------------
  - Régression profil (C5) : base + toutes les variables d'hypothèse, liste fixée en 0.c, sans
    sélection pas à pas (une sélection choisirait avec les résultats). Deux variables trop liées
    (V de Cramér > SEUIL_CRAMER_PAIRE ou Spearman > SEUIL_SPEARMAN sur l'apprentissage, C3) :
    chacune garde son jugement, mais le modèle profil ne garde que celle dont l'IV est le plus haut ;
    une variable du modèle de base ou un contrôle n'est jamais retirée (c'est l'autre qui l'est).
    Estimée sur TOUT l'apprentissage, comme tous les modèles : avec autant de variables, regles.py la
    calcule sans construire la matrice des combinaisons (LIMITE_COMBINAISONS) ; même modèle, mêmes
    résultats (expliqué en C5).
  - Coupures (C8) : celles du bloc 2 (B6). Les régressions des hypothèses en apprentissage cumulé et
    glissant ; les candidats du choix (C5, C6, C7, challenger) en cumulé seulement.
  - Régression profil avec interactions (C6) : C5 + toutes les interactions de 0.c.
  - LightGBM profil (C7) : les variables de C5, en valeurs exactes ; sans tendance (comme le challenger
    du bloc 2) ni occasions passées (pas dans le modèle de base du bloc 3). Seul l'écart est contraint à jouer dans un sens (SENS_ECART, règle
    du bloc 2) : les sens du profil sont justement ce qu'on teste, on ne les impose pas. Réglages,
    paramètres et lecture SHAP du bloc 2 (regles.py, section 15). Estimé sur tout l'apprentissage,
    comme le LightGBM du bloc 2.
  - Choix (C13) : la règle du bloc 2 (rang moyen = moitié prévision, moitié calibration, sur les
    années de test des coupures d'AVANT le hors temps), entre : la référence du bloc 2, le challenger
    du bloc 2, la régression profil, la régression profil avec interactions, LightGBM profil. Le
    benchmark est affiché, pas candidat. Le gagnant part au bloc 4.
  - Évaluation (C14) : AUC, Gini (AR), CAP, paires concordantes, Brier, calibration, prévu / observé,
    PSI ; par année et par segment de profil.
"""

import json
import os
import re
import sys
import time

# LightGBM a besoin d'OpenMP (« libomp ») : même relance que le bloc 2 si la bibliothèque manque.
try:
    import lightgbm as lgb
except OSError:
    if os.environ.get("DRIM_RELANCE") == "1":
        raise
    import sklearn
    os.execve(sys.executable, [sys.executable] + sys.argv,
              dict(os.environ, DRIM_RELANCE="1",
                   DYLD_LIBRARY_PATH=os.path.join(os.path.dirname(sklearn.__file__), ".dylibs")))

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

# Chemins, périodes, seuils et classes communs à tous les scripts : cadre.py.
from cadre import (SORTIES as FICHIERS, EXTERNES, LTV_MAX, SEUIL_MANQUANTS, SEUIL_SPEARMAN,
                   SEUIL_CRAMER_PAIRE, TAILLE_TIRAGE_TESTS, CLASSES_ANCIENNETE, GRAINE, SEUIL_SEGMENT,
                   TRANCHES_FICO, TRANCHES_LTV, TRANCHES_DTI, nombre, v_de_cramer,
                   vers_numero, vers_aaaamm, mois_origination,
                   force_du_lien, style_figures, enregistrer_csv as _enregistrer,
                   BORNES_NIVEAU, ENCRE, ENCRE_2, GRILLE, BLEU, ORANGE, VERT, JAUNE, BLEUS)

# UNE SEULE DÉFINITION : les échantillons, l'écart, les occasions, la règle des classes, les mesures et
# la règle de jugement viennent du MÊME fichier que le bloc 2 (regles.py). Deux copies finiraient par
# diverger. Le bloc 3 a donc EXACTEMENT les échantillons, l'écart et les classes du bloc 2.
from figures_presentation import figure_annees
from regles import (pct, fr, SEUIL_OCCASION, CHOCS_TAUX, BASE_MODELE, REGLES_CLASSES, PART_MIN, ECART_MIN,
                    MAX_CLASSES, Z_5_POUR_CENT, ORDRE_VERDICTS, decouper, en_classes, etiquettes, v_cramer_classes, creer_echantillons, textes_periodes,
                    courbe_pmms, ecart_retarde, ecart_a_l_origine, occasions_passees,
                    univarie, lien_avec_y, woe_iv, force_iv, effet_variable, mesures, Regressions,
                    SENS_ECART, PARAMS_FIXES, PART_PRETS_CV, NB_PARTS_CV, TAILLE_SHAP, NB_TRANCHES_SHAP, courbe_shap,
                    regler_lgb, table_benchmark, gains, prevision_et_calibration, dans_bornes, TEXTE_NIVEAU,
                    annees_test_coupures, lignes_coupure, regression_coupure, SCHEMAS_COUPURE,
                    classer_candidats, psi, lecture_psi, psi_score, PARTS_CALIBRATION, numero_de_part,
                    paires_concordantes, courbe_cap, backtest, facteur_de_groupement, NIV_BAS, NIV_HAUT)

style_figures()

# Lancer partie par partie : « python3 04_bloc3_credit.py C5 » s'arrête à la fin de C5 (tout ce qui est
# avant est refait, rien après). Sans argument, le script va jusqu'au bout (C16).
ARRET = sys.argv[1].upper() if len(sys.argv) > 1 else None
if ARRET is not None and ARRET not in {f"C{n}" for n in range(1, 17)}:
    sys.exit(f"Argument inconnu : {sys.argv[1]} (attendu : C1 à C16)")


def arreter_apres(partie):
    """Arrête le script à la fin de `partie` si c'est celle demandée en argument."""
    if partie == ARRET:
        print(f"\nArrêt demandé à la fin de {partie}.")
        sys.exit(0)


# ---------------------------------------------------------------------------
# 0. Chemins et lecture
# ---------------------------------------------------------------------------
SORTIES = FICHIERS / "bloc3"                   # tableaux et figures du bloc 3
SORTIES.mkdir(parents=True, exist_ok=True)
# Le dossier ne garde que les sorties de CE passage (même règle qu'au bloc 2) : on efface les fichiers du
# bloc 3 (« C….csv » et « C….png ») des seules parties que ce lancement refait, de C1 jusqu'à l'arrêt
# demandé (jusqu'à C16 sans argument). Deux exceptions :
#   - les parties APRÈS l'arrêt ne sont pas refaites : leurs fichiers d'un lancement précédent restent ;
#   - C8a_performances_par_coupure.csv n'est jamais effacé ici : c'est le fichier de reprise de C8
#     (environ une heure de calcul). C8 le relit seulement s'il correspond exactement à ce lancement
#     (reprendre_c8, plus bas) ; sinon C8 est refait et le fichier est réécrit.
DERNIERE_PARTIE = int(ARRET[1:]) if ARRET is not None else 16
FICHIER_REPRISE_C8 = "C8a_performances_par_coupure.csv"
for ancien in list(SORTIES.glob("C*.csv")) + list(SORTIES.glob("C*.png")):
    numero = re.match(r"C(\d+)", ancien.name)
    if (numero is not None and int(numero.group(1)) <= DERNIERE_PARTIE
            and ancien.name != FICHIER_REPRISE_C8):
        ancien.unlink()


def enregistrer_csv(tableau, nom):
    """Enregistre un tableau du bloc 3 dans sorties/bloc3/ (format commun de cadre.py)."""
    _enregistrer(tableau, SORTIES / nom)


# --- Lecture : deux fichiers reliés par la position du prêt (« pos »), comme au bloc 2 ----------
# prets  : une ligne par PRÊT : les colonnes du bloc 2 (taux, durée, premier paiement, génération) et
#          les variables d'origination du profil ;
# lignes : une ligne par prêt × mois d. Les variables mensuelles (solde et durée restants) sont lues
#          en C2, où elles servent.
COLONNES_BLOC2 = ["pos", "original_interest_rate_", "duree_pmms", "first_payment_date_", "generation"]
COLONNES_PROFIL = ["classic_fico_", "original_loan_to_value_ltv_", "original_debt_to_income_dti_rati",
                   "dti_manquant", "mortgage_insurance_percentage_mi", "first_time_homebuyer_indicator_",
                   "number_of_borrowers_", "loan_purpose_", "occupancy_status_", "channel_",
                   "number_of_units_", "property_type_", "original_upb_", "original_loan_term_",
                   "property_state_"]
prets = pd.read_parquet(FICHIERS / "prets_complets.parquet", columns=COLONNES_BLOC2 + COLONNES_PROFIL)
assert (prets["pos"].to_numpy() == np.arange(len(prets))).all()   # ligne i = prêt de position i
lignes = pd.read_parquet(FICHIERS / "lignes_completes.parquet",
                         columns=["pos", "mois_ref", "anciennete", "Y"])
pos = lignes["pos"].to_numpy()                     # position du prêt de chaque ligne
mois = lignes["mois_ref"].to_numpy()               # date d, en numéro de mois
anciennete = lignes["anciennete"].to_numpy()       # âge du prêt à la date d (1 = premier paiement)
Y = lignes["Y"].to_numpy()
del lignes
# Les lignes d'un prêt se suivent, mois après mois (nécessaire aux occasions passées) : mêmes contrôles
# qu'au bloc 2.
nouveau_pret = np.r_[True, np.diff(pos) != 0]      # True sur la première ligne de chaque prêt
assert (np.diff(pos) >= 0).all()
assert ((np.diff(anciennete) == 1) | nouveau_pret[1:]).all()
assert (anciennete[nouveau_pret] == 1).all()
print(f"0. Population : {nombre(len(np.unique(pos)))} prêts, {nombre(len(Y))} lignes prêt × mois, "
      f"Y = {pct(Y.mean())}")

# ---------------------------------------------------------------------------
# 0.b  Les échantillons : ceux du bloc 2, par la même fonction (creer_echantillons, regles.py)
# ---------------------------------------------------------------------------
# Apprentissage 70 % / test 30 % des prêts, tirés dans chaque génération (dates avant la mise de côté) ;
# mise de côté non utilisée ; hors temps. Même graine, même fonction : mêmes prêts de chaque côté.
# rng : le générateur après le tirage ; il tire ensuite les mêmes lignes de tests qu'en B1.b (C1.b).
pret_apprentissage, echantillon, rng = creer_echantillons(prets["generation"].to_numpy(), pos, mois)
ANNEE_DEBUT, ANNEE_FIN, ANNEE_MISE, ANNEE_HT, APP_TEXTE, MISE_TEXTE, HT_TEXTE = textes_periodes(mois)
NOMS_ECHANTILLONS = ["apprentissage", "test", f"{MISE_TEXTE} (non utilisée)", "hors temps"]
MASQUES = {"apprentissage": echantillon == 0, "test": echantillon == 1, "hors temps": echantillon == 3}
app = MASQUES["apprentissage"]
y_app = Y[app]
annee_ligne = mois // 12                           # année de la date d de chaque ligne (contrôle 3)
resume_ech = pd.DataFrame({
    "lignes": np.bincount(echantillon, minlength=4),
    "prets": [len(np.unique(pos[echantillon == k])) for k in range(4)],
    "taux_Y": np.bincount(echantillon, weights=Y, minlength=4) / np.bincount(echantillon, minlength=4),
}, index=NOMS_ECHANTILLONS)
print("0.b Échantillons (les mêmes qu'au bloc 2) :")
print(resume_ech.round(4).to_string())


# ---------------------------------------------------------------------------
# 0.c  Les variables de profil, leur définition et leur sens attendu
# ---------------------------------------------------------------------------
# Codes Freddie Mac (dictionnaire de Deloitte). Les seuils des indicateurs « haut » sont des seuils
# d'octroi du marché, connus avant les données, et pas des médianes calculées sur la base (qui
# changeraient avec l'échantillon) :
#   FICO ≥ 740 : la meilleure tranche de prix des agences (TRANCHES_FICO de cadre.py, 4e borne) ;
#   LTV > 80   : au-delà, l'assurance prêt est obligatoire (TRANCHES_LTV, 3e borne : la tranche 81-90) ;
#   DTI ≥ 44 (plus de 43) : au-delà de 43, le prêt n'est plus « qualifié » au sens de la loi (TRANCHES_DTI,
#                4e borne : la tranche 44-50 du bloc 1).
# Lus dans les tranches communes (cadre.py, celles du bloc 1), pas recopiés :
FICO_HAUT = TRANCHES_FICO[0][3]       # 740 : FICO ≥ FICO_HAUT (les tranches du FICO sont fermées à gauche)
LTV_HAUT = TRANCHES_LTV[0][2]         # 80  : LTV > LTV_HAUT (les tranches du LTV sont fermées à droite)
DTI_HAUT = TRANCHES_DTI[0][3]         # 44  : DTI ≥ DTI_HAUT, soit « plus de 43 » (tranche 44-50 du bloc 1)

# Indicateurs 0/1, avec leur modalité de référence (valeur 0). Un manquant reste manquant : il forme
# sa propre classe (règle des manquants, en tête du script). Toute autre modalité vaut aussi manquant.
#   nom : (colonne de la base, test « vaut 1 », test « vaut 0 »)
INDICATEURS = {
    "primo": ("first_time_homebuyer_indicator_", lambda x: x == "Y", lambda x: x == "N"),        # H9
    "deux_emprunteurs": ("number_of_borrowers_", lambda x: x >= 2, lambda x: x == 1),            # H10
    "refi": ("loan_purpose_", lambda x: x.isin(["N", "C", "R"]), lambda x: x == "P"),             # H12
    "non_principale": ("occupancy_status_", lambda x: x.isin(["S", "I"]), lambda x: x == "P"),    # H13
    "intermediaire": ("channel_", lambda x: x.isin(["B", "C", "T"]), lambda x: x == "R"),         # H20
    "quinze_ans": ("original_loan_term_", lambda x: x == 180, lambda x: x == 360),                # H21
    "plusieurs_logements": ("number_of_units_", lambda x: x.between(2, 4), lambda x: x == 1),     # H22
    "copropriete": ("property_type_", lambda x: x.isin(["CO", "CP"]),
                    lambda x: x.isin(["SF", "PU", "MH"])),                                        # H23.a
    "prefabrique": ("property_type_", lambda x: x == "MH",
                    lambda x: x.isin(["SF", "PU", "CO", "CP"])),                                  # H23.b
}
# Refinancement = N (sans retrait), C (avec retrait) et R (non précisé) ; la différence avec et sans
# retrait est montrée en C1 (classes), elle n'est pas une hypothèse à part.
# Maison individuelle = SF (maison seule) et PU (lotissement de maisons, « PUD ») : ce sont des maisons.
# Pour H23.a et H23.b, l'autre type de bien vaut 0 (pas manquant). Pourquoi : si l'autre type valait
# manquant, « copropriété manquant » serait exactement « préfabriqué = 1 » (et l'inverse) ; dans un modèle
# qui a les deux variables (C5, C6), deux colonnes identiques : coefficients non identifiés.
# Avec 0 : quand les deux sont dans le modèle, la référence est bien la maison individuelle (SF, PU).
# Seules, chacune compare son type à tous les autres biens (l'autre type pèse peu : 0,4 % et 7 %).
# Prêt de 15 ans (H21) : la DURÉE DU CONTRAT, 180 mois contre 360 mois. Pas duree_pmms (01), qui range
# avec les 30 ans tout prêt de plus de 180 mois (20 et 25 ans compris) : il sert à choisir la courbe du
# PMMS, pas à comparer deux durées. Les autres durées valent manquant (règle des manquants).
# Prêt jeune (H9) : ancienneté dans la première ou la deuxième classe de CLASSES_ANCIENNETE (cadre.py,
# 36 mois ou moins), la même borne que le bloc 1.
ANCIENNETE_JEUNE = CLASSES_ANCIENNETE[0][2]

# Variables continues, en classes sur l'apprentissage (règle du bloc 2 : decouper, en_classes).
#   (nom lisible, hypothèse, règle de découpage)
VARIABLES = {
    "fico": ("FICO à l'origine", "H4", "monotone"),
    "ltv": ("LTV à l'origine (%)", "H4, H11", "monotone"),
    "dti": ("DTI à l'origine (%)", "H4", "monotone"),
    "mi": ("Assurance prêt (% couvert)", "H11", "monotone"),
    "ltv_courant": ("LTV courant (%)", "H8.a", "monotone"),
    "chomage": ("Chômage de l'État (%)", "H8.b", "monotone"),
    "solde_restant": ("Solde restant ($)", "contrôle", "libre"),
    "duree_restante": ("Durée restante (mois)", "contrôle", "libre"),
    "gain_dollars": ("Gain en dollars (écart × solde)", "contrôle", "libre"),
}

# Les interactions, toutes écrites ici : (premier effet, second effet). « occasion » = écart du mois
# > SEUIL_OCCASION (définition du bloc 2) ; « fico_haut » = FICO ≥ FICO_HAUT, etc. ; « jeune » =
# ancienneté ≤ ANCIENNETE_JEUNE ; « occasions » = occasions passées (H7, mesure retenue au bloc 2).
INTERACTIONS = {
    "fico_haut_x_occasion": ("fico_haut", "occasion"),                 # H4.a
    "ltv_haut_x_occasion": ("ltv_haut", "occasion"),                   # H4.b
    "dti_haut_x_occasion": ("dti_haut", "occasion"),                   # H4.c
    "primo_x_jeune": ("primo", "jeune"),                               # H9
    "refi_x_occasion": ("refi", "occasion"),                           # H12.b
    "non_principale_x_occasion": ("non_principale", "occasion"),       # H13.b
    "intermediaire_x_occasion": ("intermediaire", "occasion"),         # H20.b
    "occasions_x_fico_haut": ("occasions", "fico_haut"),               # H24
}
INTERACTION_SENSIBILITE = {"refi_x_dti_manquant": ("refi", "dti_manquant")}   # C11, pas un verdict

# Sens attendu, écrit ICI, avant tout résultat, et nulle part ailleurs : + si le taux de Y doit être
# plus fort quand l'indicateur vaut 1 (ou dans la dernière classe), à autres variables égales.
# H11 (mi) et H24 n'y sont pas : leur sens est appris sur l'apprentissage, puis ajouté ici (C9, C10)
# AVANT d'être jugé sur le hors temps.
SENS_ATTENDU = {
    "fico_haut_x_occasion": +1,       # H4.a : bon score, la banque dit oui à l'occasion
    "ltv_haut_x_occasion": -1,        # H4.b : peu d'apport, refinancement plus difficile
    "dti_haut_x_occasion": -1,        # H4.c : revenus déjà très engagés, idem
    "ltv_courant": -1,                # H8.a : logement qui a perdu de la valeur
    "chomage": -1,                    # H8.b : emploi moins sûr, dossier refusé
    "primo_x_jeune": -1,              # H9   : primo-accédant, les premières années
    "deux_emprunteurs": +1,           # H10  : deux revenus
    "refi": -1,                       # H12.a : a déjà profité d'une baisse
    "refi_x_occasion": -1,            # H12.b : et réagit moins à la suivante
    "non_principale": -1,             # H13.a : refinancement plus cher
    "non_principale_x_occasion": -1,  # H13.b : et moins de réaction à l'occasion
    "intermediaire": +1,              # H20.a : l'intermédiaire relance l'emprunteur
    "intermediaire_x_occasion": +1,   # H20.b : surtout quand une occasion se présente
    "quinze_ans": -1,                 # H21  : gain de refinancement plus petit
    "plusieurs_logements": -1,        # H22  : souvent un investissement
    "copropriete": -1,                # H23.a : bien moins facile à refinancer
    "prefabrique": -1,                # H23.b : idem
}
SENS_APPRIS = ("mi", "occasions_x_fico_haut")      # H11, H24 : sens estimé une fois sur l'apprentissage

# Sens des contrôles : pour la LECTURE seulement, aucun verdict n'en dépend.
SENS_CONTROLES = {"solde_restant": +1, "duree_restante": -1, "gain_dollars": +1}
CONTROLES_BLOC3 = ["solde_restant", "duree_restante", "gain_dollars", "dti_manquant"]
BASE_BLOC3 = BASE_MODELE + CONTROLES_BLOC3          # ancienneté + écart + écart à l'origine + contrôles

# Les hypothèses : (code, variable jugée, variables ajoutées au modèle de base AVANT le jugement).
# Les variables ajoutées sont les effets seuls d'une interaction (règle H18) ou un contrôle propre à
# l'hypothèse (H11 : le LTV ; H22 : l'occupation, jugée avant ; H9 : le refinancement, car un prêt de
# refinancement est codé « non primo-accédant » : sans lui, H9 comparerait les primo-accédants aux
# refinancements, c'est-à-dire H12).
HYPOTHESES = [
    ("H4.a", "fico_haut_x_occasion", ["fico_haut", "occasion"]),
    ("H4.b", "ltv_haut_x_occasion", ["ltv_haut", "occasion"]),
    ("H4.c", "dti_haut_x_occasion", ["dti_haut", "occasion"]),
    ("H8.a", "ltv_courant", []),
    ("H8.b", "chomage", []),
    ("H9", "primo_x_jeune", ["primo", "jeune", "refi"]),
    ("H10", "deux_emprunteurs", []),
    ("H11", "mi", ["ltv"]),
    ("H12.a", "refi", []),
    ("H12.b", "refi_x_occasion", ["refi", "occasion"]),
    ("H13.a", "non_principale", []),
    ("H13.b", "non_principale_x_occasion", ["non_principale", "occasion"]),
    ("H20.a", "intermediaire", []),
    ("H20.b", "intermediaire_x_occasion", ["intermediaire", "occasion"]),
    ("H21", "quinze_ans", []),
    ("H22", "plusieurs_logements", ["non_principale"]),
    ("H23.a", "copropriete", []),
    ("H23.b", "prefabrique", []),
    ("H24", "occasions_x_fico_haut", ["occasions", "fico_haut"]),
]
assert all(v in SENS_ATTENDU or v in SENS_APPRIS for _, v, _ in HYPOTHESES), "hypothèse sans sens écrit"
# L'énoncé de chaque hypothèse, tel qu'il est écrit en tête du script (repris dans les tableaux de verdicts).
ENONCES = {
    "H4.a": "à écart égal, un FICO haut profite plus d'une occasion de refinancer",
    "H4.b": "à écart égal, un LTV haut profite moins d'une occasion de refinancer",
    "H4.c": "à écart égal, un DTI haut profite moins d'une occasion de refinancer",
    "H8.a": "un LTV courant haut (logement qui a perdu de la valeur) freine le remboursement",
    "H8.b": "un chômage haut dans l'État freine le remboursement",
    "H9": "un primo-accédant rembourse moins dans ses premières années",
    "H10": "deux emprunteurs ou plus remboursent plus",
    "H11": "l'assurance prêt joue en plus du LTV (sens appris sur l'apprentissage)",
    "H12.a": "un prêt de refinancement rembourse moins qu'un prêt d'achat",
    "H12.b": "un prêt de refinancement réagit moins à une occasion",
    "H13.a": "un logement qui n'est pas la résidence principale rembourse moins",
    "H13.b": "un logement qui n'est pas la résidence principale réagit moins à une occasion",
    "H20.a": "un prêt passé par un intermédiaire rembourse plus qu'un prêt d'agence",
    "H20.b": "un prêt passé par un intermédiaire réagit plus à une occasion",
    "H21": "un prêt de 15 ans rembourse moins qu'un prêt de 30 ans",
    "H22": "un bien de 2 à 4 logements rembourse moins qu'un logement seul",
    "H23.a": "un appartement en copropriété rembourse moins qu'une maison individuelle",
    "H23.b": "un logement préfabriqué rembourse moins qu'une maison individuelle",
    "H24": "les occasions passées jouent autrement selon le FICO (sens appris sur l'apprentissage)",
}
assert set(ENONCES) == {h for h, _, _ in HYPOTHESES}

# Variables trop liées (C3) : TOUTES les paires de variables de profil sont vérifiées, comme au bloc 2
# (B1.c), sauf deux variables tirées de la même colonne (FICO et FICO haut ; copropriété et préfabriqué) :
# leur lien vient de leur définition, pas des données.

# ---------------------------------------------------------------------------
# 0.d  Les variables mensuelles : délais de publication
# ---------------------------------------------------------------------------
# Délais fixés d'après le calendrier des producteurs, pas d'après les données :
#   FHFA : l'indice d'un trimestre sort environ deux mois après la fin du trimestre ;
#   BLS  : le chômage des États d'un mois sort le mois suivant.
DECALAGE_HPI = 2                      # mois après la fin du trimestre
DECALAGE_CHOMAGE = 1                  # mois après le mois mesuré
SERIE_CHOMAGE = "003"                 # code BLS de la série « taux de chômage » (fin du series_id)

# ---------------------------------------------------------------------------
# 0.e  La sensibilité (C16), écrite d'avance
# ---------------------------------------------------------------------------
# Le modèle retenu (C13) n'est jamais réestimé ; chaque variable touchée est refaite, puis remise dans
# ses classes avec les MÊMES bornes (en_classes). Tout le reste ne bouge pas (« toutes choses égales par
# ailleurs »), sur toutes les lignes du hors temps, et sur le portefeuille de la dernière date d.
# Taux du marché : les chocs du bloc 2 (CHOCS_TAUX, regles.py), le PMMS déplacé de choc points. Au bloc 2,
#   seul l'écart du mois bougeait. Au bloc 3, trois variables sont calculées à partir de cet écart : elles
#   bougent avec lui, sinon le modèle verrait un écart nouveau avec un gain et une occasion anciens :
#     écart du mois       = écart − choc ;
#     gain en dollars     = (écart − choc) × solde restant / 100 ;
#     occasion            = (écart − choc) > SEUIL_OCCASION, et donc chaque interaction « × occasion ».
#   Ne bougent PAS, comme au bloc 2 : l'écart à l'origine (fixé à l'octroi) et les occasions passées (le
#   choc porte sur le mois d, pas sur les mois d'avant).
# Prix des logements : tous les prix des États baissés de CHOC_PRIX à la date d (le prix à l'origine ne
#   bouge pas) ; le LTV courant est refait (il est divisé par 1 + CHOC_PRIX, puis plafonné à LTV_MAX).
#   Si le modèle retenu n'a pas le LTV courant, ce choc ne change aucune prévision : on l'affiche quand
#   même, avec cette mention (c'est un résultat : le modèle ne voit pas les prix des logements).
CHOC_PRIX = -0.10

# ---------------------------------------------------------------------------
# 0.f  Les segments de profil (C14, C15), écrits d'avance
# ---------------------------------------------------------------------------
# Les mesures et le backtesting sont aussi lus segment par segment. Les segments croisent les trois
# indicateurs d'octroi qui portent les hypothèses principales du bloc (0.c) : FICO haut (H4.a), LTV haut
# (H4.b) et refinancement (H12) ; 2 × 2 × 2 = 8 segments. Peu de segments, définis par des seuils de
# marché et pas par les résultats : chacun garde assez de lignes pour un taux stable (Deloitte : des
# segments peu nombreux et stables). Un indicateur manquant compte pour 0 (même règle que les
# interactions, C4).
SEGMENTS_PROFIL = ("fico_haut", "ltv_haut", "refi")

# ---------------------------------------------------------------------------
# 0.g  Construire les variables
# ---------------------------------------------------------------------------
# --- Les variables du bloc 2, par les mêmes fonctions (regles.py) ---------------------------------
# Écart du mois (H2), écart à l'origine (contrôle), occasions passées (H7, la mesure retenue au bloc 2) :
# une seule définition, celle du bloc 2.
pmms, BASE, PMMS = courbe_pmms()
taux_contrat = prets["original_interest_rate_"].to_numpy(dtype=float)
quinze_ans_ligne = (prets["duree_pmms"].to_numpy() == 15)[pos]          # PMMS 15 ans ? (par ligne)
ecart = ecart_retarde(taux_contrat[pos], mois, 0, quinze_ans_ligne, BASE, PMMS)
ecart_origine = ecart_a_l_origine(taux_contrat, prets["duree_pmms"].to_numpy(),
                                  prets["first_payment_date_"], BASE, PMMS)[0][pos]
occasions = occasions_passees(ecart, nouveau_pret)
del pmms, quinze_ans_ligne

# Les deux effets seuls des interactions qui ne sont pas des variables de profil (0.c) :
#   occasion : l'écart du mois dépasse SEUIL_OCCASION (la même occasion qu'en H7 et H18) ;
#   jeune    : le prêt a ANCIENNETE_JEUNE mois ou moins (H9).
occasion = (ecart > SEUIL_OCCASION).astype(np.float32)
jeune = (anciennete <= ANCIENNETE_JEUNE).astype(np.float32)

# Variables du bloc 2, ligne par ligne (float32 : deux fois moins de mémoire). Elles seront mises en
# classes en C4, avec la règle du bloc 2 (decouper) : sur les mêmes lignes d'apprentissage, elle donne
# les mêmes bornes qu'au bloc 2.
table = pd.DataFrame({
    "anciennete": anciennete.astype(np.float32),
    "ecart": ecart.astype(np.float32),
    "ecart_origine": ecart_origine.astype(np.float32),
    "occasions": occasions.astype(np.float32),
    "occasion": occasion,
    "jeune": jeune,
})
del ecart, ecart_origine, occasions, occasion, jeune

# --- Les variables de profil, au niveau du PRÊT --------------------------------------------------
# Une ligne par prêt (750 000 lignes au lieu de 37 millions) : on les recopie sur les lignes (profil[v]
# [pos]) seulement là où on en a besoin. Elles ne changent pas pendant la vie du prêt : connues à
# l'octroi, donc à toute date d.
CONTINUES = {"fico": "classic_fico_", "ltv": "original_loan_to_value_ltv_",
             "dti": "original_debt_to_income_dti_rati", "mi": "mortgage_insurance_percentage_mi"}
profil = pd.DataFrame({v: prets[c].to_numpy(dtype=float) for v, c in CONTINUES.items()})
SOURCE = dict(CONTINUES)                           # la colonne de la base d'où vient chaque variable
for nom, (col, vaut_un, vaut_zero) in INDICATEURS.items():
    un = np.asarray(vaut_un(prets[col]), dtype=bool)
    zero = np.asarray(vaut_zero(prets[col]), dtype=bool)
    assert not (un & zero).any(), f"{nom} : une modalité vaut à la fois 1 et 0"
    profil[nom] = np.where(un, 1.0, np.where(zero, 0.0, np.nan))     # ni l'un ni l'autre : manquant
    SOURCE[nom] = col
# Les indicateurs « haut » des interactions de H4 et H24 (seuils de marché, 0.c) ; manquant si la
# variable l'est.
for nom, v, haut in (("fico_haut", "fico", lambda x: x >= FICO_HAUT), ("ltv_haut", "ltv", lambda x: x > LTV_HAUT),
                     ("dti_haut", "dti", lambda x: x >= DTI_HAUT)):
    x = profil[v].to_numpy()
    profil[nom] = np.where(np.isnan(x), np.nan, haut(x).astype(float))
    SOURCE[nom] = CONTINUES[v]
# Le DTI manquant de 01 est exactement le manquant du DTI : une seule définition, vérifiée ici.
assert (prets["dti_manquant"].to_numpy() == np.isnan(profil["dti"].to_numpy())).all()
INDICATEURS_PROFIL = [v for v in profil.columns if v not in CONTINUES]
NOMS = {"fico": "FICO à l'origine", "ltv": "LTV à l'origine (%)", "dti": "DTI à l'origine (%)",
        "mi": "Assurance prêt (% couvert)",
        "primo": "Primo-accédant", "deux_emprunteurs": "2 emprunteurs et plus",
        "refi": "Refinancement (avec ou sans retrait)", "non_principale": "Pas la résidence principale",
        "intermediaire": "Intermédiaire (courtier, correspondant, tiers)", "quinze_ans": "Prêt de 15 ans",
        "plusieurs_logements": "2 à 4 logements", "copropriete": "Copropriété",
        "prefabrique": "Logement préfabriqué",
        "fico_haut": f"FICO ≥ {FICO_HAUT}", "ltv_haut": f"LTV > {LTV_HAUT} %", "dti_haut": f"DTI ≥ {DTI_HAUT} %",
        "anciennete": "Ancienneté (mois)", "ecart": "Écart (points)", "ecart_origine": "Écart à l'origine (points)",
        "occasions": "Occasions passées (mois)"}
HYP_DE = {}                                        # l'hypothèse (ou les hypothèses) de chaque variable
for code_h, v, ajout in HYPOTHESES:
    for w in [v] + ajout:
        for composant in INTERACTIONS.get(w, (w,)):
            HYP_DE.setdefault(composant, [])
            if code_h not in HYP_DE[composant]:
                HYP_DE[composant].append(code_h)
HYP_DE = {v: ", ".join(h) for v, h in HYP_DE.items()}
HYP_DE.update({v: VARIABLES[v][1] for v in CONTINUES})      # les continues : leur hypothèse écrite en 0.c
VARIABLES_C1 = list(CONTINUES) + INDICATEURS_PROFIL          # les variables d'origination (C1)
assert all(v in NOMS for v in VARIABLES_C1)


# ===========================================================================
# PARTIE A — PRÉPARER LES DONNÉES (C1 à C3)
# ===========================================================================
# Les étapes de B1 (bloc 2), avec les MÊMES fonctions (regles.py) et les mêmes seuils (cadre.py), pour
# les variables d'origination (C1) puis les variables mensuelles (C2) :
#   a. univarié : chaque variable seule, sur les lignes d'apprentissage (manquants, quantiles) ;
#   b. lien avec Y : Kruskal-Wallis, Khi-2 et V de Cramér, sur les lignes tirées de B1.b ;
#   c. classes et WoE / IV : la règle des classes (decouper) pour une variable continue, les deux
#      modalités fixées à l'avance pour un indicateur ; WoE de chaque classe, IV de la variable.
# Puis C3 : les variables liées entre elles, toutes ensemble.
# Tout est calculé sur l'APPRENTISSAGE seul : si le test ou le hors temps servaient à faire les classes,
# ils ne seraient plus des juges neutres. Sur les lignes (et pas les prêts) : le modèle prévoit une ligne.
# La partie A DÉCRIT et vérifie les règles. Elle ne choisit aucune variable : les hypothèses sont
# écrites en 0.c ; seule la règle des variables trop liées (C3) retire une variable du modèle profil.
LIGNES_APP = np.flatnonzero(app)
# Les MÊMES lignes tirées qu'en B1.b (même générateur, même nombre, mêmes lignes d'apprentissage).
tirage = np.sort(rng.choice(LIGNES_APP, TAILLE_TIRAGE_TESTS, replace=False))
y_t = Y[tirage]
ENTIERS = {"fico", "ltv", "dti", "duree_restante"}   # variables à valeurs entières (noms des classes)
mensuel = pd.DataFrame(index=pd.RangeIndex(len(Y)))  # variables mensuelles, remplies en C2
CLASSES = {}                 # bornes de chaque variable, apprises sur l'apprentissage (servent partout)
IV = {}                      # IV de chaque variable (départage deux variables trop liées, C3)


def valeurs(v, lignes):
    """La variable v sur des lignes (numéros de lignes) : une variable de profil est recopiée depuis son
    prêt, une variable mensuelle est lue telle quelle."""
    if v in profil.columns:
        return profil[v].to_numpy()[pos[lignes]]
    return mensuel[v].to_numpy()[lignes].astype(float)


def preparer(variables, code, titre):
    """Les étapes a, b et c ci-dessus pour une liste de variables ; code : « C1 » ou « C2 » (noms des
    sorties). Remplit CLASSES et IV. S'arrête, comme au bloc 2 (B2), si une variable d'hypothèse a plus de
    SEUIL_MANQUANTS de manquants."""
    # --- a. univarié ---
    t_a = pd.DataFrame([{"variable": NOMS[v], "hypothese": HYP_DE.get(v, "—"),
                         "type": "indicateur 0/1" if v in INDICATEURS_PROFIL else "continue",
                         **univarie(valeurs(v, LIGNES_APP))} for v in variables]).set_index("variable")
    t_a["decision"] = np.where(t_a["manquants"] > SEUIL_MANQUANTS,
                               f"à retirer (> {pct(SEUIL_MANQUANTS, 0)} de manquants)", "gardée")
    print(f"\n{code}.a Analyse univariée, {titre} ({nombre(len(LIGNES_APP))} lignes d'apprentissage ; pour un "
          "indicateur, la moyenne est la part de 1) :")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(t_a.round(3).to_string())
    enregistrer_csv(t_a.round(4), f"{code}a_univarie.csv")
    alertes = [f"{NOMS[v]} a plus de {pct(SEUIL_MANQUANTS, 0)} de manquants" for v in variables
               if t_a.loc[NOMS[v], "manquants"] > SEUIL_MANQUANTS]
    assert not alertes, f"Variables contraires aux règles de {code} : " + " ; ".join(alertes)
    # --- b. lien avec Y ---
    t_b = pd.DataFrame([{"variable": NOMS[v], "hypothese": HYP_DE.get(v, "—"), **lien_avec_y(valeurs(v, tirage), y_t)}
                        for v in variables]).set_index("variable").sort_values("v_cramer", ascending=False)
    t_b["force_du_lien"] = force_du_lien(t_b["v_cramer"])
    print(f"\n{code}.b Lien de chaque variable avec Y, {titre} ({nombre(TAILLE_TIRAGE_TESTS)} lignes "
          "d'apprentissage, celles de B1.b ; trié par V de Cramér) :")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(t_b.round(4).to_string())
    enregistrer_csv(t_b.round(6), f"{code}b_lien_avec_Y.csv")
    # --- c. classes, WoE, IV ---
    # Les manquants ne sont dans aucune classe : comptés à part, avec leur WoE, et l'IV les inclut (c'est
    # la classe à part de la règle des manquants, en tête du script).
    lignes_c, resume_c = [], []
    for v in variables:
        x = valeurs(v, LIGNES_APP)
        ok = ~np.isnan(x)
        if v in INDICATEURS_PROFIL:
            bornes = [0.5]
            code_x = (x[ok] > 0.5).astype(np.int64)
            n = np.bincount(code_x, minlength=2).astype(float)
            s = np.bincount(code_x, weights=y_app[ok], minlength=2)
            sens = 1 if s[1] / max(n[1], 1) >= s[0] / max(n[0], 1) else -1
            noms_classes = ["0 (référence)", "1"]
            regle = "deux modalités fixées"
        else:
            regle = VARIABLES[v][2]
            bornes, n, s, sens = decouper(x[ok], y_app[ok], regle)
            noms_classes = etiquettes(bornes, v in ENTIERS)
        CLASSES[v] = bornes
        avec_manquants = (~ok).any()
        n_tout = np.r_[n, (~ok).sum()] if avec_manquants else n
        s_tout = np.r_[s, y_app[~ok].sum()] if avec_manquants else s
        noms_tout = noms_classes + (["manquant"] if avec_manquants else [])
        woe, iv = woe_iv(n_tout, s_tout)
        IV[v] = iv
        for k in range(len(n_tout)):
            lignes_c.append({"variable": NOMS[v], "classe": noms_tout[k], "lignes": int(n_tout[k]),
                             "part_lignes": n_tout[k] / n_tout.sum(), "taux_Y": s_tout[k] / n_tout[k],
                             "woe": woe[k]})
        sens_obs = np.sign(np.diff(s / n))
        resume_c.append({"variable": NOMS[v], "hypothese": HYP_DE.get(v, "—"), "regle": regle,
                         "sens": "croissant" if sens > 0 else "décroissant", "nb_classes": len(n),
                         "monotone": "oui" if (np.all(sens_obs >= 0) or np.all(sens_obs <= 0)) else "non",
                         "plus_petite_classe": n.min() / n.sum(), "part_manquants": (~ok).mean(),
                         "v_cramer_classes": v_cramer_classes(n, s), "iv": iv, "force_iv": force_iv(iv)})
    t_c = pd.DataFrame(lignes_c).set_index("variable")
    t_c_resume = pd.DataFrame(resume_c).set_index("variable").sort_values("iv", ascending=False)
    print(f"\n{code}.c Classes, WoE et IV, {titre} (apprentissage ; continues : règle de B1.d, ≥ {pct(PART_MIN, 0)} "
          f"des lignes, écart ≥ {fr(ECART_MIN * 100, 1)} point entre voisines, {MAX_CLASSES} classes au plus ; "
          "indicateurs : 0 et 1) :")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(t_c.round(4).to_string())
        print("\n     Résumé par variable (trié par IV) :")
        print(t_c_resume.round(4).to_string())
    enregistrer_csv(t_c.round(6), f"{code}c_classes_woe.csv")
    enregistrer_csv(t_c_resume.round(6), f"{code}c_resume_iv.csv")
    # Figure : taux de Y par classe, une case par variable (comme B1.d). Pointillé : taux moyen de
    # l'apprentissage ; carré orange : les manquants (jamais lus pour l'effet).
    nb_col = min(4, len(variables))
    nb_lig = -(-len(variables) // nb_col)
    fig, axes = plt.subplots(nb_lig, nb_col, figsize=(4 * nb_col, 3.6 * nb_lig), squeeze=False)
    for ax in axes.ravel()[len(variables):]:
        ax.set_visible(False)
    for ax, v in zip(axes.ravel(), variables):
        d = t_c.loc[[NOMS[v]]]
        rang_x = np.arange(len(d))
        vraies = (d["classe"] != "manquant").to_numpy()
        ax.plot(rang_x[vraies], d["taux_Y"].to_numpy()[vraies], color=BLEU, linewidth=2, marker="o", markersize=6)
        if (~vraies).any():
            ax.plot(rang_x[~vraies], d["taux_Y"].to_numpy()[~vraies], "s", color=ORANGE, markersize=6)
        ax.axhline(y_app.mean(), color=ENCRE_2, linestyle="--", linewidth=1)
        ax.set_xticks(rang_x)
        ax.set_xticklabels(d["classe"], rotation=45, ha="right", fontsize=7)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(bottom=0)
        ax.set_title(f"{NOMS[v]}\n({HYP_DE.get(v, '—')} ; IV {fr(IV[v], 3)})", loc="left", fontsize=9, color=ENCRE)
    fig.suptitle(f"Taux de Y par classe, {titre} (apprentissage)", x=0.01, ha="left", fontsize=12, color=ENCRE)
    fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte){SOURCES_FIG.get(code, '')} ; "
             f"{nombre(len(LIGNES_APP))} lignes d'apprentissage. Pointillé : taux moyen de Y ; carré orange : "
             "manquants.", fontsize=8, color=ENCRE_2)
    fig.tight_layout()
    fig.savefig(SORTIES / f"{code}c_figure_classes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    -> sorties/bloc3/{code}a_univarie.csv, {code}b_lien_avec_Y.csv, {code}c_classes_woe.csv, "
          f"{code}c_resume_iv.csv, {code}c_figure_classes.png")


SOURCES_FIG = {"C2": ", FHFA (prix des logements par État), BLS (chômage par État), PMMS"}


# ---------------------------------------------------------------------------
# C1. Les variables d'origination
# ---------------------------------------------------------------------------
# Connues à l'octroi : FICO, LTV, DTI, assurance prêt, et les indicateurs 0/1 de 0.c.
preparer(VARIABLES_C1, "C1", "variables d'origination")


arreter_apres("C1")


# ---------------------------------------------------------------------------
# C2. Les variables mensuelles : la dernière valeur PUBLIÉE à la date d
# ---------------------------------------------------------------------------
# Elles changent chaque mois. Règle unique (en tête du script) : à la date d, on prend la dernière valeur
# dont la date de publication est au plus d (DECALAGE_HPI, DECALAGE_CHOMAGE, 0.d). Un mois absent de la
# source (chômage d'octobre 2025) n'est jamais publié : la règle garde la valeur d'avant, sans exception.
#   C2.a les deux séries externes, mises au format « dernière valeur publiée à chaque mois » ;
#   C2.b les cinq variables, ligne par ligne :
#        LTV courant (H8.a)     = 100 × solde restant / valeur du logement aujourd'hui, avec
#                                 valeur aujourd'hui = valeur à l'origine × prix de l'État publié à d /
#                                 prix de l'État publié au mois d'origine, et
#                                 valeur à l'origine = montant à l'origine / (LTV à l'origine / 100) ;
#                                 plafonné à LTV_MAX, comme les LTV d'origine (01). Le prix « à l'origine »
#                                 suit la MÊME règle de publication : c'est le prix que la banque
#                                 connaissait le mois de l'octroi, et le rapport vaut 1 ce mois-là ;
#        chômage (H8.b)         = taux de chômage de l'État du logement publié à d ;
#        solde restant          = solde_theorique (01) : le capital restant dû après la mensualité de d ;
#        durée restante         = mois_restants (01) : les mensualités restantes après d ;
#        gain en dollars        = écart (points de %) × solde restant / 100 : ce que l'emprunteur gagne
#                                 (ou perd, si l'écart est négatif) PAR AN s'il refinance au PMMS ;
#   C2.c à C2.e les étapes de C1 (univarié, lien avec Y, classes et WoE / IV).
# Un prêt dont l'État n'a pas de série (Porto Rico, territoires : pas de prix FHFA) a un LTV courant
# manquant : règle des manquants (classe 0 + variable « _manquant »).
FIPS_ETATS = {"01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE",
              "11": "DC", "12": "FL", "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN", "19": "IA",
              "20": "KS", "21": "KY", "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN",
              "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH", "34": "NJ", "35": "NM",
              "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
              "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA",
              "54": "WV", "55": "WI", "56": "WY", "72": "PR"}   # codes FIPS des États (BLS) -> abréviation postale
mois_origine_pret = np.asarray(mois_origination(prets["first_payment_date_"]), dtype=np.int64)
DEBUT_SERIES = int(min(mois_origine_pret.min(), mois.min()))      # premier mois dont on a besoin
# Dernier mois dont on a besoin : la dernière date d, OU le dernier mois d'origination s'il est plus tard
# (des prêts commencés après la dernière date d sont dans la table des prêts, sans aucune ligne : leur prix
# à l'origine est calculé mais ne sert jamais).
FIN_SERIES = int(max(mois_origine_pret.max(), mois.max()))


def serie_publiee(etat, publie, valeur):
    """Met une série par État au format « dernière valeur publiée à chaque mois ».
    etat, publie (numéro du mois où la valeur devient connue), valeur : une entrée par valeur publiée.
    Renvoie (liste des États, tableau [État, mois − DEBUT_SERIES]). Une valeur publiée avant DEBUT_SERIES
    compte au premier mois ; si deux valeurs sont publiées le même mois, la plus récente l'emporte (les
    entrées sont rangées par date de publication)."""
    t = pd.DataFrame({"etat": etat, "publie": publie, "valeur": valeur}).dropna()
    t = t.sort_values(["etat", "publie"], kind="stable")
    etats = sorted(t["etat"].unique())
    serie = np.full((len(etats), FIN_SERIES - DEBUT_SERIES + 1), np.nan)
    for i, e in enumerate(etats):
        d = t[t["etat"] == e].assign(place=lambda x: np.clip(x["publie"].to_numpy(dtype=np.int64) - DEBUT_SERIES, 0, None))
        d = d[d["place"] < serie.shape[1]]             # publiée après la dernière date d : jamais utilisée
        d = d.drop_duplicates("place", keep="last")    # même mois de publication : la plus récente gagne
        serie[i, d["place"].to_numpy()] = d["valeur"].to_numpy(dtype=float)
    serie = pd.DataFrame(serie.T).ffill().to_numpy().T                    # « dernière valeur publiée »
    return etats, serie


def a_la_date(serie, etats, etat_pret, pos_l, numero_l):
    """Valeur de la série pour l'État de chaque prêt, au mois numero_l (pos_l : le prêt de chaque entrée).
    NaN si l'État n'a pas de série ou si rien n'était encore publié."""
    code = pd.Index(etats).get_indexer(etat_pret)[pos_l]              # −1 : État sans série
    sortie = np.full(len(pos_l), np.nan)
    ok = code >= 0
    sortie[ok] = serie[code[ok], np.asarray(numero_l)[ok] - DEBUT_SERIES]
    return sortie


# --- C2.a  Les deux séries externes ----------------------------------------------------------------
# Prix FHFA : indice trimestriel par État (fichier sans en-tête : État, année, trimestre, indice). Le
# trimestre t de l'année a finit au mois 3t ; il est publié DECALAGE_HPI mois plus tard.
hpi = pd.read_csv(EXTERNES / "hpi_at_state.csv", header=None, names=["etat", "annee", "trimestre", "indice"])
hpi_publie = np.asarray(vers_numero(hpi["annee"] * 100 + 3 * hpi["trimestre"]), dtype=np.int64) + DECALAGE_HPI
ETATS_HPI, HPI = serie_publiee(hpi["etat"].to_numpy(), hpi_publie, hpi["indice"].to_numpy(dtype=float))
# Chômage BLS : séries mensuelles par État, corrigées des variations saisonnières (fichier « S »). On garde
# le taux de chômage (series_id finissant par SERIE_CHOMAGE) et les mois M01 à M12 (M13 = moyenne de
# l'année). Une valeur « - » est un mois non publié : elle est retirée, la règle de publication fait le reste.
bls = pd.read_csv(EXTERNES / "la.data.3.AllStatesS.txt", sep="\t", dtype=str)
bls.columns = bls.columns.str.strip()
bls = bls.apply(lambda c: c.str.strip())
bls = bls[bls["series_id"].str.endswith(SERIE_CHOMAGE) & bls["period"].str.fullmatch(r"M(0[1-9]|1[0-2])")]
bls_valeur = pd.to_numeric(bls["value"], errors="coerce")
bls_etat = bls["series_id"].str[5:7].map(FIPS_ETATS)
assert bls_etat.notna().all(), "un code d'État du BLS n'est pas dans FIPS_ETATS"
bls_mois = np.asarray(vers_numero(bls["year"].astype(int) * 100 + bls["period"].str[1:].astype(int)), dtype=np.int64)
ETATS_BLS, CHOMAGE = serie_publiee(bls_etat.to_numpy(), bls_mois + DECALAGE_CHOMAGE, bls_valeur.to_numpy())
c2a = pd.DataFrame([
    {"serie": "prix des logements (FHFA, trimestriel)", "etats": len(ETATS_HPI),
     "decalage_publication_mois": DECALAGE_HPI,
     "derniere_periode_mesuree": f"{int(hpi['annee'].max())} T{int(hpi.loc[hpi['annee'] == hpi['annee'].max(), 'trimestre'].max())}",
     "valeurs_non_publiees": 0},
    {"serie": "chômage (BLS, mensuel, CVS)", "etats": len(ETATS_BLS), "decalage_publication_mois": DECALAGE_CHOMAGE,
     "derniere_periode_mesuree": str(int(vers_aaaamm(bls_mois.max()))),
     "valeurs_non_publiees": int(bls_valeur.isna().sum())}]).set_index("serie")
etat_pret = prets["property_state_"].astype(str).to_numpy()
sans_hpi = sorted(set(etat_pret) - set(ETATS_HPI))
sans_bls = sorted(set(etat_pret) - set(ETATS_BLS))
print(f"\nC2.a Séries externes, au format « dernière valeur publiée à la date d » (mois {vers_aaaamm(DEBUT_SERIES)} "
      f"à {vers_aaaamm(FIN_SERIES)}) :")
print(c2a.to_string())
print(f"     États des prêts sans prix FHFA : {', '.join(sans_hpi) if sans_hpi else 'aucun'} ; "
      f"sans chômage BLS : {', '.join(sans_bls) if sans_bls else 'aucun'}")
enregistrer_csv(c2a, "C2a_series_externes.csv")

# --- C2.b  Les cinq variables, ligne par ligne -------------------------------------------------------
lignes_m = pd.read_parquet(FICHIERS / "lignes_completes.parquet", columns=["solde_theorique", "mois_restants"])
solde = lignes_m["solde_theorique"].to_numpy(dtype=float)
restants = lignes_m["mois_restants"].to_numpy(dtype=float)
del lignes_m
tous_prets = np.arange(len(prets))
prix_origine = a_la_date(HPI, ETATS_HPI, etat_pret, tous_prets, mois_origine_pret)   # par prêt
valeur_origine = prets["original_upb_"].to_numpy(dtype=float) / (profil["ltv"].to_numpy() / 100)
prix_d = a_la_date(HPI, ETATS_HPI, etat_pret, pos, mois)                              # par ligne
ltv_courant = np.minimum(100 * solde / (valeur_origine[pos] * prix_d / prix_origine[pos]), LTV_MAX)
mensuel["ltv_courant"] = ltv_courant.astype(np.float32)
mensuel["chomage"] = a_la_date(CHOMAGE, ETATS_BLS, etat_pret, pos, mois).astype(np.float32)
mensuel["solde_restant"] = solde.astype(np.float32)
mensuel["duree_restante"] = restants.astype(np.float32)
mensuel["gain_dollars"] = (table["ecart"].to_numpy(dtype=float) * solde / 100).astype(np.float32)
del ltv_courant, prix_d, solde, restants
MENSUELLES = list(mensuel.columns)
NOMS.update({v: VARIABLES[v][0] for v in MENSUELLES})
HYP_DE.update({v: VARIABLES[v][1] for v in MENSUELLES})
SOURCE.update({v: v for v in MENSUELLES})          # chacune vient de son propre calcul
MANQUANTS = [v for v in VARIABLES_C1 + MENSUELLES
             if (profil[v].isna().any() if v in profil.columns else mensuel[v].isna().any())]
print("     Variables avec des manquants dans la base (variable « _manquant » dans les modèles) : "
      + (", ".join(NOMS[v] for v in MANQUANTS) if MANQUANTS else "aucune"))

# --- C2.c à C2.e  Les étapes de C1 ---------------------------------------------------------------
preparer(MENSUELLES, "C2", "variables mensuelles")


arreter_apres("C2")


# ---------------------------------------------------------------------------
# C3. Les variables liées entre elles
# ---------------------------------------------------------------------------
# Deux variables qui disent presque la même chose rendent la régression instable : elle ne sait pas à
# laquelle attribuer l'effet. Deux mesures, sur les lignes tirées de B1.b, avec les seuils de cadre.py
# (les mêmes qu'aux blocs 1 et 2) :
#   C3.a Spearman entre les valeurs, pour TOUTES les variables : origination, mensuelles et celles du
#        bloc 2 (ancienneté, écart, écart à l'origine, occasions passées) ; trop liées si
#        |Spearman| > SEUIL_SPEARMAN ;
#   C3.b V de Cramér entre les CLASSES de C1 et C2 (les manquants forment une classe) : le Khi-2 ramené
#        entre 0 et 1 ; trop liées si V > SEUIL_CRAMER_PAIRE ;
#   C3.c les paires trop liées et la décision écrite en tête du script, pour le modèle profil (C5) :
#        - une variable du modèle de base ou un contrôle (FIXES) n'est jamais retirée : l'autre l'est ;
#        - deux variables d'hypothèse : on garde celle dont l'IV est le plus haut ;
#        - deux variables FIXES : aucune n'est retirée (elles sont dans tous les modèles) ; on l'écrit.
#        Une variable retirée du modèle profil reste jugée (C9, C10) : son jugement, lui, compare
#        « base + la variable » à la base, et la paire trop liée est écrite à côté de son verdict.
# Deux variables tirées de la même colonne ne sont pas comparées (0.c) : leur lien vient de leur définition.
VARIABLES_BLOC2 = ["anciennete", "ecart", "ecart_origine", "occasions"]
FIXES = set(BASE_MODELE + CONTROLES_BLOC3 + ["occasions"])   # occasions : vérifiée au bloc 2 (B1.c)
VARIABLES_C3 = VARIABLES_C1 + MENSUELLES


def meme_source(a, b):
    return SOURCE.get(a) is not None and SOURCE.get(a) == SOURCE.get(b)


# --- C3.a  Spearman -------------------------------------------------------------------------------
valeurs_t = pd.DataFrame({NOMS[v]: valeurs(v, tirage) for v in VARIABLES_C3})
for v in VARIABLES_BLOC2:
    valeurs_t[NOMS[v]] = table[v].to_numpy()[tirage]
spearman = valeurs_t.corr(method="spearman")
del valeurs_t
print("\nC3.a Corrélations de Spearman (lignes tirées de B1.b) :")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(spearman.round(2).to_string())
enregistrer_csv(spearman.round(4), "C3a_spearman.csv")


# --- C3.b  V de Cramér entre les classes -----------------------------------------------------------
def classes_texte(v, lignes):
    """Classe de chaque ligne en texte (« manquant » pour une valeur manquante), pour le V de Cramér.
    Même convention de bornes qu'en_classes (fermées à droite)."""
    x = valeurs(v, lignes)
    code = np.searchsorted(CLASSES[v], np.nan_to_num(x), side="left")
    return pd.Series(np.where(np.isnan(x), "manquant", code.astype(str)))


classes_t = {v: classes_texte(v, tirage) for v in VARIABLES_C3}
cramer = pd.DataFrame(np.eye(len(VARIABLES_C3)), index=[NOMS[v] for v in VARIABLES_C3],
                      columns=[NOMS[v] for v in VARIABLES_C3])
for i, a in enumerate(VARIABLES_C3):
    for b in VARIABLES_C3[i + 1:]:
        val = np.nan if meme_source(a, b) else v_de_cramer(classes_t[a], classes_t[b])
        cramer.loc[NOMS[a], NOMS[b]] = cramer.loc[NOMS[b], NOMS[a]] = val
del classes_t
print("\nC3.b V de Cramér entre les classes (lignes tirées ; vide : même colonne d'origine) :")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(cramer.round(2).to_string())
enregistrer_csv(cramer.round(4), "C3b_cramer.csv")

# --- C3.c  Les paires trop liées, et la décision -----------------------------------------------------
TOUTES_C3 = VARIABLES_C3 + VARIABLES_BLOC2
paires = []
for i, a in enumerate(TOUTES_C3):
    for b in TOUTES_C3[i + 1:]:
        if meme_source(a, b):
            continue
        rho = spearman.loc[NOMS[a], NOMS[b]]
        v_c = cramer.loc[NOMS[a], NOMS[b]] if a in VARIABLES_C3 and b in VARIABLES_C3 else np.nan
        if not (abs(rho) > SEUIL_SPEARMAN or v_c > SEUIL_CRAMER_PAIRE):
            continue
        if a in FIXES and b in FIXES:
            retire, raison = None, "deux variables du modèle de base ou contrôles : toutes deux gardées"
        elif a in FIXES or b in FIXES:
            retire = b if a in FIXES else a
            raison = f"{NOMS[a if a in FIXES else b]} est dans le modèle de base ou un contrôle"
        else:
            retire = b if IV[a] >= IV[b] else a
            raison = "l'IV le plus haut est gardé"
        paires.append({"variable_1": NOMS[a], "variable_2": NOMS[b], "spearman": rho, "v_cramer": v_c,
                       "iv_1": IV.get(a, np.nan), "iv_2": IV.get(b, np.nan),
                       "retiree_du_modele_profil": NOMS[retire] if retire else "aucune", "raison": raison,
                       "_retire": retire, "_paire": (a, b)})
c3c = pd.DataFrame(paires, columns=["variable_1", "variable_2", "spearman", "v_cramer", "iv_1", "iv_2",
                                    "retiree_du_modele_profil", "raison", "_retire", "_paire"])
# RETIREES_PROFIL : les variables que le modèle profil (C5) laisse de côté ; chacune reste jugée.
# PAIRES_TROP_LIEES : toutes les paires, écrites à côté du verdict d'une hypothèse dont le modèle les contient.
RETIREES_PROFIL = sorted({r for r in c3c["_retire"] if isinstance(r, str)})   # « aucune » devient NaN dans pandas
PAIRES_TROP_LIEES = list(c3c["_paire"])
c3c = c3c.drop(columns=["_retire", "_paire"])
print(f"\nC3.c Paires trop liées (|Spearman| > {fr(SEUIL_SPEARMAN, 2)} ou V de Cramér > "
      f"{fr(SEUIL_CRAMER_PAIRE, 2)}) et décision pour le modèle profil :")
with pd.option_context("display.width", 250, "display.max_colwidth", 70):
    print(c3c.round(3).to_string(index=False) if len(c3c) else "     aucune")
print("     Retirées du modèle profil (toujours jugées une à une) : "
      + (", ".join(NOMS[v] for v in RETIREES_PROFIL) if RETIREES_PROFIL else "aucune"))
enregistrer_csv(c3c.round(4), "C3c_paires_trop_liees.csv")

# Figure : la matrice des V de Cramér (0 = aucun lien, 1 = la même information).
fig, ax = plt.subplots(figsize=(11, 9.5))
carte = LinearSegmentedColormap.from_list("seq", [GRILLE, ORANGE])        # palette commune, un seul sens
im = ax.imshow(cramer.to_numpy(dtype=float), cmap=carte, vmin=0, vmax=1)
ax.set_xticks(range(len(cramer)))
ax.set_xticklabels(cramer.columns, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(cramer)))
ax.set_yticklabels(cramer.index, fontsize=8)
for i in range(len(cramer)):
    for j in range(len(cramer)):
        val = cramer.iloc[i, j]
        if np.isfinite(val):
            ax.text(j, i, fr(val, 2), ha="center", va="center", fontsize=7, color=ENCRE)
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("V de Cramér entre les variables du profil (classes de C1 et C2)", loc="left", fontsize=11,
             color=ENCRE)
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte), FHFA, BLS ; {nombre(TAILLE_TIRAGE_TESTS)} lignes "
         "d'apprentissage tirées au hasard. Case vide : deux variables de la même colonne.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "C3b_figure_cramer.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc3/C3a_spearman.csv, C3b_cramer.csv, C3c_paires_trop_liees.csv, C3b_figure_cramer.png")



# ===========================================================================
# PARTIE B — CONSTRUIRE LES MODÈLES, SUR L'APPRENTISSAGE SEUL (C4 à C7)
# ===========================================================================


arreter_apres("C3")


# ---------------------------------------------------------------------------
# C4. Les classes de chaque ligne, et le modèle de base du bloc 3
# ---------------------------------------------------------------------------
# La régression est celle du bloc 2, au calcul près (classe Regressions de regles.py : mêmes combinaisons,
# même méthode de Newton, mêmes erreurs groupées par prêt, même règle de jugement).
#   C4.a les classes de chaque ligne (CODES) : bornes de C1, C2 et, pour les variables du bloc 2, la règle
#        du bloc 2 (REGLES_CLASSES, regles.py) sur les mêmes lignes d'apprentissage, donc les mêmes classes ;
#        les manquants dans la classe 0 + une variable « _manquant » (règle en tête du script) ;
#        les interactions : 1 quand les deux effets valent 1 (un manquant compte pour 0, sa variable
#        « _manquant » est dans le modèle) ;
#   C4.b le modèle de base du bloc 3 (BASE_BLOC3) : ses coefficients, et ses mesures à côté de la
#        référence du bloc 2 (BASE_MODELE, sans les contrôles du bloc 3).
# Classes du bloc 2 : decouper avec la règle du bloc 2, comme en B1.d.
for v in VARIABLES_BLOC2:
    x = table[v].to_numpy()[app]
    ok = ~np.isnan(x)
    CLASSES[v] = decouper(x[ok], y_app[ok], REGLES_CLASSES[v])[0]
ENTIERS.update({"anciennete", "occasions"})                   # comme au bloc 2
# La variable « _manquant » de chaque variable qui a des manquants. Un indicateur « haut » tiré d'une
# variable continue (FICO ≥ 740…) prend celle de sa variable : c'est le même manquant.
PARENT = {"fico_haut": "fico", "ltv_haut": "ltv", "dti_haut": "dti"}
MANQUANT_DE = {v: f"{PARENT.get(v, v)}_manquant" for v in MANQUANTS + [w for w, p in PARENT.items() if p in MANQUANTS]}
for v, m in MANQUANT_DE.items():
    NOMS.setdefault(m, f"{NOMS[PARENT.get(v, v)]} manquant")


def valeurs_toutes(v):
    """La variable v sur toutes les lignes (table du bloc 2, profil recopié, ou variable mensuelle)."""
    if v in table.columns:
        return table[v].to_numpy(dtype=float)
    return valeurs(v, np.arange(len(Y)))


CODES, NB_CLASSES = {}, {}
for v in VARIABLES_BLOC2 + VARIABLES_C3:
    x = valeurs_toutes(v)
    manque = np.isnan(x)
    CODES[v] = en_classes(np.where(manque, -np.inf, x), CLASSES[v])     # manquant -> classe 0
    NB_CLASSES[v] = len(CLASSES[v]) + 1
    if v in MANQUANT_DE and MANQUANT_DE[v] not in CODES:
        CODES[MANQUANT_DE[v]] = manque.astype(np.int8)
        NB_CLASSES[MANQUANT_DE[v]] = 2
for v in ("occasion", "jeune"):                                         # effets seuls des interactions
    CODES[v] = table[v].to_numpy().astype(np.int8)
    NB_CLASSES[v] = 2
NOMS.update({"occasion": f"Occasion (écart > {fr(SEUIL_OCCASION, 1)} point)",
             "jeune": f"Prêt jeune ({ANCIENNETE_JEUNE} mois ou moins)"})
# DTI manquant : un contrôle du modèle de base, toujours présent (dti_manquant de 01, égal au manquant du
# DTI, vérifié en 0.g), même si une autre base n'avait aucun DTI manquant.
if "dti_manquant" not in CODES:
    CODES["dti_manquant"] = prets["dti_manquant"].to_numpy()[pos].astype(np.int8)
    NB_CLASSES["dti_manquant"] = 2
    NOMS.setdefault("dti_manquant", "DTI manquant")
for nom, (a, b) in {**INTERACTIONS, **INTERACTION_SENSIBILITE}.items():
    # Chaque effet vaut 1 dans sa DERNIÈRE classe : la classe 1 d'un indicateur ; pour les occasions
    # passées (H24, un nombre de mois en classes), la classe la plus haute. C'est la même lecture que
    # l'effet d'une variable (dernière classe contre la première).
    ca = CODES[a] == NB_CLASSES[a] - 1
    cb = CODES[b] == NB_CLASSES[b] - 1
    CODES[nom] = (ca & cb).astype(np.int8)
    NB_CLASSES[nom] = 2
    NOMS[nom] = f"{NOMS[a]} × {NOMS[b]}"
VALEURS = {}                                       # pas de variable continue (en ligne droite) au bloc 3
print(f"\nC4.a Classes de chaque ligne : {len(CODES)} variables (dont {len(set(MANQUANT_DE.values()))} "
      f"« _manquant » et {len(INTERACTIONS) + len(INTERACTION_SENSIBILITE)} interactions)")
for v in VARIABLES_BLOC2:
    print(f"     {NOMS[v]} : {NB_CLASSES[v]} classes, bornes {', '.join(fr(b, 2) for b in CLASSES[v])}")


def avec_manquants(variables):
    """Les variables d'un modèle, plus la variable « _manquant » de celles qui ont des manquants
    (règle des manquants), sans doublon. Une « _manquant » déjà dans le modèle de base (dti_manquant) n'est
    pas ajoutée : sinon la comparaison « sans » l'enlèverait du modèle de base."""
    tout = list(variables)
    for v in variables:
        for composant in INTERACTIONS.get(v, (v,)):
            m = MANQUANT_DE.get(composant)
            if m and m not in tout and (m not in BASE_BLOC3 or variables is BASE_BLOC3):
                tout.append(m)
    return tout


# --- C4.b  Le modèle de base du bloc 3 ---------------------------------------------------------------
R = Regressions(Y, pos, echantillon, annee_ligne, CODES, NB_CLASSES, VALEURS, SENS_ATTENDU, NOMS,
                APP_TEXTE, HT_TEXTE)
modele_base, NOTES_BASE = R.fixer_base(avec_manquants(BASE_BLOC3))
NOM_BASE = "régression de base du bloc 3 (" + " + ".join(NOMS[v] for v in R.base) + ")"
modele_ref_bloc2 = R.ajuster(BASE_MODELE)                         # la référence du bloc 2, mêmes lignes
notes_ref_bloc2 = {k: R.notes_modele(modele_ref_bloc2, k, y) for k, y in ((1, R.y_test), (3, R.y_ht))}
lignes_4b = []
for j, (v, k) in enumerate(modele_base["colonnes"]):
    b = modele_base["beta"][j]
    et = float(np.sqrt(modele_base["var_groupee"][j, j])) if np.isfinite(b) else np.nan
    lignes_4b.append({"variable": NOMS.get(v, v), "classe": k, "coefficient": b, "ecart_type_groupe": et,
                      "odds_ratio": np.exp(b), "or_bas_95": np.exp(b - Z_5_POUR_CENT * et),
                      "or_haut_95": np.exp(b + Z_5_POUR_CENT * et)})
c4b = pd.DataFrame(lignes_4b)
# Les contrôles, lus avec la lecture du contrôle 1 et leur sens écrit d'avance (SENS_CONTROLES) : pour
# information, aucun verdict n'en dépend.
lecture_controles = {NOMS[v]: effet_variable(modele_base, v, SENS_CONTROLES[v])["lecture"] for v in SENS_CONTROLES}
c4b_perf = pd.DataFrame([{"modele": nom, "echantillon": nom_ech, **notes[k]}
                         for nom, notes in (("référence du bloc 2 (" + " + ".join(NOMS[v] for v in BASE_MODELE) + ")",
                                             notes_ref_bloc2), (NOM_BASE, NOTES_BASE))
                         for k, nom_ech in ((1, "test"), (3, "hors temps"))]).set_index(["echantillon", "modele"])
print(f"\nC4.b {NOM_BASE}, coefficients (apprentissage, erreurs groupées par prêt) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(c4b.round(4).to_string(index=False))
print("     Contrôles, lus pour information (sens écrit d'avance) : "
      + " ; ".join(f"{n} {l}" for n, l in lecture_controles.items()))
print("\n     Mesures, à côté de la référence du bloc 2 :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(c4b_perf.round(4).to_string())
enregistrer_csv(c4b.round(6), "C4b_modele_de_base.csv")
enregistrer_csv(c4b_perf.round(6), "C4b_mesures_base_et_reference.csv")
print("    -> sorties/bloc3/C4b_modele_de_base.csv, C4b_mesures_base_et_reference.csv")

# --- C4.c  Les autres modèles de départ : le benchmark et le challenger du bloc 2 --------------------
# Le bloc 3 se compare aux modèles du bloc 2, refaits ici avec les MÊMES règles (C13) :
#   benchmark (ancienneté) : le taux de Y de l'apprentissage par mois d'ancienneté (table_benchmark,
#     regles.py, la règle de B3). Affiché, jamais candidat (en-tête) ;
#   challenger du bloc 2 : le LightGBM sans tendance de B5.d (ancienneté, écart, occasions passées, écart à
#     l'origine, dans l'ordre du bloc 2 ; contrainte sur l'écart seulement ; paramètres de regles.py),
#     appris sur tout l'apprentissage. Ses réglages sont ceux que le bloc 2 a choisis par validation
#     croisée (B5.a), relus dans sa sortie : la validation croisée du bloc 2 utilisait aussi la tendance,
#     que le bloc 3 n'a pas ; la refaire ici donnerait un autre modèle que le challenger du bloc 2.
#     Le 03 doit donc avoir été lancé avant le 04.
TRANCHE_PREVISION = 2_000_000          # lignes prévues d'un coup (mémoire) ; ne change pas les prévisions
PREVISIONS = {}                                    # prévisions de chaque modèle, toutes les lignes


def prevoir_par_morceaux(modele_lgb, matrice_de):
    """Prévision d'un LightGBM pour l'apprentissage, le test et le hors temps, TRANCHE_PREVISION lignes à la
    fois (mémoire) ; float32 comme toutes les prévisions. L'année mise de côté n'est pas prévue (NaN)."""
    prevu = np.full(len(Y), np.nan, dtype=np.float32)
    for k in (0, 1, 3):
        idx = np.flatnonzero(echantillon == k)
        for debut in range(0, len(idx), TRANCHE_PREVISION):
            morceau = idx[debut:debut + TRANCHE_PREVISION]
            prevu[morceau] = modele_lgb.predict(matrice_de(morceau))
    return prevu


anc_entier = anciennete.astype(np.int64)
AGE_MAX, _, taux_par_age = table_benchmark(anc_entier[app], y_app)
NOM_BENCHMARK = "benchmark (ancienneté)"
PREVISIONS[NOM_BENCHMARK] = taux_par_age[np.minimum(anc_entier, AGE_MAX)].astype(np.float32)

NOM_CHALLENGER = "challenger du bloc 2 (LightGBM sans tendance)"
VARIABLES_CHALLENGER = ["anciennete", "ecart", "occasions", "ecart_origine"]   # VARIABLES_ML_SANS du bloc 2
FICHIER_REGLAGES_B2 = FICHIERS / "bloc2" / "B5a_reglages_validation_croisee.csv"
assert FICHIER_REGLAGES_B2.exists(), "lancer 03_bloc2_taux.py avant ce script (réglages du challenger, B5.a)"
reglages_b2 = pd.read_csv(FICHIER_REGLAGES_B2, sep=";", decimal=",", encoding="utf-8-sig", index_col=0)
meilleur_b2 = reglages_b2.loc[reglages_b2["rang_moyen"].idxmin()]   # la règle de regler_lgb (B5.a)
REGLAGE_B2 = {"num_leaves": int(meilleur_b2["num_leaves"]), "min_data_in_leaf": int(meilleur_b2["min_data_in_leaf"])}
NB_ARBRES_B2 = int(meilleur_b2["arbres_moyen"])

# Le modèle retenu par le bloc 2 (B14), relu dans sa sortie et AFFICHÉ. Le bloc 3 part de la référence et du
# challenger du bloc 2 (en-tête : on garde les deux, le choix final se fait en C13, sur les coupures). Si
# B14 a retenu un autre modèle que ces deux-là, on le dit ici, au lieu de le découvrir plus tard.
FICHIER_CHOIX_B2 = FICHIERS / "bloc2" / "B14c_modele_final.csv"
assert FICHIER_CHOIX_B2.exists(), "lancer 03_bloc2_taux.py avant ce script (modèle retenu, B14.c)"
choix_b2 = pd.read_csv(FICHIER_CHOIX_B2, sep=";", decimal=",", encoding="utf-8-sig", index_col=0).iloc[0]
variables_choix_b2 = {s.strip() for s in str(choix_b2["variables"]).split(",")}
if choix_b2["type"] == "régression sur classes" and variables_choix_b2 == {NOMS[v] for v in BASE_MODELE}:
    LECTURE_CHOIX_B2 = "c'est la référence du bloc 3"
elif choix_b2["modele_retenu"] == "LightGBM sans tendance":
    LECTURE_CHOIX_B2 = "c'est le challenger du bloc 3"
else:
    LECTURE_CHOIX_B2 = ("ATTENTION : ce n'est ni la référence ni le challenger du bloc 3 ; le bloc 3 ne se compare "
                        "pas au modèle retenu par le bloc 2")
print(f"\nC4.c Modèle retenu par le bloc 2 (B14) : {choix_b2['modele_retenu']} ({choix_b2['type']} ; "
      f"{choix_b2['variables']}) : {LECTURE_CHOIX_B2}")


def matrice_challenger(lignes):
    """Les variables du challenger pour des lignes, en float32, dans l'ordre du bloc 2."""
    return np.column_stack([table[v].to_numpy()[lignes] for v in VARIABLES_CHALLENGER]).astype(np.float32)


PARAMS_CHALLENGER = {**PARAMS_FIXES, **REGLAGE_B2,
                     "monotone_constraints": [SENS_ECART if v == "ecart" else 0 for v in VARIABLES_CHALLENGER]}
modele_challenger = lgb.train(
    PARAMS_CHALLENGER,
    lgb.Dataset(matrice_challenger(app), label=y_app, free_raw_data=True), num_boost_round=NB_ARBRES_B2)
PREVISIONS[NOM_CHALLENGER] = prevoir_par_morceaux(modele_challenger, matrice_challenger)
c4c = pd.DataFrame([{"modele": nom, "echantillon": nom_ech, **mesures(PREVISIONS[nom][MASQUES[nom_ech]],
                                                                      Y[MASQUES[nom_ech]])}
                    for nom in (NOM_BENCHMARK, NOM_CHALLENGER) for nom_ech in ("test", "hors temps")]
                   ).set_index(["echantillon", "modele"])
print(f"\nC4.c Benchmark (âges regroupés à partir de {AGE_MAX} mois) et challenger du bloc 2 (réglages de B5.a : "
      f"{REGLAGE_B2['num_leaves']} feuilles, {REGLAGE_B2['min_data_in_leaf']} lignes min. par feuille, "
      f"{NB_ARBRES_B2} arbres) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(c4c.round(4).to_string())
enregistrer_csv(c4c.round(6), "C4c_benchmark_et_challenger.csv")
print("    -> sorties/bloc3/C4c_benchmark_et_challenger.csv")


arreter_apres("C4")


# ---------------------------------------------------------------------------
# C5. La régression profil : le modèle de base + toutes les variables de profil (effets seuls)
# ---------------------------------------------------------------------------
# Liste fixée à l'avance, sans sélection pas à pas (une sélection choisirait avec les résultats) :
#   les variables d'origination en classes (FICO, LTV, DTI, assurance) et les indicateurs de 0.c, plus
#   les deux variables mensuelles d'hypothèse (LTV courant, chômage) ;
#   SAUF les variables retirées par la règle des variables trop liées (RETIREES_PROFIL, C3) ;
#   les indicateurs « haut » (FICO ≥ 740…) n'y sont pas : le FICO, le LTV et le DTI y sont déjà, en
#   classes, avec plus de détail ; ils servent aux interactions (C6, C10) ;
#   plus les variables « _manquant » (règle des manquants).
#
# ESTIMÉE SUR TOUT L'APPRENTISSAGE, comme tous les modèles qui prévoient.
# Le calcul : la régression est d'habitude estimée sur les COMBINAISONS de classes (combinaisons,
#   regles.py) : les lignes qui ont exactement les mêmes classes sont regroupées. Avec les 3 variables du
#   bloc 2, quelques centaines de combinaisons : immédiat. Avec la vingtaine de variables du modèle
#   profil, presque chaque ligne a sa propre combinaison : la matrice aurait des millions de lignes et
#   plus de 10 Go. Au-delà de LIMITE_COMBINAISONS, regles.py ne construit donc pas cette matrice : il
#   calcule à partir des tableaux croisés des classes, paire de variables par paire, sur les combinaisons
#   pondérées par leurs effectifs. C'est le même modèle, la même méthode de Newton, les mêmes erreurs
#   groupées par prêt : les mêmes coefficients, aux arrondis près. Seul le temps de calcul change
#   (plusieurs minutes par modèle).
TOUTES = np.ones(len(Y), dtype=bool)
PROFIL_C5 = [v for v in list(CONTINUES) + [w for w in INDICATEURS_PROFIL if w not in PARENT] + ["ltv_courant", "chomage"]
             if v not in RETIREES_PROFIL]
VARIABLES_C5 = avec_manquants(R.base + [v for v in PROFIL_C5 if v not in R.base])
NOM_C5 = "régression profil (bloc 3, effets seuls)"

modele_c5 = R.ajuster(VARIABLES_C5)


arreter_apres("C5")


# ---------------------------------------------------------------------------
# C6. La régression profil avec interactions
# ---------------------------------------------------------------------------
# C5 + chaque interaction de 0.c, avec ses DEUX effets seuls (règle H18 : une interaction n'est jamais
# seule dans un modèle). Les effets seuls déjà dans C5 ne sont pas ajoutés deux fois. Une interaction dont
# un effet est retiré par C3 garde cet effet ici : sans lui, l'interaction lirait aussi l'effet seul.
# C6 contient donc les occasions passées (effet seul de H24, occasions × FICO haut), que C5 et C7 n'ont
# pas : c'est voulu, une interaction n'entre jamais sans ses deux effets seuls.
VARIABLES_C6 = list(VARIABLES_C5)
for nom, (a, b) in INTERACTIONS.items():
    for w in (a, b, nom):
        if w not in VARIABLES_C6:
            VARIABLES_C6.append(w)
VARIABLES_C6 = avec_manquants(VARIABLES_C6)
NOM_C6 = "régression profil (bloc 3, avec interactions)"
modele_c6 = R.ajuster(VARIABLES_C6)

# --- Les deux modèles, à côté du modèle de base et de la référence du bloc 2 --------------------------
PREVISIONS["référence du bloc 2"] = R.prevoir(modele_ref_bloc2, TOUTES)
PREVISIONS[NOM_BASE] = R.prevoir(modele_base, TOUTES)
PREVISIONS[NOM_C5] = R.prevoir(modele_c5, TOUTES)
PREVISIONS[NOM_C6] = R.prevoir(modele_c6, TOUTES)


def coefficients(modele):
    """Les coefficients d'une régression : rapport des cotes et intervalle à 95 % (erreurs groupées)."""
    lignes_c = []
    for j, (v, k) in enumerate(modele["colonnes"]):
        b = modele["beta"][j]
        et = float(np.sqrt(modele["var_groupee"][j, j])) if np.isfinite(b) else np.nan
        lignes_c.append({"variable": NOMS.get(v, v), "classe": k, "coefficient": b, "ecart_type_groupe": et,
                         "odds_ratio": np.exp(b), "or_bas_95": np.exp(b - Z_5_POUR_CENT * et),
                         "or_haut_95": np.exp(b + Z_5_POUR_CENT * et)})
    return pd.DataFrame(lignes_c)


c56_perf = pd.DataFrame([{"modele": nom, "echantillon": nom_ech, "variables": nb,
                          **mesures(PREVISIONS[nom][MASQUES[nom_ech]], Y[MASQUES[nom_ech]])}
                         for nom, nb in (("référence du bloc 2", len(BASE_MODELE)), (NOM_BASE, len(R.base)),
                                         (NOM_C5, len(VARIABLES_C5)), (NOM_C6, len(VARIABLES_C6)))
                         for nom_ech in ("test", "hors temps")]).set_index(["echantillon", "modele"])
print(f"\nC5. {NOM_C5} : " + ", ".join(NOMS[v] for v in VARIABLES_C5))
print("     Retirées par la règle des variables trop liées (C3) : "
      + (", ".join(NOMS[v] for v in RETIREES_PROFIL) if RETIREES_PROFIL else "aucune"))
print(f"C6. {NOM_C6} : C5 + " + ", ".join(NOMS[v] for v in VARIABLES_C6 if v not in VARIABLES_C5))
print("\nC5-C6 Mesures des régressions du bloc 3, à côté du modèle de base et de la référence du bloc 2 :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(c56_perf.round(4).to_string())
enregistrer_csv(coefficients(modele_c5).round(6), "C5_regression_profil.csv")
enregistrer_csv(coefficients(modele_c6).round(6), "C6_regression_profil_interactions.csv")
enregistrer_csv(c56_perf.round(6), "C5_C6_mesures.csv")
print("    -> sorties/bloc3/C5_regression_profil.csv, C6_regression_profil_interactions.csv, C5_C6_mesures.csv")


arreter_apres("C6")


# ---------------------------------------------------------------------------
# C7. LightGBM profil : le machine learning, avec les variables du profil
# ---------------------------------------------------------------------------
# Le LightGBM du bloc 2 (B5), avec les variables de la régression profil (C5) : mêmes paramètres, même
# grille de réglages, même validation croisée, même lecture SHAP (regles.py, section 15). Ce qui change :
#   - LES VARIABLES : celles de C5, en VALEURS EXACTES (pas en classes). Les variables « _manquant » ne
#     sont pas données : LightGBM range lui-même les valeurs manquantes à part (c'est la même idée que la
#     classe à part de la règle des manquants). DTI manquant reste : c'est un contrôle. Pas de tendance
#     (comme le challenger du bloc 2, LightGBM sans tendance, B5.d) ; pas d'occasions passées non plus
#     (elles ne sont pas dans le modèle de base du bloc 3 ; leur rôle avec le FICO, H24, est jugé en C10).
#     Pas d'interactions écrites : LightGBM les trouve seul, c'est la raison d'être du modèle ;
#   - UNE SEULE CONTRAINTE, sur l'écart (SENS_ECART, la règle du bloc 2). Les sens du profil sont
#     justement ce que le bloc teste : les imposer, ce serait supposer le résultat ;
#   - RIEN D'AUTRE : comme au bloc 2, la validation croisée se fait sur PART_PRETS_CV des prêts
#     d'apprentissage (NB_PARTS_CV parts tirées par prêt), et le modèle final apprend sur TOUT
#     l'apprentissage, comme C5 et C6.
#     Pour la mémoire, les lignes de l'apprentissage sont données à LightGBM par morceaux
#     (TRANCHE_PREVISION lignes à la fois, LignesC7) : il ne garde que ses propres classes de valeurs, pas
#     la grande matrice. Le modèle appris est le même.
#   C7.a les réglages ; C7.b le modèle et ses mesures, à côté de toutes les régressions ;
#   C7.c SHAP : importance et sens de chaque variable, comparés au sens attendu (description, pas verdict) ;
#   C7.d les interactions vues par SHAP (H4, H9, H12.b, H13.b, H20.b) ; H24 n'y est pas : le modèle n'a
#        pas les occasions passées ;
#   Figure C7 : l'effet de chaque variable continue selon sa valeur (courbes SHAP).
# Comme au bloc 2, rien ici n'est un verdict : les verdicts sont en C9 et C10, avec la règle de jugement.
NOM_C7 = "LightGBM profil (bloc 3, sans tendance ni occasions)"
_SEULS_MANQUANTS = set(MANQUANT_DE.values()) - set(CONTROLES_BLOC3)
VARIABLES_C7 = [v for v in VARIABLES_C5 if v not in _SEULS_MANQUANTS]
MONOTONES_C7 = {"ecart": SENS_ECART}
CONTRAINTES_C7 = [MONOTONES_C7.get(v, 0) for v in VARIABLES_C7]
# Générateur PROPRE à C7, de graine dérivée de GRAINE (même règle qu'en B5) : les autres tirages ne bougent pas.
rng_c7 = np.random.default_rng([GRAINE, 7])


def valeur_lgb(v, lignes):
    """La valeur exacte de la variable v sur des lignes (masque ou numéros) : variable du bloc 2 (table),
    du profil ou mensuelle (valeurs, partie A), ou indicateur sans valeur continue (DTI manquant)."""
    if v in table.columns:
        return table[v].to_numpy()[lignes]
    if v in profil.columns or v in mensuel.columns:
        return valeurs(v, lignes)
    return CODES[v][lignes]


def matrice_c7(lignes):
    """Les variables de C7 pour des lignes, en float32 (moins de mémoire), dans l'ordre de VARIABLES_C7."""
    return np.column_stack([valeur_lgb(v, lignes) for v in VARIABLES_C7]).astype(np.float32)


class LignesC7(lgb.Sequence):
    """Des lignes données à LightGBM par morceaux, sans construire toute la matrice (mémoire)."""

    def __init__(self, lignes):
        self.lignes = lignes
        self.batch_size = TRANCHE_PREVISION

    def __getitem__(self, i):
        choisies = self.lignes[i]
        # LightGBM n'accepte que des nombres en double précision (float64) quand il lit par morceaux :
        # la matrice est en float32 (mémoire), on la convertit morceau par morceau seulement.
        if np.ndim(choisies) == 0:                     # une seule ligne
            return matrice_c7(np.array([choisies]))[0].astype(np.float64)
        return matrice_c7(choisies).astype(np.float64)

    def __len__(self):
        return len(self.lignes)


# --- C7.a  Les réglages, par validation croisée (la règle du bloc 2, B5.a) -----------------------------
# Comme en B5.a : PART_PRETS_CV des prêts d'apprentissage, tirés au hasard ; NB_PARTS_CV parts par prêt.
prets_cv = rng_c7.random(R.nb_prets_app) < PART_PRETS_CV
part_pret = rng_c7.integers(0, NB_PARTS_CV, R.nb_prets_app)    # part de chaque prêt
dans_cv = prets_cv[R.pret_app]                                  # lignes d'apprentissage retenues
X_cv = matrice_c7(LIGNES_APP[dans_cv])
y_cv = y_app[dans_cv]
print(f"\nC7.a Réglages par validation croisée ({NB_PARTS_CV} parts par prêt ; {nombre(int(prets_cv.sum()))} prêts, "
      f"{nombre(len(y_cv))} lignes ; {len(VARIABLES_C7)} variables) :")
c7a, REGLAGE_C7, NB_ARBRES_C7 = regler_lgb(X_cv, y_cv, part_pret[R.pret_app][dans_cv], CONTRAINTES_C7)
del X_cv, y_cv
print(f"     Réglage retenu (meilleur rang moyen sur AUC, Brier et log-loss) : {REGLAGE_C7['num_leaves']} feuilles, "
      f"{REGLAGE_C7['min_data_in_leaf']} lignes min. par feuille, {NB_ARBRES_C7} arbres")
enregistrer_csv(c7a.round(6), "C7a_reglages_validation_croisee.csv")

# --- C7.b  Le modèle et ses mesures ------------------------------------------------------------------
modele_c7 = lgb.train({**PARAMS_FIXES, **REGLAGE_C7, "monotone_constraints": CONTRAINTES_C7},
                      lgb.Dataset(LignesC7(LIGNES_APP), label=y_app, free_raw_data=True),
                      num_boost_round=NB_ARBRES_C7)
PREVISIONS[NOM_C7] = prevoir_par_morceaux(modele_c7, matrice_c7)
c7b = pd.DataFrame([{"modele": nom, "echantillon": nom_ech, **mesures(PREVISIONS[nom][MASQUES[nom_ech]],
                                                                      Y[MASQUES[nom_ech]])}
                    for nom in PREVISIONS for nom_ech in ("test", "hors temps")]).set_index(["echantillon", "modele"])
print(f"\nC7.b {NOM_C7} : mesures, à côté des régressions :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(c7b.round(4).to_string())
enregistrer_csv(c7b.round(6), "C7b_performances.csv")

# --- C7.c  SHAP : importance et sens de chaque variable -------------------------------------------------
# La lecture du bloc 2 (B5.c) : importance = moyenne de |SHAP| ; sens = SHAP moyen des lignes dont la
# valeur est au moins le 9e décile, moins celui des lignes au plus le 1er décile. Pour un indicateur 0/1,
# les déciles ne séparent rien (presque toutes les lignes valent 0) : on compare directement 1 et 0. Les
# lignes dont la valeur manque ne comptent pas dans le sens (elles comptent dans l'importance).
# Calcul sur TAILLE_SHAP lignes tirées au hasard dans le test (comme au bloc 2).
tirage_shap = np.sort(rng_c7.choice(np.flatnonzero(MASQUES["test"]), TAILLE_SHAP, replace=False))
X_shap = matrice_c7(tirage_shap)
shap_c7 = modele_c7.predict(X_shap, pred_contrib=True)[:, :len(VARIABLES_C7)]   # dernière colonne = base
# Les indicateurs 0/1 : ceux du profil, et ceux qui n'ont pas de valeur continue (DTI manquant).
AVEC_VALEUR = set(table.columns) | set(CONTINUES) | set(mensuel.columns)
INDICATEURS_C7 = {v for v in VARIABLES_C7 if v in INDICATEURS_PROFIL or v not in AVEC_VALEUR}
lignes_7c = []
for j, v in enumerate(VARIABLES_C7):
    x, s = X_shap[:, j], shap_c7[:, j]
    ok = ~np.isnan(x)
    if v in INDICATEURS_C7:
        bas_l, haut_l = ok & (x == 0), ok & (x == 1)
    else:
        bas, haut = np.quantile(x[ok], [0.10, 0.90])
        bas_l, haut_l = ok & (x <= bas), ok & (x >= haut)
    sens = s[haut_l].mean() - s[bas_l].mean()
    attendu = SENS_ATTENDU.get(v, MONOTONES_C7.get(v, SENS_CONTROLES.get(v)))
    lignes_7c.append({"variable": NOMS[v], "hypothese": HYP_DE.get(v, "base / contrôle"),
                      "importance_moyenne_abs_shap": np.abs(s).mean(),
                      "shap_bas": s[bas_l].mean(), "shap_haut": s[haut_l].mean(),
                      "sens_observe": "+" if sens > 0 else "−",
                      "sens_attendu": "—" if attendu is None else ("+" if attendu > 0 else "−"),
                      "conforme": None if attendu is None else bool(np.sign(sens) == attendu)})
c7c = pd.DataFrame(lignes_7c).set_index("variable").sort_values("importance_moyenne_abs_shap", ascending=False)
c7c["part_importance"] = c7c["importance_moyenne_abs_shap"] / c7c["importance_moyenne_abs_shap"].sum()
print(f"\nC7.c Ce que le modèle a appris (SHAP, {nombre(TAILLE_SHAP)} lignes du test ; en log-cote ; « bas » / "
      "« haut » : 1er / 9e décile, ou 0 / 1 pour un indicateur ; sens attendu « — » : sans sens écrit) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(c7c.round(4).to_string())
enregistrer_csv(c7c.round(6), "C7c_shap_importance_sens.csv")

# Courbes SHAP des variables continues (les indicateurs n'ont que deux points : C7.c suffit).
CONTINUES_C7 = [v for v in VARIABLES_C7 if v not in INDICATEURS_C7]
nb_col = min(4, len(CONTINUES_C7))
nb_lig = -(-len(CONTINUES_C7) // nb_col)
fig, axes = plt.subplots(nb_lig, nb_col, figsize=(4 * nb_col, 3.6 * nb_lig), squeeze=False, sharey=True)
for ax in axes.ravel()[len(CONTINUES_C7):]:
    ax.set_visible(False)
courbes_7 = []
for ax, v in zip(axes.ravel(), CONTINUES_C7):
    j = VARIABLES_C7.index(v)
    ok = ~np.isnan(X_shap[:, j])
    g = courbe_shap(X_shap[ok, j], shap_c7[ok, j])
    courbes_7.append(g.assign(variable=NOMS[v]))
    ax.axhline(0, color=ENCRE_2, linewidth=1, linestyle=":")
    ax.plot(g["x"], g["shap"], "o-", color=BLEU, markersize=3, linewidth=1.8)
    ax.set_title(f"{NOMS[v]}\n({HYP_DE.get(v, 'base / contrôle')})", loc="left", fontsize=9, color=ENCRE)
for ax in axes[:, 0]:
    ax.set_ylabel("Effet sur le score (SHAP, log-cote)")
fig.suptitle("LightGBM profil : effet de chaque variable selon sa valeur", x=0.01, ha="left", fontsize=12,
             color=ENCRE)
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte), PMMS, FHFA, BLS ; {nombre(TAILLE_SHAP)} lignes du "
         f"test. Point : SHAP moyen d'une tranche d'environ {pct(1 / NB_TRANCHES_SHAP)} des lignes. Au-dessus de 0 : "
         "pousse au remboursement.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "C7_figure_shap.png", dpi=150, bbox_inches="tight")
plt.close(fig)
enregistrer_csv(pd.concat(courbes_7).round(6), "C7c_courbes_shap.csv")

# --- C7.d  Les interactions vues par SHAP -------------------------------------------------------------
# Une interaction a × b (0.c) se lit ainsi : l'effet de b vu par le modèle (SHAP de la variable qui
# porte b, 1 contre 0) est-il plus fort quand a vaut 1 que quand a vaut 0 ? b est porté par :
#   occasion -> l'écart (l'occasion est « écart > SEUIL_OCCASION ») ; jeune -> l'ancienneté.
# « en plus » = (effet de b quand a = 1) − (effet de b quand a = 0), en log-cote, comparé au sens
# attendu de l'interaction. C'est une DESCRIPTION, plus grossière qu'un vrai calcul d'interaction SHAP
# (que LightGBM ne fait pas) : le SHAP de l'écart contient aussi une part de ses interactions avec les
# autres variables. Elle dit si LightGBM voit la même chose que la régression (C10), pas plus.
# H24 n'est pas lue : les occasions passées ne sont pas dans le modèle (sans occasions, comme au bloc 2).
PORTEUR = {"occasion": "ecart", "jeune": "anciennete"}
a_la_ligne = {"occasion": CODES["occasion"][tirage_shap], "jeune": CODES["jeune"][tirage_shap]}
lignes_7d = []
for nom, (a, b) in INTERACTIONS.items():
    code_h = next((h for h, w, _ in HYPOTHESES if w == nom), "")
    if b not in PORTEUR or PORTEUR[b] not in VARIABLES_C7:
        lignes_7d.append({"hypothese": code_h, "interaction": NOMS[nom], "lue": "non",
                          "raison": f"{NOMS[a]} n'est pas dans le modèle (sans occasions)"})
        continue
    s_b = shap_c7[:, VARIABLES_C7.index(PORTEUR[b])]
    va = profil[a].to_numpy()[pos[tirage_shap]] if a in profil.columns else CODES[a][tirage_shap].astype(float)
    vb = a_la_ligne[b]
    effet = {}
    for valeur_a in (0, 1):
        dans = va == valeur_a
        effet[valeur_a] = s_b[dans & (vb == 1)].mean() - s_b[dans & (vb == 0)].mean()
    en_plus = effet[1] - effet[0]
    attendu = SENS_ATTENDU.get(nom)
    lignes_7d.append({"hypothese": code_h, "interaction": NOMS[nom], "lue": "oui",
                      "porteur_de_b": NOMS[PORTEUR[b]],
                      "effet_b_si_a_vaut_0": effet[0], "effet_b_si_a_vaut_1": effet[1], "en_plus": en_plus,
                      "lignes_a_1_b_1": int(((va == 1) & (vb == 1)).sum()),
                      "sens_attendu": "—" if attendu is None else ("+" if attendu > 0 else "−"),
                      "conforme": None if attendu is None else bool(np.sign(en_plus) == attendu)})
c7d = pd.DataFrame(lignes_7d).set_index("hypothese")
print("\nC7.d Les interactions vues par SHAP (mêmes lignes ; « en plus » : de combien l'effet de b change quand a "
      "vaut 1 ; une description, pas un verdict) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
    print(c7d.round(4).to_string())
enregistrer_csv(c7d.round(6), "C7d_interactions_shap.csv")
del X_shap
print("    -> sorties/bloc3/C7a_reglages_validation_croisee.csv, C7b_performances.csv, C7c_shap_importance_sens.csv, "
      "C7c_courbes_shap.csv, C7_figure_shap.png, C7d_interactions_shap.csv")


# ===========================================================================
# PARTIE C — REFAIRE LES MODÈLES AUX DATES DE COUPURE (C8)
# ===========================================================================


arreter_apres("C7")


# ---------------------------------------------------------------------------
# C8. Les modèles refaits à chaque date de coupure (les coupures du bloc 2, B6)
# ---------------------------------------------------------------------------
# Les MÊMES coupures qu'au bloc 2, par les mêmes fonctions (regles.py, section 17) : pour chaque année de
# test, une coupure T (décembre deux ans avant) ; apprentissage = lignes des prêts d'apprentissage jusqu'à
# T, « cumulée » (depuis le début) ou « glissante » (FENETRE_GLISSANTE derniers mois) ; 12 mois d'écart ;
# test = lignes des prêts du test datées de l'année de test.
# À chaque coupure, comme en B6 :
#   - les classes des variables continues sont refaites sur l'apprentissage de la coupure (decouper, la
#     règle de C1, C2 et C4) : un modèle de 2011 ne peut pas connaître des bornes choisies avec des années
#     plus récentes. Les manquants vont dans la classe 0, avec leur variable « _manquant » (règle des
#     manquants). Les indicateurs 0/1 ne changent pas (deux modalités fixées, 0.c) ; les interactions sont
#     refaites à partir des classes de la coupure (1 quand les deux effets sont dans leur dernière classe,
#     C4.a) : celle des occasions passées (H24) change avec les bornes des occasions ;
#   - le benchmark est refait (table_benchmark) ; les régressions sont estimées par regression_coupure
#     (regles.py : la méthode de B6, sans erreurs groupées, on ne fait que prévoir) ;
#   - les LightGBM (C7, challenger) gardent leurs réglages (C7.a ; B5.a du bloc 2) : pas de validation
#     croisée à chaque coupure, comme en B6 ; ils apprennent sur TOUTES les lignes de la coupure.
# Les modèles, et la façon d'apprendre de chacun, écrits ici avant tout résultat :
#   cumulée ET glissante : le taux unique, le benchmark, la référence du bloc 2, le modèle de base du bloc 3
#     et les deux modèles de chaque hypothèse (sans / avec : exactement ceux que compare la règle de
#     jugement, C9 et C10). C'est ce qu'il faut pour C8.b à C8.d, comme B6.b à B6.d ;
#   cumulée seulement : la régression profil (C5), la régression profil avec interactions (C6), LightGBM
#     profil (C7) et le challenger. Ce sont les candidats du choix (C13), qui se fait en apprentissage
#     cumulé seulement (règle de B14) : la fenêtre glissante ne servirait à rien pour eux. C'est la règle
#     de B6 pour LightGBM, étendue aux grosses régressions (les plus longues à estimer).
# Le temps : les classes sont refaites pour une trentaine de variables, et une quarantaine de modèles sont
# estimés à chaque coupure, sur des millions de lignes ; comptez plusieurs heures pour les 26 coupures. Le
# temps de chaque coupure est affiché.
# Ce que C8 n'est PAS : un verdict. Les coupures disent sur combien d'années de test une hypothèse aide ;
# c'est affiché à côté des verdicts (C12), sans en changer aucun. C8 sert aussi au choix du modèle (C13),
# sur les seules années de test d'avant le hors temps.
#   C8.a les performances de chaque modèle, pour chaque coupure et chaque façon d'apprendre ;
#   C8.b pour chaque hypothèse et chaque coupure : prévision et calibration améliorées ? (mêmes fonctions
#        que le contrôle 2) ;
#   C8.c le résumé : sur combien de coupures chaque hypothèse aide-t-elle, avant et pendant le hors temps ;
#   C8.d l'évolution des erreurs : années où la longue histoire se trompe de niveau (rupture, règle de B6.d) ;
#   C8.e les candidats du choix (C13), année de test par année de test (cumulée) ;
#   Figure C8 : prévu / observé et AUC des candidats et du benchmark, par année de test.
ANNEES_TEST_8 = annees_test_coupures(ANNEE_DEBUT, ANNEE_FIN)      # les années de test de B6
AVANT_HT_8 = f"tests {ANNEES_TEST_8[0]}-{ANNEE_HT - 1}"
PENDANT_HT_8 = f"tests {HT_TEXTE}"
PREMIER_MOIS = int(mois.min())                     # premier mois des dates d, en numéro de mois
NOM_REF = "référence du bloc 2"


def base_interaction(ajout):
    """Le modèle de départ d'une interaction : le modèle de base + ses effets seuls (+ leurs « _manquant »)."""
    return avec_manquants(R.base + [w for w in ajout if w not in R.base])


def modeles_hypothese(v, ajout):
    """Les deux régressions que compare la règle de jugement pour une hypothèse : (avec, sans). Un effet :
    comme en C9 (modèle de base + la variable et ses ajouts) ; une interaction : comme en C10 (le modèle de
    départ des deux effets seuls, + l'interaction)."""
    if v in INTERACTIONS:
        base_h = base_interaction(ajout)
        return base_h + [v], base_h
    return R.modeles_compares(avec_manquants([v] + ajout))


def nom_regression_c8(vs):
    """Le nom d'une régression des coupures : les noms des modèles de départ, sinon « base + … »."""
    if set(vs) == set(R.base):
        return NOM_BASE
    if set(vs) == set(BASE_MODELE):
        return NOM_REF
    return "base + " + " + ".join(NOMS[w] for w in vs if w not in R.base)


# Les régressions refaites en cumulée ET glissante (sans doublon : beaucoup d'hypothèses partent du modèle
# de base), et la comparaison de chaque hypothèse (sans -> avec).
REGRESSIONS_8 = {NOM_REF: list(BASE_MODELE), NOM_BASE: list(R.base)}
COMPARAISONS_8 = []
for code_h, v, ajout in HYPOTHESES:
    avec, sans = modeles_hypothese(v, ajout)
    noms_8 = []
    for vs in (sans, avec):
        nom_mod = nom_regression_c8(vs)
        assert set(REGRESSIONS_8.get(nom_mod, vs)) == set(vs), f"deux modèles différents ont le nom {nom_mod}"
        REGRESSIONS_8.setdefault(nom_mod, list(vs))
        noms_8.append(nom_mod)
    COMPARAISONS_8.append((code_h, noms_8[0], noms_8[1]))
REGRESSIONS_8_CUMULEE = {NOM_C5: VARIABLES_C5, NOM_C6: VARIABLES_C6}       # cumulée seulement
# Les candidats du choix (C13), écrits en tête du script ; le benchmark est affiché, pas candidat.
CANDIDATS_13 = [NOM_REF, NOM_CHALLENGER, NOM_C5, NOM_C6, NOM_C7]

# Les variables à mettre en classes à chaque coupure, et la règle de découpage de chacune.
VARIABLES_8 = []
for vs in list(REGRESSIONS_8.values()) + list(REGRESSIONS_8_CUMULEE.values()):
    for w in vs:
        for u in list(INTERACTIONS.get(w, ())) + [w]:              # une interaction : ses effets d'abord
            if u not in VARIABLES_8:
                VARIABLES_8.append(u)
REGLE_8 = {w: REGLES_CLASSES[w] if w in VARIABLES_BLOC2 else VARIABLES[w][2]
           for w in VARIABLES_8 if w in CLASSES and w not in INDICATEURS_PROFIL}
assert all(w in CLASSES or w in INTERACTIONS or w in CODES for w in VARIABLES_8)


def valeur_c8(v, lignes):
    """La valeur d'une variable continue sur des lignes (numéros) : variable du bloc 2, du profil ou mensuelle."""
    if v in table.columns:
        return table[v].to_numpy()[lignes].astype(float)
    return valeurs(v, lignes)


def classes_coupure(idx_tr, idx_te, y_tr):
    """Les classes de chaque variable de VARIABLES_8 pour l'apprentissage et le test d'une coupure : bornes
    refaites sur l'apprentissage de la coupure (REGLE_8) ; indicateurs et « _manquant » inchangés ;
    interactions refaites. Renvoie (codes_tr, codes_te, nb)."""
    codes_tr, codes_te, nb = {}, {}, {}
    for v in VARIABLES_8:
        if v in INTERACTIONS:
            continue
        if v in REGLE_8:
            x_tr = valeur_c8(v, idx_tr)
            ok = ~np.isnan(x_tr)
            bornes = decouper(x_tr[ok], y_tr[ok], REGLE_8[v])[0]
            codes_tr[v] = en_classes(np.where(ok, x_tr, -np.inf), bornes)          # manquant -> classe 0
            x_te = valeur_c8(v, idx_te)
            codes_te[v] = en_classes(np.where(np.isnan(x_te), -np.inf, x_te), bornes)
            nb[v] = len(bornes) + 1
        else:                                      # indicateur 0/1, « _manquant », occasion, prêt jeune
            codes_tr[v], codes_te[v], nb[v] = CODES[v][idx_tr], CODES[v][idx_te], NB_CLASSES[v]
    for v in VARIABLES_8:
        if v in INTERACTIONS:
            a, b = INTERACTIONS[v]
            for codes in (codes_tr, codes_te):
                codes[v] = ((codes[a] == nb[a] - 1) & (codes[b] == nb[b] - 1)).astype(np.int8)
            nb[v] = 2
    return codes_tr, codes_te, nb


PARAMS_C7 = {**PARAMS_FIXES, **REGLAGE_C7, "monotone_constraints": CONTRAINTES_C7}


def prevoir_lignes(modele_lgb, matrice_de, lignes):
    """Prévision d'un LightGBM sur des lignes (numéros), TRANCHE_PREVISION lignes à la fois (mémoire)."""
    return np.concatenate([modele_lgb.predict(matrice_de(lignes[d:d + TRANCHE_PREVISION]))
                           for d in range(0, len(lignes), TRANCHE_PREVISION)]).astype(np.float32)


# --- C8.a  Les performances, coupure par coupure ---------------------------------------
pret_app_ligne = pret_apprentissage[pos]           # la ligne appartient-elle à un prêt d'apprentissage ?
lignes_8a = []
print(f"\nC8. Les coupures du bloc 2 ({len(ANNEES_TEST_8)} années de test × {len(SCHEMAS_COUPURE)} façons d'apprendre ; "
      f"{len(REGRESSIONS_8)} régressions dans les deux, {len(REGRESSIONS_8_CUMULEE)} régressions et 2 LightGBM en "
      f"cumulée ; {len(VARIABLES_8)} variables en classes) :")

# Reprise : les coupures prennent environ une heure. Si un lancement précédent a déjà écrit
# C8a_performances_par_coupure.csv, on le relit au lieu de tout refaire, mais seulement s'il correspond
# exactement à ce que ferait ce lancement : mêmes années de test, mêmes façons d'apprendre, mêmes modèles,
# et même nombre de lignes d'apprentissage et de test à chaque coupure (comptées ici, sans rien estimer).
# Le fichier est arrondi à 6 décimales : bien en dessous du seuil de la règle (GAIN_AUC_MIN = 0,001).
# Pour refaire C8 (après un changement de C1 à C8), il suffit d'effacer ce fichier.
FICHIER_8A = SORTIES / FICHIER_REPRISE_C8           # gardé par le nettoyage du début (partie 0)


def modeles_coupure(schema):
    """Les modèles estimés à une coupure (la même liste que la boucle ci-dessous)."""
    noms = {"taux unique", NOM_BENCHMARK} | set(REGRESSIONS_8)
    if schema == "cumulée":
        noms |= set(REGRESSIONS_8_CUMULEE) | {NOM_C7, NOM_CHALLENGER}
    return noms


def reprendre_c8():
    """Relit C8.a d'un lancement précédent s'il correspond à ce lancement ; sinon None (avec la raison)."""
    if not FICHIER_8A.exists():
        return None
    lu = pd.read_csv(FICHIER_8A, sep=";", decimal=",", encoding="utf-8-sig")
    for annee_test in ANNEES_TEST_8:
        for schema in SCHEMAS_COUPURE:
            _, _, dans_app, dans_test = lignes_coupure(annee_test, schema, pret_app_ligne, annee_ligne, mois,
                                                       PREMIER_MOIS)
            d = lu[(lu["annee_test"] == annee_test) & (lu["schema"] == schema)]
            if set(d["modele"]) != modeles_coupure(schema):
                print(f"     Reprise impossible : les modèles de {annee_test} ({schema}) ont changé. C8 est refait.")
                return None
            if ((d["lignes_apprentissage"] != int(dans_app.sum())).any()
                    or (d["lignes"] != int(dans_test.sum())).any()):
                print(f"     Reprise impossible : les lignes de {annee_test} ({schema}) ont changé. C8 est refait.")
                return None
    if len(lu) != sum(len(modeles_coupure(s)) for s in SCHEMAS_COUPURE) * len(ANNEES_TEST_8):
        print("     Reprise impossible : le fichier contient d'autres coupures. C8 est refait.")
        return None
    print(f"     Repris de {FICHIER_8A.name} (lancement précédent, vérifié : mêmes coupures, mêmes modèles, "
          "mêmes lignes). Pour refaire C8, effacer ce fichier.")
    return lu


c8a = reprendre_c8()
for annee_test in (ANNEES_TEST_8 if c8a is None else []):
    for schema in SCHEMAS_COUPURE:
        debut_calcul = time.time()
        T, debut_app, dans_app, dans_test = lignes_coupure(annee_test, schema, pret_app_ligne, annee_ligne,
                                                           mois, PREMIER_MOIS)
        idx_tr, idx_te = np.flatnonzero(dans_app), np.flatnonzero(dans_test)
        del dans_app, dans_test
        y_tr, y_te = Y[idx_tr].astype(float), Y[idx_te].astype(float)
        codes_tr, codes_te, nb = classes_coupure(idx_tr, idx_te, y_tr)
        prev = {"taux unique": np.full(len(y_te), y_tr.mean(), dtype=np.float32)}
        age_max, _, taux_age = table_benchmark(anc_entier[idx_tr], y_tr)          # même règle qu'en C4.c
        prev[NOM_BENCHMARK] = taux_age[np.minimum(anc_entier[idx_te], age_max)].astype(np.float32)
        a_estimer = {**REGRESSIONS_8, **(REGRESSIONS_8_CUMULEE if schema == "cumulée" else {})}
        for nom_mod, vs in a_estimer.items():
            prev[nom_mod] = regression_coupure(vs, codes_tr, codes_te, nb, y_tr)
        del codes_tr, codes_te
        if schema == "cumulée":                    # LightGBM : longue histoire seulement (règle de B6)
            m = lgb.train(PARAMS_C7, lgb.Dataset(LignesC7(idx_tr), label=y_tr, free_raw_data=True),
                          num_boost_round=NB_ARBRES_C7)
            prev[NOM_C7] = prevoir_lignes(m, matrice_c7, idx_te)
            m = lgb.train(PARAMS_CHALLENGER, lgb.Dataset(matrice_challenger(idx_tr), label=y_tr, free_raw_data=True),
                          num_boost_round=NB_ARBRES_B2)
            prev[NOM_CHALLENGER] = prevoir_lignes(m, matrice_challenger, idx_te)
            del m
        for nom_mod, p in prev.items():
            lignes_8a.append({"annee_test": annee_test, "coupure_T": int(vers_aaaamm(T)), "schema": schema,
                              "debut_apprentissage": int(vers_aaaamm(debut_app)),
                              "lignes_apprentissage": len(idx_tr), "modele": nom_mod, **mesures(p, y_te)})
        print(f"     test {annee_test}, {schema} (coupure {vers_aaaamm(T)}) : {nombre(len(idx_tr))} lignes "
              f"d'apprentissage, {nombre(len(idx_te))} de test ; {fr((time.time() - debut_calcul) / 60, 1)} min")
        del prev, idx_tr, idx_te, y_tr, y_te
if c8a is None:
    c8a = pd.DataFrame(lignes_8a)
print(f"\nC8.a AUC et prévu / observé du {NOM_BASE} et du benchmark, par année de test :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c8a[c8a["modele"].isin([NOM_BENCHMARK, NOM_BASE])]
          .pivot_table(index="annee_test", columns=["modele", "schema"], values=["auc", "prevu_sur_observe"])
          .round(3).to_string())
enregistrer_csv(c8a.set_index(["annee_test", "schema", "modele"]).round(6), "C8a_performances_par_coupure.csv")

# --- C8.b  Chaque hypothèse, coupure par coupure ----------------------------------------
# La comparaison du verdict (COMPARAISONS_8 = modeles_hypothese) et les fonctions du contrôle 2 (gains,
# prevision_et_calibration) : l'ajout « aide » une coupure s'il améliore la prévision ET la calibration.
lignes_8b = []
for (schema, annee_test), d in c8a.groupby(["schema", "annee_test"]):
    m = d.set_index("modele")
    for code_h, avant, apres in COMPARAISONS_8:
        g = gains(m.loc[avant], m.loc[apres])
        prevision_ok, calibration_ok = prevision_et_calibration(g)
        lignes_8b.append({"schema": schema, "annee_test": annee_test, "hypothese": code_h,
                          "comparaison": f"{avant} -> {apres}", **g,
                          "prevision_amelioree": prevision_ok, "calibration_amelioree": calibration_ok,
                          "aide": prevision_ok and calibration_ok})
c8b = pd.DataFrame(lignes_8b)
ORDRE_H_8 = [code_h for code_h, _, _ in COMPARAISONS_8]
SYMBOLE_8 = {(True, True): "✓", (True, False): "p", (False, True): "c", (False, False): "✗"}   # ceux de B6.b
c8b["lecture"] = [SYMBOLE_8[(p, c)] for p, c in zip(c8b["prevision_amelioree"], c8b["calibration_amelioree"])]
print("\nC8.b Hypothèse par hypothèse et coupure par coupure (✓ = prévision ET calibration améliorées ;"
      " p = prévision seule ; c = calibration seule ; ✗ = aucune) :")
with pd.option_context("display.width", 250):
    for schema in SCHEMAS_COUPURE:
        print(f"     Apprentissage {schema} :")
        print(c8b[c8b["schema"] == schema].pivot(index="hypothese", columns="annee_test", values="lecture")
              .reindex(ORDRE_H_8).to_string())
enregistrer_csv(c8b.set_index(["schema", "hypothese", "annee_test"]).round(6), "C8b_hypotheses_par_coupure.csv")

# --- C8.c  Le résumé : sur combien de coupures chaque hypothèse aide-t-elle ? -------------
c8b["periode"] = np.where(c8b["annee_test"] < ANNEE_HT, AVANT_HT_8, PENDANT_HT_8)
c8c = (c8b.groupby(["schema", "hypothese", "periode"])
       .agg(coupures=("aide", "size"), aide=("aide", "sum"),
            prevision_amelioree=("prevision_amelioree", "sum"),
            calibration_amelioree=("calibration_amelioree", "sum"),
            gain_auc_moyen=("gain_auc", "mean"), gain_brier_moyen=("gain_brier", "mean"),
            gain_log_loss_moyen=("gain_log_loss", "mean"), gain_calibration_moyen=("gain_calibration", "mean"))
       .reset_index())
c8c["aide_sur_coupures"] = c8c["aide"].astype(int).astype(str) + " / " + c8c["coupures"].astype(str)
print("\nC8.c Nombre de coupures où l'hypothèse aide (prévision ET calibration), avant et pendant le hors temps :")
with pd.option_context("display.width", 250):
    print(c8c.pivot_table(index="hypothese", columns=["schema", "periode"], values="aide_sur_coupures",
                          aggfunc="first").reindex(ORDRE_H_8).to_string())
enregistrer_csv(c8c.set_index(["schema", "hypothese", "periode"]).round(6), "C8c_resume_hypotheses.csv")

# --- C8.d  L'évolution des erreurs : où la longue histoire se trompe-t-elle ? -----------------
# La règle de B6.d, pour le benchmark et le modèle de base du bloc 3 : « rupture » quand la longue histoire
# prévoit un niveau hors de BORNES_NIVEAU ET que la fenêtre glissante fait mieux en prévision et en
# calibration (prevision_et_calibration). Une description, pas un verdict.
lignes_8d = []
for nom_mod in (NOM_BENCHMARK, NOM_BASE):
    d = c8a[c8a["modele"] == nom_mod].set_index(["annee_test", "schema"])
    for annee_test in ANNEES_TEST_8:
        cum, gl = d.loc[(annee_test, "cumulée")], d.loc[(annee_test, "glissante")]
        hors_bornes = not dans_bornes(cum["prevu_sur_observe"])
        glissante_meilleure = all(prevision_et_calibration(gains(cum, gl)))
        lignes_8d.append({"modele": nom_mod, "annee_test": annee_test,
                          "taux_Y_observe": cum["taux_Y_observe"],
                          "prevu_sur_observe_cumulee": cum["prevu_sur_observe"],
                          "prevu_sur_observe_glissante": gl["prevu_sur_observe"],
                          "brier_cumulee": cum["brier"], "brier_glissante": gl["brier"],
                          "calibration_cumulee": cum["erreur_calibration"],
                          "calibration_glissante": gl["erreur_calibration"],
                          "niveau_hors_bornes_cumulee": hors_bornes,
                          "glissante_meilleure": glissante_meilleure,
                          "rupture": hors_bornes and glissante_meilleure})
c8d = pd.DataFrame(lignes_8d).set_index(["modele", "annee_test"])
print(f"\nC8.d Évolution des erreurs (rupture = longue histoire hors de {TEXTE_NIVEAU} ET fenêtre glissante "
      "meilleure en prévision et en calibration) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c8d.round(4).to_string())
for nom_mod in (NOM_BENCHMARK, NOM_BASE):
    annees_r = [a for a in ANNEES_TEST_8 if c8d.loc[(nom_mod, a), "rupture"]]
    print(f"     {nom_mod} : rupture en {', '.join(map(str, annees_r)) if annees_r else 'aucune année'}")
enregistrer_csv(c8d.round(6), "C8d_evolution_erreurs.csv")

# --- C8.e  Les candidats du choix, année de test par année de test -----------------------------
# Apprentissage cumulé. Ce sont les mesures sur lesquelles C13 appliquera la règle de choix (B14) ; ici,
# on les montre seulement, sans classer.
MODELES_8E = CANDIDATS_13 + [NOM_BENCHMARK]
MESURES_8E = ["auc", "brier", "log_loss", "erreur_calibration", "prevu_sur_observe"]
c8e = (c8a[(c8a["schema"] == "cumulée") & c8a["modele"].isin(MODELES_8E)]
       .pivot_table(index="annee_test", columns="modele", values=MESURES_8E)
       .reindex(columns=MODELES_8E, level=1))
print("\nC8.e Les candidats du choix (C13) et le benchmark, année de test par année de test (longue histoire) :")
with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(c8e.round(4).to_string())
enregistrer_csv(c8e.round(6), "C8e_candidats_par_coupure.csv")

# Figure C8 : prévu / observé et AUC des candidats et du benchmark. Une couleur et un trait par modèle
# (palette commune, cadre.py) ; le benchmark en gris pointillé.
STYLES_8 = {NOM_REF: (BLEU, "-"), NOM_CHALLENGER: (ORANGE, "--"), NOM_C5: (VERT, "-"), NOM_C6: (JAUNE, "--"),
            NOM_C7: (BLEUS[4], ":"), NOM_BENCHMARK: (ENCRE_2, ":")}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for nom_mod in MODELES_8E:
    couleur, style = STYLES_8[nom_mod]
    d = c8e.xs(nom_mod, axis=1, level=1)
    axes[0].plot(d.index, d["prevu_sur_observe"], "o", color=couleur, linestyle=style, linewidth=1.8,
                 markersize=4, label=nom_mod)
    axes[1].plot(d.index, d["auc"], "o", color=couleur, linestyle=style, linewidth=1.8, markersize=4)
for ax in axes:
    ax.axvline(ANNEE_HT - 0.5, color=ENCRE_2, linewidth=1, linestyle="--")
    ax.set_xticks(ANNEES_TEST_8[::2])
axes[0].axhspan(*BORNES_NIVEAU, color=GRILLE, alpha=0.8, linewidth=0)
axes[0].axhline(1, color=ENCRE_2, linewidth=1, linestyle=":")
axes[0].set_title("Taux prévu / taux observé, par année de test", loc="left", fontsize=11, color=ENCRE)
axes[0].legend(frameon=False, fontsize=7, loc="best")
axes[1].set_title("AUC, par année de test", loc="left", fontsize=11, color=ENCRE)
fig.text(0.01, -0.03, "Source : Freddie Mac (extrait Deloitte). Apprentissage cumulé jusqu'à la coupure (décembre, "
         f"deux ans avant l'année de test). Bande grise : niveau jugé correct {TEXTE_NIVEAU}. Tirets verticaux : "
         "début du hors temps.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "C8_figure_candidats.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc3/C8a_performances_par_coupure.csv, C8b_hypotheses_par_coupure.csv, "
      "C8c_resume_hypotheses.csv, C8d_evolution_erreurs.csv, C8e_candidats_par_coupure.csv, C8_figure_candidats.png")


# ===========================================================================
# PARTIE D — JUGER LES HYPOTHÈSES (C9 à C12), avec LA RÈGLE DE JUGEMENT du bloc 2
# ===========================================================================


arreter_apres("C8")


# ---------------------------------------------------------------------------
# C9. Les effets : les variables ajoutées une à une au modèle de base
# ---------------------------------------------------------------------------
# Pour chaque hypothèse qui n'est pas une interaction, dans l'ordre de HYPOTHESES (0.c) : le modèle de
# base + la variable (+ les variables écrites pour cette hypothèse en 0.c, + les « _manquant »), comparé
# au modèle de base ; R.juger_variable, exactement la fonction du bloc 2.
#   C9.a H11, le sens appris : estimé UNE fois sur l'apprentissage (modèle de H11), écrit dans
#        SENS_ATTENDU et enregistré, AVANT le jugement. Le contrôle 1 devient « attendu si significatif » :
#        avec le sens de son propre coefficient, lecture_effet ne peut pas dire « contraire » ;
#   C9.b les verdicts ; à côté, les paires trop liées (C3) que contient le modèle jugé ;
#   C9.c les effets année par année (contrôle 3).
EFFETS_C9 = [(h, v, ajout) for h, v, ajout in HYPOTHESES if v not in INTERACTIONS]


def sens_appris(code_h, v, ajout):
    """Le sens d'une hypothèse à sens appris (H11, H24) : le signe du coefficient lu (contrôle 1) dans
    son modèle, estimé sur l'apprentissage. Écrit dans SENS_ATTENDU avant le jugement ; renvoie la ligne
    du tableau des sens appris."""
    variables_h, _ = R.modeles_compares(avec_manquants([v] + ajout))
    m = R.ajuster(variables_h)
    j = [i for i, (w, _) in enumerate(m["colonnes"]) if w == v][-1]
    coef = float(m["beta"][j])
    et = float(np.sqrt(m["var_groupee"][j, j]))
    SENS_ATTENDU[v] = 1 if coef >= 0 else -1
    return {"hypothese": code_h, "variable": NOMS[v], "coefficient_apprentissage": coef,
            "ecart_type_groupe": et, "z": coef / et, "sens_appris": "> 1" if coef >= 0 else "< 1",
            "significatif_5_pourcent": abs(coef / et) >= Z_5_POUR_CENT}


def paires_dans(variables):
    """Les paires trop liées (C3) dont les deux variables sont dans le modèle."""
    return "; ".join(f"{NOMS[a]} / {NOMS[b]}" for a, b in PAIRES_TROP_LIEES if a in variables and b in variables) or "aucune"


# --- C9.a  H11 : le sens appris ------------------------------------------------------------------------
SENS_APPRIS_LIGNES = [sens_appris(h, v, ajout) for h, v, ajout in EFFETS_C9 if v in SENS_APPRIS]
c9a = pd.DataFrame(SENS_APPRIS_LIGNES).set_index("hypothese")
print(f"\nC9.a Sens appris sur l'apprentissage ({APP_TEXTE}), écrits AVANT le jugement :")
print(c9a.round(4).to_string())
enregistrer_csv(c9a.round(6), "C9a_sens_appris.csv")

# --- C9.b  Les verdicts --------------------------------------------------------------------------------
JUGEMENTS_9, ANNEES_9 = {}, []
for code_h, v, ajout in EFFETS_C9:
    variables_ajout = avec_manquants([v] + ajout)
    ligne, annees = R.juger_variable(code_h, ENONCES[code_h], "C9", v, ajout=variables_ajout)
    avec, _ = R.modeles_compares(variables_ajout)
    ligne["paires_trop_liees_dans_le_modele"] = paires_dans(avec)
    ligne["note"] = ("sens appris sur l'apprentissage : ne peut pas être rejetée" if v in SENS_APPRIS else "")
    JUGEMENTS_9[code_h] = ligne
    ANNEES_9 += annees
c9b = pd.DataFrame(list(JUGEMENTS_9.values())).set_index("hypothese")
assert c9b["verdict"].isin(ORDRE_VERDICTS).all(), "verdict hors de la liste de la règle"
COLONNES_9 = ["variable", "compare_a", "odds_ratio", "or_bas_95", "or_haut_95", "sens_attendu",
              "effet_apprentissage", "annees_sens_attendu_hors_temps", "gain_auc_hors_temps",
              "gain_calibration_hors_temps", "verdict"]
print(f"\nC9.b Les effets, variable par variable (comparés au {NOM_BASE} ; rapport des cotes : 1 contre 0, ou "
      "dernière classe contre la première) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
    print(c9b[COLONNES_9].round(4).to_string())
    print()
    print(c9b[["verdict", "raison", "paires_trop_liees_dans_le_modele", "note"]].to_string())
enregistrer_csv(c9b.round(6), "C9b_verdicts_effets.csv")

# --- C9.c  Année par année ----------------------------------------------------------------------------
c9c = pd.DataFrame(ANNEES_9).set_index(["hypothese", "echantillon", "annee"])
enregistrer_csv(c9c.round(6), "C9c_effets_par_annee.csv")
print("    -> sorties/bloc3/C9a_sens_appris.csv, C9b_verdicts_effets.csv, C9c_effets_par_annee.csv")



arreter_apres("C9")


# ---------------------------------------------------------------------------
# C10. Les interactions : avec l'écart (H4, H12.b, H13.b, H20.b), avec l'âge du prêt (H9), avec le FICO (H24)
# ---------------------------------------------------------------------------
# La règle de H18 (bloc 2) : le modèle de départ = le modèle de base + les deux effets seuls (+ les
# variables écrites pour l'hypothèse en 0.c, comme le refinancement pour H9) ; le modèle jugé = le même +
# l'interaction. Seul le coefficient de l'interaction est jugé (option base= de juger_variable).
# Une interaction se lit « en plus » : le rapport des cotes de l'interaction dit de combien l'effet d'une
# occasion (ou d'un prêt jeune, ou des occasions passées) change quand l'autre effet vaut 1.
#   C10.a H24, le sens appris (même règle que H11, C9.a), écrit AVANT le jugement ;
#   C10.b les verdicts ; C10.c année par année.
INTERACTIONS_C10 = [(h, v, ajout) for h, v, ajout in HYPOTHESES if v in INTERACTIONS]


# base_interaction (C8) : le modèle de départ de chaque interaction, le même qu'aux coupures.


# --- C10.a  H24 : le sens appris ------------------------------------------------------------------------
c10a = pd.DataFrame([sens_appris(h, v, ajout) for h, v, ajout in INTERACTIONS_C10 if v in SENS_APPRIS])
c10a = c10a.set_index("hypothese") if len(c10a) else c10a
print(f"\nC10.a Sens appris sur l'apprentissage ({APP_TEXTE}), écrits AVANT le jugement :")
print(c10a.round(4).to_string() if len(c10a) else "     aucun")
enregistrer_csv(c10a.round(6), "C10a_sens_appris.csv")

# --- C10.b  Les verdicts ------------------------------------------------------------------------------
JUGEMENTS_10, ANNEES_10 = {}, []
for code_h, v, ajout in INTERACTIONS_C10:
    base_h = base_interaction(ajout)
    ligne, annees = R.juger_variable(code_h, ENONCES[code_h], "C10", v, ajout=[v], base=base_h)
    ligne["paires_trop_liees_dans_le_modele"] = paires_dans(base_h + [v])
    ligne["note"] = ("sens appris sur l'apprentissage : ne peut pas être rejetée" if v in SENS_APPRIS else "")
    JUGEMENTS_10[code_h] = ligne
    ANNEES_10 += annees
c10b = pd.DataFrame(list(JUGEMENTS_10.values())).set_index("hypothese")
assert c10b["verdict"].isin(ORDRE_VERDICTS).all(), "verdict hors de la liste de la règle"
print("\nC10.b Les interactions (comparées au modèle de base + leurs deux effets seuls ; rapport des cotes de "
      "l'interaction, « en plus ») :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
    print(c10b[COLONNES_9].round(4).to_string())
    print()
    print(c10b[["verdict", "raison", "paires_trop_liees_dans_le_modele", "note"]].to_string())
enregistrer_csv(c10b.round(6), "C10b_verdicts_interactions.csv")

# --- C10.c  Année par année ---------------------------------------------------------------------------
enregistrer_csv(pd.DataFrame(ANNEES_10).set_index(["hypothese", "echantillon", "annee"]).round(6),
                "C10c_interactions_par_annee.csv")
print("    -> sorties/bloc3/C10a_sens_appris.csv, C10b_verdicts_interactions.csv, C10c_interactions_par_annee.csv")


arreter_apres("C10")


# ---------------------------------------------------------------------------
# C11. Sensibilité de H12 aux prêts sans DTI (HARP)
# ---------------------------------------------------------------------------
# Les prêts HARP sont des refinancements de prêts dont le logement avait perdu de la valeur, sans nouveau
# dossier : leur DTI est manquant (01). S'ils rembourseraient moins pour une autre raison que « déjà
# refinancé », l'effet de H12.a pourrait venir d'eux seuls. On refait H12.a avec, en plus, refinancement ×
# DTI manquant : l'effet du refinancement est alors lu sur les prêts AVEC un DTI.
# Ce n'est PAS un verdict : il ne change pas celui de H12.a (C9). Il dit si ce verdict tient sans les
# prêts HARP (même sens, même lecture « attendu »).
code_s = "H12.a"
v_s = "refi"
ajout_s = [ajout for h, _, ajout in EFFETS_C9 if h == code_s][0]
ligne_s, _ = R.juger_variable(f"{code_s} (sensibilité : refinancement × DTI manquant)", ENONCES[code_s], "C11", v_s,
                              ajout=avec_manquants([v_s] + ajout_s + list(INTERACTION_SENSIBILITE)))
c11 = pd.DataFrame([dict(JUGEMENTS_9[code_s], role="verdict (C9)"), dict(ligne_s, role="sensibilité (C11)")])
c11 = c11.set_index("hypothese")
c11["meme_sens_et_meme_lecture"] = (c11["effet_apprentissage"] == JUGEMENTS_9[code_s]["effet_apprentissage"])
print("\nC11. H12.a sans l'effet des prêts HARP (refinancement × DTI manquant en plus ; pas un verdict) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
    print(c11[["role", "odds_ratio", "or_bas_95", "or_haut_95", "effet_apprentissage", "verdict",
               "meme_sens_et_meme_lecture"]].round(4).to_string())
enregistrer_csv(c11.round(6), "C11_sensibilite_H12_dti_manquant.csv")
print("    -> sorties/bloc3/C11_sensibilite_H12_dti_manquant.csv")


arreter_apres("C11")


# ---------------------------------------------------------------------------
# C12. Le récapitulatif : toutes les hypothèses, au même endroit
# ---------------------------------------------------------------------------
# La règle de B13 (bloc 2). Chaque hypothèse a été jugée une seule fois, dans sa partie (C9, C10), avec LA
# RÈGLE DE JUGEMENT. Ici, aucun calcul nouveau : on reprend les jugements tels quels. Deux sortes de lignes :
#   « verdict »     : LE verdict de chaque partie d'hypothèse (H4.a, H4.b…), dans l'ordre de HYPOTHESES ;
#   « sensibilité » : H12.a sans l'effet des prêts HARP (C11), juste après H12.a. Elle dit si le verdict
#                     tient sans eux ; elle ne le remplace pas.
# À côté, pour information, et sans changer aucun verdict :
#   les coupures (C8.c) : sur combien d'années de test l'ajout aide (prévision ET calibration), avant et
#     pendant le hors temps, pour les deux façons d'apprendre ;
#   SHAP (C7) : ce que voit LightGBM profil. Pour un effet, le sens SHAP de la variable (C7.c) ; pour une
#     interaction, l'« en plus » de C7.d. « conforme » : du sens attendu (pour H11, le sens appris en C9.a,
#     écrit après C7 : la comparaison est refaite ici avec ce sens). « non lue » : la variable n'est pas
#     dans LightGBM profil (retirée par C3, ou occasions passées pour H24).
aide_8 = c8c.set_index(["schema", "hypothese", "periode"])["aide_sur_coupures"]
COLONNES_8 = [(schema, periode) for schema in SCHEMAS_COUPURE for periode in (AVANT_HT_8, PENDANT_HT_8)]
JUGEMENTS = {**JUGEMENTS_9, **JUGEMENTS_10}


def lecture_shap(code_h, v):
    """Ce que voit LightGBM profil pour une hypothèse : (sens ou « en plus », conforme au sens attendu ?)."""
    if v in INTERACTIONS:
        if code_h not in c7d.index or c7d.loc[code_h, "lue"] != "oui":
            return "non lue", "—"
        en_plus = float(c7d.loc[code_h, "en_plus"])
        sens_vu = "+" if en_plus > 0 else "−"
    else:
        if NOMS[v] not in c7c.index:
            return "non lue", "—"
        sens_vu = c7c.loc[NOMS[v], "sens_observe"]
    attendu = SENS_ATTENDU.get(v)
    if attendu is None:
        return sens_vu, "—"
    return sens_vu, "oui" if (sens_vu == "+") == (attendu > 0) else "non"


lignes_12 = []
for code_h, v, _ in HYPOTHESES:
    a_lister = [("verdict", JUGEMENTS[code_h])]
    if code_h == code_s:                           # la sensibilité de C11, juste après son verdict
        a_lister.append(("sensibilité", ligne_s))
    for role, j in a_lister:
        ligne = {"hypothese": j["hypothese"], "role": role, "enonce": j["enonce"], "source": j["source"],
                 "variable": j["variable"], "odds_ratio": j["odds_ratio"],
                 "effet_apprentissage": j["effet_apprentissage"], "verdict": j["verdict"], "raison": j["raison"],
                 "note": j.get("note", "")}
        for schema, periode in COLONNES_8:
            cle = (schema, code_h, periode)
            ligne[f"C8_{schema}_{periode}".replace(" ", "_")] = (aide_8[cle] if role == "verdict" and cle in aide_8.index
                                                                 else "—")
        sens_vu, conforme = lecture_shap(code_h, v) if role == "verdict" else ("—", "—")
        ligne.update({"shap_C7_sens": sens_vu, "shap_C7_conforme": conforme})
        if role == "sensibilité":
            ligne["note"] = ("même sens et même lecture que le verdict" if bool(c11.loc[j["hypothese"], "meme_sens_et_meme_lecture"])
                             else "le sens ou la lecture change : l'effet dépend des prêts HARP")
        lignes_12.append(ligne)
c12 = pd.DataFrame(lignes_12).set_index("hypothese")
assert c12["verdict"].isin(ORDRE_VERDICTS).all(), "verdict hors de la liste de la règle"
print("\nC12. Récapitulatif de toutes les hypothèses (jugement de la partie indiquée, repris tel quel ; C8 : "
      "coupures où l'ajout aide ; SHAP : ce que voit LightGBM profil ; pour information) :")
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 70):
    print(c12.drop(columns=["raison", "enonce", "note"]).round(4).to_string())
    print()
    print(c12[["verdict", "raison", "note"]].to_string())
verdicts_12 = c12.loc[c12["role"] == "verdict", "verdict"]
print("\n     Nombre de verdicts (lignes « verdict » seulement) : "
      + " ; ".join(f"{v} {int((verdicts_12 == v).sum())}" for v in ORDRE_VERDICTS))
enregistrer_csv(c12.round(6), "C12_recapitulatif_hypotheses.csv")
print("    -> sorties/bloc3/C12_recapitulatif_hypotheses.csv")


# ===========================================================================
# PARTIE E — CHOISIR PUIS ÉVALUER LE MODÈLE FINAL (C13, C14)
# ===========================================================================


arreter_apres("C12")


# ---------------------------------------------------------------------------
# C13. Le choix du modèle final, sur les années de test d'AVANT le hors temps
# ---------------------------------------------------------------------------
# LA RÈGLE DU BLOC 2 (B14), appliquée telle quelle (classer_candidats, regles.py, section 18) :
#   chaque année de test d'avant le hors temps (coupures C8, apprentissage cumulé), on range les candidats
#   sur l'AUC, le Brier, la log-loss (rang de prévision = leur moyenne) et l'erreur de calibration ;
#   rang de l'année = moitié prévision, moitié calibration ; le plus petit rang moyen gagne (égalité : le
#   plus petit Brier moyen).
# Les candidats, écrits en tête du script (CANDIDATS_13, C8) : la référence du bloc 2, le challenger du
# bloc 2, la régression profil (C5), la régression profil avec interactions (C6), LightGBM profil (C7).
# Le benchmark est affiché à côté, il n'est pas candidat.
# Le hors temps n'aide pas à choisir : il reste un juge neutre, lu seulement APRÈS le choix (C13.b).
# Le modèle retenu est celui qui part au bloc 4.
#   C13.a le classement des candidats ; C13.b l'évaluation neutre, sur les années de test du hors temps ;
#   C13.c la fiche du modèle retenu.
VARIABLES_CANDIDATS = {NOM_REF: list(BASE_MODELE), NOM_CHALLENGER: VARIABLES_CHALLENGER, NOM_C5: VARIABLES_C5,
                       NOM_C6: VARIABLES_C6, NOM_C7: VARIABLES_C7}
LIGHTGBM_13 = (NOM_CHALLENGER, NOM_C7)
assert set(VARIABLES_CANDIDATS) == set(CANDIDATS_13)
c13a, c13b = classer_candidats(c8a, CANDIDATS_13, ANNEE_HT)
MODELE_RETENU = c13a.index[0]
VARIABLES_FINALES = VARIABLES_CANDIDATS[MODELE_RETENU]
RETENU_LIGHTGBM = MODELE_RETENU in LIGHTGBM_13          # le type du modèle retenu (C14 à C16)
assert MODELE_RETENU in PREVISIONS, "le modèle retenu doit avoir été estimé sur l'apprentissage (C4 à C7)"
# Le benchmark, à côté (pas candidat) : ses mesures moyennes sur les mêmes années de test du hors temps.
MESURES_13 = ["auc", "brier", "log_loss", "erreur_calibration", "prevu_sur_observe"]
bench_13 = c8a[(c8a["schema"] == "cumulée") & (c8a["modele"] == NOM_BENCHMARK) & (c8a["annee_test"] >= ANNEE_HT)]
c13b.loc[f"{NOM_BENCHMARK} (pas candidat)"] = pd.Series({**bench_13[MESURES_13].mean().to_dict(),
                                                          "rang_moyen": np.nan})
print(f"\nC13.a Choix du modèle final sur les coupures d'avant le hors temps ({AVANT_HT_8}, longue histoire ;"
      " rang 1 = le meilleur ; rang moyen = moitié prévision, moitié calibration) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c13a.round(4).to_string())
print(f"     Modèle retenu : {MODELE_RETENU} ; variables : {', '.join(NOMS[v] for v in VARIABLES_FINALES)}")
print(f"\nC13.b Évaluation neutre, faite APRÈS le choix (moyennes sur les {PENDANT_HT_8}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c13b.round(4).to_string())
retenu = c13a.loc[MODELE_RETENU]
c13c = pd.DataFrame([{
    "modele_retenu": MODELE_RETENU,
    "type": "LightGBM" if RETENU_LIGHTGBM else "régression sur classes",
    "variables": ", ".join(NOMS[v] for v in VARIABLES_FINALES),
    "choisi_sur": f"{AVANT_HT_8} (longue histoire)",
    "rang_moyen": retenu["rang_moyen"],
    "annees_premier": f"{int(retenu['annees_premier'])} / {int(retenu['annees_de_test'])}",
    **{f"{c}_tests_hors_temps": c13b.loc[MODELE_RETENU, c] for c in MESURES_13}}],
    index=pd.Index(["bloc crédit"], name="modele_final"))
print("\nC13.c Le modèle retenu (celui qui part au bloc 4) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 120):
    print(c13c.T.to_string())
enregistrer_csv(c13a.round(6), "C13a_choix_du_modele.csv")
enregistrer_csv(c13b.round(6), "C13b_evaluation_hors_temps.csv")
enregistrer_csv(c13c.round(6), "C13c_modele_final.csv")
print("    -> sorties/bloc3/C13a_choix_du_modele.csv, C13b_evaluation_hors_temps.csv, C13c_modele_final.csv")

# --- C13.d  Enregistrer le modèle retenu, pour le bloc 4 ----------------------------------------------
# Le bloc 4 relit ce dossier au lieu de refaire le bloc 3. On enregistre le modèle choisi par la règle
# (C13.a), tel qu'il a été appris sur TOUT l'apprentissage (C4 à C7) : rien n'est réestimé ni ajusté ici.
# Dans sorties/bloc3/modele_final/ :
#   fiche.json         : nom, type, variables (code et nom, dans l'ordre du modèle), périodes, chiffres du
#                        choix (C13.c), et les fichiers à relire ;
#   LightGBM           : modele_lightgbm.txt (relu par lgb.Booster(model_file=...)) ; les variables sont
#                        données en VALEURS EXACTES, dans l'ordre de la fiche ;
#   régression         : coefficients.csv (une ligne par colonne : variable, classe, coefficient) et
#                        classes.csv (les bornes de chaque variable continue, apprises sur l'apprentissage ;
#                        une valeur x est dans la classe k si elle dépasse k bornes, manquant -> classe 0) ;
#   previsions.parquet : une ligne par prêt × mois d, dans l'ordre de lignes_completes.parquet : pos, mois_ref,
#                        echantillon (0 apprentissage, 1 test, 2 mise de côté, 3 hors temps), Y, prevu (sur la mise
#                        de côté, jamais jugée : NaN pour LightGBM, calculé pour une régression). L'identifiant du prêt est dans prets_complets.parquet
#                        (même pos).
# Le bloc 4 a aussi besoin d'une régression (approche hybride : la régression lisible, corrigée là où
# LightGBM montre qu'elle se trompe). On enregistre donc AUSSI, dans modele_final/regression/, la régression
# la mieux classée en C13.a : c'est la règle de choix déjà écrite, restreinte aux régressions, sans nouveau
# choix. Mêmes fichiers (fiche.json, coefficients.csv, classes.csv, previsions.parquet). Si le modèle retenu
# est lui-même une régression, c'est la même, enregistrée deux fois : le bloc 4 lit toujours le même chemin.
DOSSIER_FINAL = SORTIES / "modele_final"
DOSSIER_FINAL.mkdir(parents=True, exist_ok=True)
OBJETS_LIGHTGBM = {NOM_C7: modele_c7, NOM_CHALLENGER: modele_challenger}
OBJETS_REGRESSION = {NOM_REF: modele_ref_bloc2, NOM_C5: modele_c5, NOM_C6: modele_c6}
assert set(OBJETS_LIGHTGBM) | set(OBJETS_REGRESSION) == set(CANDIDATS_13)
MEILLEURE_REGRESSION = next(n for n in c13a.index if n in OBJETS_REGRESSION)   # la mieux classée (C13.a)
DOSSIER_REGRESSION = DOSSIER_FINAL / "regression"
DOSSIER_REGRESSION.mkdir(parents=True, exist_ok=True)
assert MEILLEURE_REGRESSION in PREVISIONS, "la meilleure régression doit avoir été estimée (C4 à C6)"


def enregistrer_regression(nom, dossier):
    """Écrit coefficients.csv et classes.csv de la régression `nom` dans `dossier` ; rend les fichiers écrits."""
    m = OBJETS_REGRESSION[nom]
    pd.DataFrame({"colonne": [str(c) for c in m["colonnes"]], "coefficient": m["beta"]}).to_csv(
        dossier / "coefficients.csv", sep=";", decimal=",", encoding="utf-8-sig", index=False)
    continues = [u for w in VARIABLES_CANDIDATS[nom] for u in (list(INTERACTIONS.get(w, ())) + [w])
                 if u in CLASSES]
    pd.DataFrame([{"variable": u, "nom": NOMS[u], "bornes": " ; ".join(fr(b, 6) for b in CLASSES[u])}
                  for u in dict.fromkeys(continues)]).to_csv(
        dossier / "classes.csv", sep=";", decimal=",", encoding="utf-8-sig", index=False)
    return ["coefficients.csv", "classes.csv"]


def fiche_modele(nom, fichiers):
    """La fiche d'un modèle candidat de C13 (nom, type, variables, choix, mesures, fichiers)."""
    ligne = c13a.loc[nom]
    variables = VARIABLES_CANDIDATS[nom]
    return {
        "modele": nom,
        "type": "LightGBM" if nom in LIGHTGBM_13 else "régression sur classes",
        "variables": [{"code": v, "nom": NOMS[v]} for v in variables],
        "interactions": {w: list(INTERACTIONS[w]) for w in variables if w in INTERACTIONS},
        "appris_sur": f"tout l'apprentissage ({APP_TEXTE})",
        "hors_temps": HT_TEXTE,
        "choisi_sur": c13c.iloc[0]["choisi_sur"],
        "rang_dans_c13a": int(list(c13a.index).index(nom)) + 1,
        "rang_moyen": float(ligne["rang_moyen"]),
        "annees_premier": f"{int(ligne['annees_premier'])} / {int(ligne['annees_de_test'])}",
        "mesures_tests_hors_temps": {c: float(c13b.loc[nom, c]) for c in MESURES_13},
        "fichiers": fichiers,
    }


def enregistrer_previsions(nom, dossier):
    pd.DataFrame({"pos": pos.astype(np.int32), "mois_ref": mois, "echantillon": echantillon.astype(np.int8),
                  "Y": Y.astype(np.int8), "prevu": PREVISIONS[nom]}).to_parquet(
        dossier / "previsions.parquet", index=False)


# Le modèle retenu
fichiers_final = ["fiche.json", "previsions.parquet"]
if RETENU_LIGHTGBM:
    OBJETS_LIGHTGBM[MODELE_RETENU].save_model(str(DOSSIER_FINAL / "modele_lightgbm.txt"))
    fichiers_final.append("modele_lightgbm.txt")
else:
    fichiers_final += enregistrer_regression(MODELE_RETENU, DOSSIER_FINAL)
fiche = {"modele_retenu": MODELE_RETENU, **fiche_modele(MODELE_RETENU, fichiers_final),
         "meilleure_regression": {"modele": MEILLEURE_REGRESSION, "dossier": "regression/"}}
if RETENU_LIGHTGBM:
    fiche["lightgbm"] = ({"reglage": REGLAGE_C7, "arbres": NB_ARBRES_C7, "contraintes": CONTRAINTES_C7}
                         if MODELE_RETENU == NOM_C7 else
                         {"reglage": REGLAGE_B2, "arbres": NB_ARBRES_B2,
                          "contraintes": PARAMS_CHALLENGER["monotone_constraints"]})
with open(DOSSIER_FINAL / "fiche.json", "w", encoding="utf-8") as f:
    json.dump(fiche, f, ensure_ascii=False, indent=2, default=int)
enregistrer_previsions(MODELE_RETENU, DOSSIER_FINAL)

# La meilleure régression (pour l'approche hybride du bloc 4)
fichiers_reg = ["fiche.json", "previsions.parquet"] + enregistrer_regression(MEILLEURE_REGRESSION,
                                                                             DOSSIER_REGRESSION)
with open(DOSSIER_REGRESSION / "fiche.json", "w", encoding="utf-8") as f:
    json.dump(fiche_modele(MEILLEURE_REGRESSION, fichiers_reg), f, ensure_ascii=False, indent=2, default=int)
enregistrer_previsions(MEILLEURE_REGRESSION, DOSSIER_REGRESSION)

print(f"\nC13.d Modèle retenu enregistré pour le bloc 4 ({MODELE_RETENU}) :")
print("    -> sorties/bloc3/modele_final/" + ", ".join(fichiers_final))
print(f"     Meilleure régression du classement C13.a (rang {list(c13a.index).index(MEILLEURE_REGRESSION) + 1}) :"
      f" {MEILLEURE_REGRESSION}")
print("    -> sorties/bloc3/modele_final/regression/" + ", ".join(fichiers_reg))


arreter_apres("C13")


# ---------------------------------------------------------------------------
# C14. Évaluer le modèle final, face aux autres, sur le hors temps
# ---------------------------------------------------------------------------
# Les mesures de B15 (bloc 2), par les mêmes fonctions (regles.py) : le juge principal est le HORS TEMPS
# (HT_TEXTE), que personne n'a utilisé pour construire ou choisir les modèles ; le test est un second
# regard (autres prêts, mêmes mois que l'apprentissage). C14 MESURE seulement : le choix est fait (C13).
# Tous les modèles du bloc 3 sont mesurés, avec le benchmark et le modèle de base du bloc 3 à côté.
#   C14.a la synthèse : AUC, Gini, Brier, log-loss, prévu / observé, erreur de calibration ; perte d'AUC du
#         test au hors temps et PSI du score entre l'apprentissage et le hors temps (psi_score) ;
#   C14.b la calibration : taux observé par part de prévision (les parts de l'erreur de calibration) ;
#   C14.c année par année, sur le test et le hors temps ;
#   C14.d les paires concordantes (c, Somers' D, Gamma, Tau-a) et la courbe CAP (Accuracy Ratio = Gini) ;
#   C14.e segment de profil par segment (SEGMENTS_PROFIL, 0.f) : les mesures du hors temps et du test,
#         et la stabilité de la population (part des lignes de chaque segment, PSI apprentissage → hors temps) ;
#   C14.f le hors temps limité aux prêts du TEST (jamais vus, même avant le hors temps ; règle de B15.e) ;
#   Figures C14 : calibration, années, CAP.
MODELES_14 = [NOM_BENCHMARK, NOM_REF, NOM_CHALLENGER, NOM_BASE, NOM_C5, NOM_C6, NOM_C7]
assert set(MODELES_14) == set(PREVISIONS), "un modèle de PREVISIONS manque à C14"
NOM_RETENU = MODELE_RETENU
COULEURS_14 = {**STYLES_8, NOM_BASE: (BLEUS[0], "--")}            # celles de la figure C8
y_test, y_ht = Y[MASQUES["test"]], Y[MASQUES["hors temps"]]
print(f"\nC14. Modèle retenu en C13 : {NOM_RETENU}")

# --- C14.a  La synthèse ---------------------------------------------------------------
lignes_14a = []
for nom_mod in MODELES_14:
    p = PREVISIONS[nom_mod]
    m_test = mesures(p[MASQUES["test"]], y_test)
    m_ht = mesures(p[MASQUES["hors temps"]], y_ht)
    lignes_14a.append({"modele": nom_mod, "retenu": nom_mod == NOM_RETENU,
                       **{f"{c}_test": m_test[c] for c in ("auc", "gini", "brier", "log_loss", "prevu_sur_observe",
                                                           "erreur_calibration")},
                       **{f"{c}_hors_temps": m_ht[c] for c in ("auc", "gini", "brier", "log_loss",
                                                               "prevu_sur_observe", "erreur_calibration")},
                       "niveau_correct_hors_temps": dans_bornes(m_ht["prevu_sur_observe"]),
                       "perte_auc_test_vers_hors_temps": m_test["auc"] - m_ht["auc"],
                       "psi_score_app_vers_hors_temps": psi_score(p[app], p[MASQUES["hors temps"]])})
c14a = pd.DataFrame(lignes_14a).set_index("modele")
c14a["lecture_psi"] = [lecture_psi(v) if np.isfinite(v) else "sans objet" for v in c14a["psi_score_app_vers_hors_temps"]]
print(f"\nC14.a Synthèse (juge principal : le hors temps {HT_TEXTE} ; niveau correct : prévu / observé dans "
      f"{TEXTE_NIVEAU}) :")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(c14a.round(4).to_string())
enregistrer_csv(c14a.round(6), "C14a_synthese.csv")

# --- C14.b  La calibration, part de prévision par part --------------------------------------
# Les parts de l'erreur de calibration (numero_de_part, PARTS_CALIBRATION) : deux lignes de même prévision
# ne sont jamais séparées. Un modèle bien calibré a des points sur la diagonale.
lignes_14b = []
for nom_ech, y_e in (("test", y_test), ("hors temps", y_ht)):
    for nom_mod in MODELES_14:
        p = PREVISIONS[nom_mod][MASQUES[nom_ech]].astype(float)
        part = numero_de_part(p, PARTS_CALIBRATION)
        n = np.bincount(part, minlength=PARTS_CALIBRATION)
        somme_p = np.bincount(part, weights=p, minlength=PARTS_CALIBRATION)
        somme_y = np.bincount(part, weights=y_e, minlength=PARTS_CALIBRATION)
        for d in np.flatnonzero(n):
            lignes_14b.append({"echantillon": nom_ech, "modele": nom_mod, "part": int(d) + 1, "lignes": int(n[d]),
                               "taux_prevu": somme_p[d] / n[d], "taux_observe": somme_y[d] / n[d]})
c14b = pd.DataFrame(lignes_14b)
print(f"\nC14.b Calibration : taux OBSERVÉ par part de prévision ({PARTS_CALIBRATION} parts égales, sans couper les "
      "égalités ; 1 = les lignes les moins susceptibles de rembourser selon le modèle) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c14b.pivot_table(index=["echantillon", "part"], columns="modele", values="taux_observe")
          .reindex(columns=MODELES_14).round(4).to_string())
enregistrer_csv(c14b.set_index(["echantillon", "modele", "part"]).round(6), "C14b_calibration.csv")

# --- C14.c  Année par année ------------------------------------------------------------
lignes_14c = []
for nom_ech in ("test", "hors temps"):
    for a in np.unique(annee_ligne[MASQUES[nom_ech]]):
        dans = MASQUES[nom_ech] & (annee_ligne == a)
        for nom_mod in MODELES_14:
            lignes_14c.append({"annee": int(a), "echantillon": nom_ech, "modele": nom_mod,
                               **mesures(PREVISIONS[nom_mod][dans], Y[dans])})
c14c = pd.DataFrame(lignes_14c)
print(f"\nC14.c AUC année par année (test pour {APP_TEXTE}, hors temps pour {HT_TEXTE}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c14c.pivot(index="annee", columns="modele", values="auc")[MODELES_14].round(3).to_string())
    print("\n     Prévu / observé année par année (1 = bon niveau) :")
    print(c14c.pivot(index="annee", columns="modele", values="prevu_sur_observe")[MODELES_14].round(2).to_string())
    print("\n     Erreur de calibration année par année (points de %) :")
    print(c14c.pivot(index="annee", columns="modele", values="erreur_calibration")[MODELES_14].round(2).to_string())
enregistrer_csv(c14c.set_index(["annee", "modele"]).round(6), "C14c_par_annee.csv")

# --- C14.d  Les paires concordantes et la courbe CAP ---------------------------------------------
# Comme en B15.d : c = AUC et Somers' D = AR = Gini, à l'arrondi près (contrôle affiché) ; Gamma flatte
# les modèles à peu de scores différents (part des paires à égalité donnée à côté). Ils ne regardent que
# l'ORDRE des lignes, pas le niveau (C14.b).
lignes_14d, courbes_cap = [], {}
for nom_ech, y_e in (("test", y_test), ("hors temps", y_ht)):
    for nom_mod in MODELES_14:
        p = PREVISIONS[nom_mod][MASQUES[nom_ech]].astype(float)
        x_cap, y_cap, ar = courbe_cap(p, y_e)
        courbes_cap[(nom_ech, nom_mod)] = (x_cap, y_cap)
        lignes_14d.append({"echantillon": nom_ech, "modele": nom_mod, **paires_concordantes(p, y_e),
                           "accuracy_ratio": ar,
                           "gini": c14a.loc[nom_mod, "gini_test" if nom_ech == "test" else "gini_hors_temps"]})
c14d = pd.DataFrame(lignes_14d).set_index(["echantillon", "modele"])
ecart_max = float(np.nanmax(np.abs(np.r_[c14d["accuracy_ratio"] - c14d["gini"], c14d["somers_d"] - c14d["gini"]])))
print("\nC14.d Indicateurs d'association (paires ligne Y = 1 / ligne Y = 0) et Accuracy Ratio (CAP) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c14d.round(4).to_string())
print(f"     Contrôle : Somers' D et Accuracy Ratio égaux au Gini (écart maximal {f'{ecart_max:.1e}'.replace('.', ',')})")
enregistrer_csv(c14d.round(6), "C14d_paires_concordantes_cap.csv")

# --- C14.e  Segment de profil par segment ------------------------------------------------------
# Les 8 segments de 0.f (FICO haut × LTV haut × refinancement ; un indicateur manquant compte pour 0).
# Pour chaque segment : les mesures de chaque modèle sur le hors temps et le test, et le niveau prévu jugé
# correct ou non (dans_bornes). La population : part des lignes du segment dans l'apprentissage et dans le
# hors temps ; le PSI de cette répartition dit si le portefeuille a changé de profil.
vaut_un = {v: np.nan_to_num(profil[v].to_numpy(), nan=0.0)[pos] == 1 for v in SEGMENTS_PROFIL}
segment_profil = np.zeros(len(Y), dtype=np.int8)
for v in SEGMENTS_PROFIL:
    segment_profil = (segment_profil * 2 + vaut_un[v]).astype(np.int8)
del vaut_un
NB_SEG_PROFIL = 2 ** len(SEGMENTS_PROFIL)


def nom_segment(j):
    """Le nom d'un segment : « oui » / « non » pour chaque indicateur de SEGMENTS_PROFIL."""
    bits = [(j >> (len(SEGMENTS_PROFIL) - 1 - i)) & 1 for i in range(len(SEGMENTS_PROFIL))]
    return " ; ".join(f"{NOMS[v]} : {'oui' if b else 'non'}" for v, b in zip(SEGMENTS_PROFIL, bits))


def prets_rembourses_seg(masque):
    """Nombre de prêts DISTINCTS ayant au moins une ligne Y = 1, par segment de profil, parmi les lignes
    du masque. On compte des prêts, pas des lignes (un prêt qui rembourse a jusqu'à 12 lignes Y = 1) :
    la règle d'un segment du bloc 2 (SEUIL_SEGMENT, B16)."""
    m = masque & (Y == 1)
    paires = np.unique(segment_profil[m].astype(np.int64) * len(prets) + pos[m])     # un couple (segment, prêt)
    return np.bincount(paires // len(prets), minlength=NB_SEG_PROFIL)


# Un segment trop petit (moins de SEUIL_SEGMENT prêts remboursés dans l'échantillon) a ses mesures et son feu
# affichés, mais marqués « trop petit » : on ne le lit pas (règle du bloc 2, cadre.py).
REMB_SEG = {nom_ech: prets_rembourses_seg(MASQUES[nom_ech]) for nom_ech in ("test", "hors temps")}
part_seg = {nom_ech: np.bincount(segment_profil[MASQUES[nom_ech]], minlength=NB_SEG_PROFIL) / MASQUES[nom_ech].sum()
            for nom_ech in ("apprentissage", "hors temps")}
PSI_SEGMENTS = psi(part_seg["apprentissage"], part_seg["hors temps"])
lignes_14e = []
for j in range(NB_SEG_PROFIL):
    for nom_ech in ("test", "hors temps"):
        dans = MASQUES[nom_ech] & (segment_profil == j)
        if not dans.any() or Y[dans].sum() == 0 or Y[dans].sum() == dans.sum():
            continue                               # segment vide, ou sans les deux valeurs de Y : pas de mesure
        for nom_mod in MODELES_14:
            m = mesures(PREVISIONS[nom_mod][dans], Y[dans])
            lignes_14e.append({"segment": j, "profil": nom_segment(j), "echantillon": nom_ech, "modele": nom_mod,
                               "part_lignes_apprentissage": part_seg["apprentissage"][j],
                               "part_lignes_hors_temps": part_seg["hors temps"][j],
                               "prets_rembourses": int(REMB_SEG[nom_ech][j]),
                               "segment_utilisable": bool(REMB_SEG[nom_ech][j] >= SEUIL_SEGMENT), **m,
                               "niveau_correct": dans_bornes(m["prevu_sur_observe"])})
c14e = pd.DataFrame(lignes_14e)
print(f"\nC14.e Segments de profil ({' × '.join(NOMS[v] for v in SEGMENTS_PROFIL)}) ; PSI de la répartition des "
      f"lignes, apprentissage → hors temps : {fr(PSI_SEGMENTS, 3)} ({lecture_psi(PSI_SEGMENTS)}) :")
vue_14e = c14e[c14e["echantillon"] == "hors temps"]
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 80):
    print(vue_14e.groupby(["segment", "profil"])[["part_lignes_apprentissage", "part_lignes_hors_temps", "lignes",
                                                  "prets_rembourses", "segment_utilisable",
                                                  "taux_Y_observe"]].first().round(4).to_string())
    for valeur, titre in (("auc", "AUC"), ("prevu_sur_observe", "prévu / observé"),
                          ("erreur_calibration", "erreur de calibration (points de %)")):
        print(f"\n     Hors temps, {titre}, segment par segment :")
        print(vue_14e.pivot(index="segment", columns="modele", values=valeur)[MODELES_14].round(3).to_string())
lus_14e = vue_14e[(vue_14e["modele"] == NOM_RETENU) & vue_14e["segment_utilisable"]]
print(f"     {NOM_RETENU}, segments du hors temps au niveau correct ({TEXTE_NIVEAU}), parmi ceux d'au moins "
      f"{nombre(SEUIL_SEGMENT)} prêts remboursés : {int(lus_14e['niveau_correct'].sum())} / {len(lus_14e)}")
enregistrer_csv(c14e.set_index(["segment", "echantillon", "modele"]).round(6), "C14e_segments_profil.csv")

# --- C14.f  Le hors temps, sur les seuls prêts du TEST ------------------------------------------------
# Règle de B15.e : le hors temps contient aussi les prêts de l'apprentissage (leurs lignes d'avant le hors
# temps ont servi à apprendre). On refait les mesures du hors temps sur les seuls prêts du test, jamais vus.
HT_PRETS_TEST = MASQUES["hors temps"] & ~pret_apprentissage[pos]
MESURES_14F = ("auc", "brier", "erreur_calibration", "prevu_sur_observe")
lignes_14f = []
for nom_mod in MODELES_14:
    p = PREVISIONS[nom_mod]
    m_tous = mesures(p[MASQUES["hors temps"]], y_ht)
    m_test = mesures(p[HT_PRETS_TEST], Y[HT_PRETS_TEST])
    lignes_14f.append({"modele": nom_mod, "lignes_tous_les_prets": m_tous["lignes"],
                       "lignes_prets_du_test": m_test["lignes"],
                       **{f"{c}_tous_les_prets": m_tous[c] for c in MESURES_14F},
                       **{f"{c}_prets_du_test": m_test[c] for c in MESURES_14F},
                       "ecart_auc_prets_du_test_moins_tous": m_test["auc"] - m_tous["auc"]})
c14f = pd.DataFrame(lignes_14f).set_index("modele")
print(f"\nC14.f Hors temps {HT_TEXTE} : tous les prêts, puis les seuls prêts du test "
      f"({pct(HT_PRETS_TEST.sum() / MASQUES['hors temps'].sum(), 0)} des lignes du hors temps) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c14f.round(4).to_string())
enregistrer_csv(c14f.round(6), "C14f_hors_temps_prets_du_test.csv")

# --- Figures C14 -------------------------------------------------------------------------
# Une couleur et un trait par modèle (ceux de la figure C8) ; le modèle retenu est nommé dans la source.
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, nom_ech in zip(axes, ("test", "hors temps")):
    d = c14b[c14b["echantillon"] == nom_ech]
    haut = max(d["taux_prevu"].max(), d["taux_observe"].max()) * 1.05
    ax.plot([0, haut], [0, haut], color=ENCRE_2, linewidth=1, linestyle=":")
    for nom_mod in MODELES_14:
        couleur, style = COULEURS_14[nom_mod]
        dm = d[d["modele"] == nom_mod]
        ax.plot(dm["taux_prevu"], dm["taux_observe"], "o", color=couleur, linestyle=style, linewidth=1.5,
                markersize=4, label=nom_mod)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Taux prévu (moyenne d'une part des lignes)")
    ax.set_ylabel("Taux observé")
    ax.set_title(f"Calibration — {nom_ech}", loc="left", fontsize=11, color=ENCRE)
    ax.legend(frameon=False, loc="upper left", fontsize=7)
fig.text(0.01, -0.02, "Source : Freddie Mac (extrait Deloitte), FHFA, BLS, PMMS. Diagonale : prévu = observé. "
         f"Modèle retenu (C13) : {NOM_RETENU}.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "C14_figure_calibration.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Format du PowerPoint (figures_presentation.py) : noms courts, légende sous les graphiques,
# le modèle retenu en trait épais.
figure_annees(c14c, NOM_RETENU, SORTIES / "C14_figure_annees.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, nom_ech, y_e in zip(axes, ("test", "hors temps"), (y_test, y_ht)):
    taux_e = y_e.mean()
    ax.plot([0, taux_e, 1], [0, 1, 1], color=ENCRE, linewidth=1, linestyle="--", label="modèle parfait")
    for nom_mod in MODELES_14:
        couleur, style = COULEURS_14[nom_mod]
        x_cap, y_cap = courbes_cap[(nom_ech, nom_mod)]
        ax.plot(x_cap, y_cap, color=couleur, linestyle=style, linewidth=2,
                label=f"{nom_mod} (AR {fr(c14d.loc[(nom_ech, nom_mod), 'accuracy_ratio'], 3)})")
    ax.plot([0, 1], [0, 1], color=ENCRE_2, linewidth=1, linestyle=":")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Part des lignes, du score le plus haut au plus bas")
    ax.set_ylabel("Part des remboursements trouvés")
    ax.set_title(f"Courbes CAP — {nom_ech}", loc="left", fontsize=11, color=ENCRE)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
fig.text(0.01, -0.02, "Source : Freddie Mac (extrait Deloitte), FHFA, BLS, PMMS. Diagonale : hasard ; tirets : modèle "
         "parfait. AR = Accuracy Ratio (= Gini).", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "C14_figure_cap.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc3/C14a_synthese.csv, C14b_calibration.csv, C14c_par_annee.csv, "
      "C14d_paires_concordantes_cap.csv, C14e_segments_profil.csv, C14f_hors_temps_prets_du_test.csv, "
      "C14_figure_calibration.png, C14_figure_annees.png, C14_figure_cap.png")


# ===========================================================================
# PARTIE F — SE SERVIR DU MODÈLE (C15, C16)
# ===========================================================================


arreter_apres("C14")


# ---------------------------------------------------------------------------
# C15. Backtesting : feux vert / orange / rouge, par année et par segment de profil
# ---------------------------------------------------------------------------
# La règle de B18 (bloc 2), par les mêmes fonctions (regles.py, section 9) : si le modèle est juste, le
# nombre de lignes Y = 1 d'un groupe tourne autour de la somme des probabilités prévues. On en tire des
# intervalles d'acceptation aux deux niveaux de NIVEAUX_BACKTESTING (cadre.py) et un feu : vert dans
# l'intervalle du premier niveau, orange entre les deux, rouge au-delà (le modèle se trompe de niveau).
# Les lignes d'un même prêt ne sont pas indépendantes (elles partagent leur fenêtre de 12 mois) : l'écart-
# type binomial est corrigé par le FACTEUR DE GROUPEMENT de chaque modèle (facteur_de_groupement), mesuré
# sur le TEST, après retrait de l'erreur de niveau de chaque année. Les intervalles « naïfs » sont à côté.
# Les modèles : le modèle de base du bloc 3 et, s'il est différent, le modèle retenu en C13 (celui dont la
# banque se servirait), comme en B18.
#   C15.a les modèles, année par année, sur le test et le hors temps ;
#   C15.b les segments de profil (SEGMENTS_PROFIL, 0.f), sur le hors temps et sur le test ;
#   C15.c le résumé des feux.
MODELES_15 = list(dict.fromkeys([NOM_BASE, NOM_RETENU]))      # le modèle de base, puis le retenu s'il diffère
msk_test = MASQUES["test"]
FACTEURS_15 = {nom_mod: facteur_de_groupement(PREVISIONS[nom_mod][msk_test], Y[msk_test], annee_ligne[msk_test],
                                              pos[msk_test]) for nom_mod in MODELES_15}

# --- C15.a  Année par année ---------------------------------------------------------------------
lignes_15a = []
for nom_mod in MODELES_15:
    for nom_ech in ("test", "hors temps"):
        for a in np.unique(annee_ligne[MASQUES[nom_ech]]):
            dans = MASQUES[nom_ech] & (annee_ligne == a)
            lignes_15a.append({"modele": nom_mod, "echantillon": nom_ech, "annee": int(a),
                               **backtest(PREVISIONS[nom_mod][dans].astype(float), Y[dans], FACTEURS_15[nom_mod])})
c15a = pd.DataFrame(lignes_15a).set_index(["modele", "echantillon", "annee"])
print("\nC15.a Backtesting année par année (intervalles en taux de Y ; facteur de groupement mesuré sur le test : "
      + " ; ".join(f"{nom_mod} {fr(f, 2)}" for nom_mod, f in FACTEURS_15.items()) + ") :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c15a.round(4).to_string())
enregistrer_csv(c15a.round(6), "C15a_backtesting_par_annee.csv")

# --- C15.b  Segment de profil par segment --------------------------------------------------------
# Les segments de C14.e (segment_profil, nom_segment) ; un segment trop petit (REMB_SEG < SEUIL_SEGMENT) est
# affiché mais pas compté dans le résumé (C15.c). Le facteur de groupement du modèle sert pour tous
# ses segments : il est mesuré une fois, sur tout le test (un facteur par segment serait mesuré sur trop
# peu de prêts).
lignes_15b = []
for nom_mod in MODELES_15:
    for nom_ech in ("test", "hors temps"):
        for j in range(NB_SEG_PROFIL):
            dans = MASQUES[nom_ech] & (segment_profil == j)
            if dans.any():
                lignes_15b.append({"modele": nom_mod, "echantillon": nom_ech, "segment": j, "profil": nom_segment(j),
                                   "prets_rembourses": int(REMB_SEG[nom_ech][j]),
                                   "segment_utilisable": bool(REMB_SEG[nom_ech][j] >= SEUIL_SEGMENT),
                                   **backtest(PREVISIONS[nom_mod][dans].astype(float), Y[dans], FACTEURS_15[nom_mod])})
c15b = pd.DataFrame(lignes_15b).set_index(["modele", "echantillon", "segment"])
print(f"\nC15.b Backtesting segment de profil par segment ({' × '.join(NOMS[v] for v in SEGMENTS_PROFIL)}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 80):
    print(c15b.round(4).to_string())
enregistrer_csv(c15b.round(6), "C15b_backtesting_segments.csv")

# --- C15.c  Le résumé des feux --------------------------------------------------------------------
resume_15 = []
for nom_mod in MODELES_15:
    for nom_ech in ("test", "hors temps"):
        resume_15.append((f"{nom_mod}, années du {nom_ech}", c15a.loc[(nom_mod, nom_ech)]))
    for nom_ech in ("test", "hors temps"):
        seg = c15b.loc[(nom_mod, nom_ech)]
        resume_15.append((f"{nom_mod}, segments de profil du {nom_ech} (≥ {nombre(SEUIL_SEGMENT)} prêts remboursés)",
                          seg[seg["segment_utilisable"]]))
c15c = pd.DataFrame([{"groupes": nom_tab, "total": len(tab),
                      **{f: int((tab["feu"] == f).sum()) for f in ("vert", "orange", "rouge")}}
                     for nom_tab, tab in resume_15]).set_index("groupes")
print(f"\nC15.c Résumé des feux (vert : écart compatible avec le hasard à {pct(NIV_BAS, 0)} ; rouge : au-delà de "
      f"{pct(NIV_HAUT, 0)}) :")
with pd.option_context("display.width", 250, "display.max_colwidth", 110):
    print(c15c.to_string())
enregistrer_csv(c15c, "C15c_resume_feux.csv")
print("    -> sorties/bloc3/C15a_backtesting_par_annee.csv, C15b_backtesting_segments.csv, C15c_resume_feux.csv")


arreter_apres("C15")


# ---------------------------------------------------------------------------
# C16. Sensibilité : taux du marché (CHOCS_TAUX) et prix des logements (CHOC_PRIX)
# ---------------------------------------------------------------------------
# Les règles de 0.e, écrites avant tout résultat. Le modèle retenu (C13) n'est PAS réestimé : on change
# les variables touchées par le choc, on les remet dans leurs classes avec les MÊMES bornes (en_classes,
# CLASSES ; une régression), ou on les donne telles quelles (un LightGBM), et on reprévoit. Toutes les
# lignes du hors temps ; et le portefeuille de la DERNIÈRE date d (« si les taux baissaient d'un point
# demain, combien de prêts rembourseraient dans l'année ? »).
#   Taux du marché, PMMS déplacé de choc points (les chocs du bloc 2) :
#     écart du mois = écart − choc ; gain en dollars = (écart − choc) × solde restant / 100 (calculé comme
#     gain + (− choc) × solde / 100 : au choc nul, exactement la variable du modèle) ; occasion = (écart −
#     choc) > SEUIL_OCCASION, et donc chaque interaction « × occasion ». L'écart à l'origine et les
#     occasions passées ne bougent pas.
#   Prix des logements : LTV courant / (1 + CHOC_PRIX), plafonné à LTV_MAX (le LTV courant est déjà
#     plafonné : diviser puis plafonner donne le même résultat que refaire le calcul de C2.b). Si le
#     modèle retenu n'a pas le LTV courant, le choc ne change rien : c'est affiché.
# À lire avec la limite du bloc 2 (B19) : une ligne qui reste dans la même classe d'écart ne change pas
# de prévision dans une régression sur classes ; la part des lignes dans la plus basse classe d'écart est
# affichée.
#   C16.a les chocs de taux, sur le hors temps et le portefeuille de la dernière date ;
#   C16.b les chocs de taux, année par année ;
#   C16.c le choc sur les prix des logements ;
#   Figure C16 : taux prévu par année, pour chaque choc de taux, et taux observé.
msk_ht = MASQUES["hors temps"]
lignes_ht = np.flatnonzero(msk_ht)
an_ht = annee_ligne[msk_ht]
mois_ht = mois[msk_ht]
derniere = mois_ht == mois_ht.max()
REGRESSIONS_16 = {NOM_REF: modele_ref_bloc2, NOM_C5: modele_c5, NOM_C6: modele_c6}
LIGHTGBM_16 = {NOM_C7: (modele_c7, VARIABLES_C7), NOM_CHALLENGER: (modele_challenger, VARIABLES_CHALLENGER)}
assert MODELE_RETENU in REGRESSIONS_16 or MODELE_RETENU in LIGHTGBM_16
VARIABLES_16 = REGRESSIONS_16[MODELE_RETENU]["variables"] if MODELE_RETENU in REGRESSIONS_16 \
    else LIGHTGBM_16[MODELE_RETENU][1]
A_LE_LTV_COURANT = "ltv_courant" in VARIABLES_16


def valeurs_choquees(lignes, choc_taux, choc_prix):
    """Les variables touchées par les chocs (0.e), sur des lignes : écart, gain en dollars, LTV courant."""
    ecart_c = table["ecart"].to_numpy(dtype=float)[lignes] - choc_taux
    gain_c = (mensuel["gain_dollars"].to_numpy(dtype=float)[lignes]
              - choc_taux * mensuel["solde_restant"].to_numpy(dtype=float)[lignes] / 100)
    ltv_c = np.minimum(mensuel["ltv_courant"].to_numpy(dtype=float)[lignes] / (1 + choc_prix), LTV_MAX)
    return {"ecart": ecart_c, "gain_dollars": gain_c, "ltv_courant": ltv_c}


def prevoir_choc(choc_taux, choc_prix):
    """Prévision du modèle retenu sur le hors temps après les chocs (0.e). Renvoie (prévision, part des
    lignes dans la plus basse classe d'écart après le choc)."""
    v_c = valeurs_choquees(lignes_ht, choc_taux, choc_prix)
    classe_ecart = en_classes(np.where(np.isnan(v_c["ecart"]), -np.inf, v_c["ecart"]), CLASSES["ecart"])
    part_bas = float((classe_ecart == 0).mean())
    if MODELE_RETENU in LIGHTGBM_16:
        modele_lgb, variables = LIGHTGBM_16[MODELE_RETENU]
        prevu = np.empty(len(lignes_ht), dtype=np.float32)
        for d in range(0, len(lignes_ht), TRANCHE_PREVISION):
            morceau = lignes_ht[d:d + TRANCHE_PREVISION]
            v_m = {v: x[d:d + TRANCHE_PREVISION] for v, x in v_c.items()}
            X = np.column_stack([v_m[v] if v in v_m else valeur_lgb(v, morceau) for v in variables]).astype(np.float32)
            prevu[d:d + TRANCHE_PREVISION] = modele_lgb.predict(X)
        return prevu.astype(float), part_bas
    modele = REGRESSIONS_16[MODELE_RETENU]
    codes = {}
    for v in ("ecart", "gain_dollars", "ltv_courant"):
        if v in modele["variables"]:
            x = v_c[v]
            codes[v] = en_classes(np.where(np.isnan(x), -np.inf, x), CLASSES[v])     # mêmes bornes (C4.a)
    occasion_c = v_c["ecart"] > SEUIL_OCCASION
    if "occasion" in modele["variables"]:
        codes["occasion"] = occasion_c.astype(np.int8)
    for w in modele["variables"]:
        if w in INTERACTIONS and "occasion" in INTERACTIONS[w]:
            autre = [u for u in INTERACTIONS[w] if u != "occasion"][0]
            codes[w] = ((CODES[autre][lignes_ht] == NB_CLASSES[autre] - 1) & occasion_c).astype(np.int8)
    return R.prevoir(modele, msk_ht, codes=codes).astype(float), part_bas


# Contrôle : au choc nul, la prévision est exactement celle du modèle retenu (rien ne bouge).
central, _ = prevoir_choc(0.0, 0.0)
assert np.allclose(central, PREVISIONS[MODELE_RETENU][msk_ht], rtol=0, atol=1e-6), \
    "au choc nul, C16 doit redonner la prévision du modèle retenu"

# --- C16.a et C16.b  Les chocs de taux -------------------------------------------------------------
lignes_16a, lignes_16b = [], []
for choc in CHOCS_TAUX:
    p, part_bas = prevoir_choc(choc, 0.0)
    lignes_16a.append({"choc_pmms_points": choc, "taux_prevu_hors_temps": p.mean(),
                       "rapport_au_scenario_central": p.mean() / central.mean(),
                       "part_lignes_classe_basse_ecart": part_bas,
                       "prets_derniere_date": int(derniere.sum()),
                       "remboursements_prevus_derniere_date": float(p[derniere].sum()),
                       "taux_prevu_derniere_date": p[derniere].mean()})
    for a in np.unique(an_ht):
        d = an_ht == a
        lignes_16b.append({"annee": int(a), "choc_pmms_points": choc, "taux_prevu": p[d].mean(),
                           "rapport_au_scenario_central": p[d].mean() / central[d].mean()})
c16a = pd.DataFrame(lignes_16a).set_index("choc_pmms_points")
c16b = pd.DataFrame(lignes_16b)
print(f"\nC16.a Sensibilité aux taux du marché ({MODELE_RETENU}, non réestimé ; hors temps, taux de Y observé "
      f"{pct(Y[msk_ht].mean(), 2)} ; dernière date d : {int(vers_aaaamm(mois_ht.max()))}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c16a.round(4).to_string())
print("\nC16.b Rapport au scénario central, année par année :")
print(c16b.pivot(index="annee", columns="choc_pmms_points", values="rapport_au_scenario_central").round(3).to_string())
enregistrer_csv(c16a.round(6), "C16a_sensibilite_taux.csv")
enregistrer_csv(c16b.set_index(["annee", "choc_pmms_points"]).round(6), "C16b_sensibilite_taux_par_annee.csv")

# --- C16.c  Le choc sur les prix des logements --------------------------------------------------------
p_prix, _ = prevoir_choc(0.0, CHOC_PRIX)
c16c = pd.DataFrame([{"scenario": nom, "taux_prevu_hors_temps": p.mean(),
                      "rapport_au_scenario_central": p.mean() / central.mean(),
                      "remboursements_prevus_derniere_date": float(p[derniere].sum()),
                      "taux_prevu_derniere_date": p[derniere].mean()}
                     for nom, p in (("central", central), (f"prix {fr(CHOC_PRIX * 100, 0, signe=True)} %", p_prix))]
                    ).set_index("scenario")
c16c["modele_a_le_ltv_courant"] = A_LE_LTV_COURANT
print(f"\nC16.c Sensibilité aux prix des logements ({MODELE_RETENU}, non réestimé ; LTV courant / "
      f"(1 {fr(CHOC_PRIX, 2, signe=True)}), plafonné à {LTV_MAX}) :")
print(c16c.round(4).to_string())
if not A_LE_LTV_COURANT:
    print("     Le modèle retenu n'a pas le LTV courant : le choc sur les prix ne change aucune prévision "
          "(le modèle ne voit pas les prix des logements).")
enregistrer_csv(c16c.round(6), "C16c_sensibilite_prix.csv")

# Figure C16 (couleurs de B19) : bleu = PMMS en baisse, orange = en hausse ; trait plein pour le plus grand
# choc, tirets pour les autres ; noir pour le scénario central ; carrés gris : taux observé.
CHOC_MAX = max(abs(c) for c in CHOCS_TAUX)
fig, ax = plt.subplots(figsize=(9, 4.5))
for choc in CHOCS_TAUX:
    d = c16b[c16b["choc_pmms_points"] == choc]
    couleur = ENCRE if choc == 0 else (BLEU if choc < 0 else ORANGE)
    style = "-" if choc == 0 or abs(choc) == CHOC_MAX else "--"
    ax.plot(d["annee"], d["taux_prevu"], "o", linestyle=style, color=couleur, linewidth=2 if choc == 0 else 1.5,
            markersize=4, label=("scénario central" if choc == 0 else f"PMMS {fr(choc, 1, signe=True)} point"))
annees_ht = np.unique(an_ht)
ax.plot(annees_ht, [Y[msk_ht][an_ht == a].mean() for a in annees_ht], "s:", color=ENCRE_2, linewidth=1.5,
        markersize=5, label="observé")
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_ylim(bottom=0)
ax.set_xticks(annees_ht)
ax.set_ylabel("Taux de Y prévu")
ax.set_title("Sensibilité du taux de remboursement prévu aux taux du marché (hors temps)", loc="left",
             fontsize=11, color=ENCRE)
ax.legend(frameon=False, fontsize=8, loc="best")
fig.text(0.01, -0.03, f"Source : Freddie Mac (extrait Deloitte), FHFA, BLS, PMMS. {MODELE_RETENU}, non réestimé ; le "
         "PMMS est déplacé pour toutes les lignes (écart, gain en dollars et occasion refaits).", fontsize=8,
         color=ENCRE_2)
fig.tight_layout()
fig.savefig(SORTIES / "C16_figure_sensibilite.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc3/C16a_sensibilite_taux.csv, C16b_sensibilite_taux_par_annee.csv, "
      "C16c_sensibilite_prix.csv, C16_figure_sensibilite.png")
# ===========================================================================
# C16.d. EXPORT DU PORTEFEUILLE LIGHTGBM POUR D9.e
# ===========================================================================

print("\nC16.d Export des variables LightGBM pour le bloc 4")

LIGNES_PORTEFEUILLE_C16 = np.flatnonzero(
    mois == mois.max()
)

X_PORTEFEUILLE_C16 = pd.DataFrame(
    matrice_c7(LIGNES_PORTEFEUILLE_C16),
    columns=VARIABLES_C7
)

X_PORTEFEUILLE_C16.insert(
    0,
    "pos",
    pos[LIGNES_PORTEFEUILLE_C16]
)

X_PORTEFEUILLE_C16.insert(
    1,
    "mois_ref",
    mois[LIGNES_PORTEFEUILLE_C16]
)

FICHIER_PORTEFEUILLE_C16 = (
    FICHIERS / "portefeuille_lightgbm_bloc3.parquet"
)

X_PORTEFEUILLE_C16.to_parquet(
    FICHIER_PORTEFEUILLE_C16,
    index=False
)

print(
    f"    Prets exportes : "
    f"{len(X_PORTEFEUILLE_C16):,}"
)

print(
    f"    Variables LightGBM : "
    f"{len(VARIABLES_C7)}"
)

print(f"    -> {FICHIER_PORTEFEUILLE_C16}")

del X_PORTEFEUILLE_C16