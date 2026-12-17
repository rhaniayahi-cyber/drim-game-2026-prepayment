"""
05_bloc4_composite.py — Bloc 4 : un modèle composite utilisable par une banque
(chapitre 5 du rapport)

Les parties, dans l'ordre où elles s'enchaînent. Chaque partie se sert de celles d'avant ; rien
n'est refait plus loin :

  0. Les règles du bloc 4, écrites AVANT le moindre résultat (CETTE PARTIE)
  D0.  Lire les données et les deux modèles du bloc 3 ; contrôles ; mesures de départ
  D1.  L'approche hybride : la régression, corrigée là où LightGBM montre qu'elle se trompe (H25)
  D2.  Les classes de risque : une échelle de notes d'au moins 7 classes
  D3.  Le recalibrage : le niveau recalé sur l'année t − 2, ou sur la moyenne de 5 ans (H26)
  D4.  La marge de prudence
  D5.  Le backtesting du modèle final : feux vert / orange / rouge
  D6.  La matrice livrable : classe de risque × stade de vie × régime de taux (H27)
  D7.  Le modèle de défaut, avec le remboursement comme sortie concurrente (H28)
  D8.  L'exemple IFRS 9 : la perte attendue avec et sans remboursement anticipé
  D9.  Les sensibilités (COVID, prix des logements, écart en classes fixes, taux)
  D10. La synthèse

Population : toute la base, chaque mois de chaque prêt en vie (la même que les blocs 1 à 3).
Entrées : sorties/prets_complets.parquet, sorties/lignes_completes.parquet (01_donnees.py) ;
          donnees/externes/pmms_mensuel.csv (01_donnees.py) ;
          sorties/bloc3/modele_final/ (04_bloc3_credit.py, C13.d) : le modèle retenu au bloc 3 (LightGBM
          profil) et, dans regression/, la régression la mieux classée en C13.a.
Sorties : tableaux (CSV) et figures (PNG) dans sorties/bloc4/, noms commençant par « D0 » à « D10 ».
Paramètres communs : cadre.py. Les mesures, la règle de jugement et le backtesting : regles.py (le MÊME
fichier que les blocs 2 et 3).

------------------------------------------------------------------------------------------------
POURQUOI CE BLOC
------------------------------------------------------------------------------------------------
Les blocs 2 et 3 ont produit des modèles qui CLASSENT bien les prêts. Une banque ne peut pas encore
s'en servir :
  1. le niveau est faux après 2022 : le modèle du bloc 3 prévoit environ 1,46 fois trop de
     remboursements sur le hors temps. La hausse des taux de 2022 a changé le comportement des
     emprunteurs, et un modèle appris sur 2010-2020 ne pouvait pas le voir ;
  2. un score prêt par prêt ne suffit pas : une banque pilote par groupes de prêts, avec une table ;
  3. il manque le lien avec la perte de crédit : le remboursement anticipé raccourcit la vie du prêt,
     donc la période pendant laquelle il peut faire défaut (IFRS 9).
Le bloc 4 répond aussi aux trois questions de Deloitte : le risque de crédit doit-il segmenter le
portefeuille ? l'écart de taux doit-il entrer dans un modèle de défaut ? comment tout cela entre-t-il
dans IFRS 9 ?

À QUOI SERT LE MODÈLE. Un modèle de GESTION (prévoir les flux et la perte attendue), pas un modèle de
fonds propres. Il est point-in-time : sa prévision suit les taux du moment, comme le demande IFRS 9.
Le benchmark par ancienneté est son contraire (une moyenne de long terme) ; le test de rupture du
bloc 2 (B6.f) a montré qu'il casse en 2022.
LE SENS PRUDENT DÉPEND DE L'USAGE :
  - IFRS 9 : plus de remboursements prévus = vie plus courte = perte attendue plus basse. Surestimer
    les remboursements n'est pas prudent : la marge BAISSE le taux prévu ;
  - gestion du risque de taux (ALM) : quand les taux montent, le danger est que les prêts à taux bas
    restent plus longtemps que prévu : la marge MONTE le taux prévu.

------------------------------------------------------------------------------------------------
CE QUI EST REPRIS DES BLOCS 2 ET 3, TEL QUEL
------------------------------------------------------------------------------------------------
  - la cible Y, les lignes, les échantillons (apprentissage 70 % / test 30 % des prêts, 2010-2020 ;
    mise de côté 2021 ; hors temps 2022-2025), la graine : creer_echantillons (regles.py) ;
  - l'écart du mois, l'écart à l'origine, l'occasion (écart > SEUIL_OCCASION) : regles.py ;
  - les mesures, la règle de jugement (version « deux modèles » et version « variable »), les
    coupures, la règle de rang et le backtesting : regles.py ;
  - les deux modèles de départ, NON réestimés : le LightGBM profil (retenu en C13) et la régression
    profil la mieux classée en C13.a. Leurs prévisions sont relues, pas recalculées.

------------------------------------------------------------------------------------------------
LES HYPOTHÈSES DU BLOC 4, ET LEUR SENS ATTENDU (écrits avant les résultats)
------------------------------------------------------------------------------------------------
La numérotation suit celle des blocs 2 et 3.
  H25 l'hybride (régression + corrections ciblées) fait mieux que la régression seule (meilleur) ;
  H26 recaler le niveau rapproche le prévu de l'observé (prévu / observé plus près de 1, erreur de
      calibration plus petite) ;
  H27 la classe de risque doit servir à segmenter : la matrice classe × ancienneté × régime fait mieux
      que la matrice ancienneté × régime (meilleur) ;
  H28 l'écart de taux aide à prévoir le DÉFAUT : écart à l'origine (+) ; écart du mois : sens appris
      sur l'apprentissage (une hausse des taux peut aussi bien enfermer des emprunteurs fragiles que
      signaler un prêt cher au départ).
H25 et H27 comparent deux modèles : effet_deux_modeles (regles.py) sur le test, utilité sur le hors
temps, stabilité année par année. H28 porte sur une variable : la règle « variable » (coefficient,
erreur groupée par prêt).
H26 compare aussi deux modèles, mais un recalage ne change PAS l'ordre des prêts d'une même année (une
constante ajoutée à la log-cote) : l'AUC d'une année ne peut pas monter, et la règle « deux modèles »,
faite pour le classement, ne pourrait jamais le confirmer. H26 est donc jugée sur le NIVEAU, avec la
même structure (effet, utilité, stabilité) :
  erreur de niveau d'un groupe de lignes = |ln(prévu / observé)| ;
  effet    (prêts du test, ANNEES_CHOIX_RECALAGE) : « attendu » si l'erreur de niveau moyenne des années
           ET l'erreur de calibration baissent ; « contraire » si les deux montent ; sinon « non
           significatif » ;
  utilité  (hors temps) : l'erreur de niveau ET l'erreur de calibration baissent ;
  stabilité : l'erreur de niveau baisse au moins ANNEES_STABLES_MIN années du hors temps.

------------------------------------------------------------------------------------------------
LES RÈGLES DE CHAQUE PARTIE (les constantes sont plus bas, en 0)
------------------------------------------------------------------------------------------------
D1  différence en log-cote (LightGBM − régression) sur le test. Les cases de profil : FICO haut ×
    LTV haut × refinancement × occasion × classe d'ancienneté (2 × 2 × 2 × 2 × 3 = 48 cases, tous les
    croisements à la fois : chaque ligne est dans une seule case). Le poids d'une case = |somme de ses
    différences| : c'est la part qu'une correction constante peut reprendre (dans une case où les
    différences s'annulent, une constante ne corrige rien). On garde le plus petit nombre de cases qui
    portent PART_DIFFERENCE du poids total, chacune avec au moins SEUIL_SEGMENT prêts remboursés en
    apprentissage. Une correction par case, estimée sur l'apprentissage, la régression du bloc 3 restant
    fixée (en décalage : chaque correction s'ajoute à sa log-cote). Gardé s'il bat la régression en
    prévision ET en calibration sur le TEST ; H25 jugée ensuite.
D2  NB_PARTS_SCORE parts du score final sur l'apprentissage ; fusion des parts voisines tant que : le
    taux ne monte pas, ou une classe a moins de SEUIL_SEGMENT prêts remboursés, ou les intervalles à
    NIVEAU_INTERVALLE de deux voisines se chevauchent (corrigés du facteur de groupement). Moins de
    MIN_CLASSES_RISQUE classes : écrit comme un résultat, rien n'est forcé.
D3  trois recalages pour l'année t, tous sur des lignes dont Y est connu au début de t :
      t − 2 global     : une constante ajoutée à la log-cote, pour que le taux prévu moyen de l'année
                         t − DECALAGE_RECALAGE soit égal à son taux observé (toutes les lignes de cette
                         année ; t − 2 est la dernière année dont Y est connu au début de t) ;
      t − 2 par classe : la même chose, une constante par classe de risque (une classe sans
                         remboursement en t − 2 prend la constante globale) ;
      moyenne 5 ans    : chaque classe prend son taux observé moyen sur les ANNEES_HISTORIQUE années
                         t − 6 à t − 2 (through-the-cycle).
    Choix sur les PRÊTS DU TEST des années ANNEES_CHOIX_RECALAGE (2016 à 2020 : la moyenne de 5 ans y
    est complète, la base commençant en 2010), règle de rang des blocs 2 et 3 (classer_candidats) ;
    jamais sur le hors temps. Le modèle est l'hybride appris sur 2010-2020, pas refait par coupure.
    Le recalage choisi n'est GARDÉ que si son effet (H26) sur les prêts du test des années du choix est
    « attendu » : une décision prise sur les seules années d'avant 2022. Sinon, le modèle reste sans
    recalage pour D4 à D8. (Règle ajoutée après D3.c, avant D4 : le plan ne disait pas quoi faire d'un
    recalage rejeté.)
D4  marge = la plus grande des erreurs |ln(prévu / observé)| du modèle retenu (recalé si le recalage
    est gardé, sinon brut), sur les prêts du test des ANNEES_MARGE (2021 exclue : son Y regarde jusqu'en
    2022). IFRS 9 : taux × exp(− marge) ; ALM : taux × exp(+ marge), plafonné à 1.
D5  les feux de regles.py (backtest, facteur_de_groupement, facteur mesuré sur le test comme en C15), par
    année et par classe de risque du hors temps, pour trois versions : sans marge, IFRS 9, ALM. Le feu
    teste « prévu = observé » dans les deux sens ; une version avec marge s'écarte EXPRÈS de l'observé.
    Lecture selon l'usage : feu vert = conforme ; sinon prudent si l'écart va dans le sens de l'usage
    (IFRS 9 : prévu sous l'observé ; ALM : prévu au-dessus), NON prudent sinon. Une classe sous
    SEUIL_SEGMENT prêts remboursés dans le hors temps est affichée, pas comptée.
D6  cases = classe de risque × classe d'ancienneté × régime de taux (occasion si écart > SEUIL_OCCASION ;
    verrouillé si écart < SEUIL_VERROUILLE ; neutre entre les deux). Une case sous SEUIL_SEGMENT prêts
    remboursés (apprentissage) est fusionnée avec sa voisine de classe de risque (même ancienneté, même
    régime) dont le taux est le plus proche ; la plus petite d'abord, jusqu'à ce qu'aucune ne soit sous
    le seuil (ou qu'il ne reste qu'une case dans son ancienneté et son régime : signalée « trop petite »).
    Deux taux par case :
      - le taux de la TABLE : le taux observé de la case sur l'apprentissage. C'est la matrice employée
        comme modèle (chaque ligne reçoit le taux de sa case) : H27 compare cette table à la même table
        sans la classe de risque (ancienneté × régime), règle « deux modèles » ;
      - le taux du MODÈLE dans la case : la moyenne des taux prévus de ses lignes (sans marge, IFRS 9,
        ALM), sur le hors temps ; c'est ce que la banque lirait pour son portefeuille du moment.
    Case stable : son taux observé, chaque année du hors temps, reste dans BORNES_NIVEAU fois son taux
    observé sur tout le hors temps, au moins ANNEES_STABLES_MIN années.
D7  Y défaut = défaut entre d + 1 et d + 12 ; un remboursement anticipé est une sortie concurrente
    (Y défaut = 0). Défauts COVID (DEBUT_COVID à FIN_COVID) : lignes retirées dans la version
    principale, gardées en sensibilité. Au moins MIN_DEFAUTS_APP défauts en apprentissage, sinon pas de
    modèle et H28 « non démontrée » ; une année du hors temps sous MIN_DEFAUTS_ANNEE défauts ne compte
    pas dans la stabilité.
    Précisions écrites avant de lancer D7 (le plan ne les fixait pas) :
      - la régression sur classes des blocs 2 et 3 (Regressions, regles.py), estimée sur l'apprentissage.
        Le modèle de base est le PROFIL : FICO (TRANCHES_FICO), LTV à l'origine (TRANCHES_LTV), DTI
        (TRANCHES_DTI), objet du prêt (achat / refinancement avec retrait / sans retrait) et ancienneté
        (classes de la régression du bloc 3). Une valeur manquante a sa propre classe. Les bornes sont
        des tranches fixées d'avance : la règle de découpage des blocs 2 et 3 (ECART_MIN = 0,5 point de
        taux de Y entre deux classes) est faite pour un taux de 10 % et réunirait tout pour un taux de
        défaut de quelques dixièmes de point. L'écart et l'écart à l'origine gardent les classes de la
        régression du bloc 3 ;
      - H28 a deux parties, chacune jugée par la règle « variable » (juger_variable) :
          H28.a écart à l'origine, sens +, ajouté au profil ;
          H28.b écart du mois, sens appris sur l'apprentissage (écrit avant le jugement, comme H11 du
                bloc 3), ajouté au profil + écart à l'origine (le contrôle, comme aux blocs 2 et 3) ;
        H28 prend le meilleur des deux verdicts (même règle que H6 au bloc 2) ;
      - stabilité : sens attendu au moins ANNEES_STABLES_MIN années parmi les années du hors temps qui
        comptent ; s'il en reste moins, toutes celles qui comptent ;
      - le modèle de défaut gardé pour D8 : le profil, plus l'écart à l'origine si H28.a a un effet
        « attendu » sur l'apprentissage ET améliore la prévision du TEST ; plus l'écart du mois (avec
        l'écart à l'origine) si H28.b passe les mêmes deux conditions. Décision prise sans le hors temps ;
      - sensibilité COVID : le même modèle, réestimé en gardant les défauts COVID (Y défaut = 1).
D8  perte attendue = somme sur les années k de S(k − 1) × PD(k) × LGD(k) × EAD(k) × actualisation ;
    S(k) = S(k − 1) × (1 − remboursement(k) − PD(k)) ; arrêt à l'échéance ; EAD = solde théorique ;
    actualisation au taux du contrat. Scénarios POIDS_SCENARIOS. LGD par tranche de LTV courant
    (LGD_PAR_LTV), sensibilité FACTEURS_LGD. Étape 2 si PD à 12 mois ≥ MULTIPLE_ETAPE_2 × PD à l'octroi
    (celle de la première ligne du prêt).
    Règle ajoutée après D7, avant D8 (D7 a montré une PD du hors temps environ deux fois trop basse, le
    sens NON prudent pour IFRS 9) : la PD reçoit une marge, comme le remboursement en D4. Marge de PD =
    la plus grande erreur |ln(PD prévue / taux observé)| du modèle de défaut gardé, sur les prêts du test
    des années 2016 à 2019 (les années de D4 sans 2020 : les défauts COVID retirés y rendent le taux
    observé artificiellement bas). PD IFRS 9 = PD × exp(+ marge), plafonnée à 1.
    Précisions écrites avant de lancer D8 (le plan ne les fixait pas) :
      - le portefeuille : tous les prêts en vie à la dernière date d de la base ; chaque prêt est projeté
        année par année, k = 1, 2… jusqu'à son échéance (mensualités restantes / 12, arrondi au-dessus) ;
      - remboursement(k) : le taux IFRS 9 de D4 à la date d (k = 1, scénario central), multiplié par le
        rapport des taux de table de D6 (sa classe de risque, la classe d'ancienneté de l'année k, le
        régime du scénario) au taux de table de sa case à la date d. Le scénario change le PMMS, donc
        l'écart (écart − choc), donc le régime, et rien d'autre ; le PMMS du scénario reste le même toute
        la vie du prêt. Remboursement(k) + PD(k) plafonné à 1 ;
      - PD(k) : le modèle de défaut de D7 à l'ancienneté de l'année k (le reste du profil ne bouge pas),
        avec la marge de PD. Le modèle n'a pas l'écart du mois : la PD ne dépend pas du scénario ;
      - EAD(k) = solde théorique au début de l'année k ; LGD(k) : LGD_PAR_LTV au LTV courant de l'année k
        = EAD(k) / valeur du bien à la date d (valeur à l'origine × prix FHFA de l'État à la date d / prix
        à l'origine, même publication qu'au bloc 3) ; les prix ne sont pas projetés. État sans prix FHFA :
        le prix ne bouge pas depuis l'origine ; LTV à l'origine inconnu : la LGD la plus haute (prudent) ;
      - actualisation au milieu de l'année k : (1 + taux du contrat / 1 200) ^ (− (12 k − 6)) ;
      - « sans remboursement anticipé » : le même calcul avec remboursement(k) = 0 ;
      - perte comptabilisée : 12 mois (k = 1) en étape 1, vie entière en étape 2 ; pondération des
        scénarios POIDS_SCENARIOS.
D9  sans les défauts COVID côté remboursement ; choc des prix CHOC_PRIX ; écart en classes fixes de
    PAS_ECART_FIXE point entre − BORNE_ECART_FIXE et + BORNE_ECART_FIXE ; chocs de taux CHOCS_TAUX.
    Aucune sensibilité ne change le modèle principal.
    Précisions et un changement, écrits avant de lancer D9 :
      - COVID : les corrections de D1 réestimées sans les lignes dont la fenêtre contient un défaut COVID
        (mêmes cases ; la régression du bloc 3, apprise avec ces lignes, ne change pas) ;
      - CHANGEMENT (décidé après D8, avant D9) : le plan disait « LightGBM avec le LTV courant ». Ce
        LightGBM n'existe pas (celui du bloc 3 n'a pas le LTV courant) et le modèle du bloc 4 est
        l'hybride. Le choc des prix porte donc sur la perte de D8 : prix des logements × (1 + CHOC_PRIX) à
        la date du portefeuille, LTV courant et LGD refaits, perte refaite ;
      - écart en classes fixes : taux de remboursement observé (apprentissage, hors temps) et prévu (hors
        temps) par classe fixe d'écart, pour voir si la forme du modèle tient sans les classes apprises ;
      - chocs de taux : l'hybride recalculé sur le portefeuille avec l'écart − choc (ses classes d'écart et
        de gain en dollars, et la case d'occasion de D1), avec la marge IFRS 9 ; perte de D8 refaite avec
        ce taux de départ.

------------------------------------------------------------------------------------------------
LIMITES CONNUES D'AVANCE
------------------------------------------------------------------------------------------------
  - la base ne donne ni les pertes ni les retards de paiement mois par mois : la LGD vient de la base
    LGD du cours (prêts européens, on en reprend la FORME, pas les chiffres), et le passage en étape 2
    ne repose que sur la PD ;
  - D1 ne réestime pas la régression du bloc 3 : les corrections s'ajoutent à sa log-cote ;
  - D3 et D4 sont lus sur des années que l'hybride a vues (sur d'autres prêts) : l'erreur de niveau y
    est plus petite qu'en vrai hors période, la marge de D4 est donc plutôt trop petite ;
  - les poids des scénarios, le seuil d'étape 2 et la table de LGD sont des conventions.
"""

import ast
import json
import os
import re
import sys

# LightGBM a besoin d'OpenMP (« libomp ») : même relance que les blocs 2 et 3 si la bibliothèque manque.
try:
    import lightgbm as lgb
except OSError:
    if os.environ.get("DRIM_RELANCE") == "1":
        raise
    import sklearn
    os.execve(sys.executable, [sys.executable] + sys.argv,
              dict(os.environ, DRIM_RELANCE="1",
                   DYLD_LIBRARY_PATH=os.path.join(os.path.dirname(sklearn.__file__), ".dylibs")))

import numpy as np
import pandas as pd

from scipy import sparse, stats
from scipy.special import expit, logit

from cadre import (SORTIES as FICHIERS, BORNES_NIVEAU, DEBUT_COVID, FIN_COVID, SEUIL_SEGMENT,
                   CLASSES_ANCIENNETE, TRANCHES_FICO, TRANCHES_LTV, TRANCHES_DTI, HORIZON, vers_numero,
                   vers_aaaamm, mois_origination, EXTERNES, LTV_MAX,
                   DEBUT_HORS_TEMPS, nombre, style_figures, enregistrer_csv as _enregistrer)
from regles import (pct, fr, SEUIL_OCCASION, CHOCS_TAUX, ANNEES_STABLES_MIN, mesures, creer_echantillons,
                    textes_periodes, courbe_pmms, ecart_retarde, ecart_a_l_origine, NOMS_CODES_ECHANTILLON,
                    Z_5_POUR_CENT, gains, prevision_amelioree, prevision_et_calibration, effet_deux_modeles,
                    verdict_hypothese, numero_de_part, facteur_de_groupement, psi, lecture_psi,
                    classer_candidats, backtest, TEXTE_NIVEAU, en_classes, Regressions, ORDRE_VERDICTS,
                    effet_variable)

style_figures()

# Lancer partie par partie : « python3 05_bloc4_composite.py D3 » s'arrête à la fin de D3 (tout ce qui
# est avant est refait, rien après). Sans argument, le script va jusqu'au bout.
PARTIES = [f"D{n}" for n in range(0, 11)]
ARRET = sys.argv[1].upper() if len(sys.argv) > 1 else None
if ARRET is not None and ARRET not in PARTIES:
    sys.exit(f"Argument inconnu : {sys.argv[1]} (attendu : D0 à D10)")


def arreter_apres(partie):
    """Arrête le script à la fin de `partie` si c'est celle demandée en argument."""
    if partie == ARRET:
        print(f"\nArrêt demandé à la fin de {partie}.")
        sys.exit(0)


# ---------------------------------------------------------------------------
# 0. Les constantes du bloc 4 (écrites avant tout résultat ; texte : en tête du script)
# ---------------------------------------------------------------------------
# D1 : la part de la différence LightGBM − régression que les corrections doivent couvrir.
PART_DIFFERENCE = 0.80
# D2 : l'échelle de notes.
NB_PARTS_SCORE = 20              # parts de départ du score, sur l'apprentissage
MIN_CLASSES_RISQUE = 7           # en dessous : écrit comme un résultat
NIVEAU_INTERVALLE = 0.95         # intervalles des taux de deux classes voisines
# D3 : le recalage.
DECALAGE_RECALAGE = 2            # année t prévue avec l'année t − 2 (la dernière dont Y est connu)
ANNEES_HISTORIQUE = 5            # moyenne historique : t − 6 à t − 2
ANNEE_HT = DEBUT_HORS_TEMPS // 100
ANNEE_PREMIERE_DONNEE = 2010   # la base commence en 2010 (vérifié en D3)
# Années de test du choix : la moyenne de 5 ans (t − 6 à t − 2) doit être complète, donc t − 6 ≥ 2010 ;
# la dernière est 2020 (2021 est mise de côté, son Y regarde jusqu'en 2022). D'où 2016 à 2020.
ANNEES_CHOIX_RECALAGE = list(range(ANNEE_PREMIERE_DONNEE + ANNEES_HISTORIQUE + 1, ANNEE_HT - 1))
# D4 : la marge, mesurée sur les mêmes années (2021 exclue, son Y regarde jusqu'en 2022).
ANNEES_MARGE = ANNEES_CHOIX_RECALAGE
# D6 : le régime de taux. Verrouillé : le même seuil que l'occasion, de l'autre côté.
SEUIL_VERROUILLE = -SEUIL_OCCASION
# D7 : le défaut est rare.
MIN_DEFAUTS_APP = 1000
MIN_DEFAUTS_ANNEE = 100
# D8 : IFRS 9.
POIDS_SCENARIOS = {"central (PMMS inchangé)": (0.0, 0.50),     # nom : (choc du PMMS en points, poids)
                   "PMMS − 1 point": (-1.0, 0.25),
                   "PMMS + 1 point": (1.0, 0.25)}
MULTIPLE_ETAPE_2 = 2.0
# LGD des prêts GARANTIS de la base LGD du cours (2 545 défauts, 2009-2020), par tranche de LTV courant
# (%, tranches fermées à droite) : la perte monte quand la dette dépasse la valeur du bien.
LGD_PAR_LTV = ([0, 50, 80, 100, 120, np.inf], [0.028, 0.069, 0.201, 0.237, 0.315])
FACTEURS_LGD = (0.5, 2.0)
# D9 : les sensibilités.
CHOC_PRIX = -0.10
PAS_ECART_FIXE = 0.25
BORNE_ECART_FIXE = 3.0

assert abs(sum(p for _, p in POIDS_SCENARIOS.values()) - 1) < 1e-12, "les poids des scénarios font 100 %"
assert len(LGD_PAR_LTV[0]) == len(LGD_PAR_LTV[1]) + 1
assert all(np.diff(LGD_PAR_LTV[1]) > 0), "la LGD monte avec le LTV"
assert set(c for c, _ in POIDS_SCENARIOS.values()) <= set(CHOCS_TAUX), "scénarios = chocs de D9"
assert DEBUT_COVID < FIN_COVID and ANNEES_STABLES_MIN >= 1 and BORNES_NIVEAU[0] < 1 < BORNES_NIVEAU[1]


# ---------------------------------------------------------------------------
# 0.b  Chemins
# ---------------------------------------------------------------------------
SORTIES = FICHIERS / "bloc4"
SORTIES.mkdir(parents=True, exist_ok=True)
DOSSIER_BLOC3 = FICHIERS / "bloc3"
DOSSIER_FINAL = DOSSIER_BLOC3 / "modele_final"
DOSSIER_REGRESSION = DOSSIER_FINAL / "regression"
# Le dossier ne garde que les sorties de CE passage (même règle qu'aux blocs 2 et 3) : on efface les
# fichiers « D….csv » et « D….png » des parties que ce lancement refait (jusqu'à l'arrêt demandé).
DERNIERE_PARTIE = int(ARRET[1:]) if ARRET is not None else 10
for ancien in list(SORTIES.glob("D*.csv")) + list(SORTIES.glob("D*.png")):
    numero = re.match(r"D(\d+)", ancien.name)
    if numero is not None and int(numero.group(1)) <= DERNIERE_PARTIE:
        ancien.unlink()


def enregistrer_csv(tableau, nom):
    """Enregistre un tableau du bloc 4 dans sorties/bloc4/ (format commun de cadre.py)."""
    _enregistrer(tableau, SORTIES / nom)


# ===========================================================================
# D0. LIRE LES DONNÉES ET LES DEUX MODÈLES DU BLOC 3
# ===========================================================================
# Le bloc 4 part des deux modèles du bloc 3, tels qu'ils ont été appris : rien n'est réestimé ici.
#   D0.a les données (prêts, lignes, échantillons) et l'écart, par les fonctions des blocs 2 et 3 ;
#   D0.b les deux modèles : leurs fiches, leurs fichiers et les contrôles (qui arrêtent le script s'ils
#        échouent) ;
#   D0.c les mesures de départ des deux modèles, sur le test et le hors temps, comparées à celles que le
#        bloc 3 a écrites (C14a) : on relit bien les mêmes prévisions.

# --- D0.a  Les données ----------------------------------------------------------------------------
# prets  : une ligne par PRÊT (ligne i = prêt de position i) ;
# lignes : une ligne par prêt × mois d, dans l'ordre de lignes_completes.parquet (le même que les
#          prévisions du bloc 3).
COLONNES_PRETS = ["pos", "original_interest_rate_", "duree_pmms", "first_payment_date_", "generation",
                  "classic_fico_", "original_loan_to_value_ltv_", "loan_purpose_"]   # les 3 dernières : D1
prets = pd.read_parquet(FICHIERS / "prets_complets.parquet", columns=COLONNES_PRETS)
assert (prets["pos"].to_numpy() == np.arange(len(prets))).all()
lignes = pd.read_parquet(FICHIERS / "lignes_completes.parquet",
                         columns=["pos", "mois_ref", "anciennete", "Y"])
pos = lignes["pos"].to_numpy()                     # position du prêt de chaque ligne
mois = lignes["mois_ref"].to_numpy()               # date d, en numéro de mois
anciennete = lignes["anciennete"].to_numpy()       # âge du prêt à la date d (1 = premier paiement)
Y = lignes["Y"].to_numpy()
del lignes
nouveau_pret = np.r_[True, np.diff(pos) != 0]      # True sur la première ligne de chaque prêt
assert (np.diff(pos) >= 0).all() and ((np.diff(anciennete) == 1) | nouveau_pret[1:]).all()

# Les échantillons : la même fonction et la même graine qu'aux blocs 2 et 3.
pret_apprentissage, echantillon, _ = creer_echantillons(prets["generation"].to_numpy(), pos, mois)
ANNEE_DEBUT, ANNEE_FIN, ANNEE_MISE, ANNEE_HT_DONNEES, APP_TEXTE, MISE_TEXTE, HT_TEXTE = textes_periodes(mois)
assert ANNEE_HT_DONNEES == ANNEE_HT
MASQUES = {"apprentissage": echantillon == 0, "test": echantillon == 1, "hors temps": echantillon == 3}
annee_ligne = mois // 12                           # année de la date d (numéro de mois // 12)

# L'écart du mois et l'écart à l'origine : la définition des blocs 2 et 3 (regles.py). Ils servent au
# régime de taux (D1, D6), au modèle de défaut (D7) et aux scénarios (D8).
pmms, BASE, PMMS = courbe_pmms()
taux_contrat = prets["original_interest_rate_"].to_numpy(dtype=float)
quinze_ans_ligne = (prets["duree_pmms"].to_numpy() == 15)[pos]
ecart = ecart_retarde(taux_contrat[pos], mois, 0, quinze_ans_ligne, BASE, PMMS).astype(np.float32)
ecart_origine = ecart_a_l_origine(taux_contrat, prets["duree_pmms"].to_numpy(),
                                  prets["first_payment_date_"], BASE, PMMS)[0][pos].astype(np.float32)
del pmms, quinze_ans_ligne

resume_ech = pd.DataFrame({
    "lignes": np.bincount(echantillon, minlength=4),
    "prets": [len(np.unique(pos[echantillon == k])) for k in range(4)],
    "taux_Y": np.bincount(echantillon, weights=Y, minlength=4) / np.bincount(echantillon, minlength=4),
}, index=[NOMS_CODES_ECHANTILLON[k] for k in range(4)])
print(f"D0.a Population : {nombre(len(prets))} prêts, {nombre(len(Y))} lignes prêt × mois, "
      f"Y = {pct(Y.mean())}")
print("     Échantillons (les mêmes qu'aux blocs 2 et 3) :")
print(resume_ech.round(4).to_string())

# --- D0.b  Les deux modèles du bloc 3 ---------------------------------------------------------------
# Le modèle retenu en C13 (LightGBM profil) et la régression la mieux classée en C13.a. Pour chacun :
# la fiche (nom, variables, chiffres du choix) et les prévisions ligne par ligne.
with open(DOSSIER_FINAL / "fiche.json", encoding="utf-8") as f:
    FICHE_LGB = json.load(f)
with open(DOSSIER_REGRESSION / "fiche.json", encoding="utf-8") as f:
    FICHE_REG = json.load(f)
NOM_LGB = FICHE_LGB["modele_retenu"]
NOM_REG = FICHE_REG["modele"]
assert FICHE_LGB["type"] == "LightGBM", "le bloc 4 attend un LightGBM comme modèle retenu du bloc 3"
assert FICHE_REG["type"] == "régression sur classes"
assert FICHE_LGB["meilleure_regression"]["modele"] == NOM_REG, "les deux fiches viennent du même lancement"


def lire_previsions(dossier, garder_mise):
    """Les prévisions d'un modèle du bloc 3, contrôlées contre les lignes et les échantillons relus ici :
    même ordre de lignes, mêmes dates, mêmes échantillons, même Y. Renvoie le taux prévu (float32).
    garder_mise : garder la prévision de la mise de côté (2021) au lieu de la mettre à vide."""
    p = pd.read_parquet(dossier / "previsions.parquet")
    assert len(p) == len(Y), f"{dossier.name} : nombre de lignes différent"
    for colonne, attendu in (("pos", pos), ("mois_ref", mois), ("echantillon", echantillon), ("Y", Y)):
        assert (p[colonne].to_numpy() == attendu).all(), f"{dossier.name} : colonne {colonne} différente"
    prevu = p["prevu"].to_numpy(dtype=np.float32, copy=True)    # une copie : le tableau lu est en lecture seule
    # Prévu partout hors de la mise de côté, et strictement entre 0 et 1. Sur la mise de côté, le bloc 3
    # laisse le LightGBM vide mais prévoit la régression (elle est calculée sur toutes les lignes).
    # La mise de côté ne sert JAMAIS à juger un modèle. Mais la prévision de la régression y sert au
    # recalage (D3) : pour prévoir 2023, on recale sur 2021, dont le Y est connu fin 2022. On la garde donc
    # pour la régression (et l'hybride, qui en découle) ; elle reste vide pour LightGBM.
    mise = echantillon == 2
    assert not np.isnan(prevu[~mise]).any(), f"{dossier.name} : prévisions manquantes hors de la mise de côté"
    if garder_mise:
        assert not np.isnan(prevu[mise]).any(), f"{dossier.name} : prévisions manquantes sur la mise de côté"
        assert ((prevu > 0) & (prevu < 1)).all(), f"{dossier.name} : taux hors de ]0 ; 1["
    else:
        assert ((prevu[~mise] > 0) & (prevu[~mise] < 1)).all(), f"{dossier.name} : taux hors de ]0 ; 1["
        prevu[mise] = np.nan
    return prevu


PREVU_LGB = lire_previsions(DOSSIER_FINAL, garder_mise=False)
PREVU_REG = lire_previsions(DOSSIER_REGRESSION, garder_mise=True)

# Le LightGBM se relit (il servira en D9) : même nombre d'arbres que sa fiche.
MODELE_LGB = lgb.Booster(model_file=str(DOSSIER_FINAL / "modele_lightgbm.txt"))
assert MODELE_LGB.num_trees() == FICHE_LGB["lightgbm"]["arbres"], "LightGBM : nombre d'arbres différent"
VARIABLES_LGB = [v["code"] for v in FICHE_LGB["variables"]]
assert MODELE_LGB.num_feature() == len(VARIABLES_LGB)

# La régression : ses coefficients (une ligne par colonne : (variable, classe)) et les bornes des classes
# de ses variables continues. Lus à la française (cadre.py : « ; » et virgule décimale).
coefficients = pd.read_csv(DOSSIER_REGRESSION / "coefficients.csv", sep=";", decimal=",", encoding="utf-8-sig")
COEFS_REG = pd.Series(coefficients["coefficient"].to_numpy(dtype=float),
                      index=pd.MultiIndex.from_tuples([ast.literal_eval(c) for c in coefficients["colonne"]],
                                                      names=["variable", "classe"]))
classes = pd.read_csv(DOSSIER_REGRESSION / "classes.csv", sep=";", encoding="utf-8-sig", dtype=str)
BORNES_REG = {r.variable: np.array([float(b.replace(",", ".")) for b in r.bornes.split(" ; ")])
              for r in classes.itertuples()}
VARIABLES_REG = [v["code"] for v in FICHE_REG["variables"]]
assert ("constante", 0) in COEFS_REG.index
assert set(COEFS_REG.index.get_level_values("variable")) - {"constante"} <= set(VARIABLES_REG), \
    "chaque coefficient appartient à une variable de la fiche"
assert all(np.all(np.diff(b) > 0) for b in BORNES_REG.values()), "bornes croissantes"
del coefficients, classes

fiches_d0 = pd.DataFrame([
    {"role_au_bloc_4": "modèle précis (trouve les corrections, D1)", "modele": NOM_LGB, "type": FICHE_LGB["type"],
     "rang_dans_C13a": FICHE_LGB["rang_dans_c13a"], "variables": len(VARIABLES_LGB),
     "parametres": f"{MODELE_LGB.num_trees()} arbres"},
    {"role_au_bloc_4": "modèle lisible (base de l'hybride, D1)", "modele": NOM_REG, "type": FICHE_REG["type"],
     "rang_dans_C13a": FICHE_REG["rang_dans_c13a"], "variables": len(VARIABLES_REG),
     "parametres": f"{len(COEFS_REG)} coefficients"},
]).set_index("role_au_bloc_4")
print("\nD0.b Les deux modèles du bloc 3 (relus, non réestimés ; tous les contrôles sont passés) :")
with pd.option_context("display.width", 250, "display.max_colwidth", 70):
    print(fiches_d0.to_string())

# --- D0.c  Les mesures de départ ----------------------------------------------------------------------
# Les mesures des blocs 2 et 3 (mesures, regles.py), sur le test et sur le hors temps. Elles doivent être
# celles que le bloc 3 a écrites en C14a, sinon les fichiers relus ne sont pas ceux du bloc 3 (arrêt).
MESURES_D0 = ["auc", "gini", "brier", "log_loss", "prevu_sur_observe", "erreur_calibration"]
c14a = pd.read_csv(DOSSIER_BLOC3 / "C14a_synthese.csv", sep=";", decimal=",", encoding="utf-8-sig",
                   index_col="modele")
lignes_d0 = []
for nom, prevu in ((NOM_REG, PREVU_REG), (NOM_LGB, PREVU_LGB)):
    for ech, suffixe in (("test", "test"), ("hors temps", "hors_temps")):
        m = MASQUES[ech]
        r = mesures(prevu[m], Y[m])
        for c in MESURES_D0:
            ecrit = float(c14a.loc[nom, f"{c}_{suffixe}"])
            assert abs(r[c] - ecrit) < 1e-4, f"{nom}, {ech}, {c} : {r[c]} ici, {ecrit} en C14a"
        lignes_d0.append({"modele": nom, "echantillon": ech, "lignes": r["lignes"],
                          "taux_Y_observe": r["taux_Y_observe"], "taux_Y_prevu": r["taux_Y_prevu"],
                          **{c: r[c] for c in MESURES_D0}})
d0c = pd.DataFrame(lignes_d0).set_index(["modele", "echantillon"])
print("\nD0.c Mesures de départ (identiques à C14a du bloc 3) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(d0c.round(4).to_string())
print(f"     Niveau sur le hors temps : régression × {fr(d0c.loc[(NOM_REG, 'hors temps'), 'prevu_sur_observe'], 2)}, "
      f"LightGBM × {fr(d0c.loc[(NOM_LGB, 'hors temps'), 'prevu_sur_observe'], 2)} "
      f"(bon niveau : entre {fr(BORNES_NIVEAU[0], 2)} et {fr(BORNES_NIVEAU[1], 2)})")
enregistrer_csv(fiches_d0, "D0b_modeles_du_bloc3.csv")
enregistrer_csv(d0c.round(6), "D0c_mesures_de_depart.csv")
print("    -> sorties/bloc4/D0b_modeles_du_bloc3.csv, D0c_mesures_de_depart.csv")


arreter_apres("D0")


# ===========================================================================
# D1. L'APPROCHE HYBRIDE (H25)
# ===========================================================================
# La régression est lisible (un coefficient par classe), mais classe moins bien que LightGBM, surtout
# après 2022 (D0.c : AUC hors temps 0,53 contre 0,63). Une banque doit pouvoir expliquer chaque
# prévision : on garde la régression comme base, et on ne la corrige que là où LightGBM montre qu'elle se
# trompe. LightGBM sert seulement à TROUVER où corriger ; le modèle final reste une régression.
#   D1.a la différence des deux modèles, ligne par ligne, sur le test ;
#   D1.b les 48 cases de profil et le poids de chacune ;
#   D1.c les cases retenues (le plus petit nombre qui porte PART_DIFFERENCE du poids) ;
#   D1.d une correction par case retenue, estimée sur l'apprentissage ;
#   D1.e les mesures des trois modèles (régression, LightGBM, hybride) ;
#   D1.f la règle « gardé ou non » (test) et le verdict de H25 (règle « deux modèles ») ;
#   D1.g le score final, qui passe à D2.
NOM_HYB = "hybride (régression profil + corrections)"

# --- D1.a  La différence, en log-cote --------------------------------------------------------------
# La log-cote est l'échelle de la régression : une correction s'y ajoute simplement. La différence ne
# regarde pas Y : la chercher sur le test ne donne aucune information sur le résultat.
LOGIT_REG = logit(PREVU_REG.astype(np.float64))
difference = logit(PREVU_LGB.astype(np.float64)) - LOGIT_REG     # NaN sur la mise de côté (LightGBM vide)
test = MASQUES["test"]
print(f"\nD1.a Différence LightGBM − régression, en log-cote, sur le test : moyenne "
      f"{fr(np.mean(difference[test]), 3, signe=True)}, moyenne des valeurs absolues "
      f"{fr(np.mean(np.abs(difference[test])), 3)}")

# --- D1.b  Les cases de profil --------------------------------------------------------------------
# Les indicateurs des blocs 2 et 3, avec leurs seuils d'octroi (cadre.py) :
#   FICO haut : FICO ≥ 740 (TRANCHES_FICO) ; LTV haut : LTV > 80 (TRANCHES_LTV) ; refinancement : N, C
#   ou R (loan_purpose_) ; occasion : écart du mois > SEUIL_OCCASION ; ancienneté : les trois classes de
#   CLASSES_ANCIENNETE. Un manquant compte comme « non » (comme les segments de C14.e du bloc 3).
FICO_HAUT = TRANCHES_FICO[0][3]                  # 740 (tranches fermées à gauche)
LTV_HAUT = TRANCHES_LTV[0][2]                    # 80  (tranches fermées à droite)
fico_haut = (prets["classic_fico_"].to_numpy(dtype=float) >= FICO_HAUT)[pos]       # NaN >= 740 : False
ltv_haut = (prets["original_loan_to_value_ltv_"].to_numpy(dtype=float) > LTV_HAUT)[pos]
refi = prets["loan_purpose_"].isin(["N", "C", "R"]).to_numpy()[pos]
occasion = ecart > SEUIL_OCCASION
BORNES_ANC, NOMS_ANC = CLASSES_ANCIENNETE
classe_anc = (np.digitize(anciennete, BORNES_ANC[1:-1], right=True)).astype(np.int8)   # 0, 1, 2
assert classe_anc.min() == 0 and classe_anc.max() == len(NOMS_ANC) - 1
NB_ANC = len(NOMS_ANC)
NB_CASES = 2 * 2 * 2 * 2 * NB_ANC
case = ((((fico_haut.astype(np.int16) * 2 + ltv_haut) * 2 + refi) * 2 + occasion) * NB_ANC
        + classe_anc).astype(np.int16)
del fico_haut, ltv_haut, refi


def nom_case(c):
    """Le nom lisible d'une case (l'inverse du calcul de `case`)."""
    anc, reste = c % NB_ANC, c // NB_ANC
    occ, reste = reste % 2, reste // 2
    rf, reste = reste % 2, reste // 2
    lt, fi = reste % 2, reste // 2
    oui = lambda b, texte: texte if b else f"pas {texte}"   # noqa: E731
    return (f"{oui(fi, 'FICO haut')} ; {oui(lt, 'LTV haut')} ; {'refinancement' if rf else 'achat'} ; "
            f"{oui(occ, 'occasion')} ; {NOMS_ANC[anc]}")


def prets_rembourses(groupe, nb, masque):
    """Nombre de prêts DISTINCTS avec au moins une ligne Y = 1, par groupe (case de profil en D1, classe
    de risque en D2, case de la matrice en D6), parmi les lignes du masque (la règle d'un segment des
    blocs 2 et 3 : on compte des prêts, pas des lignes ; un prêt qui rembourse a jusqu'à 12 lignes Y = 1)."""
    m = masque & (Y == 1)
    paires = np.unique(groupe[m].astype(np.int64) * len(prets) + pos[m])
    return np.bincount(paires // len(prets), minlength=nb)


somme_diff = np.bincount(case[test], weights=difference[test], minlength=NB_CASES)
d1b = pd.DataFrame({
    "case": [nom_case(c) for c in range(NB_CASES)],
    "lignes_test": np.bincount(case[test], minlength=NB_CASES),
    "difference_moyenne": somme_diff / np.maximum(np.bincount(case[test], minlength=NB_CASES), 1),
    "somme_differences": somme_diff,
    "poids": np.abs(somme_diff),
    "somme_valeurs_absolues": np.bincount(case[test], weights=np.abs(difference[test]), minlength=NB_CASES),
    "prets_rembourses_apprentissage": prets_rembourses(case, NB_CASES, MASQUES["apprentissage"]),
}, index=pd.Index(range(NB_CASES), name="numero"))
d1b["part_lignes_test"] = d1b["lignes_test"] / test.sum()
d1b["part_du_poids"] = d1b["poids"] / d1b["poids"].sum()
d1b["utilisable"] = d1b["prets_rembourses_apprentissage"] >= SEUIL_SEGMENT
d1b = d1b.sort_values("poids", ascending=False)

# --- D1.c  Les cases retenues ---------------------------------------------------------------------
# Du plus gros poids au plus petit, parmi les cases utilisables, jusqu'à PART_DIFFERENCE du poids total
# (de TOUTES les cases : une case trop petite compte dans le total, elle ne peut juste pas être corrigée).
utilisables = d1b[d1b["utilisable"]]
cumul = utilisables["part_du_poids"].cumsum()
nb_retenues = int(np.searchsorted(cumul.to_numpy(), PART_DIFFERENCE) + 1)
nb_retenues = min(nb_retenues, len(utilisables))
CASES_RETENUES = utilisables.index[:nb_retenues].to_numpy()
d1b["retenue"] = d1b.index.isin(CASES_RETENUES)
couverture = float(d1b.loc[d1b["retenue"], "part_du_poids"].sum())
print(f"\nD1.b Les {NB_CASES} cases de profil (test), du plus gros poids au plus petit :")
with pd.option_context("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 60):
    print(d1b.round(4).to_string())
print(f"\nD1.c Cases retenues : {nb_retenues} sur {NB_CASES} ({len(utilisables)} utilisables) ; elles portent "
      f"{pct(couverture)} du poids et {pct(d1b.loc[d1b['retenue'], 'part_lignes_test'].sum())} des lignes du test")
if couverture < PART_DIFFERENCE:
    print(f"     Les cases utilisables ne portent pas {pct(PART_DIFFERENCE, 0)} du poids : toutes sont retenues.")

# --- D1.d  Les corrections, estimées sur l'apprentissage -------------------------------------------
# Régression logistique sur l'apprentissage, la log-cote de la régression du bloc 3 en décalage, une
# indicatrice par case retenue. Les cases ne se recouvrent pas : chaque correction se calcule seule, par
# la méthode de Newton (somme des Y − p de la case ramenée à 0). Erreurs groupées par prêt (un prêt a
# jusqu'à 12 lignes qui se chevauchent, et passe d'une case à l'autre en vieillissant) : variance en
# sandwich, H⁻¹ M H⁻¹, avec M la somme sur les prêts du produit de leurs scores.
app = MASQUES["apprentissage"]
rang_case = np.full(NB_CASES, -1, dtype=np.int16)
rang_case[CASES_RETENUES] = np.arange(nb_retenues)
k_app = rang_case[case[app]]                       # rang de la correction de chaque ligne (−1 : aucune)
dans = k_app >= 0
k_d, y_d, off_d, pos_d = k_app[dans], Y[app][dans].astype(np.float64), LOGIT_REG[app][dans], pos[app][dans]
beta = np.zeros(nb_retenues)
for iteration in range(50):
    p_d = expit(off_d + beta[k_d])
    score = np.bincount(k_d, weights=y_d - p_d, minlength=nb_retenues)
    hess = np.bincount(k_d, weights=p_d * (1 - p_d), minlength=nb_retenues)
    pas = score / hess
    beta += pas
    if np.max(np.abs(pas)) < 1e-10:
        break
else:
    raise RuntimeError("D1.d : les corrections ne convergent pas en 50 itérations")
p_d = expit(off_d + beta[k_d])
hess = np.bincount(k_d, weights=p_d * (1 - p_d), minlength=nb_retenues)
scores_prets = sparse.coo_matrix((y_d - p_d, (pos_d, k_d)), shape=(len(prets), nb_retenues)).tocsr()
M = (scores_prets.T @ scores_prets).toarray()
variance = M / np.outer(hess, hess)                # H est diagonale : H⁻¹ M H⁻¹
et = np.sqrt(np.diag(variance))
del k_d, y_d, off_d, pos_d, p_d, scores_prets
CORRECTION = np.zeros(NB_CASES)
CORRECTION[CASES_RETENUES] = beta
d1d = pd.DataFrame({
    "case": [nom_case(c) for c in CASES_RETENUES],
    "difference_moyenne_test": d1b.loc[CASES_RETENUES, "difference_moyenne"].to_numpy(),
    "correction": beta, "ecart_type_groupe": et, "z": beta / et,
    "significative_5_pourcent": np.abs(beta / et) >= Z_5_POUR_CENT,
    "cote_multipliee_par": np.exp(beta),
    "bas_95": np.exp(beta - Z_5_POUR_CENT * et), "haut_95": np.exp(beta + Z_5_POUR_CENT * et),
    "meme_sens_que_LightGBM": np.sign(beta) == np.sign(d1b.loc[CASES_RETENUES, "difference_moyenne"].to_numpy()),
}, index=pd.Index(CASES_RETENUES, name="numero"))
print(f"\nD1.d Les corrections (apprentissage, {iteration + 1} itérations ; erreurs groupées par prêt) :")
with pd.option_context("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 60):
    print(d1d.round(4).to_string())

# --- D1.e  Les mesures des trois modèles ------------------------------------------------------------
PREVU_HYB = expit(LOGIT_REG + CORRECTION[case]).astype(np.float32)     # prévu aussi sur 2021 (recalage, D3)
PREVISIONS = {NOM_REG: PREVU_REG, NOM_LGB: PREVU_LGB, NOM_HYB: PREVU_HYB}
NOTES = {(nom, ech): mesures(prevu[MASQUES[ech]], Y[MASQUES[ech]])
         for nom, prevu in PREVISIONS.items() for ech in ("test", "hors temps")}
d1e = pd.DataFrame([{"modele": nom, "echantillon": ech, **{c: NOTES[(nom, ech)][c] for c in MESURES_D0}}
                    for nom, ech in NOTES]).set_index(["modele", "echantillon"])
print("\nD1.e Les trois modèles :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(d1e.round(4).to_string())

# --- D1.f  Gardé ou non (test), puis le verdict de H25 ---------------------------------------------
# La règle « gardé » se lit sur le TEST seul : l'hybride doit améliorer la prévision (AUC + 0,001, Brier et
# log-loss en baisse) ET la calibration de la régression. Le hors temps n'aide pas à décider.
# H25 : la règle de jugement « deux modèles » des blocs 2 et 3 (fonctions de regles.py) :
#   contrôle 1, l'effet : effet_deux_modeles sur le test ;
#   contrôle 2, l'utilité : prévision ET calibration améliorées sur le hors temps ;
#   contrôle 3, la stabilité : prévision améliorée au moins ANNEES_STABLES_MIN années du hors temps.
LIEU_DEUX_MODELES = f"le test ({APP_TEXTE})"


def juger_deux_modeles(code_h, enonce, nom_ref, nom_nouveau):
    """La règle de jugement entière pour deux modèles (la même qu'au bloc 2, juger_deux_modeles, B7),
    avec les fonctions de regles.py. Renvoie la ligne du verdict et les lignes année par année."""
    ref, nouveau = PREVISIONS[nom_ref], PREVISIONS[nom_nouveau]
    g_t = gains(NOTES[(nom_ref, "test")], NOTES[(nom_nouveau, "test")])
    g_h = gains(NOTES[(nom_ref, "hors temps")], NOTES[(nom_nouveau, "hors temps")])
    effet = effet_deux_modeles(g_t)
    prevision_ok, calibration_ok = prevision_et_calibration(g_h)
    annees = []
    for a in np.unique(annee_ligne[MASQUES["hors temps"]]):
        d = MASQUES["hors temps"] & (annee_ligne == a)
        g_a = gains(mesures(ref[d], Y[d]), mesures(nouveau[d], Y[d]))
        annees.append({"hypothese": code_h, "annee": int(a), **g_a, "prevision_amelioree": prevision_amelioree(g_a)})
    nb_ht = sum(l["prevision_amelioree"] for l in annees)
    verdict, raison = verdict_hypothese(effet, prevision_ok, calibration_ok, nb_ht >= ANNEES_STABLES_MIN,
                                        LIEU_DEUX_MODELES, HT_TEXTE)
    ligne = {"hypothese": code_h, "enonce": enonce, "comparaison": f"{nom_nouveau} contre {nom_ref}",
             "effet": effet, "annees_prevision_amelioree_hors_temps": f"{nb_ht} / {len(annees)}",
             **{c + "_test": v for c, v in g_t.items()}, **{c + "_hors_temps": v for c, v in g_h.items()},
             "verdict": verdict, "raison": raison}
    return ligne, annees


g_test_hyb = gains(NOTES[(NOM_REG, "test")], NOTES[(NOM_HYB, "test")])
HYBRIDE_GARDE = all(prevision_et_calibration(g_test_hyb))
ligne_h25, annees_h25 = juger_deux_modeles("H25", "l'hybride fait mieux que la régression seule", NOM_REG, NOM_HYB)
d1f = pd.DataFrame([ligne_h25]).set_index("hypothese")
d1f_annees = pd.DataFrame(annees_h25).set_index(["hypothese", "annee"])
print("\nD1.f Gains de l'hybride sur la régression, sur le test (positif = mieux) : "
      + ", ".join(f"{c} {fr(v, 4, signe=True)}" for c, v in g_test_hyb.items()))
print(f"     Hybride {'GARDÉ' if HYBRIDE_GARDE else 'NON gardé'} (règle : prévision ET calibration améliorées sur le test)")
print(f"     H25 : {ligne_h25['verdict']} ({ligne_h25['raison']})")
print("     Année par année, sur le hors temps :")
print(d1f_annees.round(4).to_string())

# --- D1.g  Le score final, qui passe à D2 ------------------------------------------------------------
NOM_FINAL = NOM_HYB if HYBRIDE_GARDE else NOM_REG
PREVU_FINAL = PREVISIONS[NOM_FINAL]
print(f"\nD1.g Score final (classes de risque, D2) : {NOM_FINAL}")

enregistrer_csv(d1b.round(6), "D1b_cases_profil.csv")
enregistrer_csv(d1d.round(6), "D1d_corrections.csv")
enregistrer_csv(d1e.round(6), "D1e_mesures_trois_modeles.csv")
enregistrer_csv(d1f.round(6), "D1f_verdict_H25.csv")
enregistrer_csv(d1f_annees.round(6), "D1f_H25_par_annee.csv")
print("    -> sorties/bloc4/D1b_cases_profil.csv, D1d_corrections.csv, D1e_mesures_trois_modeles.csv, "
      "D1f_verdict_H25.csv, D1f_H25_par_annee.csv")


arreter_apres("D1")


# ===========================================================================
# D2. LES CLASSES DE RISQUE
# ===========================================================================
# Une probabilité au millième près, prêt par prêt, n'est ni stable ni lisible. Une banque travaille avec
# une ÉCHELLE DE NOTES : quelques classes, chacune avec son taux, nettement plus haut d'une classe à la
# suivante. Les classes sont construites sur l'APPRENTISSAGE seul, puis lues sur le test et le hors temps.
#   D2.a NB_PARTS_SCORE parts égales du score final (numero_de_part : deux lignes de même score restent
#        dans la même part) ;
#   D2.b les fusions de parts voisines, jusqu'à ce que les trois règles soient respectées ;
#   D2.c le nombre de classes (au moins MIN_CLASSES_RISQUE, sinon écrit comme un résultat) ;
#   D2.d le tableau des classes en apprentissage, en test et en hors temps ;
#   D2.e le PSI de la répartition par classe, entre l'apprentissage et chaque année du hors temps.
score_app = PREVU_FINAL[app].astype(np.float64)
y_app = Y[app]

# --- D2.a  Les parts de départ -------------------------------------------------------------------
part_app = numero_de_part(score_app, NB_PARTS_SCORE)
parts_non_vides = np.unique(part_app)
# La borne haute de chaque part = son plus grand score : une ligne est dans la part k si son score
# dépasse les bornes des parts 0 à k − 1 (même lecture que les classes de regles.py).
haut_part = np.array([score_app[part_app == k].max() for k in parts_non_vides])
print(f"\nD2.a Score final ({NOM_FINAL}) coupé en {len(parts_non_vides)} parts sur l'apprentissage "
      f"(demandé : {NB_PARTS_SCORE})")

# --- D2.b  Les fusions ------------------------------------------------------------------------------
# Les intervalles du taux d'une classe sont corrigés du facteur de groupement : les lignes d'un même
# prêt ne sont pas indépendantes (fenêtres de 12 mois qui se chevauchent). Le facteur est celui de C15 et
# de D5 (facteur_de_groupement, regles.py), mesuré ici sur l'apprentissage, où les classes sont faites.
FACTEUR_APP = facteur_de_groupement(score_app, y_app, annee_ligne[app], pos[app])
Z_INTERVALLE = float(stats.norm.ppf(0.5 + NIVEAU_INTERVALLE / 2))
classe_part = np.searchsorted(haut_part, score_app, side="left")    # rang de la part (0 à nb − 1)
assert (classe_part == np.searchsorted(parts_non_vides, part_app)).all()
n_part = np.bincount(classe_part, minlength=len(haut_part)).astype(float)
s_part = np.bincount(classe_part, weights=y_app, minlength=len(haut_part))
# Rang de la part de CHAQUE ligne de la table : prets_rembourses (D1) attend un groupe par ligne de la
# table, et ne lit que les lignes du masque (ici l'apprentissage). Une ligne sans score va à la dernière
# part : elle n'est jamais dans le masque.
classe_ligne_part = np.searchsorted(haut_part, np.nan_to_num(PREVU_FINAL.astype(np.float64), nan=np.inf),
                                    side="left").clip(0, len(haut_part) - 1).astype(np.int16)
# Une classe = une suite de parts voisines ; on garde, pour chacune, ses comptes (lignes, Y = 1, prêts
# remboursés). Le nombre de prêts remboursés d'une fusion est recompté (un prêt peut être dans deux
# parts voisines à deux dates différentes), d'où groupes_parts.
groupes_parts = [[k] for k in range(len(haut_part))]


def etat_classes(groupes):
    """Lignes, taux, intervalle et prêts remboursés de chaque classe (une liste de parts voisines)."""
    n = np.array([n_part[g].sum() for g in groupes])
    taux = np.array([s_part[g].sum() for g in groupes]) / n
    demi = Z_INTERVALLE * np.sqrt(FACTEUR_APP * taux * (1 - taux) / n)
    code = np.empty(len(haut_part), dtype=np.int64)
    for j, g in enumerate(groupes):
        code[g] = j
    remb = prets_rembourses(code[classe_ligne_part], len(groupes), app)
    return n, taux, taux - demi, taux + demi, remb


# La règle, appliquée en boucle. Deux classes voisines j et j + 1 sont « en défaut » si :
#   le taux ne monte pas (taux de j + 1 ≤ taux de j) ; ou leurs intervalles à NIVEAU_INTERVALLE se
#   chevauchent ; ou l'une des deux a moins de SEUIL_SEGMENT prêts remboursés.
# À chaque tour, on fusionne, parmi les paires en défaut, celle dont les taux sont les plus proches (la
# fusion qui perd le moins d'information). On s'arrête quand plus aucune paire n'est en défaut.
journal_fusions = []
while len(groupes_parts) > 1:
    n, taux, bas, haut, remb = etat_classes(groupes_parts)
    en_defaut = [j for j in range(len(groupes_parts) - 1)
                 if taux[j + 1] <= taux[j] or haut[j] >= bas[j + 1]
                 or remb[j] < SEUIL_SEGMENT or remb[j + 1] < SEUIL_SEGMENT]
    if not en_defaut:
        break
    j = min(en_defaut, key=lambda i: taux[i + 1] - taux[i])
    raisons = [r for r, ok in (("le taux ne monte pas", taux[j + 1] <= taux[j]),
                               ("intervalles qui se chevauchent", haut[j] >= bas[j + 1]),
                               (f"moins de {nombre(SEUIL_SEGMENT)} prêts remboursés",
                                min(remb[j], remb[j + 1]) < SEUIL_SEGMENT)) if ok]
    journal_fusions.append({"tour": len(journal_fusions) + 1, "classes_avant": len(groupes_parts),
                            "parts_fusionnees": f"{groupes_parts[j][0] + 1}-{groupes_parts[j][-1] + 1} avec "
                                                f"{groupes_parts[j + 1][0] + 1}-{groupes_parts[j + 1][-1] + 1}",
                            "taux_gauche": taux[j], "taux_droite": taux[j + 1], "raison": " ; ".join(raisons)})
    groupes_parts = groupes_parts[:j] + [groupes_parts[j] + groupes_parts[j + 1]] + groupes_parts[j + 2:]
d2b = pd.DataFrame(journal_fusions)
print(f"\nD2.b Fusions (facteur de groupement de l'apprentissage : {fr(FACTEUR_APP, 2)} ; "
      f"intervalles à {pct(NIVEAU_INTERVALLE, 0)}) : {len(d2b)}")
if len(d2b):
    print(d2b.round(4).to_string(index=False))

# --- D2.c  Les classes ----------------------------------------------------------------------------
# Les bornes d'une classe : le score le plus haut de sa dernière part. Une ligne de n'importe quel
# échantillon va dans la première classe dont la borne n'est pas dépassée (au-delà de la dernière borne
# de l'apprentissage : la dernière classe). La classe 1 a le taux le plus BAS.
NB_CLASSES_RISQUE = len(groupes_parts)
BORNES_RISQUE = np.array([haut_part[g[-1]] for g in groupes_parts[:-1]])
CLASSE_RISQUE = np.searchsorted(BORNES_RISQUE, np.nan_to_num(PREVU_FINAL.astype(np.float64), nan=np.inf),
                                side="left").astype(np.int8)
# La mise de côté a aussi sa classe (le score de l'hybride y existe) : elle sert au recalage par classe (D3).
CLASSE_RISQUE[np.isnan(PREVU_FINAL)] = -1           # sans score (seulement si le score final est LightGBM)
assert (CLASSE_RISQUE[app] == np.repeat(np.arange(NB_CLASSES_RISQUE), [len(g) for g in groupes_parts])
        [classe_part]).all(), "les classes relues par les bornes sont celles de la fusion"
print(f"\nD2.c {NB_CLASSES_RISQUE} classes de risque "
      + ("(au moins " if NB_CLASSES_RISQUE >= MIN_CLASSES_RISQUE else "(MOINS que les ")
      + f"{MIN_CLASSES_RISQUE} demandées)")
if NB_CLASSES_RISQUE < MIN_CLASSES_RISQUE:
    print("     Le score ne sépare pas assez les prêts pour l'échelle demandée : c'est un résultat, rien n'est forcé.")

# --- D2.d  Le tableau des classes -------------------------------------------------------------------
lignes_d2 = []
bas_classe = np.r_[score_app.min(), BORNES_RISQUE]
haut_classe = np.r_[BORNES_RISQUE, score_app.max()]
for ech, m in MASQUES.items():
    c = CLASSE_RISQUE[m]
    n = np.bincount(c, minlength=NB_CLASSES_RISQUE)
    taux_obs = np.bincount(c, weights=Y[m], minlength=NB_CLASSES_RISQUE) / np.maximum(n, 1)
    taux_prevu = np.bincount(c, weights=PREVU_FINAL[m].astype(np.float64), minlength=NB_CLASSES_RISQUE) / np.maximum(n, 1)
    remb = prets_rembourses(np.where(CLASSE_RISQUE < 0, 0, CLASSE_RISQUE), NB_CLASSES_RISQUE, m)
    for j in range(NB_CLASSES_RISQUE):
        lignes_d2.append({"classe": j + 1, "echantillon": ech, "score_de": bas_classe[j], "score_a": haut_classe[j],
                          "lignes": int(n[j]), "part_lignes": n[j] / m.sum(), "taux_Y_observe": taux_obs[j],
                          "taux_Y_prevu": taux_prevu[j], "prets_rembourses": int(remb[j])})
d2d = pd.DataFrame(lignes_d2).set_index(["echantillon", "classe"])
# Le taux observé monte-t-il d'une classe à la suivante, dans chaque échantillon ? (sur l'apprentissage,
# c'est la règle ; ailleurs, c'est une lecture)
monte = {ech: bool(np.all(np.diff(d2d.loc[ech, "taux_Y_observe"].to_numpy()) > 0)) for ech in MASQUES}
print("\nD2.d Les classes de risque (score : les bornes du score final, sur l'apprentissage) :")
with pd.option_context("display.width", 250, "display.max_rows", 100):
    print(d2d.round(4).to_string())
print("     Le taux observé monte d'une classe à la suivante : "
      + ", ".join(f"{ech} {'oui' if ok else 'NON'}" for ech, ok in monte.items()))

# --- D2.e  La stabilité de la répartition (PSI) ----------------------------------------------------
part_app_classes = np.bincount(CLASSE_RISQUE[app], minlength=NB_CLASSES_RISQUE) / app.sum()
lignes_psi = []
for nom, m in [("test", MASQUES["test"]), ("hors temps", MASQUES["hors temps"])] + [
        (str(a), MASQUES["hors temps"] & (annee_ligne == a)) for a in np.unique(annee_ligne[MASQUES["hors temps"]])]:
    part_autre = np.bincount(CLASSE_RISQUE[m], minlength=NB_CLASSES_RISQUE) / m.sum()
    v = psi(part_app_classes, part_autre)
    lignes_psi.append({"compare_a_l_apprentissage": nom, "psi": v, "lecture": lecture_psi(v)})
d2e = pd.DataFrame(lignes_psi).set_index("compare_a_l_apprentissage")
print("\nD2.e PSI de la répartition par classe de risque :")
print(d2e.round(4).to_string())

if len(d2b):
    enregistrer_csv(d2b.round(6).set_index("tour"), "D2b_fusions.csv")
enregistrer_csv(d2d.round(6), "D2d_classes_de_risque.csv")
enregistrer_csv(d2e.round(6), "D2e_psi_classes.csv")
print("    -> sorties/bloc4/" + ("D2b_fusions.csv, " if len(d2b) else "") + "D2d_classes_de_risque.csv, D2e_psi_classes.csv")


arreter_apres("D2")


# ===========================================================================
# D3. LE RECALIBRAGE (H26)
# ===========================================================================
# C'est la réponse au problème principal : le niveau faux après 2022. Le test de rupture du bloc 2 (B6.f)
# a montré OÙ le modèle casse ; le recalage dit COMMENT le réparer : on garde le classement des prêts, qui
# tient, et on recale le niveau sur des années récentes dont Y est déjà connu.
#   D3.a les trois recalages, année par année (constantes et taux de référence) ;
#   D3.b les mesures de chaque version, sur les années du choix (prêts du test) et du hors temps ;
#   D3.c le choix (règle de rang, années du choix seulement) ;
#   D3.d le prévu / observé et l'erreur de calibration, année par année, pour les quatre versions ;
#   D3.e le verdict de H26 (règle sur le niveau, en tête du script) ;
#   D3.f la rupture de 2022 du bloc 2 (B6.f), à côté.
assert int(annee_ligne.min()) == ANNEE_PREMIERE_DONNEE, "la base doit commencer en 2010 (ANNEES_CHOIX_RECALAGE)"
assert not np.isnan(PREVU_FINAL).any(), "le recalage a besoin du score final sur toutes les années (2021 compris)"
L_FINAL = logit(PREVU_FINAL.astype(np.float64))
CLASSE_D3 = CLASSE_RISQUE.astype(np.int64)
ANNEES_HT = [int(a) for a in np.unique(annee_ligne[MASQUES["hors temps"]])]
NOM_BRUT = "sans recalage"
VERSIONS_D3 = ["recalage t − 2 global", "recalage t − 2 par classe", "moyenne 5 ans par classe"]


def constantes_log_cote(L, y, groupe, nb):
    """Pour chaque groupe : la constante c telle que la moyenne de expit(L + c) soit égale à la moyenne de
    y (méthode de Newton, une constante par groupe, tous à la fois). Un groupe sans ligne ou sans Y = 1 (ou
    sans Y = 0) n'a pas de constante finie : NaN."""
    c = np.zeros(nb)
    n = np.bincount(groupe, minlength=nb)
    s = np.bincount(groupe, weights=y, minlength=nb)
    calculable = (n > 0) & (s > 0) & (s < n)
    for _ in range(100):
        p = expit(L + c[groupe])
        score = s - np.bincount(groupe, weights=p, minlength=nb)
        hess = np.bincount(groupe, weights=p * (1 - p), minlength=nb)
        pas = np.where(calculable, score / np.where(hess > 0, hess, 1), 0)
        c += pas
        if np.max(np.abs(pas)) < 1e-10:
            break
    else:
        raise RuntimeError("D3 : le recalage ne converge pas en 100 itérations")
    return np.where(calculable, c, np.nan)


# --- D3.a  Les trois recalages, année par année ----------------------------------------------------
# Lignes évaluées : les prêts du test des années du choix (le modèle ne les a pas vus) ; toutes les lignes
# des années du hors temps. Lignes de référence : TOUTES les lignes des années de référence (Y connu).
PREVU_D3 = {nom: np.full(len(Y), np.nan, dtype=np.float32) for nom in [NOM_BRUT] + VERSIONS_D3}   # float32 : mémoire
lignes_d3a = []
for t in ANNEES_CHOIX_RECALAGE + ANNEES_HT:
    evalue = (annee_ligne == t) & (MASQUES["test"] if t < ANNEE_HT else MASQUES["hors temps"])
    ref = annee_ligne == t - DECALAGE_RECALAGE
    histo = (annee_ligne >= t - DECALAGE_RECALAGE - ANNEES_HISTORIQUE + 1) & (annee_ligne <= t - DECALAGE_RECALAGE)
    assert ref.any() and len(np.unique(annee_ligne[histo])) == ANNEES_HISTORIQUE, f"année {t} : références incomplètes"
    y_ref = Y[ref].astype(np.float64)
    c_global = constantes_log_cote(L_FINAL[ref], y_ref, np.zeros(ref.sum(), dtype=np.int64), 1)[0]
    c_classe = constantes_log_cote(L_FINAL[ref], y_ref, CLASSE_D3[ref], NB_CLASSES_RISQUE)
    c_classe = np.where(np.isnan(c_classe), c_global, c_classe)
    n_h = np.bincount(CLASSE_D3[histo], minlength=NB_CLASSES_RISQUE)
    taux_h = np.bincount(CLASSE_D3[histo], weights=Y[histo], minlength=NB_CLASSES_RISQUE) / np.maximum(n_h, 1)
    taux_h = np.where(n_h > 0, taux_h, Y[histo].mean())        # une classe vide prend le taux de toutes
    k = CLASSE_D3[evalue]
    PREVU_D3[NOM_BRUT][evalue] = PREVU_FINAL[evalue]
    PREVU_D3["recalage t − 2 global"][evalue] = expit(L_FINAL[evalue] + c_global)
    PREVU_D3["recalage t − 2 par classe"][evalue] = expit(L_FINAL[evalue] + c_classe[k])
    PREVU_D3["moyenne 5 ans par classe"][evalue] = taux_h[k]
    lignes_d3a.append({"annee": t, "lignes_evaluees": int(evalue.sum()),
                       "evaluees_sur": "prêts du test" if t < ANNEE_HT else "hors temps",
                       "annee_de_reference": t - DECALAGE_RECALAGE,
                       "annees_historique": f"{t - DECALAGE_RECALAGE - ANNEES_HISTORIQUE + 1}-{t - DECALAGE_RECALAGE}",
                       "constante_globale": c_global, "cote_multipliee_par": np.exp(c_global),
                       **{f"constante_classe_{j + 1}": c_classe[j] for j in range(NB_CLASSES_RISQUE)}})
d3a = pd.DataFrame(lignes_d3a).set_index("annee")
print("\nD3.a Les recalages (constante en log-cote ; cote multipliée par exp(constante)) :")
with pd.option_context("display.width", 250, "display.max_columns", 12):
    print(d3a[["lignes_evaluees", "evaluees_sur", "annee_de_reference", "annees_historique",
               "constante_globale", "cote_multipliee_par"]].round(4).to_string())

# --- D3.b  Les mesures de chaque version, année par année -------------------------------------------
lignes_d3b = []
for t in ANNEES_CHOIX_RECALAGE + ANNEES_HT:
    evalue = (annee_ligne == t) & (MASQUES["test"] if t < ANNEE_HT else MASQUES["hors temps"])
    for nom, prevu in PREVU_D3.items():
        r = mesures(prevu[evalue], Y[evalue])
        lignes_d3b.append({"schema": "cumulée", "modele": nom, "annee_test": t,
                           "erreur_niveau": abs(np.log(r["prevu_sur_observe"])),
                           **{c: r[c] for c in ("taux_Y_observe", "taux_Y_prevu", "prevu_sur_observe", "auc",
                                                "brier", "log_loss", "erreur_calibration")}})
d3b = pd.DataFrame(lignes_d3b)

# --- D3.c  Le choix ---------------------------------------------------------------------------------
# La règle de rang des blocs 2 et 3 (classer_candidats), sur les années du choix seulement ; les années du
# hors temps sont lues APRÈS (évaluation neutre). « sans recalage » est affiché, pas candidat.
d3c, d3c_neutre = classer_candidats(d3b, VERSIONS_D3, ANNEE_HT)
VERSION_RETENUE = d3c.index[0]
print(f"\nD3.c Choix du recalage sur les prêts du test {ANNEES_CHOIX_RECALAGE[0]}-{ANNEES_CHOIX_RECALAGE[-1]} "
      "(rang 1 = le meilleur ; rang moyen = moitié prévision, moitié calibration) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(d3c.round(4).to_string())
print(f"     Recalage retenu : {VERSION_RETENUE}")
print(f"     Évaluation neutre, APRÈS le choix (moyennes sur {HT_TEXTE}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(d3c_neutre.round(4).to_string())

# --- D3.d  Le niveau, année par année ----------------------------------------------------------------
d3d = d3b.pivot_table(index="annee_test", columns="modele",
                      values=["prevu_sur_observe", "erreur_calibration"])[
    [(m, v) for m in ("prevu_sur_observe", "erreur_calibration") for v in [NOM_BRUT] + VERSIONS_D3]]
print("\nD3.d Prévu / observé et erreur de calibration (points de %), année par année "
      f"(prêts du test jusqu'en {ANNEES_CHOIX_RECALAGE[-1]}, hors temps ensuite) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(d3d.round(4).to_string())

# --- D3.e  Le verdict de H26 -------------------------------------------------------------------------
# La règle sur le niveau (en tête du script), le recalage retenu contre « sans recalage ».
PREVU_RECALE = PREVU_D3[VERSION_RETENUE]


def niveau_et_calibration(prevu, masque):
    r = mesures(prevu[masque], Y[masque])
    return abs(np.log(r["prevu_sur_observe"])), r["erreur_calibration"], r


choix_test = MASQUES["test"] & np.isin(annee_ligne, ANNEES_CHOIX_RECALAGE)
par_an = d3b.set_index(["modele", "annee_test"])
niv_choix = {nom: par_an.loc[nom].loc[ANNEES_CHOIX_RECALAGE, "erreur_niveau"].mean() for nom in (NOM_BRUT, VERSION_RETENUE)}
cal_choix = {nom: niveau_et_calibration(PREVU_D3[nom], choix_test)[1] for nom in (NOM_BRUT, VERSION_RETENUE)}
baisse_niv = niv_choix[VERSION_RETENUE] < niv_choix[NOM_BRUT]
baisse_cal = cal_choix[VERSION_RETENUE] < cal_choix[NOM_BRUT]
monte_niv = niv_choix[VERSION_RETENUE] > niv_choix[NOM_BRUT]
monte_cal = cal_choix[VERSION_RETENUE] > cal_choix[NOM_BRUT]
effet_h26 = ("attendu" if baisse_niv and baisse_cal else
             "contraire" if monte_niv and monte_cal else "non significatif")
ht = MASQUES["hors temps"]
niv_ht = {nom: niveau_et_calibration(PREVU_D3[nom], ht) for nom in (NOM_BRUT, VERSION_RETENUE)}
niveau_ok = niv_ht[VERSION_RETENUE][0] < niv_ht[NOM_BRUT][0]
calibration_ok = niv_ht[VERSION_RETENUE][1] < niv_ht[NOM_BRUT][1]
annees_mieux = [t for t in ANNEES_HT if par_an.loc[(VERSION_RETENUE, t), "erreur_niveau"]
                < par_an.loc[(NOM_BRUT, t), "erreur_niveau"]]
stable_h26 = len(annees_mieux) >= ANNEES_STABLES_MIN
verdict_h26 = verdict_hypothese(effet_h26, niveau_ok, calibration_ok, stable_h26, "", HT_TEXTE)[0]
raison_h26 = ", ".join([
    f"effet {effet_h26} sur les prêts du test {ANNEES_CHOIX_RECALAGE[0]}-{ANNEES_CHOIX_RECALAGE[-1]}",
    ("rapproche" if niveau_ok else "ne rapproche pas") + f" le niveau {HT_TEXTE}",
    ("améliore" if calibration_ok else "n'améliore pas") + f" la calibration {HT_TEXTE}",
    f"niveau meilleur {len(annees_mieux)} années sur {len(ANNEES_HT)}"])
g_ht_h26 = gains(niv_ht[NOM_BRUT][2], niv_ht[VERSION_RETENUE][2])
d3e = pd.DataFrame([{
    "hypothese": "H26", "enonce": "recaler le niveau rapproche le prévu de l'observé",
    "comparaison": f"{VERSION_RETENUE} contre {NOM_BRUT}",
    "erreur_niveau_choix_avant": niv_choix[NOM_BRUT], "erreur_niveau_choix_apres": niv_choix[VERSION_RETENUE],
    "erreur_calibration_choix_avant": cal_choix[NOM_BRUT], "erreur_calibration_choix_apres": cal_choix[VERSION_RETENUE],
    "effet": effet_h26,
    "prevu_sur_observe_ht_avant": niv_ht[NOM_BRUT][2]["prevu_sur_observe"],
    "prevu_sur_observe_ht_apres": niv_ht[VERSION_RETENUE][2]["prevu_sur_observe"],
    "erreur_calibration_ht_avant": niv_ht[NOM_BRUT][1], "erreur_calibration_ht_apres": niv_ht[VERSION_RETENUE][1],
    "annees_niveau_meilleur_hors_temps": f"{len(annees_mieux)} / {len(ANNEES_HT)}",
    **{c + "_hors_temps": v for c, v in g_ht_h26.items()},
    "verdict": verdict_h26, "raison": raison_h26}]).set_index("hypothese")
print(f"\nD3.e H26 ({VERSION_RETENUE} contre {NOM_BRUT}) : {verdict_h26} ({raison_h26})")
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
    print(d3e.drop(columns=["raison"]).T.to_string())

# --- D3.f  La rupture de 2022 du bloc 2 (B6.f), à côté ------------------------------------------------
# Le test de rupture du bloc 2 dit OÙ le modèle casse ; D3 dit comment on le répare. Lu tel quel.
fichier_b6f = FICHIERS / "bloc2" / "B6f_test_rupture.csv"
if fichier_b6f.exists():
    b6f = pd.read_csv(fichier_b6f, sep=";", decimal=",", encoding="utf-8-sig")
    print(f"\nD3.f Le test de rupture du bloc 2 (B6.f), à la date {ANNEE_HT} :")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(b6f[b6f["annee_R"] == ANNEE_HT].to_string(index=False))
else:
    print("\nD3.f sorties/bloc2/B6f_test_rupture.csv introuvable : relancer le bloc 2 pour l'afficher.")

enregistrer_csv(d3a.round(6), "D3a_recalages.csv")
enregistrer_csv(d3b.round(6).set_index(["modele", "annee_test"]), "D3b_mesures_par_annee.csv")
enregistrer_csv(d3c.round(6), "D3c_choix_du_recalage.csv")
enregistrer_csv(d3d.round(6), "D3d_niveau_par_annee.csv")
enregistrer_csv(d3e.round(6), "D3e_verdict_H26.csv")
print("    -> sorties/bloc4/D3a_recalages.csv, D3b_mesures_par_annee.csv, D3c_choix_du_recalage.csv, "
      "D3d_niveau_par_annee.csv, D3e_verdict_H26.csv")


# --- D3.g  Le recalage est-il gardé ? -------------------------------------------------------------------
# Règle (en tête du script) : gardé seulement si l'effet de H26 sur les prêts du test des années du choix
# est « attendu ». Décision prise sans regarder le hors temps.
RECALAGE_GARDE = effet_h26 == "attendu"
NOM_MODELE = f"{NOM_FINAL}, {VERSION_RETENUE}" if RECALAGE_GARDE else f"{NOM_FINAL}, {NOM_BRUT}"
VERSION_MODELE = VERSION_RETENUE if RECALAGE_GARDE else NOM_BRUT
print(f"\nD3.g Recalage {'GARDÉ' if RECALAGE_GARDE else 'NON gardé'} (effet sur les prêts du test "
      f"{ANNEES_CHOIX_RECALAGE[0]}-{ANNEES_CHOIX_RECALAGE[-1]} : {effet_h26}). Modèle de D4 à D8 : {NOM_MODELE}")



# ===========================================================================
# D3.h. RECALIBRAGE ADAPTATIF AU REGIME DE TAUX
# ===========================================================================
# Extension de H26.
#
# Objectif :
# Tester si un recalage conditionnel au regime de taux permet
# d'ameliorer le niveau et la calibration du modele final.
#
# Trois regimes :
#   0 : verrouille
#   1 : neutre
#   2 : occasion
#
# Regles :
# - Reference t-2, dont les Y sont connus.
# - Minimum SEUIL_SEGMENT prets distincts rembourses.
# - Repli sur le recalage global si le regime est insuffisant.
# - Decision sur le test 2016-2020 uniquement.
# - Evaluation hors temps apres la decision.
# - Aucun changement automatique du modele D4-D10.

print("\n" + "=" * 80)
print("D3.h RECALIBRAGE ADAPTATIF AU REGIME DE TAUX")
print("=" * 80)

NOM_ADAPTATIF = "recalage t-2 par regime"

NOMS_REGIMES_D3H = [
    "verrouille",
    "neutre",
    "occasion"
]

NB_REGIMES_D3H = len(NOMS_REGIMES_D3H)

# ---------------------------------------------------------------------------
# D3.h.1 - Identification du regime de taux
# ---------------------------------------------------------------------------

REGIME_D3H = np.where(
    ecart > SEUIL_OCCASION,
    2,
    np.where(ecart < SEUIL_VERROUILLE, 0, 1)
).astype(np.int8)

PREVU_ADAPTATIF = np.full(
    len(Y),
    np.nan,
    dtype=np.float32
)

lignes_constantes_d3h = []
lignes_mesures_d3h = []

# ---------------------------------------------------------------------------
# D3.h.2 - Estimation des corrections annuelles
# ---------------------------------------------------------------------------

for t in ANNEES_CHOIX_RECALAGE + ANNEES_HT:

    # Echantillon d'evaluation
    evalue = (
        (annee_ligne == t)
        & (
            MASQUES["test"]
            if t < ANNEE_HT
            else MASQUES["hors temps"]
        )
    )

    # Annee dont les remboursements sont deja connus
    annee_reference = t - DECALAGE_RECALAGE

    ref = annee_ligne == annee_reference

    assert ref.any(), (
        f"D3.h : reference absente pour {t}"
    )

    assert evalue.any(), (
        f"D3.h : evaluation absente pour {t}"
    )

    y_ref = Y[ref].astype(np.float64)

    regime_ref = REGIME_D3H[ref].astype(np.int64)

    # Recalage global : solution de repli
    constante_globale = constantes_log_cote(
        L_FINAL[ref],
        y_ref,
        np.zeros(ref.sum(), dtype=np.int64),
        1
    )[0]

    assert np.isfinite(constante_globale), (
        f"D3.h : constante globale non calculable en {t}"
    )

    # Nombre de lignes et d'evenements par regime
    n_ref = np.bincount(
        regime_ref,
        minlength=NB_REGIMES_D3H
    )

    y1_ref = np.bincount(
        regime_ref,
        weights=y_ref,
        minlength=NB_REGIMES_D3H
    )

    # Nombre de prets DISTINCTS rembourses par regime
    nb_prets_ra = np.zeros(
        NB_REGIMES_D3H,
        dtype=np.int64
    )

    for r in range(NB_REGIMES_D3H):

        m_ra = (
            ref
            & (REGIME_D3H == r)
            & (Y == 1)
        )

        nb_prets_ra[r] = np.unique(
            pos[m_ra]
        ).size

    # Regimes suffisamment representes
    regime_eligible = (
        (nb_prets_ra >= SEUIL_SEGMENT)
        & (y1_ref > 0)
        & (y1_ref < n_ref)
    )

    # On estime uniquement les constantes des regimes eligibles.
    # Les autres utilisent directement le recalage global.
    constantes_regimes = np.full(
        NB_REGIMES_D3H,
        constante_globale,
        dtype=np.float64
    )

    repli_global = np.ones(
        NB_REGIMES_D3H,
        dtype=bool
    )

    for r in range(NB_REGIMES_D3H):

        if not regime_eligible[r]:
            continue

        m_ref_r = ref & (REGIME_D3H == r)

        try:
            constante_r = constantes_log_cote(
                L_FINAL[m_ref_r],
                Y[m_ref_r].astype(np.float64),
                np.zeros(
                    m_ref_r.sum(),
                    dtype=np.int64
                ),
                1
            )[0]

        except RuntimeError:
            constante_r = np.nan

        if np.isfinite(constante_r):
            constantes_regimes[r] = constante_r
            repli_global[r] = False

    # Application aux observations de l'annee t
    regime_evalue = REGIME_D3H[evalue]

    PREVU_ADAPTATIF[evalue] = expit(
        L_FINAL[evalue]
        + constantes_regimes[regime_evalue]
    ).astype(np.float32)

    # -----------------------------------------------------------------------
    # D3.h.3 - Diagnostic des corrections par regime
    # -----------------------------------------------------------------------

    for r in range(NB_REGIMES_D3H):

        m_ref_r = ref & (REGIME_D3H == r)
        m_eval_r = evalue & (REGIME_D3H == r)

        lignes_constantes_d3h.append({

            "annee": int(t),

            "annee_reference": int(
                annee_reference
            ),

            "regime": NOMS_REGIMES_D3H[r],

            "lignes_reference": int(
                n_ref[r]
            ),

            "prets_rembourses_reference": int(
                nb_prets_ra[r]
            ),

            "lignes_evaluees": int(
                m_eval_r.sum()
            ),

            "taux_observe_reference": (
                float(Y[m_ref_r].mean())
                if m_ref_r.any()
                else np.nan
            ),

            "taux_brut_reference": (
                float(PREVU_FINAL[m_ref_r].mean())
                if m_ref_r.any()
                else np.nan
            ),

            "constante_globale": float(
                constante_globale
            ),

            "constante_regime": float(
                constantes_regimes[r]
            ),

            "multiplicateur_cote": float(
                np.exp(constantes_regimes[r])
            ),

            "repli_global": bool(
                repli_global[r]
            ),

            "taux_observe_evaluation": (
                float(Y[m_eval_r].mean())
                if m_eval_r.any()
                else np.nan
            ),

            "taux_brut_evaluation": (
                float(PREVU_FINAL[m_eval_r].mean())
                if m_eval_r.any()
                else np.nan
            ),

            "taux_adaptatif_evaluation": (
                float(PREVU_ADAPTATIF[m_eval_r].mean())
                if m_eval_r.any()
                else np.nan
            )
        })

    # -----------------------------------------------------------------------
    # D3.h.4 - Mesures annuelles
    # -----------------------------------------------------------------------

    r = mesures(
        PREVU_ADAPTATIF[evalue],
        Y[evalue]
    )

    lignes_mesures_d3h.append({

        "schema": "cumulee",

        "modele": NOM_ADAPTATIF,

        "annee_test": int(t),

        "erreur_niveau": abs(
            np.log(r["prevu_sur_observe"])
        ),

        **{
            c: r[c]
            for c in (
                "taux_Y_observe",
                "taux_Y_prevu",
                "prevu_sur_observe",
                "auc",
                "brier",
                "log_loss",
                "erreur_calibration"
            )
        }
    })

# ---------------------------------------------------------------------------
# D3.h.5 - Comparaison des cinq versions
# ---------------------------------------------------------------------------

d3h_constantes = pd.DataFrame(
    lignes_constantes_d3h
).set_index(["annee", "regime"])

d3h_mesures = pd.concat(
    [
        d3b.copy(),
        pd.DataFrame(lignes_mesures_d3h)
    ],
    ignore_index=True
)

VERSIONS_D3H = [
    NOM_BRUT
] + VERSIONS_D3 + [
    NOM_ADAPTATIF
]

PREVISIONS_D3H = {
    **PREVU_D3,
    NOM_ADAPTATIF: PREVU_ADAPTATIF
}

print("\nD3.h.1 Corrections par regime :")

with pd.option_context(
    "display.width", 250,
    "display.max_columns", 20,
    "display.max_rows", 100
):
    print(
        d3h_constantes.round(4).to_string()
    )

# ---------------------------------------------------------------------------
# D3.h.6 - Classement des methodes
# ---------------------------------------------------------------------------
# Meme regle de classement que D3 :
# 50 % prevision, 50 % calibration.
# Le score brut reste un benchmark et non un candidat au recalage.

CANDIDATS_D3H = VERSIONS_D3 + [
    NOM_ADAPTATIF
]

d3h_classement, d3h_classement_ht = classer_candidats(
    d3h_mesures,
    CANDIDATS_D3H,
    ANNEE_HT
)

print("\nD3.h.2 Classement sur les annees du choix :")

with pd.option_context(
    "display.width", 250,
    "display.max_columns", 20
):
    print(
        d3h_classement.round(4).to_string()
    )

# ---------------------------------------------------------------------------
# D3.h.7 - Decision sur le test uniquement
# ---------------------------------------------------------------------------

MASQUE_CHOIX_D3H = (
    MASQUES["test"]
    & np.isin(
        annee_ligne,
        ANNEES_CHOIX_RECALAGE
    )
)

PAR_AN_D3H = d3h_mesures.set_index(
    ["modele", "annee_test"]
)

# Erreur moyenne annuelle de niveau
niveau_brut_test = PAR_AN_D3H.loc[
    NOM_BRUT
].loc[
    ANNEES_CHOIX_RECALAGE,
    "erreur_niveau"
].mean()

niveau_adaptatif_test = PAR_AN_D3H.loc[
    NOM_ADAPTATIF
].loc[
    ANNEES_CHOIX_RECALAGE,
    "erreur_niveau"
].mean()

# Erreur de calibration agregee
mesures_brut_test = mesures(
    PREVU_D3[NOM_BRUT][MASQUE_CHOIX_D3H],
    Y[MASQUE_CHOIX_D3H]
)

mesures_adaptatif_test = mesures(
    PREVU_ADAPTATIF[MASQUE_CHOIX_D3H],
    Y[MASQUE_CHOIX_D3H]
)

cal_brut_test = mesures_brut_test[
    "erreur_calibration"
]

cal_adaptatif_test = mesures_adaptatif_test[
    "erreur_calibration"
]

# Effet attendu selon la logique H26
baisse_niveau_d3h = (
    niveau_adaptatif_test < niveau_brut_test
)

baisse_calibration_d3h = (
    cal_adaptatif_test < cal_brut_test
)

hausse_niveau_d3h = (
    niveau_adaptatif_test > niveau_brut_test
)

hausse_calibration_d3h = (
    cal_adaptatif_test > cal_brut_test
)

effet_d3h = (
    "attendu"
    if baisse_niveau_d3h and baisse_calibration_d3h
    else "contraire"
    if hausse_niveau_d3h and hausse_calibration_d3h
    else "non significatif"
)

# Le recalage adaptatif doit :
# 1. Ameliorer niveau ET calibration sur le test.
# 2. Etre premier parmi les quatre recalages.
# Cette decision ne depend pas du hors temps.

ADAPTATIF_CANDIDAT = (
    effet_d3h == "attendu"
    and d3h_classement.index[0] == NOM_ADAPTATIF
)

print("\nD3.h.3 Decision sur le test :")

print(
    f"    Erreur de niveau brute : "
    f"{niveau_brut_test:.6f}"
)

print(
    f"    Erreur de niveau adaptative : "
    f"{niveau_adaptatif_test:.6f}"
)

print(
    f"    Calibration brute : "
    f"{cal_brut_test:.6f}"
)

print(
    f"    Calibration adaptative : "
    f"{cal_adaptatif_test:.6f}"
)

print(f"    Effet : {effet_d3h}")

print(
    "    Recalage adaptatif candidat : "
    + ("OUI" if ADAPTATIF_CANDIDAT else "NON")
)

# ---------------------------------------------------------------------------
# D3.h.8 - Evaluation hors temps
# ---------------------------------------------------------------------------
# Cette evaluation intervient APRES la decision.

MASQUE_HT_D3H = MASQUES["hors temps"]

lignes_synthese_d3h = []

for nom in VERSIONS_D3H:

    prevu = PREVISIONS_D3H[nom]

    for periode, masque in [

        ("test 2016-2020", MASQUE_CHOIX_D3H),

        ("hors temps", MASQUE_HT_D3H)

    ]:

        assert np.isfinite(
            prevu[masque]
        ).all(), (
            f"D3.h : previsions incompletes pour {nom}"
        )

        r = mesures(
            prevu[masque],
            Y[masque]
        )

        lignes_synthese_d3h.append({

            "modele": nom,

            "periode": periode,

            "auc": r["auc"],

            "brier": r["brier"],

            "log_loss": r["log_loss"],

            "erreur_calibration": (
                r["erreur_calibration"]
            ),

            "taux_observe": (
                r["taux_Y_observe"]
            ),

            "taux_prevu": (
                r["taux_Y_prevu"]
            ),

            "prevu_sur_observe": (
                r["prevu_sur_observe"]
            ),

            "erreur_niveau": abs(
                np.log(r["prevu_sur_observe"])
            ),

            "surestimation_pct": 100 * (
                r["prevu_sur_observe"] - 1
            )
        })

d3h_synthese = pd.DataFrame(
    lignes_synthese_d3h
).set_index(
    ["modele", "periode"]
)

# ---------------------------------------------------------------------------
# D3.h.9 - Stabilite annuelle et verdict
# ---------------------------------------------------------------------------

mesures_brut_ht = mesures(
    PREVU_D3[NOM_BRUT][MASQUE_HT_D3H],
    Y[MASQUE_HT_D3H]
)

mesures_adaptatif_ht = mesures(
    PREVU_ADAPTATIF[MASQUE_HT_D3H],
    Y[MASQUE_HT_D3H]
)

niveau_ok_d3h = (

    abs(np.log(
        mesures_adaptatif_ht["prevu_sur_observe"]
    ))

    <

    abs(np.log(
        mesures_brut_ht["prevu_sur_observe"]
    ))
)

calibration_ok_d3h = (

    mesures_adaptatif_ht["erreur_calibration"]

    <

    mesures_brut_ht["erreur_calibration"]
)

annees_mieux_d3h = [

    t for t in ANNEES_HT

    if PAR_AN_D3H.loc[
        (NOM_ADAPTATIF, t),
        "erreur_niveau"
    ]

    < PAR_AN_D3H.loc[
        (NOM_BRUT, t),
        "erreur_niveau"
    ]
]

stable_d3h = (
    len(annees_mieux_d3h)
    >= ANNEES_STABLES_MIN
)

verdict_d3h, raison_d3h = verdict_hypothese(

    effet_d3h,

    niveau_ok_d3h,

    calibration_ok_d3h,

    stable_d3h,

    "",

    HT_TEXTE
)

gains_d3h = gains(
    mesures_brut_ht,
    mesures_adaptatif_ht
)

d3h_verdict = pd.DataFrame([{

    "hypothese": "Extension H26",

    "enonce": (
        "Le recalage par regime de taux "
        "ameliore le niveau des previsions"
    ),

    "effet_test": effet_d3h,

    "erreur_niveau_test_brut": (
        niveau_brut_test
    ),

    "erreur_niveau_test_adaptatif": (
        niveau_adaptatif_test
    ),

    "calibration_test_brut": (
        cal_brut_test
    ),

    "calibration_test_adaptatif": (
        cal_adaptatif_test
    ),

    "premier_du_classement_test": (
        d3h_classement.index[0]
    ),

    "candidat_sur_test": (
        ADAPTATIF_CANDIDAT
    ),

    "ratio_ht_brut": (
        mesures_brut_ht["prevu_sur_observe"]
    ),

    "ratio_ht_adaptatif": (
        mesures_adaptatif_ht["prevu_sur_observe"]
    ),

    "niveau_ameliore_ht": niveau_ok_d3h,

    "calibration_amelioree_ht": (
        calibration_ok_d3h
    ),

    "annees_niveau_ameliore_ht": (
        f"{len(annees_mieux_d3h)}"
        f" / {len(ANNEES_HT)}"
    ),

    **{
        c + "_hors_temps": v
        for c, v in gains_d3h.items()
    },

    "verdict": verdict_d3h,

    "raison": raison_d3h

}]).set_index("hypothese")

# ---------------------------------------------------------------------------
# D3.h.10 - Affichage des resultats
# ---------------------------------------------------------------------------

print("\nD3.h.4 Evaluation hors temps :")

with pd.option_context(
    "display.width", 250,
    "display.max_columns", 20
):
    print(
        d3h_synthese.round(6).to_string()
    )

print("\nD3.h.5 Comparaison annuelle du niveau :")

d3h_niveau_annuel = d3h_mesures.pivot_table(

    index="annee_test",

    columns="modele",

    values="prevu_sur_observe"

)[VERSIONS_D3H]

print(
    d3h_niveau_annuel.round(4).to_string()
)

print("\nD3.h.6 Verdict de l'extension de H26 :")

print(
    d3h_verdict.T.to_string()
)

print(
    "\n    Niveau ameliore hors temps : "
    f"{len(annees_mieux_d3h)}"
    f"/{len(ANNEES_HT)}"
)

print(
    f"    Verdict : {verdict_d3h}"
)

# ---------------------------------------------------------------------------
# D3.h.11 - Enregistrement des sorties
# ---------------------------------------------------------------------------

enregistrer_csv(
    d3h_constantes.round(6),
    "D3h1_constantes_par_regime.csv"
)

enregistrer_csv(
    d3h_mesures.round(6).set_index(
        ["modele", "annee_test"]
    ),
    "D3h2_mesures_par_annee.csv"
)

enregistrer_csv(
    d3h_classement.round(6),
    "D3h3_classement_recalages.csv"
)

enregistrer_csv(
    d3h_synthese.round(6),
    "D3h4_synthese_modeles.csv"
)

enregistrer_csv(
    d3h_niveau_annuel.round(6),
    "D3h5_niveau_annuel.csv"
)

enregistrer_csv(
    d3h_verdict.round(6),
    "D3h6_verdict_recalage_adaptatif.csv"
)

print("\n    -> sorties/bloc4/")

print("       D3h1_constantes_par_regime.csv")
print("       D3h2_mesures_par_annee.csv")
print("       D3h3_classement_recalages.csv")
print("       D3h4_synthese_modeles.csv")
print("       D3h5_niveau_annuel.csv")
print("       D3h6_verdict_recalage_adaptatif.csv")

# IMPORTANT :
# D3.h reste une extension experimentale.
# PREVU_FINAL, PREVU_RECALE, RECALAGE_GARDE,
# NOM_MODELE et VERSION_MODELE ne sont pas modifies.
#
# Le modele utilise dans D4-D10 reste donc inchange.


arreter_apres("D3")


# ===========================================================================
# D4. LA MARGE DE PRUDENCE
# ===========================================================================
# Même le meilleur modèle se trompe de niveau certaines années (D3.d : ± 30 % sur des années qu'il a
# vues). La marge couvre cette erreur, dans le sens prudent de chaque usage (en tête du script).
#   D4.a l'erreur de niveau |ln(prévu / observé)| du modèle retenu, chaque année de ANNEES_MARGE ;
#   D4.b la marge = la plus grande (avec ANNEES_MARGE ans seulement, un centile n'aurait pas de sens) ;
#   D4.c les deux taux avec marge : IFRS 9 (plus bas) et ALM (plus haut) ;
#   D4.d le taux prévu sans et avec marge, année par année, contre le taux observé.
# PREVU_MODELE : le taux du modèle retenu, sur toutes les lignes jugées en D3 (prêts du test des années du
# choix, hors temps). Sans recalage, c'est le score final partout.
PREVU_MODELE = PREVU_D3[VERSION_MODELE] if RECALAGE_GARDE else PREVU_FINAL

# --- D4.a  L'erreur de niveau, année par année -------------------------------------------------------
d4a = par_an.loc[VERSION_MODELE].loc[ANNEES_MARGE, ["taux_Y_observe", "taux_Y_prevu", "prevu_sur_observe",
                                                   "erreur_niveau"]].copy()
d4a.index.name = "annee"

# --- D4.b  La marge -----------------------------------------------------------------------------------
MARGE = float(d4a["erreur_niveau"].max())
ANNEE_MARGE = int(d4a["erreur_niveau"].idxmax())
FACTEUR_IFRS9, FACTEUR_ALM = np.exp(-MARGE), np.exp(MARGE)
print(f"\nD4.a Erreur de niveau du modèle retenu ({NOM_MODELE}), prêts du test :")
print(d4a.round(4).to_string())
print(f"\nD4.b Marge = {fr(MARGE, 4)} (fixée par {ANNEE_MARGE}) : IFRS 9 taux × {fr(FACTEUR_IFRS9, 4)}, "
      f"ALM taux × {fr(FACTEUR_ALM, 4)}")

# --- D4.c  Les deux taux avec marge ----------------------------------------------------------------------
PREVU_IFRS9 = (PREVU_MODELE * FACTEUR_IFRS9).astype(np.float32)
PREVU_ALM = np.minimum(PREVU_MODELE * FACTEUR_ALM, 1).astype(np.float32)
plafonnees = int((PREVU_MODELE * FACTEUR_ALM > 1).sum())
print(f"\nD4.c Lignes dont le taux ALM dépasse 100 % (plafonné à 100 %) : {nombre(plafonnees)}")

# --- D4.d  Sans et avec marge, année par année ---------------------------------------------------------------
lignes_d4 = []
for t in ANNEES_MARGE + ANNEES_HT:
    m = (annee_ligne == t) & (MASQUES["test"] if t < ANNEE_HT else MASQUES["hors temps"])
    obs = Y[m].mean()
    ligne = {"annee": t, "lignes": int(m.sum()), "evaluees_sur": "prêts du test" if t < ANNEE_HT else "hors temps",
             "taux_Y_observe": obs}
    for nom, prevu in (("sans_marge", PREVU_MODELE), ("ifrs9", PREVU_IFRS9), ("alm", PREVU_ALM)):
        ligne[f"taux_prevu_{nom}"] = float(prevu[m].astype(np.float64).mean())
        ligne[f"prevu_sur_observe_{nom}"] = ligne[f"taux_prevu_{nom}"] / obs
    ligne["ifrs9_prudent"] = ligne["taux_prevu_ifrs9"] <= obs      # IFRS 9 : prudent = ne pas surestimer
    ligne["alm_prudent"] = ligne["taux_prevu_alm"] >= obs          # ALM : prudent = ne pas sous-estimer
    lignes_d4.append(ligne)
d4d = pd.DataFrame(lignes_d4).set_index("annee")
print("\nD4.d Taux prévu sans et avec marge, contre le taux observé :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(d4d.round(4).to_string())
print(f"     Années où la marge est prudente : IFRS 9 {int(d4d['ifrs9_prudent'].sum())} / {len(d4d)}, "
      f"ALM {int(d4d['alm_prudent'].sum())} / {len(d4d)}")

d4b = pd.DataFrame([{"modele": NOM_MODELE, "marge": MARGE, "annee_qui_fixe_la_marge": ANNEE_MARGE,
                     "facteur_ifrs9": FACTEUR_IFRS9, "facteur_alm": FACTEUR_ALM,
                     "annees_mesure": f"{ANNEES_MARGE[0]}-{ANNEES_MARGE[-1]}"}]).set_index("modele")
enregistrer_csv(d4a.round(6), "D4a_erreur_de_niveau.csv")
enregistrer_csv(d4b.round(6), "D4b_marge.csv")
enregistrer_csv(d4d.round(6), "D4d_taux_avec_marge.csv")
print("    -> sorties/bloc4/D4a_erreur_de_niveau.csv, D4b_marge.csv, D4d_taux_avec_marge.csv")


arreter_apres("D4")


# ===========================================================================
# D5. LE BACKTESTING DU MODÈLE FINAL
# ===========================================================================
# Le même outil qu'aux blocs 2 et 3 (C15) : pour chaque groupe de lignes, le nombre de remboursements
# observé contre le nombre prévu, avec un intervalle corrigé du facteur de groupement (regles.py).
#   D5.a les feux année par année du hors temps ; D5.b classe de risque par classe de risque (tout le
#   hors temps) ; D5.c le décompte, et la lecture selon l'usage (en tête du script).
VERSIONS_D5 = {"sans marge": (PREVU_MODELE, None), "IFRS 9": (PREVU_IFRS9, -1), "ALM": (PREVU_ALM, +1)}
# sens prudent : −1 = le prévu doit rester SOUS l'observé (z > 0) ; +1 = AU-DESSUS (z < 0) ; None = aucun.
test_d5 = MASQUES["test"] & ~np.isnan(PREVU_MODELE)
FACTEURS_D5 = {nom: facteur_de_groupement(prevu[test_d5].astype(np.float64), Y[test_d5], annee_ligne[test_d5],
                                          pos[test_d5]) for nom, (prevu, _) in VERSIONS_D5.items()}


def lecture_usage(ligne, sens):
    """La lecture d'un feu selon l'usage. z = (observé − prévu) / écart-type : z > 0, le prévu est sous
    l'observé."""
    if ligne["feu"] == "vert":
        return "conforme"
    if sens is None:
        return "hors intervalle"
    prudent = ligne["z"] > 0 if sens < 0 else ligne["z"] < 0
    return "prudent" if prudent else "NON prudent"


ht = MASQUES["hors temps"]
remb_classes_ht = prets_rembourses(np.where(CLASSE_RISQUE < 0, 0, CLASSE_RISQUE), NB_CLASSES_RISQUE, ht)
lignes_d5a, lignes_d5b = [], []
for nom, (prevu, sens) in VERSIONS_D5.items():
    for t in ANNEES_HT:
        dans = ht & (annee_ligne == t)
        b = backtest(prevu[dans].astype(np.float64), Y[dans], FACTEURS_D5[nom])
        lignes_d5a.append({"version": nom, "annee": t, **b, "lecture_usage": lecture_usage(b, sens)})
    for j in range(NB_CLASSES_RISQUE):
        dans = ht & (CLASSE_RISQUE == j)
        if dans.any():
            b = backtest(prevu[dans].astype(np.float64), Y[dans], FACTEURS_D5[nom])
            lignes_d5b.append({"version": nom, "classe": j + 1, "prets_rembourses": int(remb_classes_ht[j]),
                               "classe_utilisable": bool(remb_classes_ht[j] >= SEUIL_SEGMENT), **b,
                               "lecture_usage": lecture_usage(b, sens)})
d5a = pd.DataFrame(lignes_d5a).set_index(["version", "annee"])
d5b = pd.DataFrame(lignes_d5b).set_index(["version", "classe"])
COLONNES_D5 = ["lignes", "taux_observe", "taux_prevu", "prevu_sur_observe", "bas_95", "haut_95", "bas_99",
               "haut_99", "z", "feu", "lecture_usage"]
print("\nD5.a Backtesting année par année, hors temps (facteur de groupement mesuré sur le test : "
      + " ; ".join(f"{nom} {fr(f, 2)}" for nom, f in FACTEURS_D5.items()) + ") :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(d5a[COLONNES_D5].round(4).to_string())
print(f"\nD5.b Backtesting classe de risque par classe de risque (hors temps {HT_TEXTE}) :")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 100):
    print(d5b[["prets_rembourses", "classe_utilisable"] + COLONNES_D5].round(4).to_string())

# --- D5.c  Le décompte --------------------------------------------------------------------------------
lignes_d5c = []
for nom in VERSIONS_D5:
    for groupe, tableau in (("années", d5a.loc[nom]), ("classes utilisables", d5b.loc[nom][d5b.loc[nom]["classe_utilisable"]])):
        feux = tableau["feu"].value_counts()
        usage = tableau["lecture_usage"].value_counts()
        lignes_d5c.append({"version": nom, "groupes": groupe, "nombre": len(tableau),
                           **{f"feux_{f}": int(feux.get(f, 0)) for f in ("vert", "orange", "rouge")},
                           **{u.replace(" ", "_"): int(usage.get(u, 0))
                              for u in ("conforme", "prudent", "NON prudent", "hors intervalle")}})
d5c = pd.DataFrame(lignes_d5c).set_index(["version", "groupes"])
print("\nD5.c Le décompte des feux, et la lecture selon l'usage :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(d5c.to_string())

enregistrer_csv(d5a.round(6), "D5a_backtesting_par_annee.csv")
enregistrer_csv(d5b.round(6), "D5b_backtesting_par_classe.csv")
enregistrer_csv(d5c, "D5c_resume_feux.csv")
print("    -> sorties/bloc4/D5a_backtesting_par_annee.csv, D5b_backtesting_par_classe.csv, D5c_resume_feux.csv")


arreter_apres("D5")


# ===========================================================================
# D6. LA MATRICE LIVRABLE (H27)
# ===========================================================================
# Le livrable attendu : une segmentation du portefeuille où chaque case a une probabilité de
# remboursement, avec assez de remboursements pour être lue, et stable dans le temps. Trois dimensions :
#   la classe de risque (D2), le stade de vie (CLASSES_ANCIENNETE), le régime de taux (écart du mois).
#   D6.a les dimensions de chaque ligne ; D6.b les fusions des cases trop petites ; D6.c la matrice ;
#   D6.d la stabilité de chaque case ; D6.e la même matrice sans la classe de risque ; D6.f H27.
NOMS_REGIMES = ["verrouillé", "neutre", "occasion"]
regime = np.where(ecart > SEUIL_OCCASION, 2, np.where(ecart < SEUIL_VERROUILLE, 0, 1)).astype(np.int8)
assert (CLASSE_RISQUE >= 0).all(), "chaque ligne a une classe de risque"
NB_R = len(NOMS_REGIMES)

# --- D6.b  Les fusions, ancienneté par ancienneté et régime par régime -------------------------------------
# Pour recompter les prêts remboursés d'une fusion sans double compte (un prêt peut passer d'une classe de
# risque à la voisine en vieillissant), on garde, pour chaque (ancienneté, régime), les couples distincts
# (classe de risque, prêt) des lignes d'apprentissage avec Y = 1.
app_y1 = app & (Y == 1)
NB_K = NB_CLASSES_RISQUE
cle = ((classe_anc[app_y1].astype(np.int64) * NB_R + regime[app_y1]) * NB_K + CLASSE_RISQUE[app_y1]) * len(prets) \
      + pos[app_y1]
cle = np.unique(cle)
couple_ar = (cle // len(prets)) // NB_K                  # (ancienneté, régime) de chaque couple
couple_k = (cle // len(prets)) % NB_K                    # classe de risque
couple_pos = cle % len(prets)
del cle, app_y1
cellule_app = (classe_anc[app].astype(np.int64) * NB_R + regime[app]) * NB_K + CLASSE_RISQUE[app]
n_cell = np.bincount(cellule_app, minlength=NB_ANC * NB_R * NB_K).reshape(NB_ANC * NB_R, NB_K).astype(float)
s_cell = np.bincount(cellule_app, weights=Y[app], minlength=NB_ANC * NB_R * NB_K).reshape(NB_ANC * NB_R, NB_K)
del cellule_app

CASES = []                    # une case : (ancienneté, régime, liste de classes de risque)
lignes_d6b = []
for ar in range(NB_ANC * NB_R):
    a, r = divmod(ar, NB_R)
    dans_ar = couple_ar == ar
    k_ar, pos_ar = couple_k[dans_ar], couple_pos[dans_ar]
    # Toutes les classes, même vides en apprentissage : une cellule vide (0 prêt remboursé) est fusionnée
    # comme les autres, pour que chaque ligne du hors temps ait une case.
    groupes = [[k] for k in range(NB_K)]

    def comptes(gs):
        code = np.full(NB_K, -1)
        for j, g in enumerate(gs):
            code[g] = j
        paires = np.unique(code[k_ar].astype(np.int64) * len(prets) + pos_ar) if len(k_ar) else np.array([], dtype=np.int64)
        remb = np.bincount(paires // len(prets), minlength=len(gs))
        n_g = np.array([n_cell[ar, g].sum() for g in gs])
        taux = np.array([s_cell[ar, g].sum() for g in gs]) / np.where(n_g > 0, n_g, np.nan)
        return remb, taux

    while len(groupes) > 1:
        remb, taux = comptes(groupes)
        petits = np.flatnonzero(remb < SEUIL_SEGMENT)
        if not len(petits):
            break
        j = int(petits[np.argmin(remb[petits])])                       # la plus petite d'abord
        voisins = [v for v in (j - 1, j + 1) if 0 <= v < len(groupes)]
        # la voisine au taux le plus proche (une case vide n'a pas de taux : la première voisine)
        v = min(voisins, key=lambda i: abs(taux[i] - taux[j]) if np.isfinite(taux[i] - taux[j]) else np.inf)
        lignes_d6b.append({"anciennete": NOMS_ANC[a], "regime": NOMS_REGIMES[r],
                           "classes": f"{groupes[j][0] + 1}-{groupes[j][-1] + 1}",
                           "prets_rembourses": int(remb[j]),
                           "fusionnee_avec": f"{groupes[v][0] + 1}-{groupes[v][-1] + 1}"})
        g1, g2 = sorted((j, v))
        groupes = groupes[:g1] + [groupes[g1] + groupes[g2]] + groupes[g2 + 1:]
    remb, taux = comptes(groupes)
    for g, rb in zip(groupes, remb):
        CASES.append((a, r, g, int(rb)))
d6b = pd.DataFrame(lignes_d6b)
NB_CASES_MAT = len(CASES)
print(f"\nD6.b Fusions des cases sous {nombre(SEUIL_SEGMENT)} prêts remboursés (apprentissage) : {len(d6b)} ; "
      f"il reste {NB_CASES_MAT} cases (sur {NB_ANC * NB_R * NB_K} possibles)")
if len(d6b):
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(d6b.to_string(index=False))

# Le numéro de case de chaque ligne de la table.
numero_case = np.full((NB_ANC, NB_R, NB_K), -1, dtype=np.int32)
for c, (a, r, g, _) in enumerate(CASES):
    numero_case[a, r, g] = c
CASE_MAT = numero_case[classe_anc, regime, CLASSE_RISQUE]
assert (CASE_MAT >= 0).all(), "chaque ligne a une case (une cellule vide en apprentissage n'a pas de case)"

# --- D6.c  La matrice ----------------------------------------------------------------------------------
n_app = np.bincount(CASE_MAT[app], minlength=NB_CASES_MAT)
# Une case sans ligne d'apprentissage (une ancienneté et un régime absents de 2010-2020) n'a pas de taux
# de table : elle prend le taux de sa classe d'ancienneté sur l'apprentissage (affiché « sans_ligne_app »).
taux_anc_app = np.bincount(classe_anc[app], weights=Y[app], minlength=NB_ANC) / np.bincount(classe_anc[app], minlength=NB_ANC)
TAUX_TABLE = np.where(n_app > 0, np.bincount(CASE_MAT[app], weights=Y[app], minlength=NB_CASES_MAT)
                      / np.maximum(n_app, 1), taux_anc_app[[a for a, *_ in CASES]])
n_ht = np.bincount(CASE_MAT[ht], minlength=NB_CASES_MAT)
obs_ht = np.bincount(CASE_MAT[ht], weights=Y[ht], minlength=NB_CASES_MAT) / np.maximum(n_ht, 1)
moy_ht = {nom: np.bincount(CASE_MAT[ht], weights=prevu[ht].astype(np.float64), minlength=NB_CASES_MAT)
          / np.maximum(n_ht, 1) for nom, (prevu, _) in VERSIONS_D5.items()}

# --- D6.d  La stabilité ------------------------------------------------------------------------------------
annees_ok = np.zeros(NB_CASES_MAT, dtype=int)
taux_annee = {}
for t in ANNEES_HT:
    m = ht & (annee_ligne == t)
    n_t = np.bincount(CASE_MAT[m], minlength=NB_CASES_MAT)
    taux_annee[t] = np.where(n_t > 0, np.bincount(CASE_MAT[m], weights=Y[m], minlength=NB_CASES_MAT)
                             / np.maximum(n_t, 1), np.nan)
    rapport = taux_annee[t] / np.where(obs_ht > 0, obs_ht, np.nan)
    annees_ok += (rapport >= BORNES_NIVEAU[0]) & (rapport <= BORNES_NIVEAU[1])
stable_case = annees_ok >= ANNEES_STABLES_MIN

d6c = pd.DataFrame({
    "anciennete": [NOMS_ANC[a] for a, _, _, _ in CASES], "regime": [NOMS_REGIMES[r] for _, r, _, _ in CASES],
    "classes_de_risque": [f"{g[0] + 1}" if len(g) == 1 else f"{g[0] + 1}-{g[-1] + 1}" for _, _, g, _ in CASES],
    "prets_rembourses_app": [rb for *_, rb in CASES], "trop_petite": [rb < SEUIL_SEGMENT for *_, rb in CASES],
    "lignes_app": n_app, "sans_ligne_app": n_app == 0, "taux_table_app": TAUX_TABLE,
    "lignes_ht": n_ht, "part_ht": n_ht / ht.sum(), "taux_observe_ht": np.where(n_ht > 0, obs_ht, np.nan),
    "taux_modele_sans_marge_ht": np.where(n_ht > 0, moy_ht["sans marge"], np.nan),
    "taux_modele_ifrs9_ht": np.where(n_ht > 0, moy_ht["IFRS 9"], np.nan),
    "taux_modele_alm_ht": np.where(n_ht > 0, moy_ht["ALM"], np.nan),
    **{f"taux_observe_{t}": taux_annee[t] for t in ANNEES_HT},
    "annees_dans_les_bornes": annees_ok, "stable": stable_case,
}, index=pd.Index(range(1, NB_CASES_MAT + 1), name="case"))
print(f"\nD6.c La matrice (taux de la table = observé sur l'apprentissage ; taux du modèle = moyenne des taux prévus "
      f"du hors temps {HT_TEXTE}) :")
with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_rows", 300):
    print(d6c.round(4).to_string())
lues = d6c[(d6c["lignes_ht"] > 0) & ~d6c["trop_petite"]]
print(f"\nD6.d Stabilité : {int(lues['stable'].sum())} cases stables sur {len(lues)} lues (au moins "
      f"{ANNEES_STABLES_MIN} années sur {len(ANNEES_HT)} dans {TEXTE_NIVEAU} fois le taux du hors temps) ; "
      f"elles portent {pct(lues.loc[lues['stable'], 'part_ht'].sum())} des lignes du hors temps")
print("     Par régime de taux (part des lignes du hors temps dans des cases stables) :")
for r in NOMS_REGIMES:
    sous = lues[lues["regime"] == r]
    print(f"       {r} : {int(sous['stable'].sum())} / {len(sous)} cases ; "
          f"{pct(sous.loc[sous['stable'], 'part_ht'].sum() / max(sous['part_ht'].sum(), 1e-12))} de ses lignes")

# --- D6.e  La matrice sans la classe de risque ---------------------------------------------------------------
CASE_SANS = (classe_anc.astype(np.int64) * NB_R + regime).astype(np.int32)
n_app2 = np.bincount(CASE_SANS[app], minlength=NB_ANC * NB_R)
TAUX_TABLE_SANS = np.where(n_app2 > 0, np.bincount(CASE_SANS[app], weights=Y[app], minlength=NB_ANC * NB_R)
                           / np.maximum(n_app2, 1), taux_anc_app[np.arange(NB_ANC * NB_R) // NB_R])
d6e = pd.DataFrame({"anciennete": [NOMS_ANC[c // NB_R] for c in range(NB_ANC * NB_R)],
                    "regime": [NOMS_REGIMES[c % NB_R] for c in range(NB_ANC * NB_R)],
                    "lignes_app": n_app2, "taux_table_app": TAUX_TABLE_SANS,
                    "taux_observe_ht": np.bincount(CASE_SANS[ht], weights=Y[ht], minlength=NB_ANC * NB_R)
                    / np.maximum(np.bincount(CASE_SANS[ht], minlength=NB_ANC * NB_R), 1)})
print("\nD6.e La matrice sans la classe de risque (ancienneté × régime de taux) :")
print(d6e.round(4).to_string(index=False))

# --- D6.f  H27 ----------------------------------------------------------------------------------------------
NOM_MAT = "matrice classe de risque × ancienneté × régime"
NOM_MAT_SANS = "matrice ancienneté × régime"
PREVISIONS[NOM_MAT] = TAUX_TABLE[CASE_MAT].astype(np.float32)
PREVISIONS[NOM_MAT_SANS] = TAUX_TABLE_SANS[CASE_SANS].astype(np.float32)
for nom in (NOM_MAT, NOM_MAT_SANS):
    for ech in ("test", "hors temps"):
        NOTES[(nom, ech)] = mesures(PREVISIONS[nom][MASQUES[ech]], Y[MASQUES[ech]])
ligne_h27, annees_h27 = juger_deux_modeles(
    "H27", "la classe de risque doit servir à segmenter le portefeuille", NOM_MAT_SANS, NOM_MAT)
d6f = pd.DataFrame([ligne_h27]).set_index("hypothese")
d6f_annees = pd.DataFrame(annees_h27).set_index(["hypothese", "annee"])
d6f_mesures = pd.DataFrame([{"modele": nom, "echantillon": ech, **{c: NOTES[(nom, ech)][c] for c in MESURES_D0}}
                            for nom in (NOM_MAT_SANS, NOM_MAT) for ech in ("test", "hors temps")]
                           ).set_index(["modele", "echantillon"])
print("\nD6.f Les deux matrices employées comme modèles (chaque ligne reçoit le taux de sa case) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(d6f_mesures.round(4).to_string())
print(f"     H27 : {ligne_h27['verdict']} ({ligne_h27['raison']})")
print("     Année par année, sur le hors temps :")
print(d6f_annees.round(4).to_string())

if len(d6b):
    enregistrer_csv(d6b.set_index("anciennete"), "D6b_fusions.csv")
enregistrer_csv(d6c.round(6), "D6c_matrice.csv")
enregistrer_csv(d6e.round(6).set_index(["anciennete", "regime"]), "D6e_matrice_sans_classe.csv")
enregistrer_csv(d6f_mesures.round(6), "D6f_mesures_matrices.csv")
enregistrer_csv(d6f.round(6), "D6f_verdict_H27.csv")
enregistrer_csv(d6f_annees.round(6), "D6f_H27_par_annee.csv")
print("    -> sorties/bloc4/" + ("D6b_fusions.csv, " if len(d6b) else "") + "D6c_matrice.csv, "
      "D6e_matrice_sans_classe.csv, D6f_mesures_matrices.csv, D6f_verdict_H27.csv, D6f_H27_par_annee.csv")


arreter_apres("D6")


# ===========================================================================
# D7. LE MODÈLE DE DÉFAUT, AVEC LE REMBOURSEMENT COMME SORTIE CONCURRENTE (H28)
# ===========================================================================
# IFRS 9 a besoin d'une probabilité de défaut (PD) à 12 mois, ligne par ligne. La base la donne : le code
# d'événement 2 (défaut, 90 jours d'impayés) et son mois. On construit la cible comme Y :
#   Y défaut = 1 si le prêt fait défaut entre d + 1 et d + 12 ;
#   un prêt qui rembourse par anticipation dans la fenêtre a Y défaut = 0 : il est sorti, il ne fera plus
#   défaut (sortie concurrente, comme le défaut l'est pour Y).
# Les défauts de la période COVID (moratoires) ne sont pas de vraies difficultés de crédit (cadre.py) :
# dans la version principale, une ligne dont la fenêtre contient un défaut COVID est RETIRÉE (on ne peut
# écrire ni 1 ni 0). Ils sont gardés dans la sensibilité D7.f.
#   D7.a la cible : défauts par année et par échantillon, défauts COVID retirés ;
#   D7.b les variables en classes (profil, ancienneté, écart à l'origine, écart du mois) ;
#   D7.c H28 : le sens appris de l'écart du mois, puis H28.a et H28.b (règle « variable ») ;
#   D7.d le modèle de défaut gardé (décision sur le test) : coefficients, mesures, PD de chaque ligne ;
#   D7.e le backtesting de la PD, année par année ;
#   D7.f la sensibilité COVID.

# --- D7.a  La cible ----------------------------------------------------------------------------------------
dtt = pd.read_parquet(FICHIERS / "variables_dtt_complet.parquet",
                      columns=["loan_identifier_", "dtt_evenement", "dtt_mois_evenement"])
infos_d7 = pd.read_parquet(FICHIERS / "prets_complets.parquet",
                           columns=["loan_identifier_", "original_debt_to_income_dti_rati", "defaut_covid"])
assert (dtt["loan_identifier_"].to_numpy() == infos_d7["loan_identifier_"].to_numpy()).all(), \
    "variables_dtt_complet et prets_complets : mêmes prêts, même ordre"
evt_pret = pd.to_numeric(dtt["dtt_evenement"]).to_numpy()
mois_evt_pret = vers_numero(pd.to_numeric(dtt["dtt_mois_evenement"])).to_numpy(dtype=float)  # NaN : actif
defaut_pret = evt_pret == 2
covid_pret = (defaut_pret & (mois_evt_pret >= vers_numero(DEBUT_COVID))
              & (mois_evt_pret <= vers_numero(FIN_COVID)))
assert (covid_pret == (infos_d7["defaut_covid"].to_numpy() == 1)).all(), "défauts COVID : même marque qu'en 01"
del dtt

sortie_l = mois_evt_pret[pos]
dans_fenetre = (sortie_l >= mois + 1) & (sortie_l <= mois + HORIZON)      # False si le prêt est actif (NaN)
Y_DEF = (defaut_pret[pos] & dans_fenetre).astype(np.int8)
COVID_L = covid_pret[pos] & dans_fenetre                                   # fenêtre avec un défaut COVID
del sortie_l, dans_fenetre
assert not ((Y_DEF == 1) & (Y == 1)).any(), "une ligne ne peut pas avoir les deux sorties"
GARDE_D7 = ~COVID_L                                                        # version principale

d7a = []
for code_e, nom_e in [(0, "apprentissage"), (1, "test"), (3, "hors temps")]:
    m_e = echantillon == code_e
    for a in np.unique(annee_ligne[m_e]):
        m = m_e & (annee_ligne == a)
        g = m & GARDE_D7
        d7a.append({"echantillon": nom_e, "annee": int(a), "lignes": int(g.sum()),
                    "lignes_defaut": int(Y_DEF[g].sum()), "prets_en_defaut": int(np.unique(pos[g & (Y_DEF == 1)]).size),
                    "taux_defaut_12_mois": float(Y_DEF[g].mean()) if g.any() else np.nan,
                    "lignes_retirees_covid": int((m & COVID_L).sum()),
                    "prets_covid_retires": int(np.unique(pos[m & COVID_L]).size)})
d7a = pd.DataFrame(d7a).set_index(["echantillon", "annee"])
PRETS_DEFAUT_APP = int(np.unique(pos[app & GARDE_D7 & (Y_DEF == 1)]).size)
print(f"\nD7.a La cible défaut (défaut entre d + 1 et d + {HORIZON}) : {nombre(int(defaut_pret.sum()))} prêts en "
      f"défaut dans la base, dont {nombre(int(covid_pret.sum()))} défauts COVID ({DEBUT_COVID} à {FIN_COVID}) ; "
      f"{nombre(int(COVID_L.sum()))} lignes retirées (fenêtre avec un défaut COVID)")
print(f"     Prêts en défaut dans l'apprentissage (sans COVID) : {nombre(PRETS_DEFAUT_APP)} "
      f"(au moins {nombre(MIN_DEFAUTS_APP)} demandés)")
with pd.option_context("display.width", 250, "display.max_rows", 100):
    print(d7a.to_string(float_format=lambda x: f"{x:.5f}"))
enregistrer_csv(d7a.round(6), "D7a_cible_defaut.csv")

if PRETS_DEFAUT_APP < MIN_DEFAUTS_APP:
    # Règle de D7 : pas assez de défauts pour un modèle. H28 n'est pas démontrée ; D8 ne peut pas être fait.
    MODELE_DEFAUT_OK = False
    d7c = pd.DataFrame([{"hypothese": "H28", "verdict": "non démontrée",
                         "raison": f"{PRETS_DEFAUT_APP} prêts en défaut en apprentissage, moins de {MIN_DEFAUTS_APP}"}]
                       ).set_index("hypothese")
    print(f"\nD7 : pas de modèle de défaut ; H28 {d7c.loc['H28', 'verdict']} ({d7c.loc['H28', 'raison']})")
    enregistrer_csv(d7c, "D7c_verdict_H28.csv")
    arreter_apres("D7")
    sys.exit("D8 a besoin d'un modèle de défaut : arrêt après D7.")
MODELE_DEFAUT_OK = True

# --- D7.b  Les variables en classes ----------------------------------------------------------------------------
# Une classe par tranche fixée d'avance (cadre.py) ; la DERNIÈRE classe reçoit les valeurs manquantes.
#   FICO et DTI : tranches [a ; b[ (« < 620 », « 620-679 »…) ; LTV : tranches ]a ; b] (« 60 ou moins »…).
#   Ancienneté, écart, écart à l'origine : les bornes de la régression du bloc 3 (fermées à droite).


def tranches_pret(x, bornes, droite_fermee):
    """Classe de chaque prêt dans des tranches fixes (bornes extrêmes comprises) ; NaN -> dernière classe."""
    x = np.asarray(x, dtype=float)
    interieures = np.asarray(bornes[1:-1], dtype=float)
    c = np.searchsorted(interieures, np.nan_to_num(x), side="left" if droite_fermee else "right")
    return np.where(np.isnan(x), len(interieures) + 1, c).astype(np.int8)


objet = prets["loan_purpose_"].astype(str).to_numpy()
assert set(np.unique(objet)) <= {"P", "C", "N", "R"}, "objet du prêt : code inconnu"
CODES_D7 = {
    "fico": tranches_pret(prets["classic_fico_"], TRANCHES_FICO[0], False)[pos],
    "ltv": tranches_pret(prets["original_loan_to_value_ltv_"], TRANCHES_LTV[0], True)[pos],
    "dti": tranches_pret(infos_d7["original_debt_to_income_dti_rati"], TRANCHES_DTI[0], False)[pos],
    "objet": np.select([objet == "P", objet == "C"], [0, 1], 2).astype(np.int8)[pos],
    "anciennete": en_classes(anciennete, BORNES_REG["anciennete"]),
    "ecart_origine": en_classes(ecart_origine, BORNES_REG["ecart_origine"]),
    "ecart": en_classes(ecart, BORNES_REG["ecart"]),
}
del objet, infos_d7
NB_D7 = {"fico": len(TRANCHES_FICO[1]) + 1, "ltv": len(TRANCHES_LTV[1]) + 1, "dti": len(TRANCHES_DTI[1]) + 1,
         "objet": 3, "anciennete": len(BORNES_REG["anciennete"]) + 1,
         "ecart_origine": len(BORNES_REG["ecart_origine"]) + 1, "ecart": len(BORNES_REG["ecart"]) + 1}
assert all(int(CODES_D7[v].max()) < NB_D7[v] for v in CODES_D7)
NOMS_D7 = {"fico": "FICO à l'origine", "ltv": "LTV à l'origine (%)", "dti": "DTI à l'origine (%)",
           "objet": "Objet du prêt", "anciennete": "Ancienneté (mois)",
           "ecart_origine": "Écart à l'origine (points)", "ecart": "Écart du mois (points)"}
PROFIL_D7 = ["fico", "ltv", "dti", "objet", "anciennete"]
SENS_D7 = {"ecart_origine": +1}                         # l'écart du mois : appris en D7.c


def regressions_d7(garde, y_def):
    """La classe Regressions des blocs 2 et 3, sur les lignes `garde`, avec la cible y_def."""
    return Regressions(y_def[garde], pos[garde], echantillon[garde], annee_ligne[garde],
                       {v: c[garde] for v, c in CODES_D7.items()}, NB_D7, {}, SENS_D7, NOMS_D7,
                       APP_TEXTE, HT_TEXTE)


R7 = regressions_d7(GARDE_D7, Y_DEF)
MODELE_PROFIL_D7, NOTES_PROFIL_D7 = R7.fixer_base(PROFIL_D7)
d7b = pd.DataFrame([{"variable": NOMS_D7[v], "classes": NB_D7[v],
                     "lignes_par_classe_app": " ; ".join(str(int(n)) for n in np.bincount(R7.codes[v][R7.app], minlength=NB_D7[v])),
                     "taux_defaut_par_classe_app": " ; ".join(f"{t:.4f}" for t in
                         np.bincount(R7.codes[v][R7.app], weights=R7.y_app, minlength=NB_D7[v])
                         / np.maximum(np.bincount(R7.codes[v][R7.app], minlength=NB_D7[v]), 1))}
                    for v in CODES_D7]).set_index("variable")
print("\nD7.b Les variables du modèle de défaut (apprentissage, sans COVID ; dernière classe de FICO, LTV et DTI : "
      "valeur manquante) :")
with pd.option_context("display.width", 250, "display.max_colwidth", 120):
    print(d7b.to_string())
enregistrer_csv(d7b, "D7b_variables_defaut.csv")

# --- D7.c  H28 ------------------------------------------------------------------------------------------------
# Le sens appris de l'écart du mois : le signe de sa dernière classe (contre la première), dans le modèle
# profil + écart à l'origine + écart, sur l'apprentissage. Écrit AVANT le jugement.
BASE_H28B = PROFIL_D7 + ["ecart_origine"]
m_sens = R7.ajuster(BASE_H28B + ["ecart"])
j_sens = [i for i, (w, _) in enumerate(m_sens["colonnes"]) if w == "ecart"][-1]
coef_sens, et_sens = float(m_sens["beta"][j_sens]), float(np.sqrt(m_sens["var_groupee"][j_sens, j_sens]))
SENS_D7["ecart"] = 1 if coef_sens >= 0 else -1
d7c_sens = pd.DataFrame([{"hypothese": "H28.b", "variable": NOMS_D7["ecart"], "coefficient_apprentissage": coef_sens,
                          "ecart_type_groupe": et_sens, "z": coef_sens / et_sens,
                          "sens_appris": "> 1" if coef_sens >= 0 else "< 1",
                          "significatif_5_pourcent": abs(coef_sens / et_sens) >= Z_5_POUR_CENT}]).set_index("hypothese")
print("\nD7.c Le sens appris de l'écart du mois (dernière classe contre la première, apprentissage) :")
print(d7c_sens.round(4).to_string())
del m_sens

# Les années du hors temps qui comptent pour la stabilité : au moins MIN_DEFAUTS_ANNEE défauts.
DEFAUTS_HT_ANNEE = {int(a): int(d7a.loc[("hors temps", a), "lignes_defaut"]) for a in ANNEES_HT}
ANNEES_HT_D7 = [a for a in ANNEES_HT if DEFAUTS_HT_ANNEE[a] >= MIN_DEFAUTS_ANNEE]


def juger_h28(code_h, enonce, v, base):
    """juger_variable (regles.py), puis la stabilité refaite sur les seules années du hors temps qui
    comptent (règle de D7), et le verdict qui en découle."""
    ligne, annees = R7.juger_variable(code_h, enonce, "bloc 4, D7", v, base=base)
    lect = [l["lecture"] for l in annees if l["echantillon"] == "hors temps" and l["annee"] in ANNEES_HT_D7]
    nb_attendu = sum(l == "attendu" for l in lect)
    stable = len(lect) > 0 and nb_attendu >= min(ANNEES_STABLES_MIN, len(lect))
    g_h = {c: ligne[c + "_hors_temps"] for c in ("gain_auc", "gain_brier", "gain_log_loss", "gain_calibration")}
    prevision_ok, calibration_ok = prevision_et_calibration(g_h)
    verdict, raison = verdict_hypothese(ligne["effet_apprentissage"], prevision_ok, calibration_ok, stable,
                                        R7.lieu_variable, HT_TEXTE)
    g_t = {c: ligne[c + "_test"] for c in ("gain_auc", "gain_brier", "gain_log_loss", "gain_calibration")}
    ligne.update({"annees_ht_comptees": ", ".join(map(str, ANNEES_HT_D7)) or "aucune",
                  "annees_sens_attendu_hors_temps": f"{nb_attendu} / {len(lect)}",
                  "verdict": verdict, "raison": raison,
                  "prevision_test_amelioree": prevision_amelioree(g_t)})
    return ligne, annees


ligne_a, annees_a = juger_h28("H28.a", "l'écart à l'origine aide à prévoir le défaut (+)", "ecart_origine", None)
ligne_b, annees_b = juger_h28("H28.b", "l'écart du mois aide à prévoir le défaut (sens appris)", "ecart", BASE_H28B)
ligne_h28 = min([ligne_a, ligne_b], key=lambda l: ORDRE_VERDICTS.index(l["verdict"]))
d7c = pd.DataFrame([ligne_a, ligne_b]).set_index("hypothese")
d7c_annees = pd.DataFrame(annees_a + annees_b).set_index(["hypothese", "echantillon", "annee"])
d7c_annees["defauts_annee"] = [DEFAUTS_HT_ANNEE.get(a, np.nan) if e == "hors temps" else np.nan
                               for _, e, a in d7c_annees.index]
COLONNES_D7C = ["variable", "compare_a", "odds_ratio", "or_bas_95", "or_haut_95", "z", "sens_attendu",
                "effet_apprentissage", "annees_sens_attendu_apprentissage", "annees_sens_attendu_hors_temps",
                "gain_auc_test", "gain_brier_test", "gain_log_loss_test", "prevision_test_amelioree",
                "gain_auc_hors_temps", "gain_brier_hors_temps", "gain_log_loss_hors_temps",
                "gain_calibration_hors_temps", "verdict"]
print(f"\nD7.c H28 (années du hors temps qui comptent, au moins {MIN_DEFAUTS_ANNEE} défauts : "
      f"{', '.join(map(str, ANNEES_HT_D7)) or 'aucune'}) :")
with pd.option_context("display.width", 250, "display.max_colwidth", 60):
    print(d7c[COLONNES_D7C].T.to_string())
for l in (ligne_a, ligne_b):
    print(f"     {l['hypothese']} : {l['verdict']} ({l['raison']})")
print(f"     H28 (le meilleur des deux) : {ligne_h28['verdict']} (porté par {ligne_h28['hypothese']})")
print("     Effets année par année (rapport des cotes, dernière classe contre la première) :")
with pd.option_context("display.width", 250, "display.max_rows", 100):
    print(d7c_annees[["coefficient", "odds_ratio", "or_bas_95", "or_haut_95", "lecture", "defauts_annee"]]
          .round(4).to_string())
enregistrer_csv(d7c_sens.round(6), "D7c_sens_appris.csv")
enregistrer_csv(d7c.round(6), "D7c_verdict_H28.csv")
enregistrer_csv(d7c_annees.round(6), "D7c_H28_par_annee.csv")

# --- D7.d  Le modèle de défaut gardé --------------------------------------------------------------------------
# Règle de D7 : une variable d'écart n'entre que si son effet est « attendu » sur l'apprentissage ET si
# elle améliore la prévision du TEST (le hors temps ne décide rien).


def garde_ecart(ligne):
    return ligne["effet_apprentissage"] == "attendu" and bool(ligne["prevision_test_amelioree"])


if garde_ecart(ligne_b):
    VARIABLES_DEFAUT = BASE_H28B + ["ecart"]
elif garde_ecart(ligne_a):
    VARIABLES_DEFAUT = BASE_H28B
else:
    VARIABLES_DEFAUT = list(PROFIL_D7)
NOM_DEFAUT = "régression de défaut (" + " + ".join(NOMS_D7[v] for v in VARIABLES_DEFAUT) + ")"
MODELE_DEFAUT = R7.ajuster(VARIABLES_DEFAUT)


def pd_lignes(modele, codes):
    """PD à 12 mois de chaque ligne (toutes les lignes de la base, COVID compris), à partir des classes."""
    beta = np.nan_to_num(modele["beta"])
    eta = np.full(len(codes[modele["variables"][0]]), beta[0])
    j = 1
    for v in modele["variables"]:
        eta += np.r_[0.0, beta[j:j + NB_D7[v] - 1]][codes[v]]
        j += NB_D7[v] - 1
    return expit(eta).astype(np.float32)


PD_DEFAUT = pd_lignes(MODELE_DEFAUT, CODES_D7)
assert np.allclose(PD_DEFAUT[GARDE_D7 & app][:100000], R7.prevoir(MODELE_DEFAUT, R7.app)[:100000], atol=1e-6), \
    "PD : même calcul que Regressions"

d7d_coef = pd.DataFrame([{"variable": "constante" if w == "constante" else NOMS_D7[w],
                          "classe": k, "coefficient": b,
                          "ecart_type_groupe": float(np.sqrt(MODELE_DEFAUT["var_groupee"][i, i])) if np.isfinite(b) else np.nan,
                          "odds_ratio": float(np.exp(b)) if np.isfinite(b) else np.nan}
                         for i, ((w, k), b) in enumerate(zip(MODELE_DEFAUT["colonnes"], MODELE_DEFAUT["beta"]))])
d7d_coef["z"] = d7d_coef["coefficient"] / d7d_coef["ecart_type_groupe"]
GARDE_TEST = GARDE_D7 & test
GARDE_HT = GARDE_D7 & MASQUES["hors temps"]
modeles_d7 = {"profil": MODELE_PROFIL_D7, "profil + écart à l'origine": R7.ajuster(BASE_H28B),
              "profil + écart à l'origine + écart du mois": R7.ajuster(BASE_H28B + ["ecart"])}
d7d_mesures = pd.DataFrame([{"modele": nom, "echantillon": ech,
                             **mesures(pd_lignes(m, CODES_D7)[g], Y_DEF[g])}
                            for nom, m in modeles_d7.items()
                            for ech, g in (("test", GARDE_TEST), ("hors temps", GARDE_HT))]
                           ).set_index(["modele", "echantillon"])
print(f"\nD7.d Modèle de défaut gardé (décision sur le test) : {NOM_DEFAUT}")
print("     Les trois modèles, sur le test et le hors temps (sans COVID) :")
with pd.option_context("display.width", 250):
    print(d7d_mesures[MESURES_D0].round(4).to_string())
print("     Coefficients du modèle gardé (erreurs groupées par prêt) :")
with pd.option_context("display.width", 250, "display.max_rows", 100):
    print(d7d_coef.round(4).to_string(index=False))
enregistrer_csv(d7d_coef.round(6).set_index(["variable", "classe"]), "D7d_coefficients_defaut.csv")
enregistrer_csv(d7d_mesures.round(6), "D7d_mesures_defaut.csv")

# --- D7.e  Le backtesting de la PD ---------------------------------------------------------------------------
# Les feux de regles.py, facteur de groupement mesuré sur le test (comme en D5), année par année : prêts du
# test jusqu'en 2020, hors temps ensuite. Une année sous MIN_DEFAUTS_ANNEE défauts est signalée.
FACTEUR_D7 = facteur_de_groupement(PD_DEFAUT[GARDE_TEST].astype(np.float64), Y_DEF[GARDE_TEST],
                                   annee_ligne[GARDE_TEST], pos[GARDE_TEST])
d7e = []
for ech, g_e in (("prêts du test", GARDE_TEST), ("hors temps", GARDE_HT)):
    for a in np.unique(annee_ligne[g_e]):
        g = g_e & (annee_ligne == a)
        d7e.append({"annee": int(a), "evaluees_sur": ech, "defauts": int(Y_DEF[g].sum()),
                    "assez_de_defauts": int(Y_DEF[g].sum()) >= MIN_DEFAUTS_ANNEE,
                    **backtest(PD_DEFAUT[g].astype(np.float64), Y_DEF[g], FACTEUR_D7)})
d7e = pd.DataFrame(d7e).set_index("annee")
print(f"\nD7.e Backtesting de la PD à 12 mois (facteur de groupement mesuré sur le test : {fr(FACTEUR_D7, 2)}) :")
with pd.option_context("display.width", 250):
    print(d7e[["evaluees_sur", "lignes", "defauts", "assez_de_defauts", "taux_observe", "taux_prevu",
               "prevu_sur_observe", "bas_95", "haut_95", "z", "feu"]].round(5).to_string())
enregistrer_csv(d7e.round(6), "D7e_backtesting_defaut.csv")

# --- D7.f  La sensibilité COVID -------------------------------------------------------------------------------
# Le même modèle (mêmes variables), réestimé en GARDANT les défauts COVID : toutes les lignes, Y défaut = 1
# quand la fenêtre contient un défaut COVID. On lit ce qui change : les effets des écarts, le niveau.
Y_DEF_COVID = (Y_DEF | COVID_L).astype(np.int8)
TOUTES = np.ones(len(Y_DEF), dtype=bool)
R7_COVID = regressions_d7(TOUTES, Y_DEF_COVID)
MODELE_COVID = R7_COVID.ajuster(VARIABLES_DEFAUT)
PD_COVID = pd_lignes(MODELE_COVID, CODES_D7)
d7f = []
for nom_v, m, prevu in (("sans les défauts COVID (principal)", MODELE_DEFAUT, PD_DEFAUT),
                        ("avec les défauts COVID", MODELE_COVID, PD_COVID)):
    l = {"version": nom_v,
         "prets_en_defaut_app": PRETS_DEFAUT_APP if m is MODELE_DEFAUT
         else int(np.unique(pos[app & (Y_DEF_COVID == 1)]).size)}
    for v in ("ecart_origine", "ecart"):
        if v in m["variables"]:
            e = effet_variable(m, v, SENS_D7[v])
            l.update({f"odds_ratio_{v}": float(np.exp(e["coefficient"])), f"z_{v}": e["z"], f"lecture_{v}": e["lecture"]})
    for ech, g in (("test", GARDE_TEST), ("hors temps", GARDE_HT)):
        n = mesures(prevu[g], Y_DEF[g])
        l.update({f"auc_{ech}": n["auc"], f"prevu_sur_observe_{ech}": n["prevu_sur_observe"]})
    l["pd_moyenne_2020_test"] = float(prevu[GARDE_TEST & (annee_ligne == 2020)].mean())
    d7f.append(l)
d7f = pd.DataFrame(d7f).set_index("version")
print("\nD7.f Sensibilité COVID (mêmes variables ; mesures sur les lignes sans COVID, pour comparer) :")
with pd.option_context("display.width", 250):
    print(d7f.T.to_string())
enregistrer_csv(d7f.round(6), "D7f_sensibilite_covid.csv")
del R7_COVID, Y_DEF_COVID, TOUTES, PD_COVID
print("    -> sorties/bloc4/D7a_cible_defaut.csv, D7b_variables_defaut.csv, D7c_sens_appris.csv, "
      "D7c_verdict_H28.csv, D7c_H28_par_annee.csv, D7d_coefficients_defaut.csv, D7d_mesures_defaut.csv, "
      "D7e_backtesting_defaut.csv, D7f_sensibilite_covid.csv")


arreter_apres("D7")


# ===========================================================================
# D8. L'EXEMPLE IFRS 9 : LA PERTE ATTENDUE AVEC ET SANS REMBOURSEMENT ANTICIPÉ
# ===========================================================================
# La perte attendue d'un prêt additionne, année par année, ce que la banque perd s'il fait défaut cette
# année-là, pondéré par la probabilité qu'il soit encore là ET qu'il fasse défaut :
#   perte = somme sur k de S(k − 1) × PD(k) × LGD(k) × EAD(k) × actualisation(k)
#   S(k) = S(k − 1) × (1 − remboursement(k) − PD(k))   (S : la probabilité d'être encore en vie)
# Le remboursement anticipé fait baisser S : le prêt a moins d'années pour faire défaut. C'est le lien
# entre le bloc 2-3 (le remboursement) et le risque de crédit.
#   D8.a la marge de PD (règle ajoutée après D7) ;
#   D8.b le portefeuille à la dernière date d : soldes, LTV courant, étapes ;
#   D8.c la perte attendue, par scénario et pondérée, avec et sans remboursement anticipé ;
#   D8.d la même chose par classe de risque et par tranche de FICO ;
#   D8.e la sensibilité à la LGD ;
#   D8.f trois prêts types, année par année.

# --- D8.a  La marge de PD ------------------------------------------------------------------------------------
ANNEES_MARGE_PD = [a for a in ANNEES_MARGE if a < DEBUT_COVID // 100]          # 2016-2019
d8a = []
for a in ANNEES_MARGE_PD:
    g = GARDE_TEST & (annee_ligne == a)
    obs, prev = float(Y_DEF[g].mean()), float(PD_DEFAUT[g].astype(np.float64).mean())
    d8a.append({"annee": a, "lignes": int(g.sum()), "taux_defaut_observe": obs, "pd_prevue": prev,
                "prevu_sur_observe": prev / obs, "erreur_niveau": abs(np.log(prev / obs))})
d8a = pd.DataFrame(d8a).set_index("annee")
MARGE_PD = float(d8a["erreur_niveau"].max())
ANNEE_MARGE_PD = int(d8a["erreur_niveau"].idxmax())
FACTEUR_PD = float(np.exp(MARGE_PD))
PD_IFRS9 = np.minimum(PD_DEFAUT.astype(np.float64) * FACTEUR_PD, 1).astype(np.float32)
d8a_ht = []
for a in ANNEES_HT:
    g = GARDE_HT & (annee_ligne == a)
    obs = float(Y_DEF[g].mean())
    d8a_ht.append({"annee": a, "taux_defaut_observe": obs,
                   "pd_sans_marge": float(PD_DEFAUT[g].astype(np.float64).mean()),
                   "pd_ifrs9": float(PD_IFRS9[g].astype(np.float64).mean())})
d8a_ht = pd.DataFrame(d8a_ht).set_index("annee")
d8a_ht["prevu_sur_observe_sans_marge"] = d8a_ht["pd_sans_marge"] / d8a_ht["taux_defaut_observe"]
d8a_ht["prevu_sur_observe_ifrs9"] = d8a_ht["pd_ifrs9"] / d8a_ht["taux_defaut_observe"]
print(f"\nD8.a Marge de PD (prêts du test {ANNEES_MARGE_PD[0]}-{ANNEES_MARGE_PD[-1]}, {NOM_DEFAUT}) :")
print(d8a.round(5).to_string())
print(f"     Marge de PD = {fr(MARGE_PD, 4)} (fixée par {ANNEE_MARGE_PD}) : PD IFRS 9 = PD × {fr(FACTEUR_PD, 4)}")
print("     La PD avec et sans marge, sur le hors temps (pour lire, ne décide rien) :")
print(d8a_ht.round(5).to_string())
enregistrer_csv(d8a.round(6), "D8a_marge_pd.csv")
enregistrer_csv(d8a_ht.round(6), "D8a_pd_hors_temps.csv")

# --- D8.b  Le portefeuille -------------------------------------------------------------------------------------
DATE_PORTEFEUILLE = int(mois.max())
lp = np.flatnonzero(mois == DATE_PORTEFEUILLE)            # une ligne par prêt en vie à cette date
pp = pos[lp]
assert np.unique(pp).size == lp.size, "une seule ligne par prêt à la date du portefeuille"
compl = pd.read_parquet(FICHIERS / "lignes_completes.parquet", columns=["solde_theorique", "mois_restants"])
solde_d = compl["solde_theorique"].to_numpy(dtype=np.float64)[lp]
restants = compl["mois_restants"].to_numpy()[lp].astype(np.int64)
del compl
infos_d8 = pd.read_parquet(FICHIERS / "prets_complets.parquet",
                           columns=["original_upb_", "original_loan_term_", "property_state_"])
montant = infos_d8["original_upb_"].to_numpy(dtype=np.float64)[pp]
terme = infos_d8["original_loan_term_"].to_numpy(dtype=np.float64)[pp]
etat_p = infos_d8["property_state_"].astype(str).to_numpy()[pp]
del infos_d8
r_mois = taux_contrat[pp] / 1200
anc_d = anciennete[lp].astype(np.int64)
NB_ANNEES = np.ceil(restants / 12).astype(np.int64)        # années projetées, jusqu'à l'échéance
assert (restants > 0).all(), "un prêt en vie a encore des mensualités"


def solde_apres(k):
    """Solde théorique après k mensualités (formule de 01, k borné entre 0 et la durée)."""
    kb = np.clip(k, 0, terme)
    fn, fk = (1 + r_mois) ** terme, (1 + r_mois) ** kb
    return montant * (fn - fk) / (fn - 1)


assert np.allclose(solde_apres(anc_d), solde_d, rtol=1e-3, atol=1.0), "solde théorique : même formule qu'en 01"

# La valeur du bien à la date du portefeuille : prix FHFA de l'État, dernière valeur publiée (un trimestre
# est publié DECALAGE_HPI mois après sa fin, comme au bloc 3).
DECALAGE_HPI = 2
hpi = pd.read_csv(EXTERNES / "hpi_at_state.csv", header=None, names=["etat", "annee", "trimestre", "indice"])
hpi["publie"] = np.asarray(vers_numero(hpi["annee"] * 100 + 3 * hpi["trimestre"]), dtype=np.int64) + DECALAGE_HPI
hpi = hpi.sort_values("publie")[["etat", "publie", "indice"]]


def prix_publie(etats, numeros):
    """Dernier prix FHFA publié au mois `numeros`, pour l'État de chaque prêt (NaN : pas de série)."""
    t = pd.DataFrame({"etat": etats, "numero": np.asarray(numeros, dtype=np.int64), "i": np.arange(len(etats))})
    t = pd.merge_asof(t.sort_values("numero"), hpi, left_on="numero", right_on="publie", by="etat",
                      direction="backward")
    return t.sort_values("i")["indice"].to_numpy(dtype=np.float64)


mois_origine_p = np.asarray(mois_origination(prets["first_payment_date_"]), dtype=np.int64)[pp]
evolution_prix = prix_publie(etat_p, np.full(len(pp), DATE_PORTEFEUILLE)) / prix_publie(etat_p, mois_origine_p)
evolution_prix = np.where(np.isfinite(evolution_prix), evolution_prix, 1.0)   # État sans prix : pas de variation
ltv_origine_p = prets["original_loan_to_value_ltv_"].to_numpy(dtype=np.float64)[pp]
valeur_d = montant / (ltv_origine_p / 100) * evolution_prix                     # NaN si LTV inconnu
BORNES_LGD, VALEURS_LGD = np.asarray(LGD_PAR_LTV[0], dtype=float), np.asarray(LGD_PAR_LTV[1])
assert VALEURS_LGD.max() * max(FACTEURS_LGD) <= 1, "LGD × facteur reste sous 100 % (D8.e : perte proportionnelle)"


def lgd_de(ead, valeur=None):
    """LGD au LTV courant EAD / valeur du bien à la date d (tranches fermées à droite). LTV inconnu : la LGD
    la plus haute (prudent). valeur : une autre valeur du bien (choc des prix, D9.b)."""
    ltv_c = np.minimum(100 * ead / (valeur_d if valeur is None else valeur), LTV_MAX)
    code = np.searchsorted(BORNES_LGD[1:-1], np.nan_to_num(ltv_c, nan=np.inf), side="left")
    return VALEURS_LGD[np.minimum(code, len(VALEURS_LGD) - 1)], ltv_c


lgd_d, ltv_courant_d = lgd_de(solde_d)

# Les étapes : PD à 12 mois à la date d contre PD de la première ligne du prêt.
premiere_ligne = np.full(len(prets), -1, dtype=np.int64)
premiere_ligne[pos[nouveau_pret]] = np.flatnonzero(nouveau_pret)
PD12_D = PD_IFRS9[lp].astype(np.float64)
PD_OCTROI = PD_IFRS9[premiere_ligne[pp]].astype(np.float64)
# Une PD à l'octroi nulle (la classe « FICO inconnu », sans aucun défaut en apprentissage : coefficient
# non estimable en D7) ne permet pas de comparer : le prêt est « non classable », pas en étape 2.
NON_CLASSABLE = PD_OCTROI <= 1e-12
ETAPE_2 = ~NON_CLASSABLE & (PD12_D >= MULTIPLE_ETAPE_2 * PD_OCTROI)
NOMS_TRANCHES_LGD = [f"]{int(a)} ; {int(b)}]" if np.isfinite(b) else f"> {int(a)}" for a, b in
                     zip(BORNES_LGD[:-1], BORNES_LGD[1:])] + ["LTV inconnu"]
code_lgd = np.where(np.isnan(ltv_courant_d), len(VALEURS_LGD),
                    np.minimum(np.searchsorted(BORNES_LGD[1:-1], np.nan_to_num(ltv_courant_d), side="left"),
                               len(VALEURS_LGD) - 1))
d8b = pd.DataFrame({"tranche_ltv_courant": NOMS_TRANCHES_LGD,
                    "lgd": list(VALEURS_LGD) + [VALEURS_LGD.max()],
                    "prets": np.bincount(code_lgd, minlength=len(NOMS_TRANCHES_LGD)),
                    "solde": np.bincount(code_lgd, weights=solde_d, minlength=len(NOMS_TRANCHES_LGD))})
d8b["part_du_solde"] = d8b["solde"] / d8b["solde"].sum()
rapport_pd = PD12_D[~NON_CLASSABLE] / PD_OCTROI[~NON_CLASSABLE]
print(f"\nD8.b Le portefeuille au {vers_aaaamm(DATE_PORTEFEUILLE)} : {nombre(len(lp))} prêts, solde théorique "
      f"{nombre(int(solde_d.sum()))} $ ; PD IFRS 9 à 12 mois moyenne {pct(PD12_D.mean(), 2)}")
print(f"     Étape 2 (PD à 12 mois ≥ {fr(MULTIPLE_ETAPE_2, 1)} × PD à l'octroi) : {nombre(int(ETAPE_2.sum()))} prêts "
      f"({pct(ETAPE_2.mean(), 2)}) ; non classables (PD à l'octroi nulle, FICO inconnu) : "
      f"{nombre(int(NON_CLASSABLE.sum()))} ; PD à 12 mois / PD à l'octroi : de {fr(rapport_pd.min(), 2)} à "
      f"{fr(rapport_pd.max(), 2)} (médiane {fr(np.median(rapport_pd), 2)})")
print("     Régime de taux : " + ", ".join(f"{NOMS_REGIMES[r]} {pct((regime[lp] == r).mean())}" for r in range(NB_R)))
print("     LTV courant et LGD :")
print(d8b.round(4).to_string(index=False))
enregistrer_csv(d8b.round(6).set_index("tranche_ltv_courant"), "D8b_portefeuille.csv")

# --- D8.c  La perte attendue -------------------------------------------------------------------------------------
G_P = CLASSE_RISQUE[lp].astype(np.int64)
assert (G_P >= 0).all() and (numero_case >= 0).all() and (TAUX_TABLE > 0).all(), "rapports de taux de table définis"
TAUX_TABLE_D = TAUX_TABLE[numero_case[classe_anc[lp], regime[lp], G_P]]
REMB_D = PREVU_IFRS9[lp].astype(np.float64)
CODES_PD_P = {v: CODES_D7[v][lp] for v in VARIABLES_DEFAUT}
ANNEES_MAX = int(NB_ANNEES.max())


def projeter(choc, avec_remboursement, suivre=(), valeur=None, remb_depart=None):
    """La perte attendue de chaque prêt du portefeuille sous un scénario (choc du PMMS, en points).
    Renvoie (perte à 12 mois, perte sur la vie, durée de vie attendue en années, détail des prêts suivis).
    valeur : une autre valeur du bien (D9.b). remb_depart : un taux de remboursement à 12 mois qui tient
    DÉJÀ compte du choc (D9.d) ; les années suivantes suivent alors le rapport des taux de table à partir
    de la case du prêt dans le régime du scénario."""
    e_s = ecart[lp].astype(np.float64) - choc
    r_s = np.where(e_s > SEUIL_OCCASION, 2, np.where(e_s < SEUIL_VERROUILLE, 0, 1))
    if remb_depart is None:
        depart, base_table = REMB_D, TAUX_TABLE_D
    else:
        depart, base_table = remb_depart, TAUX_TABLE[numero_case[classe_anc[lp], r_s, G_P]]
    survie = np.ones(len(lp))
    perte_12, perte_vie, duree = np.zeros(len(lp)), np.zeros(len(lp)), np.zeros(len(lp))
    detail = []
    for k in range(1, ANNEES_MAX + 1):
        vivant = k <= NB_ANNEES
        anc_k = anc_d + 12 * (k - 1)
        codes_k = dict(CODES_PD_P, anciennete=en_classes(anc_k, BORNES_REG["anciennete"]))
        pd_k = np.minimum(pd_lignes(MODELE_DEFAUT, codes_k).astype(np.float64) * FACTEUR_PD, 1)
        if avec_remboursement:
            a_k = np.digitize(anc_k, BORNES_ANC[1:-1], right=True)
            remb_k = depart * TAUX_TABLE[numero_case[a_k, r_s, G_P]] / base_table
            remb_k = np.minimum(remb_k, 1 - pd_k)
        else:
            remb_k = np.zeros(len(lp))
        ead_k = solde_apres(anc_k)
        lgd_k, _ = lgd_de(ead_k, valeur)
        actual_k = (1 + r_mois) ** (-(12 * k - 6))
        perte_k = np.where(vivant, survie * pd_k * lgd_k * ead_k * actual_k, 0.0)
        if k == 1:
            perte_12 = perte_k.copy()
        perte_vie += perte_k
        duree += np.where(vivant, survie, 0.0)
        for i in suivre:
            if vivant[i]:
                detail.append({"pret": int(i), "annee_k": k, "survie_debut": survie[i], "remboursement": remb_k[i],
                               "pd": pd_k[i], "ead": ead_k[i], "lgd": lgd_k[i], "actualisation": actual_k[i],
                               "perte": perte_k[i]})
        survie = np.where(vivant, survie * (1 - remb_k - pd_k), survie)
    return perte_12, perte_vie, duree, detail


RESULTATS_D8 = {}
for nom_s, (choc, _) in POIDS_SCENARIOS.items():
    for avec in (True, False):
        RESULTATS_D8[(nom_s, avec)] = projeter(choc, avec)[:3]
NOM_PONDERE = "pondéré (" + " / ".join(pct(p, 0) for _, p in POIDS_SCENARIOS.values()) + ")"
for avec in (True, False):
    RESULTATS_D8[(NOM_PONDERE, avec)] = tuple(sum(p * RESULTATS_D8[(nom_s, avec)][j]
                                                  for nom_s, (_, p) in POIDS_SCENARIOS.items()) for j in range(3))
SOLDE_TOTAL = float(solde_d.sum())
d8c = []
for nom_s in list(POIDS_SCENARIOS) + [NOM_PONDERE]:
    l = {"scenario": nom_s}
    for avec, suffixe in ((True, "avec_remb"), (False, "sans_remb")):
        p12, pvie, duree = RESULTATS_D8[(nom_s, avec)]
        comptab = np.where(ETAPE_2, pvie, p12)
        l.update({f"perte_12_mois_{suffixe}": p12.sum(), f"perte_vie_{suffixe}": pvie.sum(),
                  f"perte_comptabilisee_{suffixe}": comptab.sum(),
                  f"taux_perte_vie_{suffixe}": pvie.sum() / SOLDE_TOTAL,
                  f"duree_de_vie_{suffixe}": float(np.average(duree, weights=solde_d))})
    l["perte_vie_avec_sur_sans"] = l["perte_vie_avec_remb"] / l["perte_vie_sans_remb"]
    d8c.append(l)
d8c = pd.DataFrame(d8c).set_index("scenario")
print("\nD8.c Perte attendue du portefeuille (en $ ; taux = perte sur la vie / solde ; durée de vie attendue en "
      "années, pondérée par le solde) :")
with pd.option_context("display.width", 250):
    print(d8c.T.to_string(float_format=lambda x: f"{x:,.4f}".replace(",", " ") if abs(x) < 100
                          else f"{x:,.0f}".replace(",", " ")))
enregistrer_csv(d8c.round(6), "D8c_perte_attendue.csv")

# --- D8.d  Par classe de risque et par tranche de FICO (scénarios pondérés) ------------------------------------
p12_av, pvie_av, duree_av = RESULTATS_D8[(NOM_PONDERE, True)]
_, pvie_sans, duree_sans = RESULTATS_D8[(NOM_PONDERE, False)]


def par_groupe(code, noms):
    t = pd.DataFrame({"groupe": [noms[c] for c in code], "solde": solde_d, "perte_12_mois": p12_av,
                      "perte_vie_avec_remb": pvie_av, "perte_vie_sans_remb": pvie_sans,
                      "duree_x_solde_avec": duree_av * solde_d, "duree_x_solde_sans": duree_sans * solde_d,
                      "etape_2": ETAPE_2.astype(int), "prets": 1})
    t = t.groupby("groupe", sort=False).sum().reindex([n for n in noms if n in set(t["groupe"])])
    for c in ("perte_12_mois", "perte_vie_avec_remb", "perte_vie_sans_remb"):
        t[f"taux_{c}"] = t[c] / t["solde"]
    t["perte_vie_avec_sur_sans"] = t["perte_vie_avec_remb"] / t["perte_vie_sans_remb"]
    t["duree_de_vie_avec"] = t.pop("duree_x_solde_avec") / t["solde"]
    t["duree_de_vie_sans"] = t.pop("duree_x_solde_sans") / t["solde"]
    return t


d8d_classe = par_groupe(G_P, [f"classe {g + 1}" for g in range(NB_CLASSES_RISQUE)])
NOMS_FICO_D7 = list(TRANCHES_FICO[1]) + ["FICO inconnu"]
d8d_fico = par_groupe(CODES_D7["fico"][lp], NOMS_FICO_D7)
COLONNES_D8D = ["prets", "etape_2", "taux_perte_12_mois", "taux_perte_vie_avec_remb", "taux_perte_vie_sans_remb",
                "perte_vie_avec_sur_sans", "duree_de_vie_avec", "duree_de_vie_sans"]
print(f"\nD8.d Par classe de risque du remboursement (scénarios {NOM_PONDERE}) :")
with pd.option_context("display.width", 250):
    print(d8d_classe[COLONNES_D8D].round(5).to_string())
print("     Par tranche de FICO :")
with pd.option_context("display.width", 250):
    print(d8d_fico[COLONNES_D8D].round(5).to_string())
enregistrer_csv(d8d_classe.round(6), "D8d_par_classe_de_risque.csv")
enregistrer_csv(d8d_fico.round(6), "D8d_par_fico.csv")

# --- D8.e  La sensibilité à la LGD ------------------------------------------------------------------------------
# La perte est proportionnelle à la LGD (aucune LGD × facteur ne dépasse 100 %, contrôle en D8.b).
d8e = pd.DataFrame([{"lgd_multipliee_par": f, "perte_comptabilisee": d8c.loc[NOM_PONDERE, "perte_comptabilisee_avec_remb"] * f,
                     "perte_vie_avec_remb": d8c.loc[NOM_PONDERE, "perte_vie_avec_remb"] * f,
                     "perte_vie_sans_remb": d8c.loc[NOM_PONDERE, "perte_vie_sans_remb"] * f,
                     "taux_perte_vie_avec_remb": d8c.loc[NOM_PONDERE, "taux_perte_vie_avec_remb"] * f}
                    for f in (FACTEURS_LGD[0], 1.0, FACTEURS_LGD[1])]).set_index("lgd_multipliee_par")
print(f"\nD8.e Sensibilité à la LGD (scénarios {NOM_PONDERE}) :")
print(d8e.to_string(float_format=lambda x: f"{x:,.4f}".replace(",", " ") if abs(x) < 100
                    else f"{x:,.0f}".replace(",", " ")))
enregistrer_csv(d8e.round(6), "D8e_sensibilite_lgd.csv")

# --- D8.f  Trois prêts types ---------------------------------------------------------------------------------
# Un prêt par groupe de FICO (moins de 680, 680 à 779, 780 et plus) : celui dont le taux de perte sur la vie
# (scénarios pondérés, avec remboursement) est le plus proche de la médiane du groupe. Détail : scénario central.
GROUPES_FICO = {"FICO < 680": (0, 1), "FICO 680-779": (2, 3), "FICO ≥ 780": (4,)}
taux_vie = pvie_av / solde_d
choisis = {}
for nom_g, codes_g in GROUPES_FICO.items():
    dans = np.flatnonzero(np.isin(CODES_D7["fico"][lp], codes_g))
    choisis[nom_g] = int(dans[np.argmin(np.abs(taux_vie[dans] - np.median(taux_vie[dans])))])
NOM_CENTRAL = next(iter(POIDS_SCENARIOS))
lignes_d8f = []
for avec, texte in ((True, "avec remboursement"), (False, "sans remboursement")):
    detail = projeter(POIDS_SCENARIOS[NOM_CENTRAL][0], avec, suivre=list(choisis.values()))[3]
    nom_de = {i: g for g, i in choisis.items()}
    for d in detail:
        lignes_d8f.append({"pret_type": nom_de[d.pop("pret")], "version": texte, **d})
d8f = pd.DataFrame(lignes_d8f)
d8f_resume = pd.DataFrame([{"pret_type": g, "fico": prets["classic_fico_"].to_numpy()[pp[i]],
                            "ltv_origine": ltv_origine_p[i], "ltv_courant": ltv_courant_d[i],
                            "anciennete": int(anc_d[i]), "annees_restantes": int(NB_ANNEES[i]),
                            "regime": NOMS_REGIMES[regime[lp][i]], "classe_de_risque": int(G_P[i]) + 1,
                            "solde": solde_d[i], "remboursement_12_mois": REMB_D[i], "pd_12_mois": PD12_D[i],
                            "perte_vie_avec_remb": pvie_av[i], "perte_vie_sans_remb": pvie_sans[i],
                            "duree_de_vie_avec": duree_av[i], "duree_de_vie_sans": duree_sans[i]}
                           for g, i in choisis.items()]).set_index("pret_type")
print("\nD8.f Trois prêts types (le plus proche de la perte médiane de son groupe de FICO) :")
with pd.option_context("display.width", 250):
    print(d8f_resume.T.to_string())
print(f"     Année par année, scénario {NOM_CENTRAL} (les 5 premières années de chaque prêt) :")
with pd.option_context("display.width", 250, "display.max_rows", 100):
    print(d8f[d8f["annee_k"] <= 5].round(5).to_string(index=False))
enregistrer_csv(d8f_resume.round(6), "D8f_prets_types.csv")
enregistrer_csv(d8f.round(6).set_index(["pret_type", "version", "annee_k"]), "D8f_prets_types_par_annee.csv")
print("    -> sorties/bloc4/D8a_marge_pd.csv, D8a_pd_hors_temps.csv, D8b_portefeuille.csv, D8c_perte_attendue.csv, "
      "D8d_par_classe_de_risque.csv, D8d_par_fico.csv, D8e_sensibilite_lgd.csv, D8f_prets_types.csv, "
      "D8f_prets_types_par_annee.csv")



# ===========================================================================
# D8.g. COMPARAISON FINANCIERE DES TROIS MODELES
# ===========================================================================
# Objectif :
# Comparer les consequences financieres du choix du modele
# de remboursement anticipe.
#
# Modeles :
#   - Regression logistique
#   - LightGBM
#   - Hybride
#
# Deux comparaisons :
#   1. Marge IFRS 9 commune aux trois modeles.
#   2. Marge IFRS 9 propre a chaque modele.
#
# Toutes les autres hypotheses sont identiques :
#   - Portefeuille de mars 2025
#   - Modele de PD et marge de PD
#   - LGD
#   - EAD
#   - Actualisation
#   - Matrice de projection D6
#   - Scenarios et ponderations
#
# Aucun changement du modele final D4-D10.

print("\n" + "=" * 80)
print("D8.g COMPARAISON FINANCIERE DES TROIS MODELES")
print("=" * 80)

# Cette comparaison reproduit le D8 actuel,
# construit avec le modele hybride sans recalage.

assert NOM_FINAL == NOM_HYB, (
    "D8.g suppose que l'hybride a ete retenu en D1"
)

assert not RECALAGE_GARDE, (
    "D8.g suppose le modele sans recalage"
)

MODELES_D8G = {
    "Regression": NOM_REG,
    "LightGBM": NOM_LGB,
    "Hybride": NOM_HYB
}

MASQUE_HT_D8G = MASQUES["hors temps"]

# Conservation des parametres du moteur D8
REMB_D_ORIGINAL_D8G = REMB_D.copy()

lignes_statistiques_d8g = []
lignes_marges_d8g = []
lignes_marges_annuelles_d8g = []
lignes_financieres_d8g = []

# ---------------------------------------------------------------------------
# D8.g.1 - Performances statistiques des trois modeles
# ---------------------------------------------------------------------------

for nom, cle_modele in MODELES_D8G.items():

    prevu = PREVISIONS[cle_modele]

    r = mesures(
        prevu[MASQUE_HT_D8G],
        Y[MASQUE_HT_D8G]
    )

    lignes_statistiques_d8g.append({

        "modele": nom,

        "auc_hors_temps": r["auc"],

        "gini_hors_temps": (
            2 * r["auc"] - 1
        ),

        "brier_hors_temps": r["brier"],

        "log_loss_hors_temps": r["log_loss"],

        "calibration_hors_temps": (
            r["erreur_calibration"]
        ),

        "taux_observe_hors_temps": (
            r["taux_Y_observe"]
        ),

        "taux_prevu_hors_temps": (
            r["taux_Y_prevu"]
        ),

        "ratio_hors_temps": (
            r["prevu_sur_observe"]
        ),

        "surestimation_ra_pct": (
            100 * (r["prevu_sur_observe"] - 1)
        ),

        "ra_brut_portefeuille": float(
            prevu[lp].mean()
        ),

        "ra_brut_portefeuille_pondere_solde": (
            float(np.average(
                prevu[lp],
                weights=solde_d
            ))
        )
    })

d8g_statistiques = pd.DataFrame(
    lignes_statistiques_d8g
).set_index("modele")

# ---------------------------------------------------------------------------
# D8.g.2 - Marge de prudence propre a chaque modele
# ---------------------------------------------------------------------------
# Meme regle que D4 :
#
# Marge = max |ln(prevu / observe)|
# sur les prets du test 2016-2020.
#
# Facteur IFRS 9 = exp(-marge)
# Facteur ALM    = exp(+marge)
#
# Aucune utilisation du hors temps pour fixer la marge.

FACTEURS_D8G = {}

for nom, cle_modele in MODELES_D8G.items():

    prevu = PREVISIONS[cle_modele]

    erreurs_annuelles = {}

    for t in ANNEES_MARGE:

        m = (
            MASQUES["test"]
            & (annee_ligne == t)
        )

        assert m.any(), (
            f"D8.g : annee {t} absente"
        )

        observe = float(Y[m].mean())

        prevision = float(
            prevu[m].astype(np.float64).mean()
        )

        assert observe > 0
        assert prevision > 0

        ratio = prevision / observe

        erreur = abs(np.log(ratio))

        erreurs_annuelles[t] = erreur

        lignes_marges_annuelles_d8g.append({

            "modele": nom,

            "annee": int(t),

            "taux_observe": observe,

            "taux_prevu": prevision,

            "prevu_sur_observe": ratio,

            "erreur_niveau": erreur

        })

    marge_modele = max(
        erreurs_annuelles.values()
    )

    annee_marge_modele = max(
        erreurs_annuelles,
        key=erreurs_annuelles.get
    )

    facteur_ifrs9_modele = np.exp(
        -marge_modele
    )

    facteur_alm_modele = np.exp(
        marge_modele
    )

    FACTEURS_D8G[nom] = (
        facteur_ifrs9_modele
    )

    lignes_marges_d8g.append({

        "modele": nom,

        "marge_specifique": marge_modele,

        "annee_marge": int(
            annee_marge_modele
        ),

        "facteur_ifrs9_specifique": (
            facteur_ifrs9_modele
        ),

        "facteur_alm_specifique": (
            facteur_alm_modele
        ),

        "facteur_ifrs9_commun": (
            FACTEUR_IFRS9
        ),

        "reduction_ra_specifique_pct": (
            100 * (1 - facteur_ifrs9_modele)
        )
    })

d8g_marges = pd.DataFrame(
    lignes_marges_d8g
).set_index("modele")

d8g_marges_annuelles = pd.DataFrame(
    lignes_marges_annuelles_d8g
).set_index(["modele", "annee"])

# Verification : la marge de l'hybride
# doit reproduire celle calculee dans D4.

assert np.isclose(
    FACTEURS_D8G["Hybride"],
    FACTEUR_IFRS9,
    atol=1e-7
), "D8.g : marge hybride differente de D4"

# ---------------------------------------------------------------------------
# D8.g.3 - Fonction de synthese financiere
# ---------------------------------------------------------------------------

def synthese_financiere_d8g(
    nom_modele,
    convention,
    nom_scenario,
    choc,
    facteur,
    resultat_avec,
    resultat_sans,
    ra_initial
):

    p12, pvie, duree = resultat_avec

    p12_sans, pvie_sans, duree_sans = (
        resultat_sans
    )

    ecl12 = float(p12.sum())

    eclvie = float(pvie.sum())

    ecl12_sans = float(p12_sans.sum())

    eclvie_sans = float(pvie_sans.sum())

    duree_moyenne = float(
        np.average(
            duree,
            weights=solde_d
        )
    )

    duree_moyenne_sans = float(
        np.average(
            duree_sans,
            weights=solde_d
        )
    )

    provision = float(
        np.where(
            ETAPE_2,
            pvie,
            p12
        ).sum()
    )

    return {

        "modele": nom_modele,

        "convention_marge": convention,

        "scenario": nom_scenario,

        "choc_taux_points": choc,

        "facteur_ifrs9": facteur,

        "ra_12_mois_moyen": float(
            ra_initial.mean()
        ),

        "ra_12_mois_pondere_solde": float(
            np.average(
                ra_initial,
                weights=solde_d
            )
        ),

        "ecl_12_mois": ecl12,

        "ecl_12_mois_sans_ra": ecl12_sans,

        "ecl_lifetime": eclvie,

        "ecl_lifetime_sans_ra": eclvie_sans,

        "reduction_ecl_lifetime": (
            eclvie_sans - eclvie
        ),

        "reduction_ecl_lifetime_pct": (
            100 * (1 - eclvie / eclvie_sans)
        ),

        "taux_perte_lifetime": (
            eclvie / SOLDE_TOTAL
        ),

        "duree_de_vie": duree_moyenne,

        "duree_de_vie_sans_ra": (
            duree_moyenne_sans
        ),

        "reduction_duree_annees": (
            duree_moyenne_sans
            - duree_moyenne
        ),

        "reduction_duree_pct": (
            100 * (
                1 - duree_moyenne
                / duree_moyenne_sans
            )
        ),

        "provision_simulee": provision
    }


# ---------------------------------------------------------------------------
# D8.g.4 - Projection financiere des trois modeles
# ---------------------------------------------------------------------------
# Le moteur projeter() utilise REMB_D comme
# probabilite initiale de remboursement.
#
# On remplace temporairement REMB_D par les
# probabilites du modele compare.
#
# La matrice D6 et les autres hypotheses
# restent strictement identiques.
#
# IMPORTANT :
# Ne pas utiliser remb_depart= ici.
# Cet argument correspond au traitement D9.d,
# dans lequel le choc est deja integre au taux initial.
#
# Nous voulons reproduire exactement la
# convention de projection de D8.c.

RESULTATS_D8G = {}

CONVENTIONS_D8G = [
    "marge commune",
    "marge specifique"
]

try:

    for convention in CONVENTIONS_D8G:

        for nom, cle_modele in MODELES_D8G.items():

            print(
                f"\nProjection : {nom}"
                f" | {convention}"
            )

            if convention == "marge commune":

                facteur = FACTEUR_IFRS9

            else:

                facteur = FACTEURS_D8G[nom]

            # Probabilites du modele a la date
            # du portefeuille de mars 2025.

            ra_brut = PREVISIONS[
                cle_modele
            ][lp].astype(np.float64)

            assert np.isfinite(ra_brut).all()

            assert (
                (ra_brut >= 0)
                & (ra_brut <= 1)
            ).all()

            # Meme convention de precision que D4.
            REMB_D = (
                ra_brut * facteur
            ).astype(
                np.float32
            ).astype(
                np.float64
            )

            resultats_scenarios = {}

            ra_scenarios = {}

            # Projection par scenario
            for nom_s, (
                choc,
                poids
            ) in POIDS_SCENARIOS.items():

                # Le moteur D8 applique lui-meme
                # les rapports de taux de table.

                resultat_avec = projeter(
                    choc,
                    True
                )[:3]

                # Sans remboursement, le resultat
                # est identique pour les trois modeles.

                resultat_sans = RESULTATS_D8[
                    (nom_s, False)
                ]

                resultats_scenarios[nom_s] = (
                    resultat_avec
                )

                # RA de la premiere annee
                # apres transmission du scenario
                # par la matrice D6.

                ecart_s = (
                    ecart[lp].astype(np.float64)
                    - choc
                )

                regime_s = np.where(

                    ecart_s > SEUIL_OCCASION,

                    2,

                    np.where(
                        ecart_s < SEUIL_VERROUILLE,
                        0,
                        1
                    )
                )

                table_s = TAUX_TABLE[
                    numero_case[
                        classe_anc[lp],
                        regime_s,
                        G_P
                    ]
                ]

                # PD de premiere annee identique
                # a celle utilisee dans projeter().

                codes_pd_1 = dict(
                    CODES_PD_P,
                    anciennete=en_classes(
                        anc_d,
                        BORNES_REG["anciennete"]
                    )
                )

                pd_1 = np.minimum(

                    pd_lignes(
                        MODELE_DEFAUT,
                        codes_pd_1
                    ).astype(np.float64)

                    * FACTEUR_PD,

                    1
                )

                ra_scenario = np.minimum(

                    REMB_D
                    * table_s
                    / TAUX_TABLE_D,

                    1 - pd_1
                )

                ra_scenarios[nom_s] = (
                    ra_scenario
                )

                RESULTATS_D8G[
                    (
                        convention,
                        nom,
                        nom_s
                    )
                ] = resultat_avec

                lignes_financieres_d8g.append(

                    synthese_financiere_d8g(

                        nom,

                        convention,

                        nom_s,

                        choc,

                        facteur,

                        resultat_avec,

                        resultat_sans,

                        ra_scenario
                    )
                )

            # ---------------------------------------------------------------
            # Projection ponderee
            # ---------------------------------------------------------------

            resultat_pondere = tuple(

                sum(

                    poids
                    * resultats_scenarios[nom_s][j]

                    for nom_s, (
                        _,
                        poids
                    ) in POIDS_SCENARIOS.items()
                )

                for j in range(3)
            )

            ra_pondere = sum(

                poids * ra_scenarios[nom_s]

                for nom_s, (
                    _,
                    poids
                ) in POIDS_SCENARIOS.items()
            )

            RESULTATS_D8G[
                (
                    convention,
                    nom,
                    NOM_PONDERE
                )
            ] = resultat_pondere

            lignes_financieres_d8g.append(

                synthese_financiere_d8g(

                    nom,

                    convention,

                    NOM_PONDERE,

                    np.nan,

                    facteur,

                    resultat_pondere,

                    RESULTATS_D8[
                        (NOM_PONDERE, False)
                    ],

                    ra_pondere
                )
            )

finally:

    # Restauration obligatoire du modele initial.
    # Meme si une erreur survient pendant D8.g.

    REMB_D = REMB_D_ORIGINAL_D8G.copy()


d8g_finances = pd.DataFrame(
    lignes_financieres_d8g
).set_index([
    "convention_marge",
    "modele",
    "scenario"
])

# ---------------------------------------------------------------------------
# D8.g.5 - Controle de coherence avec D8.c
# ---------------------------------------------------------------------------
# L'hybride doit reproduire les resultats
# deja obtenus dans D8.c.

for convention in CONVENTIONS_D8G:

    for nom_s in list(
        POIDS_SCENARIOS
    ) + [NOM_PONDERE]:

        resultat_reference = RESULTATS_D8[
            (nom_s, True)
        ]

        resultat_hybride = RESULTATS_D8G[
            (
                convention,
                "Hybride",
                nom_s
            )
        ]

        for j in range(3):

            assert np.allclose(

                resultat_reference[j],

                resultat_hybride[j],

                rtol=1e-6,

                atol=1e-5

            ), (
                f"D8.g : incoherence hybride "
                f"{convention}, {nom_s}, "
                f"indicateur {j}"
            )

# ---------------------------------------------------------------------------
# D8.g.6 - Sensibilite financiere aux taux
# ---------------------------------------------------------------------------

SCENARIO_BAISSE_D8G = min(

    POIDS_SCENARIOS,

    key=lambda s: POIDS_SCENARIOS[s][0]
)

SCENARIO_HAUSSE_D8G = max(

    POIDS_SCENARIOS,

    key=lambda s: POIDS_SCENARIOS[s][0]
)

lignes_sensibilites_d8g = []

for convention in CONVENTIONS_D8G:

    for nom in MODELES_D8G:

        central = d8g_finances.loc[
            (
                convention,
                nom,
                NOM_CENTRAL
            )
        ]

        for nom_s, (
            choc,
            poids
        ) in POIDS_SCENARIOS.items():

            scenario = d8g_finances.loc[
                (
                    convention,
                    nom,
                    nom_s
                )
            ]

            lignes_sensibilites_d8g.append({

                "convention_marge": convention,

                "modele": nom,

                "scenario": nom_s,

                "choc_taux_points": choc,

                "ra_12_mois": (
                    scenario["ra_12_mois_moyen"]
                ),

                "variation_ra_pct": 100 * (

                    scenario["ra_12_mois_moyen"]

                    / central["ra_12_mois_moyen"]

                    - 1
                ),

                "ecl_lifetime": (
                    scenario["ecl_lifetime"]
                ),

                "variation_ecl_pct": 100 * (

                    scenario["ecl_lifetime"]

                    / central["ecl_lifetime"]

                    - 1
                ),

                "variation_ecl_dollars": (

                    scenario["ecl_lifetime"]

                    - central["ecl_lifetime"]
                ),

                "duree_de_vie": (
                    scenario["duree_de_vie"]
                ),

                "variation_duree_annees": (

                    scenario["duree_de_vie"]

                    - central["duree_de_vie"]
                ),

                "variation_duree_pct": 100 * (

                    scenario["duree_de_vie"]

                    / central["duree_de_vie"]

                    - 1
                )
            })

d8g_sensibilites = pd.DataFrame(
    lignes_sensibilites_d8g
).set_index([
    "convention_marge",
    "modele",
    "scenario"
])

# ---------------------------------------------------------------------------
# D8.g.7 - Tableau final de comparaison
# ---------------------------------------------------------------------------

lignes_synthese_d8g = []

for convention in CONVENTIONS_D8G:

    reference_hybride = d8g_finances.loc[
        (
            convention,
            "Hybride",
            NOM_PONDERE
        )
    ]

    for nom in MODELES_D8G:

        stat = d8g_statistiques.loc[nom]

        finance = d8g_finances.loc[
            (
                convention,
                nom,
                NOM_PONDERE
            )
        ]

        baisse = d8g_sensibilites.loc[
            (
                convention,
                nom,
                SCENARIO_BAISSE_D8G
            )
        ]

        hausse = d8g_sensibilites.loc[
            (
                convention,
                nom,
                SCENARIO_HAUSSE_D8G
            )
        ]

        lignes_synthese_d8g.append({

            "convention_marge": convention,

            "modele": nom,

            "auc_hors_temps": (
                stat["auc_hors_temps"]
            ),

            "brier_hors_temps": (
                stat["brier_hors_temps"]
            ),

            "calibration_hors_temps": (
                stat["calibration_hors_temps"]
            ),

            "surestimation_ra_pct": (
                stat["surestimation_ra_pct"]
            ),

            "facteur_ifrs9": (
                finance["facteur_ifrs9"]
            ),

            "ra_brut_portefeuille_pct": (
                100 * stat["ra_brut_portefeuille"]
            ),

            "ra_pondere_scenarios_pct": (
                100 * finance["ra_12_mois_moyen"]
            ),

            "duree_de_vie_annees": (
                finance["duree_de_vie"]
            ),

            "duree_sans_ra_annees": (
                finance["duree_de_vie_sans_ra"]
            ),

            "ecl_12_mois_MUSD": (
                finance["ecl_12_mois"] / 1e6
            ),

            "ecl_lifetime_MUSD": (
                finance["ecl_lifetime"] / 1e6
            ),

            "ecl_sans_ra_MUSD": (
                finance["ecl_lifetime_sans_ra"]
                / 1e6
            ),

            "reduction_ecl_MUSD": (
                finance["reduction_ecl_lifetime"]
                / 1e6
            ),

            "reduction_ecl_pct": (
                finance["reduction_ecl_lifetime_pct"]
            ),

            "ecart_ecl_vs_hybride_MUSD": (

                finance["ecl_lifetime"]

                - reference_hybride["ecl_lifetime"]

            ) / 1e6,

            "ecart_ecl_vs_hybride_pct": 100 * (

                finance["ecl_lifetime"]

                / reference_hybride["ecl_lifetime"]

                - 1
            ),

            "ecart_duree_vs_hybride_annees": (

                finance["duree_de_vie"]

                - reference_hybride["duree_de_vie"]
            ),

            "sensibilite_ra_baisse_taux_pct": (
                baisse["variation_ra_pct"]
            ),

            "sensibilite_ra_hausse_taux_pct": (
                hausse["variation_ra_pct"]
            ),

            "sensibilite_ecl_baisse_taux_pct": (
                baisse["variation_ecl_pct"]
            ),

            "sensibilite_ecl_hausse_taux_pct": (
                hausse["variation_ecl_pct"]
            ),

            "sensibilite_duree_baisse_taux_annees": (
                baisse["variation_duree_annees"]
            ),

            "sensibilite_duree_hausse_taux_annees": (
                hausse["variation_duree_annees"]
            ),

            "provision_simulee_MUSD": (
                finance["provision_simulee"] / 1e6
            )
        })

d8g_synthese = pd.DataFrame(
    lignes_synthese_d8g
).set_index([
    "convention_marge",
    "modele"
])

# ---------------------------------------------------------------------------
# D8.g.8 - Affichage des resultats
# ---------------------------------------------------------------------------

print("\nD8.g.1 Performances statistiques :")

print(
    d8g_statistiques.round(6).T.to_string()
)

print("\nD8.g.2 Marges de prudence :")

print(
    d8g_marges.round(6).T.to_string()
)

for convention in CONVENTIONS_D8G:

    print("\n" + "-" * 80)

    print(
        f"D8.g COMPARAISON : "
        f"{convention.upper()}"
    )

    print("-" * 80)

    with pd.option_context(

        "display.width", 250,

        "display.max_columns", 20,

        "display.max_rows", 100

    ):

        print(

            d8g_synthese.loc[
                convention
            ].round(4).T.to_string()
        )

print("\nD8.g Sensibilite aux taux :")

with pd.option_context(
    "display.width", 250,
    "display.max_columns", 20
):

    print(
        d8g_sensibilites.round(4).to_string()
    )

print(
    "\nControle D8.c : "
    "les resultats de l'hybride sont reproduits."
)

# ---------------------------------------------------------------------------
# D8.g.9 - Enregistrement des sorties
# ---------------------------------------------------------------------------

enregistrer_csv(

    d8g_statistiques.round(6),

    "D8g1_comparaison_statistique.csv"
)

enregistrer_csv(

    d8g_marges_annuelles.round(6),

    "D8g2_marges_par_annee.csv"
)

enregistrer_csv(

    d8g_marges.round(6),

    "D8g3_marges_par_modele.csv"
)

enregistrer_csv(

    d8g_finances.round(6),

    "D8g4_comparaison_financiere_scenarios.csv"
)

enregistrer_csv(

    d8g_sensibilites.round(6),

    "D8g5_sensibilite_taux_modeles.csv"
)

enregistrer_csv(

    d8g_synthese.round(6),

    "D8g6_synthese_trois_modeles.csv"
)

print("\n    -> sorties/bloc4/")

print("       D8g1_comparaison_statistique.csv")
print("       D8g2_marges_par_annee.csv")
print("       D8g3_marges_par_modele.csv")
print("       D8g4_comparaison_financiere_scenarios.csv")
print("       D8g5_sensibilite_taux_modeles.csv")
print("       D8g6_synthese_trois_modeles.csv")

# D8.g est une analyse comparative.
# Aucun changement du modele final.
# REMB_D a ete restaure.
# D9 et D10 restent inchanges.


# ===========================================================================
# D8.h. COMPARAISON LIFETIME DES MATRICES 9 ET 118 SEGMENTS
# ===========================================================================
# Objectif :
# Mesurer les consequences financieres de la simplification
# de la segmentation du portefeuille.
#
# Matrice simple :
#   3 anciennetes x 3 regimes de taux = 9 segments.
#
# Matrice enrichie :
#   Anciennete x regime de taux x classe de risque.
#   118 segments apres fusion.
#
# Toutes les autres hypotheses restent identiques :
#   - Modele hybride
#   - Probabilites individuelles initiales de RA
#   - Marge IFRS 9
#   - PD et marge de PD
#   - LGD et EAD
#   - Actualisation
#   - Scenarios et ponderations
#
# Aucun changement automatique du modele final.

print("\n" + "=" * 80)
print("D8.h COMPARAISON LIFETIME DES MATRICES")
print("=" * 80)

# ---------------------------------------------------------------------------
# D8.h.1 - Verification des matrices
# ---------------------------------------------------------------------------

NB_SEGMENTS_SIMPLE_D8H = NB_ANC * NB_R

NB_SEGMENTS_ENRICHIE_D8H = len(TAUX_TABLE)

NOM_SIMPLE_D8H = (
    f"Matrice {NB_SEGMENTS_SIMPLE_D8H} segments"
)

NOM_ENRICHIE_D8H = (
    f"Matrice {NB_SEGMENTS_ENRICHIE_D8H} segments"
)

assert len(TAUX_TABLE_SANS) == (
    NB_SEGMENTS_SIMPLE_D8H
)

assert np.isfinite(TAUX_TABLE_SANS).all()
assert np.isfinite(TAUX_TABLE).all()

assert (TAUX_TABLE_SANS > 0).all()
assert (TAUX_TABLE > 0).all()

assert (TAUX_TABLE_SANS <= 1).all()
assert (TAUX_TABLE <= 1).all()

print(
    f"    Matrice simple : "
    f"{NB_SEGMENTS_SIMPLE_D8H} segments"
)

print(
    f"    Matrice enrichie : "
    f"{NB_SEGMENTS_ENRICHIE_D8H} segments"
)

# ---------------------------------------------------------------------------
# D8.h.2 - Construction de la matrice simple
# ---------------------------------------------------------------------------
# La fonction projeter() de D8.c utilise :
#
# TAUX_TABLE[numero_case[anciennete, regime, classe]]
#
# Pour reutiliser exactement le meme moteur,
# nous construisons une correspondance dans laquelle
# toutes les classes de risque d'un meme couple
# anciennete x regime pointent vers le meme segment.
#
# Les probabilites individuelles initiales restent
# celles du modele hybride.

NUMERO_CASE_SIMPLE_D8H = np.broadcast_to(

    np.arange(
        NB_SEGMENTS_SIMPLE_D8H,
        dtype=np.int64
    ).reshape(
        NB_ANC,
        NB_R,
        1
    ),

    (
        NB_ANC,
        NB_R,
        NB_CLASSES_RISQUE
    )

).copy()

TAUX_TABLE_SIMPLE_D8H = (
    TAUX_TABLE_SANS.astype(np.float64).copy()
)

TAUX_TABLE_SIMPLE_D_D8H = (

    TAUX_TABLE_SIMPLE_D8H[

        NUMERO_CASE_SIMPLE_D8H[

            classe_anc[lp],

            regime[lp],

            G_P
        ]
    ]
)

assert np.allclose(

    TAUX_TABLE_SIMPLE_D_D8H,

    TAUX_TABLE_SANS[CASE_SANS[lp]]
)

# ---------------------------------------------------------------------------
# D8.h.3 - Conservation des parametres originaux
# ---------------------------------------------------------------------------

TAUX_TABLE_ORIGINAL_D8H = TAUX_TABLE

NUMERO_CASE_ORIGINAL_D8H = numero_case

TAUX_TABLE_D_ORIGINAL_D8H = TAUX_TABLE_D

REMB_D_ORIGINAL_D8H = REMB_D.copy()

MATRICES_D8H = {

    NOM_SIMPLE_D8H: (

        TAUX_TABLE_SIMPLE_D8H,

        NUMERO_CASE_SIMPLE_D8H,

        TAUX_TABLE_SIMPLE_D_D8H
    ),

    NOM_ENRICHIE_D8H: (

        TAUX_TABLE_ORIGINAL_D8H,

        NUMERO_CASE_ORIGINAL_D8H,

        TAUX_TABLE_D_ORIGINAL_D8H
    )
}

# ---------------------------------------------------------------------------
# D8.h.4 - Performances statistiques de D6
# ---------------------------------------------------------------------------

lignes_statistiques_d8h = []

for nom, nom_d6, nb_segments in [

    (
        NOM_SIMPLE_D8H,
        NOM_MAT_SANS,
        NB_SEGMENTS_SIMPLE_D8H
    ),

    (
        NOM_ENRICHIE_D8H,
        NOM_MAT,
        NB_SEGMENTS_ENRICHIE_D8H
    )
]:

    for ech in ("test", "hors temps"):

        r = NOTES[(nom_d6, ech)]

        lignes_statistiques_d8h.append({

            "matrice": nom,

            "segments": nb_segments,

            "echantillon": ech,

            "auc": r["auc"],

            "gini": 2 * r["auc"] - 1,

            "brier": r["brier"],

            "log_loss": r["log_loss"],

            "erreur_calibration": (
                r["erreur_calibration"]
            ),

            "prevu_sur_observe": (
                r["prevu_sur_observe"]
            )
        })

d8h_statistiques = pd.DataFrame(
    lignes_statistiques_d8h
).set_index([
    "matrice",
    "echantillon"
])

# ---------------------------------------------------------------------------
# D8.h.5 - Fonction de synthese financiere
# ---------------------------------------------------------------------------

def synthese_financiere_d8h(

    nom_matrice,

    nom_scenario,

    choc,

    resultat_avec,

    resultat_sans,

    ra_initial

):

    p12, pvie, duree = resultat_avec

    p12_sans, pvie_sans, duree_sans = (
        resultat_sans
    )

    ecl12 = float(p12.sum())

    eclvie = float(pvie.sum())

    eclvie_sans = float(
        pvie_sans.sum()
    )

    duree_moyenne = float(

        np.average(
            duree,
            weights=solde_d
        )
    )

    duree_moyenne_sans = float(

        np.average(
            duree_sans,
            weights=solde_d
        )
    )

    return {

        "matrice": nom_matrice,

        "segments": len(
            MATRICES_D8H[nom_matrice][0]
        ),

        "scenario": nom_scenario,

        "choc_taux_points": choc,

        "prets": len(lp),

        "encours": SOLDE_TOTAL,

        "ra_12_mois_moyen": float(
            ra_initial.mean()
        ),

        "ra_12_mois_pondere_solde": float(

            np.average(
                ra_initial,
                weights=solde_d
            )
        ),

        "ecl_12_mois": ecl12,

        "ecl_12_mois_sans_ra": float(
            p12_sans.sum()
        ),

        "ecl_lifetime": eclvie,

        "ecl_lifetime_sans_ra": eclvie_sans,

        "reduction_ecl_dollars": (
            eclvie_sans - eclvie
        ),

        "reduction_ecl_pct": (

            100 * (
                1 - eclvie / eclvie_sans
            )
        ),

        "taux_perte_lifetime": (
            eclvie / SOLDE_TOTAL
        ),

        "duree_de_vie": duree_moyenne,

        "duree_de_vie_sans_ra": (
            duree_moyenne_sans
        ),

        "reduction_duree_annees": (

            duree_moyenne_sans
            - duree_moyenne
        ),

        "reduction_duree_pct": (

            100 * (

                1 - duree_moyenne
                / duree_moyenne_sans
            )
        ),

        "provision_simulee": float(

            np.where(
                ETAPE_2,
                pvie,
                p12
            ).sum()
        )
    }


# ---------------------------------------------------------------------------
# D8.h.6 - Projection financiere des deux matrices
# ---------------------------------------------------------------------------

RESULTATS_D8H = {}

lignes_financieres_d8h = []

# PD de premiere annee :
# identique pour les deux matrices.

codes_pd_1_d8h = dict(

    CODES_PD_P,

    anciennete=en_classes(

        anc_d,

        BORNES_REG["anciennete"]
    )
)

PD_1_D8H = np.minimum(

    pd_lignes(

        MODELE_DEFAUT,

        codes_pd_1_d8h

    ).astype(np.float64)

    * FACTEUR_PD,

    1
)

try:

    for nom_matrice, (

        table,

        correspondance,

        table_depart

    ) in MATRICES_D8H.items():

        print(
            f"\nProjection : {nom_matrice}"
        )

        # Modification temporaire de la matrice.
        # Aucun changement du score individuel.

        TAUX_TABLE = table

        numero_case = correspondance

        TAUX_TABLE_D = table_depart

        REMB_D = REMB_D_ORIGINAL_D8H.copy()

        resultats_scenarios = {}

        ra_scenarios = {}

        for nom_s, (

            choc,

            poids

        ) in POIDS_SCENARIOS.items():

            print(
                f"    Scenario : {nom_s}"
            )

            # La matrice enrichie a deja ete
            # projetee dans D8.c.
            # On reutilise ses resultats.

            if nom_matrice == NOM_ENRICHIE_D8H:

                resultat_avec = RESULTATS_D8[
                    (nom_s, True)
                ]

            else:

                resultat_avec = projeter(
                    choc,
                    True
                )[:3]

            resultat_sans = RESULTATS_D8[
                (nom_s, False)
            ]

            resultats_scenarios[nom_s] = (
                resultat_avec
            )

            RESULTATS_D8H[
                (nom_matrice, nom_s)
            ] = resultat_avec

            # RA de premiere annee sous
            # le scenario de taux.

            ecart_s = (

                ecart[lp].astype(np.float64)

                - choc
            )

            regime_s = np.where(

                ecart_s > SEUIL_OCCASION,

                2,

                np.where(

                    ecart_s < SEUIL_VERROUILLE,

                    0,

                    1
                )
            )

            taux_table_s = TAUX_TABLE[

                numero_case[

                    classe_anc[lp],

                    regime_s,

                    G_P
                ]
            ]

            ra_scenario = np.minimum(

                REMB_D

                * taux_table_s

                / TAUX_TABLE_D,

                1 - PD_1_D8H
            )

            ra_scenarios[nom_s] = (
                ra_scenario
            )

            lignes_financieres_d8h.append(

                synthese_financiere_d8h(

                    nom_matrice,

                    nom_s,

                    choc,

                    resultat_avec,

                    resultat_sans,

                    ra_scenario
                )
            )

        # ---------------------------------------------------------------
        # Projection ponderee
        # ---------------------------------------------------------------

        resultat_pondere = tuple(

            sum(

                poids

                * resultats_scenarios[nom_s][j]

                for nom_s, (

                    _,

                    poids

                ) in POIDS_SCENARIOS.items()
            )

            for j in range(3)
        )

        ra_pondere = sum(

            poids * ra_scenarios[nom_s]

            for nom_s, (

                _,

                poids

            ) in POIDS_SCENARIOS.items()
        )

        RESULTATS_D8H[

            (nom_matrice, NOM_PONDERE)

        ] = resultat_pondere

        lignes_financieres_d8h.append(

            synthese_financiere_d8h(

                nom_matrice,

                NOM_PONDERE,

                np.nan,

                resultat_pondere,

                RESULTATS_D8[
                    (NOM_PONDERE, False)
                ],

                ra_pondere
            )
        )

finally:

    # Restauration obligatoire de la matrice
    # et des probabilites originales.
    # D9 et D10 ne sont pas modifies.

    TAUX_TABLE = TAUX_TABLE_ORIGINAL_D8H

    numero_case = NUMERO_CASE_ORIGINAL_D8H

    TAUX_TABLE_D = TAUX_TABLE_D_ORIGINAL_D8H

    REMB_D = REMB_D_ORIGINAL_D8H.copy()


d8h_finances = pd.DataFrame(

    lignes_financieres_d8h

).set_index([

    "matrice",

    "scenario"
])

# ---------------------------------------------------------------------------
# D8.h.7 - Controles de coherence
# ---------------------------------------------------------------------------

# 1. La matrice enrichie doit reproduire D8.c.

for nom_s in list(
    POIDS_SCENARIOS
) + [NOM_PONDERE]:

    reference = RESULTATS_D8[
        (nom_s, True)
    ]

    enrichie = RESULTATS_D8H[
        (NOM_ENRICHIE_D8H, nom_s)
    ]

    for j in range(3):

        assert np.allclose(

            reference[j],

            enrichie[j],

            rtol=1e-6,

            atol=1e-5

        ), (
            f"D8.h : incoherence avec D8.c "
            f"pour {nom_s}"
        )

# 2. En scenario central, les probabilites
# individuelles initiales sont identiques.

central_simple = d8h_finances.loc[

    (NOM_SIMPLE_D8H, NOM_CENTRAL)
]

central_enrichie = d8h_finances.loc[

    (NOM_ENRICHIE_D8H, NOM_CENTRAL)
]

assert np.isclose(

    central_simple["ra_12_mois_moyen"],

    central_enrichie["ra_12_mois_moyen"],

    atol=1e-8

), "D8.h : RA initial different en central"

# 3. L'ECL a 12 mois doit rester identique
# avec le moteur annuel actuel.

for nom_s in list(
    POIDS_SCENARIOS
) + [NOM_PONDERE]:

    p12_simple = RESULTATS_D8H[

        (NOM_SIMPLE_D8H, nom_s)

    ][0]

    p12_enrichie = RESULTATS_D8H[

        (NOM_ENRICHIE_D8H, nom_s)

    ][0]

    assert np.allclose(

        p12_simple,

        p12_enrichie,

        rtol=1e-6,

        atol=1e-5

    ), "D8.h : ECL 12 mois differentes"

print("\n    Controles de coherence : OK")

# ---------------------------------------------------------------------------
# D8.h.8 - Comparaison financiere par scenario
# ---------------------------------------------------------------------------

lignes_ecarts_d8h = []

for nom_s in list(
    POIDS_SCENARIOS
) + [NOM_PONDERE]:

    simple = d8h_finances.loc[

        (NOM_SIMPLE_D8H, nom_s)
    ]

    enrichie = d8h_finances.loc[

        (NOM_ENRICHIE_D8H, nom_s)
    ]

    lignes_ecarts_d8h.append({

        "scenario": nom_s,

        "ecl_simple": simple["ecl_lifetime"],

        "ecl_enrichie": enrichie["ecl_lifetime"],

        "ecart_ecl_dollars": (

            simple["ecl_lifetime"]

            - enrichie["ecl_lifetime"]
        ),

        "ecart_ecl_MUSD": (

            simple["ecl_lifetime"]

            - enrichie["ecl_lifetime"]

        ) / 1e6,

        "ecart_ecl_pct": 100 * (

            simple["ecl_lifetime"]

            / enrichie["ecl_lifetime"]

            - 1
        ),

        "duree_simple": simple["duree_de_vie"],

        "duree_enrichie": enrichie["duree_de_vie"],

        "ecart_duree_annees": (

            simple["duree_de_vie"]

            - enrichie["duree_de_vie"]
        ),

        "ecart_duree_pct": 100 * (

            simple["duree_de_vie"]

            / enrichie["duree_de_vie"]

            - 1
        ),

        "ra_simple_pct": (

            100 * simple["ra_12_mois_moyen"]
        ),

        "ra_enrichie_pct": (

            100 * enrichie["ra_12_mois_moyen"]
        ),

        "ecart_ra_points_pct": 100 * (

            simple["ra_12_mois_moyen"]

            - enrichie["ra_12_mois_moyen"]
        )
    })

d8h_ecarts = pd.DataFrame(

    lignes_ecarts_d8h

).set_index("scenario")

# ---------------------------------------------------------------------------
# D8.h.9 - Sensibilite aux taux des deux matrices
# ---------------------------------------------------------------------------

lignes_sensibilites_d8h = []

for nom_matrice in MATRICES_D8H:

    central = d8h_finances.loc[

        (nom_matrice, NOM_CENTRAL)
    ]

    for nom_s, (

        choc,

        poids

    ) in POIDS_SCENARIOS.items():

        scenario = d8h_finances.loc[

            (nom_matrice, nom_s)
        ]

        lignes_sensibilites_d8h.append({

            "matrice": nom_matrice,

            "scenario": nom_s,

            "choc_taux_points": choc,

            "ra_12_mois_pct": (

                100 * scenario["ra_12_mois_moyen"]
            ),

            "variation_ra_pct": 100 * (

                scenario["ra_12_mois_moyen"]

                / central["ra_12_mois_moyen"]

                - 1
            ),

            "ecl_lifetime_MUSD": (

                scenario["ecl_lifetime"] / 1e6
            ),

            "variation_ecl_pct": 100 * (

                scenario["ecl_lifetime"]

                / central["ecl_lifetime"]

                - 1
            ),

            "duree_de_vie": (

                scenario["duree_de_vie"]
            ),

            "variation_duree_annees": (

                scenario["duree_de_vie"]

                - central["duree_de_vie"]
            )
        })

d8h_sensibilites = pd.DataFrame(

    lignes_sensibilites_d8h

).set_index([

    "matrice",

    "scenario"
])

# ---------------------------------------------------------------------------
# D8.h.10 - Comparaison par classe de risque
# ---------------------------------------------------------------------------
# Une faible difference globale peut masquer
# des ecarts importants entre les emprunteurs.
#
# On conserve les 18 classes de D2 comme
# groupes de diagnostic, meme pour la
# projection avec la matrice simple.

p12_simple, pvie_simple, duree_simple = (

    RESULTATS_D8H[
        (NOM_SIMPLE_D8H, NOM_PONDERE)
    ]
)

p12_enrichie, pvie_enrichie, duree_enrichie = (

    RESULTATS_D8H[
        (NOM_ENRICHIE_D8H, NOM_PONDERE)
    ]
)

lignes_classes_d8h = []

for k in range(NB_CLASSES_RISQUE):

    m = G_P == k

    if not m.any():
        continue

    ecl_simple_k = float(
        pvie_simple[m].sum()
    )

    ecl_enrichie_k = float(
        pvie_enrichie[m].sum()
    )

    duree_simple_k = float(

        np.average(

            duree_simple[m],

            weights=solde_d[m]
        )
    )

    duree_enrichie_k = float(

        np.average(

            duree_enrichie[m],

            weights=solde_d[m]
        )
    )

    lignes_classes_d8h.append({

        "classe_de_risque": k + 1,

        "prets": int(m.sum()),

        "encours": float(
            solde_d[m].sum()
        ),

        "ecl_simple": ecl_simple_k,

        "ecl_enrichie": ecl_enrichie_k,

        "ecart_ecl_dollars": (

            ecl_simple_k - ecl_enrichie_k
        ),

        "ecart_ecl_pct": (

            100 * (

                ecl_simple_k

                / ecl_enrichie_k

                - 1
            )

            if ecl_enrichie_k > 0

            else np.nan
        ),

        "duree_simple": duree_simple_k,

        "duree_enrichie": duree_enrichie_k,

        "ecart_duree_annees": (

            duree_simple_k

            - duree_enrichie_k
        )
    })

d8h_classes = pd.DataFrame(

    lignes_classes_d8h

).set_index("classe_de_risque")

# ---------------------------------------------------------------------------
# D8.h.11 - Dispersion individuelle des ecarts
# ---------------------------------------------------------------------------
# Mesure des ecarts pret par pret afin de
# detecter les compensations entre profils.

ecart_ecl_individuel = (

    pvie_simple - pvie_enrichie
)

ecart_duree_individuel = (

    duree_simple - duree_enrichie
)

lignes_dispersion_d8h = []

for nom, ecarts in [

    (
        "ECL Lifetime en dollars",
        ecart_ecl_individuel
    ),

    (
        "Duree de vie en annees",
        ecart_duree_individuel
    )
]:

    lignes_dispersion_d8h.append({

        "indicateur": nom,

        "moyenne": float(
            ecarts.mean()
        ),

        "moyenne_absolue": float(
            np.abs(ecarts).mean()
        ),

        "mediane": float(
            np.median(ecarts)
        ),

        "quantile_05": float(
            np.quantile(ecarts, 0.05)
        ),

        "quantile_25": float(
            np.quantile(ecarts, 0.25)
        ),

        "quantile_75": float(
            np.quantile(ecarts, 0.75)
        ),

        "quantile_95": float(
            np.quantile(ecarts, 0.95)
        ),

        "quantile_95_ecart_absolu": float(

            np.quantile(
                np.abs(ecarts),
                0.95
            )
        ),

        "part_ecart_positif": float(
            (ecarts > 0).mean()
        ),

        "part_ecart_negatif": float(
            (ecarts < 0).mean()
        )
    })

d8h_dispersion = pd.DataFrame(

    lignes_dispersion_d8h

).set_index("indicateur")

# ---------------------------------------------------------------------------
# D8.h.12 - Tableau final de synthese
# ---------------------------------------------------------------------------

SCENARIO_BAISSE_D8H = min(

    POIDS_SCENARIOS,

    key=lambda s: POIDS_SCENARIOS[s][0]
)

SCENARIO_HAUSSE_D8H = max(

    POIDS_SCENARIOS,

    key=lambda s: POIDS_SCENARIOS[s][0]
)

lignes_synthese_d8h = []

for nom_matrice in MATRICES_D8H:

    stat_test = d8h_statistiques.loc[

        (nom_matrice, "test")
    ]

    stat_ht = d8h_statistiques.loc[

        (nom_matrice, "hors temps")
    ]

    finance = d8h_finances.loc[

        (nom_matrice, NOM_PONDERE)
    ]

    central = d8h_finances.loc[

        (nom_matrice, NOM_CENTRAL)
    ]

    baisse = d8h_sensibilites.loc[

        (nom_matrice, SCENARIO_BAISSE_D8H)
    ]

    hausse = d8h_sensibilites.loc[

        (nom_matrice, SCENARIO_HAUSSE_D8H)
    ]

    lignes_synthese_d8h.append({

        "matrice": nom_matrice,

        "nombre_segments": len(

            MATRICES_D8H[nom_matrice][0]
        ),

        "auc_test": stat_test["auc"],

        "auc_hors_temps": stat_ht["auc"],

        "brier_hors_temps": stat_ht["brier"],

        "log_loss_hors_temps": (

            stat_ht["log_loss"]
        ),

        "calibration_hors_temps": (

            stat_ht["erreur_calibration"]
        ),

        "ratio_hors_temps": (

            stat_ht["prevu_sur_observe"]
        ),

        "ra_central_pct": (

            100 * central["ra_12_mois_moyen"]
        ),

        "ra_pondere_pct": (

            100 * finance["ra_12_mois_moyen"]
        ),

        "duree_de_vie_annees": (

            finance["duree_de_vie"]
        ),

        "duree_sans_ra_annees": (

            finance["duree_de_vie_sans_ra"]
        ),

        "ecl_12_mois_MUSD": (

            finance["ecl_12_mois"] / 1e6
        ),

        "ecl_lifetime_MUSD": (

            finance["ecl_lifetime"] / 1e6
        ),

        "ecl_sans_ra_MUSD": (

            finance["ecl_lifetime_sans_ra"]

            / 1e6
        ),

        "reduction_ecl_MUSD": (

            finance["reduction_ecl_dollars"]

            / 1e6
        ),

        "reduction_ecl_pct": (

            finance["reduction_ecl_pct"]
        ),

        "reduction_duree_pct": (

            finance["reduction_duree_pct"]
        ),

        "sensibilite_ra_baisse_taux_pct": (

            baisse["variation_ra_pct"]
        ),

        "sensibilite_ra_hausse_taux_pct": (

            hausse["variation_ra_pct"]
        ),

        "sensibilite_ecl_baisse_taux_pct": (

            baisse["variation_ecl_pct"]
        ),

        "sensibilite_ecl_hausse_taux_pct": (

            hausse["variation_ecl_pct"]
        ),

        "sensibilite_duree_baisse_taux_annees": (

            baisse["variation_duree_annees"]
        ),

        "sensibilite_duree_hausse_taux_annees": (

            hausse["variation_duree_annees"]
        ),

        "provision_simulee_MUSD": (

            finance["provision_simulee"]

            / 1e6
        )
    })

d8h_synthese = pd.DataFrame(

    lignes_synthese_d8h

).set_index("matrice")

# ---------------------------------------------------------------------------
# D8.h.13 - Mesure du gain de simplicite
# ---------------------------------------------------------------------------

reduction_segments_pct = 100 * (

    1

    - NB_SEGMENTS_SIMPLE_D8H

    / NB_SEGMENTS_ENRICHIE_D8H
)

ecart_pondere = d8h_ecarts.loc[
    NOM_PONDERE
]

d8h_bilan = pd.DataFrame([{

    "segments_avant": (

        NB_SEGMENTS_ENRICHIE_D8H
    ),

    "segments_apres": (

        NB_SEGMENTS_SIMPLE_D8H
    ),

    "segments_supprimes": (

        NB_SEGMENTS_ENRICHIE_D8H

        - NB_SEGMENTS_SIMPLE_D8H
    ),

    "reduction_segments_pct": (

        reduction_segments_pct
    ),

    "gain_auc_hors_temps": (

        d8h_synthese.loc[
            NOM_SIMPLE_D8H,
            "auc_hors_temps"
        ]

        - d8h_synthese.loc[
            NOM_ENRICHIE_D8H,
            "auc_hors_temps"
        ]
    ),

    "ecart_ecl_lifetime_MUSD": (

        ecart_pondere["ecart_ecl_MUSD"]
    ),

    "ecart_ecl_lifetime_pct": (

        ecart_pondere["ecart_ecl_pct"]
    ),

    "ecart_duree_annees": (

        ecart_pondere["ecart_duree_annees"]
    ),

    "ecart_duree_pct": (

        ecart_pondere["ecart_duree_pct"]
    ),

    "ecart_ecl_individuel_absolu_moyen": (

        np.abs(ecart_ecl_individuel).mean()
    ),

    "ecart_duree_individuel_absolu_moyen": (

        np.abs(ecart_duree_individuel).mean()
    )

}])

# ---------------------------------------------------------------------------
# D8.h.14 - Affichage des resultats
# ---------------------------------------------------------------------------

print("\nD8.h.1 Comparaison statistique :")

print(

    d8h_statistiques.round(6).to_string()
)

print("\nD8.h.2 Comparaison financiere :")

with pd.option_context(

    "display.width", 250,

    "display.max_columns", 20,

    "display.max_rows", 100

):

    print(

        d8h_synthese.round(4).T.to_string()
    )

print("\nD8.h.3 Ecarts financiers par scenario :")

print(

    d8h_ecarts.round(4).to_string()
)

print("\nD8.h.4 Sensibilite aux taux :")

print(

    d8h_sensibilites.round(4).to_string()
)

print("\nD8.h.5 Comparaison par classe de risque :")

print(

    d8h_classes.round(4).to_string()
)

print("\nD8.h.6 Dispersion individuelle :")

print(

    d8h_dispersion.round(4).to_string()
)

print("\nD8.h.7 Bilan de la simplification :")

print(

    d8h_bilan.round(4).T.to_string()
)

print(

    f"\n    Reduction du nombre de segments : "

    f"{reduction_segments_pct:.2f} %"
)

print(

    f"    Ecart d'ECL Lifetime : "

    f"{ecart_pondere['ecart_ecl_MUSD']:.4f} M$"
)

print(

    f"    Ecart relatif d'ECL Lifetime : "

    f"{ecart_pondere['ecart_ecl_pct']:.4f} %"
)

print(

    f"    Ecart de duree de vie : "

    f"{ecart_pondere['ecart_duree_annees']:.4f} ans"
)

# Aucun seuil de materialite financiere
# n'est impose sans justification bancaire.
#
# La decision finale devra tenir compte :
# - des ecarts financiers agreges ;
# - des ecarts par classe de risque ;
# - des ecarts individuels ;
# - de la sensibilite aux taux ;
# - du gain de simplicite operationnelle.

# ---------------------------------------------------------------------------
# D8.h.15 - Enregistrement des sorties
# ---------------------------------------------------------------------------

enregistrer_csv(

    d8h_statistiques.round(6),

    "D8h1_comparaison_statistique.csv"
)

enregistrer_csv(

    d8h_finances.round(6),

    "D8h2_comparaison_financiere_scenarios.csv"
)

enregistrer_csv(

    d8h_ecarts.round(6),

    "D8h3_ecarts_financiers.csv"
)

enregistrer_csv(

    d8h_sensibilites.round(6),

    "D8h4_sensibilite_taux_matrices.csv"
)

enregistrer_csv(

    d8h_classes.round(6),

    "D8h5_comparaison_par_classe.csv"
)

enregistrer_csv(

    d8h_dispersion.round(6),

    "D8h6_dispersion_individuelle.csv"
)

enregistrer_csv(

    d8h_synthese.round(6),

    "D8h7_synthese_matrices_lifetime.csv"
)

enregistrer_csv(

    d8h_bilan.round(6),

    "D8h8_bilan_simplification.csv"
)

print("\n    -> sorties/bloc4/")

print("       D8h1_comparaison_statistique.csv")
print("       D8h2_comparaison_financiere_scenarios.csv")
print("       D8h3_ecarts_financiers.csv")
print("       D8h4_sensibilite_taux_matrices.csv")
print("       D8h5_comparaison_par_classe.csv")
print("       D8h6_dispersion_individuelle.csv")
print("       D8h7_synthese_matrices_lifetime.csv")
print("       D8h8_bilan_simplification.csv")

# IMPORTANT :
# La matrice originale de 118 segments est restauree.
# Aucun changement automatique de D9 et D10.
# La recommandation finale sera decidee apres
# analyse des resultats de D8.h.


# ===========================================================================
# D8.i. TRAJECTOIRES INDIVIDUELLES DE REMBOURSEMENT LIFETIME
# ===========================================================================
# Objectif :
# Produire les probabilites individuelles de remboursement
# anticipe sur toute la duree de vie restante des prets.
#
# Pour chaque pret, chaque annee et chaque scenario :
#   - Probabilite conditionnelle de remboursement
#   - Probabilite conditionnelle de defaut
#   - Probabilite de survie
#   - Probabilites marginales et cumulees
#   - EAD, LGD, actualisation
#   - ECL annuelle et cumulee
#
# Les hypotheses du moteur D8.c sont conservees.
# La matrice enrichie de 118 segments reste la reference.
# Aucun changement du modele final.
#
# Export progressif en Parquet pour limiter la RAM.

import pyarrow as pa
import pyarrow.parquet as pq

print("\n" + "=" * 80)
print("D8.i TRAJECTOIRES INDIVIDUELLES LIFETIME")
print("=" * 80)

# ---------------------------------------------------------------------------
# D8.i.1 - Parametres et fichiers de sortie
# ---------------------------------------------------------------------------

NB_PRETS_D8I = len(lp)

FICHIER_TRAJECTOIRES_D8I = (
    SORTIES / "D8i1_trajectoires_individuelles.parquet"
)

FICHIER_SYNTHESE_D8I = (
    SORTIES / "D8i2_synthese_individuelle.parquet"
)

# Fichiers temporaires :
# eviter de conserver un fichier incomplet
# si une erreur intervient pendant le calcul.

TEMP_TRAJECTOIRES_D8I = (
    SORTIES / "D8i1_trajectoires_individuelles.tmp"
)

TEMP_SYNTHESE_D8I = (
    SORTIES / "D8i2_synthese_individuelle.tmp"
)

# True : export de toutes les trajectoires.
# False : uniquement les syntheses et les prets types.

EXPORT_COMPLET_D8I = True

TOLERANCE_D8I = 1e-8

assert np.isclose(
    sum(p for _, p in POIDS_SCENARIOS.values()),
    1.0
)

assert len(np.unique(pp)) == NB_PRETS_D8I

assert (NB_ANNEES > 0).all()

assert np.isfinite(REMB_D).all()

assert (TAUX_TABLE_D > 0).all()

print(
    f"    Nombre de prets : {NB_PRETS_D8I:,}"
)

print(
    f"    Horizon maximal : {ANNEES_MAX} ans"
)

print(
    f"    Nombre de scenarios : "
    f"{len(POIDS_SCENARIOS)}"
)

NB_LIGNES_ATTENDUES_D8I = int(

    NB_ANNEES.sum()

    * len(POIDS_SCENARIOS)
)

print(
    f"    Nombre de lignes attendues : "
    f"{NB_LIGNES_ATTENDUES_D8I:,}"
)

# ---------------------------------------------------------------------------
# D8.i.2 - Identification des prets
# ---------------------------------------------------------------------------
# pp est la position du pret dans la base prets.
# Elle correspond a la cle pos utilisee dans D10.
#
# On conserve les trois prets types de D8.f.

ID_PRETS_D8I = pp.astype(np.int32)

PRETS_TYPES_D8I = {

    int(i): nom

    for nom, i in choisis.items()
}

INDICES_TYPES_D8I = np.array(

    list(PRETS_TYPES_D8I),

    dtype=np.int64
)

lignes_types_d8i = []

lignes_annuelles_d8i = []

lignes_controles_d8i = []

lignes_scenarios_d8i = []

# Resultats cumules ponderes par scenario.

RA_CUM_PONDERE_D8I = np.zeros(NB_PRETS_D8I)

PD_CUM_PONDERE_D8I = np.zeros(NB_PRETS_D8I)

SURVIE_PONDEREE_D8I = np.zeros(NB_PRETS_D8I)

ECL12_PONDEREE_D8I = np.zeros(NB_PRETS_D8I)

ECL_VIE_PONDEREE_D8I = np.zeros(NB_PRETS_D8I)

DUREE_PONDEREE_D8I = np.zeros(NB_PRETS_D8I)

writer_d8i = None

writer_synthese_d8i = None

nb_lignes_exportees_d8i = 0

# ---------------------------------------------------------------------------
# D8.i.3 - Fonction d'export progressif
# ---------------------------------------------------------------------------

def ecrire_parquet_d8i(tableau, writer, chemin):

    table_arrow = pa.Table.from_pandas(

        tableau,

        preserve_index=False
    )

    if writer is None:

        writer = pq.ParquetWriter(

            str(chemin),

            table_arrow.schema,

            compression="zstd"
        )

    writer.write_table(table_arrow)

    return writer


# ---------------------------------------------------------------------------
# D8.i.4 - Projection individuelle par scenario
# ---------------------------------------------------------------------------
# Reproduction des equations de projeter() dans D8.c.
#
# RA marginal(k) = Survie(k-1) * RA conditionnel(k)
#
# PD marginale(k) = Survie(k-1) * PD conditionnelle(k)
#
# Survie(k) = Survie(k-1) * (1 - RA(k) - PD(k))
#
# RA cumule(k) = somme des RA marginaux
#
# PD cumulee(k) = somme des PD marginales
#
# ECL(k) = PD marginale(k) * LGD(k) * EAD(k) * DF(k)

try:

    for code_s, (

        nom_s,

        (choc, poids)

    ) in enumerate(POIDS_SCENARIOS.items()):

        print("\n" + "-" * 80)

        print(
            f"Scenario : {nom_s}"
            f" | choc = {choc:+.2f} point"
            f" | poids = {poids:.0%}"
        )

        # Regime de taux sous le scenario.

        ecart_s = (

            ecart[lp].astype(np.float64)

            - choc
        )

        regime_s = np.where(

            ecart_s > SEUIL_OCCASION,

            2,

            np.where(

                ecart_s < SEUIL_VERROUILLE,

                0,

                1
            )
        )

        # Initialisation des trajectoires.

        survie = np.ones(NB_PRETS_D8I)

        ra_cumule = np.zeros(NB_PRETS_D8I)

        pd_cumulee = np.zeros(NB_PRETS_D8I)

        ecl_cumulee = np.zeros(NB_PRETS_D8I)

        ecl_12 = np.zeros(NB_PRETS_D8I)

        duree = np.zeros(NB_PRETS_D8I)

        erreur_probabilites_max = 0.0

        nb_plafonnements = 0

        # -------------------------------------------------------------------
        # D8.i.5 - Projection annee par annee
        # -------------------------------------------------------------------

        for k in range(1, ANNEES_MAX + 1):

            # Prets dont l'echeance contractuelle
            # n'est pas encore atteinte.

            vivant = k <= NB_ANNEES

            indices = np.flatnonzero(vivant)

            if len(indices) == 0:
                break

            # Anciennete au debut de l'annee k.

            anc_k = anc_d + 12 * (k - 1)

            # ---------------------------------------------------------------
            # A. Probabilite conditionnelle de defaut
            # ---------------------------------------------------------------

            codes_k = dict(

                CODES_PD_P,

                anciennete=en_classes(

                    anc_k,

                    BORNES_REG["anciennete"]
                )
            )

            pd_k = np.minimum(

                pd_lignes(

                    MODELE_DEFAUT,

                    codes_k

                ).astype(np.float64)

                * FACTEUR_PD,

                1
            )

            # ---------------------------------------------------------------
            # B. Probabilite conditionnelle de remboursement
            # ---------------------------------------------------------------

            a_k = np.digitize(

                anc_k,

                BORNES_ANC[1:-1],

                right=True
            )

            taux_table_k = TAUX_TABLE[

                numero_case[

                    a_k,

                    regime_s,

                    G_P
                ]
            ]

            ra_avant_plafond = (

                REMB_D

                * taux_table_k

                / TAUX_TABLE_D
            )

            nb_plafonnements += int(

                (

                    vivant

                    & (ra_avant_plafond > 1 - pd_k)

                ).sum()
            )

            # Risques concurrents :
            # RA + PD ne peut pas depasser 100 %.

            ra_k = np.minimum(

                ra_avant_plafond,

                1 - pd_k
            )

            assert np.isfinite(ra_k[vivant]).all()

            assert np.isfinite(pd_k[vivant]).all()

            assert (ra_k[vivant] >= 0).all()

            assert (pd_k[vivant] >= 0).all()

            assert (

                ra_k[vivant] + pd_k[vivant]

                <= 1 + TOLERANCE_D8I

            ).all()

            # ---------------------------------------------------------------
            # C. Probabilites marginales et survie
            # ---------------------------------------------------------------

            survie_debut = survie.copy()

            ra_marginal = np.where(

                vivant,

                survie_debut * ra_k,

                0.0
            )

            pd_marginale = np.where(

                vivant,

                survie_debut * pd_k,

                0.0
            )

            survie_fin = np.where(

                vivant,

                survie_debut * (1 - ra_k - pd_k),

                survie_debut
            )

            # Probabilites cumulees depuis mars 2025.

            ra_cumule += ra_marginal

            pd_cumulee += pd_marginale

            # ---------------------------------------------------------------
            # D. Exposition, LGD et actualisation
            # ---------------------------------------------------------------

            ead_k = solde_apres(anc_k)

            lgd_k, _ = lgd_de(ead_k, None)

            actual_k = (

                1 + r_mois

            ) ** (-(12 * k - 6))

            # ---------------------------------------------------------------
            # E. Contribution annuelle a l'ECL
            # ---------------------------------------------------------------

            ecl_k = np.where(

                vivant,

                pd_marginale

                * lgd_k

                * ead_k

                * actual_k,

                0.0
            )

            ecl_cumulee += ecl_k

            if k == 1:

                ecl_12 = ecl_k.copy()

            duree += np.where(

                vivant,

                survie_debut,

                0.0
            )

            # ---------------------------------------------------------------
            # F. Controle de conservation des probabilites
            # ---------------------------------------------------------------
            # A tout horizon :
            #
            # RA cumule + PD cumulee + Survie = 1

            somme_probabilites = (

                ra_cumule

                + pd_cumulee

                + survie_fin
            )

            erreur_max = float(

                np.max(

                    np.abs(

                        somme_probabilites - 1
                    )
                )
            )

            erreur_probabilites_max = max(

                erreur_probabilites_max,

                erreur_max
            )

            assert erreur_max < TOLERANCE_D8I, (

                f"D8.i : probabilites incoherentes "

                f"pour {nom_s}, annee {k}"
            )

            # ---------------------------------------------------------------
            # G. Identification de l'echeance contractuelle
            # ---------------------------------------------------------------
            # A la derniere annee, la survie restante
            # correspond a la probabilite d'atteindre
            # l'echeance sans RA ni defaut.
            #
            # Elle n'est pas un remboursement anticipe.

            derniere_annee = k == NB_ANNEES

            proba_echeance = np.where(

                derniere_annee,

                survie_fin,

                0.0
            )

            # ---------------------------------------------------------------
            # H. Export des trajectoires individuelles
            # ---------------------------------------------------------------

            if EXPORT_COMPLET_D8I:

                tableau_k = pd.DataFrame({

                    "pos": ID_PRETS_D8I[indices],

                    "scenario": nom_s,

                    "poids_scenario": poids,

                    "choc_taux_points": choc,

                    "annee_k": np.full(

                        len(indices),

                        k,

                        dtype=np.int16
                    ),

                    "anciennete_mois": (

                        anc_k[indices].astype(np.int16)
                    ),

                    "classe_de_risque": (

                        G_P[indices] + 1

                    ).astype(np.int8),

                    "regime": (

                        regime_s[indices].astype(np.int8)
                    ),

                    "derniere_annee": (

                        derniere_annee[indices]
                    ),

                    "ra_conditionnel": ra_k[indices],

                    "pd_conditionnelle": pd_k[indices],

                    "survie_debut": (

                        survie_debut[indices]
                    ),

                    "survie_fin": (

                        survie_fin[indices]
                    ),

                    "ra_marginal": ra_marginal[indices],

                    "ra_cumule": ra_cumule[indices],

                    "pd_marginale": (

                        pd_marginale[indices]
                    ),

                    "pd_cumulee": pd_cumulee[indices],

                    "probabilite_echeance": (

                        proba_echeance[indices]
                    ),

                    "ead": ead_k[indices],

                    "lgd": lgd_k[indices],

                    "actualisation": actual_k[indices],

                    "ecl_annuelle": ecl_k[indices],

                    "ecl_cumulee": ecl_cumulee[indices]

                })

                writer_d8i = ecrire_parquet_d8i(

                    tableau_k,

                    writer_d8i,

                    TEMP_TRAJECTOIRES_D8I
                )

                nb_lignes_exportees_d8i += len(

                    tableau_k
                )

                del tableau_k

            # ---------------------------------------------------------------
            # I. Synthese annuelle du portefeuille
            # ---------------------------------------------------------------
            # On distingue les taux conditionnels
            # des probabilites marginales du portefeuille.

            exposition_survie = float(

                survie_debut[vivant].sum()
            )

            taux_ra_conditionnel_portefeuille = (

                float(ra_marginal.sum())

                / exposition_survie

                if exposition_survie > 0

                else np.nan
            )

            taux_pd_conditionnel_portefeuille = (

                float(pd_marginale.sum())

                / exposition_survie

                if exposition_survie > 0

                else np.nan
            )

            # Probabilite d'etre encore actif
            # apres prise en compte des echeances.

            survie_active_fin = np.where(

                k < NB_ANNEES,

                survie_fin,

                0.0
            )

            proba_echeance_cumulee = np.where(

                k >= NB_ANNEES,

                survie_fin,

                0.0
            )

            lignes_annuelles_d8i.append({

                "scenario": nom_s,

                "poids_scenario": poids,

                "choc_taux_points": choc,

                "annee_k": k,

                "prets_avant_echeance": int(

                    vivant.sum()
                ),

                "prets_actifs_attendus_debut": (

                    exposition_survie
                ),

                "ra_conditionnel_portefeuille": (

                    taux_ra_conditionnel_portefeuille
                ),

                "pd_conditionnelle_portefeuille": (

                    taux_pd_conditionnel_portefeuille
                ),

                "ra_marginaux_attendus": float(

                    ra_marginal.sum()
                ),

                "defauts_marginaux_attendus": float(

                    pd_marginale.sum()
                ),

                "ra_marginal_moyen": float(

                    ra_marginal.mean()
                ),

                "ra_cumule_moyen": float(

                    ra_cumule.mean()
                ),

                "pd_marginale_moyenne": float(

                    pd_marginale.mean()
                ),

                "pd_cumulee_moyenne": float(

                    pd_cumulee.mean()
                ),

                "survie_active_fin_moyenne": float(

                    survie_active_fin.mean()
                ),

                "echeance_cumulee_moyenne": float(

                    proba_echeance_cumulee.mean()
                ),

                "ead_attendue_debut": float(

                    np.sum(

                        np.where(

                            vivant,

                            survie_debut * ead_k,

                            0.0
                        )
                    )
                ),

                "ecl_annuelle": float(

                    ecl_k.sum()
                ),

                "ecl_cumulee": float(

                    ecl_cumulee.sum()
                )
            })

            # ---------------------------------------------------------------
            # J. Trajectoires des trois prets types
            # ---------------------------------------------------------------

            for i in INDICES_TYPES_D8I:

                if not vivant[i]:
                    continue

                lignes_types_d8i.append({

                    "pret_type": PRETS_TYPES_D8I[i],

                    "pos": int(ID_PRETS_D8I[i]),

                    "scenario": nom_s,

                    "poids_scenario": poids,

                    "annee_k": k,

                    "anciennete_mois": int(anc_k[i]),

                    "classe_de_risque": int(G_P[i]) + 1,

                    "regime": NOMS_REGIMES[regime_s[i]],

                    "ra_conditionnel": ra_k[i],

                    "pd_conditionnelle": pd_k[i],

                    "survie_debut": survie_debut[i],

                    "survie_fin": survie_fin[i],

                    "survie_active_fin": (

                        survie_active_fin[i]
                    ),

                    "ra_marginal": ra_marginal[i],

                    "ra_cumule": ra_cumule[i],

                    "pd_marginale": pd_marginale[i],

                    "pd_cumulee": pd_cumulee[i],

                    "probabilite_echeance": (

                        proba_echeance[i]
                    ),

                    "ead": ead_k[i],

                    "lgd": lgd_k[i],

                    "actualisation": actual_k[i],

                    "ecl_annuelle": ecl_k[i],

                    "ecl_cumulee": ecl_cumulee[i]
                })

            # Mise a jour pour l'annee suivante.

            survie = survie_fin

            if k == 1 or k % 5 == 0:

                print(

                    f"    Annee {k:2d} | "

                    f"RA cumule moyen : "

                    f"{ra_cumule.mean():.2%} | "

                    f"PD cumulee moyenne : "

                    f"{pd_cumulee.mean():.2%} | "

                    f"ECL cumulee : "

                    f"{ecl_cumulee.sum() / 1e6:.2f} M$"
                )

        # -------------------------------------------------------------------
        # D8.i.6 - Controle avec les resultats de D8.c
        # -------------------------------------------------------------------

        p12_ref, pvie_ref, duree_ref = (

            RESULTATS_D8[(nom_s, True)]
        )

        assert np.allclose(

            ecl_12,

            p12_ref,

            rtol=1e-6,

            atol=1e-5

        ), f"D8.i : ECL 12 mois incoherente - {nom_s}"

        assert np.allclose(

            ecl_cumulee,

            pvie_ref,

            rtol=1e-6,

            atol=1e-5

        ), f"D8.i : ECL Lifetime incoherente - {nom_s}"

        assert np.allclose(

            duree,

            duree_ref,

            rtol=1e-6,

            atol=1e-6

        ), f"D8.i : duree incoherente - {nom_s}"

        # A la fin de la projection,
        # chaque pret a atteint son horizon contractuel.
        #
        # Trois issues exclusives :
        #   remboursement anticipe
        #   defaut
        #   echeance contractuelle

        proba_echeance_finale = survie.copy()

        assert np.allclose(

            ra_cumule

            + pd_cumulee

            + proba_echeance_finale,

            1.0,

            atol=TOLERANCE_D8I
        )

        lignes_controles_d8i.append({

            "scenario": nom_s,

            "erreur_max_probabilites": (

                erreur_probabilites_max
            ),

            "ecart_max_ecl_12": float(

                np.abs(ecl_12 - p12_ref).max()
            ),

            "ecart_max_ecl_lifetime": float(

                np.abs(ecl_cumulee - pvie_ref).max()
            ),

            "ecart_max_duree": float(

                np.abs(duree - duree_ref).max()
            ),

            "nombre_plafonnements_ra": (

                nb_plafonnements
            ),

            "controle_d8c": True
        })

        # -------------------------------------------------------------------
        # D8.i.7 - Synthese individuelle par scenario
        # -------------------------------------------------------------------

        synthese_s = pd.DataFrame({

            "pos": ID_PRETS_D8I,

            "scenario": nom_s,

            "poids_scenario": poids,

            "classe_de_risque": (

                G_P + 1

            ).astype(np.int8),

            "solde_initial": solde_d,

            "annees_restantes": NB_ANNEES,

            "probabilite_ra_lifetime": ra_cumule,

            "probabilite_defaut_lifetime": pd_cumulee,

            "probabilite_echeance": (

                proba_echeance_finale
            ),

            "ecl_12_mois": ecl_12,

            "ecl_lifetime": ecl_cumulee,

            "duree_de_vie": duree

        })

        writer_synthese_d8i = ecrire_parquet_d8i(

            synthese_s,

            writer_synthese_d8i,

            TEMP_SYNTHESE_D8I
        )

        del synthese_s

        lignes_scenarios_d8i.append({

            "scenario": nom_s,

            "poids_scenario": poids,

            "choc_taux_points": choc,

            "prets": NB_PRETS_D8I,

            "probabilite_ra_lifetime_moyenne": (

                float(ra_cumule.mean())
            ),

            "probabilite_defaut_lifetime_moyenne": (

                float(pd_cumulee.mean())
            ),

            "probabilite_echeance_moyenne": (

                float(proba_echeance_finale.mean())
            ),

            "remboursements_attendus_lifetime": (

                float(ra_cumule.sum())
            ),

            "defauts_attendus_lifetime": (

                float(pd_cumulee.sum())
            ),

            "echeances_attendues": (

                float(proba_echeance_finale.sum())
            ),

            "ecl_12_mois": float(ecl_12.sum()),

            "ecl_lifetime": float(ecl_cumulee.sum()),

            "duree_de_vie": float(

                np.average(

                    duree,

                    weights=solde_d
                )
            )
        })

        # Agregation individuelle ponderee.

        RA_CUM_PONDERE_D8I += poids * ra_cumule

        PD_CUM_PONDERE_D8I += poids * pd_cumulee

        SURVIE_PONDEREE_D8I += (

            poids * proba_echeance_finale
        )

        ECL12_PONDEREE_D8I += poids * ecl_12

        ECL_VIE_PONDEREE_D8I += poids * ecl_cumulee

        DUREE_PONDEREE_D8I += poids * duree

        print(
            "    Controle avec D8.c : OK"
        )

    # -----------------------------------------------------------------------
    # D8.i.8 - Synthese individuelle ponderee
    # -----------------------------------------------------------------------

    assert np.allclose(

        RA_CUM_PONDERE_D8I

        + PD_CUM_PONDERE_D8I

        + SURVIE_PONDEREE_D8I,

        1.0,

        atol=TOLERANCE_D8I
    )

    p12_ref, pvie_ref, duree_ref = (

        RESULTATS_D8[(NOM_PONDERE, True)]
    )

    assert np.allclose(

        ECL12_PONDEREE_D8I,

        p12_ref,

        rtol=1e-6,

        atol=1e-5
    )

    assert np.allclose(

        ECL_VIE_PONDEREE_D8I,

        pvie_ref,

        rtol=1e-6,

        atol=1e-5
    )

    assert np.allclose(

        DUREE_PONDEREE_D8I,

        duree_ref,

        rtol=1e-6,

        atol=1e-6
    )

    synthese_ponderee_d8i = pd.DataFrame({

        "pos": ID_PRETS_D8I,

        "scenario": NOM_PONDERE,

        "poids_scenario": 1.0,

        "classe_de_risque": (

            G_P + 1

        ).astype(np.int8),

        "solde_initial": solde_d,

        "annees_restantes": NB_ANNEES,

        "probabilite_ra_lifetime": (

            RA_CUM_PONDERE_D8I
        ),

        "probabilite_defaut_lifetime": (

            PD_CUM_PONDERE_D8I
        ),

        "probabilite_echeance": (

            SURVIE_PONDEREE_D8I
        ),

        "ecl_12_mois": ECL12_PONDEREE_D8I,

        "ecl_lifetime": ECL_VIE_PONDEREE_D8I,

        "duree_de_vie": DUREE_PONDEREE_D8I
    })

    writer_synthese_d8i = ecrire_parquet_d8i(

        synthese_ponderee_d8i,

        writer_synthese_d8i,

        TEMP_SYNTHESE_D8I
    )

    if EXPORT_COMPLET_D8I:

        assert (

            nb_lignes_exportees_d8i

            == NB_LIGNES_ATTENDUES_D8I
        )

finally:

    if writer_d8i is not None:

        writer_d8i.close()

    if writer_synthese_d8i is not None:

        writer_synthese_d8i.close()


# Validation terminee : publication des fichiers.

if EXPORT_COMPLET_D8I:

    TEMP_TRAJECTOIRES_D8I.replace(

        FICHIER_TRAJECTOIRES_D8I
    )

TEMP_SYNTHESE_D8I.replace(

    FICHIER_SYNTHESE_D8I
)

# ---------------------------------------------------------------------------
# D8.i.9 - Tableau de synthese par scenario
# ---------------------------------------------------------------------------

lignes_scenarios_d8i.append({

    "scenario": NOM_PONDERE,

    "poids_scenario": 1.0,

    "choc_taux_points": np.nan,

    "prets": NB_PRETS_D8I,

    "probabilite_ra_lifetime_moyenne": (

        float(RA_CUM_PONDERE_D8I.mean())
    ),

    "probabilite_defaut_lifetime_moyenne": (

        float(PD_CUM_PONDERE_D8I.mean())
    ),

    "probabilite_echeance_moyenne": (

        float(SURVIE_PONDEREE_D8I.mean())
    ),

    "remboursements_attendus_lifetime": (

        float(RA_CUM_PONDERE_D8I.sum())
    ),

    "defauts_attendus_lifetime": (

        float(PD_CUM_PONDERE_D8I.sum())
    ),

    "echeances_attendues": (

        float(SURVIE_PONDEREE_D8I.sum())
    ),

    "ecl_12_mois": float(

        ECL12_PONDEREE_D8I.sum()
    ),

    "ecl_lifetime": float(

        ECL_VIE_PONDEREE_D8I.sum()
    ),

    "duree_de_vie": float(

        np.average(

            DUREE_PONDEREE_D8I,

            weights=solde_d
        )
    )
})

d8i_scenarios = pd.DataFrame(

    lignes_scenarios_d8i

).set_index("scenario")

# ---------------------------------------------------------------------------
# D8.i.10 - Trajectoire annuelle du portefeuille
# ---------------------------------------------------------------------------

d8i_annuel = pd.DataFrame(

    lignes_annuelles_d8i
)

# Agregation ponderee des scenarios.
# Les probabilites marginales et cumulees
# sont ponderees directement.
#
# Les probabilites conditionnelles doivent
# etre recalculees a partir des probabilites
# marginales et de la survie ponderees.

colonnes_ponderables_d8i = [

    "prets_actifs_attendus_debut",

    "ra_marginaux_attendus",

    "defauts_marginaux_attendus",

    "ra_marginal_moyen",

    "ra_cumule_moyen",

    "pd_marginale_moyenne",

    "pd_cumulee_moyenne",

    "survie_active_fin_moyenne",

    "echeance_cumulee_moyenne",

    "ead_attendue_debut",

    "ecl_annuelle",

    "ecl_cumulee"
]

annuel_pondere = (

    d8i_annuel[colonnes_ponderables_d8i]

    .mul(

        d8i_annuel["poids_scenario"],

        axis=0
    )

    .groupby(d8i_annuel["annee_k"])

    .sum()

    .reset_index()
)

annuel_pondere["scenario"] = NOM_PONDERE

annuel_pondere["poids_scenario"] = 1.0

annuel_pondere["choc_taux_points"] = np.nan

annuel_pondere["prets_avant_echeance"] = (

    d8i_annuel.groupby("annee_k")[

        "prets_avant_echeance"

    ].first().reindex(

        annuel_pondere["annee_k"]

    ).to_numpy()
)

denom = annuel_pondere[

    "prets_actifs_attendus_debut"

].to_numpy()

annuel_pondere["ra_conditionnel_portefeuille"] = (

    np.divide(

        annuel_pondere["ra_marginaux_attendus"],

        denom,

        out=np.full(len(denom), np.nan),

        where=denom > 0
    )
)

annuel_pondere["pd_conditionnelle_portefeuille"] = (

    np.divide(

        annuel_pondere["defauts_marginaux_attendus"],

        denom,

        out=np.full(len(denom), np.nan),

        where=denom > 0
    )
)

d8i_annuel = pd.concat(

    [

        d8i_annuel,

        annuel_pondere
    ],

    ignore_index=True

).set_index([

    "scenario",

    "annee_k"
])

# Controle de la conservation des probabilites
# au niveau du portefeuille.

somme_annuelle_d8i = (

    d8i_annuel["ra_cumule_moyen"]

    + d8i_annuel["pd_cumulee_moyenne"]

    + d8i_annuel["survie_active_fin_moyenne"]

    + d8i_annuel["echeance_cumulee_moyenne"]
)

assert np.allclose(

    somme_annuelle_d8i,

    1.0,

    atol=TOLERANCE_D8I
)

# ---------------------------------------------------------------------------
# D8.i.11 - Trajectoires des trois prets types
# ---------------------------------------------------------------------------

d8i_types = pd.DataFrame(

    lignes_types_d8i
)

# Ponderation des probabilites marginales,
# cumulees et des pertes attendues.

colonnes_types_d8i = [

    "survie_debut",

    "survie_fin",

    "survie_active_fin",

    "ra_marginal",

    "ra_cumule",

    "pd_marginale",

    "pd_cumulee",

    "probabilite_echeance",

    "ead",

    "lgd",

    "actualisation",

    "ecl_annuelle",

    "ecl_cumulee"
]

cles_types_d8i = [

    "pret_type",

    "pos",

    "annee_k"
]

types_ponderes = (

    d8i_types[colonnes_types_d8i]

    .mul(

        d8i_types["poids_scenario"],

        axis=0
    )

    .groupby([

        d8i_types[c]

        for c in cles_types_d8i
    ])

    .sum()

    .reset_index()
)

types_ponderes["scenario"] = NOM_PONDERE

types_ponderes["poids_scenario"] = 1.0

types_ponderes["regime"] = "scenarios ponderes"

meta_types_d8i = (

    d8i_types.groupby(cles_types_d8i)[

        [

            "anciennete_mois",

            "classe_de_risque"
        ]

    ].first().reset_index()
)

types_ponderes = types_ponderes.merge(

    meta_types_d8i,

    on=cles_types_d8i,

    how="left",

    validate="one_to_one"
)

# Les probabilites conditionnelles ponderees
# sont obtenues par division de la probabilite
# marginale par la survie en debut d'annee.

denom_types = types_ponderes[

    "survie_debut"

].to_numpy()

types_ponderes["ra_conditionnel"] = np.divide(

    types_ponderes["ra_marginal"],

    denom_types,

    out=np.full(len(denom_types), np.nan),

    where=denom_types > 0
)

types_ponderes["pd_conditionnelle"] = np.divide(

    types_ponderes["pd_marginale"],

    denom_types,

    out=np.full(len(denom_types), np.nan),

    where=denom_types > 0
)

d8i_types = pd.concat(

    [

        d8i_types,

        types_ponderes
    ],

    ignore_index=True

).set_index([

    "pret_type",

    "scenario",

    "annee_k"
]).sort_index()

# ---------------------------------------------------------------------------
# D8.i.12 - Probabilites a differents horizons
# ---------------------------------------------------------------------------
# Pour chaque pret type :
# probabilite de remboursement a 1, 3, 5,
# 10, 15, 20 ans et sur toute la vie restante.

HORIZONS_D8I = [1, 3, 5, 10, 15, 20]

lignes_horizons_d8i = []

for nom_type, i in choisis.items():

    sous = d8i_types.loc[

        (nom_type, NOM_PONDERE)
    ]

    horizon_max = int(NB_ANNEES[i])

    horizons = sorted(

        set(

            [

                h for h in HORIZONS_D8I

                if h <= horizon_max
            ]

            + [horizon_max]
        )
    )

    for h in horizons:

        r = sous.loc[h]

        lignes_horizons_d8i.append({

            "pret_type": nom_type,

            "pos": int(ID_PRETS_D8I[i]),

            "horizon_annees": h,

            "horizon_lifetime": h == horizon_max,

            "probabilite_ra_cumulee": (

                r["ra_cumule"]
            ),

            "probabilite_defaut_cumulee": (

                r["pd_cumulee"]
            ),

            "probabilite_encore_actif": (

                r["survie_active_fin"]
            ),

            "probabilite_echeance": (

                r["probabilite_echeance"]
            ),

            "ecl_cumulee": r["ecl_cumulee"]
        })

d8i_horizons = pd.DataFrame(

    lignes_horizons_d8i

).set_index([

    "pret_type",

    "horizon_annees"
])

# ---------------------------------------------------------------------------
# D8.i.13 - Analyse Lifetime par classe de risque
# ---------------------------------------------------------------------------

lignes_classes_d8i = []

for g in np.unique(G_P):

    m = G_P == g

    lignes_classes_d8i.append({

        "classe_de_risque": int(g) + 1,

        "prets": int(m.sum()),

        "encours": float(solde_d[m].sum()),

        "ra_12_mois_initial": float(

            REMB_D[m].mean()
        ),

        "probabilite_ra_lifetime": float(

            RA_CUM_PONDERE_D8I[m].mean()
        ),

        "probabilite_defaut_lifetime": float(

            PD_CUM_PONDERE_D8I[m].mean()
        ),

        "probabilite_echeance": float(

            SURVIE_PONDEREE_D8I[m].mean()
        ),

        "ra_lifetime_pondere_solde": float(

            np.average(

                RA_CUM_PONDERE_D8I[m],

                weights=solde_d[m]
            )
        ),

        "duree_de_vie": float(

            np.average(

                DUREE_PONDEREE_D8I[m],

                weights=solde_d[m]
            )
        ),

        "ecl_lifetime": float(

            ECL_VIE_PONDEREE_D8I[m].sum()
        ),

        "taux_perte_lifetime": float(

            ECL_VIE_PONDEREE_D8I[m].sum()

            / solde_d[m].sum()
        )
    })

d8i_classes = pd.DataFrame(

    lignes_classes_d8i

).set_index("classe_de_risque")

# ---------------------------------------------------------------------------
# D8.i.14 - Distribution des probabilites individuelles
# ---------------------------------------------------------------------------

lignes_distribution_d8i = []

for nom, valeurs in [

    (

        "RA Lifetime",

        RA_CUM_PONDERE_D8I
    ),

    (

        "Defaut Lifetime",

        PD_CUM_PONDERE_D8I
    ),

    (

        "Echeance contractuelle",

        SURVIE_PONDEREE_D8I
    ),

    (

        "Duree de vie",

        DUREE_PONDEREE_D8I
    ),

    (

        "ECL Lifetime",

        ECL_VIE_PONDEREE_D8I
    )
]:

    lignes_distribution_d8i.append({

        "indicateur": nom,

        "minimum": float(valeurs.min()),

        "quantile_01": float(

            np.quantile(valeurs, 0.01)
        ),

        "quantile_05": float(

            np.quantile(valeurs, 0.05)
        ),

        "quantile_25": float(

            np.quantile(valeurs, 0.25)
        ),

        "mediane": float(

            np.median(valeurs)
        ),

        "moyenne": float(valeurs.mean()),

        "quantile_75": float(

            np.quantile(valeurs, 0.75)
        ),

        "quantile_95": float(

            np.quantile(valeurs, 0.95)
        ),

        "quantile_99": float(

            np.quantile(valeurs, 0.99)
        ),

        "maximum": float(valeurs.max())
    })

d8i_distribution = pd.DataFrame(

    lignes_distribution_d8i

).set_index("indicateur")

d8i_controles = pd.DataFrame(

    lignes_controles_d8i

).set_index("scenario")

# ---------------------------------------------------------------------------
# D8.i.15 - Affichage des resultats
# ---------------------------------------------------------------------------

print("\nD8.i.1 Probabilites Lifetime par scenario :")

with pd.option_context(

    "display.width", 250,

    "display.max_columns", 20

):

    print(

        d8i_scenarios.round(6).T.to_string()
    )

print("\nD8.i.2 Trajectoire annuelle ponderee :")

print(

    d8i_annuel.loc[NOM_PONDERE][

        [

            "ra_marginal_moyen",

            "ra_cumule_moyen",

            "pd_cumulee_moyenne",

            "survie_active_fin_moyenne",

            "echeance_cumulee_moyenne",

            "ecl_cumulee"
        ]

    ].round(6).to_string()
)

print("\nD8.i.3 Probabilites des trois prets types :")

print(

    d8i_horizons.round(6).to_string()
)

print("\nD8.i.4 Analyse par classe de risque :")

print(

    d8i_classes.round(6).to_string()
)

print("\nD8.i.5 Distribution individuelle :")

print(

    d8i_distribution.round(6).to_string()
)

print("\nD8.i.6 Controles de coherence :")

print(

    d8i_controles.to_string()
)

print("\n" + "-" * 80)

print("SYNTHESE LIFETIME DU PORTEFEUILLE")

print("-" * 80)

print(

    f"    Probabilite moyenne de RA Lifetime : "

    f"{RA_CUM_PONDERE_D8I.mean():.2%}"
)

print(

    f"    Probabilite moyenne de defaut Lifetime : "

    f"{PD_CUM_PONDERE_D8I.mean():.2%}"
)

print(

    f"    Probabilite moyenne d'echeance : "

    f"{SURVIE_PONDEREE_D8I.mean():.2%}"
)

print(

    f"    ECL Lifetime : "

    f"{ECL_VIE_PONDEREE_D8I.sum() / 1e6:.2f} M$"
)

print(

    f"    Duree de vie attendue : "

    f"{np.average(DUREE_PONDEREE_D8I, weights=solde_d):.2f} ans"
)

# ---------------------------------------------------------------------------
# D8.i.16 - Enregistrement des sorties CSV
# ---------------------------------------------------------------------------

enregistrer_csv(

    d8i_scenarios.round(8),

    "D8i3_probabilites_lifetime_scenarios.csv"
)

enregistrer_csv(

    d8i_annuel.round(8),

    "D8i4_trajectoire_portefeuille.csv"
)

enregistrer_csv(

    d8i_types.round(8),

    "D8i5_trajectoires_prets_types.csv"
)

enregistrer_csv(

    d8i_horizons.round(8),

    "D8i6_probabilites_par_horizon.csv"
)

enregistrer_csv(

    d8i_classes.round(8),

    "D8i7_lifetime_par_classe.csv"
)

enregistrer_csv(

    d8i_distribution.round(8),

    "D8i8_distribution_individuelle.csv"
)

enregistrer_csv(

    d8i_controles,

    "D8i9_controles_coherence.csv"
)

print("\n    -> sorties/bloc4/")

if EXPORT_COMPLET_D8I:

    print(

        "       D8i1_trajectoires_individuelles.parquet"
    )

    print(

        f"       {nb_lignes_exportees_d8i:,} lignes"
    )

    print(

        f"       Taille : "

        f"{FICHIER_TRAJECTOIRES_D8I.stat().st_size / 1e6:.1f} Mo"
    )

print("       D8i2_synthese_individuelle.parquet")
print("       D8i3_probabilites_lifetime_scenarios.csv")
print("       D8i4_trajectoire_portefeuille.csv")
print("       D8i5_trajectoires_prets_types.csv")
print("       D8i6_probabilites_par_horizon.csv")
print("       D8i7_lifetime_par_classe.csv")
print("       D8i8_distribution_individuelle.csv")
print("       D8i9_controles_coherence.csv")

# IMPORTANT :
# D8.i ne modifie aucun parametre du modele.
# Les resultats D8.c doivent etre reproduits.
# D9 et D10 restent inchanges.

# ===========================================================================
# D8.j. VALEUR AJOUTEE DE L'INDIVIDUALISATION
# ===========================================================================
#
# OBJECTIFS :
# 1. Comparer les probabilites individuelles aux taux collectifs.
# 2. Mesurer leur apport predictif sur le test et le hors temps.
# 3. Mesurer leur impact sur les ECL et la duree de vie.
# 4. Isoler l'information individuelle au sein des segments.
#
# REGLES :
# - Taux collectifs estimes sur l'apprentissage uniquement.
# - Aucun recalibrage sur le hors temps.
# - Memes PD, LGD, EAD, actualisation et scenarios que D8.c.
# - Meme facteur de marge IFRS 9 pour toutes les approches.
# - Aucun changement du modele principal.
# - Analyse complementaire exploratoire, sans selection automatique.
# ===========================================================================

print("\n" + "=" * 90)
print("D8.j VALEUR AJOUTEE DE L'INDIVIDUALISATION")
print("=" * 90)

# ---------------------------------------------------------------------------
# D8.j.1 - Echantillons et controles
# ---------------------------------------------------------------------------

APP_D8J = MASQUES["apprentissage"]
TEST_D8J = MASQUES["test"]
HT_D8J = MASQUES["hors temps"]

assert HYBRIDE_GARDE, "D8.j : le modele hybride doit etre retenu"
assert not RECALAGE_GARDE, (
    "D8.j : adapter la comparaison si un recalage est retenu"
)

assert np.isfinite(PREVU_HYB[APP_D8J]).all()
assert np.isfinite(PREVU_HYB[TEST_D8J]).all()
assert np.isfinite(PREVU_HYB[HT_D8J]).all()

NOM_UNIFORME_D8J = "Taux uniforme"
NOM_SIMPLE_D8J = "Collectif 9 segments"
NOM_ENRICHI_D8J = "Collectif 118 segments"
NOM_AGREGE_D8J = "Hybride agrege par segment"
NOM_INDIVIDUEL_D8J = "Hybride individuel"

# ---------------------------------------------------------------------------
# D8.j.2 - Construction des taux de reference
# ---------------------------------------------------------------------------

# Benchmark uniforme :
# taux de remboursement observe sur l'apprentissage.

TAUX_UNIFORME_D8J = float(Y[APP_D8J].mean())

# Matrice simple :
# taux observes sur l'apprentissage, calcules en D6.

TABLE_SIMPLE_D8J = TAUX_TABLE_SANS.astype(
    np.float64
).copy()

# Matrice enrichie :
# taux observes sur l'apprentissage, calcules en D6.

TABLE_ENRICHIE_D8J = TAUX_TABLE.astype(
    np.float64
).copy()

# Moyenne du score hybride par segment enrichi.
# Les taux sont calcules uniquement sur l'apprentissage.

NB_SEGMENTS_D8J = len(TABLE_ENRICHIE_D8J)

EFFECTIFS_APP_D8J = np.bincount(
    CASE_MAT[APP_D8J],
    minlength=NB_SEGMENTS_D8J
)

SOMMES_HYB_APP_D8J = np.bincount(
    CASE_MAT[APP_D8J],
    weights=PREVU_HYB[APP_D8J].astype(np.float64),
    minlength=NB_SEGMENTS_D8J
)

# Repli sur la moyenne globale du score hybride
# pour un eventuel segment vide en apprentissage.

MOYENNE_HYB_APP_D8J = float(
    PREVU_HYB[APP_D8J].mean()
)

TABLE_HYB_AGREGE_D8J = np.full(
    NB_SEGMENTS_D8J,
    MOYENNE_HYB_APP_D8J,
    dtype=np.float64
)

np.divide(
    SOMMES_HYB_APP_D8J,
    EFFECTIFS_APP_D8J,
    out=TABLE_HYB_AGREGE_D8J,
    where=EFFECTIFS_APP_D8J > 0
)

print("\nD8.j.1 Taux de reference :")

print(
    f"    Taux uniforme apprentissage : "
    f"{pct(TAUX_UNIFORME_D8J)}"
)

print(
    f"    Moyenne hybride apprentissage : "
    f"{pct(MOYENNE_HYB_APP_D8J)}"
)

print(
    f"    Segments enrichis : "
    f"{NB_SEGMENTS_D8J}"
)

# ---------------------------------------------------------------------------
# D8.j.3 - Fonction de prediction des cinq approches
# ---------------------------------------------------------------------------

def prediction_d8j(nom, masque):

    if nom == NOM_UNIFORME_D8J:

        return np.full(
            int(masque.sum()),
            TAUX_UNIFORME_D8J,
            dtype=np.float64
        )

    if nom == NOM_SIMPLE_D8J:

        return TABLE_SIMPLE_D8J[
            CASE_SANS[masque]
        ]

    if nom == NOM_ENRICHI_D8J:

        return TABLE_ENRICHIE_D8J[
            CASE_MAT[masque]
        ]

    if nom == NOM_AGREGE_D8J:

        return TABLE_HYB_AGREGE_D8J[
            CASE_MAT[masque]
        ]

    if nom == NOM_INDIVIDUEL_D8J:

        return PREVU_HYB[masque].astype(
            np.float64
        )

    raise ValueError(f"Approche inconnue : {nom}")


APPROCHES_D8J = [

    NOM_UNIFORME_D8J,

    NOM_SIMPLE_D8J,

    NOM_ENRICHI_D8J,

    NOM_AGREGE_D8J,

    NOM_INDIVIDUEL_D8J
]

# ---------------------------------------------------------------------------
# D8.j.4 - Comparaison statistique
# ---------------------------------------------------------------------------

LIGNES_STAT_D8J = []

for nom_d8j in APPROCHES_D8J:

    for ech_d8j, masque_d8j in (

        ("test", TEST_D8J),

        ("hors temps", HT_D8J)

    ):

        prevu_d8j = prediction_d8j(
            nom_d8j,
            masque_d8j
        )

        observe_d8j = Y[masque_d8j]

        resultat_d8j = mesures(
            prevu_d8j,
            observe_d8j
        )

        LIGNES_STAT_D8J.append({

            "approche": nom_d8j,

            "echantillon": ech_d8j,

            "lignes": int(masque_d8j.sum()),

            "auc": resultat_d8j["auc"],

            "gini": resultat_d8j["gini"],

            "brier": resultat_d8j["brier"],

            "log_loss": resultat_d8j["log_loss"],

            "erreur_calibration":
                resultat_d8j["erreur_calibration"],

            "prevu_sur_observe":
                resultat_d8j["prevu_sur_observe"],

            "taux_observe":
                float(observe_d8j.mean()),

            "taux_prevu":
                float(prevu_d8j.mean()),

            "ecart_type_previsions":
                float(prevu_d8j.std())

        })

        del prevu_d8j, observe_d8j

d8j1 = pd.DataFrame(
    LIGNES_STAT_D8J
).set_index([

    "approche",

    "echantillon"
])

print("\nD8.j.2 Comparaison statistique :")

print(d8j1.round(6).to_string())

# ---------------------------------------------------------------------------
# D8.j.5 - Comparaison annee par annee hors temps
# ---------------------------------------------------------------------------

LIGNES_ANNUELLES_D8J = []

for annee_d8j in np.unique(
    annee_ligne[HT_D8J]
):

    masque_d8j = (

        HT_D8J

        & (annee_ligne == annee_d8j)
    )

    for nom_d8j in APPROCHES_D8J:

        prevu_d8j = prediction_d8j(
            nom_d8j,
            masque_d8j
        )

        resultat_d8j = mesures(

            prevu_d8j,

            Y[masque_d8j]
        )

        LIGNES_ANNUELLES_D8J.append({

            "annee": int(annee_d8j),

            "approche": nom_d8j,

            "lignes": int(masque_d8j.sum()),

            "auc": resultat_d8j["auc"],

            "brier": resultat_d8j["brier"],

            "log_loss": resultat_d8j["log_loss"],

            "erreur_calibration":
                resultat_d8j["erreur_calibration"],

            "prevu_sur_observe":
                resultat_d8j["prevu_sur_observe"]

        })

        del prevu_d8j

d8j2 = pd.DataFrame(
    LIGNES_ANNUELLES_D8J
).set_index([

    "annee",

    "approche"
])

print("\nD8.j.3 Stabilite annuelle hors temps :")

print(d8j2.round(6).to_string())

# ---------------------------------------------------------------------------
# D8.j.6 - Gains de l'hybride individuel
# ---------------------------------------------------------------------------
#
# Convention :
# gain positif = amelioration.
#
# Pour l'AUC : individuel - reference.
# Pour les erreurs : reference - individuel.

LIGNES_GAINS_D8J = []

for ech_d8j in ("test", "hors temps"):

    individuel_d8j = d8j1.loc[
        (NOM_INDIVIDUEL_D8J, ech_d8j)
    ]

    for reference_d8j in APPROCHES_D8J[:-1]:

        ref_d8j = d8j1.loc[
            (reference_d8j, ech_d8j)
        ]

        LIGNES_GAINS_D8J.append({

            "reference": reference_d8j,

            "echantillon": ech_d8j,

            "gain_auc":

                individuel_d8j["auc"]
                - ref_d8j["auc"],

            "gain_brier":

                ref_d8j["brier"]
                - individuel_d8j["brier"],

            "gain_log_loss":

                ref_d8j["log_loss"]
                - individuel_d8j["log_loss"],

            "gain_calibration":

                ref_d8j["erreur_calibration"]
                - individuel_d8j["erreur_calibration"],

            "gain_erreur_niveau":

                abs(
                    np.log(ref_d8j["prevu_sur_observe"])
                )

                - abs(
                    np.log(
                        individuel_d8j["prevu_sur_observe"]
                    )
                )

        })

d8j3 = pd.DataFrame(
    LIGNES_GAINS_D8J
).set_index([

    "reference",

    "echantillon"
])

print("\nD8.j.4 Gains de l'individualisation :")

print(d8j3.round(6).to_string())

# ---------------------------------------------------------------------------
# D8.j.7 - Dispersion a segment et horizon comparables
# ---------------------------------------------------------------------------
#
# Meme segment enrichi et meme horizon residuel.
# On mesure la dispersion du score initial au sein
# de groupes comparables.
#
# Cette dispersion ne constitue pas une preuve
# de precision predictive.

d8j_portefeuille = pd.DataFrame({

    "segment": CASE_MAT[lp],

    "horizon_residuel": NB_ANNEES,

    "probabilite_individuelle":
        PREVU_HYB[lp].astype(np.float64),

    "encours": solde_d

})

d8j4 = (

    d8j_portefeuille

    .groupby([

        "segment",

        "horizon_residuel"

    ])

    .agg(

        prets=(
            "probabilite_individuelle",
            "size"
        ),

        moyenne=(
            "probabilite_individuelle",
            "mean"
        ),

        ecart_type=(
            "probabilite_individuelle",
            "std"
        ),

        minimum=(
            "probabilite_individuelle",
            "min"
        ),

        maximum=(
            "probabilite_individuelle",
            "max"
        ),

        encours=(
            "encours",
            "sum"
        )

    )
)

# Seuil descriptif fixe avant les resultats.
# Il ne remplace pas le seuil de representativite
# des segments utilise en D6.

MIN_PRETS_DISPERSION_D8J = 100

d8j4["groupe_retenu"] = (

    d8j4["prets"]

    >= MIN_PRETS_DISPERSION_D8J
)

d8j4["amplitude"] = (

    d8j4["maximum"]

    - d8j4["minimum"]
)

d8j4_retenus = d8j4[
    d8j4["groupe_retenu"]
]

if len(d8j4_retenus) > 0:

    dispersion_intra_d8j = float(

        np.sqrt(

            np.average(

                d8j4_retenus["ecart_type"] ** 2,

                weights=d8j4_retenus["prets"] - 1
            )
        )
    )

    part_prets_d8j = float(

        d8j4_retenus["prets"].sum()

        / len(lp)
    )

else:

    dispersion_intra_d8j = np.nan

    part_prets_d8j = 0.0

d8j5 = pd.DataFrame([{

    "prets_portefeuille": len(lp),

    "groupes_retenus": len(d8j4_retenus),

    "part_prets_couverts": part_prets_d8j,

    "ecart_type_global":

        float(PREVU_HYB[lp].std()),

    "ecart_type_intra_segment_horizon":

        dispersion_intra_d8j

}])

print("\nD8.j.5 Dispersion a segment et horizon comparables :")

print(d8j5.round(6).to_string(index=False))

# ---------------------------------------------------------------------------
# D8.j.8 - Construction des approches financieres
# ---------------------------------------------------------------------------
#
# Toutes les probabilites initiales recoivent
# le meme facteur IFRS 9 de D4.
#
# Le benchmark uniforme conserve un taux constant
# au cours de la projection, avant plafonnement
# par la probabilite de defaut.
#
# Les autres approches suivent leur matrice.
#
# L'hybride agrege et l'hybride individuel
# utilisent exactement la meme matrice enrichie.

TABLE_ORIGINALE_D8J = TAUX_TABLE

NUMERO_ORIGINAL_D8J = numero_case

TABLE_DEPART_ORIGINALE_D8J = TAUX_TABLE_D

REMB_ORIGINAL_D8J = REMB_D.copy()

TABLE_UNIFORME_D8J = np.ones(
    1,
    dtype=np.float64
)

NUMERO_UNIFORME_D8J = np.zeros_like(
    numero_case
)

NUMERO_SIMPLE_D8J = np.broadcast_to(

    np.arange(
        NB_ANC * NB_R,
        dtype=np.int64
    ).reshape(

        NB_ANC,

        NB_R,

        1

    ),

    numero_case.shape

).copy()

APPROCHES_FIN_D8J = {

    NOM_UNIFORME_D8J: (

        TABLE_UNIFORME_D8J,

        NUMERO_UNIFORME_D8J,

        np.full(

            len(lp),

            TAUX_UNIFORME_D8J

        ) * FACTEUR_IFRS9
    ),

    NOM_SIMPLE_D8J: (

        TABLE_SIMPLE_D8J,

        NUMERO_SIMPLE_D8J,

        TABLE_SIMPLE_D8J[
            CASE_SANS[lp]
        ] * FACTEUR_IFRS9
    ),

    NOM_ENRICHI_D8J: (

        TABLE_ENRICHIE_D8J,

        NUMERO_ORIGINAL_D8J,

        TABLE_ENRICHIE_D8J[
            CASE_MAT[lp]
        ] * FACTEUR_IFRS9
    ),

    NOM_AGREGE_D8J: (

        TABLE_ENRICHIE_D8J,

        NUMERO_ORIGINAL_D8J,

        TABLE_HYB_AGREGE_D8J[
            CASE_MAT[lp]
        ] * FACTEUR_IFRS9
    ),

    NOM_INDIVIDUEL_D8J: (

        TABLE_ORIGINALE_D8J,

        NUMERO_ORIGINAL_D8J,

        REMB_ORIGINAL_D8J.copy()
    )
}

# ---------------------------------------------------------------------------
# D8.j.9 - Contrefactuel a niveau initial identique
# ---------------------------------------------------------------------------
#
# Comparaison financiere supplementaire :
# on remplace chaque probabilite individuelle
# par la moyenne des probabilites de son segment
# dans le portefeuille actuel.
#
# Aucune cible Y hors temps n'est utilisee.
#
# La moyenne initiale du score est conservee
# dans chaque segment.
#
# Ce test isole l'effet financier de la dispersion
# individuelle, a niveau collectif initial identique.

NOM_NEUTRALISE_D8J = (
    "Hybride neutralise a niveau identique"
)

GROUPES_P_D8J = CASE_MAT[lp]

EFFECTIFS_P_D8J = np.bincount(

    GROUPES_P_D8J,

    minlength=NB_SEGMENTS_D8J
)

SOMMES_P_D8J = np.bincount(

    GROUPES_P_D8J,

    weights=REMB_ORIGINAL_D8J,

    minlength=NB_SEGMENTS_D8J
)

MOYENNES_P_D8J = np.divide(

    SOMMES_P_D8J,

    EFFECTIFS_P_D8J,

    out=np.zeros(
        NB_SEGMENTS_D8J
    ),

    where=EFFECTIFS_P_D8J > 0
)

REMB_NEUTRALISE_D8J = MOYENNES_P_D8J[
    GROUPES_P_D8J
]

assert np.isclose(

    REMB_NEUTRALISE_D8J.mean(),

    REMB_ORIGINAL_D8J.mean(),

    atol=1e-12
)

assert np.allclose(

    np.bincount(

        GROUPES_P_D8J,

        weights=REMB_NEUTRALISE_D8J,

        minlength=NB_SEGMENTS_D8J
    ),

    SOMMES_P_D8J
)

APPROCHES_FIN_D8J[NOM_NEUTRALISE_D8J] = (

    TABLE_ORIGINALE_D8J,

    NUMERO_ORIGINAL_D8J,

    REMB_NEUTRALISE_D8J
)

# ---------------------------------------------------------------------------
# D8.j.10 - Projection financiere Lifetime
# ---------------------------------------------------------------------------

LIGNES_FIN_D8J = []

RESULTATS_FIN_D8J = {}

try:

    for nom_d8j, (

        table_d8j,

        correspondance_d8j,

        depart_d8j

    ) in APPROCHES_FIN_D8J.items():

        print(
            f"\nD8.j Projection : {nom_d8j}"
        )

        assert np.isfinite(depart_d8j).all()

        assert (
            (depart_d8j >= 0)
            & (depart_d8j <= 1)
        ).all()

        assert (table_d8j > 0).all()

        # Parametres temporaires du moteur D8.c.

        TAUX_TABLE = table_d8j

        numero_case = correspondance_d8j

        TAUX_TABLE_D = TAUX_TABLE[

            numero_case[

                classe_anc[lp],

                regime[lp],

                G_P

            ]
        ]

        REMB_D = depart_d8j.copy()

        # Accumulation des trois scenarios.

        p12_pond_d8j = np.zeros(len(lp))

        pvie_pond_d8j = np.zeros(len(lp))

        duree_pond_d8j = np.zeros(len(lp))

        for nom_s_d8j, (

            choc_d8j,

            poids_d8j

        ) in POIDS_SCENARIOS.items():

            print(
                f"    Scenario : {nom_s_d8j}"
            )

            # Meme moteur que D8.c.

            p12_d8j, pvie_d8j, duree_d8j = (

                projeter(

                    choc_d8j,

                    True

                )[:3]
            )

            p12_pond_d8j += (

                poids_d8j * p12_d8j
            )

            pvie_pond_d8j += (

                poids_d8j * pvie_d8j
            )

            duree_pond_d8j += (

                poids_d8j * duree_d8j
            )

            LIGNES_FIN_D8J.append({

                "approche": nom_d8j,

                "scenario": nom_s_d8j,

                "ecl_12_mois":
                    float(p12_d8j.sum()),

                "ecl_lifetime":
                    float(pvie_d8j.sum()),

                "duree_attendue":

                    float(

                        np.average(

                            duree_d8j,

                            weights=solde_d
                        )
                    ),

                "ra_initial_moyen_central":

                    float(depart_d8j.mean())

            })

        RESULTATS_FIN_D8J[nom_d8j] = (

            p12_pond_d8j,

            pvie_pond_d8j,

            duree_pond_d8j
        )

        LIGNES_FIN_D8J.append({

            "approche": nom_d8j,

            "scenario": NOM_PONDERE,

            "ecl_12_mois":

                float(p12_pond_d8j.sum()),

            "ecl_lifetime":

                float(pvie_pond_d8j.sum()),

            "duree_attendue":

                float(

                    np.average(

                        duree_pond_d8j,

                        weights=solde_d
                    )
                ),

            "ra_initial_moyen_central":

                float(depart_d8j.mean())

        })

finally:

    # Restauration obligatoire du modele principal,
    # meme en cas d'erreur pendant la projection.

    TAUX_TABLE = TABLE_ORIGINALE_D8J

    numero_case = NUMERO_ORIGINAL_D8J

    TAUX_TABLE_D = TABLE_DEPART_ORIGINALE_D8J

    REMB_D = REMB_ORIGINAL_D8J.copy()

d8j6 = pd.DataFrame(
    LIGNES_FIN_D8J
).set_index([

    "approche",

    "scenario"
])

# ---------------------------------------------------------------------------
# D8.j.11 - Controles de coherence
# ---------------------------------------------------------------------------

REFERENCE_D8J = RESULTATS_D8[
    (NOM_PONDERE, True)
]

INDIVIDUEL_D8J = RESULTATS_FIN_D8J[
    NOM_INDIVIDUEL_D8J
]

for j_d8j in range(3):

    assert np.allclose(

        REFERENCE_D8J[j_d8j],

        INDIVIDUEL_D8J[j_d8j],

        rtol=1e-8,

        atol=1e-8

    ), "D8.j : le modele individuel ne reproduit pas D8.c"

# L'ECL 12 mois est identique dans le moteur annuel
# puisque la survie initiale vaut 1.

for nom_d8j, resultat_d8j in RESULTATS_FIN_D8J.items():

    assert np.allclose(

        resultat_d8j[0],

        REFERENCE_D8J[0],

        rtol=1e-8,

        atol=1e-8

    ), f"D8.j : ECL 12 mois incoherente - {nom_d8j}"

assert np.array_equal(

    REMB_D,

    REMB_ORIGINAL_D8J
)

print("\nD8.j Controles de coherence : OK")

# ---------------------------------------------------------------------------
# D8.j.12 - Synthese financiere ponderee
# ---------------------------------------------------------------------------

d8j7 = d8j6.xs(

    NOM_PONDERE,

    level="scenario"

).copy()

ECL_REF_D8J = float(

    d8j7.loc[

        NOM_INDIVIDUEL_D8J,

        "ecl_lifetime"
    ]
)

DUREE_REF_D8J = float(

    d8j7.loc[

        NOM_INDIVIDUEL_D8J,

        "duree_attendue"
    ]
)

d8j7["ecl_lifetime_millions"] = (

    d8j7["ecl_lifetime"] / 1e6
)

d8j7["ecart_ecl_vs_individuel"] = (

    d8j7["ecl_lifetime"]

    - ECL_REF_D8J
)

d8j7["ecart_ecl_vs_individuel_pct"] = (

    100

    * d8j7["ecart_ecl_vs_individuel"]

    / ECL_REF_D8J
)

d8j7["ecart_duree_vs_individuel"] = (

    d8j7["duree_attendue"]

    - DUREE_REF_D8J
)

print("\nD8.j.6 Comparaison financiere ponderee :")

print(d8j7.round(6).to_string())

# ---------------------------------------------------------------------------
# D8.j.13 - Ecarts financiers individuels
# ---------------------------------------------------------------------------
#
# Comparaison du modele individuel au modele
# neutralise, a niveau initial identique
# dans chaque segment.

_, ecl_ind_d8j, duree_ind_d8j = (

    RESULTATS_FIN_D8J[NOM_INDIVIDUEL_D8J]
)

_, ecl_neutre_d8j, duree_neutre_d8j = (

    RESULTATS_FIN_D8J[NOM_NEUTRALISE_D8J]
)

DELTA_ECL_D8J = (

    ecl_ind_d8j

    - ecl_neutre_d8j
)

DELTA_DUREE_D8J = (

    duree_ind_d8j

    - duree_neutre_d8j
)

d8j8 = pd.DataFrame([{

    "comparaison":

        "Individuel contre neutralise",

    "prets": len(lp),

    "ecart_ecl_total":

        float(DELTA_ECL_D8J.sum()),

    "ecart_ecl_moyen_par_pret":

        float(DELTA_ECL_D8J.mean()),

    "ecart_ecl_absolu_moyen":

        float(np.abs(DELTA_ECL_D8J).mean()),

    "ecart_ecl_absolu_mediane":

        float(np.median(np.abs(DELTA_ECL_D8J))),

    "ecart_ecl_absolu_p95":

        float(

            np.quantile(

                np.abs(DELTA_ECL_D8J),

                0.95
            )
        ),

    "ecart_duree_pondere":

        float(

            np.average(

                DELTA_DUREE_D8J,

                weights=solde_d
            )
        ),

    "ecart_duree_absolu_moyen":

        float(np.abs(DELTA_DUREE_D8J).mean()),

    "ecart_duree_absolu_p95":

        float(

            np.quantile(

                np.abs(DELTA_DUREE_D8J),

                0.95
            )
        )

}])

print("\nD8.j.7 Impact financier propre a l'individualisation :")

print(d8j8.round(6).to_string(index=False))

# ---------------------------------------------------------------------------
# D8.j.14 - Enregistrement des resultats
# ---------------------------------------------------------------------------

enregistrer_csv(

    d8j1.round(6),

    "D8j1_comparaison_statistique.csv"
)

enregistrer_csv(

    d8j2.round(6),

    "D8j2_stabilite_annuelle.csv"
)

enregistrer_csv(

    d8j3.round(6),

    "D8j3_gains_individualisation.csv"
)

enregistrer_csv(

    d8j4.round(6),

    "D8j4_dispersion_intra_segment.csv"
)

enregistrer_csv(

    d8j5.round(6),

    "D8j5_synthese_dispersion.csv"
)

enregistrer_csv(

    d8j6.round(6),

    "D8j6_projection_financiere_scenarios.csv"
)

enregistrer_csv(

    d8j7.round(6),

    "D8j7_comparaison_financiere.csv"
)

enregistrer_csv(

    d8j8.round(6),

    "D8j8_impact_propre_individualisation.csv"
)

print("\nD8.j Resultats enregistres dans sorties/bloc4/")

print("    D8j1_comparaison_statistique.csv")
print("    D8j2_stabilite_annuelle.csv")
print("    D8j3_gains_individualisation.csv")
print("    D8j4_dispersion_intra_segment.csv")
print("    D8j5_synthese_dispersion.csv")
print("    D8j6_projection_financiere_scenarios.csv")
print("    D8j7_comparaison_financiere.csv")
print("    D8j8_impact_propre_individualisation.csv")

print("\nD8.j Analyse terminee.")

print(
    "Le modele principal reste inchange. "
    "Aucune conclusion de superiorite n'est imposee."
)

# FIN D8.j

arreter_apres("D8")


# ===========================================================================
# D9. LES SENSIBILITÉS
# ===========================================================================
# Chacune refait UN morceau du calcul avec une hypothèse changée, et le compare au calcul principal.
# Aucune ne change le modèle principal.
#   D9.a les défauts COVID retirés du côté remboursement (corrections de D1 réestimées) ;
#   D9.b le choc des prix des logements sur la perte de D8 ;
#   D9.c l'écart en classes fixes : la forme du remboursement observé et prévu ;
#   D9.d les chocs de taux sur le portefeuille : remboursement à 12 mois et perte sur la vie.

# --- D9.a  Sans les défauts COVID, côté remboursement --------------------------------------------------------
# Dans Y, un défaut COVID est une sortie concurrente (Y = 0). Ici, on retire les lignes dont la fenêtre en
# contient un (COVID_L, D7.a) et on réestime les corrections de D1 (mêmes cases, même méthode).


def corrections_sur(masque_app):
    """Les corrections de D1 (une par case retenue), estimées sur les lignes masque_app (Newton, D1.d)."""
    k_m = rang_case[case[masque_app]]
    dans_m = k_m >= 0
    k_m, y_m, off_m = k_m[dans_m], Y[masque_app][dans_m].astype(np.float64), LOGIT_REG[masque_app][dans_m]
    b = np.zeros(nb_retenues)
    for _ in range(50):
        p_m = expit(off_m + b[k_m])
        pas_m = (np.bincount(k_m, weights=y_m - p_m, minlength=nb_retenues)
                 / np.bincount(k_m, weights=p_m * (1 - p_m), minlength=nb_retenues))
        b += pas_m
        if np.max(np.abs(pas_m)) < 1e-10:
            return b
    raise RuntimeError("D9.a : les corrections ne convergent pas en 50 itérations")


APP_SANS_COVID = app & ~COVID_L
beta_sc = corrections_sur(APP_SANS_COVID)
CORRECTION_SC = np.zeros(NB_CASES)
CORRECTION_SC[CASES_RETENUES] = beta_sc
PREVU_SC = expit(LOGIT_REG + CORRECTION_SC[case]).astype(np.float32)
d9a_corr = pd.DataFrame({"case": [nom_case(c) for c in CASES_RETENUES], "correction_principale": beta,
                         "correction_sans_covid": beta_sc, "difference": beta_sc - beta},
                        index=pd.Index(CASES_RETENUES, name="numero"))
d9a_mes = []
for nom_v, prevu in ((NOM_HYB + ", principal", PREVU_HYB), (NOM_HYB + ", sans les défauts COVID", PREVU_SC)):
    for ech, m in (("test", MASQUES["test"]), ("test sans COVID", MASQUES["test"] & ~COVID_L),
                   ("hors temps", MASQUES["hors temps"])):
        d9a_mes.append({"modele": nom_v, "echantillon": ech, **{c: mesures(prevu[m], Y[m])[c] for c in MESURES_D0}})
d9a_mes = pd.DataFrame(d9a_mes).set_index(["modele", "echantillon"])
print(f"\nD9.a Sans les défauts COVID côté remboursement : {nombre(int((app & COVID_L).sum()))} lignes "
      f"d'apprentissage retirées ; corrections réestimées (écart absolu moyen "
      f"{fr(np.mean(np.abs(beta_sc - beta)), 4)}, au plus {fr(np.max(np.abs(beta_sc - beta)), 4)}) :")
with pd.option_context("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 60):
    print(d9a_corr.round(4).to_string())
    print(d9a_mes.round(4).to_string())
enregistrer_csv(d9a_corr.round(6), "D9a_corrections_sans_covid.csv")
enregistrer_csv(d9a_mes.round(6), "D9a_mesures_sans_covid.csv")

# --- D9.b  Le choc des prix des logements --------------------------------------------------------------------------
VALEUR_CHOC = valeur_d * (1 + CHOC_PRIX)
resultats_prix = {}
for nom_s, (choc, _) in POIDS_SCENARIOS.items():
    for avec in (True, False):
        resultats_prix[(nom_s, avec)] = projeter(choc, avec, valeur=VALEUR_CHOC)[:3]
d9b = []
for nom_v, res in (("prix de la date d (D8)", RESULTATS_D8),
                   (f"prix × {fr(1 + CHOC_PRIX, 2)}", resultats_prix)):
    l = {"version": nom_v}
    for avec, suffixe in ((True, "avec_remb"), (False, "sans_remb")):
        p12 = sum(p * res[(nom_s, avec)][0] for nom_s, (_, p) in POIDS_SCENARIOS.items())
        pvie = sum(p * res[(nom_s, avec)][1] for nom_s, (_, p) in POIDS_SCENARIOS.items())
        l.update({f"perte_comptabilisee_{suffixe}": np.where(ETAPE_2, pvie, p12).sum(),
                  f"perte_vie_{suffixe}": pvie.sum(), f"taux_perte_vie_{suffixe}": pvie.sum() / SOLDE_TOTAL})
    d9b.append(l)
d9b = pd.DataFrame(d9b).set_index("version")
d9b.loc["choc / D8"] = d9b.iloc[1] / d9b.iloc[0]
lgd_choc, ltv_choc = lgd_de(solde_d, VALEUR_CHOC)
print(f"\nD9.b Choc des prix des logements ({pct(CHOC_PRIX, 0)} à la date du portefeuille ; scénarios {NOM_PONDERE}) :")
print(f"     Part du solde à LTV courant > 80 : {pct(solde_d[ltv_courant_d > 80].sum() / SOLDE_TOTAL)} avant, "
      f"{pct(solde_d[ltv_choc > 80].sum() / SOLDE_TOTAL)} après ; > 100 : "
      f"{pct(solde_d[ltv_courant_d > 100].sum() / SOLDE_TOTAL, 2)} avant, {pct(solde_d[ltv_choc > 100].sum() / SOLDE_TOTAL, 2)} après ; "
      f"LGD moyenne (pondérée par le solde) {pct(np.average(lgd_d, weights=solde_d), 2)} avant, "
      f"{pct(np.average(lgd_choc, weights=solde_d), 2)} après")
with pd.option_context("display.width", 250):
    print(d9b.T.to_string(float_format=lambda x: f"{x:,.4f}".replace(",", " ") if abs(x) < 100
                          else f"{x:,.0f}".replace(",", " ")))
enregistrer_csv(d9b.round(6), "D9b_choc_prix.csv")

# --- D9.c  L'écart en classes fixes ---------------------------------------------------------------------------
BORNES_FIXES = np.arange(-BORNE_ECART_FIXE, BORNE_ECART_FIXE + PAS_ECART_FIXE / 2, PAS_ECART_FIXE)
classe_fixe = np.digitize(ecart, BORNES_FIXES)                 # 0 : < −3 ; … ; dernière : ≥ 3
NB_FIXES = len(BORNES_FIXES) + 1
NOMS_FIXES = ([f"< {fr(BORNES_FIXES[0], 2)}"]
              + [f"[{fr(a, 2)} ; {fr(b, 2)}[" for a, b in zip(BORNES_FIXES[:-1], BORNES_FIXES[1:])]
              + [f"≥ {fr(BORNES_FIXES[-1], 2)}"])
ht = MASQUES["hors temps"]


def par_classe_fixe(masque, valeurs):
    return np.bincount(classe_fixe[masque], weights=valeurs, minlength=NB_FIXES)


n_app_f = par_classe_fixe(app, None)
n_ht_f = par_classe_fixe(ht, None)
d9c = pd.DataFrame({"classe_ecart": NOMS_FIXES, "lignes_app": n_app_f,
                    "taux_observe_app": par_classe_fixe(app, Y[app]) / np.maximum(n_app_f, 1),
                    "lignes_ht": n_ht_f,
                    "taux_observe_ht": par_classe_fixe(ht, Y[ht]) / np.maximum(n_ht_f, 1),
                    "taux_prevu_ht": par_classe_fixe(ht, PREVU_MODELE[ht].astype(np.float64)) / np.maximum(n_ht_f, 1)})
d9c.loc[d9c["lignes_app"] == 0, "taux_observe_app"] = np.nan
d9c.loc[d9c["lignes_ht"] == 0, ["taux_observe_ht", "taux_prevu_ht"]] = np.nan
d9c["prevu_sur_observe_ht"] = d9c["taux_prevu_ht"] / d9c["taux_observe_ht"]
print(f"\nD9.c L'écart en classes fixes de {fr(PAS_ECART_FIXE, 2)} point ({NOM_MODELE}, sans marge) :")
with pd.option_context("display.width", 250, "display.max_rows", 60):
    print(d9c.round(4).to_string(index=False))
enregistrer_csv(d9c.round(6).set_index("classe_ecart"), "D9c_ecart_classes_fixes.csv")

# --- D9.d  Les chocs de taux sur le portefeuille -----------------------------------------------------------------
# L'hybride recalculé : la log-cote de la régression du bloc 3 change par ses classes d'écart et de gain en
# dollars (écart × solde / 100) ; la correction de D1 change si le prêt entre dans la case « occasion » ou en
# sort. Puis la marge IFRS 9 de D4.
assert not RECALAGE_GARDE, "D9.d suppose le modèle sans recalage (D3.g)"
assert {"ecart", "gain_dollars"} <= set(BORNES_REG) and {"ecart", "gain_dollars"} <= set(VARIABLES_REG)


def coefficients_classes(v):
    """Coefficient de chaque classe de v dans la régression du bloc 3 (0 pour la classe de référence)."""
    c = np.zeros(len(BORNES_REG[v]) + 1)
    for (w, k), val in COEFS_REG.items():
        if w == v:
            c[int(k)] = 0.0 if not np.isfinite(val) else val
    return c


COEF_ECART, COEF_GAIN = coefficients_classes("ecart"), coefficients_classes("gain_dollars")
ECART_P = ecart[lp].astype(np.float64)
CLASSE_E0 = en_classes(ECART_P, BORNES_REG["ecart"])
CLASSE_G0 = en_classes(ECART_P * solde_d / 100, BORNES_REG["gain_dollars"])
CASE_P = case[lp].astype(np.int64)
OCC_P = occasion[lp].astype(np.int64)


def remboursement_choque(choc):
    """Taux de remboursement à 12 mois (IFRS 9) de chaque prêt du portefeuille, l'écart diminué de choc."""
    e = ECART_P - choc
    d_logit = (COEF_ECART[en_classes(e, BORNES_REG["ecart"])] - COEF_ECART[CLASSE_E0]
               + COEF_GAIN[en_classes(e * solde_d / 100, BORNES_REG["gain_dollars"])] - COEF_GAIN[CLASSE_G0])
    logit_p = LOGIT_REG[lp] + d_logit
    if HYBRIDE_GARDE:
        logit_p = logit_p + CORRECTION[CASE_P + ((e > SEUIL_OCCASION).astype(np.int64) - OCC_P) * NB_ANC]
    return expit(logit_p) * FACTEUR_IFRS9


controle_d9 = np.abs(remboursement_choque(0.0) - REMB_D)
print(f"\nD9.d Contrôle : à choc nul, l'hybride recalculé redonne le taux de D4 (écart absolu au plus "
      f"{fr(controle_d9.max(), 6)} ; prêts à plus de 0,0001 : {nombre(int((controle_d9 > 1e-4).sum()))})")
d9d = []
for choc in CHOCS_TAUX:
    r_c = remboursement_choque(choc)
    e_s = ECART_P - choc
    r_s = np.where(e_s > SEUIL_OCCASION, 2, np.where(e_s < SEUIL_VERROUILLE, 0, 1))
    r_table = REMB_D * TAUX_TABLE[numero_case[classe_anc[lp], r_s, G_P]] / TAUX_TABLE_D
    p12, pvie, duree, _ = projeter(choc, True, remb_depart=r_c)
    d9d.append({"choc_pmms_points": choc, "part_verrouille": float((r_s == 0).mean()),
                "part_occasion": float((r_s == 2).mean()),
                "remboursement_12_mois_hybride": float(np.average(r_c, weights=solde_d)),
                "remboursement_12_mois_methode_d8": float(np.average(r_table, weights=solde_d)),
                "perte_12_mois": p12.sum(), "perte_vie_avec_remb": pvie.sum(),
                "taux_perte_vie": pvie.sum() / SOLDE_TOTAL,
                "duree_de_vie": float(np.average(duree, weights=solde_d))})
d9d = pd.DataFrame(d9d).set_index("choc_pmms_points")
d9d["perte_vie_sur_choc_nul"] = d9d["perte_vie_avec_remb"] / d9d.loc[0.0, "perte_vie_avec_remb"]
print(f"     Chocs du PMMS (remboursement pondéré par le solde ; perte sur la vie avec le remboursement de l'hybride "
      f"recalculé ; sans remboursement : {nombre(int(RESULTATS_D8[(NOM_CENTRAL, False)][1].sum()))} $) :")
with pd.option_context("display.width", 250):
    print(d9d.to_string(float_format=lambda x: f"{x:,.4f}".replace(",", " ") if abs(x) < 100
                        else f"{x:,.0f}".replace(",", " ")))
enregistrer_csv(d9d.round(6), "D9d_chocs_de_taux.csv")
print("    -> sorties/bloc4/D9a_corrections_sans_covid.csv, D9a_mesures_sans_covid.csv, D9b_choc_prix.csv, "
      "D9c_ecart_classes_fixes.csv, D9d_chocs_de_taux.csv")


# ===========================================================================
# D9.e. SENSIBILITE COMPARATIVE DES TROIS MODELES AUX TAUX
# ===========================================================================
# Objectif :
# Comparer la reaction economique des trois modeles :
#   - Regression logistique
#   - LightGBM
#   - Hybride
#
# Indicateurs :
#   - RA a 12 mois
#   - Nombre attendu de remboursements
#   - Sensibilite aux taux
#   - Duree de vie attendue
#   - ECL Lifetime
#   - Monotonie individuelle et agregee
#
# Trois conventions :
#   - Sans marge : sensibilite propre du modele
#   - IFRS 9 : facteur commun de D4
#   - ALM : facteur commun de D4
#
# Les autres hypotheses restent identiques.
# Aucun reentrainement ni changement du modele final.

print("\n" + "=" * 80)
print("D9.e SENSIBILITE COMPARATIVE DES TROIS MODELES")
print("=" * 80)

# ---------------------------------------------------------------------------
# D9.e.1 - Parametres
# ---------------------------------------------------------------------------

NOM_REG_D9E = "Regression"

NOM_LGB_D9E = "LightGBM"

NOM_HYB_D9E = "Hybride"

MODELES_D9E = [

    NOM_REG_D9E,

    NOM_LGB_D9E,

    NOM_HYB_D9E
]

CHOCS_D9E = sorted(CHOCS_TAUX)

FACTEURS_D9E = {

    "Sans marge": 1.0,

    "IFRS 9": FACTEUR_IFRS9,

    "ALM": FACTEUR_ALM
}

TOL_D9E = 1e-8

NB_PRETS_D9E = len(lp)

assert 0.0 in CHOCS_D9E

assert not RECALAGE_GARDE, (

    "D9.e suppose le modele hybride sans recalage"
)

assert HYBRIDE_GARDE

print(f"    Prets : {NB_PRETS_D9E:,}")

print(f"    Encours : {SOLDE_TOTAL / 1e9:.2f} Md$")

print(f"    Chocs : {CHOCS_D9E}")

# ---------------------------------------------------------------------------
# D9.e.2 - Chargement des variables du LightGBM
# ---------------------------------------------------------------------------

FICHIER_LGB_D9E = (

    FICHIERS / "portefeuille_lightgbm_bloc3.parquet"
)

if not FICHIER_LGB_D9E.exists():

    raise FileNotFoundError(

        "Executer C16.d du bloc 3 avant D9.e : "

        f"{FICHIER_LGB_D9E}"
    )

table_lgb_d9e = pd.read_parquet(

    FICHIER_LGB_D9E
)

assert len(table_lgb_d9e) == len(lp)

assert table_lgb_d9e["pos"].is_unique

# Remise dans l'ordre exact du portefeuille D8.

table_lgb_d9e = (

    table_lgb_d9e

    .set_index("pos")

    .reindex(pp)
)

assert (

    table_lgb_d9e["mois_ref"].to_numpy()

    == DATE_PORTEFEUILLE

).all()

assert set(VARIABLES_LGB) <= set(

    table_lgb_d9e.columns
)

X_LGB_D9E = table_lgb_d9e[

    VARIABLES_LGB

].to_numpy(

    dtype=np.float32,

    copy=True
)

del table_lgb_d9e

assert X_LGB_D9E.shape == (

    len(lp),

    MODELE_LGB.num_feature()
)

assert {

    "ecart",

    "gain_dollars"

} <= set(VARIABLES_LGB)

# Les autres variables du LightGBM retenu
# sont maintenues constantes dans le choc.

IND_ECART_D9E = VARIABLES_LGB.index("ecart")

IND_GAIN_D9E = VARIABLES_LGB.index("gain_dollars")

ECART_LGB_D9E = (

    X_LGB_D9E[:, IND_ECART_D9E]

    .astype(np.float64)
)

GAIN_LGB_D9E = (

    X_LGB_D9E[:, IND_GAIN_D9E]

    .astype(np.float64)
)

# Controle des variables financieres.

assert np.allclose(

    ECART_LGB_D9E,

    ECART_P,

    rtol=1e-5,

    atol=1e-5
)

assert np.allclose(

    GAIN_LGB_D9E,

    ECART_P * solde_d / 100,

    rtol=1e-4,

    atol=0.1
)

# ---------------------------------------------------------------------------
# D9.e.3 - Fonction de choc de la regression
# ---------------------------------------------------------------------------
# On reprend exactement les coefficients
# de D9.d, sans appliquer la correction hybride.

def regression_choquee_d9e(choc):

    e = ECART_P - choc

    classe_e = en_classes(

        e,

        BORNES_REG["ecart"]
    )

    classe_g = en_classes(

        e * solde_d / 100,

        BORNES_REG["gain_dollars"]
    )

    delta_logit = (

        COEF_ECART[classe_e]

        - COEF_ECART[CLASSE_E0]

        + COEF_GAIN[classe_g]

        - COEF_GAIN[CLASSE_G0]
    )

    logit_p = (

        LOGIT_REG[lp]

        + delta_logit
    )

    return expit(logit_p)


# ---------------------------------------------------------------------------
# D9.e.4 - Fonction de choc du LightGBM
# ---------------------------------------------------------------------------
# On modifie les variables touchees par le choc,
# puis on interroge le modele deja entraine.
#
# Aucun nouvel entrainement.

def lightgbm_choque_d9e(choc):

    X = X_LGB_D9E.copy()

    X[:, IND_ECART_D9E] = (

        ECART_LGB_D9E - choc
    )

    X[:, IND_GAIN_D9E] = (

        GAIN_LGB_D9E

        - choc * solde_d / 100
    )

    prevu = MODELE_LGB.predict(X)

    del X

    return np.asarray(

        prevu,

        dtype=np.float64
    )


# ---------------------------------------------------------------------------
# D9.e.5 - Fonction de choc de l'hybride
# ---------------------------------------------------------------------------
# La fonction de D9.d contient deja
# le facteur IFRS 9.
#
# On le retire pour retrouver le score brut,
# puis on applique la meme convention
# de marge aux trois modeles.

def hybride_choque_d9e(choc):

    return (

        remboursement_choque(choc)

        / FACTEUR_IFRS9
    )


FONCTIONS_D9E = {

    NOM_REG_D9E: regression_choquee_d9e,

    NOM_LGB_D9E: lightgbm_choque_d9e,

    NOM_HYB_D9E: hybride_choque_d9e
}

# ---------------------------------------------------------------------------
# D9.e.6 - Controles a choc nul
# ---------------------------------------------------------------------------
# Chaque modele doit retrouver ses previsions
# originales en l'absence de choc.

REFERENCES_D9E = {

    NOM_REG_D9E: PREVU_REG[lp],

    NOM_LGB_D9E: PREVU_LGB[lp],

    NOM_HYB_D9E: (

        REMB_D / FACTEUR_IFRS9
    )
}

lignes_controles_d9e = []

for nom in MODELES_D9E:

    prevu = FONCTIONS_D9E[nom](0.0)

    reference = REFERENCES_D9E[nom]

    erreur = np.abs(prevu - reference)

    lignes_controles_d9e.append({

        "modele": nom,

        "erreur_absolue_moyenne": float(

            erreur.mean()
        ),

        "erreur_absolue_max": float(

            erreur.max()
        ),

        "part_ecart_superieur_1e_4": float(

            (erreur > 1e-4).mean()
        )
    })

    assert np.allclose(

        prevu,

        reference,

        rtol=1e-5,

        atol=1e-4

    ), (

        f"D9.e : le modele {nom} ne retrouve "

        "pas ses previsions a choc nul"
    )

    print(f"    Controle {nom} : OK")

d9e_controles = pd.DataFrame(

    lignes_controles_d9e

).set_index("modele")

# ---------------------------------------------------------------------------
# D9.e.7 - Calcul des scores sous chaque choc
# ---------------------------------------------------------------------------

PREVISIONS_D9E = {}

for nom in MODELES_D9E:

    for choc in CHOCS_D9E:

        p = FONCTIONS_D9E[nom](choc)

        assert len(p) == len(lp)

        assert np.isfinite(p).all()

        assert (p >= 0).all()

        assert (p <= 1).all()

        PREVISIONS_D9E[(nom, choc)] = p

# PD de premiere annee :
# identique pour les trois modeles.

codes_pd_d9e = dict(

    CODES_PD_P,

    anciennete=en_classes(

        anc_d,

        BORNES_REG["anciennete"]
    )
)

PD_1_D9E = np.minimum(

    pd_lignes(

        MODELE_DEFAUT,

        codes_pd_d9e

    ).astype(np.float64)

    * FACTEUR_PD,

    1
)

# ---------------------------------------------------------------------------
# D9.e.8 - Projection financiere comparative
# ---------------------------------------------------------------------------
# Les trois modeles sont soumis au meme moteur
# de projection de D8.
#
# La matrice de 118 segments et les classes
# de risque hybrides sont maintenues constantes
# pour isoler l'effet du score initial.
#
# Le parametre remb_depart de projeter()
# permet d'utiliser un score deja choque.
# Le choc n'est donc pas applique deux fois.

lignes_d9e = []

for nom in MODELES_D9E:

    print(f"\nModele : {nom}")

    for choc in CHOCS_D9E:

        p_brut = PREVISIONS_D9E[(nom, choc)]

        ecart_s = ECART_P - choc

        regime_s = np.where(

            ecart_s > SEUIL_OCCASION,

            2,

            np.where(

                ecart_s < SEUIL_VERROUILLE,

                0,

                1
            )
        )

        for usage, facteur in FACTEURS_D9E.items():

            # Score apres application de la marge.

            p_marge = np.clip(

                p_brut * facteur,

                0.0,

                1.0
            )

            # Probabilite effectivement utilisee
            # en premiere annee apres prise
            # en compte du defaut concurrent.

            p_effectif = np.minimum(

                p_marge,

                1 - PD_1_D9E
            )

            # Projection sur toute la vie.

            p12, pvie, duree, _ = projeter(

                choc,

                True,

                remb_depart=p_marge
            )

            ecl_vie_sans = float(

                RESULTATS_D8[

                    (NOM_CENTRAL, False)

                ][1].sum()
            )

            ecl_vie = float(pvie.sum())

            duree_moyenne = float(

                np.average(

                    duree,

                    weights=solde_d
                )
            )

            lignes_d9e.append({

                "modele": nom,

                "usage": usage,

                "choc_pmms_points": choc,

                "choc_pmms_pb": int(

                    round(choc * 100)
                ),

                "prets": len(lp),

                "encours": SOLDE_TOTAL,

                "facteur_marge": facteur,

                "part_verrouille": float(

                    (regime_s == 0).mean()
                ),

                "part_neutre": float(

                    (regime_s == 1).mean()
                ),

                "part_occasion": float(

                    (regime_s == 2).mean()
                ),

                "ra_brut_moyen": float(

                    p_brut.mean()
                ),

                "ra_moyen_avant_concurrence": float(

                    p_marge.mean()
                ),

                "ra_12_mois_moyen": float(

                    p_effectif.mean()
                ),

                "ra_12_mois_pondere_solde": float(

                    np.average(

                        p_effectif,

                        weights=solde_d
                    )
                ),

                "ra_pondere_avant_concurrence": float(

                    np.average(

                        p_marge,

                        weights=solde_d
                    )
                ),

                "remboursements_attendus": float(

                    p_effectif.sum()
                ),

                "part_plafonnee": float(

                    (p_marge > 1 - PD_1_D9E).mean()
                ),

                "ecl_12_mois": float(

                    p12.sum()
                ),

                "ecl_lifetime": ecl_vie,

                "ecl_lifetime_sans_ra": ecl_vie_sans,

                "reduction_ecl_pct": (

                    100 * (

                        1 - ecl_vie / ecl_vie_sans
                    )
                ),

                "taux_perte_lifetime": (

                    ecl_vie / SOLDE_TOTAL
                ),

                "duree_de_vie": duree_moyenne
            })

        print(

            f"    Choc {choc:+.2f} point : "

            f"RA brut moyen {p_brut.mean():.2%}"
        )

d9e = pd.DataFrame(lignes_d9e).set_index([

    "modele",

    "usage",

    "choc_pmms_points"
]).sort_index()

# ---------------------------------------------------------------------------
# D9.e.9 - Variations par rapport au scenario central
# ---------------------------------------------------------------------------

for nom in MODELES_D9E:

    for usage in FACTEURS_D9E:

        central = d9e.loc[(nom, usage, 0.0)]

        for choc in CHOCS_D9E:

            cle = (nom, usage, choc)

            r = d9e.loc[cle]

            d9e.loc[

                cle,

                "variation_ra_points_pct"

            ] = 100 * (

                r["ra_12_mois_pondere_solde"]

                - central["ra_12_mois_pondere_solde"]
            )

            d9e.loc[

                cle,

                "variation_ra_pct"

            ] = 100 * (

                r["ra_12_mois_pondere_solde"]

                / central["ra_12_mois_pondere_solde"]

                - 1
            )

            d9e.loc[

                cle,

                "variation_ecl_MUSD"

            ] = (

                r["ecl_lifetime"]

                - central["ecl_lifetime"]

            ) / 1e6

            d9e.loc[

                cle,

                "variation_ecl_pct"

            ] = 100 * (

                r["ecl_lifetime"]

                / central["ecl_lifetime"]

                - 1
            )

            d9e.loc[

                cle,

                "variation_duree_annees"

            ] = (

                r["duree_de_vie"]

                - central["duree_de_vie"]
            )

# ---------------------------------------------------------------------------
# D9.e.10 - Controle de reproduction de D9.d
# ---------------------------------------------------------------------------

for choc in CHOCS_D9E:

    r = d9e.loc[(NOM_HYB_D9E, "IFRS 9", choc)]

    reference = d9d.loc[choc]

    assert np.isclose(

        r["ra_pondere_avant_concurrence"],

        reference["remboursement_12_mois_hybride"],

        rtol=1e-6,

        atol=1e-8
    )

    assert np.isclose(

        r["ecl_lifetime"],

        reference["perte_vie_avec_remb"],

        rtol=1e-6,

        atol=1e-3
    )

    assert np.isclose(

        r["duree_de_vie"],

        reference["duree_de_vie"],

        rtol=1e-6,

        atol=1e-6
    )

print("\n    Reproduction de D9.d : OK")

# ---------------------------------------------------------------------------
# D9.e.11 - Monotonie individuelle
# ---------------------------------------------------------------------------
# Lorsque le PMMS augmente :
#   le RA devrait diminuer ou rester stable.
#
# On mesure :
#   - les reactions attendues
#   - les absences de reaction
#   - les reactions contraires
#
# Une absence de reaction peut provenir
# du fonctionnement par classes ou par arbres.

lignes_monotonie_d9e = []

for nom in MODELES_D9E:

    for choc_1, choc_2 in zip(

        CHOCS_D9E[:-1],

        CHOCS_D9E[1:]
    ):

        p1 = PREVISIONS_D9E[(nom, choc_1)]

        p2 = PREVISIONS_D9E[(nom, choc_2)]

        delta = p2 - p1

        attendu = delta < -TOL_D9E

        stable = np.abs(delta) <= TOL_D9E

        contraire = delta > TOL_D9E

        lignes_monotonie_d9e.append({

            "modele": nom,

            "choc_depart": choc_1,

            "choc_arrivee": choc_2,

            "part_reaction_attendue": float(

                attendu.mean()
            ),

            "part_sans_reaction": float(

                stable.mean()
            ),

            "part_reaction_contraire": float(

                contraire.mean()
            ),

            "part_encours_reaction_contraire": float(

                solde_d[contraire].sum()

                / SOLDE_TOTAL
            ),

            "variation_moyenne_points_pct": float(

                100 * delta.mean()
            ),

            "variation_absolue_moyenne_points_pct": (

                float(100 * np.abs(delta).mean())
            ),

            "variation_ponderee_points_pct": float(

                100 * np.average(

                    delta,

                    weights=solde_d
                )
            )
        })

d9e_monotonie = pd.DataFrame(

    lignes_monotonie_d9e

).set_index([

    "modele",

    "choc_depart",

    "choc_arrivee"
])

# ---------------------------------------------------------------------------
# D9.e.12 - Monotonie sur l'ensemble des chocs
# ---------------------------------------------------------------------------

lignes_monotonie_globale_d9e = []

for nom in MODELES_D9E:

    matrice_p = np.column_stack([

        PREVISIONS_D9E[(nom, choc)]

        for choc in CHOCS_D9E
    ])

    differences = np.diff(

        matrice_p,

        axis=1
    )

    monotone = (

        differences <= TOL_D9E

    ).all(axis=1)

    strictement_reactif = (

        differences < -TOL_D9E

    ).all(axis=1)

    totalement_stable = (

        np.abs(differences) <= TOL_D9E

    ).all(axis=1)

    contraire_au_moins_une_fois = (

        differences > TOL_D9E

    ).any(axis=1)

    lignes_monotonie_globale_d9e.append({

        "modele": nom,

        "part_monotone": float(

            monotone.mean()
        ),

        "part_strictement_reactive": float(

            strictement_reactif.mean()
        ),

        "part_totalement_stable": float(

            totalement_stable.mean()
        ),

        "part_contraire_au_moins_une_fois": float(

            contraire_au_moins_une_fois.mean()
        ),

        "part_encours_non_monotone": float(

            solde_d[~monotone].sum()

            / SOLDE_TOTAL
        )
    })

    del matrice_p, differences

d9e_monotonie_globale = pd.DataFrame(

    lignes_monotonie_globale_d9e

).set_index("modele")

# ---------------------------------------------------------------------------
# D9.e.13 - Sensibilite par regime initial
# ---------------------------------------------------------------------------
# Les groupes sont fixes au scenario central.
# Cela evite de confondre changement de comportement
# et changement de composition des segments.

lignes_regimes_d9e = []

for nom in MODELES_D9E:

    for r in range(NB_R):

        m = regime[lp] == r

        if not m.any():
            continue

        p0 = PREVISIONS_D9E[(nom, 0.0)][m]

        ra0 = float(

            np.average(

                p0,

                weights=solde_d[m]
            )
        )

        for choc in CHOCS_D9E:

            p = PREVISIONS_D9E[(nom, choc)][m]

            ra = float(

                np.average(

                    p,

                    weights=solde_d[m]
                )
            )

            lignes_regimes_d9e.append({

                "modele": nom,

                "regime_initial": NOMS_REGIMES[r],

                "choc_pmms_points": choc,

                "prets": int(m.sum()),

                "encours": float(solde_d[m].sum()),

                "ra_moyen": float(p.mean()),

                "ra_pondere_solde": ra,

                "variation_ra_points_pct": (

                    100 * (ra - ra0)
                ),

                "variation_ra_pct": (

                    100 * (ra / ra0 - 1)

                    if ra0 > 0

                    else np.nan
                )
            })

d9e_regimes = pd.DataFrame(

    lignes_regimes_d9e

).set_index([

    "modele",

    "regime_initial",

    "choc_pmms_points"
])

# ---------------------------------------------------------------------------
# D9.e.14 - Sensibilite par classe de risque
# ---------------------------------------------------------------------------
# Classes hybrides fixes utilisees uniquement
# comme groupes communs de comparaison.

lignes_classes_d9e = []

for nom in MODELES_D9E:

    for g in np.unique(G_P):

        m = G_P == g

        p0 = PREVISIONS_D9E[(nom, 0.0)][m]

        ra0 = float(

            np.average(

                p0,

                weights=solde_d[m]
            )
        )

        for choc in CHOCS_D9E:

            p = PREVISIONS_D9E[(nom, choc)][m]

            ra = float(

                np.average(

                    p,

                    weights=solde_d[m]
                )
            )

            lignes_classes_d9e.append({

                "modele": nom,

                "classe_de_risque": int(g) + 1,

                "choc_pmms_points": choc,

                "prets": int(m.sum()),

                "encours": float(solde_d[m].sum()),

                "ra_pondere_solde": ra,

                "variation_ra_points_pct": (

                    100 * (ra - ra0)
                ),

                "variation_ra_pct": (

                    100 * (ra / ra0 - 1)

                    if ra0 > 0

                    else np.nan
                )
            })

d9e_classes = pd.DataFrame(

    lignes_classes_d9e

).set_index([

    "modele",

    "classe_de_risque",

    "choc_pmms_points"
])

# ---------------------------------------------------------------------------
# D9.e.15 - Indicateurs de sensibilite aux taux
# ---------------------------------------------------------------------------
# Sensibilite centrale :
#
# [RA(+100 pb) - RA(-100 pb)] / 2
#
# Le resultat est exprime en points de
# pourcentage de RA par hausse de 100 pb.
#
# Asymetrie :
# comparaison des amplitudes de reaction
# a une baisse et a une hausse de meme taille.

CHOC_BAISSE_D9E = min(CHOCS_D9E)

CHOC_HAUSSE_D9E = max(CHOCS_D9E)

lignes_sensibilite_d9e = []

for nom in MODELES_D9E:

    for usage in FACTEURS_D9E:

        baisse = d9e.loc[

            (nom, usage, CHOC_BAISSE_D9E)
        ]

        central = d9e.loc[

            (nom, usage, 0.0)
        ]

        hausse = d9e.loc[

            (nom, usage, CHOC_HAUSSE_D9E)
        ]

        ra_baisse = baisse[

            "ra_12_mois_pondere_solde"
        ]

        ra_central = central[

            "ra_12_mois_pondere_solde"
        ]

        ra_hausse = hausse[

            "ra_12_mois_pondere_solde"
        ]

        amplitude_baisse = (

            ra_baisse - ra_central
        )

        amplitude_hausse = (

            ra_central - ra_hausse
        )

        sensibilite = (

            100 * (ra_hausse - ra_baisse)

            / (

                CHOC_HAUSSE_D9E

                - CHOC_BAISSE_D9E
            )
        )

        sous = d9e.loc[(nom, usage)].sort_index()

        ra_monotone = bool(

            (

                np.diff(

                    sous["ra_12_mois_pondere_solde"]
                )

                <= TOL_D9E

            ).all()
        )

        duree_monotone = bool(

            (

                np.diff(sous["duree_de_vie"])

                >= -TOL_D9E

            ).all()
        )

        ecl_monotone = bool(

            (

                np.diff(sous["ecl_lifetime"])

                >= -1e-3

            ).all()
        )

        lignes_sensibilite_d9e.append({

            "modele": nom,

            "usage": usage,

            "ra_baisse_pct": 100 * ra_baisse,

            "ra_central_pct": 100 * ra_central,

            "ra_hausse_pct": 100 * ra_hausse,

            "sensibilite_ra_pp_par_100pb": (

                sensibilite
            ),

            "variation_ra_baisse_pct": (

                baisse["variation_ra_pct"]
            ),

            "variation_ra_hausse_pct": (

                hausse["variation_ra_pct"]
            ),

            "amplitude_ra_baisse_pp": (

                100 * amplitude_baisse
            ),

            "amplitude_ra_hausse_pp": (

                100 * amplitude_hausse
            ),

            "asymetrie_ra": (

                amplitude_baisse / amplitude_hausse

                if amplitude_hausse > TOL_D9E

                else np.nan
            ),

            "duree_baisse": baisse["duree_de_vie"],

            "duree_centrale": central["duree_de_vie"],

            "duree_hausse": hausse["duree_de_vie"],

            "risque_contraction_annees": (

                central["duree_de_vie"]

                - baisse["duree_de_vie"]
            ),

            "risque_extension_annees": (

                hausse["duree_de_vie"]

                - central["duree_de_vie"]
            ),

            "ecl_baisse_MUSD": (

                baisse["ecl_lifetime"] / 1e6
            ),

            "ecl_centrale_MUSD": (

                central["ecl_lifetime"] / 1e6
            ),

            "ecl_hausse_MUSD": (

                hausse["ecl_lifetime"] / 1e6
            ),

            "variation_ecl_baisse_pct": (

                baisse["variation_ecl_pct"]
            ),

            "variation_ecl_hausse_pct": (

                hausse["variation_ecl_pct"]
            ),

            "ra_monotone": ra_monotone,

            "duree_monotone": duree_monotone,

            "ecl_monotone": ecl_monotone,

            "part_monotone_individuellement": (

                d9e_monotonie_globale.loc[

                    nom,

                    "part_monotone"
                ]
            ),

            "part_totalement_stable": (

                d9e_monotonie_globale.loc[

                    nom,

                    "part_totalement_stable"
                ]
            )
        })

d9e_sensibilite = pd.DataFrame(

    lignes_sensibilite_d9e

).set_index([

    "modele",

    "usage"
])

# ---------------------------------------------------------------------------
# D9.e.16 - Tableaux comparatifs pour la presentation
# ---------------------------------------------------------------------------

tableaux_d9e = {}

for usage in FACTEURS_D9E:

    sous = d9e.xs(

        usage,

        level="usage"
    ).reset_index()

    sous["ra_pct"] = (

        100 * sous["ra_12_mois_pondere_solde"]
    )

    sous["ecl_lifetime_MUSD"] = (

        sous["ecl_lifetime"] / 1e6
    )

    tableaux_d9e[usage] = sous.pivot(

        index="choc_pmms_pb",

        columns="modele",

        values=[

            "ra_pct",

            "remboursements_attendus",

            "duree_de_vie",

            "ecl_lifetime_MUSD"
        ]
    )

# ---------------------------------------------------------------------------
# D9.e.17 - Affichage des resultats
# ---------------------------------------------------------------------------

print("\nD9.e.1 Controles a choc nul :")

print(

    d9e_controles.round(8).to_string()
)

print("\nD9.e.2 Comparaison sans marge :")

print(

    tableaux_d9e["Sans marge"]

    .round(4).to_string()
)

print("\nD9.e.3 Comparaison IFRS 9 :")

print(

    tableaux_d9e["IFRS 9"]

    .round(4).to_string()
)

print("\nD9.e.4 Comparaison ALM :")

print(

    tableaux_d9e["ALM"]

    .round(4).to_string()
)

print("\nD9.e.5 Monotonie individuelle :")

print(

    d9e_monotonie_globale

    .round(6).to_string()
)

print("\nD9.e.6 Synthese des sensibilites ALM :")

with pd.option_context(

    "display.width", 250,

    "display.max_columns", 30

):

    print(

        d9e_sensibilite

        .xs("ALM", level="usage")

        .round(4).T.to_string()
    )

# Aucun classement automatique des modeles :
# une sensibilite plus forte n'est pas
# necessairement une sensibilite plus juste.
#
# Le jugement doit tenir compte :
#   - du sens economique de la reaction
#   - de la monotonie individuelle
#   - des absences de reaction
#   - de la calibration hors temps
#   - des risques de contraction et extension
#   - des limites d'extrapolation.

# ---------------------------------------------------------------------------
# D9.e.18 - Enregistrement des sorties
# ---------------------------------------------------------------------------

enregistrer_csv(

    d9e_controles.round(8),

    "D9e1_controles_choc_nul.csv"
)

enregistrer_csv(

    d9e.round(8),

    "D9e2_comparaison_trois_modeles.csv"
)

enregistrer_csv(

    d9e_monotonie.round(8),

    "D9e3_monotonie_par_choc.csv"
)

enregistrer_csv(

    d9e_monotonie_globale.round(8),

    "D9e4_monotonie_globale.csv"
)

enregistrer_csv(

    d9e_regimes.round(8),

    "D9e5_sensibilite_par_regime.csv"
)

enregistrer_csv(

    d9e_classes.round(8),

    "D9e6_sensibilite_par_classe.csv"
)

enregistrer_csv(

    d9e_sensibilite.round(8),

    "D9e7_synthese_sensibilites.csv"
)

enregistrer_csv(

    tableaux_d9e["Sans marge"].round(6),

    "D9e8_comparaison_sans_marge.csv"
)

enregistrer_csv(

    tableaux_d9e["IFRS 9"].round(6),

    "D9e9_comparaison_ifrs9.csv"
)

enregistrer_csv(

    tableaux_d9e["ALM"].round(6),

    "D9e10_comparaison_alm.csv"
)

print("\n    -> sorties/bloc4/")

print("       D9e1_controles_choc_nul.csv")
print("       D9e2_comparaison_trois_modeles.csv")
print("       D9e3_monotonie_par_choc.csv")
print("       D9e4_monotonie_globale.csv")
print("       D9e5_sensibilite_par_regime.csv")
print("       D9e6_sensibilite_par_classe.csv")
print("       D9e7_synthese_sensibilites.csv")
print("       D9e8_comparaison_sans_marge.csv")
print("       D9e9_comparaison_ifrs9.csv")
print("       D9e10_comparaison_alm.csv")

# Liberation des variables volumineuses.

del X_LGB_D9E, PREVISIONS_D9E

# IMPORTANT :
# D9.e ne modifie aucun modele.
# Les hypotheses financieres de D8 sont conservees.
# D10 reste inchange.

arreter_apres("D9")


# ===========================================================================
# D10. LA SYNTHÈSE ET L'ENREGISTREMENT
# ===========================================================================
# Rien n'est recalculé : on rassemble ce que D1 à D9 ont décidé et mesuré, puis on enregistre le modèle
# composite pour la suite (rapport, réutilisation).
#   D10.a les verdicts H25 à H28 ;
#   D10.b les décisions prises, chacune avec la règle qui l'a prise ;
#   D10.c les chiffres clés ;
#   D10.d l'enregistrement dans sorties/bloc4/modele_final/.

# --- D10.a  Les verdicts ------------------------------------------------------------------------------------
d10a = pd.DataFrame([
    {"hypothese": "H25", "enonce": "l'hybride fait mieux que la régression seule", "partie": "D1",
     "verdict": ligne_h25["verdict"], "raison": ligne_h25["raison"]},
    {"hypothese": "H26", "enonce": "recaler le niveau rapproche le prévu de l'observé", "partie": "D3",
     "verdict": verdict_h26, "raison": raison_h26},
    {"hypothese": "H27", "enonce": "la classe de risque doit servir à segmenter le portefeuille", "partie": "D6",
     "verdict": ligne_h27["verdict"], "raison": ligne_h27["raison"]},
    {"hypothese": "H28.a", "enonce": ligne_a["enonce"], "partie": "D7", "verdict": ligne_a["verdict"],
     "raison": ligne_a["raison"]},
    {"hypothese": "H28.b", "enonce": ligne_b["enonce"], "partie": "D7", "verdict": ligne_b["verdict"],
     "raison": ligne_b["raison"]},
    {"hypothese": "H28", "enonce": "l'écart de taux aide à prévoir le défaut", "partie": "D7",
     "verdict": ligne_h28["verdict"], "raison": f"le meilleur de H28.a et H28.b (porté par {ligne_h28['hypothese']})"},
]).set_index("hypothese")
print("\nD10.a Les verdicts du bloc 4 :")
with pd.option_context("display.width", 250, "display.max_colwidth", 160):
    print(d10a.to_string())

# --- D10.b  Les décisions -------------------------------------------------------------------------------------
d10b = pd.DataFrame([
    {"partie": "D1", "decision": "score de remboursement", "retenu": NOM_FINAL,
     "regle": "l'hybride doit améliorer la prévision ET la calibration de la régression sur le test"},
    {"partie": "D2", "decision": "échelle de notes", "retenu": f"{NB_CLASSES_RISQUE} classes de risque",
     "regle": f"{NB_PARTS_SCORE} parts fusionnées (taux croissant, {nombre(SEUIL_SEGMENT)} prêts remboursés, intervalles distincts)"},
    {"partie": "D3", "decision": "recalage du niveau", "retenu": VERSION_MODELE if RECALAGE_GARDE else NOM_BRUT,
     "regle": "gardé seulement si son effet sur les prêts du test 2016-2020 est attendu"},
    {"partie": "D4", "decision": "marge du remboursement",
     "retenu": f"{fr(MARGE, 4)} (année {ANNEE_MARGE}) : IFRS 9 × {fr(FACTEUR_IFRS9, 4)}, ALM × {fr(FACTEUR_ALM, 4)}",
     "regle": "la plus grande erreur de niveau sur les prêts du test 2016-2020"},
    {"partie": "D6", "decision": "matrice livrable", "retenu": f"{NB_CASES_MAT} cases (classe × ancienneté × régime)",
     "regle": f"fusion des cases sous {nombre(SEUIL_SEGMENT)} prêts remboursés avec la voisine au taux le plus proche"},
    {"partie": "D7", "decision": "modèle de défaut", "retenu": NOM_DEFAUT,
     "regle": "un écart n'entre que si son effet est attendu ET s'il améliore la prévision du test"},
    {"partie": "D8", "decision": "marge de la PD", "retenu": f"{fr(MARGE_PD, 4)} (année {ANNEE_MARGE_PD}) : PD × {fr(FACTEUR_PD, 4)}",
     "regle": "la plus grande erreur de niveau sur les prêts du test 2016-2019 (règle ajoutée après D7)"},
]).set_index("partie")
print("\nD10.b Les décisions :")
with pd.option_context("display.width", 250, "display.max_colwidth", 120):
    print(d10b.to_string())

# --- D10.c  Les chiffres clés -----------------------------------------------------------------------------------
n_rem = {ech: mesures(PREVU_MODELE[MASQUES[ech]], Y[MASQUES[ech]]) for ech in ("test", "hors temps")}
n_def = {ech: mesures(PD_DEFAUT[g], Y_DEF[g]) for ech, g in (("test", GARDE_TEST), ("hors temps", GARDE_HT))}
ligne_pondere = d8c.loc[NOM_PONDERE]
d10c = pd.DataFrame([
    ("remboursement : AUC test", n_rem["test"]["auc"]),
    ("remboursement : AUC hors temps", n_rem["hors temps"]["auc"]),
    ("remboursement : prévu / observé hors temps (sans marge)", n_rem["hors temps"]["prevu_sur_observe"]),
    ("défaut : AUC test", n_def["test"]["auc"]),
    ("défaut : AUC hors temps", n_def["hors temps"]["auc"]),
    ("défaut : prévu / observé hors temps (sans marge)", n_def["hors temps"]["prevu_sur_observe"]),
    ("défaut : prévu / observé hors temps (avec la marge de PD)",
     float(PD_IFRS9[GARDE_HT].astype(np.float64).mean() / Y_DEF[GARDE_HT].mean())),
    ("matrice : part des lignes du hors temps dans des cases stables",
     float(lues.loc[lues["stable"], "part_ht"].sum())),
    ("portefeuille : prêts", float(len(lp))),
    ("portefeuille : solde ($)", SOLDE_TOTAL),
    ("portefeuille : prêts en étape 2", float(ETAPE_2.sum())),
    ("perte comptabilisée ($, scénarios pondérés)", float(ligne_pondere["perte_comptabilisee_avec_remb"])),
    ("perte sur la vie avec remboursement ($)", float(ligne_pondere["perte_vie_avec_remb"])),
    ("perte sur la vie sans remboursement ($)", float(ligne_pondere["perte_vie_sans_remb"])),
    ("perte sur la vie : avec / sans remboursement", float(ligne_pondere["perte_vie_avec_sur_sans"])),
    ("durée de vie attendue avec remboursement (années)", float(ligne_pondere["duree_de_vie_avec_remb"])),
    ("durée de vie attendue sans remboursement (années)", float(ligne_pondere["duree_de_vie_sans_remb"])),
    (f"choc des prix {pct(CHOC_PRIX, 0)} : perte sur la vie × ", float(d9b.loc["choc / D8", "perte_vie_avec_remb"])),
    ("PMMS − 1 point : perte sur la vie × (hybride recalculé)", float(d9d.loc[-1.0, "perte_vie_sur_choc_nul"])),
    ("PMMS + 1 point : perte sur la vie × (hybride recalculé)", float(d9d.loc[1.0, "perte_vie_sur_choc_nul"])),
    ("part des lignes du hors temps à écart < −2,25 (zone presque absente de l'apprentissage)",
     float((ecart[ht] < -2.25).mean())),
], columns=["chiffre", "valeur"]).set_index("chiffre")
print("\nD10.c Les chiffres clés :")
with pd.option_context("display.width", 250, "display.max_colwidth", 100):
    print(d10c.to_string(float_format=lambda x: f"{x:,.4f}".replace(",", " ") if abs(x) < 100
                         else f"{x:,.0f}".replace(",", " ")))
enregistrer_csv(d10a, "D10a_verdicts.csv")
enregistrer_csv(d10b, "D10b_decisions.csv")
enregistrer_csv(d10c.round(6), "D10c_chiffres_cles.csv")

# --- D10.d  L'enregistrement -------------------------------------------------------------------------------------
# sorties/bloc4/modele_final/ :
#   fiche.json            : les décisions, les marges, les verdicts, la liste des fichiers ;
#   corrections.csv       : les corrections de D1, case par case (s'ajoutent à la log-cote de la régression
#                           du bloc 3, enregistrée dans sorties/bloc3/modele_final/regression/) ;
#   classes_de_risque.csv : les bornes du score des classes de D2 ;
#   matrice.csv           : la matrice de D6 (taux de table, taux du modèle sur le hors temps) ;
#   coefficients_defaut.csv : le modèle de défaut de D7 ;
#   previsions.parquet    : ligne par ligne, le remboursement (sans marge, IFRS 9, ALM), la classe de
#                           risque, la case de la matrice, la PD (sans marge, IFRS 9) ;
#   portefeuille.parquet  : prêt par prêt, au portefeuille de D8 : étape, PD, remboursement, LGD, pertes.
DOSSIER_D10 = SORTIES / "modele_final"
DOSSIER_D10.mkdir(parents=True, exist_ok=True)
for ancien in DOSSIER_D10.glob("*"):
    if ancien.is_file():
        ancien.unlink()
enregistrer_csv(pd.DataFrame({"case": [nom_case(c) for c in range(NB_CASES)], "correction": CORRECTION},
                             index=pd.Index(range(NB_CASES), name="numero")).round(8), "modele_final/corrections.csv")
enregistrer_csv(pd.DataFrame({"classe": np.arange(1, NB_CLASSES_RISQUE + 1),
                              "score_jusqu_a": list(BORNES_RISQUE) + [1.0]}).set_index("classe").round(8),
                "modele_final/classes_de_risque.csv")
enregistrer_csv(d6c.round(6), "modele_final/matrice.csv")
enregistrer_csv(d7d_coef.round(8).set_index(["variable", "classe"]), "modele_final/coefficients_defaut.csv")
pd.DataFrame({"pos": pos.astype(np.int32), "mois_ref": mois.astype(np.int32), "echantillon": echantillon.astype(np.int8),
              "remboursement_sans_marge": PREVU_MODELE, "remboursement_ifrs9": PREVU_IFRS9,
              "remboursement_alm": PREVU_ALM, "classe_de_risque": (CLASSE_RISQUE + 1).astype(np.int8),
              "case_matrice": CASE_MAT.astype(np.int16), "pd_sans_marge": PD_DEFAUT, "pd_ifrs9": PD_IFRS9,
              "ligne_covid_retiree": COVID_L}).to_parquet(DOSSIER_D10 / "previsions.parquet", index=False)
pd.DataFrame({"pos": pp.astype(np.int32), "solde": solde_d, "ltv_courant": ltv_courant_d, "lgd": lgd_d,
              "classe_de_risque": (G_P + 1).astype(np.int8), "etape_2": ETAPE_2, "non_classable": NON_CLASSABLE,
              "pd_12_mois": PD12_D, "remboursement_12_mois": REMB_D,
              "perte_12_mois": p12_av, "perte_vie_avec_remb": pvie_av, "perte_vie_sans_remb": pvie_sans,
              "duree_de_vie_avec_remb": duree_av, "duree_de_vie_sans_remb": duree_sans}
             ).to_parquet(DOSSIER_D10 / "portefeuille.parquet", index=False)
FICHE_D10 = {
    "modele": "modèle composite du bloc 4",
    "remboursement": {"score": NOM_FINAL, "recalage": VERSION_MODELE if RECALAGE_GARDE else NOM_BRUT,
                      "base": f"sorties/bloc3/modele_final/regression/ ({NOM_REG})",
                      "cases_corrigees": int(nb_retenues), "marge": MARGE, "annee_marge": ANNEE_MARGE,
                      "facteur_ifrs9": float(FACTEUR_IFRS9), "facteur_alm": float(FACTEUR_ALM)},
    "classes_de_risque": int(NB_CLASSES_RISQUE),
    "matrice": {"cases": int(NB_CASES_MAT), "dimensions": "classe de risque × classe d'ancienneté × régime de taux",
                "seuils_regime": [float(SEUIL_VERROUILLE), float(SEUIL_OCCASION)]},
    "defaut": {"modele": NOM_DEFAUT, "variables": VARIABLES_DEFAUT, "marge_pd": MARGE_PD,
               "annee_marge_pd": ANNEE_MARGE_PD, "facteur_pd": FACTEUR_PD,
               "defauts_covid": "lignes retirées (fenêtre avec un défaut COVID)"},
    "ifrs9": {"date_portefeuille": int(vers_aaaamm(DATE_PORTEFEUILLE)), "prets": int(len(lp)),
              "scenarios": {n: {"choc_pmms": c, "poids": p} for n, (c, p) in POIDS_SCENARIOS.items()},
              "multiple_etape_2": MULTIPLE_ETAPE_2,
              "lgd_par_ltv": {"bornes": [float(b) for b in LGD_PAR_LTV[0][:-1]] + ["inf"], "lgd": list(LGD_PAR_LTV[1])}},
    "verdicts": {h: d10a.loc[h, "verdict"] for h in d10a.index},
    "fichiers": sorted(f.name for f in DOSSIER_D10.glob("*")) + ["fiche.json"],
}
with open(DOSSIER_D10 / "fiche.json", "w", encoding="utf-8") as f:
    json.dump(FICHE_D10, f, ensure_ascii=False, indent=2)
print(f"\nD10.d Modèle composite enregistré dans sorties/bloc4/modele_final/ : {', '.join(FICHE_D10['fichiers'])}")
print("    -> sorties/bloc4/D10a_verdicts.csv, D10b_decisions.csv, D10c_chiffres_cles.csv")

arreter_apres("D10")
print("\nBloc 4 terminé.")
