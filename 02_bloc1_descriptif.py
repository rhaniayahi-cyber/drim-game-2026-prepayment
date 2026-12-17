"""
02_bloc1_descriptif.py — Bloc 1 : analyse descriptive (chapitre 2 du rapport).

On décrit le portefeuille et ses remboursements AVANT tout modèle. Aucune hypothèse n'est testée ici :
on regarde les données, on contrôle leur qualité et on prépare les variables des blocs 2 et 3.

Plan :
  A1. Portefeuille par génération
  A2. Remboursements par génération et par ancienneté
        a) taux de Y par génération (et par classe d'ancienneté)
        b) part cumulée des prêts remboursés selon l'âge (incidence cumulée)
        c) taux de Y mois d'ancienneté par mois d'ancienneté, selon la période (apprentissage,
           mise de côté, hors temps : les mêmes périodes que le bloc 2)
  A3. Taux de Y par profil (FICO, DTI, montant, LTV, type de bien, État), à âge et génération égaux
  A4. Taux du contrat et taux de marché (PMMS)
        a) taux des nouveaux prêts et PMMS, mois par mois
        b) prime à l'origine selon le FICO et le LTV
        c) prime selon les autres caractéristiques, puis « toutes choses égales » (régression avec le
           profil, le canal, le vendeur et l'État ; R² pas à pas ; par sous-période d'origination)
  A5. Variables des hypothèses H9 à H13 : taux de Y et effectifs
  A6. Sorties : par génération (a), par année calendaire avec le CPR (b), remboursements partiels (c),
      poids des défauts de la période COVID (d)
  A7. Préparation des variables : univariée, lien avec Y et distributions selon Y, corrélations, contrôle des classes

Choix de méthode (expliqués en détail dans chaque partie) :
  - taux STANDARDISÉ par génération × classe d'ancienneté : un taux brut par profil mélange le profil
    avec l'âge du prêt et l'année d'octroi ; on compare des prêts comparables ;
  - incidence cumulée (Aalen-Johansen) : les prêts ne sont pas tous suivis aussi longtemps, et un
    défaut empêche un remboursement ; une simple part « remboursés / prêts » serait biaisée ;
  - force du lien (V de Cramér) plutôt que p-valeur : avec des millions de lignes, tout est significatif ;
  - un segment n'est utilisable que s'il compte au moins SEUIL_SEGMENT prêts remboursés (cadre.py).
Tous les seuils viennent de cadre.py : ce sont les mêmes dans tous les blocs.

Population : tous les prêts de la base, sans échantillon (le bloc 1 ne fait que décrire). Seuls les
             prêts en vie à au moins une date d entrent dans les analyses. (POPULATION = "echantillon"
             refait tout sur les 20 % de contrôle.)
Entrées : sorties/prets_complets.parquet, sorties/lignes_completes.parquet,
          sorties/variables_dtt_complet.parquet, sorties/controle_solde_theorique.csv et
          donnees/externes/pmms_mensuel.csv (tous produits par 01_donnees.py)
Sorties : tableaux (CSV) et figures (PNG) dans sorties/bloc1/
"""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import stats

# Chemins, paramètres, seuils, tranches et petites fonctions communs à tous les scripts : cadre.py.
from cadre import (SORTIES, FIN_SUIVI, GRAINE, LTV_MAX, DEBUT_HORS_TEMPS, DEBUT_MISE_DE_COTE,
                   NOMS_PERIODES, LIBELLES_EVENEMENT, DEBUT_COVID, FIN_COVID,
                   SEUIL_MANQUANTS, SEUIL_SEGMENT, PART_MIN_CLASSE, SEUIL_SPEARMAN, SEUIL_CRAMER_PAIRE,
                   TAILLE_TIRAGE_TESTS, TRANCHES_FICO, TRANCHES_LTV, TRANCHES_DTI, CLASSES_ANCIENNETE,
                   vers_numero, vers_aaaamm, mois_origination, code_periode, nombre, enregistrer_csv, lire_pmms,
                   v_de_cramer, force_du_lien, style_figures,
                   ENCRE, ENCRE_2, GRILLE, BLEU, ORANGE, VERT, JAUNE, BLEUS)

style_figures()

# ---------------------------------------------------------------------------
# 0. Paramètres propres au bloc 1, chargement
# ---------------------------------------------------------------------------
BLOC1 = SORTIES / "bloc1"
BLOC1.mkdir(parents=True, exist_ok=True)


def ecrire(tableau, nom):
    """Enregistre un tableau du bloc 1 dans sorties/bloc1/."""
    enregistrer_csv(tableau, BLOC1 / nom)


# Classes d'ancienneté (A2.a, A3, A5) : définies et justifiées dans cadre.py (CLASSES_ANCIENNETE).

# Tracé des moyennes (F3, F4) : on ne trace pas une moyenne calculée sur moins de 30 prêts. En dessous,
# la moyenne d'un mois ou d'une case dépend de quelques prêts et ferait des pics sans signification.
MIN_PRETS_TRACE = 30

# Courbes cumulées (A2.b) : on arrête la courbe quand il reste moins de 500 prêts observés. À 500 prêts,
# un remboursement de plus ou de moins déplace le taux du mois de 0,2 point : au-delà, la fin de
# courbe ne reposerait plus que sur quelques prêts.
PRETS_MIN_A_RISQUE = 500

# Intervalles à 95 % (A2.b et A2.c) : sans eux, on ne sait pas quels écarts entre deux courbes sont réels.
#   - taux de Y à une ancienneté (A2.c) : à une ancienneté donnée, chaque prêt n'a qu'une ligne ; le taux
#     est une proportion de prêts, d'où l'intervalle de Wilson (il reste juste près de 0 et quand il y a
#     peu de prêts, contrairement à « p ± 1,96 × écart-type ») ;
#   - part cumulée (A2.b) : elle enchaîne les taux de tous les âges, il n'y a pas de formule simple. On
#     refait le calcul NB_BOOTSTRAP fois en tirant les prêts au hasard avec remise (bootstrap par prêt :
#     un prêt tiré garde toute son histoire), et on prend les centiles 2,5 % et 97,5 %.
#   Limite : les prêts d'un même mois partagent le même marché ; ces intervalles les traitent comme
#   indépendants et sont donc plutôt trop étroits.
Z_95 = 1.96
NB_BOOTSTRAP = 200


def wilson(succes, n, z=Z_95):
    """Intervalle de Wilson à 95 % d'une proportion succes / n (bornes basse et haute)."""
    succes, n = np.asarray(succes, dtype=float), np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = succes / n
        centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
        demi = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return centre - demi, centre + demi

# --- Quelle population ? ------------------------------------------------------
# "complete"    = tous les prêts de la base (on décrit tout ce qu'on a) ;
# "echantillon" = les 20 % de contrôle tirés par 01_donnees.py, pour vérifier qu'on retrouve la même chose.
POPULATION = "complete"

# --- Lecture : deux fichiers reliés par la position du prêt (« pos ») ----------
# La table prêt × mois compte des dizaines de millions de lignes. Si chaque ligne portait les 22
# variables du prêt, elle prendrait plusieurs Go de mémoire. On lit donc :
#   - prets_tous : une ligne par PRÊT, avec ses variables d'origine (FICO, LTV, taux…) ;
#   - lignes     : une ligne par prêt × mois, avec seulement pos, la date, l'ancienneté et Y.
# Quand on a besoin d'une variable du prêt sur chaque ligne, on la recopie avec sa position (vers_lignes).
prets_tous = pd.read_parquet(SORTIES / "prets_complets.parquet")
assert (prets_tous["pos"].to_numpy() == np.arange(len(prets_tous))).all(), "La ligne i n'est pas le prêt i"
lignes = pd.read_parquet(SORTIES / "lignes_completes.parquet",
                         columns=["pos", "mois_ref", "anciennete", "Y", "sortie_concurrente"])

if POPULATION == "echantillon":
    garder = prets_tous["echantillon"].to_numpy()[lignes["pos"].to_numpy()]
    lignes = lignes[garder].reset_index(drop=True)

pos_lignes = lignes["pos"].to_numpy()
mois_ref = lignes["mois_ref"].to_numpy()
table = pd.DataFrame({
    "pret": pos_lignes,                                               # position du prêt
    "generation": prets_tous["generation"].to_numpy()[pos_lignes],    # année d'origination
    "anciennete": lignes["anciennete"].to_numpy(),                    # âge du prêt à la date d
    "Y": lignes["Y"].to_numpy(),
    "annee_d": (mois_ref // 12).astype("int16"),                      # année calendaire de la date d
    # Période de la date d, avec les bornes du bloc 2 (cadre.py) : 0 apprentissage, 1 mise de côté
    # (2021), 2 hors temps. Le bloc 1 montre les trois pour que le chapitre 2 parle des mêmes périodes
    # que le chapitre 3.
    "periode": code_periode(mois_ref),
    "conc": lignes["sortie_concurrente"].to_numpy(),                  # défaut ou maturité dans les 12 mois
})
PREMIERE_D, DERNIERE_D = int(vers_aaaamm(mois_ref.min())), int(vers_aaaamm(mois_ref.max()))
# Nom de chaque période, avec ses dates (par exemple « apprentissage (201002-202012) »).
_bornes = [vers_numero(PREMIERE_D), vers_numero(DEBUT_MISE_DE_COTE), vers_numero(DEBUT_HORS_TEMPS),
           vers_numero(DERNIERE_D) + 1]
PERIODES = {k: f"{NOMS_PERIODES[k]} ({int(vers_aaaamm(_bornes[k]))}-{int(vers_aaaamm(_bornes[k + 1] - 1))})"
            for k in range(3)}
del lignes, mois_ref                                                  # libère la mémoire

classe_anc = pd.cut(table["anciennete"], bins=CLASSES_ANCIENNETE[0],
                    labels=CLASSES_ANCIENNETE[1]).rename("classe_anc")

# Table au niveau du PRÊT : les prêts présents dans la table (en vie à au moins une date d). Les prêts
# dont le premier paiement est après la dernière date d, ou sortis avant la première, n'y sont pas :
# la dernière génération est donc incomplète.
pos_prets = np.unique(pos_lignes)
prets = prets_tous.iloc[pos_prets].reset_index(drop=True)
POP_TEXTE = ("échantillon de contrôle de 20 %" if POPULATION == "echantillon"
             else f"{nombre(len(prets))} prêts en vie à au moins une date d")
PERIODE_TEXTE = f"dates d de {PREMIERE_D} à {DERNIERE_D}"
print(f"0. Population : {POP_TEXTE} (sur {nombre(len(prets_tous))} prêts dans la base) ; "
      f"{nombre(len(table))} lignes prêt × mois, {PERIODE_TEXTE}")

# --- Devenir de chaque prêt (calculé une fois, utilisé en A2.b, A6.a et A6.b) -----------------
# dtt_evenement et dtt_mois_evenement servent ici à DÉCRIRE ce qui s'est passé : c'est permis, on ne
# prédit rien. Ils restent interdits comme variables explicatives (ils sont connus après la date d).
dtt = pd.read_parquet(SORTIES / "variables_dtt_complet.parquet",
                      columns=["loan_identifier_", "dtt_evenement", "dtt_mois_evenement"])
devenir = prets[["loan_identifier_", "generation", "first_payment_date_"]].merge(
    dtt, on="loan_identifier_", how="left", validate="one_to_one")
del dtt
assert devenir["dtt_evenement"].notna().all(), "Un prêt de la table n'a pas d'événement"
evenement = pd.to_numeric(devenir["dtt_evenement"]).to_numpy().astype(int)  # 0 actif, 1 remboursé, 2-4
premier = vers_numero(devenir["first_payment_date_"]).to_numpy().astype(int)  # premier paiement
sortie = vers_numero(devenir["dtt_mois_evenement"]).to_numpy()                # NaN si encore actif
assert np.isin(evenement, list(LIBELLES_EVENEMENT)).all(), "Code dtt_evenement inattendu"
assert np.isnan(sortie[evenement == 0]).all(), "Un prêt actif a une date de sortie"
assert not np.isnan(sortie[evenement != 0]).any(), "Un prêt sorti n'a pas de date de sortie"
d_fin = int(vers_numero(FIN_SUIVI))
# Dernier mois où le prêt est suivi : sa sortie, ou la fin de suivi s'il est encore actif.
dernier_mois = np.maximum(np.where(evenement == 0, d_fin, np.nan_to_num(sortie)).astype(int), premier)


def vers_lignes(tranches_pret):
    """Recopie sur chaque ligne prêt × mois la tranche de son prêt.
    tranches_pret : une tranche par prêt, dans l'ordre de prets_tous (catégories pandas).
    On ne recopie que le petit code de la tranche (0, 1, 2…), ce qui prend très peu de mémoire."""
    codes = tranches_pret.cat.codes.to_numpy()[table["pret"].to_numpy()]
    return pd.Series(pd.Categorical.from_codes(codes, tranches_pret.cat.categories))


def ajouter_manquant(tranches):
    """Ajoute une tranche « manquant » pour les valeurs inconnues (au lieu de perdre ces prêts)."""
    if tranches.isna().any():
        tranches = tranches.cat.add_categories("manquant").fillna("manquant")
    return tranches


def renommer(serie, correspondance):
    """Remplace les codes du dictionnaire par des libellés lisibles, dans l'ordre donné.
    Les codes absents de la correspondance (manquants) deviennent la tranche « manquant »."""
    libelles_ordonnes = list(dict.fromkeys(correspondance.values()))
    valeurs = serie.astype("object").map(correspondance)
    return ajouter_manquant(pd.Series(pd.Categorical(valeurs, categories=libelles_ordonnes),
                                      index=serie.index))


def couper(colonne, tranches, gauche_incluse):
    """Découpe une variable du prêt avec les tranches communes de cadre.py."""
    bornes, etiquettes = tranches
    return ajouter_manquant(pd.cut(prets_tous[colonne], bins=bornes, labels=etiquettes,
                                   right=not gauche_incluse))


# --- Tranches de toutes les variables, au niveau du PRÊT (une seule définition) -----------------
# On découpe chaque variable une fois, au niveau du prêt : c'est beaucoup plus léger que de découper
# des dizaines de millions de lignes. A3 et A5 recopient ces tranches sur les lignes (vers_lignes),
# A4 les utilise au niveau du prêt.
# Montant : 5 groupes de même nombre de prêts (quintiles des prêts de la table). Il n'y a pas de seuil
# de prix reconnu pour le montant, contrairement au FICO, au LTV et au DTI (cadre.py).
bornes_montant = prets["original_upb_"].quantile([0, 0.2, 0.4, 0.6, 0.8, 1]).to_numpy()
etiquettes_montant = [f"Q{i + 1} ({bornes_montant[i] / 1000:.0f}-{bornes_montant[i + 1] / 1000:.0f} k$)"
                      for i in range(5)]
TRANCHES_PRET = {
    "FICO": couper("classic_fico_", TRANCHES_FICO, gauche_incluse=True),
    "DTI (%)": couper("original_debt_to_income_dti_rati", TRANCHES_DTI, gauche_incluse=True),
    "Montant": ajouter_manquant(pd.cut(prets_tous["original_upb_"], bins=bornes_montant,
                                       labels=etiquettes_montant, include_lowest=True)),
    "LTV (%)": couper("original_loan_to_value_ltv_", TRANCHES_LTV, gauche_incluse=False),
    # Type de bien : SF maison individuelle, PU lotissement, CO copropriété, MH maison préfabriquée,
    # CP coopérative.
    "Type de bien": ajouter_manquant(prets_tous["property_type_"].cat.remove_unused_categories()),
    "État": ajouter_manquant(prets_tous["property_state_"].cat.remove_unused_categories()),
    # H9 : Y = oui, N = non (le code 9 « non disponible » est déjà devenu manquant dans 01).
    "H9 Primo-accédant": renommer(prets_tous["first_time_homebuyer_indicator_"],
                                  {"Y": "Primo-accédant", "N": "Non primo-accédant"}),
    # H10 : jusqu'au 1er trimestre 2018, Freddie Mac code seulement « 1 » ou « 2 = plus d'un » ; ensuite
    # le nombre exact. Pour comparer toutes les générations : {1, 2 et plus}, seule information
    # disponible sur toute la période.
    "H10 Nombre d'emprunteurs": ajouter_manquant(pd.cut(prets_tous["number_of_borrowers_"],
                                                        bins=[0, 1, np.inf],
                                                        labels=["1 emprunteur", "2 emprunteurs et plus"])),
    # H11 : 0 = pas d'assurance ; sinon le pourcentage couvert. Deux lectures : la présence (oui / non),
    # puis le pourcentage couvert, la variable que le bloc 3 teste (04_bloc3_credit.py, H11).
    "H11 Assurance": ajouter_manquant(pd.cut(prets_tous["mortgage_insurance_percentage_mi"],
                                             bins=[-0.5, 0.5, np.inf],
                                             labels=["Sans assurance (0 %)", "Avec assurance (> 0 %)"])),
    # H11 en pourcentage couvert : tranches fixées d'avance par les niveaux de couverture standard des
    # agences, qui montent avec le LTV (environ 12 % pour un LTV de 80 à 85, 25 % de 85 à 90, 30 % de 90 à
    # 95, 35 % au-delà) ; pas par les données.
    "H11 Assurance (% couvert)": ajouter_manquant(pd.cut(prets_tous["mortgage_insurance_percentage_mi"],
                                                         bins=[-0.5, 0.5, 12, 25, 30, np.inf],
                                                         labels=["0 % (sans)", "1-12 %", "13-25 %", "26-30 %",
                                                                 "plus de 30 %"])),
    # H12 : P achat, N refinancement sans retrait d'argent, C avec retrait, R non précisé.
    "H12 Finalité": renommer(prets_tous["loan_purpose_"],
                             {"P": "Achat", "N": "Refi sans retrait", "C": "Refi avec retrait",
                              "R": "Refi non précisé"}),
    # H13 : P résidence principale, S résidence secondaire, I investissement locatif.
    "H13 Occupation": renommer(prets_tous["occupancy_status_"],
                               {"P": "Résidence principale", "S": "Résidence secondaire",
                                "I": "Investissement"}),
}


# ---------------------------------------------------------------------------
# A1. Portefeuille par génération
# ---------------------------------------------------------------------------
# Question : les générations (années d'origination) se ressemblent-elles ? Si leurs profils changent
# beaucoup, une différence de remboursement entre générations peut venir du profil et pas seulement
# des taux : c'est pour cela qu'A3 standardise.
# Niveau : le PRÊT (chaque prêt compte une fois).
STATS_A1 = dict(
    nb_prets=("loan_identifier_", "count"),
    montant_moyen=("original_upb_", "mean"),                # montant moyen à l'origine ($)
    montant_total_M=("original_upb_", "sum"),               # montant total (converti en M$ plus bas)
    taux_moyen=("original_interest_rate_", "mean"),         # taux du contrat moyen (%)
    fico_moyen=("classic_fico_", "mean"),
    ltv_moyen=("original_loan_to_value_ltv_", "mean"),
    dti_moyen=("original_debt_to_income_dti_rati", "mean"), # manquants ignorés
    part_dti_manquant=("dti_manquant", "mean"),
)
t1 = prets.groupby("generation").agg(**STATS_A1)
t1.index = t1.index.astype(str)
t1.loc["Ensemble"] = prets.assign(tout="Ensemble").groupby("tout").agg(**STATS_A1).iloc[0]
t1["montant_total_M"] = t1["montant_total_M"] / 1e6
t1.insert(1, "part_prets", t1["nb_prets"] / t1.loc["Ensemble", "nb_prets"])
t1.index.name = "generation"
t1["nb_prets"] = t1["nb_prets"].astype(int)
t1 = t1.round({"part_prets": 3, "montant_moyen": 0, "montant_total_M": 1, "taux_moyen": 2,
               "fico_moyen": 1, "ltv_moyen": 1, "dti_moyen": 1, "part_dti_manquant": 3})
print("\nA1. Portefeuille par génération (niveau prêt) :")
print(t1.to_string())
ecrire(t1, "T1_portefeuille_generation.csv")


# ---------------------------------------------------------------------------
# A2. Remboursements par génération et par ancienneté
# ---------------------------------------------------------------------------
# --- A2.a  Taux de Y par génération -----------------------------------------
# Niveau : les LIGNES prêt × mois (Y est défini sur une ligne : « remboursé dans les 12 mois qui
# suivent d »). On donne aussi le taux par classe d'ancienneté : une génération récente n'a que des
# lignes jeunes, son taux global n'est donc pas comparable à celui d'une génération ancienne.
t2 = table.groupby("generation").agg(lignes=("Y", "size"), nb_Y=("Y", "sum"), taux_Y=("Y", "mean"))
par_classe = table.groupby(["generation", classe_anc], observed=True)["Y"].mean().unstack()
t2 = t2.join(par_classe.add_prefix("taux_Y_"))
t2.index = t2.index.astype(str)
t2.loc["Ensemble"] = ([len(table), table["Y"].sum(), table["Y"].mean()]
                      + list(table.groupby(classe_anc, observed=True)["Y"].mean()))
t2.index.name = "generation"
t2[["lignes", "nb_Y"]] = t2[["lignes", "nb_Y"]].astype("int64")
t2 = t2.round(4)
print("\nA2.a Taux de Y par génération et par classe d'ancienneté (niveau ligne prêt × mois) :")
print(t2.to_string())
ecrire(t2, "T2_taux_Y_generation.csv")

# --- A2.b  Courbe de remboursement cumulé : incidence cumulée -----------------
# Question : « sur 100 prêts de la génération, combien sont remboursés par anticipation avant l'âge a ? »
# Niveau : le PRÊT.
# Pourquoi pas simplement « remboursés avant a / prêts de la génération » ? Parce que les prêts ne sont
# pas tous suivis aussi longtemps (un prêt actif à la fin du suivi n'a pas fini son histoire) et qu'un
# défaut empêche ensuite tout remboursement. La méthode d'incidence cumulée (Aalen-Johansen, classique
# en actuariat) règle les deux : on avance mois par mois et, à chaque âge a, on ne regarde que les prêts
# ENCORE OBSERVÉS et en vie (« à risque ») :
#   survie(a)       = survie(a-1) × (1 − sorties à l'âge a / prêts à risque à l'âge a)
#   part_cumulée(a) = part_cumulée(a-1) + survie(a-1) × remboursements à l'âge a / prêts à risque
# - prêt encore actif à la fin du suivi : compté tant qu'on l'observe, puis il quitte le calcul sans
#   être compté ni remboursé ni non remboursé (« censuré ») ;
# - défaut ou maturité = SORTIE CONCURRENTE : le prêt ne pourra plus rembourser ; il fait baisser la survie ;
# - sortie technique = CENSURE (dictionnaire : sortie sans lien avec le comportement de l'emprunteur) :
#   comme un prêt actif, il quitte le calcul sans faire baisser la survie (même règle que dans 01).
# Sans prêt censuré, la méthode redonne exactement « remboursés avant a / prêts de la génération ».
age_max_observe = d_fin - premier + 1                        # ancienneté 1 au mois du premier paiement
age_fin = np.where(evenement != 0, sortie - premier + 1, age_max_observe)
age_fin = np.clip(np.minimum(age_fin, age_max_observe), 1, None).astype(int)
rembourse = evenement == 1
sorti = np.isin(evenement, [1, 2, 4])                        # remboursement, défaut, maturité

age_limite = int(age_fin.max())
ages = np.arange(1, age_limite + 1)
courbes = {}
for generation in np.unique(devenir["generation"]):
    g = devenir["generation"].to_numpy() == generation
    fin = age_fin[g]
    n_fin = np.bincount(fin, minlength=age_limite + 2)
    n_remb = np.bincount(fin[rembourse[g]], minlength=age_limite + 2)[ages]
    n_sortis = np.bincount(fin[sorti[g]], minlength=age_limite + 2)[ages]
    a_risque = n_fin[::-1].cumsum()[::-1][ages]              # prêts dont age_fin >= a
    with np.errstate(divide="ignore", invalid="ignore"):
        taux_remb = np.where(a_risque > 0, n_remb / a_risque, 0.0)
        taux_sortie = np.where(a_risque > 0, n_sortis / a_risque, 0.0)
    survie_avant = np.concatenate([[1.0], np.cumprod(1 - taux_sortie)[:-1]])
    cumul = np.cumsum(survie_avant * taux_remb)
    courbes[int(generation)] = np.where(a_risque >= PRETS_MIN_A_RISQUE, cumul, np.nan)
courbes = pd.DataFrame(courbes, index=pd.Index(ages, name="anciennete"))
courbes = courbes.where(courbes.notna().cumprod().astype(bool))   # courbe d'un seul tenant
ecrire(courbes.round(4), "T3_courbes_cumulees_generation.csv")

reperes = courbes.reindex([12, 36, 60, 120]).T.round(3)
reperes.columns = ["a_12_mois", "a_36_mois", "a_60_mois", "a_120_mois"]
reperes["dernier_age"] = courbes.apply(lambda s: s.last_valid_index())
reperes["part_au_dernier_age"] = courbes.apply(
    lambda s: s[s.last_valid_index()] if s.notna().any() else np.nan).round(3)
reperes["prets"] = devenir.groupby("generation").size()
print(f"\nA2.b Part cumulée remboursée par anticipation selon l'ancienneté (incidence cumulée, niveau "
      f"prêt ; courbe tracée tant qu'il reste {PRETS_MIN_A_RISQUE} prêts observés) :")
print(reperes.to_string())
ecrire(reperes, "T3b_reperes_courbes.csv")

# --- A2.b (suite)  Par durée du prêt : 15 ans contre 30 ans, avec intervalle à 95 % ------------------
# Un prêt à 15 ans et un prêt à 30 ans ne remboursent pas forcément au même rythme : mensualité plus
# forte, capital amorti plus vite, emprunteurs différents. Le benchmark du bloc 2 suit l'ancienneté seule
# et mélange les deux durées : on regarde si leurs courbes se séparent vraiment.
# Durée = duree_pmms (01) : 15 ans si la durée est de 180 mois ou moins, 30 ans sinon. Toutes les
# générations ensemble (une génération a trop peu de prêts à 15 ans pour une courbe propre).
duree_pret = prets["duree_pmms"].to_numpy()                       # même ordre que devenir et age_fin


def incidence_cumulee(fin, rembourse_g, sorti_g, poids):
    """Incidence cumulée (même calcul qu'au-dessus) pour un groupe de prêts, avec un poids par prêt
    (1 partout pour le calcul direct ; nombre de tirages du prêt pour le bootstrap)."""
    n_fin = np.bincount(fin, weights=poids, minlength=age_limite + 2)
    n_remb = np.bincount(fin[rembourse_g], weights=poids[rembourse_g], minlength=age_limite + 2)[ages]
    n_sortis = np.bincount(fin[sorti_g], weights=poids[sorti_g], minlength=age_limite + 2)[ages]
    a_risque = n_fin[::-1].cumsum()[::-1][ages]
    with np.errstate(divide="ignore", invalid="ignore"):
        taux_remb = np.where(a_risque > 0, n_remb / a_risque, 0.0)
        taux_sortie = np.where(a_risque > 0, n_sortis / a_risque, 0.0)
    survie_avant = np.concatenate([[1.0], np.cumprod(1 - taux_sortie)[:-1]])
    return np.cumsum(survie_avant * taux_remb), a_risque


tirage_bootstrap = np.random.default_rng(GRAINE)
courbes_duree = {}
for duree in (15, 30):
    g = duree_pret == duree
    fin, remb_g, sorti_g = age_fin[g], rembourse[g], sorti[g]
    cumul, a_risque = incidence_cumulee(fin, remb_g, sorti_g, np.ones(g.sum()))
    # Bootstrap par prêt : tirer n prêts avec remise revient à donner à chaque prêt un poids de Poisson
    # de moyenne 1 (nombre de fois où il est tiré) ; c'est plus rapide et donne le même intervalle.
    tirages = np.vstack([incidence_cumulee(fin, remb_g, sorti_g, tirage_bootstrap.poisson(1.0, g.sum()))[0]
                         for _ in range(NB_BOOTSTRAP)])
    garder_age = a_risque >= PRETS_MIN_A_RISQUE
    garder_age = np.cumprod(garder_age).astype(bool)               # courbe d'un seul tenant
    courbes_duree[(f"{duree} ans", "part_cumulee")] = np.where(garder_age, cumul, np.nan)
    courbes_duree[(f"{duree} ans", "ic95_bas")] = np.where(garder_age, np.percentile(tirages, 2.5, axis=0), np.nan)
    courbes_duree[(f"{duree} ans", "ic95_haut")] = np.where(garder_age, np.percentile(tirages, 97.5, axis=0), np.nan)
    courbes_duree[(f"{duree} ans", "prets_a_risque")] = a_risque
courbes_duree = pd.DataFrame(courbes_duree, index=pd.Index(ages, name="anciennete"))
ecrire(courbes_duree.round(4), "T3c_courbes_cumulees_duree.csv")
reperes_duree = courbes_duree.reindex([12, 36, 60, 120]).drop(columns="prets_a_risque", level=1).round(3)
print(f"\nA2.b Par durée du prêt (toutes générations ; intervalle à 95 % par bootstrap sur les prêts, "
      f"{NB_BOOTSTRAP} tirages) :")
print(f"     prêts : {nombre(int((duree_pret == 15).sum()))} à 15 ans, {nombre(int((duree_pret == 30).sum()))} à 30 ans")
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print(reperes_duree.to_string())
ecrire(reperes_duree, "T3d_reperes_courbes_duree.csv")

# Figure F1 : taux de Y par génération (gauche), courbes cumulées (droite).
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.5]})
gen = t2.drop(index="Ensemble")
ax1.bar(gen.index, gen["taux_Y"] * 100, color=BLEU, width=0.7)
ax1.axhline(t2.loc["Ensemble", "taux_Y"] * 100, color=ENCRE_2, lw=1, ls="--")
ax1.text(len(gen) - 0.5, t2.loc["Ensemble", "taux_Y"] * 100, " ensemble", color=ENCRE_2,
         va="bottom", ha="right", fontsize=8.5)
ax1.set_title("Taux de Y par génération", loc="left", fontsize=11, color=ENCRE)
ax1.set_ylabel("Taux de Y (%)")
ax1.tick_params(axis="x", rotation=90)
ax1.grid(axis="x", visible=False)
# Les générations sont ordonnées dans le temps : une seule teinte, du clair (ancienne) au foncé (récente).
degrade = LinearSegmentedColormap.from_list("bleus", [BLEUS[0], BLEUS[-1]])
generations = list(courbes.columns)
for i, generation in enumerate(generations):
    y = courbes[generation] * 100
    if y.notna().sum() == 0:
        continue
    ax2.plot(courbes.index, y, color=degrade(i / max(len(generations) - 1, 1)), lw=2, label=str(generation))
    fin = y.last_valid_index()
    ax2.annotate(str(generation), (fin, y[fin]), xytext=(3, 0), textcoords="offset points",
                 fontsize=7.5, color=ENCRE_2, va="center")
ax2.set_title("Part cumulée des prêts remboursés par anticipation", loc="left", fontsize=11, color=ENCRE)
ax2.set_xlabel("Ancienneté (mois)")
ax2.set_ylabel("Part cumulée (%)")
ax2.set_ylim(0, 100)
ax2.set_xlim(0, courbes.apply(lambda s: s.last_valid_index()).max() + 12)
ax2.legend(title="Génération", ncol=2, fontsize=7.5, title_fontsize=8, loc="upper left", frameon=False)
fig.text(0.01, -0.02, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE}. Incidence cumulée : à "
         "chaque âge, part qui rembourse parmi les prêts encore observés ; courbe tracée tant qu'il "
         f"reste au moins {PRETS_MIN_A_RISQUE} prêts observés.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F1_remboursements_generation.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Figure F1c : part cumulée remboursée, 15 ans contre 30 ans, avec la bande à 95 %.
fig, ax = plt.subplots(figsize=(10, 5))
for duree, couleur in [(15, VERT), (30, BLEU)]:
    c = courbes_duree[f"{duree} ans"]
    ax.plot(c.index, c["part_cumulee"] * 100, color=couleur, lw=2, label=f"{duree} ans")
    ax.fill_between(c.index, c["ic95_bas"] * 100, c["ic95_haut"] * 100, color=couleur, alpha=0.2, lw=0)
ax.set_title("Part cumulée des prêts remboursés par anticipation, selon la durée du prêt", loc="left",
             fontsize=11, color=ENCRE)
ax.set_xlabel("Ancienneté (mois)")
ax.set_ylabel("Part cumulée (%)")
ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=9, title="Durée", title_fontsize=9, loc="upper left")
fig.text(0.01, -0.02, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE}, toutes générations. Bande : "
         f"intervalle à 95 % (bootstrap par prêt, {NB_BOOTSTRAP} tirages).\n15 ans = durée de 180 mois ou "
         f"moins. Courbe tracée tant qu'il reste au moins {PRETS_MIN_A_RISQUE} prêts observés.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F1c_remboursements_duree.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- A2.c  Taux de Y mois d'ancienneté par mois d'ancienneté, selon la période --------------
# Question : la forme « taux de Y selon l'âge du prêt » est-elle la même dans les trois périodes ?
# C'est la forme que suit le benchmark du bloc 2 (taux historique par ancienneté, H1) : s'il change
# entre l'apprentissage et le hors temps, le benchmark se trompera.
# Niveau : les LIGNES. À une ancienneté donnée, chaque prêt n'a qu'une ligne : nb_Y est donc aussi un
# nombre de prêts remboursés. On ne garde un taux que s'il repose sur au moins SEUIL_SEGMENT prêts
# remboursés (même règle que pour un segment, cadre.py).
# Attention à la lecture des grandes anciennetés : à 120 mois, on n'observe que les vieilles générations,
# à quelques dates seulement. Le taux à un âge élevé dit surtout ce qui se passait ces années-là. On
# résume donc à des âges que toutes les périodes ont en commun (12, 36, 60 mois), pas par un maximum.
t2c = table.groupby(["anciennete", "periode"]).agg(lignes=("Y", "size"), nb_Y=("Y", "sum"),
                                                  taux_Y=("Y", "mean")).unstack("periode")
t2c.columns = [f"{stat} ({PERIODES[periode]})" for stat, periode in t2c.columns]
ensemble_anc = table.groupby("anciennete")["Y"].agg(["size", "sum", "mean"])
t2c["lignes (toutes dates)"], t2c["nb_Y (toutes dates)"], t2c["taux_Y (toutes dates)"] = \
    ensemble_anc["size"], ensemble_anc["sum"], ensemble_anc["mean"]
NOMS_A2C = [PERIODES[k] for k in range(3)] + ["toutes dates"]
for nom in NOMS_A2C:
    if f"nb_Y ({nom})" in t2c:
        trop_peu = t2c[f"nb_Y ({nom})"].fillna(0) < SEUIL_SEGMENT
        t2c[f"taux_Y ({nom})"] = t2c[f"taux_Y ({nom})"].mask(trop_peu)
        bas, haut = wilson(t2c[f"nb_Y ({nom})"], t2c[f"lignes ({nom})"])
        t2c[f"ic95_bas ({nom})"] = pd.Series(bas, index=t2c.index).mask(trop_peu)
        t2c[f"ic95_haut ({nom})"] = pd.Series(haut, index=t2c.index).mask(trop_peu)
t2c = t2c.round(4)
ecrire(t2c, "T2c_taux_Y_anciennete_periode.csv")
AGES_REPERES = [12, 36, 60]
print(f"\nA2.c Taux de Y à {', '.join(map(str, AGES_REPERES))} mois d'ancienneté, selon la période "
      f"(niveau ligne ; taux gardé s'il repose sur au moins {nombre(SEUIL_SEGMENT)} prêts remboursés) :")
for nom in NOMS_A2C:
    if f"taux_Y ({nom})" in t2c:
        s_ = t2c[f"taux_Y ({nom})"]
        print(f"     {nom:<36} : " + " / ".join(
            f"{s_.get(a):.1%}" if pd.notna(s_.get(a)) else "—" for a in AGES_REPERES))

# Figure F1b : une courbe par période, plus l'ensemble en pointillé.
fig, ax = plt.subplots(figsize=(10, 5))
for nom, couleur, style in [(PERIODES[0], BLEU, "-"), (PERIODES[1], JAUNE, "-"), (PERIODES[2], ORANGE, "-"),
                            ("toutes dates", ENCRE_2, "--")]:
    if f"taux_Y ({nom})" in t2c:
        ax.plot(t2c.index, t2c[f"taux_Y ({nom})"] * 100, style, color=couleur, lw=2, label=nom)
        ax.fill_between(t2c.index, t2c[f"ic95_bas ({nom})"] * 100, t2c[f"ic95_haut ({nom})"] * 100,
                        color=couleur, alpha=0.2, lw=0)
for borne in CLASSES_ANCIENNETE[0][1:-1]:
    ax.axvline(borne, color=GRILLE, lw=1.5)                          # bornes des classes d'ancienneté
ax.set_title("Taux de Y selon l'ancienneté du prêt, par période", loc="left", fontsize=11, color=ENCRE)
ax.set_xlabel("Ancienneté à la date d (mois)")
ax.set_ylabel("Taux de Y (%)")
ax.set_ylim(bottom=0)
ax.legend(frameon=False, fontsize=9)
fig.text(0.01, -0.02, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE}, {PERIODE_TEXTE}. Point tracé "
         f"s'il repose sur au moins {nombre(SEUIL_SEGMENT)} prêts remboursés. Bande : intervalle de Wilson à 95 %. "
         "Traits verticaux : bornes des classes d'ancienneté. Aux grandes anciennetés, seules les vieilles "
         "générations sont observées.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F1b_taux_Y_anciennete.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- A2.c (suite)  Par durée du prêt -------------------------------------------------------------
# Même question qu'au-dessus, séparément pour les prêts à 15 ans et à 30 ans : la forme du taux selon
# l'âge, que suit le benchmark du bloc 2, est-elle la même pour les deux durées, dans chaque période ?
duree_ligne = prets_tous["duree_pmms"].to_numpy()[table["pret"].to_numpy()]
t2d = pd.DataFrame({"anciennete": table["anciennete"].to_numpy(), "periode": table["periode"].to_numpy(),
                    "duree": duree_ligne, "Y": table["Y"].to_numpy()})
t2d = t2d.groupby(["duree", "periode", "anciennete"]).agg(lignes=("Y", "size"), nb_Y=("Y", "sum"))
t2d["taux_Y"] = t2d["nb_Y"] / t2d["lignes"]
t2d["ic95_bas"], t2d["ic95_haut"] = wilson(t2d["nb_Y"], t2d["lignes"])
t2d.loc[t2d["nb_Y"] < SEUIL_SEGMENT, ["taux_Y", "ic95_bas", "ic95_haut"]] = np.nan
t2d = t2d.rename(index={k: PERIODES[k] for k in range(3)}, level="periode").round(4)
ecrire(t2d, "T2d_taux_Y_anciennete_duree.csv")
print(f"\nA2.c Par durée : taux de Y à {', '.join(map(str, AGES_REPERES))} mois [intervalle de Wilson à 95 %] "
      f"(taux gardé s'il repose sur au moins {nombre(SEUIL_SEGMENT)} prêts remboursés) :")
cles_t2d = set(t2d.index.droplevel("anciennete"))
for duree in (15, 30):
    for k in range(3):
        cle = (duree, PERIODES[k])
        if cle not in cles_t2d:
            continue
        s_ = t2d.xs(cle, level=["duree", "periode"])
        morceaux = []
        for a in AGES_REPERES:
            if a in s_.index and pd.notna(s_.loc[a, "taux_Y"]):
                morceaux.append(f"{s_.loc[a, 'taux_Y']:.1%} [{s_.loc[a, 'ic95_bas']:.1%} ; {s_.loc[a, 'ic95_haut']:.1%}]")
            else:
                morceaux.append("—")
        print(f"     {duree} ans, {PERIODES[k]:<32} : " + " / ".join(morceaux))

# Figure F1d : deux panneaux (15 ans, 30 ans), une courbe par période, avec la bande de Wilson.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, duree in zip(axes, (15, 30)):
    for k, couleur in [(0, BLEU), (1, JAUNE), (2, ORANGE)]:
        cle = (duree, PERIODES[k])
        if cle not in cles_t2d:
            continue
        s_ = t2d.xs(cle, level=["duree", "periode"])
        ax.plot(s_.index, s_["taux_Y"] * 100, color=couleur, lw=2, label=PERIODES[k])
        ax.fill_between(s_.index, s_["ic95_bas"] * 100, s_["ic95_haut"] * 100, color=couleur, alpha=0.2, lw=0)
    for borne in CLASSES_ANCIENNETE[0][1:-1]:
        ax.axvline(borne, color=GRILLE, lw=1.5)
    ax.set_title(f"Prêts à {duree} ans", loc="left", fontsize=11, color=ENCRE)
    ax.set_xlabel("Ancienneté à la date d (mois)")
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("Taux de Y (%)")
axes[0].legend(frameon=False, fontsize=9)
fig.text(0.01, -0.03, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE}. Point tracé s'il repose sur au "
         f"moins {nombre(SEUIL_SEGMENT)} prêts remboursés. Bande : intervalle de Wilson à 95 %. 15 ans = durée "
         "de 180 mois ou moins.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F1d_taux_Y_anciennete_duree.png", dpi=150, bbox_inches="tight")
plt.close(fig)
del t2d, duree_ligne
print("    -> sorties/bloc1/T1, T2, T2c, T2d, T3, T3b, T3c, T3d ; F1_remboursements_generation.png, "
      "F1b_taux_Y_anciennete.png, F1c_remboursements_duree.png, F1d_taux_Y_anciennete_duree.png")


# ---------------------------------------------------------------------------
# A3. Remboursements par profil, à ancienneté et génération comparables
# ---------------------------------------------------------------------------
# Question : les profils (FICO, DTI, montant, LTV, type de bien, État) remboursent-ils différemment ?
# Niveau : les LIGNES prêt × mois.
# Problème : un taux brut par tranche mélange le profil avec l'âge du prêt et sa génération. Exemple :
# si les gros montants sont surtout des prêts récents (taux élevés, peu de remboursements), leur taux
# brut sera bas à cause de la génération, pas du montant. Pour chaque tranche, on calcule donc :
#   1) le taux de Y brut ;
#   2) le taux par classe d'ancienneté (même âge) ;
#   3) le taux STANDARDISÉ : le taux qu'aurait la tranche si ses lignes avaient la même répartition
#      par génération × classe d'ancienneté que tout le portefeuille (même âge ET même génération).
# On a préféré la standardisation à une régression ici : elle reste un taux, lisible directement par
# la banque, et elle ne suppose aucune forme pour l'effet de l'âge ou de la génération.
poids_ref = (table.groupby([table["generation"], classe_anc], observed=True).size()
             / len(table)).rename("poids").reset_index()


def decrire_par_tranche(nom, tranches):
    """Pour chaque tranche d'une variable : effectifs, taux de Y brut, taux par classe d'ancienneté,
    taux standardisé, et si la tranche est assez grande pour devenir un segment."""
    d = pd.DataFrame({"tranche": tranches, "generation": table["generation"],
                      "classe_anc": classe_anc, "Y": table["Y"], "pret": table["pret"]})
    res = d.groupby("tranche", observed=True).agg(lignes=("Y", "size"), prets=("pret", "nunique"),
                                                  taux_brut=("Y", "mean"))
    # Prêts remboursés par anticipation (un prêt compte une fois, même avec plusieurs lignes Y = 1) :
    # c'est l'effectif qui fixe la précision du taux de la tranche.
    res["prets_rembourses"] = (d[d["Y"] == 1].groupby("tranche", observed=True)["pret"].nunique()
                               .reindex(res.index).fillna(0).astype(int))
    res["segment_utilisable"] = res["prets_rembourses"] >= SEUIL_SEGMENT
    par_anc = d.groupby(["tranche", "classe_anc"], observed=True)["Y"].mean().unstack()
    res = res.join(par_anc.add_prefix("taux_"))
    # Standardisation : taux de la tranche dans chaque case génération × classe d'ancienneté, moyenné
    # avec les poids du portefeuille. Une case où la tranche n'a aucune ligne est laissée de côté et
    # on divise par la somme des poids présents (part_poids_couverte la montre : 1 = toutes les cases).
    cases = d.groupby(["tranche", "generation", "classe_anc"], observed=True)["Y"].mean()
    cases = cases.rename("taux").reset_index().merge(poids_ref, on=["generation", "classe_anc"])
    cases["taux_x_poids"] = cases["taux"] * cases["poids"]
    somme = cases.groupby("tranche", observed=True)[["taux_x_poids", "poids"]].sum()
    res["taux_standardise"] = somme["taux_x_poids"] / somme["poids"]
    res["part_poids_couverte"] = somme["poids"]
    res.insert(0, "variable", nom)
    return res


def arrondir(t):
    """Arrondis communs des tableaux de taux par tranche."""
    t = t.copy()
    colonnes_taux = [c for c in t.columns if c.startswith("taux")]
    t[colonnes_taux] = t[colonnes_taux].round(4)
    t["part_poids_couverte"] = t["part_poids_couverte"].round(3)
    return t


VARIABLES_A3 = ["FICO", "DTI (%)", "Montant", "LTV (%)", "Type de bien"]
t4 = arrondir(pd.concat([decrire_par_tranche(nom, vers_lignes(TRANCHES_PRET[nom])) for nom in VARIABLES_A3]))
print("\nA3. Taux de Y par profil (niveau ligne prêt × mois) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(t4.to_string())
ecrire(t4, "T4_taux_Y_profil.csv")
print(f"     DTI manquant : {prets['dti_manquant'].mean():.1%} des prêts de la table (tranche « manquant »)")

# Figure F2 : une petite figure par variable ; une ligne par classe d'ancienneté (même âge) et le taux
# standardisé en pointillé noir (même âge et même génération).
COULEURS_ANC = dict(zip([f"taux_{c}" for c in CLASSES_ANCIENNETE[1]], [BLEU, ORANGE, VERT]))
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for ax, nom in zip(axes.flat, VARIABLES_A3):
    sous = t4[t4["variable"] == nom]
    x = np.arange(len(sous))
    style = "-o" if nom != "Type de bien" else "o"     # pas de ligne entre catégories non ordonnées
    for col, couleur in COULEURS_ANC.items():
        ax.plot(x, sous[col] * 100, style, color=couleur, lw=2, ms=6,
                label=col.replace("taux_", "Ancienneté "))
    ax.plot(x, sous["taux_standardise"] * 100, "--D", color=ENCRE, lw=1.5, ms=5,
            label="Standardisé (âge et génération)")
    ax.set_xticks(x)
    ax.set_xticklabels(sous.index.astype(str), rotation=30, ha="right", fontsize=8.5)
    ax.set_title(nom, loc="left", fontsize=11, color=ENCRE)
    ax.set_ylabel("Taux de Y (%)")
    ax.set_ylim(bottom=0)
axes.flat[-1].axis("off")
poignees, libelles = axes.flat[0].get_legend_handles_labels()
axes.flat[-1].legend(poignees, libelles, loc="center", frameon=False, fontsize=10)
fig.suptitle("Taux de Y par profil, à ancienneté et génération comparables", x=0.01, ha="left",
             fontsize=12, color=ENCRE)
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE}, {PERIODE_TEXTE}.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F2_taux_Y_profil.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- A3.b  L'État du bien ---------------------------------------------------
# Les règles du refinancement (frais, délais, droit local) et le marché immobilier changent d'un État
# à l'autre. Avec des dizaines d'États, beaucoup sont trop petits pour faire un segment à eux seuls :
# le tableau dit lesquels passent le seuil, et le bloc 3 les regroupera (par région ou par niveau de
# taux) plutôt que de garder un État par classe.
t4b = arrondir(decrire_par_tranche("État", vers_lignes(TRANCHES_PRET["État"])))
t4b = t4b.sort_values("taux_standardise", ascending=False)
t4b.insert(3, "part_prets", (t4b["prets"] / t4b["prets"].sum()).round(4))
ecrire(t4b, "T4b_taux_Y_etat.csv")
utilisables = t4b[t4b["segment_utilisable"]]
print(f"\nA3.b État : {len(t4b)} modalités ; {len(utilisables)} ont au moins {nombre(SEUIL_SEGMENT)} prêts "
      f"remboursés ; taux standardisé de {utilisables['taux_standardise'].min():.1%} à "
      f"{utilisables['taux_standardise'].max():.1%} parmi elles")
print(t4b[["prets", "part_prets", "prets_rembourses", "taux_brut", "taux_standardise",
           "segment_utilisable"]].head(5).to_string())
print("     ...")
print(t4b[["prets", "part_prets", "prets_rembourses", "taux_brut", "taux_standardise",
           "segment_utilisable"]].tail(5).to_string())

# Figure F2b : taux standardisé par État, du plus haut au plus bas ; gris = trop petit pour un segment.
fig, ax = plt.subplots(figsize=(8, 12))
y = np.arange(len(t4b))[::-1]
ax.barh(y, t4b["taux_standardise"] * 100, height=0.7,
        color=np.where(t4b["segment_utilisable"], BLEU, GRILLE))
ax.axvline(table["Y"].mean() * 100, color=ENCRE_2, lw=1, ls="--")
ax.set_yticks(y)
ax.set_yticklabels(t4b.index.astype(str), fontsize=7.5)
ax.set_xlabel("Taux de Y standardisé (%)")
ax.set_title("Taux de Y standardisé par État", loc="left", fontsize=11, color=ENCRE)
ax.grid(axis="y", visible=False)
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE}. Bleu : au moins "
         f"{nombre(SEUIL_SEGMENT)} prêts remboursés ; gris : en dessous. Pointillé : taux de Y de l'ensemble.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F2b_taux_Y_etat.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc1/T4_taux_Y_profil.csv, T4b_taux_Y_etat.csv, F2_taux_Y_profil.png, F2b_taux_Y_etat.png")


# ---------------------------------------------------------------------------
# A4. Taux du contrat et taux de marché (PMMS)
# ---------------------------------------------------------------------------
# Trois questions :
#   a) Le taux des nouveaux prêts suit-il le taux de marché dans le temps ?
#   b) À date égale, le taux du contrat est-il plus élevé pour les profils risqués (FICO, LTV) ?
#   c) Et pour les autres caractéristiques, une fois les autres tenues égales ?
# Pourquoi c'est utile : l'écart de refinancement du bloc 2 part du taux du contrat. Si ce taux contient
# une prime de risque, deux emprunteurs au même écart n'ont pas le même intérêt à refinancer (un profil
# risqué se verra proposer, lui aussi, un nouveau taux plus élevé que le PMMS).
# Niveau : le PRÊT, à son ORIGINATION.
# PMMS 15 ans pour les prêts de 180 mois ou moins, 30 ans sinon (duree_pmms, 01) : un prêt court a un
# taux plus bas, l'emprunteur le compare donc au taux des prêts de même durée.
pmms = lire_pmms()
a4 = prets[["loan_identifier_", "generation", "first_payment_date_", "original_interest_rate_",
            "duree_pmms"]].copy()
a4["mois_origination"] = vers_aaaamm(mois_origination(a4["first_payment_date_"])).astype(int)
# .map plutôt qu'une fusion : chaque prêt garde sa place (les tranches ci-dessous sont copiées dans l'ordre).
for duree in ("pmms15", "pmms30"):
    a4[duree] = a4["mois_origination"].map(pmms[duree])
a4["pmms_origine"] = np.where(a4["duree_pmms"] == 15, a4["pmms15"], a4["pmms30"])
# Écart à l'origine = taux du contrat − PMMS du même mois. Ce n'est PAS l'écart du bloc 2 (taux du
# contrat − PMMS à la date d, qui mesure l'intérêt de refinancer) : ici on mesure la « prime » payée à
# l'octroi par rapport au marché.
a4["ecart_origine"] = a4["original_interest_rate_"] - a4["pmms_origine"]
for nom, tranches in TRANCHES_PRET.items():
    a4[nom] = tranches.iloc[pos_prets].array          # tranches au niveau du prêt, dans l'ordre de prets
n_sans = int(a4["pmms_origine"].isna().sum())
print(f"\nA4. Prêts sans PMMS à leur mois d'origination : {nombre(n_sans)} (01 vérifie la couverture)")
assert n_sans == 0, "Des prêts n'ont pas de PMMS : relancer 01_donnees.py avec un PMMS à jour"

# --- A4.a  Taux des nouveaux prêts et PMMS, mois par mois -------------------
STATS_A4 = dict(nb_prets=("loan_identifier_", "count"), taux_contrat=("original_interest_rate_", "mean"),
                pmms=("pmms_origine", "mean"), ecart=("ecart_origine", "mean"))
t5 = a4.groupby(["mois_origination", "duree_pmms"]).agg(**STATS_A4).round(3).reset_index()
ecrire(t5.set_index("mois_origination"), "T5_taux_contrat_pmms_mensuel.csv")
t5_gen = a4.groupby(["generation", "duree_pmms"]).agg(**STATS_A4).round(2).unstack("duree_pmms")
t5_gen.columns = [f"{stat}_{duree}ans" for stat, duree in t5_gen.columns]
print("A4.a Taux du contrat et PMMS à l'origination, par génération (niveau prêt) :")
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print(t5_gen.to_string())
ecrire(t5_gen, "T5b_taux_contrat_pmms_generation.csv")

# Figure F3 : trois panneaux sur le même axe du temps, chacun avec sa propre échelle.
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.8]})
for ax, duree in zip(axes[:2], [30, 15]):
    s = t5[(t5["duree_pmms"] == duree) & (t5["nb_prets"] >= MIN_PRETS_TRACE)]
    x = pd.to_datetime(s["mois_origination"].astype(str), format="%Y%m")
    ax.plot(x, s["taux_contrat"], color=BLEU, lw=2, label="Taux moyen des nouveaux prêts")
    ax.plot(x, s["pmms"], color=ORANGE, lw=2, label=f"PMMS {duree} ans (moyenne du mois)")
    ax.set_title(f"Prêts à {duree} ans" + (" (durée > 180 mois)" if duree == 30 else " (durée ≤ 180 mois)"),
                 loc="left", fontsize=11, color=ENCRE)
    ax.set_ylabel("Taux (%)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
for duree, couleur in [(30, BLEU), (15, VERT)]:
    s = t5[(t5["duree_pmms"] == duree) & (t5["nb_prets"] >= MIN_PRETS_TRACE)]
    x = pd.to_datetime(s["mois_origination"].astype(str), format="%Y%m")
    axes[2].plot(x, s["ecart"], color=couleur, lw=2, label=f"{duree} ans")
axes[2].axhline(0, color=ENCRE_2, lw=1)
axes[2].set_title("Écart moyen à l'origine : taux du contrat − PMMS", loc="left", fontsize=11, color=ENCRE)
axes[2].set_ylabel("Points de %")
axes[2].legend(frameon=False, fontsize=9, loc="upper left")
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte, {POP_TEXTE} ; PMMS hebdomadaire en moyenne "
         f"mensuelle). Mois d'origination = premier paiement − 2 mois. Mois d'au moins {MIN_PRETS_TRACE} prêts.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F3_taux_contrat_pmms.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- A4.b  Prime à l'origine selon le FICO et le LTV -------------------------
# Les taux changent beaucoup dans le temps : comparer directement le taux du contrat par tranche
# mélangerait le risque et la date d'octroi. L'écart à l'origine neutralise la date.
# Les prêts sans FICO ou sans LTV (très peu nombreux) sont laissés de côté dans ce croisement.
def sans_manquant(tranches):
    return tranches.cat.remove_categories("manquant") if "manquant" in tranches.cat.categories else tranches


a4["fico_tr"], a4["ltv_tr"] = sans_manquant(a4["FICO"]), sans_manquant(a4["LTV (%)"])
t6_ecart = a4.pivot_table(index="fico_tr", columns="ltv_tr", values="ecart_origine", aggfunc="mean",
                          observed=False).round(3)
t6_n = a4.pivot_table(index="fico_tr", columns="ltv_tr", values="ecart_origine", aggfunc="count",
                      observed=False)
for t in (t6_ecart, t6_n):
    t.index, t.columns = t.index.astype(str), t.columns.astype(str)
t6_ecart["Tous LTV"] = a4.groupby("fico_tr", observed=False)["ecart_origine"].mean().round(3).to_numpy()
t6_ecart.loc["Tous FICO"] = (list(a4.groupby("ltv_tr", observed=False)["ecart_origine"].mean().round(3))
                             + [round(a4["ecart_origine"].mean(), 3)])
print("\nA4.b Écart moyen à l'origine (taux du contrat − PMMS, en points), FICO × LTV (niveau prêt) :")
print(t6_ecart.to_string())
print("     Nombre de prêts par case :")
print(t6_n.to_string())
ecrire(t6_ecart, "T6_ecart_origine_fico_ltv.csv")
ecrire(t6_n, "T6b_effectifs_fico_ltv.csv")

# Figure F4 : x = tranche de FICO, une ligne par tranche de LTV (tranches ordonnées : une teinte, du
# clair au foncé).
fig, ax = plt.subplots(figsize=(9, 5.5))
x = np.arange(len(t6_n.index))
for couleur, ltv_tr in zip(BLEUS, t6_n.columns):
    valeurs = t6_ecart.loc[t6_n.index, ltv_tr].where(t6_n[ltv_tr] >= MIN_PRETS_TRACE)
    ax.plot(x, valeurs, "-o", color=couleur, lw=2, ms=6, label=f"LTV {ltv_tr}")
ax.axhline(0, color=ENCRE_2, lw=1)
ax.set_xticks(x)
ax.set_xticklabels(t6_n.index)
ax.set_xlabel("FICO à l'origine")
ax.set_ylabel("Écart moyen à l'origine (points de %)")
ax.set_title("Prime payée par rapport au PMMS du mois, selon le FICO et le LTV", loc="left",
             fontsize=11, color=ENCRE)
ax.legend(frameon=False, fontsize=9, title="Tranche de LTV", title_fontsize=9)
fig.text(0.01, -0.02, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE}. Cases d'au moins "
         f"{MIN_PRETS_TRACE} prêts.", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F4_ecart_origine_fico_ltv.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- A4.c  Prime selon les autres caractéristiques ---------------------------------------------
# 1) Prime moyenne brute par tranche de chaque caractéristique.
VARIABLES_PRIME = ["FICO", "LTV (%)", "DTI (%)", "Montant", "Type de bien", "H9 Primo-accédant",
                   "H10 Nombre d'emprunteurs", "H11 Assurance", "H12 Finalité", "H13 Occupation"]
t6c = pd.concat({nom: a4.groupby(nom, observed=True)["ecart_origine"].agg(
    prets="count", ecart_moyen="mean", ecart_median="median") for nom in VARIABLES_PRIME},
    names=["variable", "tranche"]).round(3)
ecrire(t6c, "T6c_ecart_origine_par_profil.csv")

# 2) « Toutes choses égales par ailleurs » : régression linéaire de l'écart à l'origine sur toutes les
#    caractéristiques à la fois. Pourquoi ? Les caractéristiques vont ensemble (un LTV élevé va souvent
#    avec un primo-accédant au FICO plus bas) : la prime brute d'une tranche mélange plusieurs causes.
#    La régression donne la prime propre à chaque caractéristique, les autres étant tenues égales.
#    - Effets fixes mois d'origination × durée : chaque prêt est comparé aux prêts octroyés le même
#      mois, pour la même durée. Le niveau du marché ce mois-là disparaît, il reste la prime.
#      Calcul : on retire à chaque variable sa moyenne dans le groupe (transformation « within »), ce
#      qui revient à mettre une indicatrice par groupe sans avoir à les estimer.
#    - Chaque variable est en tranches (mêmes tranches qu'en A3) : aucune forme imposée à l'effet.
#      Tranche de référence = la plus fréquente : un coefficient se lit « prime en plus (ou en moins)
#      par rapport au profil le plus courant ».
#    - Écarts-types groupés par mois d'origination : les prêts octroyés le même mois partagent le même
#      marché (mêmes conditions des prêteurs, même concurrence) ; leurs écarts ne sont pas indépendants.
#      Les écarts-types robustes « prêt par prêt » (HC1, gardés dans le tableau) supposent qu'ils le sont
#      et peuvent sous-estimer l'incertitude. Les intervalles à 95 % utilisent les écarts-types groupés.
#    - En plus du profil (le risque), trois variables de contexte commercial : le canal (agence,
#      correspondant, courtier), le vendeur (les 10 plus gros, les autres regroupés) et l'État du bien.
#      Elles ne disent rien du risque de l'emprunteur, mais le prix peut en dépendre (concurrence locale,
#      politique de prix du prêteur, commission du courtier).
#    - R² pas à pas : on ajoute les blocs l'un après l'autre (mois et durée, puis profil, puis canal, puis
#      vendeur, puis État). Le gain de R² à chaque pas dit quelle part de la prime vient du marché, du
#      risque et du contexte commercial.
#    - Par sous-période d'origination (2010-2015, 2016-2019, 2020-2021, 2022 et après) : rien ne dit que
#      les prêteurs fixent les primes de la même façon avant et après la crise sanitaire et la hausse des
#      taux de 2022. Mêmes références de tranches que le modèle complet, pour comparer les coefficients.
#    - L'assurance (H11) n'entre pas dans la régression : elle est presque imposée au-delà de 80 % de
#      LTV, ses effets ne se sépareraient pas de ceux du LTV, et elle est payée à part du taux. Sa prime
#      brute est dans T6c.
#    - Avec des centaines de milliers de prêts, tout coefficient est « significatif » : on lit sa taille
#      en points de base (0,01 point de %).
# --- Les trois variables de contexte, au niveau du prêt -----------------------------------------
# Canal (channel_) : R agence du prêteur, C correspondant (un petit prêteur qui revend le prêt), B courtier.
a4["Canal"] = renommer(prets_tous["channel_"], {"R": "Agence", "C": "Correspondant", "B": "Courtier"}
                       ).iloc[pos_prets].array
# Vendeur (seller_name_) : certains prêteurs changent de nom dans la base. On réunit les deux noms d'un
# même prêteur (sinon le même vendeur compterait pour deux) :
#   Quicken Loans devient Rocket Mortgage en 2021 ; Branch Banking & Trust devient Truist en 2019 ;
#   United Shore devient United Wholesale Mortgage en 2020 ; JPMorgan Chase change de libellé en 2018.
# « OTHER » regroupe déjà, chez Freddie Mac, les petits vendeurs : il va dans « Autres vendeurs », avec
# tous les vendeurs hors des 10 plus gros (comptés sur les prêts de la table).
MEMES_VENDEURS = {"QUICKEN LOANS INC.": "ROCKET MORTGAGE, LLC",
                  "BRANCH BANKING & TRUST COMPANY": "TRUIST BANK",
                  "UNITED SHORE FINANCIAL SERVICES, LLC": "UNITED WHOLESALE MORTGAGE, LLC",
                  "JPMORGAN CHASE BANK, NATIONAL ASSOCIATION": "JPMORGAN CHASE BANK, N.A."}
NB_VENDEURS = 10
vendeur = pd.Series(prets["seller_name_"].astype("object").replace(MEMES_VENDEURS).to_numpy(), index=a4.index)
gros_vendeurs = vendeur[vendeur != "OTHER"].value_counts().index[:NB_VENDEURS].tolist()
a4["Vendeur"] = pd.Categorical(vendeur.where(vendeur.isin(gros_vendeurs), "Autres vendeurs"),
                               categories=gros_vendeurs + ["Autres vendeurs"])
# État : déjà découpé (TRANCHES_PRET, copié dans a4 plus haut).

# Blocs de variables, dans l'ordre du R² pas à pas.
BLOCS_A4 = {"profil (risque)": [v for v in VARIABLES_PRIME if v != "H11 Assurance"],
            "canal": ["Canal"], "vendeur": ["Vendeur"], "État": ["État"]}
REGRESSEURS = [v for bloc in BLOCS_A4.values() for v in bloc]
# Référence de chaque variable = sa tranche la plus fréquente sur tous les prêts (la même dans toutes
# les régressions, pour que les coefficients se comparent d'une sous-période à l'autre).
references = {}
for nom in REGRESSEURS:
    comptes = np.bincount(a4[nom].cat.codes.to_numpy(), minlength=len(a4[nom].cat.categories))
    references[nom] = int(comptes.argmax())
mois_octroi = pd.factorize(a4["mois_origination"])[0]          # groupes pour les écarts-types groupés
groupe_tout = pd.factorize(a4["mois_origination"] * 100 + a4["duree_pmms"])[0]
y_tout = a4["ecart_origine"].to_numpy(dtype=float)


def regression_prime(garder, variables):
    """Régression de l'écart à l'origine sur les tranches de « variables », effets fixes mois × durée,
    sur les prêts « garder » (booléen). Renvoie un dict : noms des coefficients, beta, écarts-types HC1
    et groupés par mois d'origination, R² du mois × durée et R² du profil dans ce qui reste."""
    groupe = pd.factorize(groupe_tout[garder])[0]
    effectif = np.bincount(groupe)

    def centrer(x):
        # Retire à x sa moyenne dans le groupe mois d'origination × durée (transformation within) : cela
        # revient à mettre une indicatrice par groupe sans avoir à les estimer.
        return x - (np.bincount(groupe, weights=x) / effectif)[groupe]

    colonnes, noms = [], []
    for nom in variables:
        codes = a4[nom].cat.codes.to_numpy()[garder]
        categories = a4[nom].cat.categories
        comptes = np.bincount(codes, minlength=len(categories))
        for k, modalite in enumerate(categories):
            if k != references[nom] and comptes[k] > 0:
                colonnes.append(centrer((codes == k).astype(float)))
                noms.append((nom, str(modalite), str(categories[references[nom]]), int(comptes[k])))
    X = np.column_stack(colonnes)
    del colonnes
    y_brut = y_tout[garder]
    y_c = centrer(y_brut)
    n, k = X.shape
    # pinv plutôt que inv : si une modalité rare n'apporte aucune information dans une sous-période (par
    # exemple tous ses prêts dans un seul mois), le calcul ne s'arrête pas ; son coefficient vaut alors 0
    # avec un écart-type nul, à lire comme « non estimable ».
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y_c)
    residus = y_c - X @ beta
    ddl = n - k - len(effectif)                                 # les moyennes de groupe comptent aussi
    # HC1 : chaque prêt est son propre groupe.
    viande = np.zeros((k, k))
    for debut in range(0, n, 200_000):                          # par paquets : moins de mémoire
        Xe = X[debut:debut + 200_000] * residus[debut:debut + 200_000, None]
        viande += Xe.T @ Xe
    var_hc1 = XtX_inv @ viande @ XtX_inv * n / ddl
    # Groupés par mois d'origination : on somme les scores X × résidu dans chaque mois, puis on fait
    # comme HC1 sur ces sommes. Correction de petit échantillon habituelle G/(G−1) × (n−1)/(n−k).
    mois = pd.factorize(mois_octroi[garder])[0]
    nb_mois = mois.max() + 1
    scores = np.column_stack([np.bincount(mois, weights=X[:, j] * residus, minlength=nb_mois)
                              for j in range(k)])
    var_groupe = (XtX_inv @ (scores.T @ scores) @ XtX_inv
                  * nb_mois / (nb_mois - 1) * (n - 1) / (n - k))
    r2_date = 1 - (y_c ** 2).sum() / ((y_brut - y_brut.mean()) ** 2).sum()
    r2_profil = 1 - (residus ** 2).sum() / (y_c ** 2).sum()
    return dict(noms=noms, beta=beta, et_hc1=np.sqrt(np.diag(var_hc1)), et_groupe=np.sqrt(np.diag(var_groupe)),
                n=n, k=k, groupes=len(effectif), mois=nb_mois, r2_date=r2_date, r2_profil=r2_profil)


def tableau_coefficients(res):
    """Coefficients d'une régression, en points de base, avec IC à 95 % à partir des écarts-types groupés."""
    t = pd.DataFrame(res["noms"], columns=["variable", "modalite", "reference", "prets"])
    t["coefficient_points"] = res["beta"]
    t["coefficient_pb"] = res["beta"] * 100                     # en points de base
    t["ecart_type_hc1"] = res["et_hc1"]
    t["ecart_type_groupe_mois"] = res["et_groupe"]
    t["t_groupe"] = res["beta"] / res["et_groupe"]
    t["p_valeur_groupe"] = 2 * stats.norm.sf(np.abs(t["t_groupe"]))
    t["ic95_bas_pb"] = (res["beta"] - 1.96 * res["et_groupe"]) * 100
    t["ic95_haut_pb"] = (res["beta"] + 1.96 * res["et_groupe"]) * 100
    return t.set_index(["variable", "modalite"]).round(4)


tous_prets = np.ones(len(a4), dtype=bool)

# 1) R² pas à pas, sur tous les prêts.
pas, variables_pas = [], []
for bloc, variables in BLOCS_A4.items():
    variables_pas = variables_pas + variables
    res = regression_prime(tous_prets, variables_pas)
    pas.append({"etape": f"+ {bloc}", "coefficients": res["k"], "r2_within": res["r2_profil"],
                "r2_total": res["r2_date"] + (1 - res["r2_date"]) * res["r2_profil"]})
r2_pas = pd.DataFrame([{"etape": "mois × durée seuls", "coefficients": 0, "r2_within": 0.0,
                        "r2_total": res["r2_date"]}] + pas).set_index("etape")
r2_pas["gain_r2_total"] = r2_pas["r2_total"].diff().fillna(r2_pas["r2_total"])
r2_pas = r2_pas.round(4)

# 2) Le modèle complet (dernier pas) : ses coefficients sont le tableau principal T6d.
n, k, r2_date, r2_profil = res["n"], res["k"], res["r2_date"], res["r2_profil"]
t6d = tableau_coefficients(res)
print(f"\nA4.c Prime à l'origine toutes choses égales (régression, effets fixes mois × durée, {nombre(n)} prêts, "
      f"écarts-types groupés par mois d'origination, {res['mois']} mois) :")
print("     R² pas à pas (part de la dispersion de l'écart à l'origine expliquée ; gain = apport du bloc) :")
print(r2_pas.to_string())
print(f"     le mois et la durée expliquent {r2_date:.1%} de la dispersion ; profil et contexte expliquent "
      f"{r2_profil:.1%} de ce qui reste")
with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 200):
    print(t6d.drop(index="État", level="variable")[
        ["reference", "prets", "coefficient_pb", "ic95_bas_pb", "ic95_haut_pb"]].to_string())
etats = t6d.xs("État", level="variable")["coefficient_pb"]
reference_etat = str(a4["État"].cat.categories[references["État"]])
print(f"     État ({len(etats)} coefficients, référence {reference_etat}) : "
      f"de {etats.min():.1f} pb ({etats.idxmin()}) à {etats.max():.1f} pb ({etats.idxmax()}) ; détail dans T6d")
ecrire(t6d, "T6d_regression_ecart_origine.csv")
ecrire(r2_pas, "T6e_r2_pas_a_pas.csv")
pd.DataFrame({"valeur": [n, res["groupes"], res["mois"], k, r2_date, r2_profil]},
             index=["prets", "groupes_mois_duree", "mois_origination", "coefficients", "r2_mois_duree",
                    "r2_within_profil_et_contexte"]
             ).to_csv(BLOC1 / "T6d_regression_resume.csv", sep=";", decimal=",", encoding="utf-8-sig")

# 3) Par sous-période d'origination (même modèle complet, mêmes références).
SOUS_PERIODES_A4 = {"2010-2015": (2010, 2015), "2016-2019": (2016, 2019), "2020-2021": (2020, 2021),
                    "2022 et après": (2022, 9999)}
generation_a4 = a4["generation"].to_numpy()
coef_periodes, r2_periodes = {}, []
for libelle, (an_debut, an_fin) in SOUS_PERIODES_A4.items():
    garder = (generation_a4 >= an_debut) & (generation_a4 <= an_fin)
    res_p = regression_prime(garder, REGRESSEURS)
    coef_periodes[libelle] = tableau_coefficients(res_p)[["prets", "coefficient_pb", "ic95_bas_pb", "ic95_haut_pb"]]
    r2_periodes.append({"sous_periode": libelle, "prets": res_p["n"], "mois_origination": res_p["mois"],
                        "r2_mois_duree": res_p["r2_date"], "r2_within_profil_et_contexte": res_p["r2_profil"]})
t6f = pd.concat(coef_periodes, axis=1)
t6f.columns = [f"{stat}_{periode}" for periode, stat in t6f.columns]
r2_periodes = pd.DataFrame(r2_periodes).set_index("sous_periode").round(4)
print("     Par sous-période d'origination (modèle complet, mêmes références) :")
print(r2_periodes.to_string())
with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 200):
    print(t6f.drop(index="État", level="variable")[[c for c in t6f.columns if c.startswith("coefficient_pb")]]
          .round(1).to_string())
ecrire(t6f, "T6f_regression_par_sous_periode.csv")
ecrire(r2_periodes, "T6f_r2_par_sous_periode.csv")

# Figure F4b : coefficients et intervalles à 95 % (écarts-types groupés), une ligne par modalité. Les 53
# États sont dans T6d (la figure serait illisible) : on montre le profil, le canal et le vendeur.
t6d_fig = t6d.drop(index="État", level="variable")
fig, ax = plt.subplots(figsize=(9, 0.32 * len(t6d_fig) + 1.5))
yv = np.arange(len(t6d_fig))[::-1]
ax.errorbar(t6d_fig["coefficient_pb"], yv, xerr=[t6d_fig["coefficient_pb"] - t6d_fig["ic95_bas_pb"],
                                                  t6d_fig["ic95_haut_pb"] - t6d_fig["coefficient_pb"]],
            fmt="o", color=BLEU, ecolor=ENCRE_2, ms=6, capsize=2, lw=1)
ax.axvline(0, color=ENCRE_2, lw=1)
ax.set_yticks(yv)
ax.set_yticklabels([f"{v} : {m}" for v, m in t6d_fig.index], fontsize=8)
ax.set_xlabel("Prime par rapport à la tranche de référence (points de base)")
ax.set_title("Prime à l'origine, toutes choses égales par ailleurs", loc="left", fontsize=11, color=ENCRE)
ax.grid(axis="y", visible=False)
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE}. Régression de l'écart à "
         "l'origine, effets fixes mois d'origination × durée, État en contrôle (non montré), écarts-types "
         "groupés par mois d'origination. Référence : tranche la plus fréquente de chaque variable.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F4b_prime_toutes_choses_egales.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc1/T5, T5b, T6, T6b, T6c, T6d, T6e, T6f ; F3_taux_contrat_pmms.png, "
      "F4_ecart_origine_fico_ltv.png, F4b_prime_toutes_choses_egales.png")


# ---------------------------------------------------------------------------
# A5. Variables des hypothèses H9 à H13 : taux de Y et effectifs
# ---------------------------------------------------------------------------
# Cinq caractéristiques testées au bloc 3 : H9 primo-accédant, H10 nombre d'emprunteurs, H11 assurance
# hypothécaire (présence, puis pourcentage couvert : la variable du bloc 3), H12 finalité, H13 occupation.
# On ne teste rien : on regarde si les groupes remboursent
# différemment et s'ils ont assez d'effectif pour devenir des segments.
# Le taux BRUT est ce qu'une banque voit d'abord ; le taux standardisé (même âge, même génération) dit
# si l'écart brut tient à profil comparable. Les deux ensemble évitent une conclusion hâtive.
# Niveau : les LIGNES prêt × mois, comme en A3.
VARIABLES_A5 = ["H9 Primo-accédant", "H10 Nombre d'emprunteurs", "H11 Assurance", "H11 Assurance (% couvert)",
                "H12 Finalité", "H13 Occupation"]
t7 = arrondir(pd.concat([decrire_par_tranche(nom, vers_lignes(TRANCHES_PRET[nom])) for nom in VARIABLES_A5]))
t7.insert(3, "part_prets", (t7["prets"] / t7.groupby("variable")["prets"].transform("sum")).round(3))
print("\nA5. Variables de H9 à H13 : taux de Y et effectifs (niveau ligne prêt × mois) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(t7.to_string())
ecrire(t7, "T7_taux_Y_H9_H13.csv")

# Figure F5 : barres = taux brut ; losange noir = taux standardisé ; à droite, les prêts remboursés.
fig, axes = plt.subplots(len(VARIABLES_A5), 1, figsize=(10, 13),
                         gridspec_kw={"height_ratios": [len(t7[t7["variable"] == v]) for v in VARIABLES_A5]})
xmax = max(t7["taux_brut"].max(), t7["taux_standardise"].max()) * 100 + 6
for ax, nom in zip(axes, VARIABLES_A5):
    sous = t7[t7["variable"] == nom].iloc[::-1]
    yv = np.arange(len(sous))
    ax.barh(yv, sous["taux_brut"] * 100, color=np.where(sous["segment_utilisable"], BLEU, GRILLE),
            height=0.6, label="Taux de Y brut")
    ax.plot(sous["taux_standardise"] * 100, yv, "D", color=ENCRE, ms=6,
            label="Taux standardisé (âge et génération)")
    for yi, (taux, n_remb) in enumerate(zip(sous["taux_brut"], sous["prets_rembourses"])):
        ax.text(taux * 100 + 0.3, yi, f"{nombre(n_remb)} remboursés", va="center", fontsize=8, color=ENCRE_2)
    ax.set_yticks(yv)
    ax.set_yticklabels(sous.index.astype(str), fontsize=9)
    ax.set_title(nom, loc="left", fontsize=11, color=ENCRE)
    ax.set_xlim(0, xmax)
    ax.grid(axis="y", visible=False)
axes[-1].set_xlabel("Taux de Y (%)")
axes[0].legend(frameon=False, fontsize=9, loc="lower right")
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE}, {PERIODE_TEXTE}. Barre grise : "
         f"moins de {nombre(SEUIL_SEGMENT)} prêts remboursés (trop petit pour un segment).",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F5_taux_Y_H9_H13.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("    -> sorties/bloc1/T7_taux_Y_H9_H13.csv, F5_taux_Y_H9_H13.png")


# ---------------------------------------------------------------------------
# A6. Sorties
# ---------------------------------------------------------------------------
# --- A6.a  Par génération : comment chaque génération a fini ------------------
# Pour chaque génération, la situation des prêts à la fin du suivi : actif, remboursé par anticipation,
# défaut, sortie technique, maturité. Niveau : le PRÊT.
# Utilité : savoir quelle part de chaque génération a déjà un « destin » connu (une génération récente
# encore presque toute active a forcément une courbe cumulée courte en A2.b), et vérifier que les
# sorties concurrentes restent rares par rapport au remboursement anticipé.
SITUATIONS = list(LIBELLES_EVENEMENT.values())
situation = pd.Categorical(pd.Series(evenement).map(LIBELLES_EVENEMENT), categories=SITUATIONS)
effectifs = pd.crosstab(devenir["generation"].to_numpy(), situation).reindex(columns=SITUATIONS, fill_value=0)
effectifs.columns = effectifs.columns.astype(str)
effectifs.index = effectifs.index.astype(str)
effectifs.index.name = "generation"
effectifs.loc["Total"] = effectifs.sum()
parts = effectifs.div(effectifs.sum(axis=1), axis=0) * 100
t8 = pd.DataFrame({"prets": effectifs.sum(axis=1)})
for col in SITUATIONS:
    t8[f"{col} (n)"] = effectifs[col]
    t8[f"{col} (%)"] = parts[col].round(2)
# Part des sorties concurrentes parmi les sorties « connues » (remboursement, défaut, maturité). Les
# prêts actifs et les sorties techniques sont des censures : on ne sait pas comment ils auraient fini.
CONCURRENTES = [LIBELLES_EVENEMENT[2], LIBELLES_EVENEMENT[4]]                 # défaut, maturité
CONNUES = [LIBELLES_EVENEMENT[1]] + CONCURRENTES
t8["sorties concurrentes / sorties (%)"] = (effectifs[CONCURRENTES].sum(axis=1)
                                            / effectifs[CONNUES].sum(axis=1) * 100).round(2)
print(f"\nA6.a Situation des prêts à la fin du suivi ({FIN_SUIVI}), par génération (niveau prêt) :")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(t8.to_string())
ecrire(t8, "T8_sorties_generation.csv")

# Figure F6 : à gauche la situation (barres à 100 %), à droite le détail des autres sorties, trop
# petites pour se voir à gauche (deux échelles différentes : deux graphiques).
COULEURS_AUTRES = {LIBELLES_EVENEMENT[2]: ORANGE, LIBELLES_EVENEMENT[3]: VERT, LIBELLES_EVENEMENT[4]: JAUNE}
gens = [g for g in parts.index if g != "Total"]
yv = np.arange(len(gens))[::-1]
p = parts.loc[gens]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True, gridspec_kw={"width_ratios": [2, 1]})
gauche = np.zeros(len(gens))
for nom, valeurs, couleur in [("Remboursé par anticipation", p[LIBELLES_EVENEMENT[1]], BLEU),
                              ("Autres sorties", p[list(COULEURS_AUTRES)].sum(axis=1), ORANGE),
                              ("Encore actif", p[LIBELLES_EVENEMENT[0]], "#c3c2b7")]:
    ax1.barh(yv, valeurs, left=gauche, color=couleur, height=0.7, label=nom, edgecolor="#fcfcfb", linewidth=1)
    gauche += valeurs.to_numpy()
for yi, v in zip(yv, p[LIBELLES_EVENEMENT[1]]):
    if v >= 8:                                                   # assez large pour lire le chiffre
        ax1.text(v / 2, yi, f"{v:.0f} %", va="center", ha="center", fontsize=8, color="#ffffff")
ax1.set_yticks(yv)
ax1.set_yticklabels(gens)
ax1.set_xlim(0, 100)
ax1.set_xlabel("% des prêts de la génération")
ax1.set_title(f"Situation à la fin du suivi ({FIN_SUIVI})", loc="left", fontsize=11, color=ENCRE)
ax1.grid(axis="y", visible=False)
ax1.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3)
gauche = np.zeros(len(gens))
for nom, couleur in COULEURS_AUTRES.items():
    ax2.barh(yv, p[nom], left=gauche, color=couleur, height=0.7, label=nom.capitalize(),
             edgecolor="#fcfcfb", linewidth=1)
    gauche += p[nom].to_numpy()
ax2.set_xlabel("% des prêts de la génération")
ax2.set_title("Détail des autres sorties", loc="left", fontsize=11, color=ENCRE)
ax2.grid(axis="y", visible=False)
ax2.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=1)
fig.text(0.01, -0.06, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE} ({PERIODE_TEXTE} ; "
         "dernière génération incomplète).", fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F6_sorties_generation.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- A6.b  Par année calendaire : vitesse de remboursement (CPR) et sorties concurrentes ---------
# A6.a raconte la fin de chaque GÉNÉRATION. Mais les modèles sont jugés par PÉRIODE (apprentissage
# avant DEBUT_HORS_TEMPS, hors temps ensuite). Il faut donc savoir, année par année :
#   1) à quelle vitesse les prêts en vie remboursent (le CPR, l'indicateur que suivent les banques) ;
#   2) quelle part des sorties sont des sorties concurrentes : si cette part change beaucoup d'une
#      période à l'autre, un Y = 0 ne veut pas dire la même chose partout.
# Deux niveaux :
#   - PRÊT, par mois calendaire m : prêts en vie en m = premier paiement ≤ m ≤ dernier mois suivi ;
#       SMM (taux mensuel) = remboursements anticipés en m / prêts en vie en m ;
#       CPR (taux annuel)  = 1 − (1 − SMM moyen de l'année)^12 : la probabilité de rembourser dans
#       l'année si le taux mensuel restait le même douze mois ;
#   - LIGNE prêt × date d : taux de Y et part des lignes avec défaut ou maturité dans les 12 mois.
# La sortie technique est une censure : ni remboursement, ni sortie concurrente.
premier_mois = int(premier.min())
n_mois = d_fin - premier_mois + 1
mois_cal = premier_mois + np.arange(n_mois)
# Prêts en vie chaque mois, par un tableau de différences : +1 au premier mois du prêt, −1 le mois qui
# suit son dernier mois suivi ; la somme cumulée donne le nombre de prêts en vie.
variation = np.zeros(n_mois + 1)
np.add.at(variation, premier - premier_mois, 1)
np.add.at(variation, dernier_mois - premier_mois + 1, -1)
en_vie = np.cumsum(variation)[:n_mois]


def sorties_du_mois(code):
    """Nombre de prêts sortis chaque mois calendaire avec le code d'événement donné."""
    return np.bincount(sortie[evenement == code].astype(int) - premier_mois, minlength=n_mois)[:n_mois]


mensuel = pd.DataFrame({"annee": mois_cal // 12, "en_vie": en_vie,
                        "rembourses": sorties_du_mois(1), "defauts": sorties_du_mois(2),
                        "techniques": sorties_du_mois(3), "maturites": sorties_du_mois(4)})
mensuel["smm"] = np.where(mensuel["en_vie"] > 0, mensuel["rembourses"] / mensuel["en_vie"], np.nan)
t8e = mensuel.groupby("annee").agg(mois=("smm", "size"), prets_en_vie_moyen=("en_vie", "mean"),
                                   rembourses=("rembourses", "sum"), defauts=("defauts", "sum"),
                                   maturites=("maturites", "sum"), sorties_techniques=("techniques", "sum"),
                                   smm_moyen=("smm", "mean"))
t8e["cpr"] = 1 - (1 - t8e["smm_moyen"]) ** 12
t8e["concurrentes_sur_sorties"] = ((t8e["defauts"] + t8e["maturites"])
                                   / t8e[["rembourses", "defauts", "maturites"]].sum(axis=1))
par_d = table.groupby("annee_d").agg(lignes=("Y", "size"), taux_Y=("Y", "mean"),
                                     taux_sortie_concurrente=("conc", "mean"))
par_d.index = par_d.index.astype("int64")
t8e.index = t8e.index.astype("int64")
t8e = t8e.join(par_d, how="left")
t8e.index.name = "annee"
# Période de l'année (même règle que pour les dates d : une année appartient à la période de son
# mois de janvier ; avec des bornes en janvier, c'est exact).
t8e["periode"] = [NOMS_PERIODES[c] for c in code_periode(vers_numero(t8e.index.to_numpy() * 100 + 1))]
t8e = t8e.round({"prets_en_vie_moyen": 0, "smm_moyen": 5, "cpr": 4, "concurrentes_sur_sorties": 4,
                 "taux_Y": 4, "taux_sortie_concurrente": 4})
incompletes = [f"{a} ({m} mois)" for a, m in t8e["mois"].items() if m < 12]
print("\nA6.b Sorties et vitesse de remboursement par année calendaire (SMM = taux mensuel, "
      "CPR = 1 − (1 − SMM)^12) :")
print(f"     années incomplètes : {', '.join(incompletes) or 'aucune'} ; une année sans ligne est après "
      f"la dernière date d ({DERNIERE_D})")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(t8e.to_string())
ecrire(t8e, "T8e_sorties_par_annee.csv")

# Figure F6b : CPR (gauche) et part des sorties concurrentes (droite), pour les années qui ont des dates
# d (la même période que les modèles). Bandes : année mise de côté (claire), période hors temps (grise).
annees = t8e.index[t8e["lignes"].notna()]
debut_mc, debut_ht = DEBUT_MISE_DE_COTE // 100, DEBUT_HORS_TEMPS // 100
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
ax1.plot(annees, t8e.loc[annees, "cpr"] * 100, "-o", color=BLEU, lw=2, ms=6)
ax1.set_title("Vitesse de remboursement : CPR annuel", loc="left", fontsize=11, color=ENCRE)
ax1.set_ylabel("CPR (% des prêts en vie, par an)")
ax2.plot(annees, t8e.loc[annees, "concurrentes_sur_sorties"] * 100, "-o", color=ORANGE, lw=2, ms=6)
ax2.set_title("Sorties concurrentes (défaut, maturité) / sorties connues", loc="left", fontsize=11, color=ENCRE)
ax2.set_ylabel("% des sorties de l'année")
for ax in (ax1, ax2):
    ax.set_ylim(bottom=0)
    ax.set_xticks(annees)
    ax.tick_params(axis="x", rotation=90)
    ax.axvspan(debut_mc - 0.5, debut_ht - 0.5, color=GRILLE, alpha=0.3, lw=0)
    ax.axvspan(debut_ht - 0.5, annees.max() + 0.5, color=GRILLE, alpha=0.7, lw=0)
    ax.text(debut_mc - 0.4, ax.get_ylim()[1] * 0.95, "mise\nde côté", fontsize=7.5, color=ENCRE_2, va="top")
    ax.text(debut_ht - 0.4, ax.get_ylim()[1] * 0.95, "hors temps", fontsize=8, color=ENCRE_2, va="top")
    ax.grid(axis="x", visible=False)
fig.text(0.01, -0.03, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE}. CPR = 1 − (1 − SMM)^12, SMM = "
         "remboursements anticipés du mois / prêts en vie. Sortie technique traitée comme une censure.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F6b_sorties_par_annee.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- A6.c  Remboursements partiels (H15) -------------------------------------------------------
# Y ne voit que le remboursement TOTAL. Un emprunteur peut aussi rendre une partie du capital en avance,
# sans solder son prêt. On le mesure le mois avant la sortie, en comparant le vrai solde
# (dtt_upb_avant_evt) au solde qu'aurait le prêt en suivant son échéancier (solde théorique). Le calcul
# est fait une seule fois, dans 01_donnees.py (étape 6.b) ; on le reprend ici pour le décrire.
# Limite : on ne connaît le vrai solde qu'à la sortie, pas chaque mois ; et les prêts encore actifs ne
# sont pas mesurés.
partiels = pd.read_csv(SORTIES / "controle_solde_theorique.csv", sep=";", decimal=",",
                       encoding="utf-8-sig", index_col=[0, 1])
partiels.index.names = ["groupe", "modalite"]
t8f = partiels.round(4)
ecrire(t8f, "T8f_remboursements_partiels.csv")
print("\nA6.c Remboursements partiels avant la sortie (solde réel comparé au solde théorique, 01 étape 6.b) :")
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print(t8f.to_string())

par_gen = t8f.loc["remboursés, par génération"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.bar(par_gen.index.astype(str), par_gen["part_en_avance"] * 100, color=BLEU, width=0.7)
ax1.set_title("Part des prêts remboursés qui avaient déjà rendu du capital en avance", loc="left",
              fontsize=10.5, color=ENCRE)
ax1.set_ylabel("% des prêts remboursés")
ax2.bar(par_gen.index.astype(str), par_gen["capital_rendu_en_avance"] * 100, color=BLEU, width=0.7)
ax2.set_title("Capital rendu en avance, en % du capital théorique", loc="left", fontsize=10.5, color=ENCRE)
ax2.set_ylabel("% du capital théorique")
for ax in (ax1, ax2):
    ax.tick_params(axis="x", rotation=90)
    ax.grid(axis="x", visible=False)
fig.text(0.01, -0.03, "Source : Freddie Mac (extrait Deloitte). Prêts remboursés par anticipation, par "
         "génération ; « en avance » = solde réel plus de 1 % sous le solde théorique le mois avant la sortie.",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F6c_remboursements_partiels.png", dpi=150, bbox_inches="tight")
plt.close(fig)
# --- A6.d  Le poids des défauts de la période COVID ---------------------------------------------
# 01 (étape 3.c) marque les défauts d'avril 2020 à juin 2021 (defaut_covid) : pendant les moratoires,
# des emprunteurs ont suspendu leurs mensualités sans vraie difficulté de crédit, et le dictionnaire les
# classe en défaut à 90 jours d'impayés. Chez nous, ces défauts sont des sorties concurrentes : toute
# ligne dont la fenêtre de 12 mois contient un tel défaut a Y = 0, alors que l'on est en plein boom du
# refinancement. On mesure ici combien de lignes cela touche et ce que vaudrait le taux de Y sans elles.
# Une ligne est touchée si elle a une sortie concurrente ET si son prêt a un défaut COVID : un prêt n'a
# qu'une sortie, donc la sortie de sa fenêtre est bien ce défaut.
# On ne change pas Y : c'est une mesure. « taux_Y_sans_covid » retire ces lignes (elles ont toutes Y = 0) ;
# l'écart en points dit de combien elles font baisser le taux de Y. Le bloc 4 refait le modèle sans elles.
covid_ligne = (table["conc"].to_numpy() == 1) & (prets_tous["defaut_covid"].to_numpy()[table["pret"].to_numpy()] == 1)


def poids_covid(groupe):
    """Lignes, lignes touchées par un défaut COVID, taux de Y avec et sans elles, par groupe."""
    t = pd.DataFrame({"g": groupe, "Y": table["Y"].to_numpy(), "covid": covid_ligne})
    r = t.groupby("g").agg(lignes=("Y", "size"), lignes_covid=("covid", "sum"), taux_Y=("Y", "mean"),
                           y_total=("Y", "sum"))
    r["part_lignes_covid"] = r["lignes_covid"] / r["lignes"]
    r["taux_Y_sans_covid"] = r["y_total"] / (r["lignes"] - r["lignes_covid"])
    r["ecart_points"] = (r["taux_Y_sans_covid"] - r["taux_Y"]) * 100
    return r.drop(columns="y_total")


t8g_annee = poids_covid(table["annee_d"].to_numpy().astype("int64"))
t8g_periode = poids_covid(np.array([PERIODES[c] for c in range(3)])[table["periode"].to_numpy()])
t8g_periode = t8g_periode.reindex([PERIODES[c] for c in range(3) if PERIODES[c] in t8g_periode.index])
t8g_periode.loc["toutes les dates"] = poids_covid(np.zeros(len(table), dtype=int)).iloc[0]
t8g = pd.concat({"par année de la date d": t8g_annee.rename(index=str),
                 "par période": t8g_periode}, names=["groupe", "modalite"])
t8g = t8g.round({"part_lignes_covid": 5, "taux_Y": 4, "taux_Y_sans_covid": 4, "ecart_points": 3})
t8g[["lignes", "lignes_covid"]] = t8g[["lignes", "lignes_covid"]].astype("int64")
print(f"\nA6.d Lignes dont la fenêtre de 12 mois contient un défaut COVID ({DEBUT_COVID} à {FIN_COVID}) : "
      f"{nombre(int(covid_ligne.sum()))} lignes, {nombre(int(np.unique(table['pret'].to_numpy()[covid_ligne]).size))} prêts "
      f"({covid_ligne.mean():.2%} des lignes)")
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print(t8g.to_string())
ecrire(t8g, "T8g_defauts_covid.csv")

print("    -> sorties/bloc1/T8, T8e, T8f, T8g ; F6_sorties_generation.png, F6b_sorties_par_annee.png,"
      " F6c_remboursements_partiels.png")


# ---------------------------------------------------------------------------
# A7. Préparation des variables avant les modèles
# ---------------------------------------------------------------------------
# Quatre étapes, avant tout modèle :
#   A7.a univariée   : chaque variable seule (manquants, valeurs extrêmes, valeurs impossibles) ;
#   A7.b bivariée    : lien de chaque variable avec Y, et sa distribution chez Y = 1 et chez Y = 0 ;
#   A7.c corrélations : les variables qui disent la même chose ;
#   A7.d classes     : contrôle des tranches d'A3 et A5 (taille, sens du taux, effectif de segment).
# Une seule règle retire une variable ici : plus de SEUIL_MANQUANTS de manquants. Le reste est une liste
# d'alertes DESCRIPTIVES, sur toutes les dates. Les blocs 2 et 3 ne reprennent pas ces décisions : ils
# refont leurs propres contrôles (corrélations et classes) sur les seules lignes d'apprentissage
# (03 : B1 ; 04 : C1 et C3), pour ne rien apprendre des dates du test ou du hors temps. A7.c et A7.d
# disent à l'avance où regarder ; les règles des modèles sont celles des blocs 2 et 3.

# Non reprises : zone MSA, code postal, vendeur (des dizaines ou centaines de modalités : ce sont des
# identifiants de lieu ou d'organisme plus que des caractéristiques de l'emprunteur).
CONTINUES = {"FICO": "classic_fico_", "LTV (%)": "original_loan_to_value_ltv_",
             "CLTV (%)": "original_combined_loan_to_value_", "DTI (%)": "original_debt_to_income_dti_rati",
             "Montant ($)": "original_upb_", "Taux du contrat (%)": "original_interest_rate_",
             "Assurance MI (%)": "mortgage_insurance_percentage_mi", "Durée (mois)": "original_loan_term_",
             "Nombre d'emprunteurs": "number_of_borrowers_", "Nombre de logements": "number_of_units_"}
CATEGORIELLES = {"Primo-accédant": "first_time_homebuyer_indicator_", "Occupation": "occupancy_status_",
                 "Finalité": "loan_purpose_", "Canal": "channel_", "Type de bien": "property_type_",
                 "État": "property_state_"}
# Bornes plausibles (dictionnaire Freddie Mac) : une valeur en dehors est anormale et signalée.
# LTV et CLTV au-delà de LTV_MAX sont déjà mis en manquant par 01 (étape 2) : leur part hors bornes doit
# valoir 0, ce qui contrôle que la correction a bien eu lieu.
BORNES = {"FICO": (300, 850), "LTV (%)": (1, LTV_MAX), "CLTV (%)": (1, LTV_MAX), "DTI (%)": (0, 65),
          "Taux du contrat (%)": (0.5, 15), "Assurance MI (%)": (0, 55), "Durée (mois)": (60, 480)}


def en_texte(serie):
    """Codes catégoriels en texte, manquants compris (ils forment une modalité « manquant »)."""
    return serie.astype("object").where(serie.notna(), "manquant").astype(str)


# --- A7.a  Analyse univariée (niveau PRÊT) ---------------------------------------------------
lignes_a = []
for nom, col in CONTINUES.items():
    x = prets[col]
    ligne = {"variable": nom, "type": "continue", "manquants": x.isna().mean(), "min": x.min(),
             "p1": x.quantile(0.01), "mediane": x.median(), "p99": x.quantile(0.99), "max": x.max(),
             "modalites": x.nunique()}
    if nom in BORNES:
        bas, haut = BORNES[nom]
        ligne["hors_bornes"] = ((x < bas) | (x > haut)).mean()
        ligne["prets_hors_bornes"] = int(((x < bas) | (x > haut)).sum())
    lignes_a.append(ligne)
for nom, col in CATEGORIELLES.items():
    x = en_texte(prets[col])
    frequences = x.value_counts(normalize=True)
    lignes_a.append({"variable": nom, "type": "catégorielle", "manquants": (x == "manquant").mean(),
                     "modalites": x.nunique(), "modalite_principale": frequences.index[0],
                     "part_modalite_principale": frequences.iloc[0]})
t8a = pd.DataFrame(lignes_a).set_index("variable")
t8a["decision"] = np.where(t8a["manquants"] > SEUIL_MANQUANTS,
                           f"retirée (plus de {SEUIL_MANQUANTS:.0%} de manquants)", "gardée")
print("\nA7.a Analyse univariée (niveau prêt) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(t8a.round(4).to_string())
assert t8a.loc[["LTV (%)", "CLTV (%)"], "prets_hors_bornes"].sum() == 0, \
    "LTV ou CLTV impossible restant : vérifier l'étape 2 de 01_donnees.py"
ecrire(t8a.round(5), "T8a_univarie.csv")

# --- A7.b  Analyse bivariée : lien de chaque variable avec Y -----------------------------------
# Y est défini sur les lignes. Sur des dizaines de millions de lignes, tout test donne une p-valeur
# nulle : on travaille sur TAILLE_TIRAGE_TESTS lignes tirées au hasard et on lit surtout la FORCE du
# lien (V de Cramér, grille commune de cadre.py).
#   - continues : Kruskal-Wallis (la variable a-t-elle la même distribution chez Y = 1 et Y = 0 ?).
#     Il compare des rangs : il ne suppose pas une loi normale, que le FICO ou le montant ne suivent
#     pas, et il n'est pas tiré par quelques valeurs extrêmes. Puis V de Cramér après découpage en
#     classes de 10 % (déciles), pour mettre continues et catégorielles sur la même échelle ;
#   - catégorielles : Khi-2 et V de Cramér sur les modalités.
NB_CLASSES_TEST = round(1 / PART_MIN_CLASSE)                 # classes de 10 % : déciles
rng_a7 = np.random.default_rng(GRAINE)
tirage_a7 = np.sort(rng_a7.choice(len(table), min(TAILLE_TIRAGE_TESTS, len(table)), replace=False))
pos_t = table["pret"].to_numpy()[tirage_a7]
y_t = table["Y"].to_numpy()[tirage_a7]

lignes_b = []
for nom, col in CONTINUES.items():
    x = prets_tous[col].to_numpy(dtype=float)[pos_t]
    ok = ~np.isnan(x)
    kw = stats.kruskal(x[ok & (y_t == 1)], x[ok & (y_t == 0)])
    if pd.Series(x[ok]).nunique() <= NB_CLASSES_TEST:        # peu de valeurs : une classe par valeur
        classes = en_texte(pd.Series(x))
    else:
        classes = en_texte(pd.qcut(pd.Series(x), NB_CLASSES_TEST, duplicates="drop"))
    khi2, p_khi2, ddl_k, _ = stats.chi2_contingency(pd.crosstab(classes, y_t), correction=False)
    lignes_b.append({"variable": nom, "type": "continue",
                     "moyenne_si_Y1": x[ok & (y_t == 1)].mean(), "moyenne_si_Y0": x[ok & (y_t == 0)].mean(),
                     "kruskal_wallis_H": kw.statistic, "p_kruskal": kw.pvalue,
                     "khi2": khi2, "ddl": ddl_k, "p_khi2": p_khi2, "v_cramer": v_de_cramer(classes, y_t)})
for nom, col in CATEGORIELLES.items():
    x = en_texte(prets_tous[col]).to_numpy()[pos_t]
    khi2, p_khi2, ddl_k, _ = stats.chi2_contingency(pd.crosstab(x, y_t), correction=False)
    lignes_b.append({"variable": nom, "type": "catégorielle", "khi2": khi2, "ddl": ddl_k,
                     "p_khi2": p_khi2, "v_cramer": v_de_cramer(pd.Series(x), y_t)})
t8b = pd.DataFrame(lignes_b).set_index("variable").sort_values("v_cramer", ascending=False)
t8b["force_du_lien"] = force_du_lien(t8b["v_cramer"])
print(f"\nA7.b Lien de chaque variable avec Y ({nombre(len(tirage_a7))} lignes tirées au hasard ; trié par V de Cramér) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(t8b.round(4).to_string())
ecrire(t8b.round(6), "T8b_bivarie.csv")

# Les distributions chez Y = 1 et chez Y = 0. Les tests ci-dessus résument le lien en un seul nombre ;
# on regarde aussi sa FORME : comment les valeurs de la variable se répartissent chez les lignes
# remboursées dans les 12 mois (Y = 1) et chez les autres (Y = 0). Deux distributions qui se
# superposent : la variable ne sépare pas les deux groupes, même si le test la dit « significative ».
# Même tirage que les tests (tirage_a7, pos_t, y_t) : le tableau, les tests et la figure parlent des
# mêmes lignes.
#   - continues : NB_BARRES barres de même largeur entre le 1er et le 99e centile. Les valeurs plus
#     extrêmes tombent dans les barres des bouts : quelques prêts hors norme ne doivent pas écraser
#     l'échelle. Une barre par valeur si la variable a NB_BARRES valeurs ou moins (durée, nombre
#     d'emprunteurs) : découper ce qui est déjà discret mélangerait des valeurs sans raison. Les
#     manquants ne sont pas tracés (leur part est donnée en A7.a) ;
#   - catégorielles : une barre par modalité, « manquant » comprise (ne pas connaître la valeur dit
#     quelque chose du prêt). On trace les NB_MODALITES_TRACE plus fréquentes, le reste en « autres »
#     (l'État a plus de 50 modalités : la figure serait illisible).
# Le CHEVAUCHEMENT résume l'écart entre les deux distributions : somme, sur toutes les barres (toutes
# les modalités pour une catégorielle, avant le regroupement en « autres »), du minimum des deux parts.
# Il vaut 1 si les deux distributions sont identiques ; plus il baisse, plus la variable sépare Y = 1 de
# Y = 0. Il se lit avec le V de Cramér : même idée, présentée comme une part commune.
NB_BARRES = 20
NB_MODALITES_TRACE = 8
distributions = {}                 # nom -> ce qu'il faut pour la figure (parts, positions, largeur)
lignes_chev = []


def parts_selon_y(barres, y):
    """Part de chaque barre chez Y = 0 et chez Y = 1 (chaque colonne somme à 1) ; une barre absente de
    l'un des deux groupes vaut 0 dans ce groupe."""
    return pd.crosstab(barres, y, normalize="columns").reindex(columns=[0, 1], fill_value=0.0)


for nom, col in CONTINUES.items():
    x = prets_tous[col].to_numpy(dtype=float)[pos_t]
    ok = ~np.isnan(x)
    x_ok, y_ok = x[ok], y_t[ok]
    valeurs_x = np.unique(x_ok)
    if len(valeurs_x) <= NB_BARRES:                   # peu de valeurs : une barre par valeur
        parts = parts_selon_y(x_ok, y_ok).reindex(valeurs_x, fill_value=0.0)
        positions = valeurs_x
        largeur = 0.8 * (np.diff(valeurs_x).min() if len(valeurs_x) > 1 else 1.0)
    else:
        bas, haut = np.quantile(x_ok, [0.01, 0.99])
        if haut <= bas:                               # presque tout sur une valeur : on prend min et max
            bas, haut = x_ok.min(), x_ok.max()
        bornes = np.linspace(bas, haut, NB_BARRES + 1)
        # Bornes intérieures seulement : sous le 1er centile -> barre 0, au-dessus du 99e -> dernière
        # barre. right=True : une barre contient sa borne droite (]a ; b]).
        barres = np.digitize(x_ok, bornes[1:-1], right=True)
        parts = parts_selon_y(barres, y_ok).reindex(range(NB_BARRES), fill_value=0.0)
        positions = (bornes[:-1] + bornes[1:]) / 2
        largeur = bornes[1] - bornes[0]
    chevauchement = parts.min(axis=1).sum()
    distributions[nom] = {"type": "continue", "parts": parts, "positions": positions, "largeur": largeur,
                          "chevauchement": chevauchement}
    lignes_chev.append({"variable": nom, "type": "continue", "barres": len(parts),
                        "lignes_Y1": int((y_ok == 1).sum()), "lignes_Y0": int((y_ok == 0).sum()),
                        "chevauchement": chevauchement})
for nom, col in CATEGORIELLES.items():
    x = en_texte(prets_tous[col]).to_numpy()[pos_t]
    parts_toutes = parts_selon_y(x, y_t)
    chevauchement = parts_toutes.min(axis=1).sum()    # sur TOUTES les modalités
    frequentes = pd.Series(x).value_counts().index[:NB_MODALITES_TRACE]
    x_trace = np.where(np.isin(x, frequentes), x, "autres")
    ordre = list(frequentes) + (["autres"] if (x_trace == "autres").any() else [])
    parts = parts_selon_y(x_trace, y_t).reindex(ordre, fill_value=0.0)
    distributions[nom] = {"type": "catégorielle", "parts": parts, "chevauchement": chevauchement}
    lignes_chev.append({"variable": nom, "type": "catégorielle", "barres": len(parts_toutes),
                        "lignes_Y1": int((y_t == 1).sum()), "lignes_Y0": int((y_t == 0).sum()),
                        "chevauchement": chevauchement})
t8b_chev = pd.DataFrame(lignes_chev).set_index("variable").sort_values("chevauchement")
print("\n     Chevauchement des distributions chez Y = 1 et Y = 0 (mêmes lignes ; 1 = identiques ; "
      "trié du plus séparateur au moins séparateur) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(t8b_chev.round(4).to_string())
ecrire(t8b_chev.round(6), "T8b_chevauchement.csv")


def nombre_axe(v, _):
    """Graduation d'axe à la française, sans notation scientifique : 250 000, 2,5."""
    return nombre(v) if abs(v) >= 1000 else f"{v:g}".replace(".", ",")


# Figure F8 : une case par variable, dans l'ordre du tableau (les plus séparatrices d'abord). Continues :
# histogrammes superposés ; catégorielles : deux barres côte à côte par modalité. Axe vertical : part
# des lignes du groupe, en %, pour comparer deux groupes de tailles très différentes.
NB_COLONNES_F8 = 4
nb_lignes_f8 = -(-len(t8b_chev) // NB_COLONNES_F8)
fig, axes = plt.subplots(nb_lignes_f8, NB_COLONNES_F8, figsize=(16, 3.3 * nb_lignes_f8))
for ax, nom in zip(axes.flat, t8b_chev.index):
    d = distributions[nom]
    parts = d["parts"] * 100
    if d["type"] == "continue":
        ax.bar(d["positions"], parts[0], width=d["largeur"], color=BLEU, alpha=0.55, label="Y = 0")
        ax.bar(d["positions"], parts[1], width=d["largeur"], color=ORANGE, alpha=0.55, label="Y = 1")
        ax.xaxis.set_major_formatter(nombre_axe)
        ax.tick_params(axis="x", labelsize=8)
    else:
        x = np.arange(len(parts))
        ax.bar(x - 0.2, parts[0], width=0.4, color=BLEU, alpha=0.55, label="Y = 0")
        ax.bar(x + 0.2, parts[1], width=0.4, color=ORANGE, alpha=0.55, label="Y = 1")
        ax.set_xticks(x)
        ax.set_xticklabels(parts.index.astype(str), rotation=30, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g} %".replace(".", ","))
    ax.set_ylim(bottom=0)
    chev = f"{d['chevauchement']:.2f}".replace(".", ",")
    ax.set_title(f"{nom} (chevauchement {chev})", loc="left", fontsize=10, color=ENCRE)
for ax in axes.flat[len(t8b_chev):]:
    ax.axis("off")
fig.suptitle("Distribution de chaque variable chez les lignes remboursées dans les 12 mois (Y = 1) et les autres "
             "(Y = 0)", x=0.01, ha="left", fontsize=12, color=ENCRE)
poignees, libelles = axes.flat[0].get_legend_handles_labels()
fig.legend(poignees, libelles, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=2, frameon=False,
           fontsize=10)
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE} ; {nombre(len(tirage_a7))} lignes "
         f"prêt × date tirées au hasard (celles des tests d'A7.b). Continues : {NB_BARRES} barres entre le 1er "
         f"et le 99e centile, manquants non tracés ; catégorielles : les {NB_MODALITES_TRACE} modalités les plus "
         "fréquentes. Chevauchement : part commune aux deux distributions (1 = identiques).",
         fontsize=8, color=ENCRE_2, wrap=True)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(BLOC1 / "F8_distributions_selon_Y.png", dpi=150, bbox_inches="tight")
plt.close(fig)
del tirage_a7, pos_t, y_t, distributions

# --- A7.c  Corrélations entre variables (niveau PRÊT) ---------------------------------------
# Deux variables qui disent presque la même chose : un modèle ne sait pas à laquelle attribuer l'effet,
# ses coefficients deviennent instables. Ce tableau signale ces paires (seuils de cadre.py) ; ce sont
# les blocs 2 et 3 qui choisissent laquelle garder, sur les seules lignes d'apprentissage.
#   - continues : Spearman (corrélation des rangs : robuste aux valeurs extrêmes, capte aussi un lien
#     non linéaire tant qu'il va dans un seul sens) ;
#   - catégorielles : V de Cramér.
spearman = prets[list(CONTINUES.values())].corr(method="spearman")
spearman.index = spearman.columns = list(CONTINUES)
noms_cat = list(CATEGORIELLES)
cramer = pd.DataFrame(np.eye(len(noms_cat)), index=noms_cat, columns=noms_cat)
for i, a in enumerate(noms_cat):
    for b in noms_cat[i + 1:]:
        cramer.loc[a, b] = cramer.loc[b, a] = v_de_cramer(en_texte(prets[CATEGORIELLES[a]]),
                                                          en_texte(prets[CATEGORIELLES[b]]))
alertes = ([{"variable_1": a, "variable_2": b, "mesure": "Spearman", "valeur": spearman.loc[a, b]}
            for i, a in enumerate(spearman.index) for b in spearman.index[i + 1:]
            if abs(spearman.loc[a, b]) > SEUIL_SPEARMAN]
           + [{"variable_1": a, "variable_2": b, "mesure": "V de Cramér", "valeur": cramer.loc[a, b]}
              for i, a in enumerate(noms_cat) for b in noms_cat[i + 1:] if cramer.loc[a, b] > SEUIL_CRAMER_PAIRE])
t8c_alertes = pd.DataFrame(alertes, columns=["variable_1", "variable_2", "mesure", "valeur"])
print("\nA7.c Corrélations de Spearman entre variables continues (niveau prêt) :")
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(spearman.round(2).to_string())
print("     V de Cramér entre variables catégorielles :")
print(cramer.round(2).to_string())
print(f"     Paires trop liées (|Spearman| > {SEUIL_SPEARMAN} ou V > {SEUIL_CRAMER_PAIRE}) : à surveiller ; "
      "les blocs 2 et 3 en gardent une par paire :")
print(t8c_alertes.round(3).to_string(index=False) if len(t8c_alertes) else "     aucune")
ecrire(spearman.round(4), "T8c_spearman.csv")
ecrire(cramer.round(4), "T8c_cramer.csv")
ecrire(t8c_alertes.round(4), "T8c_paires_trop_liees.csv")

# Figure F7 : matrice de Spearman (deux teintes et un gris neutre au centre : positif / négatif).
fig, ax = plt.subplots(figsize=(8, 6.5))
carte = LinearSegmentedColormap.from_list("div", [BLEU, "#f4f3ef", "#d6452a"])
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
ax.set_title("Corrélations de Spearman entre variables continues", loc="left", fontsize=11, color=ENCRE)
fig.text(0.01, -0.01, f"Source : Freddie Mac (extrait Deloitte), {POP_TEXTE} (une valeur par prêt).",
         fontsize=8, color=ENCRE_2)
fig.tight_layout()
fig.savefig(BLOC1 / "F7_correlations.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- A7.d  Contrôle des classes d'A3 et A5 ---------------------------------------------------
# Contrôle DESCRIPTIF : il dit, classe par classe, si la tranche de description (A3, A5) serait assez
# solide pour un modèle. Il ne fusionne rien : les tranches de A3 restent celles de la grille de prix des
# prêteurs. Les blocs 2 et 3 construisent leurs propres classes sur l'apprentissage, avec les mêmes seuils
# (cadre.py) ; ce tableau sert à vérifier après coup que leurs regroupements vont dans le même sens.
# Trois règles (cadre.py) :
#   - TAILLE : au moins PART_MIN_CLASSE des prêts, sinon le taux de la classe est instable. Une classe
#     trop petite d'une variable ordonnée serait à fusionner avec sa voisine ; d'une variable non
#     ordonnée, à regrouper avec une autre modalité.
#   - MANQUANT : une tranche « manquant » d'au moins PART_MIN_CLASSE peut rester une classe à part (le
#     fait de ne pas connaître la valeur dit quelque chose du prêt, A4.c le montre pour le DTI) ; plus
#     petite, elle serait à regrouper avec la classe dont le taux est le plus proche (pas de « voisine »).
#   - SENS DU TAUX (variables ordonnées) : le taux standardisé va-t-il dans un seul sens d'une classe à
#     la suivante ? On ne compte un changement de sens que s'il dépasse le bruit : l'erreur d'un taux
#     estimé sur n prêts remboursés vaut environ taux / √n (cadre.py, SEUIL_SEGMENT) ; un écart entre
#     deux classes voisines est réel s'il dépasse 1,96 fois l'erreur de cet écart (95 %).
#     Une relation qui change de sens n'est PAS une erreur : la régression du bloc 2 est faite sur des
#     classes, chaque classe a son propre coefficient. Il faut seulement ne pas mettre cette variable
#     « en ligne droite » (un seul coefficient pour toute la variable).
ORDONNEES = ["FICO", "DTI (%)", "Montant", "LTV (%)"]
t8d = pd.concat([t4, t7])[["variable", "prets", "prets_rembourses", "taux_standardise"]].copy()
t8d["part_prets"] = t8d["prets"] / t8d.groupby("variable")["prets"].transform("sum")
t8d["classe_trop_petite"] = t8d["part_prets"] < PART_MIN_CLASSE
t8d["segment_utilisable"] = t8d["prets_rembourses"] >= SEUIL_SEGMENT
est_manquant = t8d.index.astype(str) == "manquant"
sens_du_taux = {}
for v in ORDONNEES:
    c = t8d[(t8d["variable"] == v) & ~est_manquant]
    taux, n_remb = c["taux_standardise"].to_numpy(), c["prets_rembourses"].to_numpy()
    erreur = taux / np.sqrt(np.maximum(n_remb, 1))              # erreur d'environ taux / √n
    ecart = np.diff(taux)
    reel = np.abs(ecart) > 1.96 * np.sqrt(erreur[1:] ** 2 + erreur[:-1] ** 2)
    sens = set(np.sign(ecart[reel]))
    sens_du_taux[v] = ("un seul sens" if len(sens) <= 1
                       else "change de sens : garder en classes, pas en ligne droite")
t8d["sens_du_taux"] = t8d["variable"].map(sens_du_taux).fillna("sans objet (non ordonnée)")
t8d.loc[est_manquant, "sens_du_taux"] = "sans objet (manquant)"
ordonnee = t8d["variable"].isin(ORDONNEES)
t8d["decision"] = np.select(
    [est_manquant & ~t8d["classe_trop_petite"],
     est_manquant,
     t8d["classe_trop_petite"] & ordonnee,
     t8d["classe_trop_petite"]],
    ["manquant assez grand pour une classe à part",
     "manquant trop rare : à regrouper avec la classe au taux le plus proche",
     "trop petite : à fusionner avec la classe voisine",
     "trop petite : à regrouper avec une autre modalité"],
    default="assez grande")
print(f"\nA7.d Contrôle descriptif des classes d'A3 et A5 (rien n'est fusionné ici ; les blocs 2 et 3 font "
      f"leurs propres classes sur l'apprentissage ; taille ≥ {PART_MIN_CLASSE:.0%} des prêts, sens du taux au-delà "
      f"du bruit, ≥ {nombre(SEUIL_SEGMENT)} prêts remboursés pour un segment) :")
with pd.option_context("display.width", 240, "display.max_columns", 20):
    print(t8d.round(4).to_string())
print("     Sens du taux : " + " ; ".join(f"{v} : {sens}" for v, sens in sens_du_taux.items()))
ecrire(t8d.round(5), "T8d_controle_tranches.csv")
print("    -> sorties/bloc1/T8a_univarie.csv, T8b_bivarie.csv, T8b_chevauchement.csv, T8c_spearman.csv,"
      " T8c_cramer.csv, T8c_paires_trop_liees.csv, T8d_controle_tranches.csv, F7_correlations.png,"
      " F8_distributions_selon_Y.png")

print(f"\nFin du bloc 1. Variables retirées (manquants) : "
      f"{', '.join(t8a.index[t8a['decision'] != 'gardée']) or 'aucune'} ; "
      f"paires trop liées : {len(t8c_alertes)} ; classes de description trop petites ou manquants trop rares : "
      f"{int(t8d['decision'].str.startswith(('trop petite', 'manquant trop rare')).sum())} ; variables ordonnées "
      f"dont le taux change de sens : {sum(s != 'un seul sens' for s in sens_du_taux.values())}")
