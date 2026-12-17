"""
01_donnees.py — Étape 0 : base de données et variable cible Y (chapitre 1 du rapport).

Ce que fait le script :
  1. lit le CSV brut et vérifie sa structure (31 colonnes, un prêt par ligne) ;
  2. recode les codes « non disponible » en valeurs manquantes, ainsi que les LTV et CLTV
     impossibles (plus de LTV_MAX %) ;
  3. convertit les dates AAAAMM en numéro de mois, décode dtt_evenement et contrôle les cas
     ambigus (âge du prêt à la sortie) ;
  4. crée les dates de référence MENSUELLES d, de la première date de la base jusqu'à
     FIN_SUIVI − 12 mois, et prépare le taux de marché (PMMS) mois par mois ;
  5. construit la population complète : une ligne par prêt × date d où le prêt est en vie, avec Y ;
  6. calcule le solde théorique (capital restant dû selon le tableau d'amortissement) et les
     mensualités restantes, puis contrôle ce solde contre le vrai solde avant la sortie ;
  7. contrôle que l'échantillon de 20 % (tiré par génération) ressemble à la base complète ;
  8. enregistre les fichiers de travail des blocs suivants.

Choix du groupe : les blocs 1, 2 et 3 travaillent sur la POPULATION COMPLÈTE. Avec tous les prêts, les
petites tranches (FICO bas, coopératives…) ont environ cinq fois plus de prêts, donc des taux plus
fiables. L'échantillon de 20 % sert seulement de contrôle : s'il donne le même taux de Y que la base,
Y est construit de la même façon pour tous les prêts.

Rappel : les variables dtt_ servent à construire Y et à CONTRÔLER les données (étapes 3.b et 6.b).
Elles ne sont jamais des prédicteurs.

Le script ne contient aucun chiffre propre aux données actuelles : il peut être relancé tel quel sur
les données de la finale. Seul FIN_SUIVI (dernier mois observé, dans cadre.py) est à vérifier.
Les séries externes (PMMS ici ; prix immobiliers et chômage au moment du bloc 3) sont préparées dans ce
script : c'est la préparation des données, et chaque bloc lit le même fichier.
"""

import numpy as np
import pandas as pd

# Chemins, paramètres communs (FIN_SUIVI, HORIZON, GRAINE, LTV_MAX) et petites fonctions : cadre.py.
from cadre import (DONNEES, EXTERNES, SORTIES, FIN_SUIVI, HORIZON, GRAINE, LTV_MAX, LIBELLES_EVENEMENT,
                   DEBUT_COVID, FIN_COVID,
                   vers_numero, vers_aaaamm, mois_origination, nombre, enregistrer_csv)

# ---------------------------------------------------------------------------
# 0. Fichiers et paramètres propres à ce script
# ---------------------------------------------------------------------------
CSV = DONNEES / "2026_data_drim_game.csv"
PMMS_HEBDO = EXTERNES / "historicalweeklydata.xlsx"   # PMMS hebdomadaire téléchargé chez Freddie Mac
TAUX_ECHANTILLON = 0.20   # part des prêts de l'échantillon de contrôle
NB_COLONNES, NB_DTT = 31, 9   # structure de la base : 22 variables d'origine + 9 variables dtt_


# ---------------------------------------------------------------------------
# 1. Lecture du CSV
# ---------------------------------------------------------------------------
# sep=";" : les colonnes sont séparées par des points-virgules.
# dtype=str : on lit tout en texte, pour voir les codes tels quels (ex. code postal « 000 »)
# et ne rien perdre avant le nettoyage.
# On vérifie la STRUCTURE (colonnes, un prêt par ligne), pas le nombre de prêts : il changera
# avec les données de la finale.
brut = pd.read_csv(CSV, sep=";", dtype=str)
print(f"1. Lecture : {nombre(brut.shape[0])} prêts, {brut.shape[1]} colonnes")
assert brut.shape[1] == NB_COLONNES, f"La base doit avoir {NB_COLONNES} colonnes"
assert brut["loan_identifier_"].is_unique, "Un prêt apparaît deux fois"

# On sépare les variables d'origine et les variables dtt_.
COLS_DTT = [c for c in brut.columns if c.startswith("dtt_")]
COLS_ORIGINE = [c for c in brut.columns if not c.startswith("dtt_")]
assert len(COLS_DTT) == NB_DTT and len(COLS_ORIGINE) == NB_COLONNES - NB_DTT


# ---------------------------------------------------------------------------
# 2. Codes « non disponible » -> manquant
# ---------------------------------------------------------------------------
# Le code dépend de la variable (dictionnaire). On ne remplace pas « 9 » partout :
# 9 % d'assurance ou un LTV de 99 sont de vraies valeurs. On applique donc le bon code
# à la bonne variable seulement.
CODES_MANQUANTS = {
    "classic_fico_": "9999",
    "first_time_homebuyer_indicator_": "9",
    "mortgage_insurance_percentage_mi": "999",
    "number_of_units_": "99",
    "occupancy_status_": "9",
    "original_combined_loan_to_value_": "999",
    "original_debt_to_income_dti_rati": "999",
    "original_loan_to_value_ltv_": "999",
    "channel_": "9",
    "property_type_": "99",
    "postal_code_": "000",   # le dictionnaire dit « 000 = Unknown »
    "loan_purpose_": "9",
    "number_of_borrowers_": "99",
}
# (metropolitan_statistical_area_ms : les manquants sont déjà des cases vides dans le CSV.)

df = brut[COLS_ORIGINE].copy()
print("2. Codes « non disponible » recodés en manquants :")
for col, code in CODES_MANQUANTS.items():
    n = (df[col] == code).sum()                 # combien de prêts ont ce code
    df.loc[df[col] == code, col] = np.nan       # on les remplace par NaN (= manquant)
    print(f"   {col:<35} code {code:>4} : {nombre(n):>7} prêts")
print(f"   {'metropolitan_statistical_area_ms':<35} vide      : "
      f"{nombre(df['metropolitan_statistical_area_ms'].isna().sum()):>7} prêts")

# Variables numériques : on convertit le texte en nombres.
NUMERIQUES = [
    "classic_fico_", "mortgage_insurance_percentage_mi", "number_of_units_",
    "original_combined_loan_to_value_", "original_debt_to_income_dti_rati", "original_upb_",
    "original_loan_to_value_ltv_", "original_interest_rate_", "original_loan_term_",
    "number_of_borrowers_",
]
for col in NUMERIQUES:
    df[col] = pd.to_numeric(df[col])

# Valeurs impossibles -> manquant. Quelques prêts ont un LTV ou un CLTV de plusieurs centaines de % :
# un prêt ne peut pas valoir plusieurs fois le prix du bien, ce sont des erreurs de saisie. On garde
# jusqu'à LTV_MAX (200 %) : au-delà de 100 %, des prêts refinancés dans le programme HARP (prêts dont le
# bien a perdu de la valeur après 2008) existent vraiment. Le bloc 1 (A7.a) contrôle avec la même borne.
for col in ["original_loan_to_value_ltv_", "original_combined_loan_to_value_"]:
    trop_haut = df[col] > LTV_MAX
    print(f"   {col:<35} > {LTV_MAX} % : {nombre(int(trop_haut.sum())):>7} prêts (valeur impossible ; "
          f"la plus haute : {df[col].max():.0f} %)")
    df.loc[trop_haut, col] = np.nan

# Variables qualitatives : on les stocke en « category » (moins de mémoire).
# MSA et code postal restent des codes (pas des nombres : 750 n'est pas « plus grand » que 300).
QUALITATIVES = [
    "first_time_homebuyer_indicator_", "metropolitan_statistical_area_ms", "occupancy_status_",
    "channel_", "property_state_", "property_type_", "postal_code_", "loan_purpose_", "seller_name_",
]
for col in QUALITATIVES:
    df[col] = df[col].astype("category")

# Indicateur de DTI manquant : 1 si DTI inconnu, 0 sinon. Le DTI n'est pas manquant au hasard :
# le dictionnaire dit que tous les prêts HARP (refinancements de prêts dont le bien a perdu de la
# valeur) et les DTI au-delà de 65 % sont « non disponibles ». L'absence porte donc une information
# sur l'emprunteur : on la garde comme une variable, au lieu d'écarter ces prêts.
df["dti_manquant"] = df["original_debt_to_income_dti_rati"].isna().astype("int8")

# Durée pour choisir le taux de marché au bloc 2 : PMMS 15 ans si durée ≤ 180 mois, 30 ans sinon.
df["duree_pmms"] = np.where(df["original_loan_term_"] <= 180, 15, 30).astype("int8")

# Génération = année d'origination, lue dans l'identifiant (F10Q1... -> 2010).
df["generation"] = (2000 + df["loan_identifier_"].str[1:3].astype(int)).astype("int16")


# ---------------------------------------------------------------------------
# 3. Dates en numéro de mois et décodage de l'événement
# ---------------------------------------------------------------------------
df["first_payment_date_"] = pd.to_numeric(df["first_payment_date_"])
df["maturity_date_"] = pd.to_numeric(df["maturity_date_"])
premier_paiement = vers_numero(df["first_payment_date_"]).to_numpy()

evenement = pd.to_numeric(brut["dtt_evenement"]).to_numpy()
mois_evt = vers_numero(brut["dtt_mois_evenement"]).to_numpy()   # NaN si prêt encore actif
d_fin_suivi = vers_numero(FIN_SUIVI)

LIBELLES = LIBELLES_EVENEMENT                 # 0 actif, 1 remboursement anticipé, 2 défaut, 3 sortie technique, 4 maturité

# Contrôles de cohérence :
#   - un prêt actif n'a pas de mois de sortie, un prêt sorti en a un ;
#   - aucun code d'événement inconnu ;
#   - aucune sortie après la fin de suivi (sinon FIN_SUIVI est mal réglé) ;
#   - la durée du prêt est bien « maturité − premier paiement + 1 » (calcul du dictionnaire) :
#     le solde théorique et les mensualités restantes (étape 6) reposent sur cette durée.
assert np.isnan(mois_evt[evenement == 0]).all()
assert not np.isnan(mois_evt[evenement != 0]).any()
assert set(np.unique(evenement)) <= set(LIBELLES), "Code d'événement inconnu"
assert np.nanmax(mois_evt) <= d_fin_suivi, "Une sortie a lieu après FIN_SUIVI : vérifier FIN_SUIVI"
duree_calculee = vers_numero(df["maturity_date_"]).to_numpy() - premier_paiement + 1
nb_durees_differentes = int((duree_calculee != df["original_loan_term_"].to_numpy()).sum())
print(f"3. Durée du prêt différente de « maturité − premier paiement + 1 » : {nombre(nb_durees_differentes)} prêts")

# --- 3.b  Cas ambigus : l'âge du prêt au moment de la sortie ------------------------------
# On place la sortie au mois dtt_mois_evenement (le dictionnaire : le mois où l'événement est détecté).
# Freddie Mac donne aussi l'âge du prêt ce mois-là (dtt_loan_age_evenement). Les deux devraient dire la
# même chose : âge = mois de sortie − premier paiement + 1. Quand ce n'est pas le cas, la sortie est
# peut-être enregistrée un mois plus tard que le dernier paiement. Pour Y, l'effet est au plus d'un mois
# sur la date de sortie. On ne corrige rien (le dictionnaire définit le mois de sortie) : on mesure et on
# l'écrit dans le chapitre 1 comme une anomalie connue.
sortis = evenement != 0
age_calcule = mois_evt - premier_paiement + 1
age_freddie = pd.to_numeric(brut["dtt_loan_age_evenement"]).to_numpy()
difference = age_calcule - age_freddie
categorie = np.select([difference == 0, difference == 1, difference == -1],
                      ["même âge", "un mois de plus", "un mois de moins"], "autre écart")
cas_ambigus = pd.crosstab(pd.Series(evenement[sortis]).map(LIBELLES).rename("evenement"),
                          pd.Series(categorie[sortis]).rename("age_calcule_contre_freddie_mac"))
cas_ambigus["part_meme_age"] = cas_ambigus.get("même âge", 0) / cas_ambigus.sum(axis=1)
print("3.b Âge à la sortie : calculé (mois de sortie − premier paiement + 1) contre âge donné par Freddie Mac :")
print(cas_ambigus.to_string(float_format=lambda x: f"{x:.3f}"))
enregistrer_csv(cas_ambigus, SORTIES / "controle_age_evenement.csv")

# --- 3.c  Les défauts de la période COVID -------------------------------------------------------
# Le dictionnaire classe en défaut (code 2) tout prêt à 90 jours d'impayés. D'avril 2020 à juin 2021,
# les moratoires COVID ont permis de suspendre les mensualités : beaucoup de ces « défauts » ne sont pas
# de vraies difficultés de crédit. Ils tombent en plein boom du refinancement et donnent Y = 0.
# On ne change pas la règle de Y (ils restent des sorties concurrentes) : on les MARQUE, prêt par prêt
# (defaut_covid = 1), pour que le bloc 1 mesure leur poids et que le bloc 4 refasse le modèle sans eux.
# defaut_covid n'est pas une variable explicative : aucun modèle ne la reçoit.
# Contrôle : le nombre de défauts par mois, pour voir le pic et vérifier les bornes.
mois_evt_aaaamm = np.where(np.isnan(mois_evt), 0, vers_aaaamm(np.nan_to_num(mois_evt))).astype(int)
defaut_covid = (evenement == 2) & (mois_evt_aaaamm >= DEBUT_COVID) & (mois_evt_aaaamm <= FIN_COVID)
defauts_par_mois = pd.Series(mois_evt_aaaamm[evenement == 2]).value_counts().sort_index()
defauts_par_mois = defauts_par_mois.rename_axis("mois_evenement").rename("defauts").to_frame()
defauts_par_mois["periode_covid"] = ((defauts_par_mois.index >= DEBUT_COVID)
                                     & (defauts_par_mois.index <= FIN_COVID))
hors_covid = defauts_par_mois.loc[~defauts_par_mois["periode_covid"], "defauts"]
print(f"3.c Défauts COVID ({DEBUT_COVID} à {FIN_COVID}) : {nombre(int(defaut_covid.sum()))} prêts, "
      f"soit {defaut_covid.sum() / max((evenement == 2).sum(), 1):.1%} de tous les défauts ; "
      f"{defauts_par_mois.loc[defauts_par_mois['periode_covid'], 'defauts'].mean():.0f} défauts par mois "
      f"dans la période, contre {hors_covid.mean():.0f} en moyenne (et {hors_covid.max()} au plus) hors période")
enregistrer_csv(defauts_par_mois, SORTIES / "controle_defauts_par_mois.csv")


# ---------------------------------------------------------------------------
# 4. Dates de référence mensuelles
# ---------------------------------------------------------------------------
# d = chaque mois, du premier paiement le plus ancien de la base jusqu'à FIN_SUIVI − 12 mois.
# Une date plus tardive aurait une fenêtre de 12 mois qui dépasse la fin de suivi : on ne saurait pas
# si le prêt rembourse dans les 12 mois. Elle est donc exclue pour tous les prêts.
d0 = int(premier_paiement.min())              # aucun prêt n'est en vie avant son premier paiement
d_der = d_fin_suivi - HORIZON
PREMIERE_DATE, DERNIERE_DATE = int(vers_aaaamm(d0)), int(vers_aaaamm(d_der))
nb_dates = d_der - d0 + 1
assert nb_dates > 0, "Aucune date de référence : vérifier FIN_SUIVI"
print(f"4. Dates de référence : {nb_dates} mois, de {PREMIERE_DATE} à {DERNIERE_DATE} "
      f"(fin de suivi {FIN_SUIVI}, horizon {HORIZON} mois)")

# --- 4.b  Le taux de marché : PMMS de Freddie Mac, passé en mensuel ------------------------------
# PMMS (Primary Mortgage Market Survey) : enquête hebdomadaire de Freddie Mac sur le taux moyen proposé
# aux nouveaux emprunteurs, pour les prêts à taux fixe à 30 ans et à 15 ans. C'est le « taux d'un
# nouveau prêt comparable » de la définition de l'écart de refinancement.
# Nos dates sont mensuelles : on prend la moyenne des semaines du mois (une semaine isolée serait plus
# bruitée, et l'emprunteur compare des offres sur plusieurs semaines).
# Le fichier Excel de Freddie Mac a 7 lignes de titre, puis une ligne par semaine :
# colonne A = semaine, B = taux 30 ans, D = taux 15 ans (C et E = frais et points, non utilisés).
pmms_hebdo = pd.read_excel(PMMS_HEBDO, header=None, skiprows=7, usecols="A,B,D",
                           names=["semaine", "pmms30", "pmms15"])
pmms_hebdo["semaine"] = pd.to_datetime(pmms_hebdo["semaine"], errors="coerce")
pmms_hebdo = pmms_hebdo.dropna(subset=["semaine"])               # retire les notes de bas de page
pmms_hebdo[["pmms30", "pmms15"]] = pmms_hebdo[["pmms30", "pmms15"]].apply(pd.to_numeric, errors="coerce")
pmms_hebdo["mois"] = pmms_hebdo["semaine"].dt.year * 100 + pmms_hebdo["semaine"].dt.month   # AAAAMM
pmms = pmms_hebdo.groupby("mois")[["pmms30", "pmms15"]].mean()
pmms.index = pmms.index.astype(int)
# Contrôle : le PMMS couvre chaque mois utile, du plus ancien mois d'origination à la fin de suivi
# (A4 compare chaque prêt au PMMS de son mois d'origination ; le bloc 2, au PMMS de chaque date d).
mois_utiles = vers_aaaamm(np.arange(int(np.nanmin(mois_origination(df["first_payment_date_"]))),
                                    d_fin_suivi + 1))
manquants_pmms = [int(m) for m in mois_utiles if m not in pmms.index or pmms.loc[m].isna().any()]
print(f"4.b PMMS : {nombre(len(pmms_hebdo))} semaines, de {pmms_hebdo['semaine'].min():%Y-%m-%d} à "
      f"{pmms_hebdo['semaine'].max():%Y-%m-%d} ; mois utiles sans PMMS : {manquants_pmms or 'aucun'}")
assert not manquants_pmms, "Le PMMS ne couvre pas tous les mois utiles : télécharger une version plus récente"


# ---------------------------------------------------------------------------
# Fonction : construire les lignes prêt × date d
# ---------------------------------------------------------------------------
def construire_lignes(prets):
    """prets = positions des prêts dans df. Renvoie, ligne par ligne : position du prêt, date d,
    ancienneté, Y et indicateur de sortie concurrente."""
    pp, evt, sortie = premier_paiement[prets], evenement[prets], mois_evt[prets]

    # Premier et dernier mois où le prêt est en vie :
    #   - en vie à d  <=>  premier paiement ≤ d  ET  (actif OU sortie après d)
    #   - premier d : le mois du premier paiement
    #   - dernier d : le mois juste avant la sortie (ou DERNIERE_DATE si le prêt est actif)
    d_debut = np.maximum(pp, d0)
    d_fin = np.where(evt == 0, d_der, np.minimum(sortie - 1, d_der))
    nb = np.maximum(d_fin - d_debut + 1, 0).astype(np.int64)   # 0 si le prêt n'est jamais en vie

    # On répète chaque prêt autant de fois qu'il a de mois en vie (une ligne = un prêt × une date d).
    idx = np.repeat(prets, nb)
    debut_bloc = np.repeat(np.cumsum(nb) - nb, nb)              # où commence chaque prêt dans la table
    d = np.repeat(d_debut, nb).astype(np.int64) + (np.arange(nb.sum()) - debut_bloc)  # d_debut, +1, +2…

    # Ancienneté = nombre de mensualités depuis le premier paiement, inclus (règle de Freddie Mac :
    # ancienneté 1 au mois du premier paiement).
    anc = (d - premier_paiement[idx] + 1).astype("int16")

    # Y = 1 si remboursement anticipé (code 1) avec sortie entre d + 1 et d + 12.
    # (La sortie est forcément après d, puisque le prêt est en vie à d.)
    evt_l, sortie_l = evenement[idx], mois_evt[idx]
    dans_fenetre = (sortie_l >= d + 1) & (sortie_l <= d + HORIZON)   # False si sortie_l est NaN
    y = ((evt_l == 1) & dans_fenetre).astype("int8")
    # Sortie concurrente : le prêt sort dans la même fenêtre pour une raison qui l'empêche ensuite
    # de rembourser (défaut ou maturité). Y vaut 0, et c'est un vrai 0 : le prêt ne remboursera plus.
    conc = (np.isin(evt_l, [2, 4]) & dans_fenetre).astype("int8")

    # Sortie technique (code 3) : le dictionnaire la définit comme une CENSURE (« sortie sans lien
    # avec le comportement de l'emprunteur »). On perd le prêt de vue sans savoir ce qu'il aurait fait.
    # Si elle tombe dans la fenêtre de 12 mois, on ne peut écrire ni Y = 1 ni Y = 0 : on retire la ligne,
    # comme pour les dates trop proches de la fin de suivi. Ce sont toujours les dernières lignes du
    # prêt : ses lignes restantes se suivent sans trou.
    garder = ~((evt_l == 3) & dans_fenetre)
    return idx[garder], d[garder], anc[garder], y[garder], conc[garder]


# ---------------------------------------------------------------------------
# Fonction : le solde théorique (capital restant dû si l'emprunteur suit exactement son tableau
# d'amortissement)
# ---------------------------------------------------------------------------
# Les données donnent le montant prêté, pas le capital qui reste à rembourser à chaque date d.
# Or on en a besoin : ce que rapporte un refinancement dépend du capital restant (bloc 2), le LTV
# courant = solde / valeur du bien (bloc 3), et l'exposition au défaut d'IFRS 9 (bloc 4).
# Les prêts sont à taux fixe et entièrement amortissables : la mensualité est constante, et le capital
# restant après k mensualités suit une formule exacte :
#   r = taux annuel / 12 (en décimal), n = durée en mois, P = montant prêté
#   solde après k mensualités = P × [(1 + r)^n − (1 + r)^k] / [(1 + r)^n − 1]
# Contrôles de la formule : k = 0 donne P (rien n'est encore remboursé) ; k = n donne 0 (tout est payé).
# Convention : à la date d, le prêt a l'ancienneté k (la k-ième mensualité tombe en d) ; on prend le
# solde APRÈS cette mensualité. C'est la convention de Freddie Mac (vérifiée à l'étape 6.b).
# « Théorique » : l'emprunteur qui rembourse un peu plus chaque mois (remboursement partiel) ou qui
# a des impayés a un vrai solde différent ; l'étape 6.b mesure cet écart.
assert (df["original_interest_rate_"] > 0).all(), "Un taux nul ou négatif rend la formule du solde fausse"


def solde_theorique(prets, k, taille_bloc=5_000_000):
    """prets = positions des prêts dans df ; k = nombre de mensualités payées (même longueur).
    Renvoie le solde théorique (float32). Calcul par blocs de 5 millions de lignes pour limiter
    la mémoire."""
    P = df["original_upb_"].to_numpy(dtype=float)
    n = df["original_loan_term_"].to_numpy(dtype=float)
    log_1r = np.log1p(df["original_interest_rate_"].to_numpy(dtype=float) / 1200)   # ln(1 + r)
    facteur_n = np.exp(n * log_1r)                                                    # (1 + r)^n
    solde = np.empty(len(prets), dtype=np.float32)
    for debut in range(0, len(prets), taille_bloc):
        p = prets[debut:debut + taille_bloc]
        kb = np.clip(np.asarray(k[debut:debut + taille_bloc], dtype=float), 0, n[p])  # 0 ≤ k ≤ n
        facteur_k = np.exp(kb * log_1r[p])                                            # (1 + r)^k
        solde[debut:debut + taille_bloc] = P[p] * (facteur_n[p] - facteur_k) / (facteur_n[p] - 1)
    return solde


# ---------------------------------------------------------------------------
# 5. La population complète : une ligne par prêt × date d
# ---------------------------------------------------------------------------
# On construit les lignes une seule fois, pour TOUS les prêts. L'échantillon de contrôle (étape 7)
# est un sous-ensemble de ces lignes : pas besoin de le reconstruire.
pos, d, anciennete, Y, conc = construire_lignes(np.arange(len(df)))

# Contrôles : ancienneté ≥ 1, aucune date hors des bornes, pas de ligne à la fois Y et concurrente.
assert anciennete.min() >= 1
assert d.min() >= d0 and d.max() <= d_der
assert not ((Y == 1) & (conc == 1)).any()

avec_ligne = np.zeros(len(df), dtype=bool)
avec_ligne[pos] = True                                           # True = le prêt a au moins une ligne
print(f"5. Population complète : {nombre(len(Y))} lignes prêt × mois d ; "
      f"{nombre(int(avec_ligne.sum()))} prêts avec au moins une ligne, {nombre(int((~avec_ligne).sum()))} sans")
print(f"   (sans ligne : premier paiement après {DERNIERE_DATE}, sortie dès le premier mois, "
      f"ou sortie technique dans les {HORIZON} mois de la première date ; ils n'ont pas de Y, c'est normal)")
print(f"   Taux de Y : {Y.mean():.2%} ; sorties concurrentes : {conc.mean():.2%} ; "
      f"DTI manquant : {df['dti_manquant'].mean():.1%} des prêts de la base")


# ---------------------------------------------------------------------------
# 6. Solde théorique et mensualités restantes, avec leurs contrôles
# ---------------------------------------------------------------------------
# Les contrôles passent AVANT l'enregistrement : s'ils échouent, aucun fichier faux n'est écrit.
solde = solde_theorique(pos, anciennete)                         # capital restant dû après la mensualité de d
mois_restants = np.maximum(df["original_loan_term_"].to_numpy()[pos] - anciennete, 0).astype("int16")
assert (solde >= -0.01).all()                                    # jamais négatif (aux arrondis près)

# --- 6.a  La formule : k = 0 redonne le montant prêté, k = durée donne 0 (tous les prêts) -------
tous = np.arange(len(df))
ecart_k0 = np.abs(solde_theorique(tous, np.zeros(len(df))) / df["original_upb_"].to_numpy() - 1).max()
reste_kn = np.abs(solde_theorique(tous, df["original_loan_term_"].to_numpy())).max()
print(f"6.a Solde théorique : écart relatif maximal au montant prêté pour k = 0 : {ecart_k0:.1e} ; "
      f"solde maximal après la dernière mensualité : {reste_kn:.2f} $ (les deux doivent être ≈ 0)")
assert ecart_k0 < 1e-4 and reste_kn < 1

# --- 6.b  Le solde théorique contre le VRAI solde -------------------------------------------------
# La variable dtt_upb_avant_evt donne le capital réellement restant dû le mois qui précède la sortie.
# On la compare au solde théorique du même mois. (Les variables dtt_ servent ici à CONTRÔLER, jamais à
# prévoir : rien de ce calcul n'entre dans un modèle.)
# Mois avant la sortie = mois de sortie − 1, donc mensualités payées k = mois de sortie − premier paiement.
# On écarte les prêts sortis dans leurs 6 premiers mois (le dictionnaire dit que le solde y est arrondi
# au millier de dollars) et les soldes manquants ou nuls.
# Lecture du rapport vrai / théorique :
#   proche de 1 (à 1 % près) : l'emprunteur a suivi son tableau d'amortissement ;
#   nettement sous 1 : il a remboursé PLUS que prévu avant de sortir (remboursements partiels, H15) ;
#   nettement au-dessus de 1 : il a remboursé MOINS que prévu (impayés, ou prêt modifié).
# Pour les prêts remboursés par anticipation, cela mesure ce que Y ne voit pas : du capital déjà rendu
# en avance, avant le remboursement total (hypothèse H15, de mesure).
SEUIL_PROCHE = 0.01                                              # « à 1 % près »
AGE_MIN_SOLDE = 6                                                # soldes arrondis avant 7 mois
upb_avant = pd.to_numeric(brut["dtt_upb_avant_evt"]).to_numpy()
k_avant = mois_evt - premier_paiement                            # NaN pour les prêts actifs
prets_c = np.flatnonzero(np.isin(evenement, [1, 2]) & (k_avant > AGE_MIN_SOLDE) & (upb_avant > 0))
theorique_c = solde_theorique(prets_c, k_avant[prets_c]).astype(float)
controle_solde = pd.DataFrame({
    "evenement": pd.Series(evenement[prets_c]).map(LIBELLES).to_numpy(),
    "generation": df["generation"].to_numpy()[prets_c],
    "theorique": theorique_c, "reel": upb_avant[prets_c],
})
controle_solde["rapport"] = controle_solde["reel"] / controle_solde["theorique"]


def resumer(groupe):
    """Résumé du rapport vrai / théorique pour un groupe de prêts."""
    r = groupe["rapport"]
    en_avance = groupe.loc[r < 1 - SEUIL_PROCHE]
    return pd.Series({
        "prets": len(groupe),
        "rapport_median": r.median(),
        "part_a_1pc_pres": ((r - 1).abs() <= SEUIL_PROCHE).mean(),
        "part_en_avance": (r < 1 - SEUIL_PROCHE).mean(),         # a remboursé plus que prévu
        "part_en_retard": (r > 1 + SEUIL_PROCHE).mean(),         # a remboursé moins que prévu
        # Capital rendu en avance par ces prêts, en % du capital théorique de tout le groupe.
        "capital_rendu_en_avance": (en_avance["theorique"] - en_avance["reel"]).sum() / groupe["theorique"].sum(),
    })


par_evenement = controle_solde.groupby("evenement").apply(resumer, include_groups=False)
print(f"6.b Solde réel le mois avant la sortie, comparé au solde théorique (prêts sortis après "
      f"{AGE_MIN_SOLDE} mois) :")
print(par_evenement.to_string(float_format=lambda x: f"{x:,.3f}".replace(",", " ")))
print("    (part_en_avance : solde réel plus de 1 % sous le théorique = remboursements partiels ;"
      " capital_rendu_en_avance : en % du capital théorique du groupe)")
assert par_evenement.loc["remboursement anticipé", "rapport_median"] > 0.9, \
    "Le solde théorique ne ressemble pas au vrai solde : vérifier la convention de l'ancienneté"

# Même résumé, génération par génération, pour les prêts remboursés par anticipation (pour le rapport).
par_generation = (controle_solde[controle_solde["evenement"] == "remboursement anticipé"]
                  .groupby("generation").apply(resumer, include_groups=False))
print("    Prêts remboursés par anticipation, par génération :")
print(par_generation.to_string(float_format=lambda x: f"{x:,.3f}".replace(",", " ")))
enregistrer_csv(pd.concat({"par événement": par_evenement,
                           "remboursés, par génération": par_generation.rename(index=str)}),
                SORTIES / "controle_solde_theorique.csv")


# ---------------------------------------------------------------------------
# 7. Contrôle : un échantillon de 20 % ressemble-t-il à la base complète ?
# ---------------------------------------------------------------------------
# On tire 20 % des PRÊTS (pas des lignes) dans chaque génération : un prêt tiré garde toutes ses dates,
# et les proportions par année d'origination restent les mêmes. random_state=GRAINE : le tirage est
# toujours le même, pour tout le groupe. Si l'échantillon donne le même taux de Y que la base, la
# construction de Y ne dépend pas des prêts pris : c'est un contrôle de stabilité.
tirage = df.groupby("generation").sample(frac=TAUX_ECHANTILLON, random_state=GRAINE)
ech = np.zeros(len(df), dtype=bool)
ech[tirage.index.to_numpy()] = True                              # True = prêt dans l'échantillon
ligne_ech = ech[pos]                                             # True = ligne d'un prêt de l'échantillon
print(f"7. Échantillon de contrôle : {nombre(int(ech.sum()))} prêts sur {nombre(len(df))} "
      f"({ech.mean():.1%}), graine {GRAINE} ; {nombre(int(ligne_ech.sum()))} lignes ; "
      f"{nombre(int((ech & avec_ligne).sum()))} prêts avec au moins une ligne, "
      f"{nombre(int((ech & ~avec_ligne).sum()))} sans")


def portrait(prets_masque, lignes_masque):
    """Quelques chiffres clés d'un ensemble de prêts et de ses lignes."""
    return [lignes_masque.sum(), Y[lignes_masque].mean(), conc[lignes_masque].mean(),
            (evenement[prets_masque] == 1).mean(), (evenement[prets_masque] == 0).mean(),
            (evenement[prets_masque] == 2).mean(),
            df.loc[prets_masque, "classic_fico_"].mean(), df.loc[prets_masque, "original_loan_to_value_ltv_"].mean(),
            df.loc[prets_masque, "original_interest_rate_"].mean(), df.loc[prets_masque, "original_upb_"].mean()]


controle = pd.DataFrame({
    "Base complète": portrait(np.ones(len(df), dtype=bool), np.ones(len(Y), dtype=bool)),
    f"Échantillon {TAUX_ECHANTILLON:.0%}": portrait(ech, ligne_ech),
}, index=["Lignes prêt × mois", "Taux de Y", "Sorties concurrentes",
          "Prêts remboursés par anticipation", "Prêts actifs", "Prêts en défaut",
          "FICO moyen", "LTV moyen", "Taux du contrat moyen", "Montant moyen ($)"])
print("   Échantillon contre base complète :")
print(controle.to_string(float_format=lambda x: f"{x:,.3f}".replace(",", " ")))

# Les événements (niveau prêt), pour le chapitre 1.
print("   Événements (niveau prêt) :")
evenements = pd.DataFrame({"base complète": pd.Series(evenement).map(LIBELLES).value_counts(),
                           "échantillon": pd.Series(evenement[ech]).map(LIBELLES).value_counts()})
evenements["part_base"] = evenements["base complète"] / len(df)
evenements["part_echantillon"] = evenements["échantillon"] / ech.sum()
print(evenements.to_string(float_format=lambda x: f"{x:.2%}"))

# Exemple pour le rapport : un prêt de l'échantillon remboursé par anticipation après environ 2 ans.
duree_vie = mois_evt - premier_paiement
choix = np.flatnonzero(ech & (evenement == 1) & (duree_vie >= 20) & (duree_vie <= 24))[0]
lignes_choix = pos == choix
exemple = pd.DataFrame({"date_ref": vers_aaaamm(d[lignes_choix]).astype(int),
                        "anciennete": anciennete[lignes_choix], "Y": Y[lignes_choix],
                        "solde_theorique": solde[lignes_choix].round(0)})
print(f"   Exemple : prêt {df.loc[choix, 'loan_identifier_']}, premier paiement "
      f"{df.loc[choix, 'first_payment_date_']}, remboursé en {int(vers_aaaamm(mois_evt[choix]))}")
print(exemple.to_string(index=False))


# ---------------------------------------------------------------------------
# 8. Enregistrement
# ---------------------------------------------------------------------------
# La table complète a des dizaines de millions de lignes. Si on y recopiait les 22 variables de chaque
# prêt sur chaque ligne, elle prendrait plusieurs Go de mémoire. On l'enregistre donc en deux fichiers
# reliés par la position du prêt (« pos ») :
#   - prets_complets.parquet  : une ligne par PRÊT, avec ses variables d'origine, la colonne
#     « echantillon » (True = prêt dans les 20 % de contrôle) et « defaut_covid » (3.c) ;
#   - lignes_completes.parquet : une ligne par prêt × date d : pos, date, ancienneté, Y, sortie
#     concurrente, solde théorique et mensualités restantes (des petits nombres : peu de mémoire).
# Les variables dtt_ de tous les prêts vont dans un fichier à part (elles servent seulement à décrire
# les sorties). Parquet : format compressé et rapide, qui garde les types (catégories, entiers).
# Le PMMS mensuel va dans donnees/externes/ : c'est une donnée de marché, lue par les blocs 1 et 2.
prets_complets = df.copy()
prets_complets.insert(0, "pos", np.arange(len(df), dtype="int32"))   # position du prêt (0, 1, 2…)
prets_complets["echantillon"] = ech
prets_complets["defaut_covid"] = defaut_covid.astype("int8")   # 1 = défaut de la période COVID (3.c)
prets_complets.to_parquet(SORTIES / "prets_complets.parquet", index=False)

pd.DataFrame({
    "pos": pos.astype("int32"),                                       # quel prêt
    "mois_ref": d.astype("int32"),                                    # date d (numéro de mois)
    "anciennete": anciennete,
    "Y": Y,
    "sortie_concurrente": conc,
    "solde_theorique": solde,                                         # capital restant dû après la mensualité de d
    "mois_restants": mois_restants,                                   # mensualités restantes après d
}).to_parquet(SORTIES / "lignes_completes.parquet", index=False)

brut[["loan_identifier_"] + COLS_DTT].to_parquet(SORTIES / "variables_dtt_complet.parquet", index=False)
pmms.to_csv(EXTERNES / "pmms_mensuel.csv", sep=";", decimal=",")   # index = mois AAAAMM
print("8. Fichiers écrits : sorties/prets_complets.parquet, sorties/lignes_completes.parquet, "
      "sorties/variables_dtt_complet.parquet, sorties/controle_age_evenement.csv, "
      "sorties/controle_solde_theorique.csv, sorties/controle_defauts_par_mois.csv, "
      "donnees/externes/pmms_mensuel.csv")