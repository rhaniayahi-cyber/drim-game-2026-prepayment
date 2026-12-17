# DRIM Game 2026 (Deloitte) : remboursements anticipés de crédits immobiliers et IFRS 9

**Quelle est la probabilité qu'un prêt immobilier en vie soit remboursé par anticipation dans les 12 mois, et quel impact sur les pertes de crédit attendues ?**

Challenge Deloitte sur un extrait du Freddie Mac Single-Family Loan-Level Dataset (prêts américains à taux fixe). Projet d'équipe, Master 2 Finance, parcours Modélisation Financière (AMSE / Centrale Méditerranée), présenté au jury Deloitte en décembre 2026.

## Les données

- **812 490 prêts**, suivis de 2010 à mars 2026
- Une ligne par prêt et par mois où il est en vie : **36 963 967 lignes, 750 854 prêts**
- Variable cible Y = 1 si le prêt est remboursé par anticipation dans les 12 mois suivants : **13,2 % des lignes**
- Séries externes ajoutées par date et par État : taux hypothécaire PMMS, Treasury 10 ans, prix immobiliers (FHFA), chômage (BLS)
- Les variables qui décrivent la sortie du prêt servent uniquement à construire Y, jamais à prédire.

## Démarche : un script par bloc

| Script | Bloc | Contenu |
|---|---|---|
| `01_donnees.py` | Données | Contrôles, variable Y, solde théorique (tableau d'amortissement), séries externes |
| `02_bloc1_descriptif.py` | 1. Analyse descriptive | Taux standardisés, incidence cumulée (Aalen-Johansen), effet COVID, remboursements partiels |
| `03_bloc2_taux.py` | 2. Le taux | Écart entre le taux du prêt et le taux de marché, non-linéarités, réactions différées, « burnout » |
| `04_bloc3_credit.py` | 3. Le profil de crédit | FICO, LTV, DTI, type de prêt, chômage : régression logistique et LightGBM, SHAP |
| `05_bloc4_composite.py` | 4. Modèle composite | Modèle hybride, 18 classes de risque, segmentation, modèle de défaut, IFRS 9 et ALM |

`cadre.py` regroupe les paramètres communs et `regles.py` les règles de validation ; `figures_presentation.py` et `D1E.py` produisent les graphiques de la présentation.

**Validation :** apprentissage sur 70 % des prêts (2010-2020), test sur les 30 % restants, puis **hors temps sur 2022-2025**, une période jamais utilisée pour construire les modèles. Mesures : AUC, Gini, calibration, Brier, stabilité par année.

## Principaux résultats

![Comparaison des trois modèles](figures/graphique_1_trois_modeles.png)

| Modèle | AUC (test) | AUC (hors temps) | Prévu / observé (hors temps) |
|---|---|---|---|
| Régression logistique | 0,668 | 0,530 | 1,17 |
| LightGBM | 0,700 | 0,631 | 1,46 |
| **Hybride** (régression + corrections guidées par le LightGBM) | 0,672 | 0,545 | **1,15** |

- Le **LightGBM classe le mieux** les prêts, mais **surestime fortement** les remboursements hors temps (+46 %).
- Le **modèle hybride** garde la régression, interprétable, et corrige 23 profils sur 48 là où les deux modèles divergent : c'est **le mieux calibré**. Il sert à construire **18 classes de risque** de remboursement anticipé.
- Le pouvoir de classement baisse nettement en 2022-2025 : la hausse brutale des taux a changé le comportement des emprunteurs.

**Impact IFRS 9** (portefeuille de 309 875 prêts en mars 2025, modèle hybride) : avec un taux de marché inchangé, les pertes de crédit attendues sur la durée de vie atteignent environ **113 M$**. Elles tombent à 93 M$ si les taux baissent d'un point, et montent à 127 M$ s'ils augmentent d'un point. Quand les taux montent, les emprunteurs remboursent moins vite, les prêts vivent plus longtemps et le risque de défaut s'accumule.

| Le taux de remboursement selon l'ancienneté | Ce qui pousse au remboursement (SHAP) |
|---|---|
| ![](figures/F1b_taux_Y_anciennete.png) | ![](figures/C7_figure_shap.png) |

## Limites

- Le modèle est appris sur une période de taux bas (2010-2020) et testé sur une période de taux hauts : les résultats hors temps montrent la difficulté à extrapoler.
- Le solde théorique ignore les remboursements partiels (un tiers des prêts remboursés en ont fait).
- Près de la moitié des défauts tombent pendant le COVID (avril 2020 à juin 2021) : ces fenêtres sont retirées du modèle de défaut.

## Lancer le code

```bash
pip install -r requirements.txt
python 01_donnees.py   # puis 02, 03, 04 et 05 dans l'ordre
```

Les données ne sont pas incluses : voir [`donnees/README.md`](donnees/README.md).
