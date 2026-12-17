"""Figures au format du PowerPoint (16/9, gros caractères, légende sous les graphiques).

Utilisé par 04_bloc3_credit.py (figure C14 « années »). Se lance aussi seul, sans refaire le bloc 3 :
    python3 figures_presentation.py
Il relit alors sorties/bloc3/C14c_par_annee.csv et C13a_choix_du_modele.csv et redessine la figure.
"""
import matplotlib.pyplot as plt
import pandas as pd

from cadre import (SORTIES, BORNES_NIVEAU, ENCRE, ENCRE_2, GRILLE, BLEU, ORANGE, VERT, JAUNE, BLEUS,
                   style_figures)

# Noms courts pour la légende (les noms complets restent dans les tableaux).
# Une couleur par modèle, les mêmes que dans les autres figures du bloc 3 ; le benchmark en gris pointillé.
MODELES_COURTS = [
    ("benchmark", "Benchmark (ancienneté seule)", ENCRE_2),
    ("référence du bloc 2", "Référence du bloc 2", BLEU),
    ("challenger du bloc 2", "Challenger du bloc 2 (LightGBM)", ORANGE),
    ("régression de base", "Régression de base du bloc 3", BLEUS[0]),
    ("régression profil (bloc 3, effets seuls)", "Régression profil", VERT),
    ("régression profil (bloc 3, avec interactions)", "Régression profil + interactions", JAUNE),
    ("LightGBM profil", "LightGBM profil", BLEUS[4]),
]
ANNEE_MISE = 2021


def style_du_modele(nom):
    """Nom court et couleur d'un modèle, d'après le début de son nom complet."""
    for debut, court, couleur in MODELES_COURTS:
        if nom.startswith(debut):
            return court, couleur
    return nom, ENCRE_2


def figure_annees(c14c, retenu, chemin):
    """AUC et prévu / observé, année par année, pour chaque modèle ; le modèle retenu ressort en trait épais."""
    noms = [n for debut, _, _ in MODELES_COURTS for n in c14c["modele"].unique() if n.startswith(debut)]
    noms = sorted(set(noms), key=lambda n: (n == retenu, noms.index(n)))      # le retenu dessiné en dernier
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.6))
    poignees = {}
    for nom in noms:
        court, couleur = style_du_modele(nom)
        est_retenu = nom == retenu
        reglage = dict(color=couleur, marker="o",
                       linestyle=":" if nom.startswith("benchmark") else "-",
                       linewidth=3.4 if est_retenu else 1.6, markersize=7 if est_retenu else 4,
                       alpha=1 if est_retenu else 0.55, zorder=5 if est_retenu else 2)
        dm = c14c[c14c["modele"] == nom]
        for ech in ("test", "hors temps"):              # pas de trait à travers l'année mise de côté
            de = dm[dm["echantillon"] == ech].sort_values("annee")
            ligne, = axes[0].plot(de["annee"], de["auc"], **reglage)
            axes[1].plot(de["annee"], de["prevu_sur_observe"], **reglage)
        poignees[nom] = (ligne, court + ("  — retenu" if est_retenu else ""))

    for ax in axes:
        ax.axvspan(ANNEE_MISE - 0.5, ANNEE_MISE + 0.5, color=GRILLE, linewidth=0, zorder=0)
        ax.grid(axis="y", color=GRILLE, linewidth=0.8)
        ax.grid(axis="x", visible=False)
        ax.set_xticks([2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024])
        ax.tick_params(labelsize=12)
        haut = ax.get_xaxis_transform()
        ax.text(2015, 1.01, "Test", transform=haut, ha="center", va="bottom", fontsize=12, color=ENCRE_2)
        ax.text(2023.5, 1.01, "Hors temps", transform=haut, ha="center", va="bottom", fontsize=12, color=ENCRE_2)
    axes[0].axhline(0.5, color=ENCRE_2, linewidth=1, linestyle="--", zorder=1)
    axes[0].text(2010, 0.5, " hasard", va="bottom", fontsize=11, color=ENCRE_2)
    axes[0].set_title("Pouvoir de classement (AUC)", loc="left", fontsize=16, color=ENCRE, pad=28)
    axes[1].axhspan(*BORNES_NIVEAU, color=VERT, alpha=0.10, linewidth=0, zorder=0)
    axes[1].axhline(1, color=ENCRE_2, linewidth=1, linestyle="--", zorder=1)
    axes[1].text(2010, BORNES_NIVEAU[0], " niveau correct", va="bottom", fontsize=11, color=ENCRE_2)
    axes[1].set_title("Taux prévu / taux observé (1 = juste)", loc="left", fontsize=16, color=ENCRE, pad=28)

    lignes, textes = zip(*(poignees[n] for n in noms[::-1]))                 # le retenu en tête de légende
    fig.legend(lignes, textes, loc="lower center", ncol=4, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, 0.04), handlelength=2.5, columnspacing=1.8)
    fig.text(0.01, 0.005, "Source : Freddie Mac (extrait Deloitte), FHFA, BLS, PMMS. 2021 (gris) non utilisée. "
             "Bande verte : niveau correct [0,80 ; 1,25].", fontsize=10, color=ENCRE_2)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=4)
    fig.savefig(chemin, dpi=200)
    plt.close(fig)


def lire_csv(chemin):
    return pd.read_csv(chemin, sep=";", decimal=",", encoding="utf-8-sig")


if __name__ == "__main__":
    style_figures()
    dossier = SORTIES / "bloc3"
    c14c = lire_csv(dossier / "C14c_par_annee.csv")
    retenu = lire_csv(dossier / "C13a_choix_du_modele.csv").iloc[0, 0]
    figure_annees(c14c, retenu, dossier / "C14_figure_annees.png")
    print(f"Modèle retenu : {retenu}\n-> sorties/bloc3/C14_figure_annees.png")
