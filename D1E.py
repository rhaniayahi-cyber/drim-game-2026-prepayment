import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
df=pd.read_csv("sorties/bloc4/D1e_mesures_trois_modeles.csv",sep=";",decimal=",",encoding="utf-8-sig")
h=df[df.echantillon=="hors temps"].copy(); h.index=h.modele.str.split(" ").str[0]
order=["régression","hybride","LightGBM"]
auc=[h.loc[k,"auc"] for k in order]; po=[h.loc[k,"prevu_sur_observe"] for k in order]
cols=["#9AA0A6","#2E9E5B","#9AA0A6"]
fr=lambda v,n=2: f"{v:.{n}f}".replace(".",",")
plt.rcParams["font.family"]="DejaVu Sans"
fig,ax=plt.subplots(2,1,figsize=(6,7.4),dpi=200)
for a in ax:
    for s in("top","right"): a.spines[s].set_visible(False)
    a.tick_params(labelsize=11)
a=ax[0]
b=a.bar(order,auc,color=cols,width=.55,zorder=3)
a.axhline(.5,color="#333",ls="--",lw=1.2,zorder=4)
a.text(.5,.512,"hasard\n(0,5)",ha="center",va="bottom",fontsize=8.5,color="#333",zorder=5)
a.set_ylim(0,.75); a.set_title("Classer les prêts",loc="left",fontweight="bold",fontsize=13)
a.set_ylabel("AUC hors temps")
for r,v in zip(b,auc): a.text(r.get_x()+r.get_width()/2,v+.015,fr(v,3),ha="center",fontsize=11,fontweight="bold")
a=ax[1]
a.axhspan(.8,1.25,color="#E3E5E8",zorder=0)
a.text(1,1.45,"zone grise : bande correcte\n0,80 – 1,25",ha="center",va="bottom",fontsize=8.5,color="#555")
b=a.bar(order,po,color=cols,width=.55,zorder=3)
a.axhline(1,color="#333",ls="--",lw=1,zorder=4)
a.set_ylim(0,1.7); a.set_title("Prévoir le bon niveau",loc="left",fontweight="bold",fontsize=13)
a.set_ylabel("prévu / observé hors temps")
for r,v in zip(b,po): a.text(r.get_x()+r.get_width()/2,v+.03,fr(v),ha="center",fontsize=11,fontweight="bold")
fig.text(.5,.015,"Mesures sur 2022-2025, une période jamais utilisée pour construire les modèles.",ha="center",fontsize=9,color="#444")
from matplotlib.ticker import FuncFormatter
for a in ax: a.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:.1f}".replace(".",",")))
fig.tight_layout(rect=(0,.04,1,1))
fig.savefig("sorties/bloc4/graphique_1_trois_modeles.png",facecolor="white")