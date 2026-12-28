import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 11})
COUL = {"S0 Troncature": "#A3ACA6", "S1 Centroïde+MMR": "#D9A13B", "S2 Regroupement": "#C0603A", "S3 Hybride": "#0673A8"}

# Figure 2 : divergences préservées et couverture selon le budget
d = pd.read_csv("../out/resultats.csv")
e2 = d[d.experience == "E2"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for s, g in e2.groupby("strategie"):
    g = g.sort_values("budget")
    axes[0].plot(g.budget, g.divergences_preservees, "o-", color=COUL[s], label=s, lw=2)
    axes[1].plot(g.budget, g.couverture, "o-", color=COUL[s], label=s, lw=2)
axes[0].set_title("Divergences préservées (sur 8)", fontsize=11)
axes[1].set_title("Couverture pondérée des pépites", fontsize=11)
for ax in axes:
    ax.set_xlabel("Budget (mots)")
    ax.set_xticks([80, 120, 150, 200, 300])
    ax.grid(alpha=.3)
    ax.spines[["top", "right"]].set_visible(False); ax.set_facecolor("white")
axes[0].set_ylim(-0.3, 8)
axes[1].set_ylim(0, 0.5)
from matplotlib.ticker import FuncFormatter
axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.1f}".replace(".", ",")))
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
plt.tight_layout()
plt.savefig("../out/fig_budget.png", dpi=200)

# Figure 1 : architecture de la stratégie hybride
fig, ax = plt.subplots(figsize=(12.5, 5.4))
ax.set_xlim(0, 134); ax.set_ylim(0, 54); ax.axis("off")
def boite(x, y, w, h, titre, sous, fond, bord):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fond, ec=bord, lw=1.6))
    ax.text(x + w / 2, y + h - 2.4, titre, ha="center", va="top", fontsize=10.5, weight="bold", color="#1F2933")
    ax.text(x + w / 2, y + h - 6.6, sous, ha="center", va="top", fontsize=8.4, color="#3E4C59", linespacing=1.4)
def fleche(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#52606D"))
boite(1, 18, 19, 17, "Corpus", "5 documents datés\nD1 … D5\nJSON + métadonnées", "#F4F7F9", "#0B2E46")
boite(25, 18, 21, 17, "Prétraitement", "segmentation Punkt\nnormalisation\nTF-IDF (1-2 grammes)\nfiltre anaphorique", "#F4F7F9", "#7A8C99")
boite(52, 32, 24, 17, "Regroupement", "CAH cosinus\nlien moyen, seuil 0,85\ngroupes classés par\nnombre de sources", "#E4EFF6", "#0673A8")
boite(52, 4, 24, 19, "Faits chiffrés", "nombre ↔ type de quantité\nancre d'événement (année)\nstatut : accord, précision,\névolution, désaccord", "#F8E8E0", "#C0603A")
boite(82, 32, 24, 17, "Sélection", "un représentant par groupe\nmulti-source → communs\nmono-source → compléments\nbudget B partagé", "#E4EFF6", "#0673A8")
boite(82, 4, 24, 19, "Gabarit", "une ligne par divergence\nvaleurs + [sources]\n+ date si bilan évolutif\n≤ 45 % du budget", "#F8E8E0", "#C0603A")
boite(112, 14, 21, 25, "Résumé", "Points communs\n[Dk ; voir aussi …]\n\nDivergences\n\nCompléments", "#F4F7F9", "#0B2E46")
fleche(20.6, 26.5, 24.4, 26.5)
fleche(46.6, 29, 51.4, 40); fleche(46.6, 24, 51.4, 14)
fleche(76.6, 40.5, 81.4, 40.5); fleche(76.6, 13.5, 81.4, 13.5)
fleche(106.6, 40.5, 111.4, 33); fleche(106.6, 13.5, 111.4, 20)
ax.text(79, 52.3, "Voie extractive (commune à S2 et S3)", ha="center", fontsize=9, color="#0673A8", style="italic")
ax.text(79, 0.6, "Voie des divergences (propre à S3)", ha="center", fontsize=9, color="#C0603A", style="italic")
plt.savefig("../out/fig_architecture.png", dpi=200, bbox_inches="tight")
print("ok")
