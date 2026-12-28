"""Exécute toutes les expériences et écrit les résultats dans ../out/."""
import itertools, json, random, sys
import pandas as pd
from msum import charger_corpus, resumer, STRATEGIES, segmenter, extraire_faits, detecter_divergences, ligne_divergence
from evaluation import evaluer

CORPUS = charger_corpus("../data/corpus_seisme_al_haouz.json")
OUT = "../out/"
BUDGET = 150
lignes, resumes = [], {}

# E1 — configuration de référence
for s in STRATEGIES:
    r = resumer(CORPUS, s, BUDGET)
    e = evaluer(r, CORPUS)
    resumes[s] = {"texte": r["texte"], **e}
    lignes.append({"experience": "E1", "strategie": s, "budget": BUDGET, **{k: v for k, v in e.items() if k not in ("facettes", "variantes")}})
json.dump(resumes, open(OUT + "E1_resumes.json", "w"), ensure_ascii=False, indent=1)

# E2 — effet du budget
for b in (80, 120, 150, 200, 300):
    for s in STRATEGIES:
        e = evaluer(resumer(CORPUS, s, b), CORPUS)
        lignes.append({"experience": "E2", "strategie": s, "budget": b, **{k: v for k, v in e.items() if k not in ("facettes", "variantes")}})

# E3 — hyperparamètres (lambda de MMR, seuil de regroupement)
for lam in (0.3, 0.5, 0.7, 0.9):
    e = evaluer(resumer(CORPUS, "S1 Centroïde+MMR", BUDGET, lam=lam), CORPUS)
    lignes.append({"experience": "E3", "strategie": "S1 Centroïde+MMR", "budget": BUDGET, "param": f"lambda={lam}", **{k: v for k, v in e.items() if k not in ("facettes", "variantes")}})
for seuil in (0.7, 0.8, 0.85, 0.9, 0.95):
    for s in ("S2 Regroupement", "S3 Hybride"):
        r = resumer(CORPUS, s, BUDGET, seuil=seuil)
        e = evaluer(r, CORPUS)
        lignes.append({"experience": "E3", "strategie": s, "budget": BUDGET, "param": f"seuil={seuil}", **{k: v for k, v in e.items() if k not in ("facettes", "variantes")}})
for part in (0.25, 0.45, 0.65):
    e = evaluer(resumer(CORPUS, "S3 Hybride", BUDGET, part_divergences=part), CORPUS)
    lignes.append({"experience": "E3", "strategie": "S3 Hybride", "budget": BUDGET, "param": f"part={part}", **{k: v for k, v in e.items() if k not in ("facettes", "variantes")}})

pd.DataFrame(lignes).to_csv(OUT + "resultats.csv", index=False)

# E4 — sensibilité à l'ordre des documents (120 permutations)
ids = [d["id"] for d in CORPUS["documents"]]
ref = {s: set((p["doc"], p["pos"]) for p in [resumer(CORPUS, s, BUDGET)["phrases"][i] for i in resumer(CORPUS, s, BUDGET)["indices"]]) for s in STRATEGIES}
stab = []
for perm in itertools.permutations(ids):
    for s in STRATEGIES:
        r = resumer(CORPUS, s, BUDGET, ordre=list(perm))
        sel = set((r["phrases"][i]["doc"], r["phrases"][i]["pos"]) for i in r["indices"])
        jac = len(sel & ref[s]) / len(sel | ref[s]) if sel | ref[s] else 1
        e = evaluer(r, CORPUS)
        stab.append({"ordre": "".join(x[1] for x in perm), "strategie": s, "jaccard": jac,
                     "divergences_preservees": e["divergences_preservees"], "couverture": e["couverture"],
                     "sources_citees": e["sources_citees"]})
pd.DataFrame(stab).to_csv(OUT + "E4_ordre.csv", index=False)

# E5 — clé de regroupement des faits : avec / sans prédicat
ph = segmenter(CORPUS)
abl = {}
for mode in (True, False):
    divs = detecter_divergences(extraire_faits(ph, contexte_predicat=mode))
    abl["avec_predicat" if mode else "sans_predicat"] = [
        {"cle": d["cle"], "statut": d["statut"], "valeurs": [(v["brut"], sorted(v["docs"])) for v in d["valeurs"]]}
        for d in divs if len(d["docs"]) >= 2 or d["statut"] != "accord"]
json.dump(abl, open(OUT + "E5_ablation_predicat.json", "w"), ensure_ascii=False, indent=1)

# Faits extraits (pour l'audit manuel de l'extracteur)
faits = extraire_faits(ph)
pd.DataFrame([{"doc": f["doc"], "cle": f["cle"], "valeur": f["brut"], "phrase": ph[f["phrase"]]["texte"]} for f in faits]).to_csv(OUT + "faits_extraits.csv", index=False)
print("ok", len(lignes), "lignes ;", len(stab), "permutations×stratégies ;", len(faits), "faits")
