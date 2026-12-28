"""Mesures d'évaluation (aucune ne nécessite de résumé de référence)."""
import itertools
import re

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from gold import FACETTES, PEPITES


def couverture(texte):
    """Part pondérée des pépites retrouvées (poids = nombre de sources)."""
    trouvees = {k: bool(re.search(p["motif"], texte, flags=re.I)) for k, p in PEPITES.items()}
    poids = {k: len(p["sources"]) for k, p in PEPITES.items()}
    score = sum(poids[k] for k, ok in trouvees.items() if ok) / sum(poids.values())
    return score, trouvees


def facettes(texte):
    """Pour chaque divergence annotée : variantes présentes et statut."""
    res = {}
    for k, f in FACETTES.items():
        var = [nom for nom, motif in f["variantes"].items() if re.search(motif, texte)]
        statut = "préservée" if len(var) >= 2 else ("masquée" if len(var) == 1 else "absente")
        res[k] = {"variantes": var, "statut": statut}
    return res


def sources_citees(texte):
    return sorted(set(re.findall(r"D\d", " ".join(re.findall(r"\[([^\]]+)\]", texte)))))


def redondance(X, indices):
    if len(indices) < 2:
        return 0.0, 0.0
    S = cosine_similarity(X[indices])
    paires = [S[i, j] for i, j in itertools.combinations(range(len(indices)), 2)]
    return float(max(paires)), float(np.mean(paires))


def fidelite(res, corpus):
    """Phrases extraites : présentes mot pour mot dans la source citée.
    Lignes générées : chaque valeur figure dans chacun des documents cités."""
    textes = {d["id"]: d["texte"] for d in corpus["documents"]}
    ph = res["phrases"]
    ok_ext = sum(ph[i]["texte"] in textes[ph[i]["doc"]] for i in res["indices"])
    n_ext = len(res["indices"])
    ok_gen = n_gen = 0
    for d in res.get("divergences", []):
        if not any(l.startswith(_libelle(d)) for l in res.get("lignes", [])):
            continue
        for v in d["valeurs"]:
            for doc in v["docs"]:
                n_gen += 1
                ok_gen += v["brut"] in textes[doc]
    return {"extraits_ok": ok_ext, "extraits": n_ext, "valeurs_ok": ok_gen, "valeurs": n_gen}


def _libelle(d):
    from msum import ligne_divergence
    return ligne_divergence(d).split(" :")[0]


def evaluer(res, corpus):
    t = res["texte"]
    cov, _ = couverture(t)
    fac = facettes(t)
    rmax, rmoy = redondance(res["X"], res["indices"])
    fid = fidelite(res, corpus)
    n_pres = sum(v["statut"] == "préservée" for v in fac.values())
    n_ment = sum(v["statut"] != "absente" for v in fac.values())
    return {
        "mots": len(t.split()),
        "couverture": round(cov, 3),
        "divergences_preservees": n_pres,
        "divergences_mentionnees": n_ment,
        "n_facettes": len(fac),
        "sources_citees": len(sources_citees(t)),
        "redondance_max": round(rmax, 3),
        "redondance_moy": round(rmoy, 3),
        "fidelite_extraits": f"{fid['extraits_ok']}/{fid['extraits']}",
        "fidelite_valeurs": f"{fid['valeurs_ok']}/{fid['valeurs']}",
        "temps_ms": round(res["temps_ms"], 1),
        "facettes": {k: v["statut"] for k, v in fac.items()},
        "variantes": {k: v["variantes"] for k, v in fac.items()},
    }
