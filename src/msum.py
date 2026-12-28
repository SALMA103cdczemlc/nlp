"""Résumé multi-documents qui préserve les divergences entre sources.

Quatre stratégies, toutes exécutables sur CPU sans modèle neuronal :
  S0  concaténation puis troncature (référence naïve)
  S1  extraction multi-source : centroïde + MMR
  S2  regroupement thématique : classification hiérarchique des phrases
  S3  hybride : regroupement + extraction de faits chiffrés + gabarit de divergences
"""
import json
import re
import time
from collections import defaultdict

import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import PunktTokenizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------
# 1. Corpus et prétraitement
# ----------------------------------------------------------------------------
MOIS = {"01": "janv.", "02": "févr.", "03": "mars", "04": "avr.", "05": "mai", "06": "juin",
        "07": "juil.", "08": "août", "09": "sept.", "10": "oct.", "11": "nov.", "12": "déc."}

_punkt = PunktTokenizer("french")
_punkt._params.abbrev_types.update({"m", "mm", "mme", "dr", "pr", "st", "env", "al", "cf"})
MOTS_VIDES = set(stopwords.words("french")) | {"a", "selon", "plus", "cette", "ce", "ces"}


def charger_corpus(chemin):
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


def date_doc(doc):
    """Date utilisable pour l'ordre chronologique (bilan arrêté pour D5)."""
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", doc["date_publication"])
    if doc["id"] == "D5":            # bilan cité daté du 27 septembre 2023
        return "2023-09-27"
    return m.group(0) if m else "9999-99-99"


def date_courte(iso):
    a, m, j = iso.split("-")
    return f"{int(j)} {MOIS[m]}"


def normaliser(phrase):
    mots = re.findall(r"\w+", phrase.lower())
    return " ".join(m for m in mots if m not in MOTS_VIDES and not m.isdigit())


def segmenter(corpus, ordre=None):
    """Liste de phrases : dict(doc, pos, texte, norm). Paragraphe puis Punkt."""
    docs = corpus["documents"]
    if ordre is not None:
        index = {d["id"]: d for d in docs}
        docs = [index[i] for i in ordre]
    phrases = []
    for d in docs:
        pos = 0
        for para in d["texte"].split("\n"):
            for p in _punkt.tokenize(para):
                p = p.strip()
                if len(p.split()) < 5:
                    continue
                phrases.append({"doc": d["id"], "pos": pos, "texte": p,
                                "norm": normaliser(p), "date": date_doc(d)})
                pos += 1
    return phrases


ANAPHORE = re.compile(r"^(Il|Elle|Ils|Elles|Ce|Cette|Ces|Celui|Celle|Cela|Ceux)\b")


def candidate(p):
    """Une phrase qui commence par un pronom de reprise est illisible hors contexte."""
    return not ANAPHORE.match(p["texte"])


def nb_mots(t):
    return len(t.split())


def representer(phrases):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X = vec.fit_transform([p["norm"] for p in phrases])
    return X, vec


# ----------------------------------------------------------------------------
# 2. Sélection sous budget (même logique que la section 3.1 du TP)
# ----------------------------------------------------------------------------
def selection_budget(phrases, classement, budget, deja=0):
    retenues, total = [], deja
    for i in classement:
        n = nb_mots(phrases[i]["texte"])
        if retenues and total + n > 1.1 * budget:
            continue
        if not retenues and total + n > 1.1 * budget and deja > 0:
            continue
        retenues.append(i)
        total += n
        if total >= 0.9 * budget:
            break
    return retenues


def ordonner(phrases, indices):
    """Ordre de restitution : chronologique par document, puis position."""
    return sorted(indices, key=lambda i: (phrases[i]["date"], phrases[i]["doc"], phrases[i]["pos"]))


def rendre(phrases, indices):
    return " ".join(f"{phrases[i]['texte']} [{phrases[i]['doc']}]" for i in indices)


# ----------------------------------------------------------------------------
# 3. Stratégies
# ----------------------------------------------------------------------------
def s0_troncature(phrases, budget, **_):
    """Concaténation des documents dans l'ordre fourni, puis troncature."""
    indices, total = [], 0
    for i, p in enumerate(phrases):
        n = nb_mots(p["texte"])
        if total + n > 1.1 * budget:
            break
        indices.append(i)
        total += n
    return {"indices": indices, "texte": rendre(phrases, indices)}


def s1_mmr(phrases, budget, X=None, lam=0.7, **_):
    """Centroïde + Maximal Marginal Relevance (Carbonell et Goldstein, 1998)."""
    centroide = np.asarray(X.mean(axis=0))
    pertinence = cosine_similarity(X, centroide).ravel()
    S = cosine_similarity(X)
    choisies, total = [], 0
    candidats = [i for i in range(len(phrases)) if candidate(phrases[i])]
    while candidats:
        if choisies:
            red = S[np.ix_(candidats, choisies)].max(axis=1)
        else:
            red = np.zeros(len(candidats))
        score = lam * pertinence[candidats] - (1 - lam) * red
        j = candidats[int(np.argmax(score))]
        candidats.remove(j)
        n = nb_mots(phrases[j]["texte"])
        if choisies and total + n > 1.1 * budget:
            continue
        choisies.append(j)
        total += n
        if total >= 0.9 * budget:
            break
    indices = ordonner(phrases, choisies)
    return {"indices": indices, "texte": rendre(phrases, indices)}


def regrouper(X, seuil):
    """Classification ascendante hiérarchique, lien moyen, distance cosinus."""
    cah = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                  distance_threshold=seuil)
    return cah.fit_predict(X.toarray())


def classer_groupes(phrases, X, etiquettes):
    """Groupes triés par nombre de sources, taille, puis centralité moyenne."""
    centroide = np.asarray(X.mean(axis=0))
    centr = cosine_similarity(X, centroide).ravel()
    groupes = defaultdict(list)
    for i, g in enumerate(etiquettes):
        groupes[g].append(i)
    infos = []
    for g, membres in groupes.items():
        sources = sorted({phrases[i]["doc"] for i in membres})
        cg = np.asarray(X[membres].mean(axis=0))
        lisibles = [i for i in membres if candidate(phrases[i])]
        if not lisibles:
            continue
        # représentant : proche du centre du groupe ET du thème général du corpus
        rep = max(lisibles, key=lambda i: (cosine_similarity(X[i], cg)[0, 0] + centr[i], -phrases[i]["pos"]))
        infos.append({"groupe": int(g), "membres": membres, "sources": sources,
                      "representant": rep, "centralite": float(centr[membres].mean())})
    infos.sort(key=lambda d: (-len(d["sources"]), -len(d["membres"]), -d["centralite"]))
    return infos


def s2_groupes(phrases, budget, X=None, seuil=0.85, **_):
    etiq = regrouper(X, seuil)
    infos = classer_groupes(phrases, X, etiq)
    classement = [g["representant"] for g in infos]
    indices = ordonner(phrases, selection_budget(phrases, classement, budget))
    return {"indices": indices, "texte": rendre(phrases, indices),
            "n_groupes": len(infos), "groupes": infos}


# ---------------------- extraction de faits chiffrés ------------------------
NOMBRE = r"\d{1,3}(?:[ .\u202f\u00a0]\d{3})+|\d+(?:,\d+)?"
INTERVALLE = rf"(?:entre\s+)?({NOMBRE})\s*(?:à|et)\s*({NOMBRE})"
MOIS_LONGS = r"janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"
FENETRE = 60

# Lexique des types de quantités, du plus spécifique au plus général :
# (clé, déclencheur, unité exigée juste après le nombre, plage plausible, multi)
# « multi » : la clé accepte plusieurs nombres par déclencheur (ex. deux
# estimations de profondeur dans la même phrase).
TYPES = [
    ("répliques_magnitude", r"répliques?\b[^.]{0,40}(?:magnitude|\bMw\b)", None, (1, 10), True),
    ("magnitude", r"magnitude|\bMw\b", None, (2, 10), False),
    ("sans_abri", r"sans-abri", None, (1, 1e8), False),
    ("personnes_touchées", r"personnes ont été touchées|personnes touchées", None, (1, 1e8), False),
    ("enfants_touchés", r"enfants\s+ont été touchés|enfants touchés", None, (1, 1e8), False),
    ("morts", r"\bmorts?\b|\bdécès\b|\btués?\b|\bvictimes\b", None, (1, 1e7), False),
    ("blessés", r"\bblessés\b", None, (1, 1e7), False),
    ("profondeur", r"profondeur", r"km", (0, 700), True),
    ("distance_marrakech", r"au sud-ouest de Marrakech", r"km", (1, 1000), False),
]
SYNONYMES_NAIFS = {"sans_abri": "personnes", "personnes_touchées": "personnes"}
ANNEE = re.compile(r"\b(1[5-9]\d\d|20[01]\d|202[0-24-9])\b")
STOP_LIEUX = {"Le", "La", "Les", "Il", "Ce", "Cette", "Selon", "Maroc", "Dans", "Depuis", "En",
              "Concernant", "Auparavant", "Mw", "USGS", "CSEM", "Haut", "Atlas", "Nord", "Europe"}


def en_float(s):
    s = re.sub(r"[ .\u202f\u00a0](?=\d{3}\b)", "", s)
    return float(s.replace(",", "."))


def lieux_annees(phrases):
    """Associe un lieu à une année quand ils co-occurrent seuls dans une phrase
    (ex. « séisme de 1960 à Agadir ») : sert à rattacher les phrases suivantes."""
    carte, actuels = {}, set()
    for p in phrases:
        annees = [a for a in ANNEE.findall(p["texte"]) if a != "2023"]
        lieux = [l for l in re.findall(r"\b([A-Z][a-zéèïë]{3,})\b", p["texte"]) if l not in STOP_LIEUX]
        if not annees and ("2023" in p["texte"] or "8 septembre" in p["texte"]):
            actuels.update(lieux)          # lieux cités explicitement pour l'événement de 2023
        elif len(set(annees)) == 1:
            for lieu in lieux:
                carte.setdefault(lieu, annees[0])
    return {l: a for l, a in carte.items() if l not in actuels}


def evenement(phrase, carte):
    """Ancre d'événement : année(s) autre(s) que 2023, sinon lieu associé à une année."""
    annees = sorted({a for a in ANNEE.findall(phrase) if a != "2023"})
    if annees:
        return "+".join(annees)
    if "2023" not in phrase and "8 septembre" not in phrase:
        for lieu in re.findall(r"\b([A-Z][a-zéèïë]+)\b", phrase):
            if lieu in carte:
                return carte[lieu]
    return "2023"


def nombres_de(t):
    """Nombres et intervalles d'une phrase, hors dates, années, pourcentages et seuils."""
    trouves = []
    for m in re.finditer(INTERVALLE, t):
        trouves.append((m.start(), m.end(), (en_float(m.group(1)), en_float(m.group(2))), m.group(0)))
    occupe = [(a, b) for a, b, _, _ in trouves]
    for m in re.finditer(NOMBRE, t):
        if any(a <= m.start() < b for a, b in occupe):
            continue
        trouves.append((m.start(), m.end(), (en_float(m.group(0)),) * 2, m.group(0)))
    garde = []
    for a, b, val, brut in trouves:
        apres = t[b:b + 14]
        if re.match(rf"\s*({MOIS_LONGS})", apres):          # date
            continue
        if re.match(r"\s*%", apres) or re.match(r"\s*ou plus", apres):
            continue
        if re.fullmatch(r"\d{4}", brut.strip()) and 1500 <= val[0] <= 2100:
            continue                                         # année
        garde.append((a, b, val, brut.strip()))
    return garde


def extraire_faits(phrases, contexte_predicat=True):
    """Chaque nombre est rattaché au type de quantité dont le déclencheur est
    le plus proche (même phrase, fenêtre de 60 caractères) ; à distance égale,
    le type le plus spécifique l'emporte."""
    carte = lieux_annees(phrases)
    faits = []
    for idx, p in enumerate(phrases):
        t = p["texte"]
        ev = evenement(t, carte)
        for a, b, val, brut in nombres_de(t):
            meilleur = None
            for rang, (cle, motif, unite, (lo, hi), multi) in enumerate(TYPES):
                if unite and not re.match(rf"\s*{unite}\b", t[b:b + 6]):
                    continue
                if not (lo <= val[0] <= hi):
                    continue
                for d in re.finditer(motif, t):
                    dist = a - d.end() if a >= d.end() else d.start() - b
                    if dist < 0 or dist > (2 * FENETRE if multi else FENETRE):
                        continue
                    cand = (dist, rang, cle)
                    if meilleur is None or cand < meilleur:
                        meilleur = cand
            if meilleur:
                cle = meilleur[2]
                if not contexte_predicat:
                    cle = SYNONYMES_NAIFS.get(cle, cle)
                faits.append({"phrase": idx, "doc": p["doc"], "date": p["date"],
                              "cle": f"{cle}|{ev}", "valeur": val, "brut": brut})
    return faits


COMPTAGES = {"morts", "blessés"}


def tolerance(base):
    if base in ("magnitude", "répliques_magnitude"):
        return ("abs", 0.05)
    if base in ("distance_marrakech", "profondeur"):
        return ("rel", 0.03)
    return ("rel", 0.0)


def proches(v1, v2, base):
    """Deux valeurs ponctuelles égales à la tolérance près."""
    mode, tol = tolerance(base)
    x, y = v1[0], v2[0]
    if v1[0] != v1[1] or v2[0] != v2[1]:
        return v1 == v2
    return abs(x - y) <= (tol if mode == "abs" else tol * max(x, y))


def chevauchent(v1, v2, base):
    mode, tol = tolerance(base)
    marge = tol if mode == "abs" else tol * max(v1[1], v2[1])
    return not (v1[1] + marge < v2[0] or v2[1] + marge < v1[0])


def detecter_divergences(faits):
    """Pour chaque clé : valeurs par source et statut
    accord / compatible / précision / évolution / désaccord."""
    par_cle = defaultdict(list)
    for f in faits:
        par_cle[f["cle"]].append(f)
    resultats = []
    for cle, fs in par_cle.items():
        base = cle.split("|")[0]
        docs = sorted({f["doc"] for f in fs})
        valeurs = []
        for f in fs:
            v = next((v for v in valeurs if v["valeur"] == f["valeur"]), None)
            if v is None:
                v = {"valeur": f["valeur"], "brut": f["brut"], "docs": set(), "date": f["date"]}
                valeurs.append(v)
            v["docs"].add(f["doc"])
            v["date"] = min(v["date"], f["date"])
        paires = [(a, b) for i, a in enumerate(valeurs) for b in valeurs[i + 1:]]
        if len(valeurs) < 2:
            statut = "accord"
        elif all(proches(a["valeur"], b["valeur"], base) for a, b in paires):
            statut = "compatible"
        elif base in COMPTAGES and cle.endswith("|2023") and len({v["date"] for v in valeurs}) > 1:
            ordre = sorted(valeurs, key=lambda v: (v["date"], v["valeur"][0]))
            croissant = all(ordre[k]["valeur"][0] <= ordre[k + 1]["valeur"][0] for k in range(len(ordre) - 1))
            statut = "évolution" if croissant else "désaccord"
        elif all(chevauchent(a["valeur"], b["valeur"], base) for a, b in paires):
            statut = "précision"
        else:
            statut = "désaccord"
        resultats.append({"cle": cle, "statut": statut, "valeurs": valeurs, "docs": docs})
    return resultats


LIBELLES = {"magnitude": "Magnitude", "morts": "Morts", "blessés": "Blessés",
            "profondeur": "Profondeur", "distance_marrakech": "Distance à Marrakech",
            "enfants_touchés": "Enfants touchés", "personnes_touchées": "Personnes touchées",
            "sans_abri": "Sans-abri", "répliques_magnitude": "Répliques (magnitude)",
            "personnes": "Personnes"}


def ligne_divergence(d):
    base, ev = d["cle"].split("|")
    nom = LIBELLES.get(base, base) + ("" if ev == "2023" else f" (séisme de {ev})")
    morceaux = []
    for v in sorted(d["valeurs"], key=lambda v: (v["date"], v["valeur"][0])):
        sources = ", ".join(sorted(v["docs"]))
        quand = f", {date_courte(v['date'])}" if d["statut"] == "évolution" else ""
        morceaux.append(f"{v['brut']}{UNITES.get(base, '')} [{sources}{quand}]")
    etiquette = {"évolution": "bilan évolutif", "désaccord": "sources en désaccord",
                 "précision": "estimations de précision différente",
                 "compatible": "valeurs proches"}[d["statut"]]
    return f"{nom} ({etiquette}) : " + " ; ".join(morceaux) + "."


UNITES = {"profondeur": " km", "distance_marrakech": " km"}
PRIORITE = {"désaccord": 0, "évolution": 1, "précision": 2, "compatible": 3}


def s3_hybride(phrases, budget, X=None, seuil=0.85, part_divergences=0.45,
               signaler_compatibles=False, contexte_predicat=True, **_):
    """Bloc « Divergences » généré par gabarit + extraits des groupes multi-sources."""
    faits = extraire_faits(phrases, contexte_predicat=contexte_predicat)
    divs = [d for d in detecter_divergences(faits) if d["statut"] != "accord"
            and (signaler_compatibles or d["statut"] != "compatible")
            and len(d["docs"]) >= 1]
    divs.sort(key=lambda d: (PRIORITE[d["statut"]], -len(d["docs"]), d["cle"]))
    lignes, mots_div = [], 0
    for d in divs:
        l = ligne_divergence(d)
        if mots_div + nb_mots(l) > part_divergences * budget * 1.1:
            continue
        lignes.append(l)
        mots_div += nb_mots(l)
    etiq = regrouper(X, seuil)
    infos = classer_groupes(phrases, X, etiq)
    communs = [g["representant"] for g in infos if len(g["sources"]) >= 2]
    appui = {g["representant"]: [s for s in g["sources"] if s != phrases[g["representant"]]["doc"]]
             for g in infos}
    complements = [g["representant"] for g in infos if len(g["sources"]) == 1]
    reste = budget - mots_div
    choix = selection_budget(phrases, communs + complements, reste)
    choix_c = [i for i in choix if i in communs]
    choix_k = [i for i in choix if i not in communs]
    texte = ""
    if choix_c:
        texte += "Points communs : " + " ".join(
            f"{phrases[i]['texte']} [{phrases[i]['doc']} ; voir aussi {', '.join(appui[i])}]"
            for i in ordonner(phrases, choix_c)) + " "
    if lignes:
        texte += "Divergences : " + " ".join(lignes) + " "
    if choix_k:
        texte += "Compléments : " + rendre(phrases, ordonner(phrases, choix_k))
    rattachements = [{"phrase": phrases[i]["texte"], "doc": phrases[i]["doc"], "appui": appui[i],
                      "membres": [(phrases[j]["doc"], phrases[j]["texte"]) for g in infos if g["representant"] == i
                                  for j in g["membres"] if phrases[j]["doc"] != phrases[i]["doc"]]}
                     for i in choix_c]
    return {"indices": ordonner(phrases, choix), "texte": texte.strip(), "faits": faits,
            "rattachements": rattachements,
            "divergences": divs, "lignes": lignes}


STRATEGIES = {
    "S0 Troncature": s0_troncature,
    "S1 Centroïde+MMR": s1_mmr,
    "S2 Regroupement": s2_groupes,
    "S3 Hybride": s3_hybride,
}


def resumer(corpus, strategie, budget=150, ordre=None, **params):
    phrases = segmenter(corpus, ordre)
    X, _ = representer(phrases)
    t0 = time.perf_counter()
    res = STRATEGIES[strategie](phrases, budget, X=X, **params)
    res["temps_ms"] = 1000 * (time.perf_counter() - t0)
    res["phrases"] = phrases
    res["X"] = X
    return res
