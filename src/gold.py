"""Annotation de référence du corpus « Séisme d'Al Haouz ».

Établie à la main par relecture des cinq documents, AVANT l'exécution des
méthodes. Elle sert à l'évaluation et n'est jamais lue par les méthodes.

- FACETTES : points sur lesquels les sources divergent. Chaque variante est
  une expression régulière ; une facette est « préservée » dans un résumé si
  au moins deux variantes distinctes y figurent.
- PEPITES : unités d'information communes ou complémentaires ; le poids est
  le nombre de sources qui les portent.
"""

FACETTES = {
    "G1_magnitude": {
        "libelle": "Magnitude du choc principal",
        "type": "précision",
        "sources": {"D1": "6,8", "D2": "6,8", "D3": "6,8 (USGS)", "D4": "6,8", "D5": "Mw 6,7 à 6,9"},
        "variantes": {"6,8": r"\b6[,.]8\b", "6,7 à 6,9": r"6[,.]7\s*à\s*6[,.]9"},
    },
    "G3_profondeur": {
        "libelle": "Profondeur du foyer",
        "type": "désaccord",
        "sources": {"D3": "11,6 km (CSEM) / 26 km (USGS)", "D5": "12 à 24 km"},
        "variantes": {"11,6 km": r"11[,.]6", "26 km": r"\b26\s*km", "12 à 24 km": r"12\s*à\s*24"},
    },
    "G4_morts": {
        "libelle": "Bilan des morts",
        "type": "évolution",
        "sources": {"D1": "au moins 820 (minuit) ; plus d'un millier (9 sept.)",
                    "D2": "2 600 (11 sept.)", "D5": "2 960 (27 sept.)"},
        "variantes": {"820": r"\b820\b", "millier": r"millier de morts",
                      "2 600": r"\b2[ .\u202f]?600\b", "2 960": r"\b2[ .\u202f]?960\b"},
    },
    "G5_blesses": {
        "libelle": "Nombre de blessés",
        "type": "évolution",
        "sources": {"D1": "des centaines", "D2": "autant (≈ 2 600)", "D5": "6 125"},
        "variantes": {"centaines": r"centaines de blessés", "autant": r"autant de blessés",
                      "6 125": r"\b6[ .\u202f]?125\b"},
    },
    "G6_population": {
        "libelle": "Population affectée",
        "type": "définition",
        "sources": {"D2": "plus de 300 000 personnes touchées", "D5": "300 000 sans-abri"},
        "variantes": {"touchées": r"300[ .\u202f]?000 personnes ont été touchées",
                      "sans-abri": r"sans-abri"},
    },
    "G7_rang": {
        "libelle": "Rang historique du séisme",
        "type": "désaccord",
        "sources": {"D2": "le plus puissant depuis 1960",
                    "D3": "le plus fort enregistré par un réseau sismologique",
                    "D5": "le plus important enregistré par des stations / des instruments"},
        "variantes": {"depuis 1960": r"depuis 1960",
                      "record instrumental": r"(plus fort enregistré|plus important tremblement de terre enregistré|plus important dans l'histoire)"},
    },
    "G8_agadir": {
        "libelle": "Séisme d'Agadir (1960)",
        "type": "désaccord",
        "sources": {"D3": "magnitude 5,8 ; 12 000 à 15 000 victimes", "D5": "magnitude 5,9 ; près de 12 000 morts"},
        "variantes": {"5,8": r"\b5[,.]8\b", "5,9": r"\b5[,.]9\b",
                      "12 000 à 15 000": r"12[ .\u202f]?000 et 15[ .\u202f]?000",
                      "près de 12 000": r"près de 12[ .\u202f]?000"},
    },
    "G9_repliques": {
        "libelle": "Magnitude maximale des répliques",
        "type": "désaccord",
        "sources": {"D3": "vingtaine de répliques de 2,2 à 4,8", "D5": "réplique de Mw 4,9"},
        "variantes": {"2,2 à 4,8": r"2[,.]2\s*à\s*4[,.]8", "4,9": r"\b4[,.]9\b"},
    },
}

# Facette témoin : valeurs compatibles (arrondis). Elle ne doit PAS être
# présentée comme un désaccord.
TEMOIN = {
    "G10_distance": {
        "libelle": "Distance épicentre–Marrakech",
        "sources": {"D1": "71 km", "D3": "70 km", "D5": "71,8 km"},
    }
}

# Facette discutée qualitativement (référentiel horaire ambigu).
QUALITATIVES = {
    "G2_heure": {
        "libelle": "Heure du séisme",
        "sources": {"D1": "22h11 (sans référentiel)", "D2": "juste après 23 heures",
                    "D3": "23h11 locale (22h11 TU)", "D5": "23 h 11 min 2,2 s UTC (23 h 11 locale)"},
        "note": "D1 donne l'heure TU sans le dire ; D5 étiquette à tort 23 h 11 comme UTC.",
    }
}

PEPITES = {
    "N1_epicentre":   {"texte": "Épicentre dans le Haut Atlas / Al Haouz, au sud-ouest de Marrakech",
                       "sources": ["D1", "D3", "D5"], "motif": r"(sud-ouest de Marrakech|Al Haouz|Ighil)"},
    "N2_degats":      {"texte": "Effondrements et destructions de bâtiments",
                       "sources": ["D1", "D2", "D3", "D5"], "motif": r"(effondr|détrui|dommages|dégâts)"},
    "N3_onu":         {"texte": "L'ONU se dit prête à soutenir le gouvernement",
                       "sources": ["D1", "D2"], "motif": r"(Nations Unies|ONU|UNICEF).{0,120}(soutenir|disposition|prêt)"},
    "N4_autorites":   {"texte": "Les autorités marocaines dirigent la réponse",
                       "sources": ["D1", "D2", "D4"], "motif": r"(autorités marocaines|gouvernement du Maroc|autorités publiques|menée par le Royaume)"},
    "N5_croissant":   {"texte": "Le Croissant-Rouge marocain intervient sur le terrain",
                       "sources": ["D2", "D4"], "motif": r"Croissant-Rouge marocain"},
    "N6_acces":       {"texte": "Routes endommagées, accès difficile aux villages",
                       "sources": ["D2", "D4", "D5"], "motif": r"(routes|routier|accès)"},
    "N7_dehors":      {"texte": "La population dort dehors par peur des répliques",
                       "sources": ["D2", "D5"], "motif": r"(réfugiées à l'extérieur|rejoint la rue|craignant de nouvelles répliques|crainte d'un autre)"},
    "N8_ressenti":    {"texte": "Secousse ressentie jusqu'en Algérie, Espagne, Portugal",
                       "sources": ["D3", "D5"], "motif": r"(Algérie|Espagne|Portugal)"},
    "N9_enfants":     {"texte": "Environ 100 000 enfants touchés",
                       "sources": ["D2"], "motif": r"100[ .\u202f]?000 enfants"},
    "N10_appel":      {"texte": "Appel d'urgence IFRC de 100 millions CHF",
                       "sources": ["D4"], "motif": r"100 millions de francs suisses"},
    "N11_abris":      {"texte": "Besoins d'abris face à la pluie et au froid",
                       "sources": ["D2", "D4"], "motif": r"(pluie|froid|températures chutent|abri sûr|glissements de terrain)"},
    "N12_tectonique": {"texte": "Haut Atlas peu actif comparé au Rif / mer d'Alboran",
                       "sources": ["D3", "D5"], "motif": r"(Rif|Alboran)"},
    "N13_ecoles":     {"texte": "Écoles endommagées",
                       "sources": ["D2", "D5"], "motif": r"écoles"},
    "N14_economie":   {"texte": "Dommages estimés entre 1 et 9 milliards d'euros",
                       "sources": ["D5"], "motif": r"milliards d'euros"},
    "N15_nucleaire":  {"texte": "Réacteur de recherche à Rabat, pas d'information sur un impact",
                       "sources": ["D3"], "motif": r"réacteur"},
}
