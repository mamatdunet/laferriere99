#!/usr/bin/env python3
"""Fabrique la voix off de la visite commentée avec ElevenLabs.

Lit les textes de la liste VISITE dans index.html (champ v s'il existe, sinon p)
et écrit un fichier par étape : audio/visite-01.mp3, audio/visite-02.mp3, etc.
La visionneuse les joue d'office dès qu'ils sont là.

    export ELEVENLABS_API_KEY=...      # clé du compte ElevenLabs
    python3 fabrication/voix.py --voix            # liste les voix du compte
    python3 fabrication/voix.py ID_DE_LA_VOIX     # fabrique toutes les étapes
    python3 fabrication/voix.py ID_DE_LA_VOIX 3 7 # refait seulement les étapes 3 et 7

Aucune dépendance hors de la bibliothèque standard.
"""
import json, os, re, sys, urllib.request

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://api.elevenlabs.io/v1"
MODELE = "eleven_multilingual_v2"
REGLAGES = {"stability": 0.55, "similarity_boost": 0.75, "style": 0.15, "use_speaker_boost": True}


def textes():
    """Les textes à dire, dans l'ordre des étapes."""
    html = open(os.path.join(RACINE, "index.html"), encoding="utf-8").read()
    bloc = html[html.index("var VISITE=["):]
    bloc = bloc[:bloc.index("\n  ];")]
    champ = lambda nom, ligne: re.search(r'[{,]%s:"((?:[^"\\]|\\.)*)"' % nom, ligne)
    sortie = []
    for ligne in bloc.splitlines()[1:]:
        p, v = champ("p", ligne), champ("v", ligne)
        if p:
            texte = json.loads('"%s"' % (v or p).group(1))
            # « 3 948 » se lit mal à voix haute : on recolle les milliers
            sortie.append(re.sub(r'(\d) (?=\d{3}(?!\d))', r'\1', texte))
    return sortie


def appel(chemin, cle, corps=None):
    req = urllib.request.Request(API + chemin, headers={"xi-api-key": cle, "Content-Type": "application/json"},
                                 data=json.dumps(corps).encode() if corps else None)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    cle = os.environ.get("ELEVENLABS_API_KEY")
    if not cle or len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--voix":
        for v in json.loads(appel("/voices", cle))["voices"]:
            print(v["voice_id"], v["name"], v.get("labels", {}))
        return
    voix, choix = sys.argv[1], [int(n) for n in sys.argv[2:]]
    tous = textes()
    os.makedirs(os.path.join(RACINE, "audio"), exist_ok=True)
    for i, texte in enumerate(tous, 1):
        if choix and i not in choix:
            continue
        corps = {"text": texte, "model_id": MODELE, "voice_settings": REGLAGES}
        # le texte voisin aide la voix à garder le même ton d'une étape à l'autre
        if i > 1:
            corps["previous_text"] = tous[i - 2]
        if i < len(tous):
            corps["next_text"] = tous[i]
        mp3 = appel("/text-to-speech/%s?output_format=mp3_44100_128" % voix, cle, corps)
        nom = os.path.join(RACINE, "audio", "visite-%02d.mp3" % i)
        open(nom, "wb").write(mp3)
        print("%s  %d caractères  %d ko" % (os.path.relpath(nom, RACINE), len(texte), len(mp3) // 1024))


if __name__ == "__main__":
    main()
