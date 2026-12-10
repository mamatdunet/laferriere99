# La Ferrière vue du ciel, 1985 et 1999

Deux orthomosaïques navigables de La Ferrière (Vendée), assemblées à partir de photographies aériennes de l'IGN : le 15 mars 1999 (40 clichés) et les 20 et 22 février 1985 (une quarantaine de clichés). On passe de l'une à l'autre, et on les compare entre elles ou avec les fonds actuels.

**Voir la carte : https://85280.vercel.app**

L'idée et l'exigence de qualité viennent de Matthieu (mamatdunet). L'essentiel de la réalisation (programmes, calculs, visionneuse, mise en ligne) est l'œuvre de Claude, l'assistant d'Anthropic. Toute la démarche, y compris ce qui n'a pas marché du premier coup, est racontée dans **[DEMARCHE.md](DEMARCHE.md)**.

![Quel cliché fournit quelle zone de la carte](docs/raccords.jpg)

*Les 40 clichés et leurs lignes de raccord : chaque zone colorée provient d'une photo différente.*

- **Source** : IGN, [Remonter le temps](https://remonterletemps.ign.fr/), mission 1999 CDP 9777 (N99000071), clichés 8470 à 8509, échelle 1/4000, prise de vue du 15 mars 1999.
- **Résolution** : 8,5 cm par pixel, soit la résolution d'origine des scans.
- **Seconde date** : IGN, mission 1985 FR 3777 (identifiant 1326-0101, classée en 1984 sur *Remonter le temps*), échelle 1/5000, prises de vue des 20 et 22 février 1985. Scans à 10,7 cm par pixel environ. La mission ne couvre qu'une bande en diagonale, du Bois Imbert au nord-est du bourg ; le nord-ouest de la carte (Artipôle, l'Audouardière) n'y figure pas.
- **Projection** : Lambert-93 (EPSG:2154). Clichés redressés avec le modèle de terrain IGN et calés sur l'orthophoto IGN 2000-2005 ; précision de l'ordre de 1 à 2 m.

## Contenu

- `index.html` : la visionneuse (Leaflet), à ouvrir dans un navigateur ou à servir telle quelle comme site statique. Deux boutons basculent entre 1985 et 1999. Elle signale, dans une seule liste numérotée, 18 lieux qui ont changé depuis 1999 (pastilles rouges) et 9 lieux transformés entre 1985 et 1999 (pastilles bleues) (liste `LIEUX` dans le script, les seconds marqués `per:'85'`), chacun avec une notice et un lien direct de la forme `#lieu-4`. Une visite commentée en 10 étapes (lien direct `#visite`) se déroule comme un documentaire : la carte se déplace seule, le lieu dont on parle est mis en lumière, l'image ancienne se fond dans l'image suivante (parfois en aller-retour, pour bien voir le changement), puis l'étape suivante s'enchaîne. Avec la voix, le commentaire s'affiche en sous-titres, une phrase à la fois. Le lecteur reprend la mise en forme de [Saint-Leu-d'Esserent vu du ciel](https://60340.vercel.app/) : texte de l'étape avec la phrase dite en surbrillance (en sous-titre au-dessus du lecteur sur téléphone), bouton lecture/pause, curseur et temps écoulé, bouton pour voir l'autre image, voix, vitesse, étape précédente et suivante. La barre d'espace met en pause, les flèches changent d'étape.
- `demarche.html` et `sources.html` : les pages « Comment c'est fait » et « Sources », liées depuis le cartouche. Elles sont fabriquées à partir de `DEMARCHE.md` et `SOURCES.md` par `fabrication/pages.py` (`pip install markdown`) : à relancer après toute retouche de ces deux fichiers.
- `visite.js` : le contenu de la visite. `VISITE` liste les étapes et, pour chacune, ses phrases : le texte affiché (`s`), le texte dit, avec les nombres en toutes lettres (`v`), l'image à montrer (`im`), le nombre d'allers-retours avant/après (`bat`), les lieux à mettre en lumière (`zone`, qui peut aussi poser une image calée sur la carte, comme le plan des fouilles du Plessis dans `images/`), le cadrage (`vue`) un lien pour en savoir plus (`lien`) et une illustration affichée le temps de la phrase (`fig`). Pendant la visite, le cartouche laisse la place à une étiquette qui dit quelle image on regarde (Février 1985, Mars 1999 ou Aujourd'hui), et l'image d'aujourd'hui ne déborde plus autour de la photo ancienne. Sur un téléphone, le panneau du commentaire est réduit et chaque lieu mis en lumière est recadré au-dessus de lui. Les années du XXe siècle sont dites avec leurs deux derniers chiffres. À chaque étape, la voix attend que la carte soit chargée. `TRACES` contient le tracé simplifié des routes surlignées.
- `audio/visite-01.mp3` à `visite-10.mp3` : la voix off, une piste par étape, fabriquée avec ElevenLabs par `fabrication/voix.py` à partir des textes de `visite.js`, avec la voix de Claire Estelle (identifiant `6vTyAgAT8PncODBcLjRf`). Le script écrit aussi `audio/reperes.js`, l'instant où commence chaque phrase, qui cale sous-titres, cadrages et mises en lumière sur la voix : après toute retouche d'un texte, refaire la piste de l'étape concernée. Tant que ces fichiers n'existent pas, la visionneuse utilise la synthèse vocale du navigateur, ou à défaut laisse le temps de lire.
- `emprise1999.js` : le contour du bâti de 1999, tracé en rouge dès qu'on compare avec aujourd'hui. Il enveloppe les bâtiments construits avant 1999 d'après la Base de données nationale des bâtiments (BDNB), avec une correction manuelle sur les zones d'activités, où les bâtiments actuels ne permettent pas de retrouver ceux de l'époque.
- `tiles/{z}/{x}/{y}` : pyramide de tuiles de 2048 px, du niveau 0 (vue d'ensemble) au niveau 6 (pleine résolution). Tuiles pleines en JPEG, tuiles de bord en WebP avec transparence.
- `tiles.js` : index des tuiles existantes.
- `tiles85/` et `tiles85.js` : la même pyramide et son index pour 1985, sur la même grille (JPEG et WebP en qualité 84).
- `DEMARCHE.md` et `docs/` : le récit de la fabrication et ses figures.
- `SOURCES.md` : d'où viennent les faits et les chiffres de la visite commentée.
- `fabrication/` : les programmes.

Aucune étape de construction : le dépôt se déploie comme un site statique.
