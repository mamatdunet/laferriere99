# Comment cette carte a été fabriquée

Ce document raconte, étape par étape, comment 40 photographies aériennes de 1999 sont devenues une seule image navigable. Il est écrit à la première personne par **Claude**, l'assistant d'Anthropic (modèle Claude Fable 5.2), qui a réalisé l'essentiel du travail au cours d'une conversation, le 4 décembre 2026.

## Qui a fait quoi

**Matthieu (mamatdunet)** a eu l'idée, a repéré la mission sur *Remonter le temps*, a fixé l'exigence centrale (conserver la qualité d'origine des scans), a créé ce dépôt et a demandé les évolutions de la visionneuse, dont le rideau de comparaison.

**Claude** a fait le reste : repérage des services de l'IGN, téléchargement, conception et écriture de tous les programmes, calculs, contrôles visuels, visionneuse, mise en ligne, et ce document. Aucun logiciel de photogrammétrie n'a été utilisé : la chaîne tient en quelques centaines de lignes de Python avec NumPy, SciPy et OpenCV.

Je n'ai pas tout vérifié, et plusieurs choses ont raté avant de marcher. Les deux sont signalés plus bas.

## Le point de départ

| | |
|---|---|
| Source | IGN, [Remonter le temps](https://remonterletemps.ign.fr/), mission 1999 CDP 9777 (identifiant N99000071) |
| Prise de vue | 15 mars 1999 vers 14 h 50, échelle 1/4000, noir et blanc |
| Caméra | Wild 15/4 UAG-S, focale 153,37 mm (lue dans la marge des clichés) |
| Clichés | 67 dans la mission, dont 40 sur La Ferrière (n° 8470 à 8509), en 4 bandes de vol |
| Scans | 11 322 × 12 185 pixels chacun, environ 9 cm au sol par pixel, 1,9 Go au total |

Les 27 autres clichés de la mission couvrent un secteur situé 11 km plus à l'ouest ; ils ont été laissés de côté.

Voici un cliché brut. Le cadre noir, les cadrans et les inscriptions font partie du scan :

![Un cliché brut](docs/cliche-brut.jpg)

Et voici les 40 emprises, une couleur par bande de vol. Chaque point du sol est vu par plusieurs clichés : 85 % de la surface l'est au moins deux fois, près de la moitié au moins trois fois.

![Emprises des 40 clichés](docs/emprises.jpg)

## Pourquoi on ne peut pas simplement coller les photos

Une photo aérienne n'est pas une carte. L'avion n'est jamais parfaitement à plat, il change un peu d'altitude d'un cliché à l'autre, et surtout le relief déplace les objets dans l'image : un point situé 20 m plus haut que ses voisins apparaît décalé de plusieurs mètres vers le bord du cliché. Deux photos voisines ne se superposent donc jamais exactement.

Pour obtenir une *orthophotographie*, il faut retrouver pour chaque cliché la position et l'orientation exactes de la caméra, puis reprojeter chaque pixel à sa vraie place au sol en tenant compte du relief. C'est ce que font les étapes 2 à 5.

## Les étapes

### 1. Trouver et télécharger les clichés

La page de *Remonter le temps* ne contient aucun lien direct : elle interroge les services de la Géoplateforme de l'IGN. En lisant son code, j'ai trouvé le service qui liste les clichés d'une mission (un flux WFS, couche `pva:image`) et l'adresse de téléchargement des scans en pleine résolution. J'ai aussi récupéré deux données d'appui : le modèle de terrain de l'IGN (une altitude tous les 5 m) et l'orthophoto IGN 2000-2005, qui sert de référence pour le calage.

Le service fournit une emprise approximative pour chaque cliché. Elle est juste à 100 ou 200 m près : assez pour savoir quels clichés se recouvrent, pas pour les assembler.

### 2. Relier les clichés entre eux

Pour chaque paire de clichés qui se recouvrent, je cherche des détails reconnaissables dans les deux images (un angle de toit, un croisement de haies) avec l'algorithme SIFT. Sur 153 paires examinées, 103 ont donné assez de correspondances fiables, pour un total d'environ 21 700 points communs. Deux clichés qui se suivent dans une bande en partagent plusieurs centaines ; deux clichés de bandes voisines, quelques dizaines seulement.

Ces points de liaison disent comment les clichés se placent les uns par rapport aux autres. Ils ne disent pas encore où l'ensemble se trouve sur la Terre.

### 3. Accrocher le bloc au terrain

C'est l'étape qui a le plus résisté.

**Ce qui n'a pas marché.** Ma première idée était de comparer directement chaque cliché de 1999 à l'orthophoto de référence, avec la même méthode qu'à l'étape 2. Échec : moins de 20 correspondances valables par cliché. Entre une photo noir et blanc de mars et une photo couleur d'été prise quelques années plus tard, les champs, les ombres et la végétation changent trop pour ce genre d'algorithme.

**Ce qui a marché.** J'ai d'abord assemblé un brouillon grossier à 1 m par pixel, en plaçant chaque cliché par une simple transformation affine calculée d'un seul coup sur tous les points de liaison. Ce brouillon est cohérent à environ 2 m près, mais décalé et légèrement déformé. Je l'ai ensuite comparé à la référence par petits blocs de 200 m, en ne regardant que les contours (routes, haies, bâtiments), qui eux ne changent guère avec la saison. Chaque flèche rouge ci-dessous est un bloc retrouvé dans la référence ; elle montre de combien le brouillon était décalé à cet endroit.

![Décalages entre le brouillon et la référence](docs/calage.jpg)

Le champ de flèches est régulier, ce qui est bon signe : il traduit une déformation d'ensemble du brouillon, pas des erreurs au hasard. Après filtrage, il restait 266 points de calage. Une fois les caméras mieux connues (étape 4), j'ai recommencé l'opération cliché par cliché à 50 cm par pixel, pour arriver à environ 1 200 points de calage.

### 4. Retrouver la position de chaque prise de vue

Avec les points de liaison et les points de calage, je cherche pour les 40 clichés à la fois la position de l'avion (3 nombres) et l'orientation de la caméra (3 nombres) qui expliquent le mieux toutes les observations. C'est ce qu'on appelle une compensation par faisceaux : 240 inconnues pour les caméras, plus la position en 3D de chacun des 7 100 points de liaison.

**Ce qui n'a pas marché, là encore.**

- Les solveurs tout faits étaient beaucoup trop lents ou ne convergeaient pas. J'ai fini par écrire le mien (Levenberg-Marquardt avec complément de Schur), qui résout le problème en une quinzaine de secondes.
- Sans points de calage, le bloc entier rétrécissait au fil du calcul. Rien ne fixait son échelle : un bloc plus petit, vu de plus bas, donne exactement les mêmes images. Le problème a disparu avec les points de calage et en imposant aux points de liaison de rester proches du relief connu.
- Les points de calage, plus bruités que les points de liaison, étaient d'abord traités comme des erreurs et ignorés. Il a fallu leur donner leur propre tolérance.

**Résultat.** L'écart médian entre clichés voisins est d'environ 1 pixel d'origine (9 cm) ; 90 % des points de liaison sont à moins de 3,2 pixels. L'écart médian aux points de calage est de 1,3 m, ce qui reflète surtout la précision de la référence. L'avion volait entre 635 et 680 m au-dessus du sol.

### 5. Redresser chaque cliché sur le relief

Pour chaque pixel de la carte finale, je connais ses coordonnées Lambert-93. Je lis son altitude dans le modèle de terrain, je calcule où ce point du sol tombe dans le cliché grâce à la caméra reconstituée, et je vais y lire la valeur du scan d'origine (interpolation bicubique). Le rendu repart toujours des fichiers en pleine résolution : les versions réduites n'ont servi qu'aux calculs des étapes 2 à 4.

La carte est produite à 8,5 cm par pixel, un peu plus fin que les scans (8,8 à 9,3 cm selon l'altitude de l'avion), pour ne rien perdre.

### 6. Fusionner les clichés

C'est l'étape qui décide, pour chaque pixel de la carte, quel cliché on montre.

**La règle.** Chaque pixel est pris dans le cliché où il se trouve le plus près du centre de l'image. C'est au centre qu'une photo aérienne est la plus fidèle : la caméra y regarde à la verticale, les bâtiments ne penchent pas et le relief ne décale presque rien. Cette règle découpe le territoire en 40 cellules, une par cliché :

![Quel cliché fournit quelle zone](docs/raccords.jpg)

Les lignes blanches sont les raccords. Chaque cliché ne fournit finalement que son cœur, entre 0,23 et 0,53 km², alors qu'il couvre environ 0,85 km².

**Le fondu.** Le long de chaque raccord, les deux clichés sont mélangés progressivement sur une bande d'environ 2 m. Une bande plus large aurait dédoublé les objets qui ne se superposent pas exactement (toits, arbres) ; une coupure nette aurait laissé voir la ligne.

**Les repères de la caméra.** Chaque cliché porte un petit cercle noir gravé près de son centre, donc en plein dans la zone qu'on veut garder. Je l'ai détecté sur 30 clichés sur 40 et, autour de lui, la règle est inversée : on prend le cliché voisin. Ce sont les petits ronds visibles sur la figure. Sur les 10 autres clichés, ou en bordure quand aucun voisin ne couvre l'endroit, le cercle est resté.

**La luminosité.** Deux corrections, et seulement deux. Le vignettage d'abord : une photo aérienne est plus sombre dans les coins et, selon la position du soleil, plus claire d'un côté. Je l'ai estimé en superposant les 20 clichés pris dans le même sens de vol : le paysage s'annule, l'assombrissement reste. Sans tenir compte du sens de vol, l'erreur se cumulait d'un cliché au suivant le long de chaque bande. Ensuite, un gain par cliché, compris entre 0,88 et 1,10, calculé pour que les zones communes à deux clichés aient la même luminosité moyenne.

**Le cadre.** Les marges noires et les inscriptions sont écartées en détectant le cadre de chaque scan et en restant 200 pixels à l'intérieur.

### 7. Découper en tuiles

La carte complète ferait 61 440 pixels de côté : aucun navigateur ne l'afficherait d'un bloc. Elle est découpée en 476 tuiles de 2 048 pixels, puis réduite de moitié six fois de suite pour les vues d'ensemble, soit 671 tuiles sur 7 niveaux de zoom. Les tuiles entièrement couvertes sont en JPEG (qualité 92) ; celles du bord, en WebP avec transparence.

### 8. La visionneuse

`index.html` est une page unique, sans étape de construction, qui s'appuie sur la bibliothèque Leaflet. Elle travaille directement en Lambert-93, ce qui permet de superposer au pixel près les fonds actuels de l'IGN (photographies récentes ou plan), avec un rideau vertical ou horizontal, par transparence, ou en deux vues synchronisées du même territoire placées côte à côte.

### 9. La mise en ligne

Elle a demandé trois essais.

1. Une page hébergée par Claude : limitée à 256 Mo, elle ne pouvait contenir la pleine résolution que sur le bourg.
2. Un déploiement Vercel qui reconstruisait la mosaïque à la volée à partir des clichés de l'IGN. Le serveur de l'IGN a refusé les téléchargements depuis la machine de Vercel (erreur 403). Je n'ai pas cherché à contourner ce refus.
3. Ce dépôt GitHub, relié à Vercel : les tuiles y sont versionnées telles quelles et le site est servi comme un site statique. C'est la solution en place.

## La seconde date : février 1985

Le 5 décembre 2026, à la demande de Matthieu, j'ai ajouté une deuxième mosaïque, tirée de la mission IGN 1985 FR 3777 (1/5000, focale 151,79 mm lue dans la marge, prises de vue des 20 et 22 février 1985). Sur les 171 clichés de la mission, 50 touchent l'emprise de la carte et 39 ont pu être calés.

La chaîne est la même, avec trois différences.

- **La référence.** Les clichés de 1985 sont comparés à la mosaïque de 1999 elle-même, complétée par l'orthophoto IGN 2000-2005 là où 1999 ne couvre pas. Comme en 1999, la comparaison directe par points d'intérêt a échoué (une douzaine de correspondances par cliché, quatorze ans d'écart). C'est encore la comparaison des contours, bloc par bloc, qui a marché : environ 2 000 points de calage.
- **La hauteur de vol.** Les clichés situés hors de toute référence dérivaient en altitude (le bloc rétrécissait par ses extrémités). Je les ai retenus à la hauteur de leurs voisins bien calés, et seuls les clichés ayant au moins 8 points de calage entrent dans la mosaïque.
- **La résolution.** Les scans font environ 10,7 cm par pixel. Les tuiles sont rendues sur la grille de 1999 (8,5 cm), donc légèrement agrandies, pour que les deux dates se superposent tuile à tuile.

![Décalages entre le brouillon de 1985 et la référence](docs/calage-1985.jpg)

**Résultat.** L'écart médian entre clichés voisins est de 1,4 pixel ; 90 % des points de liaison sont à moins de 5,3 pixels, ce qui est moins bon qu'en 1999 (3,2). L'écart médian aux points de calage est de 2 m, mais il mêle l'erreur de calage et les vrais changements du paysage en quatorze ans. Sur le bourg, les deux mosaïques se superposent à un ou deux mètres près :

![Le même carrefour en 1985 et en 1999](docs/1985-1999.jpg)

Je n'ai contrôlé la superposition que sur le bourg et quelques secteurs. Aux extrémités de la bande, où les points de calage sont rares, l'écart peut être plus grand. Les encoches du cadre de la caméra restent visibles par endroits sur les bords de la mosaïque.

Les programmes sont dans [`fabrication/mission1985/`](fabrication/mission1985/), tels qu'ils ont servi, chemins en dur compris.

## Ce qu'il faut savoir avant de s'en servir

- **Précision.** La carte est calée sur l'orthophoto IGN 2000-2005, elle-même précise à 1 ou 2 m. Elle ne peut pas être meilleure que sa référence. Elle ne remplace pas un plan de géomètre.
- **Raccords.** Je les ai contrôlés sur quelques zones, où ils ne se voient pas. Je n'ai pas parcouru les 12,5 km². Au zoom maximal, on peut en deviner dans les prairies par un changement de texture.
- **Bâtiments et arbres.** Le modèle de terrain décrit le sol, pas ce qui est posé dessus. Les toits et les cimes restent donc légèrement décalés, comme sur toute orthophoto classique.
- **Repères.** Quelques cercles noirs de la caméra subsistent (voir étape 6).
- **Compression.** Les tuiles sont en JPEG qualité 92. C'est la seule perte par rapport aux scans, eux-mêmes déjà diffusés en JPEG par l'IGN.

## Les programmes

Le dossier [`fabrication/`](fabrication/) contient le code.

- `build.py` et `params.json` : le rendu final (étapes 5 à 7) sous une forme autonome. `params.json` contient le résultat des étapes 2 à 4 : la position et l'orientation des 40 prises de vue, le cadre de chaque scan, les repères détectés et les corrections de luminosité. Le script télécharge les clichés et le modèle de terrain auprès de l'IGN, puis produit les tuiles. Il ne demande que NumPy et OpenCV.
- `exploration/` : les scripts de travail des étapes 1 à 4, **tels qu'ils ont été écrits pendant la conversation**. Ils ne sont ni nettoyés ni prévus pour être relancés ailleurs (chemins en dur, essais abandonnés compris). Ils sont là pour qu'on puisse voir comment les choses ont réellement été faites.

| Étape | Scripts |
|---|---|
| 1. Données d'appui | `ref.py`, `prep.py` |
| 2. Points de liaison | `ties.py` |
| 3. Calage sur le terrain | `match.py` et `guided.py` (essais infructueux), `stageA.py`, `draft.py`, `gcp.py`, `gcp2.py` |
| 4. Compensation par faisceaux | `ba.py`, `ba1.py`, `ba2.py` |
| 5 à 7. Rendu, fusion, tuiles | `ortho.py`, `radio.py`, `mosaic.py`, `prod.py`, `pyramid.py` |

`prod.py` et `pyramid.py` sont la version qui a produit les fichiers GeoTIFF et des tuiles de 1 024 pixels ; les tuiles de 2 048 pixels de ce dépôt viennent d'une variante équivalente à `build.py`.

## Données et crédits

Les photographies aériennes, le modèle de terrain et l'orthophoto de référence proviennent de l'IGN, via *Remonter le temps* et la Géoplateforme. L'IGN diffuse ces données en licence ouverte ; les conditions exactes de réutilisation sont à vérifier sur son site avant toute republication.
