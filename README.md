# La Ferrière vue du ciel, 15 mars 1999

Orthomosaïque navigable de La Ferrière (Vendée), assemblée à partir de 40 photographies aériennes de l'IGN.

- **Source** : IGN, [Remonter le temps](https://remonterletemps.ign.fr/), mission 1999 CDP 9777 (N99000071), clichés 8470 à 8509, échelle 1/4000, prise de vue du 15 mars 1999.
- **Résolution** : 8,5 cm par pixel, soit la résolution d'origine des scans.
- **Projection** : Lambert-93 (EPSG:2154). Clichés redressés avec le modèle de terrain IGN et calés sur l'orthophoto IGN 2000-2005 ; précision de l'ordre de 1 à 2 m.

## Contenu

- `index.html` : la visionneuse (Leaflet), à ouvrir dans un navigateur ou à servir telle quelle comme site statique.
- `tiles/{z}/{x}/{y}` : pyramide de tuiles de 2048 px, du niveau 0 (vue d'ensemble) au niveau 6 (pleine résolution). Tuiles pleines en JPEG, tuiles de bord en WebP avec transparence.
- `tiles.js` : index des tuiles existantes.

Aucune étape de construction : le dépôt se déploie comme un site statique.
