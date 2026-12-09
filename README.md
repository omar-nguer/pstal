# PSTAL – Prédiction structurée pour le TAL

Travaux pratiques du cours PSTAL (Master IAAA, Aix-Marseille Université).
Tous les TP portent sur le corpus français Sequoia.

| TP | Sujet | Dossier |
|---|---|---|
| 1 | Étiquetage POS avec un réseau récurrent (GRU) | [tp1](tp1/) |
| 2 | Analyse morphologique : caractères + apprentissage multi-tâches | [tp2](tp2/) |
| 3 | Étiquetage en supersenses avec des embeddings contextuels (BERT, CamemBERT) | [tp3](tp3/) |

## Prérequis

- Python 3.11, `torch`, `conllu`, `numpy`, `transformers` (TP3)
- Le dépôt du cours [`pstal-etu`](https://etulab.univ-amu.fr/m2iaaa/pstal-etu) cloné à côté de ce dépôt :

    PSTAL/
    ├── pstal-etu/   (dépôt du cours)
    └── pstal/       (ce dépôt)