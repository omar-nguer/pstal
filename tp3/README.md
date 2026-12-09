# PSTAL – TP3 : étiquetage en supersenses avec des embeddings contextuels

Prédiction du **supersense** des noms (colonne `frsemcor:noun` : Person, Act, Time, Institution…)
du corpus français **Sequoia**, à partir des embeddings contextuels d'un modèle transformer
pré-entraîné (DistilBERT, CamemBERT), utilisé **figé**. Seul un petit classifieur MLP est entraîné.

## Fichiers

| Fichier | Rôle |
|---|---|
| `model.py` | `word_embeddings` (sub-tokens → un embedding contextuel par mot, par moyenne) et le classifieur `SenseClassifier` |
| `train_ssense.py` | Calcul des embeddings des noms (une seule fois), entraînement du classifieur, sauvegarde du meilleur modèle |
| `predict_ssense.py` | Recharge le classifieur et le même modèle pré-entraîné, prédit le supersense des noms (`*` pour les autres mots) |
| `resultats/train.log` | Sortie de l'entraînement final (CamemBERT-base) |
| `resultats/ssense.pt` | Classifieur final (paramètres + vocabulaire + hyper-paramètres + nom du modèle pré-entraîné) |
| `resultats/test.pred.conllu` | Prédictions sur le corpus de test |
| `resultats/eval_test.txt` | Sortie de `evaluate.py` sur le test |

## Méthode

```
phrase → tokéniseur (sub-tokens) → modèle pré-entraîné FIGÉ → un vecteur par sub-token
       → moyenne des sub-tokens de chaque mot (alignement avec word_ids) → un vecteur par mot
       → pour les NOUN / PROPN / NUM : classifieur MLP (Linear → ReLU → Dropout → Linear) → supersense
```
- 24 supersenses + `*` (nom sans supersense annoté) = 25 étiquettes.
- Un exemple = un nom : pas de padding ni de masque.
- Les embeddings sont calculés une seule fois avant l'entraînement, puisque le modèle pré-entraîné est figé.

## Utilisation

```bash
SEQ=../../pstal-etu/sequoia/sequoia-ud.parseme.frsemcor.simple

# Entraînement (--bert : nom du modèle Hugging Face ; voir --help)
python train_ssense.py --train $SEQ.train --dev $SEQ.dev --model resultats/ssense.pt --bert almanach/camembert-base

# Prédiction
python predict_ssense.py --model resultats/ssense.pt --input $SEQ.test --output resultats/test.pred.conllu

# Évaluation (sur les noms uniquement)
python ../../pstal-etu/lib/evaluate.py -p resultats/test.pred.conllu -g $SEQ.test -t $SEQ.train \
       --tagcolumn frsemcor:noun --upos-filter NOUN PROPN NUM
```

## Résultats

Corpus dev (seed 42, 20 epochs, MLP caché de 256) :

| Modèle pré-entraîné | Accuracy (noms) | Accuracy (noms inconnus) | Meilleure epoch |
|---|---|---|---|
| `distilbert/distilbert-base-multilingual-cased` | 79,81 % | 60,14 % | 8 |
| `almanach/camembert-base` | **84,91 %** | **71,50 %** | 7 |

Corpus test, modèle final (CamemBERT-base) :

| Mesure | Score |
|---|---|
| Accuracy sur les noms | **84,08 %** (2 314 / 2 752) |
| Accuracy sur les noms inconnus | **71,76 %** (343 / 478) |

CamemBERT, entraîné uniquement sur du français, réduit d'un quart les erreurs par rapport à
DistilBERT multilingue, avec le même classifieur. Le gain est le plus fort sur les noms inconnus,
pour lesquels le classifieur ne peut compter que sur les connaissances du modèle pré-entraîné.
