# PSTAL – TP2 : analyse morphologique avec caractères et apprentissage multi-tâches

Prédiction des traits morphologiques (colonne FEATS : `Gender=Fem|Number=Plur`…) du corpus
français **Sequoia**. Le modèle lit les phrases **caractère par caractère**, et prédit les 14 traits
avec un GRU partagé et une couche de décision par trait.

## Fichiers

| Fichier | Rôle |
|---|---|
| `model.py` | `encode_chars` (phrase → caractères numérotés + fins de mots) et le modèle `CharMultiTagger` |
| `train_morph.py` | Encodage, troncage cohérent caractères/mots, entraînement multi-tâches, sauvegarde du meilleur modèle |
| `predict_morph.py` | Chargement du modèle et prédiction des traits phrase par phrase |
| `resultats/train.log` | Sortie complète de l'entraînement final |
| `resultats/morph.pt` | Modèle final (paramètres + vocabulaires + hyper-paramètres) |
| `resultats/test.pred.conllu` | Prédictions sur le corpus de test |
| `resultats/eval_test.txt` | Sortie de `evaluate.py --tagcolumn feats` sur le test |

## Modèle

```
caractères (B, max_c) → Embedding (d=50) → GRU (d=100) → gather aux fins de mots (B, max_w, 100)
                                                            ├─ Linear Number
                                                            ├─ Linear Gender
                                                            └─ ... (14 couches, une par trait)
```
La loss est la somme des 14 cross-entropies (une par trait).

## Utilisation

```bash
SEQ=../../pstal-etu/sequoia/sequoia-ud.parseme.frsemcor.simple

# Entraînement (tous les traits ; --feats Number Gender pour n'en prédire que certains ; voir --help)
python train_morph.py --train $SEQ.train --dev $SEQ.dev --model resultats/morph.pt --epochs 40

# Prédiction
python predict_morph.py --model resultats/morph.pt --input $SEQ.test --output resultats/test.pred.conllu

# Évaluation
python ../../pstal-etu/lib/evaluate.py -p resultats/test.pred.conllu -g $SEQ.test -t $SEQ.train --tagcolumn feats
```

## Progression (corpus dev)

| Étape | Modèle | Résultat |
|---|---|---|
| 1 | Mots, colonne FEATS entière comme une étiquette (« supertag », 124 classes) | accuracy 89,48 % ; mots inconnus 32,69 % |
| 2 | Mots, trait Number seul | F Number 93,20 |
| 3 | **Caractères** + `gather`, trait Number seul | F Number 97,68 (3 fois moins d'erreurs) |
| 4 | Caractères, multi-tâches Number + Gender | F Number 97,59 ; F Gender 94,81 |
| 4 | Caractères, multi-tâches 14 traits, 40 epochs (meilleure : 35) | accuracy 92,59 % ; mots inconnus 69,00 % |

## Résultat final (test, seed 42)

| Mesure | Score |
|---|---|
| Accuracy (tous les traits justes) | 91,93 % |
| Accuracy sur les mots inconnus (OOV) | 67,00 % |
| F micro-moyenne | 95,55 |
| F macro-moyenne | 90,78 |

Les caractères doublent la performance sur les mots inconnus par rapport au modèle à base de mots,
car le genre, le nombre et le temps se lisent dans la terminaison des mots. Le trait le plus difficile
est `Foreign` (F = 5,9 sur le test) : trop rare, et non lisible dans la terminaison.
