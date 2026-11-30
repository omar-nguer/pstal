import sys
sys.path.append("../../pstal-etu/lib")
import argparse
import torch
from conllulib import CoNLLUReader, Util
from model import GRUTagger

# --- 0. Arguments de la ligne de commande ---
parser = argparse.ArgumentParser(description="Prédit les traits morphologiques (supertag) d'un corpus.")
parser.add_argument("--model", required=True, help="modèle entraîné (.pt)")
parser.add_argument("--input", required=True, help="corpus à étiqueter (CoNLL-U)")
parser.add_argument("--output", required=True, help="fichier de sortie avec les traits prédits")
args = parser.parse_args()


def value_to_feats(value, name):
    """Transforme la valeur prédite en dictionnaire de traits pour conllu.
    "Sing" -> {"Number": "Sing"} ; "<N/A>" -> None (le mot n'a pas de trait)."""
    if value in ("<N/A>", "<PAD>"):
        return None
    return {name: value}


# --- 1. Recréer le modèle et charger les paramètres appris ---
checkpoint = torch.load(args.model, weights_only=False)
vocab = checkpoint["vocab"]
model = GRUTagger(**checkpoint["hyper"])
model.load_state_dict(checkpoint["model"])
model.eval()
rev_feats = Util.rev_vocab(vocab["feats"])       # numéro -> supertag

# --- 2. Prédire phrase par phrase et écrire le résultat ---
with open(args.input, encoding="UTF-8") as fin, open(args.output, "w", encoding="UTF-8") as fout:
    for sent in CoNLLUReader(fin).readConllu():
        ids = [vocab["form"].get(tok["form"], 1) for tok in sent]   # mot inconnu -> <UNK> = 1
        x = torch.LongTensor([ids])
        with torch.no_grad():
            logits = model(x)
        t_hat = logits.argmax(dim=2)[0]
        for tok, tag_id in zip(sent, t_hat.tolist()):
                tok["feats"] = value_to_feats(rev_feats[tag_id], checkpoint["feat"])           # on écrit les traits prédits
        fout.write(sent.serialize())

print("Prédictions écrites dans", args.output)