import sys
sys.path.append("../../pstal-etu/lib")
import argparse
import torch
from conllulib import CoNLLUReader, Util
from model import CharMultiTagger, encode_chars

# --- 0. Arguments de la ligne de commande ---
parser = argparse.ArgumentParser(description="Prédit les traits morphologiques (modèle multi-tâches à caractères).")
parser.add_argument("--model", required=True, help="modèle entraîné (.pt)")
parser.add_argument("--input", required=True, help="corpus à étiqueter (CoNLL-U)")
parser.add_argument("--output", required=True, help="fichier de sortie avec les traits prédits")
args = parser.parse_args()

# --- 1. Recréer le modèle et charger les paramètres appris ---
checkpoint = torch.load(args.model, weights_only=False)
vocab, feat_names = checkpoint["vocab"], checkpoint["feat_names"]
model = CharMultiTagger(**checkpoint["hyper"])
model.load_state_dict(checkpoint["model"])
model.eval()
rev = {name: Util.rev_vocab(vocab["feats"][name]) for name in feat_names}   # numéro -> valeur, pour chaque trait

# --- 2. Prédire phrase par phrase et écrire le résultat ---
with open(args.input, encoding="UTF-8") as fin, open(args.output, "w", encoding="UTF-8") as fout:
    for sent in CoNLLUReader(fin).readConllu():
        in_enc, ends = encode_chars([tok["form"] for tok in sent], vocab["chars"])   # pas de troncage ni padding
        with torch.no_grad():
            outputs = model(torch.LongTensor([in_enc]), torch.LongTensor([ends]))     # un tuple, une sortie par trait
        preds = {name: out.argmax(dim=2)[0].tolist() for name, out in zip(feat_names, outputs)}
        for i, tok in enumerate(sent):
            feats = {}
            for name in feat_names:                   # ordre alphabétique, comme dans le corpus
                value = rev[name][preds[name][i]]
                if value not in ("<N/A>", "<PAD>"):   # le mot a ce trait -> on l'ajoute
                    feats[name] = value
            tok["feats"] = feats if feats else None   # aucun trait -> "_"
        fout.write(sent.serialize())

print("Prédictions écrites dans", args.output)
