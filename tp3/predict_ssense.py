import sys
sys.path.append("../../pstal-etu/lib")
import argparse
import torch
from transformers import AutoTokenizer, AutoModel
from conllulib import CoNLLUReader, Util
from model import SenseClassifier, word_embeddings, TARGET_UPOS

# --- 0. Arguments de la ligne de commande ---
parser = argparse.ArgumentParser(description="Prédit les supersenses des noms d'un corpus.")
parser.add_argument("--model", required=True, help="classifieur entraîné (.pt)")
parser.add_argument("--input", required=True, help="corpus à étiqueter (CoNLL-U)")
parser.add_argument("--output", required=True, help="fichier de sortie avec les supersenses prédits")
args = parser.parse_args()

# --- 1. Recharger le classifieur ET le même modèle pré-entraîné qu'à l'entraînement ---
checkpoint = torch.load(args.model, weights_only=False)
tokenizer = AutoTokenizer.from_pretrained(checkpoint["bert"])
bert = AutoModel.from_pretrained(checkpoint["bert"])
bert.eval()
model = SenseClassifier(**checkpoint["hyper"])
model.load_state_dict(checkpoint["model"])
model.eval()
rev = Util.rev_vocab(checkpoint["vocab"])                       # numéro -> supersense

# --- 2. Prédire phrase par phrase ---
with open(args.input, encoding="UTF-8") as fin, open(args.output, "w", encoding="UTF-8") as fout:
    for sent in CoNLLUReader(fin).readConllu():
        emb = word_embeddings([tok["form"] for tok in sent], tokenizer, bert)
        with torch.no_grad():
            pred = model(emb).argmax(dim=1).tolist()            # une prédiction par mot
        for w, tok in enumerate(sent):
            # seuls les noms reçoivent un supersense prédit ; les autres mots reçoivent "*"
            tok["frsemcor:noun"] = rev[pred[w]] if tok["upos"] in TARGET_UPOS else "*"
        fout.write(sent.serialize())

print("Prédictions écrites dans", args.output)
