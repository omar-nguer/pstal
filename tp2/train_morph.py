

import sys
sys.path.append("../../pstal-etu/lib")
import argparse
import copy
import torch
from torch import nn
from conllulib import CoNLLUReader, Util
from model import CharGRUTagger, encode_chars

PAD_ID = 0      # numéro du padding : fixe, ce n'est pas un réglage

# --- 0. Arguments de la ligne de commande ---
parser = argparse.ArgumentParser(description="Entraîne un étiqueteur de traits morphologiques à base de caractères.")
parser.add_argument("--train", required=True, help="corpus d'entraînement (CoNLL-U)")
parser.add_argument("--dev", required=True, help="corpus de développement (CoNLL-U)")
parser.add_argument("--model", default="morph.pt", help="fichier où sauvegarder le modèle")
parser.add_argument("--epochs", type=int, default=20, help="nombre d'epochs")
parser.add_argument("--max-c", type=int, default=200, help="nombre max de caractères par phrase")
parser.add_argument("--max-w", type=int, default=40, help="nombre max de mots par phrase")
parser.add_argument("--d-embed", type=int, default=50, help="taille des embeddings de caractères")
parser.add_argument("--d-hidden", type=int, default=100, help="taille de l'état caché du GRU")
parser.add_argument("--seed", type=int, default=42, help="graine du hasard (reproductibilité)")  ##on fixe les argument pris au hazard au debut pour avoir les meme resultats entre deux entrainements
parser.add_argument("--feat", default="Number", help="trait morphologique à prédire (ex : Number, Gender)")
args = parser.parse_args()
Util.init_seed(args.seed)

def pad_tensor(int_lists, max_len):
    """Transforme une liste de phrases (listes d'entiers de longueurs variables)
    en un tenseur de taille (nb_phrases, max_len), tronqué et complété par PAD_ID."""
    tensor = torch.full((len(int_lists), max_len), PAD_ID, dtype=torch.long)
    for i, sent in enumerate(int_lists):
        sent = sent[:max_len]                       # troncage
        tensor[i, :len(sent)] = torch.tensor(sent)  # le reste reste à PAD_ID
    return tensor

def feat_value(feats, name):
    """Renvoie la valeur du trait `name` pour un mot, ou "<N/A>" s'il ne l'a pas.
    Ex : feat_value({"Gender": "Fem", "Number": "Sing"}, "Number") -> "Sing"."""
    if not feats or name not in feats:
        return "<N/A>"
    return feats[name]


def encode_corpus(path, vocab=None):
    """Lit un corpus et encode chaque phrase en caractères (in_enc), fins de mots (ends)
    et valeurs du trait (tags). Si vocab est None (train) : on construit les vocabulaires."""
    train_mode = vocab is None
    if train_mode:
        vocab = {"chars": {"<pad>": 0, "<unk>": 1, "<esp>": 2}, "feats": {"<PAD>": 0, "<N/A>": 1}}
    all_chars, all_ends, all_tags = [], [], []
    with open(path, encoding="UTF-8") as f:
        for sent in CoNLLUReader(f).readConllu():
            in_enc, ends = encode_chars([tok["form"] for tok in sent], vocab["chars"], add=train_mode)
            tags = []
            for tok in sent:
                t = feat_value(tok["feats"], args.feat)
                if train_mode:
                    vocab["feats"].setdefault(t, len(vocab["feats"]))
                tags.append(vocab["feats"].get(t, 1))
            all_chars.append(in_enc); all_ends.append(ends); all_tags.append(tags)
    return all_chars, all_ends, all_tags, vocab


def crop(all_chars, all_ends, all_tags, max_c, max_w):
    """Coupe les phrases trop longues de façon COHÉRENTE : on ne garde que les mots
    dont la dernière lettre tient dans les max_c caractères, et au plus max_w mots."""
    for i in range(len(all_chars)):
        n = sum(1 for e in all_ends[i] if e < max_c)     # mots entièrement visibles
        n = min(n, max_w)
        all_ends[i], all_tags[i] = all_ends[i][:n], all_tags[i][:n]
        all_chars[i] = all_chars[i][:max_c]


def perf(model, dev_loader, criterion):
    """Calcule la loss moyenne et l'accuracy (sans le padding) sur le dev."""
    model.eval()                                    # désactive le dropout
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():                           # pas de gradients sur le dev
        for x, e, y in dev_loader:
            logits = model(x, e)                       # (B, L, nb_étiquettes)
            total_loss += criterion(logits.transpose(1, 2), y).item()
            t_hat = logits.argmax(dim=2)            # (B, L) étiquettes prédites
            mask = (y != PAD_ID)                    # on ignore le padding
            correct += ((t_hat == y) * mask).sum().item()
            total += mask.sum().item()
    return total_loss / len(dev_loader), correct / total


def fit(model, train_loader, dev_loader, epochs):
    """Entraîne le modèle et garde les paramètres de la meilleure epoch (dev_loss minimale)."""
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = torch.optim.Adam(model.parameters())
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()                               # active le dropout
        total_loss = 0
        for x, e, y in train_loader:
            optimizer.zero_grad()                   # (a) remise à zéro des gradients
            logits = model(x, e)                    # (b) prédiction : 2 entrées
            loss = criterion(logits.transpose(1, 2), y)   # calcul de l'erreur
            loss.backward()                         # (c) calcul des gradients
            optimizer.step()                        #     mise à jour des paramètres
            total_loss += loss.item()
        dev_loss, dev_acc = perf(model, dev_loader, criterion)
        print(f"Epoch {epoch+1} : train_loss = {total_loss/len(train_loader):.4f} "
              f"| dev_loss = {dev_loss:.4f} | dev_acc = {dev_acc:.4f}")
        if dev_loss < best_loss:                    # meilleure epoch jusqu'ici ?
            best_loss, best_epoch = dev_loss, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)               # on garde le meilleur modèle
    print(f"Meilleur modèle : epoch {best_epoch} (dev_loss = {best_loss:.4f})")


# --- 1. et 2. Lecture et encodage du train (vocabulaires) puis du dev ---
c_train, e_train, t_train, vocab = encode_corpus(args.train)
c_dev, e_dev, t_dev, _ = encode_corpus(args.dev, vocab)
print("Caractères :", len(vocab["chars"]), "| valeurs du trait", args.feat, ":", list(vocab["feats"]))

# --- 3. Troncage cohérent, padding, batches (2 entrées : in_enc et ends ; 1 sortie) ---
crop(c_train, e_train, t_train, args.max_c, args.max_w)
crop(c_dev, e_dev, t_dev, args.max_c, args.max_w)
train_loader = Util.dataloader([pad_tensor(c_train, args.max_c), pad_tensor(e_train, args.max_w)],
                               [pad_tensor(t_train, args.max_w)], batch_size=16, shuffle=True)
dev_loader   = Util.dataloader([pad_tensor(c_dev, args.max_c), pad_tensor(e_dev, args.max_w)],
                               [pad_tensor(t_dev, args.max_w)], batch_size=16, shuffle=False)

# --- 4. Création et entraînement du modèle ---
model = CharGRUTagger(args.d_embed, args.d_hidden, len(vocab["chars"]), len(vocab["feats"]))
fit(model, train_loader, dev_loader, epochs=args.epochs)

# --- 5. Sauvegarde : paramètres + vocabulaires + hyper-paramètres ---
torch.save({
    "model": model.state_dict(),
    "vocab": vocab,
    "feat": args.feat,
    "hyper": {"d_embed": args.d_embed, "d_hidden": args.d_hidden,
              "d_in": len(vocab["chars"]), "d_out": len(vocab["feats"])},
}, args.model)
print("Modèle sauvegardé dans", args.model)
