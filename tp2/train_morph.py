import sys
sys.path.append("../../pstal-etu/lib")
import argparse
import copy
import torch
from torch import nn
from conllulib import CoNLLUReader, Util
from model import CharMultiTagger, encode_chars

PAD_ID = 0      # numéro du padding : fixe, ce n'est pas un réglage

# --- 0. Arguments de la ligne de commande ---
parser = argparse.ArgumentParser(description="Entraîne un analyseur morphologique multi-tâches à base de caractères.")
parser.add_argument("--train", required=True, help="corpus d'entraînement (CoNLL-U)")
parser.add_argument("--dev", required=True, help="corpus de développement (CoNLL-U)")
parser.add_argument("--model", default="morph.pt", help="fichier où sauvegarder le modèle")
parser.add_argument("--feats", nargs="*", default=None,
                    help="traits à prédire (ex : --feats Number Gender). Par défaut : tous ceux du train")
parser.add_argument("--epochs", type=int, default=20, help="nombre d'epochs")
parser.add_argument("--max-c", type=int, default=200, help="nombre max de caractères par phrase")
parser.add_argument("--max-w", type=int, default=40, help="nombre max de mots par phrase")
parser.add_argument("--d-embed", type=int, default=50, help="taille des embeddings de caractères")
parser.add_argument("--d-hidden", type=int, default=100, help="taille de l'état caché du GRU")
parser.add_argument("--seed", type=int, default=42, help="graine du hasard (reproductibilité)")
args = parser.parse_args()
Util.init_seed(args.seed)


def pad_tensor(int_lists, max_len):
    """Liste de listes d'entiers -> tenseur (nb_phrases, max_len), tronqué et complété par PAD_ID."""
    tensor = torch.full((len(int_lists), max_len), PAD_ID, dtype=torch.long)
    for i, sent in enumerate(int_lists):
        sent = sent[:max_len]
        tensor[i, :len(sent)] = torch.tensor(sent)
    return tensor


def feat_value(feats, name):
    """Valeur du trait `name` pour un mot, ou "<N/A>" s'il ne l'a pas."""
    if not feats or name not in feats:
        return "<N/A>"
    return feats[name]


def encode_corpus(path, feat_names, vocab=None):
    """Encode chaque phrase en caractères (in_enc), fins de mots (ends),
    et une liste d'étiquettes PAR TRAIT (tags[nom_du_trait]).
    Si vocab est None (train) : on construit les vocabulaires (un par trait)."""
    train_mode = vocab is None
    if train_mode:
        vocab = {"chars": {"<pad>": 0, "<unk>": 1, "<esp>": 2},
                 "feats": {name: {"<PAD>": 0, "<N/A>": 1} for name in feat_names}}
    all_chars, all_ends = [], []
    all_tags = {name: [] for name in feat_names}
    with open(path, encoding="UTF-8") as f:
        for sent in CoNLLUReader(f).readConllu():
            in_enc, ends = encode_chars([tok["form"] for tok in sent], vocab["chars"], add=train_mode)
            all_chars.append(in_enc)
            all_ends.append(ends)
            for name in feat_names:                          # une liste d'étiquettes par trait
                v = vocab["feats"][name]
                tags = []
                for tok in sent:
                    t = feat_value(tok["feats"], name)
                    if train_mode:
                        v.setdefault(t, len(v))
                    tags.append(v.get(t, 1))                  # valeur inconnue -> <N/A>
                all_tags[name].append(tags)
    return all_chars, all_ends, all_tags, vocab


def crop(all_chars, all_ends, all_tags, max_c, max_w):
    """Coupe les phrases trop longues de façon cohérente : on ne garde que les mots dont
    la dernière lettre tient dans les max_c caractères, et au plus max_w mots."""
    for i in range(len(all_chars)):
        n = min(sum(1 for e in all_ends[i] if e < max_c), max_w)
        all_ends[i] = all_ends[i][:n]
        for name in all_tags:
            all_tags[name][i] = all_tags[name][i][:n]
        all_chars[i] = all_chars[i][:max_c]


def total_loss(criterion, outputs, ys):
    """Somme des losses des différents traits : un seul backward corrigera tout le réseau."""
    return sum(criterion(out.transpose(1, 2), y) for out, y in zip(outputs, ys))


def perf(model, dev_loader, criterion):
    """Sur le dev : loss moyenne, accuracy moyenne des traits, et accuracy "tous traits justes"."""
    model.eval()
    loss, correct_feat, correct_word, total = 0, 0, 0, 0
    with torch.no_grad():
        for x, e, *ys in dev_loader:                  # 2 entrées, puis une sortie par trait
            outputs = model(x, e)
            loss += total_loss(criterion, outputs, ys).item()
            mask = (ys[0] != PAD_ID)                  # même padding pour tous les traits
            all_ok = mask.clone()
            for out, y in zip(outputs, ys):
                ok = (out.argmax(dim=2) == y) & mask
                correct_feat += ok.sum().item()
                all_ok &= ok                          # le mot est juste si TOUS ses traits le sont
            correct_word += all_ok.sum().item()
            total += mask.sum().item()
    n_feats = len(ys)
    return loss / len(dev_loader), correct_feat / (total * n_feats), correct_word / total


def fit(model, train_loader, dev_loader, epochs):
    """Entraîne le modèle et garde les paramètres de la meilleure epoch (dev_loss minimale)."""
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = torch.optim.Adam(model.parameters())
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for x, e, *ys in train_loader:
            optimizer.zero_grad()
            outputs = model(x, e)                     # un tuple : une sortie par trait
            loss = total_loss(criterion, outputs, ys) # somme des losses de tous les traits
            loss.backward()                           # un seul backward pour toutes les tâches
            optimizer.step()
            train_loss += loss.item()
        dev_loss, acc_feat, acc_word = perf(model, dev_loader, criterion)
        print(f"Epoch {epoch+1} : train_loss = {train_loss/len(train_loader):.4f} | dev_loss = {dev_loss:.4f} "
              f"| acc par trait = {acc_feat:.4f} | acc mot entier = {acc_word:.4f}")
        if dev_loss < best_loss:
            best_loss, best_epoch = dev_loss, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(f"Meilleur modèle : epoch {best_epoch} (dev_loss = {best_loss:.4f})")


# --- 1. Liste des traits à prédire ---
if args.feats:
    feat_names = sorted(args.feats)
else:
    with open(args.train, encoding="UTF-8") as f:
        feat_names = sorted(CoNLLUReader(f).morph_feats())   # fonction du prof : tous les traits du corpus
print(f"{len(feat_names)} traits :", feat_names)

# --- 2. Lecture et encodage du train (vocabulaires) puis du dev ---
c_train, e_train, t_train, vocab = encode_corpus(args.train, feat_names)
c_dev, e_dev, t_dev, _ = encode_corpus(args.dev, feat_names, vocab)
print("Caractères :", len(vocab["chars"]))

# --- 3. Troncage cohérent, padding, batches (2 entrées, une sortie par trait) ---
crop(c_train, e_train, t_train, args.max_c, args.max_w)
crop(c_dev, e_dev, t_dev, args.max_c, args.max_w)
train_loader = Util.dataloader([pad_tensor(c_train, args.max_c), pad_tensor(e_train, args.max_w)],
                               [pad_tensor(t_train[n], args.max_w) for n in feat_names],
                               batch_size=16, shuffle=True)
dev_loader   = Util.dataloader([pad_tensor(c_dev, args.max_c), pad_tensor(e_dev, args.max_w)],
                               [pad_tensor(t_dev[n], args.max_w) for n in feat_names],
                               batch_size=16, shuffle=False)

# --- 4. Création et entraînement du modèle ---
d_outs = {name: len(vocab["feats"][name]) for name in feat_names}
model = CharMultiTagger(args.d_embed, args.d_hidden, len(vocab["chars"]), d_outs)
fit(model, train_loader, dev_loader, epochs=args.epochs)

# --- 5. Sauvegarde : paramètres + vocabulaires + hyper-paramètres ---
torch.save({
    "model": model.state_dict(),
    "vocab": vocab,
    "feat_names": feat_names,
    "hyper": {"d_embed": args.d_embed, "d_hidden": args.d_hidden,
              "d_in": len(vocab["chars"]), "d_outs": d_outs},
}, args.model)
print("Modèle sauvegardé dans", args.model)
