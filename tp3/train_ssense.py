import sys
sys.path.append("../../pstal-etu/lib")
import argparse
import copy
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel
from conllulib import CoNLLUReader, Util
from model import SenseClassifier, word_embeddings, TARGET_UPOS

# --- 0. Arguments de la ligne de commande ---
parser = argparse.ArgumentParser(description="Entraîne un étiqueteur de supersenses sur des embeddings contextuels.")
parser.add_argument("--train", required=True, help="corpus d'entraînement (CoNLL-U)")
parser.add_argument("--dev", required=True, help="corpus de développement (CoNLL-U)")
parser.add_argument("--model", default="ssense.pt", help="fichier où sauvegarder le classifieur")
parser.add_argument("--bert", default="distilbert/distilbert-base-multilingual-cased",
                    help="modèle pré-entraîné Hugging Face (ex : almanach/camembert-base)")
parser.add_argument("--epochs", type=int, default=20, help="nombre d'epochs")
parser.add_argument("--d-hidden", type=int, default=256, help="taille de la couche cachée du MLP")
parser.add_argument("--seed", type=int, default=42, help="graine du hasard (reproductibilité)")
args = parser.parse_args()
Util.init_seed(args.seed)


def encode_corpus(path, tokenizer, bert, vocab=None):
    """Pour chaque NOM (upos dans TARGET_UPOS) du corpus : son embedding contextuel et son supersense.
    Renvoie X (nb_noms, d), y (nb_noms,) et le vocabulaire des supersenses."""
    train_mode = vocab is None
    if train_mode:
        vocab = {"*": 0}                       # "*" = pas de supersense annoté
    X, y = [], []
    with open(path, encoding="UTF-8") as f:
        for i, sent in enumerate(CoNLLUReader(f).readConllu()):
            emb = word_embeddings([tok["form"] for tok in sent], tokenizer, bert)   # (nb_mots, d)
            for w, tok in enumerate(sent):
                if tok["upos"] in TARGET_UPOS:                  # on ne garde que les noms
                    label = tok["frsemcor:noun"]
                    if train_mode:
                        vocab.setdefault(label, len(vocab))
                    X.append(emb[w])
                    y.append(vocab.get(label, 0))               # étiquette inconnue -> "*"
            if (i + 1) % 500 == 0:
                print(f"  {i+1} phrases encodées...")
    return torch.stack(X), torch.LongTensor(y), vocab


def perf(model, dev_loader, criterion):
    """Loss moyenne et accuracy sur le dev (pas de padding, donc pas de masque)."""
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for x, y in dev_loader:
            logits = model(x)                                   # (B, nb_étiquettes)
            total_loss += criterion(logits, y).item()
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
    return total_loss / len(dev_loader), correct / total


def fit(model, train_loader, dev_loader, epochs):
    """Entraîne le classifieur et garde les paramètres de la meilleure epoch (dev_loss minimale)."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        dev_loss, dev_acc = perf(model, dev_loader, criterion)
        print(f"Epoch {epoch+1} : train_loss = {total_loss/len(train_loader):.4f} "
              f"| dev_loss = {dev_loss:.4f} | dev_acc = {dev_acc:.4f}")
        if dev_loss < best_loss:
            best_loss, best_epoch = dev_loss, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(f"Meilleur modèle : epoch {best_epoch} (dev_loss = {best_loss:.4f})")


# --- 1. Charger le modèle pré-entraîné (figé) et son tokéniseur ---
print("Modèle pré-entraîné :", args.bert)
tokenizer = AutoTokenizer.from_pretrained(args.bert)
bert = AutoModel.from_pretrained(args.bert)
bert.eval()                                                     # mode évaluation : BERT ne sera pas entraîné

# --- 2. Calculer les embeddings contextuels des noms (une seule fois) ---
X_train, y_train, vocab = encode_corpus(args.train, tokenizer, bert)
X_dev, y_dev, _ = encode_corpus(args.dev, tokenizer, bert, vocab)
print("Noms : train", tuple(X_train.shape), "| dev", tuple(X_dev.shape), f"| {len(vocab)} étiquettes")

# --- 3. Batches : un exemple = un nom (pas de padding) ---
train_loader = Util.dataloader([X_train], [y_train], batch_size=32, shuffle=True)
dev_loader   = Util.dataloader([X_dev],   [y_dev],   batch_size=32, shuffle=False)

# --- 4. Création et entraînement du classifieur ---
d_in = bert.config.hidden_size                                  # 768 pour les modèles "base"
model = SenseClassifier(d_in, args.d_hidden, len(vocab))
fit(model, train_loader, dev_loader, epochs=args.epochs)

# --- 5. Sauvegarde : classifieur + vocabulaire + hyper-paramètres (dont le nom du modèle BERT) ---
torch.save({
    "model": model.state_dict(),
    "vocab": vocab,
    "bert": args.bert,
    "hyper": {"d_in": d_in, "d_hidden": args.d_hidden, "d_out": len(vocab)},
}, args.model)
print("Modèle sauvegardé dans", args.model)
