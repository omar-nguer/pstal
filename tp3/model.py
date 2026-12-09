import torch
from torch import nn

TARGET_UPOS = {"NOUN", "PROPN", "NUM"}   # seuls ces mots reçoivent un supersense


def word_embeddings(forms, tokenizer, bert):
    """Renvoie UN embedding contextuel par mot de la phrase, de forme (nb_mots, d).
    1. Le tokéniseur découpe les mots en sub-tokens.
    2. BERT (figé) donne un vecteur par sub-token.
    3. Pour chaque mot, on fait la moyenne des vecteurs de ses sub-tokens (alignement avec word_ids)."""
    tok_sent = tokenizer(forms, is_split_into_words=True, return_tensors="pt", truncation=True)
    with torch.no_grad():                                     # BERT est figé : pas de gradients
        sub_emb = bert(**tok_sent)["last_hidden_state"][0]    # (nb_sub_tokens, d)
    word_ids = tok_sent.word_ids()                            # ex : [None, 0, 0, 1, 2, 2, 2, 3, None]
    d = sub_emb.shape[1]
    result = torch.zeros(len(forms), d)
    for w in range(len(forms)):
        positions = [i for i, wid in enumerate(word_ids) if wid == w]   # sub-tokens du mot w
        if positions:                                         # (vide seulement si la phrase a été tronquée)
            result[w] = sub_emb[positions].mean(dim=0)        # moyenne -> un vecteur par mot
    return result


class SenseClassifier(nn.Module):
    """MLP : embedding contextuel d'un mot (d) -> scores des supersenses (nb_étiquettes)."""

    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_in, d_hidden),   # d_in = taille des embeddings du modèle (config.hidden_size)
            nn.ReLU(),                   # non-linéarité
            nn.Dropout(0.1),
            nn.Linear(d_hidden, d_out),  # d_out = nb de supersenses + "*" (softmax implicite dans la loss)
        )

    def forward(self, x):                # x : (B, d_in) -> (B, d_out)
        return self.mlp(x)
