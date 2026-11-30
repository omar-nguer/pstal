import torch
from torch import nn

class GRUTagger(nn.Module):
    """Étiqueteur POS : Embedding -> GRU -> Linear, une prédiction par mot."""

    def __init__(self, d_embed, d_hidden, d_in, d_out):
        super().__init__()
        self.embed = nn.Embedding(d_in, d_embed, padding_idx=0)   # d_in = taille vocab mots
        self.gru = nn.GRU(d_embed, d_hidden, batch_first=True, bias=False)
        self.dropout = nn.Dropout(0.1)
        self.decision = nn.Linear(d_hidden, d_out)                # d_out = nb d'étiquettes

    def forward(self, idx_words):
        embedded = self.embed(idx_words)        # (B, L)          -> (B, L, d_embed)
        hidden = self.gru(embedded)[0]          # (B, L, d_embed) -> (B, L, d_hidden). ""[0] : son état à chaque mot, de forme (16, 40, 100) ;[1] : seulement son état après le dernier mot, une sorte de résumé de la phrase, de forme (1, 16, 100).""
        return self.decision(self.dropout(hidden))  # -> (B, L, d_out)

# ============================================================================
# TP2 étape 3 : étiqueteur à base de CARACTÈRES
# ============================================================================

PAD_ID, UNK_ID, ESP_ID = 0, 1, 2     # caractères spéciaux : padding, inconnu, espace entre mots


def encode_chars(forms, char_vocab, add=False):
    """Transforme une phrase (liste de mots) en caractères numérotés + positions des fins de mots.
    Ex : ["La", "gare"] -> in_enc = [<pad>, L, a, <esp>, g, a, r, e] (en numéros), ends = [2, 7].
    Si add=True (train), les caractères nouveaux sont ajoutés au vocabulaire."""
    in_enc, ends = [PAD_ID], []              # la position 0 est toujours <pad>
    for i, word in enumerate(forms):
        if i > 0:
            in_enc.append(ESP_ID)            # <esp> entre deux mots
        for c in word:
            if add:
                char_vocab.setdefault(c, len(char_vocab))
            in_enc.append(char_vocab.get(c, UNK_ID))   # caractère inconnu -> <unk>
        ends.append(len(in_enc) - 1)         # position de la dernière lettre du mot
    return in_enc, ends


class CharGRUTagger(nn.Module):
    """Embedding de caractères -> GRU sur les caractères -> gather (fins de mots) -> Linear."""

    def __init__(self, d_embed, d_hidden, d_in, d_out):
        super().__init__()
        self.embed = nn.Embedding(d_in, d_embed, padding_idx=PAD_ID)   # d_in = taille vocab caractères
        self.gru = nn.GRU(d_embed, d_hidden, batch_first=True, bias=False, bidirectional=False)
        self.dropout = nn.Dropout(0.1)
        self.decision = nn.Linear(d_hidden, d_out)                    # d_out = nb de valeurs du trait

    def forward(self, in_enc, ends):
        emb = self.embed(in_enc)                       # (B, max_c)           -> (B, max_c, d_embed)
        rnn_out = self.gru(emb)[0]                     # (B, max_c, d_embed)  -> (B, max_c, d_hidden) : un vecteur par CARACTÈRE
        idx = ends.unsqueeze(2).expand(-1, -1, rnn_out.shape[2])   # (B, max_w) -> (B, max_w, d_hidden)
        word_h = rnn_out.gather(1, idx)                # (B, max_w, d_hidden) : un vecteur par MOT (sa dernière lettre)
        return self.decision(self.dropout(word_h))     # (B, max_w, d_out)


# ============================================================================
# TP2 étape 4 : modèle MULTI-TÂCHES (une couche de décision par trait)
# ============================================================================

class CharMultiTagger(nn.Module):
    """Embedding de caractères -> GRU -> gather, PARTAGÉS par tous les traits,
    puis une couche Linear par trait morphologique (Number, Gender, Tense...)."""

    def __init__(self, d_embed, d_hidden, d_in, d_outs):
        """d_outs : dictionnaire {nom du trait : nombre de valeurs}, ex. {"Gender": 4, "Number": 4}."""
        super().__init__()
        self.embed = nn.Embedding(d_in, d_embed, padding_idx=PAD_ID)
        self.gru = nn.GRU(d_embed, d_hidden, batch_first=True, bias=False, bidirectional=False)
        self.dropout = nn.Dropout(0.1)
        # ModuleDict : un dictionnaire de couches que PyTorch "voit" (ses paramètres sont entraînés)
        self.decisions = nn.ModuleDict({name: nn.Linear(d_hidden, n) for name, n in d_outs.items()})

    def forward(self, in_enc, ends):
        emb = self.embed(in_enc)                                   # (B, max_c, d_embed)
        rnn_out = self.gru(emb)[0]                                 # (B, max_c, d_hidden)
        idx = ends.unsqueeze(2).expand(-1, -1, rnn_out.shape[2])
        word_h = self.dropout(rnn_out.gather(1, idx))              # (B, max_w, d_hidden) : un vecteur par mot
        # le MÊME vecteur de mot passe dans chaque couche de décision -> un tuple de sorties
        return tuple(layer(word_h) for layer in self.decisions.values())   # chacune (B, max_w, nb_valeurs)
