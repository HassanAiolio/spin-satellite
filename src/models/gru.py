from torch import nn

from src.models.mlp import MLP

# le GRU lit les mesures 5 par 5, il a 5 fois moins de pas à faire
PAQUET = 5


class Observateur(nn.Module):
    def __init__(self, largeur):
        super().__init__()
        self.gru = nn.GRU(3 * PAQUET, largeur, batch_first=True)
        self.correction = nn.Linear(largeur, 3)
        self.fiche = nn.Linear(largeur, 3)
        # le MLP des autres expériences, la fiche prend la place des inerties
        self.mlp = MLP(largeur, cond_I=True)

    def lire(self, mesures):
        paquets = mesures.reshape(len(mesures), -1, 3 * PAQUET)
        memoire = self.gru(paquets)[1][-1]
        # la dernière mesure est bruitée, le GRU la corrige avec tout ce qu'il a lu avant
        return mesures[:, -1] + self.correction(memoire), self.fiche(memoire)

    def rollout(self, mesures, n_pas, dt):
        x0, fiche = self.lire(mesures)
        return self.mlp.rollout(x0, fiche, n_pas, dt)
