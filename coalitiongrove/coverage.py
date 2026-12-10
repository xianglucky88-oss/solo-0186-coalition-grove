"""Find inclusion-minimal reveal patterns whose empirical support is absent."""
from .coalitions import members


def unsupported(game):
    gaps = []
    for mask, probability in enumerate(game.support):
        if probability == 0 and all(game.support[mask ^ (1 << i)] > 0 for i in members(mask)):
            gaps.append(tuple(game.names[j] for j in members(mask)))
    return tuple(gaps)
