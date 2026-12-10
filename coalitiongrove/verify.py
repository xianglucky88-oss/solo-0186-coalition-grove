"""Independently reconstruct all game values from the pure dividends."""
from .coalitions import subsets
from .dividends import dividends


def verify(game, explanation, matrix=None):
    values = game.require_complete()
    effects = tuple(v for _, v in explanation.effects)
    pure = dividends(game)
    matrix_valid = True
    if matrix is not None:
        matrix_valid = (len(matrix) == len(effects) and all(len(row) == len(effects) for row in matrix)
                        and tuple(map(sum, matrix)) == effects and tuple(zip(*matrix)) == matrix)
    return (game.names == tuple(k for k, _ in explanation.effects) and
            explanation.method == game.method and explanation.baseline == values[0] and
            explanation.prediction == values[-1] and explanation.baseline + sum(effects) == values[-1] and
            all(sum(pure[subset] for subset in subsets(mask)) == score for mask, score in enumerate(values))
            and matrix_valid)
