"""Superset sums and subset Möbius inversion on a dense Boolean cube."""
def superset_sum(values, width):
    projected = list(values)
    for j in range(width):
        bit = 1 << j
        for mask in range(len(projected)):
            if not mask & bit:
                projected[mask] += projected[mask | bit]
    return projected


def mobius(values, width):
    differences = list(values)
    for j in range(width):
        bit = 1 << j
        for mask in range(len(differences)):
            if mask & bit:
                differences[mask] -= differences[mask ^ bit]
    return tuple(differences)
