"""Bitmask traversal for exact feature coalition games."""
def masks(width):
    return range(1 << width)


def members(mask):
    for feature in range(mask.bit_length()):
        if mask & (1 << feature):
            yield feature


def subsets(mask):
    value = mask
    while value:
        yield value
        value = (value - 1) & mask
    yield 0
