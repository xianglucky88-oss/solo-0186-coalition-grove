"""Compute the revealed-feature agreement mask for one reference row."""
def matching_mask(candidate, target):
    return sum(1 << i for i, (left, right) in enumerate(zip(candidate, target, strict=True))
               if left == right)
