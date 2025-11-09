from typing import Sequence, Hashable, List, Any
from random import Random


def group_random_partition(sequence: Sequence[Hashable], ratio: float, seed: Any = None) -> List[bool]:
    groups = list(set(sequence))
    count = int(round(ratio * len(groups)))
    groups = set(Random(seed).sample(groups, count))

    return [item in groups for item in sequence]


def apply_with_prob(prob: float) -> bool:
    return Random().uniform(0,1) < prob
