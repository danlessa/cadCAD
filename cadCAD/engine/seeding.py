"""
Random streams for simulation runs.

Models usually draw from the global `numpy.random` and `random` generators.
Worker processes start as copies of their parent, so without intervention every
Monte Carlo run executed in parallel would draw the same numbers.
"""
import random
from contextlib import contextmanager
from typing import Iterator, List, NamedTuple, Optional

import numpy as np


class RunSeed(NamedTuple):
    """The seeds of the two global generators for a single run."""
    numpy: List[int]
    stdlib: int


def spawn_run_seeds(count: int) -> List[RunSeed]:
    """
    One distinct seed per run, drawn from the global generators. Calling
    `numpy.random.seed` or `random.seed` before an execution therefore makes
    the corresponding streams reproducible.
    """
    root = np.random.SeedSequence(np.random.randint(0, 2**32, size=4, dtype=np.uint32).tolist())
    return [
        RunSeed(numpy=child.generate_state(8).tolist(), stdlib=random.getrandbits(128))
        for child in root.spawn(count)
    ]


@contextmanager
def seeded(seed: Optional[RunSeed]) -> Iterator[None]:
    """Seed the global generators, and restore their previous state on exit."""
    if seed is None:
        yield
        return
    numpy_state, stdlib_state = np.random.get_state(), random.getstate()
    np.random.seed(seed.numpy)
    random.seed(seed.stdlib)
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(stdlib_state)
