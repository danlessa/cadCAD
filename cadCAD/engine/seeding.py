"""
Random streams for simulation runs.

Models usually draw from the global `numpy.random` and `random` generators.
Worker processes start as copies of their parent, so without intervention every
Monte Carlo run executed in parallel would draw the same numbers.
"""
import random
from contextlib import contextmanager
from typing import Iterator, List, NamedTuple, Optional, Sequence, Union

import numpy as np

Seed = Union[int, Sequence[int], np.random.SeedSequence]


class RunSeed(NamedTuple):
    """The seeds of the two global generators for a single run."""
    numpy: List[int]
    stdlib: int


def is_seed(value: object) -> bool:
    """
    Whether `value` can seed the runs of a model. Anything else, such as a
    dictionary of generators, is kept on the configuration as it is.
    """
    if isinstance(value, np.random.SeedSequence):
        return True
    if isinstance(value, (list, tuple)):
        return len(value) > 0 and all(is_seed(v) and not isinstance(v, (list, tuple)) for v in value)
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def model_run_seed(seed: Seed, subset_id: int, run_id: int) -> RunSeed:
    """The seed of one run of a model, which is the same in every execution mode."""
    if isinstance(seed, np.random.SeedSequence):
        entropy, spawn_key = seed.entropy, tuple(seed.spawn_key)
    else:
        entropy, spawn_key = seed, ()  # type: ignore
    child = np.random.SeedSequence(entropy, spawn_key=(*spawn_key, subset_id, run_id))
    words = child.generate_state(12).tolist()
    return RunSeed(numpy=words[:8], stdlib=_join(words[8:]))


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


def _join(words: Sequence[int]) -> int:
    return sum(word << (32 * i) for i, word in enumerate(words))
