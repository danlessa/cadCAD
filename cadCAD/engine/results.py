import pickle
from typing import Any

import dill  # type: ignore


def serialize(value: Any) -> bytes:
    """`pickle.loads` restores it, regardless of which one of the libraries was needed."""
    try:
        return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # Slower, but it supports objects such as a lambda
        return dill.dumps(value)
