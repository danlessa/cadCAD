"""
Helpers that nothing in cadCAD uses anymore.

They are still importable from the modules where they used to be, with a
`DeprecationWarning`, so that existing models keep working for one more release.
"""
import warnings
from collections import defaultdict
from datetime import datetime
from functools import reduce
from itertools import product
from typing import Any, Callable, Iterable

from pandas import DataFrame  # type: ignore


def forward(module: str, names: Iterable[str]) -> Callable[[str], Any]:
    """A module level `__getattr__` that provides `names` from here, with a warning."""
    available = frozenset(names)

    def __getattr__(name: str) -> Any:
        if name not in available:
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        warnings.warn(f"`{module}.{name}` is deprecated and will be removed", DeprecationWarning, stacklevel=2)
        return globals()[name]
    return __getattr__


## From cadCAD.utils

class SilentDF(DataFrame):
    def __repr__(self):
        return str(hex(id(DataFrame)))


class IndexCounter:
    def __init__(self):
        self.i = 0

    def __call__(self):
        self.i += 1
        return self.i


def append_dict(dict, new_dict):
    dict.update(new_dict)
    return dict


def arrange_cols(df, reverse=False):
    session_metrics = ['session_id', 'user_id', 'simulation_id', 'run_id']
    sys_metrics = ['run', 'timestep', 'substep']
    result_cols = list(set(df.columns) - set(session_metrics) - set(sys_metrics))
    result_cols.sort(reverse=reverse)
    return df[session_metrics + sys_metrics + result_cols]


def compose(*functions):
    return reduce(lambda f, g: lambda x: f(g(x)), functions, lambda x: x)


def pipe(x):
    return x


def print_pipe(x):
    print(x)
    return x


def tupalize(k, vs):
    if isinstance(vs, list):
        return [(k, v) for v in vs]
    return [(k, vs)]


def flattenDict(l):
    return [dict(items) for items in product(*(tupalize(k, vs) for k, vs in l.items()))]


def flatten(l):
    if isinstance(l, dict):
        return flattenDict(l)
    return [item for sublist in l for item in sublist]


def flatMap(f, collection):
    return flatten(list(map(f, collection)))


def dict_filter(dictionary, condition):
    return {k: v for k, v in dictionary.items() if condition(v)}


def get_max_dict_val_len(g):
    return len(max(g.values(), key=len))


def tabulate_dict(d):
    max_len = get_max_dict_val_len(d)
    return {k: vl if len(vl) == max_len else vl + [vl[-1]] * (max_len - 1) for k, vl in d.items()}


def flatten_tabulated_dict(d):
    dl = [{} for _ in range(get_max_dict_val_len(d))]
    for k, vl in d.items():
        for i, v in enumerate(vl):
            dl[i][k] = v
    return dl


def contains_type(_collection, type):
    return any(isinstance(x, type) for x in _collection)


def drop_right(l, n):
    return l[:len(l) - n]


def key_filter(l, keyname):
    return [v[keyname] for v in (l if isinstance(l, list) else l.values())]


def groupByKey(l):
    d = defaultdict(list)
    for key, value in l:
        d[key].append(value)
    return list(d.items()).pop()


def rename(new_name, f):
    f.__name__ = new_name
    return f


def curry_pot(f, *argv):
    if len(argv) not in (3, 4):
        raise TypeError('curry_pot() needs 3 or 4 positional arguments')
    if f.__name__[0:5] != 'sweep':
        return f(*argv)
    for arg in argv:
        f = f(arg)
    return f


## From cadCAD.engine.utils

def datetime_range(start, end, delta, dt_format='%Y-%m-%d %H:%M:%S'):
    current, last = datetime.strptime(start, dt_format), datetime.strptime(end, dt_format)
    result = []
    while current < last:
        result.append(current.strftime(dt_format))
        current += delta
    return result + [end]


def last_index(l):
    return len(l) - 1


def retrieve_state(l, offset):
    return l[last_index(l) + offset + 1]


## From cadCAD.configuration.utils

def state_update(y, x):
    return lambda var_dict, sub_step, sL, s, _input, **kwargs: (y, x)


def policy(y, x):
    return lambda _g, step, sL, s, **kwargs: {y: x}


def genereate_psubs(policy_grid, states_grid, policies, state_updates):
    return [
        {
            'policies': {k: v for k, v in policies.items() if k in policy_ids},
            'variables': {k: v for k, v in state_updates.items() if k in state_list},
        }
        for policy_ids, state_list in zip(policy_grid, states_grid)
    ]
