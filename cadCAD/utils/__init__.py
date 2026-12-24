import inspect
from typing import Any, Callable

from cadCAD import _legacy

__getattr__ = _legacy.forward(__name__, [
    'IndexCounter', 'SilentDF', 'append_dict', 'arrange_cols', 'compose', 'contains_type', 'curry_pot', 'dict_filter',
    'drop_right', 'flatMap', 'flatten', 'flattenDict', 'flatten_tabulated_dict', 'get_max_dict_val_len', 'groupByKey',
    'key_filter', 'pipe', 'print_pipe', 'rename', 'tabulate_dict', 'tupalize',
])


def name_after(f: Callable, wrapper: Callable) -> Callable:
    """Make the messages about `wrapper` have the name of the function of the user that it calls."""
    setattr(wrapper, '_named_after', f)
    return wrapper


def function_name(f: Callable) -> str:
    while hasattr(f, '_named_after'):
        f = f._named_after
    return getattr(f, '__qualname__', None) or repr(f)


def with_additional_objs(f: Callable, n_args: int, additional_objs: Any) -> Callable:
    """
    Make a model function callable with its `n_args` standard arguments.

    `additional_objs` is given to the functions that take one more positional
    argument. If that argument is optional then it only gets the objects when
    there are any, and so default values such as in `lambda ..., k=k` are kept.
    """
    try:
        parameters = list(inspect.signature(f).parameters.values())
    except (TypeError, ValueError):  # Some built-in callables have no signature
        return f

    positional = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if len(positional) > n_args:
        required = positional[n_args].default is inspect.Parameter.empty
    elif any(p.kind == p.VAR_POSITIONAL for p in parameters):
        required = False
    else:
        return f

    if required or additional_objs is not None:
        return lambda *args: f(*args, additional_objs)
    return f
