"""
Detection of the functions that modify the state in place, which is only safe
when the engine copies the state on each substep.
"""
import copyreg
import pickle
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import chain
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
from pandas import DataFrame, Index, Series  # type: ignore

from cadCAD.engine.simulation import Simulation, SimulationRun
from cadCAD.types import State, StateHistory
from cadCAD.utils import function_name


@dataclass(frozen=True)
class StateMutation:
    """A function that modified the value of a state variable in place, and the first time on which it did so."""
    function: str
    variable: str
    simulation: int
    subset: int
    run: int
    timestep: int
    substep: int


def find_mutations(run: SimulationRun) -> List[StateMutation]:
    """Execute a run without copying the state, while looking for changes to it after each call to a function."""
    simulation = _WatchedSimulation(run)
    simulation.execute()
    return list(simulation.mutations.values())


class _WatchedSimulation(Simulation):
    def __init__(self, run: SimulationRun) -> None:
        env_processes = {
            variable: [self.watch(f) for f in process] if isinstance(process, list)
            else self.watch(process) if callable(process) else process
            for variable, process in run.env_processes.items()
        }
        super().__init__(replace(
            run,
            deepcopy_off=True,
            initial_state=deepcopy(run.initial_state),
            env_processes=env_processes,
            policy_ops=[self.watch(f) for f in run.policy_ops],
        ))
        self.blocks = [
            (
                [(name, suf, suf and self.watch(suf, call)) for name, suf, call in sufs],
                [(policy, self.watch(policy, call)) for policy, call in policies],
            )
            for sufs, policies in self.blocks
        ]
        self.mutations: Dict[Tuple[str, str], StateMutation] = {}
        self.previous: State = {}

    def watch(self, function: Callable, call: Optional[Callable] = None) -> Callable:
        def watched(*args):
            result = (call or function)(*args)
            self.find_changes(function)
            return result
        return watched

    def execute_substep(self, block, timestep: int, substep: int, history: StateHistory, previous: State) -> State:
        # Without deep copies, this record has the same objects as the state that is given to the functions
        self.previous = previous
        self.take_snapshot()
        return super().execute_substep(block, timestep, substep, history, previous)

    def take_snapshot(self) -> None:
        self.copies: Dict[int, Any] = {}
        self.snapshot = deepcopy(self.previous, self.copies)
        self.contents = _serialized(self.previous)

    def find_changes(self, function: Callable) -> None:
        contents = _serialized(self.previous)
        if contents is not None and contents == self.contents:
            return  # Which is much faster than comparing each of the objects

        missing = object()
        changed = [
            variable for variable in {**self.snapshot, **self.previous}
            if not _is_same(self.previous.get(variable, missing), self.snapshot.get(variable, missing), self.copies)
        ]
        for variable in changed:
            name = function_name(function)
            self.mutations.setdefault((name, variable), StateMutation(
                name, variable, self.run.simulation_id, self.run.subset_id, self.run_label, self.timestep, self.substep))
        if changed:
            self.take_snapshot()
        else:
            self.contents = contents


def _serialized(state: State) -> Optional[bytes]:
    """
    The contents of the state, if they can be pickled.

    The same bytes mean that nothing changed, while different ones can also
    come from an attribute that an object filled in when it was read.
    """
    try:
        return pickle.dumps(state, pickle.HIGHEST_PROTOCOL)
    except Exception:
        return None


def _is_same(value: Any, copied: Any, copies: Dict[int, Any]) -> bool:
    """
    Whether an object has the contents that it had when it was deep copied.

    Most classes do not define what makes two of their objects equal, and so
    they are compared by the parts that `deepcopy` would copy. `copies` are the
    copies that it made, by the `id` of the original object.
    """
    # Objects can refer to each other. Having a reference to the pairs prevents their `id` from being reused
    compared: Dict[Tuple[int, int], Any] = {}
    pending = [(value, copied)]
    while pending:
        a, b = pending.pop()
        if a is b or (id(a), id(b)) in compared:
            continue
        compared[id(a), id(b)] = (a, b)
        try:
            pairs = _pairs(a, b, copies) if type(a) is type(b) else None
        except Exception:  # There is no way of telling what is on it
            pairs = None
        if pairs is None:
            return False
        pending.extend(pairs)
    return True


def _pairs(a: Any, b: Any, copies: Dict[int, Any]) -> Optional[Iterable[Tuple[Any, Any]]]:
    """The items that must be the same for two objects of one type to be so, or None if they are already different."""
    kind = type(a)
    if kind in (bool, int, float, complex, str, bytes):
        return () if a == b or (a != a and b != b) else None  # NaN is not equal to itself
    if kind in (list, tuple):
        return zip(a, b) if len(a) == len(b) else None
    if kind is dict:
        return zip(chain.from_iterable(a.items()), chain.from_iterable(b.items())) if len(a) == len(b) else None
    if kind in (set, frozenset):
        pairs = [(item, copies.get(id(item), item)) for item in a]
        return pairs if len(a) == len(b) and all(item in b for _, item in pairs) else None
    if kind is np.ndarray:
        if a.dtype != b.dtype or a.shape != b.shape:
            return None
        if a.dtype.hasobject:
            return zip(a.ravel().tolist(), b.ravel().tolist())
        return () if a.tobytes() == b.tobytes() else None
    if isinstance(a, (DataFrame, Series, Index)):
        return () if a.equals(b) else None
    return [(_parts(a), _parts(b))]


def _parts(value: Any) -> Any:
    """What `deepcopy` uses for creating a copy of an object, without the function that puts it together."""
    reduce = copyreg.dispatch_table.get(type(value))
    reduced = reduce(value) if reduce else value.__reduce_ex__(4)
    if isinstance(reduced, str):
        return reduced
    _, args, state, items, pairs = (*reduced, None, None, None)[:5]
    if isinstance(state, tuple) and len(state) == 2:  # The second item has the `__slots__`
        state = (_without_caches(type(value), state[0]), state[1])
    return args, _without_caches(type(value), state), list(items or ()), list(pairs or ())


def _without_caches(cls: type, attributes: Any) -> Any:
    """Ignore the attributes that are filled in by just reading an object, as `networkx` graphs have."""
    if not isinstance(attributes, dict):
        return attributes
    return {
        name: value for name, value in attributes.items()
        if not (isinstance(name, str) and (
            name.startswith('__') and name.endswith('__')
            or isinstance(getattr(cls, name, None), cached_property)))
    }
