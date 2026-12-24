"""
Translation of the Partial State Update Blocks of a model into the lists of
functions that are executed on each substep.
"""
import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

from pandas import DataFrame  # type: ignore

from cadCAD.types import PolicyFunction, StateUpdateBlock, StateUpdateBlocks, StateUpdateFunction

# Names that were used by older versions
LEGACY_KEYS = {'behaviors': 'policies', 'states': 'variables'}


def identity_policy(_params, _substep, _history, _state) -> Dict[str, int]:
    return {'identity': 0}


def identity_update(variable: str) -> StateUpdateFunction:
    def state_identity(_params, _substep, _history, state, _signals) -> Tuple[str, Any]:
        return variable, state[variable]
    return state_identity


def normalize_blocks(blocks: Union[StateUpdateBlocks, Mapping[Any, StateUpdateBlock]]) -> List[Dict[str, Dict[str, Callable]]]:
    """The blocks as a list of dictionaries with `policies` and `variables` keys."""
    if isinstance(blocks, Mapping):
        if len(blocks) > 0:
            warnings.warn(
                "The use of a dictionary to describe Partial State Update Blocks will be deprecated. Use a list instead.",
                FutureWarning)
        blocks = list(blocks.values())

    normalized = []
    for block in blocks:
        functions: Dict[str, Any] = {LEGACY_KEYS.get(key, key): value for key, value in block.items()}
        normalized.append({
            key: {name: f for name, f in (functions.get(key) or {}).items() if f is not None}
            for key in ('policies', 'variables')
        })
    return normalized


# The State Update Functions of a block, with the variable that each one is declared to update, and its policies.
# There is no function for the variables that only other blocks update, and no variable for the exogenous states.
CompiledBlock = Tuple[List[Tuple[Optional[str], Optional[StateUpdateFunction]]], List[PolicyFunction]]


def compile_blocks(blocks, exogenous_states: Mapping[str, StateUpdateFunction]) -> List[CompiledBlock]:
    """
    The State Update Functions and the policies of each block. A model without
    blocks has a single one that keeps the state as it is, on which the
    exogenous states and the environment processes are applied.

    The functions of all blocks are executed in the order on which their names
    first appear in the model, and all records have their variables in that
    order. The blocks that lack a policy which is present on
    another one get an `identity` signal in its place.
    """
    blocks = normalize_blocks(blocks) or [{'policies': {}, 'variables': {}}]
    policy_names = _names(blocks, 'policies')
    variable_names = _names(blocks, 'variables')
    # A model that has State Update Functions, but no policies at all
    placeholder = [identity_policy] if variable_names and not policy_names else []

    return [
        (
            [(name, block['variables'].get(name)) for name in variable_names]
            + [(None, f) for f in exogenous_states.values()],
            [block['policies'].get(name, identity_policy) for name in policy_names] + placeholder,
        )
        for block in blocks
    ]


def tensor_field(blocks, exogenous_states: Mapping[str, StateUpdateFunction]) -> DataFrame:
    """A table of the functions of a model, with one row per block."""
    blocks = normalize_blocks(blocks)
    # Policies and variables may share a name, so the columns are joined by position
    columns: List[Tuple[str, List[Any]]] = [
        (name, [block['policies'].get(name, identity_policy) for block in blocks])
        for name in _names(blocks, 'policies')
    ]
    for name in _names(blocks, 'variables'):
        identity = identity_update(name)
        columns.append((name, [block['variables'].get(name, identity) for block in blocks]))
    for i, f in enumerate(exogenous_states.values(), start=1):
        columns.append((f'es{i}', [f] * len(blocks)))
    columns.append(('m', list(range(1, len(blocks) + 1))))

    df = DataFrame({i: values for i, (_, values) in enumerate(columns)})
    df.columns = [name for name, _ in columns]
    return df


def _names(blocks: List[Dict[str, Dict[str, Callable]]], key: str) -> List[str]:
    return list(dict.fromkeys(name for block in blocks for name in block[key]))
