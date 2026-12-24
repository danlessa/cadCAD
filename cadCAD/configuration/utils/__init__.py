from copy import copy
from datetime import datetime, timedelta
from functools import reduce
from typing import Any, Callable, Dict, Iterable, List, Mapping, Union

import pandas as pd  # type: ignore

from cadCAD import _legacy
from cadCAD.types import ConfigurationDict, StateUpdateFunction
from cadCAD.utils import name_after, with_additional_objs

__getattr__ = _legacy.forward(__name__, ['genereate_psubs', 'policy', 'state_update'])


## System Model Configurations

def configs_as_objs(configs) -> list:
    """
    One `Configuration` per simulation, with its total number of runs as `N`.
    The original ones, of which there is one per run, are not modified.
    """
    runs: Dict[int, int] = {}
    last_configs = {}
    for config in configs:
        runs[config.simulation_id] = runs.get(config.simulation_id, 0) + 1
        last_configs[config.simulation_id] = config

    simulations = []
    for simulation_id, config in last_configs.items():
        simulation = copy(config)
        simulation.sim_config = {**config.sim_config, 'N': runs[simulation_id]}
        simulations.append(simulation)
    return simulations


def configs_as_dicts(configs) -> List[dict]:
    return [vars(config) for config in configs_as_objs(configs)]


def configs_as_dataframe(configs) -> pd.DataFrame:
    df = pd.DataFrame(configs_as_dicts(configs))
    header_cols = ['session_id', 'user_id', 'simulation_id', 'run_id']
    return df[header_cols + [col for col in df.columns if col not in header_cols]]


def config_sim(config_dict: ConfigurationDict) -> Union[ConfigurationDict, List[ConfigurationDict]]:
    """
    Validate a simulation configuration, and expand its parameter sweep.

    The parameters (`M`) that are lists are swept together, and so they must
    have either the same length or a single element. Any other value is a constant.
    Without lists there is nothing to sweep, and a single configuration is returned.

    >>> [c['M'] for c in config_sim({'N': 1, 'T': range(1), 'M': {'a': [1, 2], 'b': [3], 'c': 4}})]
    [{'a': 1, 'b': 3, 'c': 4}, {'a': 2, 'b': 3, 'c': 4}]
    """
    if "N" not in config_dict:
        raise KeyError("The 'sim_configs' dictionary must contain the key 'N' (# of Monte Carlo Runs)")
    if config_dict["N"] <= 0:
        raise ValueError("'N' must be > 0")
    if "T" not in config_dict:
        raise KeyError("The 'sim_configs' dictionary must contain the key 'T' (Timestep Iterator)")

    params: Mapping[str, Any] = config_dict.get('M') or {}
    # An empty list has nothing to sweep, so it is a constant
    lengths = {name: len(value) for name, value in params.items() if isinstance(value, list) and value}
    if not lengths:
        return {**config_dict, 'M': dict(params)}  # type: ignore

    sweep_length = max(lengths.values())
    if not set(lengths.values()) <= {1, sweep_length}:
        raise ValueError(
            "When sweeping, the lists on `M` must have either one element or the same length. "
            f"The lengths are {lengths}")

    def value_at(name: str, i: int) -> object:
        if name not in lengths:
            return params[name]
        return params[name][i if lengths[name] > 1 else 0]

    return [
        {**config_dict, 'M': {name: value_at(name, i) for name in params}}  # type: ignore
        for i in range(sweep_length)
    ]


## Partial State Update Blocks

def psub_list(psu_block, psu_steps) -> list:
    return [psu_block[psu] for psu in psu_steps]


def psub(policies, state_updates) -> dict:
    return {
        'policies': policies,
        'variables': state_updates
    }


## Time and randomness

def bound_norm_random(rng, low, high) -> float:
    """
    A sample from a normal distribution that is centered between `low` and `high`,
    and truncated to them. `rng` is anything with a `normal` method, such as
    `numpy.random` itself or a `numpy.random.Generator`.
    """
    while True:
        res = rng.normal((high + low) / 2, (high - low) / 6)
        if low <= res <= high:
            return float(res)


def time_step(dt_str: str, dt_format='%Y-%m-%d %H:%M:%S', _timedelta=timedelta(seconds=30)) -> str:
    return (datetime.strptime(dt_str, dt_format) + _timedelta).strftime(dt_format)


def ep_time_step(s_condition, dt_str: str, fromat_str='%Y-%m-%d %H:%M:%S', _timedelta=timedelta(seconds=1)) -> str:
    if s_condition:
        return time_step(dt_str, fromat_str, _timedelta)
    return dt_str


## Conditional updates

def exo_update_per_ts(exogenous_states: Mapping[str, StateUpdateFunction]) -> Dict[str, StateUpdateFunction]:
    """Make each function run on the first substep of a timestep, and keep the variable as it is on the others."""
    def once_per_timestep(variable: str, f: Callable) -> Callable:
        def update(params, substep, state_history, state, signals, additional_objs=None):
            if substep > 1:
                return variable, state[variable]
            return with_additional_objs(f, 5, additional_objs)(params, substep, state_history, state, signals)
        return name_after(f, update)

    return {variable: once_per_timestep(variable, f) for variable, f in exogenous_states.items()}


def trigger_condition(s, pre_conditions, cond_opp):
    condition_bools = [s[field] in precondition_values for field, precondition_values in pre_conditions.items()]
    return reduce(cond_opp, condition_bools)


def var_trigger(y: str, f: Callable, pre_conditions: Mapping[str, Iterable], cond_op: Callable) -> StateUpdateFunction:
    """Update the variable `y` with `f` only when the state meets the conditions."""
    def update(params, substep, state_history, state, signals, additional_objs=None):
        if not trigger_condition(state, pre_conditions, cond_op):
            return y, state[y]
        return with_additional_objs(f, 5, additional_objs)(params, substep, state_history, state, signals)
    return name_after(f, update)


def var_substep_trigger(substeps: Iterable[int]) -> Callable[[str, Callable], StateUpdateFunction]:
    return lambda y, f: var_trigger(y, f, {'substep': substeps}, lambda a, b: a and b)


def env_trigger(end_substep: int) -> Callable:
    def trigger(trigger_field: str, trigger_vals: Iterable, funct_list: List[Callable]) -> Callable:
        def env_update(state_dict, sweep_dict, target_value):
            trigger_value = state_dict[trigger_field]
            # The state still has the substep and the timestep of the previous one
            if trigger_field == 'timestep' and state_dict['substep'] == end_substep:
                trigger_value += 1

            if trigger_value in trigger_vals:
                for f in funct_list:
                    target_value = f(sweep_dict, target_value)
            return target_value
        return env_update
    return trigger


## Historical state access

def access_block(state_history, target_field: str, psu_block_offset: int, exculsion_list: Iterable[str] = ()) -> list:
    """The records of a past timestep, without `target_field` and the fields on the exclusion list."""
    if psu_block_offset >= 0 or len(state_history) < abs(psu_block_offset):
        return []
    excluded = {target_field, *exculsion_list}
    return [
        {k: v for k, v in record.items() if k not in excluded}
        for record in state_history[psu_block_offset]
    ]
