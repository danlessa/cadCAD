import pandas as pd # type: ignore
from copy import copy
from datetime import datetime, timedelta
from collections import Counter
from functools import reduce
from funcy import curry # type: ignore
from cadCAD.types import *
from typing import Any, Callable, Dict, Iterable, List, Mapping, Union

from cadCAD.configuration.utils.depreciationHandler import sanitize_partial_state_updates
from cadCAD.utils import contains_type, dict_filter, name_after, with_additional_objs


class TensorFieldReport:
    def __init__(self, config_proc):
        self.config_proc = config_proc

    def create_tensor_field(self, partial_state_updates, exo_proc, keys=['policies', 'variables']):

        partial_state_updates = sanitize_partial_state_updates(partial_state_updates) # Temporary

        dfs = [self.config_proc.create_matrix_field(partial_state_updates, k) for k in keys]
        df = pd.concat(dfs, axis=1)
        for es, i in zip(exo_proc, range(len(exo_proc))):
            df['es' + str(i + 1)] = es
        df['m'] = df.index + 1
        return df


def configs_as_spec(configs):
    sim_ids = list(map(lambda x: x.simulation_id, configs))
    # sim_ids = [config.simulation_id for config in configs]
    sim_id_counts = list(Counter(sim_ids).values())
    IDed_configs = list(zip(sim_ids, configs))
    del sim_ids
    selected_IDed_configs = dict(IDed_configs)
    del IDed_configs
    counted_IDs_configs = list(zip(sim_id_counts, selected_IDed_configs.values()))
    del sim_id_counts, selected_IDed_configs
    # The configurations of the user are not modified
    specs = []
    for runs, config in counted_IDs_configs:
        spec = copy(config)
        spec.sim_config = {**config.sim_config, 'N': runs}
        specs.append((runs, spec))
    return specs


def configs_as_objs(configs):
    counted_IDs_configs = configs_as_spec(configs)
    new_configs = list(map(lambda x: x[1], counted_IDs_configs))
    del counted_IDs_configs
    return new_configs


def configs_as_dicts(configs):
    counted_IDs_configs = configs_as_spec(configs)
    new_configs = list(map(lambda x: x[1].__dict__, counted_IDs_configs))
    del counted_IDs_configs
    return new_configs


def configs_as_dataframe(configs):
    new_configs = configs_as_dicts(configs)
    configs_df = pd.DataFrame(new_configs)
    del new_configs
    configs_df_columns = list(configs_df.columns)
    header_cols = ['session_id', 'user_id', 'simulation_id', 'run_id']
    for col in header_cols:
        configs_df_columns.remove(col)
    return configs_df[header_cols + configs_df_columns]

## System Model

def state_update(y, x):
    return lambda var_dict, sub_step, sL, s, _input, **kwargs: (y, x)

def policy(y, x):
    return lambda _g, step, sL, s, **kwargs: {y: x}

def bound_norm_random(rng, low, high):
    res = rng.normal((high+low)/2, (high-low)/6)
    if res < low or res > high:
        res = bound_norm_random(rng, low, high)
    # return Decimal(res)
    return float(res)


tstep_delta = timedelta(days=0, minutes=0, seconds=30)
def time_step(dt_str, dt_format='%Y-%m-%d %H:%M:%S', _timedelta = tstep_delta):
    dt = datetime.strptime(dt_str, dt_format)
    t = dt + _timedelta
    return t.strftime(dt_format)


ep_t_delta = timedelta(days=0, minutes=0, seconds=1)
def ep_time_step(s_condition, dt_str, fromat_str='%Y-%m-%d %H:%M:%S', _timedelta = ep_t_delta):
    if s_condition:
        return time_step(dt_str, fromat_str, _timedelta)
    else:
        return dt_str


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


def env_trigger(end_substep):
    def trigger(end_substep, trigger_field, trigger_vals, funct_list):
        def env_update(state_dict, sweep_dict, target_value):
            state_dict_copy = state_dict.copy()
            # Use supstep to simulate current sysMetrics
            if state_dict_copy['substep'] == end_substep:
                state_dict_copy['timestep'] = state_dict_copy['timestep'] + 1

            if state_dict_copy[trigger_field] in trigger_vals:
                for g in funct_list:
                    target_value = g(sweep_dict, target_value)

            del state_dict_copy
            return target_value

        return env_update

    return lambda trigger_field, trigger_vals, funct_list: \
        curry(trigger)(end_substep)(trigger_field)(trigger_vals)(funct_list)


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


def psub_list(psu_block, psu_steps):
    return [psu_block[psu] for psu in psu_steps]


def psub(policies, state_updates):
    return {
        'policies': policies,
        'states': state_updates
    }


def genereate_psubs(policy_grid, states_grid, policies, state_updates):
    PSUBS = []
    for policy_ids, state_list in zip(policy_grid, states_grid):
        filtered_policies = {k: v for (k, v) in policies.items() if k in policy_ids}
        filtered_state_updates = {k: v for (k, v) in state_updates.items() if k in state_list}
        PSUBS.append(psub(filtered_policies, filtered_state_updates))

    return PSUBS


def access_block(state_history, target_field: str, psu_block_offset: int, exculsion_list: Iterable[str] = ()) -> list:
    """The records of a past timestep, without `target_field` and the fields on the exclusion list."""
    if psu_block_offset >= 0 or len(state_history) < abs(psu_block_offset):
        return []
    excluded = {target_field, *exculsion_list}
    return [
        {k: v for k, v in record.items() if k not in excluded}
        for record in state_history[psu_block_offset]
    ]


## Parameter Sweep
def partial_state_sweep_filter(state_field, partial_state_updates):
    partial_state_dict = dict([(k, v[state_field]) for k, v in partial_state_updates.items()])
    return dict([
        (k, dict_filter(v, lambda v: isinstance(v, list))) for k, v in partial_state_dict.items()
            if contains_type(list(v.values()), list)
    ])


def state_sweep_filter(raw_exogenous_states):
    return dict([(k, v) for k, v in raw_exogenous_states.items() if isinstance(v, list)])


# @curried
def sweep_partial_states(_type, in_config):
    configs = []
    # filtered_mech_states
    filtered_partial_states = partial_state_sweep_filter(_type, in_config.partial_state_update_blocks)
    if len(filtered_partial_states) > 0:
        for partial_state, state_dict in filtered_partial_states.items():
            for state, state_funcs in state_dict.items():
                for f in state_funcs:
                    config = in_config.copy()
                    config.partial_state_updates[partial_state][_type][state] = f
                    configs.append(config)
                    del config
    else:
        configs = [in_config]

    return configs

# @curried
def sweep_states(state_type, states, in_config):
    configs = []
    filtered_states = state_sweep_filter(states)
    if len(filtered_states) > 0:
        for state, state_funcs in filtered_states.items():
            for f in state_funcs:
                config = in_config.copy()
                exploded_states = states.copy()
                exploded_states[state] = f
                if state_type == 'exogenous':
                    config.exogenous_states = exploded_states
                elif state_type == 'environmental':
                    config.env_processes = exploded_states
                configs.append(config)
                del config, exploded_states
    else:
        configs = [in_config]

    return configs
