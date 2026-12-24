import types
from typing import Any, Collection, Dict, List, Optional, Union

import pandas as pd  # type: ignore

from cadCAD.configuration import Configuration, Experiment
from cadCAD.configuration.utils import config_sim
from cadCAD.engine import ExecutionContext, ExecutionMode, Executor
from cadCAD.engine.mutations import StateMutation

EXEC_MODES = {
    'local': ExecutionMode.local_mode,
    'single': ExecutionMode.single_mode,
    'multi': ExecutionMode.multi_mode,
}


def describe_or_return(v: object) -> object:
    """
    Thanks @LinuxIsCool!
    """
    if isinstance(v, types.FunctionType):
        return f'function: {v.__name__}'
    elif isinstance(v, list):
        return str(v)
    else:
        return v


def select_M_dict(M_dict: Dict[str, object], keys: Collection[str]) -> Dict[str, object]:
    """
    Thanks @LinuxIsCool!
    """
    return {k: describe_or_return(v) for k, v in M_dict.items() if k in keys}


def select_config_M_dict(configs: list, i: int, keys: Collection[str]) -> Dict[str, object]:
    return select_M_dict(configs[i].sim_config['M'], keys)


def create_configs(state_variables, params, psubs, N_timesteps, N_samples, seeds: Any = None) -> List[Configuration]:
    exp = Experiment()
    exp.append_model(
        sim_configs=config_sim({'N': N_samples, 'T': range(N_timesteps), 'M': params}),
        initial_state=state_variables,
        partial_state_update_blocks=psubs,
        seeds=seeds,
    )
    return exp.configs


def easy_run(
    state_variables,
    params,
    psubs,
    N_timesteps,
    N_samples,
    use_label=False,
    assign_params: Union[bool, Collection[str]] = True,
    drop_substeps=True,
    exec_mode='local',
    deepcopy_off=False,
    supress_print=False,
    seeds: Any = None,
    raise_errors: bool = True,
    keep_variables: Optional[Collection[str]] = None
) -> pd.DataFrame:
    """
    Run cadCAD simulations without headaches.

    Arguments:
        assign_params - whether to add the parameters as columns, or the names
            of the ones to add
        exec_mode - 'local', 'single' or 'multi'
        seeds - an integer for getting reproducible random numbers on each run.
            See `Experiment.append_model`
        raise_errors - whether an error on a run stops the execution. When
            false, the runs that failed are only missing from the output
        keep_variables - names of the state variables to have on the output.
            By default, all of them
    """
    if exec_mode not in EXEC_MODES:
        raise ValueError(f"Invalid exec_mode {exec_mode!r}. It must be one of {', '.join(EXEC_MODES)}")

    configs = create_configs(state_variables, params, psubs, N_timesteps, N_samples, seeds)

    # Execute the cadCAD experiment
    exec_context = ExecutionContext(EXEC_MODES[exec_mode], additional_objs={'deepcopy_off': deepcopy_off})
    executor = Executor(
        exec_context,
        configs,
        supress_print=supress_print,
        raise_errors=raise_errors,
        keep_substeps='last' if drop_substeps else None,
        keep_variables=keep_variables,
    )
    records, _, _ = executor.execute()
    if len(executor.failed_runs) == len(configs):
        executor.failed_runs[0].raise_error()

    # Parse the output as a pandas DataFrame
    df = pd.DataFrame(records)

    if drop_substeps:
        # Label the rows by their position among all substeps, including the dropped ones
        n_substeps = max(len(psubs), 1)
        n_runs = len(configs) - len(executor.failed_runs)
        df.index = pd.Index([
            run * (N_timesteps * n_substeps + 1) + timestep * n_substeps
            for run in range(n_runs) for timestep in range(N_timesteps + 1)
        ])

    if assign_params is not False:
        selected_params = configs[0].sim_config['M'].keys()
        if assign_params is not True:
            selected_params &= set(assign_params)
        params_dict = select_config_M_dict(configs, 0, selected_params)

        # Attribute parameters to each row
        # Handles all cases of parameter types including list
        for key, value in params_dict.items():
            df[key] = df.apply(lambda _: value, axis=1)

        # The runs that failed are not on the output
        positions = {(c.simulation_id, c.subset_id, c.run_id + 1): i for i, c in enumerate(configs)}
        for run, n_df in df.groupby(['simulation', 'subset', 'run']):
            params_dict = select_config_M_dict(configs, positions[run], selected_params)
            for key, value in params_dict.items():
                df.loc[n_df.index, key] = df.loc[n_df.index].apply(
                    lambda _: value, axis=1)

    # Based on Vitor Marthendal (@marthendalnunes) snippet
    if use_label:
        psub_map = {
            order + 1: psub.get('label', '') for (order, psub) in enumerate(psubs)
        }
        psub_map[0] = 'Initial State'
        df['substep_label'] = df.substep.map(psub_map)

    if drop_substeps:
        df = df.drop(columns=['substep'])
    return df


def find_state_mutations(state_variables, params, psubs, N_timesteps, N_samples=1, seeds: Any = None) -> List[StateMutation]:
    """
    Find the functions that modify the state in place. If there are none, then
    `easy_run(..., deepcopy_off=True)` gives the same results in less time.

    It takes the same arguments as `easy_run`. As it is slow, use few timesteps.
    See `Executor.find_state_mutations` for what it does not detect.
    """
    configs = create_configs(state_variables, params, psubs, N_timesteps, N_samples, seeds)
    return Executor(ExecutionContext(), configs, supress_print=True).find_state_mutations()
