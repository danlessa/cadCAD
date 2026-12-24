import types
from typing import Any, Collection, Dict, Union

import pandas as pd  # type: ignore

from cadCAD.configuration import Experiment
from cadCAD.configuration.utils import config_sim
from cadCAD.engine import ExecutionContext, ExecutionMode, Executor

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
    seeds: Any = None
) -> pd.DataFrame:
    """
    Run cadCAD simulations without headaches.

    Arguments:
        assign_params - whether to add the parameters as columns, or the names
            of the ones to add
        exec_mode - 'local', 'single' or 'multi'
        seeds - an integer for getting reproducible random numbers on each run.
            See `Experiment.append_model`
    """
    if exec_mode not in EXEC_MODES:
        raise ValueError(f"Invalid exec_mode {exec_mode!r}. It must be one of {', '.join(EXEC_MODES)}")

    exp = Experiment()
    exp.append_model(
        sim_configs=config_sim({'N': N_samples, 'T': range(N_timesteps), 'M': params}),
        initial_state=state_variables,
        partial_state_update_blocks=psubs,
        seeds=seeds,
    )
    configs = exp.configs

    # Execute the cadCAD experiment
    exec_context = ExecutionContext(EXEC_MODES[exec_mode], additional_objs={'deepcopy_off': deepcopy_off})
    records, _, _ = Executor(exec_context, configs, supress_print=supress_print).execute()

    # Parse the output as a pandas DataFrame
    df = pd.DataFrame(records)

    if drop_substeps:
        is_initial = (df.substep == 0) & (df.timestep == 0)
        is_last = df.substep == df.substep.max()
        df = df[is_initial | is_last].copy()

    if assign_params is not False:
        selected_params = configs[0].sim_config['M'].keys()
        if assign_params is not True:
            selected_params &= set(assign_params)
        params_dict = select_config_M_dict(configs, 0, selected_params)

        # Attribute parameters to each row
        # Handles all cases of parameter types including list
        for key, value in params_dict.items():
            df[key] = df.apply(lambda _: value, axis=1)

        for i, (_, n_df) in enumerate(df.groupby(['simulation', 'subset', 'run'])):
            params_dict = select_config_M_dict(configs, i, selected_params)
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
