from cadCAD.tools import easy_run
from cadCAD.types import StateUpdateBlocks, Parameters, State, StateUpdateBlock
from time import time
import pandas as pd # type: ignore


def MEASURE_TIME_SUF(p, s, h, v, p_i): return ('run_time', time())


MEASURING_BLOCK: StateUpdateBlock = {
    'label': 'Time Measure',
    'policies': {},
    'variables': {
        'run_time': MEASURE_TIME_SUF
    }
} # type: ignore


def profile_psubs(psubs: StateUpdateBlocks, profile_substeps=True) -> StateUpdateBlocks:
    """
    Updates a TimestepBlock so that a time measuring function is added,
    either around each block or only around the whole timestep.
    """
    new_timestep_block: StateUpdateBlocks = [MEASURING_BLOCK]
    for psub in psubs:
        new_timestep_block.append(psub)
        if profile_substeps:
            new_timestep_block.append(MEASURING_BLOCK)
    if not profile_substeps:
        new_timestep_block.append(MEASURING_BLOCK)
    return new_timestep_block


def profile_run(state_variables: State,
                params: Parameters,
                psubs: StateUpdateBlocks,
                *args,
                profile_substeps=True,
                **kwargs) -> pd.DataFrame:

    if profile_substeps:
        kwargs.update(drop_substeps=False)

    new_psubs = profile_psubs(psubs, profile_substeps)

    return easy_run({**state_variables, 'run_time': None},
                    params,
                    new_psubs,
                    *args,
                    **kwargs)
