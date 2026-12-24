from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, List

from pandas import DataFrame # type: ignore

from cadCAD.tools.execution import easy_run
from cadCAD.tools.types import InitialState, Param, ParamSweep, SystemParameters
from cadCAD.types import State, StateUpdateBlocks, SweepableParameters


def sweep_cartesian_product(sweep_params: SweepableParameters) -> SweepableParameters:
    """
    Makes a cartesian product from dictionary values.
    This is useful for plugging inside the sys_params dict, like:
    ```python
    sweep_params = {'a': [0.1, 0.2], 'b': [1, 2]}
    sys_params = {**sweep_cartesian_product(sweep_params),
                  'c': [0.1]}
    ```
    Usage:
    >>> sweep_params = {'a': [0.1, 0.2], 'b': [1, 2]}
    >>> sweep_cartesian_product(sweep_params)
    {'a': [0.1, 0.1, 0.2, 0.2], 'b': [1, 2, 1, 2]}
    """
    columns = zip(*product(*sweep_params.values()))
    return {name: list(values) for name, values in zip(sweep_params, columns)}


def prepare_params(params: SystemParameters,
                   cartesian_sweep: bool = False) -> Dict[str, List[Any]]:
    simple_params = {k: [v.value]
                     for k, v in params.items()
                     if type(v) is Param}

    sweep_params: SweepableParameters = {k: v.value
                             for k, v in params.items()
                             if type(v) is ParamSweep}
    if cartesian_sweep:
        sweep_params = sweep_cartesian_product(sweep_params)

    return {**simple_params, **sweep_params}


def prepare_state(state: InitialState) -> State:
    return {k: v.value for k, v in state.items()}


@dataclass
class ConfigurationWrapper:
    initial_state: InitialState
    params: SystemParameters
    timestep_block: StateUpdateBlocks
    timesteps: int
    samples: int

    def run(self, *args, **kwargs) -> DataFrame:
        output = easy_run(prepare_state(self.initial_state),
                          prepare_params(self.params),
                          self.timestep_block,
                          self.timesteps,
                          self.samples,
                          *args,
                          **kwargs)
        return output
