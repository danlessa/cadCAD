from copy import deepcopy
from dataclasses import InitVar, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

from cadCAD.configuration.utils import exo_update_per_ts
from cadCAD.types import ConfigurationDict, EnvProcesses, State, StateUpdateBlocks, StateUpdateFunction


def add_signals(a, b):
    """The default policy aggregation"""
    return a + b


@dataclass(eq=False)
class Configuration:
    """
    A single run of a model, for one set of parameters.

    `Experiment.append_model` is the usual way of creating them. `subset_window`,
    `exp_window` and `exp_creation_ts` are only accepted for compatibility.
    """
    user_id: str
    model_id: str
    subset_id: Any
    subset_window: InitVar[Any] = None
    sim_config: Dict[str, Any] = field(default_factory=dict)
    initial_state: State = field(default_factory=dict)
    seeds: Any = field(default_factory=dict)
    env_processes: EnvProcesses = field(default_factory=dict)
    exogenous_states: Mapping[str, StateUpdateFunction] = field(default_factory=dict)
    partial_state_update_blocks: StateUpdateBlocks = field(default_factory=list)
    policy_ops: Sequence[Callable] = (add_signals,)
    session_id: Any = 0
    simulation_id: int = 0
    run_id: int = 1
    experiment_id: int = 0
    exp_window: InitVar[Any] = None
    exp_creation_ts: InitVar[Any] = None

    def __post_init__(self, _subset_window: Any, _exp_window: Any, _exp_creation_ts: Any) -> None:
        if not self.initial_state:
            raise ValueError('The initial conditions of the system have not been set')


class Experiment:
    def __init__(self) -> None:
        self.configs: List[Configuration] = []
        self.model_ids: List[str] = []
        self.exp_id = 0
        self.simulation_id = -1

    def append_model(
            self,
            user_id: str = 'cadCAD_user',
            model_id: Optional[str] = None,
            sim_configs: Union[ConfigurationDict, List[ConfigurationDict], None] = None,
            initial_state: Optional[State] = None,
            seeds: Any = None,
            raw_exogenous_states: Optional[Mapping[str, StateUpdateFunction]] = None,
            env_processes: Optional[EnvProcesses] = None,
            partial_state_update_blocks: Optional[StateUpdateBlocks] = None,
            policy_ops: Sequence[Callable] = (add_signals,),
            _exo_update_per_ts: bool = True,
            **kwargs
    ) -> None:
        """
        Add a model to the experiment, as one configuration for each run of each
        set of parameters.

        Arguments:
            sim_configs - the output of `config_sim`
            seeds - an integer (or a sequence of them) from which the global
                `numpy.random` and `random` generators are seeded on each run.
                The runs get distinct streams, which are the same on every
                execution mode. Any other value is only stored.
            raw_exogenous_states - State Update Functions that are applied once
                per timestep
        """
        if not sim_configs:
            raise ValueError("`sim_configs` must be set. Use `config_sim` for creating it")
        parameter_sets: List[Any] = deepcopy(sim_configs if isinstance(sim_configs, list) else [sim_configs])

        exogenous_states = raw_exogenous_states or {}
        if _exo_update_per_ts:
            exogenous_states = exo_update_per_ts(exogenous_states)

        self.simulation_id += 1
        model_id = self._unique_model_id(model_id)
        blocks: Any = partial_state_update_blocks or []
        single_run = parameter_sets[0]['N'] == 1

        configs: List[Configuration] = []
        for subset_id, parameter_set in enumerate(parameter_sets):
            for run in range(parameter_set['N']):
                # When there is one run per set of parameters, the runs are numbered across the sweep
                run_id = len(configs) if single_run else run
                configs.append(Configuration(
                    user_id=user_id,
                    model_id=model_id,
                    session_id=f"{user_id}={self.simulation_id}_{run_id}",
                    experiment_id=self.exp_id,
                    simulation_id=self.simulation_id,
                    subset_id=subset_id,
                    run_id=run_id,
                    sim_config={
                        **parameter_set,
                        'simulation_id': self.simulation_id,
                        'subset_id': subset_id,
                        'run_id': run_id,
                    },
                    initial_state=deepcopy(initial_state or {}),
                    partial_state_update_blocks=blocks,
                    env_processes=env_processes or {},
                    exogenous_states=exogenous_states,
                    policy_ops=policy_ops,
                    seeds={} if seeds is None else seeds,
                ))

        # In place, as `cadCAD.configs` is the list of `cadCAD.experiment`
        self.configs += configs
        self.model_ids.append(model_id)
        self.exp_id += 1

    append_configs = append_model

    def _unique_model_id(self, model_id: Optional[str]) -> str:
        position = len(self.model_ids)
        if model_id is None:
            return f"model@{position}" if str(position) in self.model_ids else str(position)
        return f"{model_id}@{position}" if model_id in self.model_ids else str(model_id)
