import warnings
from copy import copy, deepcopy
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from reprlib import repr as short_repr
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from cadCAD.configuration.blocks import CompiledBlock
from cadCAD.engine.results import Selection, store
from cadCAD.engine.seeding import RunSeed, seeded
from cadCAD.types import EnvProcesses, Parameters, State, StateHistory, StateUpdateFunction
from cadCAD.utils import function_name, with_additional_objs

@dataclass
class SimulationRun:
    """Everything that is needed to execute a single run, in any process."""
    simulation_id: int
    subset_id: int
    run_id: int
    initial_state: State
    params: Parameters
    timesteps: Iterable[int]
    blocks: Sequence[CompiledBlock]
    env_processes: EnvProcesses
    policy_ops: Sequence[Callable]
    seed: Optional[RunSeed] = None
    deepcopy_off: bool = False
    additional_objs: Any = None
    selection: Selection = Selection()
    output_file: Optional[Path] = None


class Simulation:
    def __init__(self, run: SimulationRun) -> None:
        self.run = run
        self.run_label = run.run_id + 1
        self.copy_state = copy if run.deepcopy_off else deepcopy
        self.blocks = [
            (
                [(name, suf, suf and with_additional_objs(suf, 5, run.additional_objs)) for name, suf in sufs],
                [(policy, with_additional_objs(policy, 4, run.additional_objs)) for policy in policies],
            )
            for sufs, policies in run.blocks
        ]
        self.warnings: Set[str] = set()
        # What is being executed
        self.timestep = 0
        self.substep = 0

    def execute(self) -> List[State]:
        """
        Execute the run, returning one record for the initial state and one per
        substep. If there is an output file, they are written to it instead.
        """
        with seeded(self.run.seed):
            history = self.execute_timesteps()
        records = self.run.selection.apply(history)
        if self.run.output_file is None:
            return records
        store(records, self.run.output_file)
        return []

    def execute_timesteps(self) -> StateHistory:
        genesis = {
            **self.run.initial_state,
            'simulation': self.run.simulation_id,
            'subset': self.run.subset_id,
            'run': self.run_label,
            'substep': 0,
            'timestep': 0,
        }
        history: StateHistory = [[genesis]]
        for t in self.run.timesteps:
            history.append(self.execute_timestep(t + 1, history))
        return history

    def execute_timestep(self, timestep: int, history: StateHistory) -> List[State]:
        state = history[-1][-1]
        if len(history[-1]) == 1:
            state = {**state, 'substep': 0}

        records: List[State] = []
        for substep, block in enumerate(self.blocks, start=1):
            state = self.execute_substep(block, timestep, substep, history, state)
            records.append(state)
        return records

    def execute_substep(self, block, timestep: int, substep: int, history: StateHistory, previous: State) -> State:
        self.timestep, self.substep = timestep, substep
        sufs, policies = block
        params = self.run.params
        # Model functions may modify the state that they receive
        state = self.copy_state(previous)
        signals = self.policy_signals(policies, substep, history, state)

        new_state: State = {}
        for name, suf, call in sufs:
            if suf is None:
                if name in state:
                    new_state.setdefault(name, state[name])
                continue
            variable, value = _state_update(suf, call(params, substep, history, state, signals))
            if variable not in state or (name is not None and variable != name):
                self.warn_unexpected_variable(name, suf, variable, variable in state)
            new_state[variable] = value
        for variable, value in state.items():
            new_state.setdefault(variable, value)

        self.apply_env_processes(new_state)
        new_state.update(substep=substep, timestep=timestep, run=self.run_label)
        return new_state

    def policy_signals(self, policies, substep: int, history: StateHistory, state: State) -> Dict[str, Any]:
        """Execute the policies of a block, and aggregate the values given to each signal."""
        values: Dict[str, List[Any]] = {}
        for policy, call in policies:
            output = call(self.run.params, substep, history, state)
            if not isinstance(output, Mapping):
                raise TypeError(
                    f"The policy {function_name(policy)} must return a dictionary of signals, "
                    f"but it returned {short_repr(output)}")
            for signal, value in output.items():
                values.setdefault(signal, []).append(value)

        combine, *transforms = self.run.policy_ops
        return {
            signal: reduce(lambda value, transform: transform(value), transforms, reduce(combine, signal_values))
            for signal, signal_values in values.items()
        }

    def apply_env_processes(self, state: State) -> None:
        params, env_processes = self.run.params, self.run.env_processes
        updates = {}
        for variable, value in state.items():
            if variable not in env_processes:
                continue
            process = env_processes[variable]
            if isinstance(process, list):
                for f in process:
                    value = f(params, value)
            elif callable(process):
                value = process(state, params, value)
            else:
                value = process
            updates[variable] = value
        state.update(updates)

    def warn_unexpected_variable(self, name: Optional[str], suf: StateUpdateFunction, variable: str,
                                 is_known: bool) -> None:
        message = f"The State Update Function {function_name(suf)} "
        if name is not None and variable != name:
            message += f"is assigned to {name!r} on its block, but it updates {variable!r}"
        else:
            message += f"updates {variable!r}"
        if not is_known:
            message += ", which is not in the initial state"
        if message not in self.warnings:
            self.warnings.add(message)
            warnings.warn(message)


def _state_update(suf: StateUpdateFunction, update: object) -> Tuple[str, Any]:
    if not isinstance(update, (tuple, list)) or len(update) != 2:
        raise ValueError(
            f"The State Update Function {function_name(suf)} must return a (variable, value) tuple, "
            f"but it returned {short_repr(update)}")
    return update[0], update[1]
