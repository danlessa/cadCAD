import traceback
import warnings
from contextlib import closing
from time import time
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple

from pandas import DataFrame  # type: ignore
from tqdm.auto import tqdm  # type: ignore

from cadCAD.configuration import Configuration
from cadCAD.configuration.blocks import compile_blocks, tensor_field
from cadCAD.engine.execution import FailedRun, RunOutcome, parallelize_simulations, single_proc_exec
from cadCAD.engine.seeding import RunSeed, is_seed, model_run_seed, spawn_run_seeds
from cadCAD.engine.simulation import SimulationRun
from cadCAD.types import SessionDict, State
from cadCAD.utils.execution import print_exec_info


class ExecutionMode:
    local_mode = 'local_proc'
    multi_mode = 'multi_proc'
    single_mode = 'single_proc'
    # Backwards compatible names
    single_proc = single_mode
    multi_proc = multi_mode


class ExecutionContext:
    """
    How to execute the simulations.

    Arguments:
        context - one of the `ExecutionMode`s
        additional_objs - an object that is given to the policies and State
            Update Functions which have an extra argument for it. If it is a
            dictionary, its `deepcopy_off` key is an engine option: when true,
            the state is no longer deep copied on each substep.
    """
    def __init__(self, context: str = ExecutionMode.local_mode, *, additional_objs: Any = None) -> None:
        modes = (ExecutionMode.local_mode, ExecutionMode.single_mode, ExecutionMode.multi_mode)
        if context not in modes:
            raise ValueError(f"Invalid execution mode {context!r}. It must be one of {', '.join(modes)}")
        self.name = context
        self.additional_objs = additional_objs


class Executor:
    """
    Executes the configurations of an experiment.

    Arguments:
        raise_errors - whether an error on a run stops the execution, which is
            the default. Otherwise, the results have the runs that finished,
            and the other ones are on the `failed_runs` attribute.
    """
    def __init__(self,
                 exec_context: ExecutionContext,
                 configs: List[Configuration],
                 *,
                 empty_return: bool = False,
                 supress_print: bool = False,
                 raise_errors: bool = True) -> None:
        self.exec_context = exec_context.name
        self.additional_objs = exec_context.additional_objs
        self.configs = configs
        self.empty_return = empty_return
        self.supress_print = supress_print
        self.raise_errors = raise_errors
        self.failed_runs: List[FailedRun] = []

    def execute(self) -> Tuple[List[State], List[DataFrame], List[SessionDict]]:
        """
        Returns the records of all runs, and the tensor field and the
        identifiers of each one of the configurations.
        """
        if self.empty_return:
            return [], [], []

        mode = self._select_mode()
        execute_runs = single_proc_exec if mode == ExecutionMode.single_mode else parallelize_simulations

        if not self.supress_print:
            print_exec_info(self.exec_context, self.configs)

        start = time()
        runs = self._simulation_runs(self._run_seeds(mode))
        if not self.supress_print:
            print("Execution Method: " + execute_runs.__name__)
        records = self._collect(execute_runs(runs))
        if not self.supress_print:
            print(f"Total execution time: {time() - start :.2f}s")

        return records, self._tensor_fields(), [_session(config) for config in self.configs]

    def _collect(self, outcomes: Generator[RunOutcome, None, None]) -> List[State]:
        """Join the records of the runs, and set aside the ones that failed."""
        records: List[State] = []
        self.failed_runs = []
        # Closing it terminates the workers, if there is an error
        with closing(outcomes):
            for outcome in outcomes:
                if not isinstance(outcome, FailedRun):
                    records.extend(outcome)
                    continue
                if self.raise_errors:
                    outcome.raise_error()
                # Do not keep the history of the run alive
                traceback.clear_frames(outcome.error.__traceback__)
                self.failed_runs.append(outcome)
        if self.failed_runs:
            warnings.warn(_failure_message(self.failed_runs, len(self.configs)))
        return records

    def _select_mode(self) -> str:
        if len(self.configs) == 0:
            raise ValueError("There must be at least one configuration to execute")
        if self.exec_context == ExecutionMode.local_mode:
            return ExecutionMode.single_mode if len(self.configs) == 1 else ExecutionMode.multi_mode
        if self.exec_context == ExecutionMode.multi_mode and len(self.configs) == 1:
            raise ValueError("Multi mode must have at least 2 configs")
        return self.exec_context

    def _run_seeds(self, mode: str) -> Sequence[Optional[RunSeed]]:
        # In a single process the runs already share, and advance, one stream
        seeds: List[Optional[RunSeed]] = [None] * len(self.configs)
        if mode == ExecutionMode.multi_mode:
            seeds = list(spawn_run_seeds(len(self.configs)))
        return [
            model_run_seed(config.seeds, config.subset_id, config.run_id) if is_seed(config.seeds) else seed
            for config, seed in zip(self.configs, seeds)
        ]

    def _simulation_runs(self, seeds: Sequence[Optional[RunSeed]]) -> List[SimulationRun]:
        deepcopy_off, additional_objs = _split_engine_options(self.additional_objs)
        progress = tqdm(self.configs, desc="Initializing configurations", disable=self.supress_print)
        return [
            SimulationRun(
                simulation_id=config.simulation_id,
                subset_id=config.subset_id,
                run_id=config.run_id,
                initial_state=config.initial_state,
                params=config.sim_config['M'],
                timesteps=config.sim_config['T'],
                blocks=compile_blocks(config.partial_state_update_blocks, config.exogenous_states),
                env_processes=config.env_processes,
                policy_ops=config.policy_ops,
                seed=seed,
                deepcopy_off=deepcopy_off,
                additional_objs=additional_objs,
            )
            for config, seed in zip(progress, seeds)
        ]

    def _tensor_fields(self) -> List[DataFrame]:
        # The configurations of a model share their blocks
        fields: Dict[Tuple[int, int], DataFrame] = {}
        result = []
        for config in self.configs:
            key = (id(config.partial_state_update_blocks), id(config.exogenous_states))
            if key not in fields:
                fields[key] = tensor_field(config.partial_state_update_blocks, config.exogenous_states)
            result.append(fields[key].copy())
        return result


def _split_engine_options(additional_objs: Any) -> Tuple[bool, Any]:
    """Separate the options of the engine from the objects that are meant for the model."""
    if not isinstance(additional_objs, dict) or 'deepcopy_off' not in additional_objs:
        return False, additional_objs
    model_objs = {k: v for k, v in additional_objs.items() if k != 'deepcopy_off'}
    return bool(additional_objs['deepcopy_off']), model_objs or None


def _failure_message(failed_runs: List[FailedRun], n_runs: int, max_lines: int = 5) -> str:
    lines = [f"{len(failed_runs)} of the {n_runs} runs failed, and are not on the results:"]
    lines += [f"- {failed}: {failed.error!r}" for failed in failed_runs[:max_lines]]
    if len(failed_runs) > max_lines:
        lines.append(f"- and {len(failed_runs) - max_lines} more")
    return '\n'.join(lines)


def _session(config: Configuration) -> SessionDict:
    return {
        'user_id': config.user_id,
        'experiment_id': config.experiment_id,
        'session_id': config.session_id,
        'simulation_id': config.simulation_id,
        'run_id': config.run_id,
        'subset_id': config.subset_id,
    }
