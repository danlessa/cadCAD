import os
import pickle
import sys
import traceback
from dataclasses import dataclass
from reprlib import Repr
from typing import Any, Collection, Generator, List, NoReturn, Sequence, Union

import dill  # type: ignore
from multiprocess import Pool, TimeoutError, active_children  # type: ignore
from multiprocess.pool import RemoteTraceback  # type: ignore

from cadCAD.engine.simulation import Simulation, SimulationRun
from cadCAD.types import Parameters, State

_PARAMS_REPR = Repr()
_PARAMS_REPR.maxdict = 100
_PARAMS_REPR.maxstring = _PARAMS_REPR.maxother = 60


@dataclass
class FailedRun:
    """
    A run that raised an error. It is identified in the same way as on the
    results, and `timestep` and `substep` are the ones that were being executed.
    """
    simulation: int
    subset: int
    run: int
    timestep: int
    substep: int
    params: Parameters
    error: BaseException
    traceback: str

    def __str__(self) -> str:
        return (
            f"simulation {self.simulation}, subset {self.subset}, run {self.run}, on timestep {self.timestep} "
            f"and substep {self.substep}, with the parameters {_PARAMS_REPR.repr(self.params)}")

    def raise_error(self) -> NoReturn:
        """Raise the original error, with a note about the run."""
        note = f"The error happened on {self}"
        if hasattr(self.error, 'add_note'):
            self.error.add_note(note)
        else:  # Before Python 3.11. The traceback only has the error itself
            print(note, file=sys.stderr)
        if self.error.__traceback__ is None:  # It happened on another process
            raise self.error from RemoteTraceback(self.traceback)
        raise self.error


# The records of a run, or why there are none
RunOutcome = Union[List[State], FailedRun]


def single_proc_exec(runs: Sequence[SimulationRun]) -> Generator[RunOutcome, None, None]:
    """Execute the runs one after the other in this process."""
    for run in runs:
        yield _execute(run)


def _execute(run: SimulationRun) -> RunOutcome:
    simulation = Simulation(run)
    try:
        return simulation.execute()
    except Exception as error:
        return _failed_run(simulation, error)


def parallelize_simulations(runs: Sequence[SimulationRun]) -> Generator[RunOutcome, None, None]:
    """
    Execute the runs in worker processes, with at most one per available CPU.

    The workers are reused, as starting a process while the threads of the pool
    are active is prone to deadlocks. Runs should then not rely on global state
    other than the `numpy.random` and `random` generators, which are seeded on
    each one of them.
    """
    other_processes = set(active_children())
    with Pool(processes=worker_count(len(runs))) as pool:
        workers = set(active_children()) - other_processes
        outcomes = pool.imap(_execute_in_worker, runs, chunksize=1)
        for _ in runs:
            yield pickle.loads(_next_outcome(outcomes, workers))


def _next_outcome(outcomes: Any, workers: Collection[Any]) -> bytes:
    """Wait for an outcome, for as long as no worker was killed. The pool never notices that."""
    while True:
        try:
            return outcomes.next(timeout=1)
        except TimeoutError:
            for worker in workers:
                if worker.exitcode:
                    raise RuntimeError(
                        f"A worker process was terminated (exit code {worker.exitcode}). This is usually caused by "
                        "the lack of memory, or by an error on compiled code") from None


def _execute_in_worker(run: SimulationRun) -> bytes:
    """
    The serialized outcome of a run. The pool would wait forever for a result
    that is not possible to restore, and so nothing is left for it to serialize.
    """
    simulation = Simulation(run)
    try:
        return _dumps(simulation.execute())
    except (Exception, SystemExit) as error:
        failed = _failed_run(simulation, error)
        failed.error = _portable(error)
        return _dumps(failed)


def _dumps(value: Any) -> bytes:
    try:
        return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # Slower, but it supports objects such as a lambda
        return dill.dumps(value)


def _failed_run(simulation: Simulation, error: BaseException) -> FailedRun:
    run = simulation.run
    return FailedRun(
        simulation=run.simulation_id,
        subset=run.subset_id,
        run=simulation.run_label,
        timestep=simulation.timestep,
        substep=simulation.substep,
        params=run.params,
        error=error,
        traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)),
    )


def _portable(error: BaseException) -> BaseException:
    """The error, or a substitute if it can't be sent to another process."""
    try:
        pickle.loads(_dumps(error))
        return error
    except Exception:
        return RuntimeError(f"{type(error).__qualname__}: {error}")


def worker_count(n_runs: int) -> int:
    return max(1, min(n_runs, available_cpus()))


def available_cpus() -> int:
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
