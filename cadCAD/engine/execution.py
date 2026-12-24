import os
import pickle
import traceback
from typing import Any, Collection, List, Sequence

from multiprocess import Pool, TimeoutError, active_children  # type: ignore
from multiprocess.pool import RemoteTraceback  # type: ignore

from cadCAD.engine.results import serialize
from cadCAD.engine.simulation import Simulation, SimulationRun
from cadCAD.types import State


def single_proc_exec(runs: Sequence[SimulationRun]) -> List[State]:
    """Execute the runs one after the other in this process."""
    return [record for run in runs for record in Simulation(run).execute()]


def parallelize_simulations(runs: Sequence[SimulationRun]) -> List[State]:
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
        results: List[State] = []
        for _ in runs:
            records, error, error_traceback = pickle.loads(_next_outcome(outcomes, workers))
            if error is not None:
                raise error from RemoteTraceback(error_traceback)
            results.extend(records)
        return results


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
    The records of a run, or its error and the traceback, already serialized.
    The pool would wait forever for a result that is not possible to restore,
    and so nothing is left for it to serialize.
    """
    try:
        return serialize((Simulation(run).execute(), None, None))
    except (Exception, SystemExit) as error:
        text = ''.join(traceback.format_exception(type(error), error, error.__traceback__))
        return serialize((None, _portable(error), text))


def _portable(error: BaseException) -> BaseException:
    """The error, or a substitute if it can't be sent to another process."""
    try:
        pickle.loads(serialize(error))
        return error
    except Exception:
        return RuntimeError(f"{type(error).__qualname__}: {error}")


def worker_count(n_runs: int) -> int:
    return max(1, min(n_runs, available_cpus()))


def available_cpus() -> int:
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
