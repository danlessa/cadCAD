import os
import pickle
from typing import List, Sequence, Union

from multiprocess import Pool  # type: ignore

from cadCAD.engine.simulation import SimulationRun, simulate
from cadCAD.types import State


def single_proc_exec(runs: Sequence[SimulationRun]) -> List[State]:
    """Execute the runs one after the other in this process."""
    return [record for run in runs for record in simulate(run)]


def parallelize_simulations(runs: Sequence[SimulationRun]) -> List[State]:
    """
    Execute the runs in worker processes, with at most one per available CPU.

    The workers are reused, as starting a process while the threads of the pool
    are active is prone to deadlocks. Runs should then not rely on global state
    other than the `numpy.random` and `random` generators, which are seeded on
    each one of them.
    """
    with Pool(processes=worker_count(len(runs))) as pool:
        results = pool.map(_simulate_in_worker, runs, chunksize=1)
        return [record for result in results for record in _load_records(result)]


def _simulate_in_worker(run: SimulationRun) -> Union[bytes, List[State]]:
    records = simulate(run)
    try:
        # Much faster than dill, which is what the pool uses for the results
        return pickle.dumps(records, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # Any object that only dill supports, such as a lambda
        return records


def _load_records(result: Union[bytes, List[State]]) -> List[State]:
    return pickle.loads(result) if isinstance(result, bytes) else result


def worker_count(n_runs: int) -> int:
    return max(1, min(n_runs, available_cpus()))


def available_cpus() -> int:
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
