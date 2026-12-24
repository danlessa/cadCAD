import os
import pickle
import traceback
from typing import Callable, Collection, Dict, List, Any, Tuple, Sequence

from multiprocess import Pool, TimeoutError, active_children  # type: ignore
from multiprocess.pool import RemoteTraceback  # type: ignore

from cadCAD.engine.results import serialize
from cadCAD.engine.seeding import seeded, spawn_run_seeds
from cadCAD.types import *
from cadCAD.utils import flatten

VarDictType = Dict[str, List[object]]
StatesListsType = List[dict[str, object]]
ConfigsType = List[tuple[list[callable], List[callable]]]
EnvProcessesType = Dict[str, callable]


def single_proc_exec(
    simulation_execs: Sequence[ExecutorFunction],
    var_dict_list: Union[Sequence[Parameters], Parameters],
    states_lists: Sequence[StateHistory],
    configs_structs: Sequence[StateUpdateBlocks],
    env_processes_list: Sequence[EnvProcesses],
    Ts: Sequence[TimeSeq],
    SimIDs: Sequence[SimulationID],
    Ns: Sequence[Run],
    ExpIDs: Sequence[int],
    SubsetIDs: Sequence[SubsetID],
    SubsetWindows: Sequence[SubsetWindow],
    configured_n: Sequence[N_Runs],
    additional_objs=None
) -> List:
    
    
    if not isinstance(var_dict_list, Sequence):
        var_dict_list = list([var_dict_list])

    raw_params = (
        simulation_execs, states_lists, configs_structs, env_processes_list,
        Ts, SimIDs, Ns, SubsetIDs, SubsetWindows, var_dict_list)
    
    results: List = []
    for raw_param in zip(*raw_params):
        simulation_exec, states_list, config, env_processes, T, sim_id, N, subset_id, subset_window, var_dict = raw_param
        result = simulation_exec(
            var_dict, states_list, config, env_processes, T, sim_id, N, subset_id, subset_window, configured_n, additional_objs
        )
        results.append(flatten(result))
    return flatten(results)

def parallelize_simulations(
    simulation_execs: List[ExecutorFunction],
    var_dict_list: List[Parameters],
    states_lists: List[StateHistory],
    configs_structs: List[StateUpdateBlocks],
    env_processes_list: List[EnvProcesses],
    Ts: List[TimeSeq],
    SimIDs: List[SimulationID],
    Ns: List[Run],
    ExpIDs: List[int],
    SubsetIDs: List[SubsetID],
    SubsetWindows: List[SubsetWindow],
    configured_n: List[N_Runs],
    additional_objs=None
):

    """
    Execute the runs in worker processes, with at most one per available CPU.

    The workers are reused, as starting a process while the threads of the pool
    are active is prone to deadlocks. Runs should then not rely on global state
    other than the `numpy.random` and `random` generators, which are seeded on
    each one of them.
    """
    runs = [
        (simulation_exec, (*args, configured_n, additional_objs), seed)
        for simulation_exec, *args, seed in zip(
            simulation_execs, var_dict_list, states_lists, configs_structs, env_processes_list,
            Ts, SimIDs, Ns, SubsetIDs, SubsetWindows, spawn_run_seeds(len(configs_structs))
        )
    ]
    other_processes = set(active_children())
    with Pool(processes=worker_count(len(runs))) as pool:
        workers = set(active_children()) - other_processes
        outcomes = pool.imap(_execute_in_worker, runs, chunksize=1)
        results: List = []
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


def _execute_in_worker(run: tuple) -> bytes:
    """
    The records of a run, or its error and the traceback, already serialized.
    The pool would wait forever for a result that is not possible to restore,
    and so nothing is left for it to serialize.
    """
    simulation_exec, args, seed = run
    try:
        with seeded(seed):
            records = flatten(simulation_exec(*args))
        return serialize((records, None, None))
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


def local_simulations(
    simulation_execs: List[ExecutorFunction],
    var_dict_list: List[Parameters],
    states_lists: List[StateHistory],
    configs_structs: List[StateUpdateBlocks],
    env_processes_list: List[EnvProcesses],
    Ts: List[TimeSeq],
    SimIDs: List[SimulationID],
    Ns: List[Run],
    ExpIDs: List[int],
    SubsetIDs: List[SubsetID],
    SubsetWindows: List[SubsetWindow],
    configured_n: List[N_Runs],
    additional_objs=None
    ):
    config_amt = len(configs_structs)

    if config_amt == 1: # and configured_n != 1
        return single_proc_exec(
            simulation_execs, var_dict_list, states_lists, configs_structs, env_processes_list,
            Ts, SimIDs, Ns, ExpIDs, SubsetIDs, SubsetWindows, configured_n, additional_objs
        )
    elif config_amt > 1: # and configured_n != 1
        return parallelize_simulations(
            simulation_execs, var_dict_list, states_lists, configs_structs, env_processes_list,
            Ts, SimIDs, Ns, ExpIDs, SubsetIDs, SubsetWindows, configured_n, additional_objs
        )
        # elif config_amt > 1 and configured_n == 1:
