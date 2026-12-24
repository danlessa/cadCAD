import warnings
from collections.abc import Mapping
from reprlib import repr as short_repr
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from copy import deepcopy, copy
from functools import reduce
from funcy import curry # type: ignore

from cadCAD.utils import flatten, function_name, with_additional_objs
from cadCAD.engine.utils import engine_exception
from cadCAD.types import *

id_exception: callable = curry(engine_exception)(KeyError)(KeyError)(None)

Aggregator = Callable[[object, object], object]


def split_engine_options(additional_objs: Any) -> Tuple[bool, Any]:
    """Separate the options of the engine from the objects that are meant for the model."""
    if not isinstance(additional_objs, dict) or 'deepcopy_off' not in additional_objs:
        return False, additional_objs
    model_objs = {k: v for k, v in additional_objs.items() if k != 'deepcopy_off'}
    return bool(additional_objs['deepcopy_off']), model_objs or None


def state_update(suf: StateUpdateFunction, update: object) -> Tuple[str, Any]:
    if not isinstance(update, (tuple, list)) or len(update) != 2:
        raise ValueError(
            f"The State Update Function {function_name(suf)} must return a (variable, value) tuple, "
            f"but it returned {short_repr(update)}")
    return update[0], update[1]


def compose(init_reduction_funct: Aggregator,
            funct_list: List[Aggregator],
            val_list: dict) -> object:
    """
    Reduce the nested policy input dict into a simple one.
    """
    result, i = None, 0
    def composition(x): return [reduce(
        init_reduction_funct, x.values())] + funct_list
    for g in composition(val_list):
        if i == 0:
            result = g
            i = 1
        else:
            result = g(result)
    return result

class Executor:
    def __init__(
        self,
        policy_ops,
        policy_update_exception: callable = id_exception,
        state_update_exception: callable = id_exception
    ) -> None:

        self.policy_ops = policy_ops
        self.state_update_exception = state_update_exception
        self.policy_update_exception = policy_update_exception
        self.warnings: Set[str] = set()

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

    def get_policy_input(
        self,
        sweep_dict: Dict[str, List[object]],
        sub_step: int,
        sL: List[dict[str, object]],
        s: Dict[str, object],
        funcs: List[Tuple[callable, callable]]
    ) -> Dict[str, object]:
        """
        Retrieves the Policy Input for usage on State Update Functions

        Arguments:
            sweep_dict - System Parameters
            sub_step - Execution order in regards to PSUBs
            sL - History of the variables state
            s - Current variables state
            funcs - list of cadCAD Policies to be executed, and how to call each one
        """

        ops = self.policy_ops

        def execute_policy(f: PolicyFunction, call: PolicyFunction) -> dict:
            output = call(sweep_dict, sub_step, sL, s)
            if not isinstance(output, Mapping):
                raise TypeError(
                    f"The policy {function_name(f)} must return a dictionary of signals, "
                    f"but it returned {short_repr(output)}")
            return output

        col_results: List[PolicyOutput] = [execute_policy(f, call) for f, call in funcs]
        # Create a nested dict containing all results combination
        # new_dict[policy_input][policy_ordinal] = policy_input_value
        new_dict: dict = {}
        for i, col_result in enumerate(col_results):
            for label, value in col_result.items():
                if label not in new_dict.keys():
                    new_dict[label] = {}
                else:
                    pass
                new_dict[label][i] = value

        # Aggregator functions
        ops_head, *ops_tail = ops

        # Function for aggregating a combination of policy inputs
        # for the same signal
        def f(val_list):
            return compose(init_reduction_funct=ops_head,
                           funct_list=ops_tail,
                           val_list=val_list)

        # Generate dict to be consumed by SUFs
        policy_input = {
            label: f(val_list)
            for label, val_list
            in new_dict.items()}

        return policy_input

    def apply_env_proc(
        self,
        sweep_dict,
        env_processes: Dict[str, callable],
        state_dict: Dict[str, object]
    ) -> Dict[str, object]:

        def env_composition(target_field, state_dict, target_value):
            env_update = env_processes[target_field]
            if isinstance(env_update, list):
                for f in env_update:
                    target_value = f(sweep_dict, target_value)
            elif callable(env_update):
                target_value = env_update(state_dict, sweep_dict, target_value)
            else:
                target_value = env_update

            return target_value

        filtered_state_dict = {
            k: v for k, v in state_dict.items() if k in env_processes.keys()}
        env_proc_dict = {
            target_field: env_composition(
                target_field, state_dict, target_value)
            for target_field, target_value in filtered_state_dict.items()
        }

        for k, v in env_proc_dict.items():
            state_dict[k] = v

        return state_dict

    # mech_step
    def partial_state_update(
        self,
        sweep_dict: Parameters,
        sub_step: Substep,
        sL: List[State],
        sH: StateHistory,
        state_funcs: List[StateUpdateFunction],
        policy_funcs: List[PolicyFunction],
        env_processes: EnvProcesses,
        time_step: int,
        run: int,
        deepcopy_off: bool
    ) -> List[dict[str, object]]:

        last_in_obj = copy(sL[-1]) if deepcopy_off else deepcopy(sL[-1])

        _input: Dict[str, Any] = self.policy_update_exception(
            self.get_policy_input(sweep_dict, sub_step, sH, last_in_obj, policy_funcs)
        )

        def transfer_missing_fields(source, destination):
            for k in source:
                if k not in destination:
                    destination[k] = source[k]
            del source  
            return destination

        new_state_vars: Dict[str, Any] = {}
        for name, f, call in state_funcs:
            variable, value = state_update(
                f, self.state_update_exception(call(sweep_dict, sub_step, sH, last_in_obj, _input)))
            if variable not in last_in_obj or (name is not None and variable != name):
                self.warn_unexpected_variable(name, f, variable, variable in last_in_obj)
            new_state_vars[variable] = value

        last_in_copy: Dict[str, Any] = transfer_missing_fields(last_in_obj, new_state_vars)
        last_in_copy: Dict[str, Any] = self.apply_env_proc(sweep_dict, env_processes, last_in_copy)
        last_in_copy['substep'], last_in_copy['timestep'], last_in_copy['run'] = sub_step, time_step, run

        sL.append(last_in_copy)
        del last_in_copy

        return sL

    # mech_pipeline - state_update_block
    def state_update_pipeline(
        self,
        sweep_dict: Dict[str, List[object]],
        simulation_list,
        configs: List[tuple[list[callable], List[callable]]],
        env_processes: Dict[str, callable],
        time_step: int,
        run: int,
        deepcopy_off: bool
    ) -> List[dict[str, object]]:

        sub_step = 0
        states_list_copy: List[dict[str, object]] = tuple(simulation_list[-1])
        genesis_states: Dict[str, object] = states_list_copy[-1].copy()
#         genesis_states: Dict[str, object] = states_list_copy[-1]

        if len(states_list_copy) == 1:
            genesis_states['substep'] = sub_step

        del states_list_copy
        states_list: List[dict[str, object]] = [genesis_states]

        sub_step += 1
        for [s_conf, p_conf] in configs:
            states_list: List[dict[str, object]] = self.partial_state_update(
                sweep_dict, sub_step, states_list, simulation_list, s_conf, p_conf, env_processes, time_step, run,
                deepcopy_off
            )
            sub_step += 1

        time_step += 1

        return states_list

    # state_update_pipeline
    def run_pipeline(
        self,
        sweep_dict: Dict[str, List[object]],
        states_list: List[dict[str, object]],
        configs: List[tuple[list[callable], List[callable]]],
        env_processes: Dict[str, callable],
        time_seq: range,
        run: int,
        deepcopy_off: bool
    ) -> List[list[dict[str, object]]]:
        time_seq: List[int] = [x + 1 for x in time_seq]
        simulation_list: List[list[dict[str, object]]] = [states_list]

        for time_step in time_seq:
            pipe_run: List[dict[str, object]] = self.state_update_pipeline(
                sweep_dict, simulation_list, configs, env_processes, time_step, run, deepcopy_off
            )
            _, *pipe_run = pipe_run
            simulation_list.append(pipe_run)

        return simulation_list

    def simulation(
        self,
        sweep_dict: SweepableParameters,
        states_list: StateHistory,
        configs,
        env_processes: EnvProcesses,
        time_seq: TimeSeq,
        simulation_id: SimulationID,
        run: int,
        subset_id: SubsetID,
        subset_window: SubsetWindow,
        configured_N: int,
        # remote_ind
        additional_objs: Union[None, Dict]=None
    ):
        run += 1
        subset_window.appendleft(subset_id)

        # A function gets the additional objects only if it has an argument for them
        deepcopy_off, model_objs = split_engine_options(additional_objs)
        configs = [
            (
                [(name, f, with_additional_objs(f, 5, model_objs)) for name, f in state_funcs],
                [(f, with_additional_objs(f, 4, model_objs)) for f in policy_funcs]
            )
            for state_funcs, policy_funcs in configs
        ]

        def execute_run(sweep_dict, states_list, configs, env_processes, time_seq, _run) -> List[dict[str, object]]:
            def generate_init_sys_metrics(genesis_states_list, sim_id, _subset_id, _run, _subset_window):
                for D in genesis_states_list:
                    d = D.copy()
                    d['simulation'], d['subset'], d['run'], d['substep'], d['timestep'] = \
                        sim_id, _subset_id, _run, 0, 0
                    yield d

            states_list_copy: List[dict[str, object]] = list(
                generate_init_sys_metrics(
                    tuple(states_list), simulation_id, subset_id, run, subset_window)
            )

            first_timestep_per_run: List[dict[str, object]] = self.run_pipeline(
                sweep_dict, states_list_copy, configs, env_processes, time_seq, run, deepcopy_off
            )
            del states_list_copy

            return first_timestep_per_run

        pipe_run = flatten(
            [execute_run(sweep_dict, states_list, configs,
                         env_processes, time_seq, run)]
        )

        return pipe_run
