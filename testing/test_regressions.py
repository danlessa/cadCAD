"""
Regression tests for bugs found while reviewing version 0.5.3.

Each test states the behaviour that used to be wrong.
"""
import functools
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore
import pytest

import cadCAD
from cadCAD.configuration import Experiment
from cadCAD.configuration.utils import access_block, config_sim, var_trigger
from cadCAD.engine import ExecutionContext, ExecutionMode, Executor
from cadCAD.tools import easy_run, generic_suf

SINGLE = ExecutionMode.single_mode
MULTI = ExecutionMode.multi_mode
LOCAL = ExecutionMode.local_mode


def run(blocks, state, N=1, T=3, M=None, mode=LOCAL, additional_objs=None, **model) -> pd.DataFrame:
    exp = Experiment()
    exp.append_model(
        sim_configs=config_sim({'N': N, 'T': range(T), 'M': M or {'k': [1]}}),
        initial_state=state,
        partial_state_update_blocks=blocks,
        **model
    )
    context = ExecutionContext(mode, additional_objs=additional_objs)
    records, _, _ = Executor(context, exp.configs, supress_print=True).execute()
    return pd.DataFrame(records)


def block(policies=None, **variables):
    return {'policies': policies or {}, 'variables': variables}


def draw_numpy(_p, _ss, _h, _s, _i):
    return 'x', float(np.random.rand())


def draw_stdlib(_p, _ss, _h, _s, _i):
    return 'x', random.random()


def increment(_p, _ss, _h, s, _i):
    return 'x', s['x'] + 1


def trajectories(df: pd.DataFrame) -> list:
    return [tuple(g.x) for _, g in df[df.timestep > 0].groupby(['simulation', 'subset', 'run'])]


# --- Random streams ---------------------------------------------------------


@pytest.mark.parametrize('suf', [draw_numpy, draw_stdlib])
def test_parallel_runs_draw_distinct_random_numbers(suf):
    paths = trajectories(run([block(x=suf)], {'x': 0.0}, N=5, mode=MULTI))
    assert len(set(paths)) == 5


def test_parallel_sweep_draws_distinct_random_numbers():
    paths = trajectories(run([block(x=draw_numpy)], {'x': 0.0}, M={'k': [1, 2, 3]}, mode=MULTI))
    assert len(set(paths)) == 3


def test_seeding_numpy_before_a_parallel_execution_is_reproducible():
    results = []
    for _ in range(2):
        np.random.seed(42)
        results.append(trajectories(run([block(x=draw_numpy)], {'x': 0.0}, N=4, mode=MULTI)))
    assert results[0] == results[1]
    assert len(set(results[0])) == 4


@pytest.mark.parametrize('suf', [draw_numpy, draw_stdlib])
def test_model_seed_gives_the_same_streams_in_every_mode(suf):
    single, multi, other = [
        trajectories(run([block(x=suf)], {'x': 0.0}, N=3, M={'k': [1, 2]}, mode=mode, seeds=seed))
        for mode, seed in ((SINGLE, 7), (MULTI, 7), (MULTI, 8))
    ]
    assert single == multi
    assert len(set(single)) == 6
    assert not set(single) & set(other)


def test_model_seed_leaves_the_callers_generators_alone():
    np.random.seed(1)
    random.seed(1)
    expected = (np.random.rand(), random.random())
    np.random.seed(1)
    random.seed(1)
    run([block(x=draw_numpy)], {'x': 0.0}, N=2, mode=SINGLE, seeds=7)
    assert (np.random.rand(), random.random()) == expected


def test_single_mode_without_a_seed_uses_the_global_stream():
    np.random.seed(3)
    expected = list(np.random.rand(3))
    np.random.seed(3)
    df = run([block(x=draw_numpy)], {'x': 0.0}, T=3, mode=SINGLE)
    assert list(df.x[1:]) == expected


# --- Parallelism ------------------------------------------------------------


def clock_in(_p, _ss, _h, _s, _i):
    start = time.time()
    time.sleep(0.5)
    return 'x', (start, time.time(), os.getpid())


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason='needs two CPUs')
@pytest.mark.parametrize('N,sweep', [(2, [1]), (1, [1, 2])])
def test_runs_and_sweeps_of_one_model_overlap_in_time(N, sweep):
    spans = [path[0] for path in trajectories(
        run([block(x=clock_in)], {'x': None}, N=N, T=1, M={'k': sweep}, mode=MULTI))]
    assert max(start for start, _, _ in spans) < min(end for _, end, _ in spans)


def test_state_that_only_dill_supports_is_returned_by_workers():
    df = run([block(x=lambda _p, _ss, _h, s, _i: ('x', lambda: s['timestep']))], {'x': None}, N=2, T=2, mode=MULTI)
    assert [f() for f in df[df.timestep > 0].x] == [0, 1, 0, 1]


def test_worker_processes_are_capped_at_the_cpu_count(monkeypatch):
    from cadCAD.engine import execution
    monkeypatch.setattr(execution, 'available_cpus', lambda: 2)
    assert execution.worker_count(50) == 2
    assert execution.worker_count(1) == 1


# --- additional_objs and deepcopy_off ----------------------------------------


class CopyCounter:
    def __init__(self, copies=0):
        self.copies = copies

    def __deepcopy__(self, _memo):
        return CopyCounter(self.copies + 1)


@pytest.mark.parametrize('N,mode', [(1, SINGLE), (2, MULTI)])
def test_deepcopy_off_is_honoured_in_every_mode(N, mode):
    copies = {}
    for off in (True, False):
        df = run([block(x=increment)] * 2, {'x': 0, 'probe': CopyCounter()}, N=N, T=5, mode=mode,
                 additional_objs={'deepcopy_off': off})
        copies[off] = max(probe.copies for probe in df.probe)
    # `append_model` takes one copy of the initial state; there are 10 substeps
    assert copies == {True: 1, False: 11}


@pytest.mark.parametrize('N,mode', [(1, SINGLE), (2, MULTI)])
def test_additional_objs_reach_only_the_functions_that_ask_for_them(N, mode):
    policies = {
        'plain': lambda _p, _ss, _h, _s: {'plain': 1},
        'extra': lambda _p, _ss, _h, _s, objs: {'extra': objs['bonus']},
        'optional': lambda _p, _ss, _h, _s, objs=None: {'optional': objs['bonus']},
    }

    def total(_p, _ss, _h, s, signal, objs):
        return 'x', s['x'] + sum(signal.values()) + objs['bonus']

    df = run([block(policies, x=total), block(y=lambda _p, _ss, _h, s, _i: ('y', s['y'] + 1))],
             {'x': 0, 'y': 0}, N=N, T=2, mode=mode, additional_objs={'bonus': 10, 'deepcopy_off': True})
    final = df[(df.timestep == 2) & (df.substep == 2)]
    assert set(final.x) == {62}
    assert set(final.y) == {2}


def test_additional_objs_reach_functions_behind_a_trigger():
    def bonus(_p, _ss, _h, s, _i, objs):
        return 'x', s['x'] + objs['bonus']

    suf = var_trigger('x', bonus, {'timestep': [0]}, lambda a, b: a and b)
    df = run([block(x=suf)], {'x': 0}, T=3, additional_objs={'bonus': 5})
    assert list(df.x) == [0, 5, 5, 5]


def test_default_arguments_are_not_overwritten_when_there_are_no_additional_objs():
    sufs = {k: (lambda _p, _ss, _h, s, _i, k=k: (k, s[k] + len(k))) for k in ('a', 'bb')}
    df = run([block(**sufs)], {'a': 0, 'bb': 0}, T=2)
    assert (df.a.iloc[-1], df.bb.iloc[-1]) == (2, 4)


@pytest.mark.parametrize('N_samples', [1, 2])
@pytest.mark.parametrize('deepcopy_off', [False, True])
def test_easy_run_works_for_any_number_of_configs(N_samples, deepcopy_off):
    blocks = [block({'p': lambda _p, _ss, _h, _s: {'d': 2}}, x=lambda _p, _ss, _h, s, i: ('x', s['x'] + i['d'])),
              block(x=increment)]
    df = easy_run({'x': 0}, {'k': [1]}, blocks, 3, N_samples, deepcopy_off=deepcopy_off, supress_print=True)
    assert len(df) == 4 * N_samples
    assert set(df[df.timestep == 3].x) == {9}


# --- Model functions ----------------------------------------------------------


class Adder:
    def __init__(self, amount):
        self.amount = amount

    def __call__(self, _p, _ss, _h, s, _i):
        return 'x', s['x'] + self.amount


def add_amount(amount, _p, _ss, _h, s, _i):
    return 'x', s['x'] + amount


@pytest.mark.parametrize('suf', [
    functools.partial(add_amount, 2),
    Adder(2),
    Adder(2).__call__,
    lambda *args: ('x', args[3]['x'] + 2),
])
def test_any_callable_can_be_a_state_update_function(suf):
    assert list(run([block(x=suf)], {'x': 0}, T=2).x) == [0, 2, 4]


def test_errors_raised_by_a_model_function_are_not_replaced():
    def broken(_p, _ss, _h, _s, _i):
        raise ValueError('negative balance in pool 7')

    with pytest.raises(ValueError, match='negative balance in pool 7'):
        run([block(x=broken)], {'x': 0})


@pytest.mark.parametrize('value', [None, 5, ('x',), ('x', 1, 2), 'xy'])
def test_a_bad_state_update_return_value_names_the_function(value):
    def returns_rubbish(_p, _ss, _h, _s, _i):
        return value

    with pytest.raises(ValueError, match='returns_rubbish'):
        run([block(x=returns_rubbish)], {'x': 0})


def test_a_bad_policy_return_value_names_the_function():
    def forgot_to_return(_p, _ss, _h, _s):
        pass

    with pytest.raises(TypeError, match='forgot_to_return'):
        run([block({'p': forgot_to_return}, x=increment)], {'x': 0})


def test_updating_an_unknown_state_variable_warns():
    with pytest.warns(UserWarning, match="'typo'"):
        run([block(x=lambda _p, _ss, _h, _s, _i: ('typo', 1))], {'x': 0}, mode=SINGLE)


def test_models_whose_blocks_only_have_policies_run():
    df = run([block({'p': lambda _p, _ss, _h, _s: {'d': 1}})], {'x': 5}, T=2)
    assert list(df.x) == [5, 5, 5]


def test_models_without_blocks_keep_their_state_and_run_env_processes():
    df = run([], {'a': 1, 'x': 1}, T=3, env_processes={'x': lambda _s, _p, value: value * 2})
    assert list(df.a) == [1, 1, 1, 1]
    assert list(df.x) == [1, 2, 4, 8]


def test_execution_does_not_modify_the_users_blocks():
    blocks = [{'policies': {}, 'states': {'x': increment}}]
    run(blocks, {'x': 0})
    assert list(blocks[0]) == ['policies', 'states']


# --- Exogenous states -----------------------------------------------------------


def tick(_p, _ss, _h, s, _i):
    return 'clock', s['clock'] + 1


def test_exogenous_states_update_once_per_timestep():
    df = run([block(x=increment)] * 3, {'x': 0, 'clock': 0}, T=3, raw_exogenous_states={'clock': tick})
    assert list(df.clock) == [0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert df.x.iloc[-1] == 9


def test_exogenous_states_can_update_every_substep():
    df = run([block(x=increment)] * 2, {'x': 0, 'clock': 0}, T=2, raw_exogenous_states={'clock': tick},
             _exo_update_per_ts=False)
    assert list(df.clock) == [0, 1, 2, 3, 4]


# --- Configuration helpers --------------------------------------------------------


def swept(M):
    configs = config_sim({'N': 1, 'T': range(2), 'M': M})
    return [c['M'] for c in configs] if isinstance(configs, list) else configs['M']


@pytest.mark.parametrize('M,expected', [
    ({}, {}),
    ({'a': 1, 'b': 2}, {'a': 1, 'b': 2}),
    ({'a': [1], 'b': 5}, [{'a': 1, 'b': 5}]),
    ({'a': [1, 2], 'b': 5}, [{'a': 1, 'b': 5}, {'a': 2, 'b': 5}]),
    ({'a': [1, 2], 'b': [5], 'c': [3, 4]}, [{'a': 1, 'b': 5, 'c': 3}, {'a': 2, 'b': 5, 'c': 4}]),
    ({'a': (1, 2)}, {'a': (1, 2)}),
    ({'a': [(1, 2)], 'b': 'text'}, [{'a': (1, 2), 'b': 'text'}]),
])
def test_config_sim_accepts_constants_next_to_sweeps(M, expected):
    assert swept(M) == expected


def test_config_sim_names_the_parameters_with_mismatched_lengths():
    with pytest.raises(ValueError, match="'b': 3"):
        swept({'a': [1, 2], 'b': [1, 2, 3]})


def test_config_sim_does_not_modify_its_input():
    sim_config = {'N': 1, 'T': range(2)}
    assert config_sim(sim_config)['M'] == {}
    assert sim_config == {'N': 1, 'T': range(2)}


def test_access_block_does_not_remember_earlier_calls():
    history = [[{'a': 1, 'b': 2, 'c': 3}]]
    assert access_block(history, 'a', -1) == [{'b': 2, 'c': 3}]
    assert access_block(history, 'b', -1) == [{'a': 1, 'c': 3}]
    excluded = ['c']
    assert access_block(history, 'a', -1, excluded) == [{'b': 2}]
    assert excluded == ['c']


# --- Tools ------------------------------------------------------------------------


def test_generic_suf():
    blocks = [block({'p': lambda _p, _ss, _h, s: {'x': s['x'] + 1, 'signal': 9}},
                    x=generic_suf('x'), y=generic_suf('y', 'signal'))]
    df = run(blocks, {'x': 0, 'y': 0}, T=2)
    assert list(df.x) == [0, 1, 2]
    assert list(df.y) == [0, 9, 9]


def test_easy_run_rejects_unknown_execution_modes():
    with pytest.raises(ValueError, match='exec_mode'):
        easy_run({'x': 0}, {'k': [1]}, [block(x=increment)], 2, 1, exec_mode='nope')


def test_easy_run_multi_mode():
    df = easy_run({'x': 0}, {'k': [1]}, [block(x=increment)], 2, 2, exec_mode='multi', supress_print=True)
    assert len(df) == 6


@pytest.mark.parametrize('assign_params', [['a'], {'a'}])
def test_easy_run_can_assign_a_subset_of_the_parameters(assign_params):
    df = easy_run({'x': 0}, {'a': [1, 2], 'b': [3]}, [block(x=increment)], 2, 1,
                  assign_params=assign_params, supress_print=True)
    assert set(df.a) == {1, 2}
    assert 'b' not in df


@pytest.mark.parametrize('profile_substeps', [True, False])
def test_profile_run_runs_the_model_and_leaves_the_state_alone(profile_substeps):
    from cadCAD.tools.profiling.profile_run import profile_run
    state = {'x': 0}
    df = profile_run(state, {'k': [1]}, [block(x=increment)] * 2, 3, 1,
                     profile_substeps=profile_substeps, supress_print=True)
    assert state == {'x': 0}
    assert df.x.max() == 6
    assert df.run_time.iloc[1:].is_monotonic_increasing


def test_configuration_wrapper():
    from cadCAD.tools.preparation import ConfigurationWrapper, prepare_params
    from cadCAD.tools.types import InitialValue, Param, ParamSweep
    params = {'a': ParamSweep([1, 2], int), 'b': ParamSweep([3, 4], int), 'c': Param(5, int)}
    assert prepare_params(params, cartesian_sweep=True) == {'c': [5], 'a': [1, 1, 2, 2], 'b': [3, 4, 3, 4]}
    df = ConfigurationWrapper({'x': InitialValue(0, int)}, params, [block(x=increment)], 2, 1).run(supress_print=True)
    assert len(df) == 6
    assert set(df.a) == {1, 2}


# --- Execution modes and removed names ------------------------------------------------


@pytest.mark.parametrize('context', ['dist_proc', 'nope'])
def test_unknown_execution_modes_are_rejected_up_front(context):
    with pytest.raises(ValueError, match=context):
        ExecutionContext(context)


def test_executing_without_configurations_is_an_error():
    with pytest.raises(ValueError, match='configuration'):
        Executor(ExecutionContext(), [], supress_print=True).execute()


@pytest.mark.parametrize('module,name', [
    ('cadCAD.utils', 'arrange_cols'),
    ('cadCAD.engine.utils', 'datetime_range'),
    ('cadCAD.configuration.utils', 'genereate_psubs'),
])
def test_unused_helpers_still_import_with_a_deprecation_warning(module, name):
    import importlib
    with pytest.warns(DeprecationWarning, match=name):
        assert callable(getattr(importlib.import_module(module), name))


def test_importing_the_package_is_silent():
    import subprocess
    import sys
    code = 'import cadCAD, cadCAD.engine, cadCAD.tools, cadCAD.configuration.utils, cadCAD.engine.utils'
    done = subprocess.run([sys.executable, '-W', 'error', '-c', code], capture_output=True, text=True)
    # Third-party packages may warn on import, so only look for our own modules
    assert 'cadCAD/' not in done.stderr, done.stderr


def test_the_version_is_the_one_of_the_package():
    setup = Path(__file__).parents[1].joinpath('setup.py').read_text()
    assert cadCAD.__version__ == cadCAD.version
    assert f'version = "{cadCAD.__version__}"' in setup


# --- Variables that are assigned to the function of another one --------------


def set_a(_p, _ss, _h, _s, _i):
    return 'a', 1


def set_b(_p, _ss, _h, _s, _i):
    return 'b', 2


def test_a_function_on_the_key_of_another_variable_warns_and_updates_what_it_returns():
    with pytest.warns(UserWarning) as caught:
        df = run([block(a=set_b, b=set_a)], {'a': 0, 'b': 0})
    assert [str(w.message) for w in caught] == [
        "The State Update Function set_b is assigned to 'a' on its block, but it updates 'b'",
        "The State Update Function set_a is assigned to 'b' on its block, but it updates 'a'",
    ]
    assert df.iloc[-1][['a', 'b']].tolist() == [1, 2]


def test_functions_on_their_own_key_and_exogenous_states_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        run([block(a=set_a)], {'a': 0, 'b': 0}, raw_exogenous_states={'any name': set_b})


def test_messages_about_a_triggered_function_have_its_name():
    suf = var_trigger('x', returns_nothing, {'timestep': [0]}, lambda a, b: a and b)
    with pytest.raises(ValueError, match='The State Update Function returns_nothing must return'):
        run([block(x=suf)], {'x': 0})


def returns_nothing(_p, _ss, _h, _s, _i):
    pass


@pytest.mark.parametrize('optional', [{}, {'subset_window': [0, None], 'exp_window': [0, None], 'exp_creation_ts': ''}])
def test_a_configuration_can_be_created_without_an_experiment(optional):
    config = cadCAD.configuration.Configuration(
        user_id='user',
        model_id='model',
        subset_id='default',
        sim_config=config_sim({'N': 1, 'T': range(3), 'M': {'k': 1}}),
        initial_state={'x': 0},
        partial_state_update_blocks=[block(x=increment)],
        **optional
    )
    records, _, _ = Executor(ExecutionContext(SINGLE), [config], supress_print=True).execute()
    assert [r['x'] for r in records] == [0, 1, 2, 3]
    assert {(r['simulation'], r['subset'], r['run']) for r in records} == {(0, 'default', 2)}


def test_a_configuration_accepts_the_positional_arguments_in_the_usual_order():
    config = cadCAD.configuration.Configuration(
        'user', 'model', 0, None, config_sim({'N': 1, 'T': range(1), 'M': {}}), {'x': 0}, {}, {}, {}, [block(x=increment)])
    records, _, _ = Executor(ExecutionContext(SINGLE), [config], supress_print=True).execute()
    assert records[-1]['x'] == 1


def test_the_variables_have_the_same_order_on_every_substep():
    blocks = [block(b=set_b), block(x=increment, a=set_a), block({'p': lambda _p, _ss, _h, _s: {}})]
    drawn = []

    def draw(name):
        return lambda _state, _params, _value: drawn.append(name)

    env_processes = {name: draw(name) for name in ('a', 'z', 'b')}
    exp = Experiment()
    exp.append_model(sim_configs=config_sim({'N': 1, 'T': range(2), 'M': {}}), initial_state={'z': 0, 'a': 0, 'b': 0, 'x': 0},
                     partial_state_update_blocks=blocks, env_processes=env_processes)
    records, _, _ = Executor(ExecutionContext(SINGLE), exp.configs, supress_print=True).execute()
    # The ones that are updated come first, in the order of the blocks
    assert {tuple(r)[:4] for r in records[1:]} == {('b', 'x', 'a', 'z')}
    # Which is then the order of the environmental processes, that can draw from the same random stream
    assert drawn == ['b', 'a', 'z'] * 6
