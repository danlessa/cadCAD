"""The options for keeping only a part of the results, and for writing them to disk."""
import pickle

import pandas as pd  # type: ignore
import pytest

from cadCAD.configuration import Experiment
from cadCAD.configuration.utils import config_sim
from cadCAD.engine import ExecutionContext, ExecutionMode, Executor
from cadCAD.engine.results import StoredRecords
from cadCAD.tools import easy_run

MODES = [ExecutionMode.single_mode, ExecutionMode.multi_mode]
INDEX = ['simulation', 'subset', 'run', 'substep', 'timestep']


def add(params, _ss, _h, state, _i):
    return 'x', state['x'] + params['k']


def seen(_p, _ss, history, state, _i):
    """What the model has access to, which must not depend on the options."""
    return 'seen', (len(history), len(history[-1]), sorted(history[-1][-1]), state['x'])


BLOCKS = [{'policies': {}, 'variables': {'x': add}}, {'policies': {}, 'variables': {'seen': seen}},
          {'policies': {}, 'variables': {'x': add}}]
STATE = {'x': 0, 'seen': None}


def executor(mode=ExecutionMode.single_mode, blocks=BLOCKS, state=STATE, **kwargs) -> Executor:
    exp = Experiment()
    exp.append_model(
        sim_configs=config_sim({'N': 2, 'T': range(3), 'M': {'k': [1, 2, 0]}}),
        initial_state=state,
        partial_state_update_blocks=blocks,
    )
    return Executor(ExecutionContext(mode), exp.configs, supress_print=True, **kwargs)


def records(mode=ExecutionMode.single_mode, **kwargs) -> list:
    return list(executor(mode, **kwargs).execute()[0])


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('substeps,expected', [(None, {1, 2, 3}), ('last', {3}), ([1, 3], {1, 3}), ([], set())])
def test_keep_substeps(mode, substeps, expected):
    kept = records(mode, keep_substeps=substeps)
    assert kept == [r for r in records() if r['substep'] in expected or r['timestep'] == 0]


@pytest.mark.parametrize('mode', MODES)
def test_keep_variables(mode):
    kept = records(mode, keep_variables=['x'])
    assert kept == [{k: v for k, v in r.items() if k != 'seen'} for r in records()]
    assert set(kept[0]) == {'x', *INDEX}


@pytest.mark.parametrize('options', [
    {'keep_substeps': 'first'}, {'keep_variables': 'x'}, {'keep_variables': ['x', 'typo']},
])
def test_invalid_options_are_rejected_before_the_execution(options):
    with pytest.raises(ValueError):
        executor(**options)


@pytest.mark.parametrize('mode', MODES)
def test_results_on_disk_are_the_same_as_in_memory(mode, tmp_path):
    output_dir = tmp_path / 'new' / 'results'
    stored, tensor_fields, sessions = executor(mode, output_dir=output_dir, keep_substeps='last').execute()
    expected = records(keep_substeps='last')
    assert list(stored) == expected
    assert list(stored) == expected  # It can be read again
    assert len(tensor_fields) == len(sessions) == 6
    pd.testing.assert_frame_equal(pd.DataFrame(stored), pd.DataFrame(expected))

    # One run at a time, and later on
    runs = list(StoredRecords(output_dir).runs())
    assert [(r[0]['subset'], r[0]['run']) for r in runs] == [(s, n) for s in range(3) for n in (1, 2)]
    assert stored.files[3].name == '3_simulation_0_subset_1_run_2.pkl'
    assert sorted(output_dir.iterdir()) == stored.files


def test_more_than_ten_runs_on_disk_are_sorted(tmp_path):
    exp = Experiment()
    exp.append_model(sim_configs=config_sim({'N': 12, 'T': range(1), 'M': {}}), initial_state={'x': 0})
    stored, _, _ = Executor(ExecutionContext(), exp.configs, supress_print=True, output_dir=tmp_path).execute()
    assert [r['run'] for r in stored if r['timestep'] == 0] == list(range(1, 13))


def test_results_are_not_written_over_other_files(tmp_path):
    (tmp_path / 'notes.txt').write_text('mine')
    with pytest.raises(FileExistsError):
        executor(output_dir=tmp_path).execute()
    assert [f.name for f in tmp_path.iterdir()] == ['notes.txt']


def fail_on_the_last_subset(params, _ss, _h, state, _i):
    return 'x', 1 / params['k']


@pytest.mark.parametrize('raise_errors', [True, False])
def test_the_runs_that_finished_before_an_error_are_on_disk(raise_errors, tmp_path):
    blocks = [{'policies': {}, 'variables': {'x': fail_on_the_last_subset}}]
    execution = executor(blocks=blocks, output_dir=tmp_path, raise_errors=raise_errors)
    if raise_errors:
        with pytest.raises(ZeroDivisionError):
            execution.execute()
    else:
        with pytest.warns(UserWarning, match='2 of the 6 runs failed'):
            execution.execute()
    assert [(r[0]['subset'], r[0]['run']) for r in StoredRecords(tmp_path).runs()] == [(0, 1), (0, 2), (1, 1), (1, 2)]


def store_function(_p, _ss, _h, _s, _i):
    return 'x', lambda: 'only dill can serialize this'


def test_objects_that_only_dill_supports_can_be_on_disk(tmp_path):
    stored, _, _ = executor(blocks=[{'policies': {}, 'variables': {'x': store_function}}], output_dir=tmp_path).execute()
    assert pickle.loads(stored.files[0].read_bytes())[-1]['x']() == 'only dill can serialize this'


@pytest.mark.parametrize('blocks', [BLOCKS, BLOCKS[:1], []])
@pytest.mark.parametrize('N_timesteps', [3, 0])
def test_easy_run_drops_the_substeps_as_before(blocks, N_timesteps):
    args = (STATE, {'k': [1, 2]}, blocks, N_timesteps, 2)
    complete = easy_run(*args, drop_substeps=False, supress_print=True)
    is_kept = (complete.timestep == 0) | (complete.substep == complete.substep.max())
    dropped = easy_run(*args, supress_print=True)
    pd.testing.assert_frame_equal(dropped, complete[is_kept].drop(columns='substep'))


def test_easy_run_keep_variables():
    df = easy_run(STATE, {'k': [1]}, BLOCKS, 3, 1, supress_print=True, keep_variables=['x'])
    assert df.columns.tolist() == ['x', 'simulation', 'subset', 'run', 'timestep', 'k']
