"""What happens to an execution when some of its runs raise an error."""
import os
import signal
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import multiprocess  # type: ignore
import pytest

import cadCAD
from cadCAD.configuration import Experiment
from cadCAD.configuration.utils import config_sim
from cadCAD.engine import ExecutionContext, ExecutionMode, Executor
from cadCAD.tools import easy_run

MODES = [ExecutionMode.single_mode, ExecutionMode.multi_mode]
START_METHODS = multiprocess.get_all_start_methods()


class CustomError(Exception):
    """An exception that can't be unpickled, as it does not give its arguments to the base class."""
    def __init__(self, code, detail):
        super().__init__(f'{code}: {detail}')


def divide(params, _ss, _h, state, _i):
    if state['timestep'] == 1:
        return 'x', 6 / (params['k'] - 2)
    return 'x', params['k']


def raise_custom_error(_p, _ss, _h, _s, _i):
    raise CustomError(3, 'boom')


def exit_program(_p, _ss, _h, _s, _i):
    sys.exit(3)


def killed(_p, _ss, _h, _s, _i):
    os.kill(os.getpid(), signal.SIGKILL)


def unpicklable(params, _ss, _h, _s, _i):
    return 'x', (i for i in range(3)) if params['k'] == 2 else params['k']


def executor(function, mode, M=None, **kwargs) -> Executor:
    exp = Experiment()
    exp.append_model(
        sim_configs=config_sim({'N': 2, 'T': range(3), 'M': M or {'k': [1, 2, 3], 'other': ['a']}}),
        initial_state={'x': 0},
        partial_state_update_blocks=[{'policies': {}, 'variables': {'x': function}}],
    )
    return Executor(ExecutionContext(mode), exp.configs, supress_print=True, **kwargs)


@pytest.mark.parametrize('mode', MODES)
def test_an_error_identifies_the_run(mode, capsys):
    with pytest.raises(ZeroDivisionError) as error:
        executor(divide, mode).execute()
    note = ''.join(getattr(error.value, '__notes__', [])) or capsys.readouterr().err
    assert ("simulation 0, subset 1, run 1, on timestep 2 and substep 1, "
            "with the parameters {'k': 2, 'other': 'a'}") in note


def test_an_error_on_a_worker_has_its_traceback():
    with pytest.raises(ZeroDivisionError) as error:
        executor(divide, ExecutionMode.multi_mode).execute()
    assert "return 'x', 6 / (params['k'] - 2)" in str(error.value.__cause__)


@pytest.mark.parametrize('mode', MODES)
def test_the_finished_runs_can_be_kept(mode):
    execution = executor(divide, mode, raise_errors=False)
    with pytest.warns(UserWarning, match='2 of the 6 runs failed') as caught:
        records, tensor_fields, sessions = execution.execute()
    assert any('division by zero' in str(w.message) for w in caught)

    # The order is the one of the configurations
    finished = [(r['subset'], r['run'], r['x']) for r in records if r['timestep'] == 3]
    assert finished == [(0, 1, 1), (0, 2, 1), (2, 1, 3), (2, 2, 3)]
    assert len(records) == 4 * 4
    assert len(tensor_fields) == len(sessions) == 6

    failed = execution.failed_runs
    assert [(f.simulation, f.subset, f.run, f.timestep, f.substep) for f in failed] == [(0, 1, 1, 2, 1), (0, 1, 2, 2, 1)]
    assert all(f.params == {'k': 2, 'other': 'a'} for f in failed)
    assert all(isinstance(f.error, ZeroDivisionError) and 'in divide' in f.traceback for f in failed)


@pytest.mark.parametrize('mode', MODES)
def test_there_are_no_failures_nor_warnings_when_all_runs_finish(mode):
    execution = executor(divide, mode, M={'k': [1, 3]}, raise_errors=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        records, _, _ = execution.execute()
    assert len(records) == 4 * 4 and execution.failed_runs == []


def test_a_state_that_cannot_leave_the_worker_is_a_failure_of_its_run():
    execution = executor(unpicklable, ExecutionMode.multi_mode, raise_errors=False)
    with pytest.warns(UserWarning, match='2 of the 6 runs failed'):
        records, _, _ = execution.execute()
    assert {r['subset'] for r in records} == {0, 2}


def execute_on_another_process(function, start_method) -> subprocess.CompletedProcess:
    """So that an execution that never ends makes the test fail, instead of blocking it."""
    script = textwrap.dedent(f'''
        import multiprocess
        from testing import test_failed_runs as models

        if __name__ == '__main__':
            multiprocess.set_start_method({start_method!r})
            models.executor(models.{function.__name__}, 'multi_proc').execute()
    ''')
    paths = [str(Path(cadCAD.__file__).parents[1]), str(Path(__file__).parents[1])]
    return subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60,
                          env={**os.environ, 'PYTHONPATH': os.pathsep.join(paths)})


@pytest.mark.parametrize('start_method', START_METHODS)
def test_an_exception_that_cannot_be_unpickled_does_not_block_the_execution(start_method):
    result = execute_on_another_process(raise_custom_error, start_method)
    assert result.returncode == 1
    assert 'RuntimeError: CustomError: 3: boom' in result.stderr
    assert 'in raise_custom_error' in result.stderr


@pytest.mark.parametrize('start_method', START_METHODS)
def test_exiting_from_a_model_does_not_block_the_execution(start_method):
    assert execute_on_another_process(exit_program, start_method).returncode == 3


@pytest.mark.skipif(os.name == 'nt', reason='uses POSIX signals')
@pytest.mark.parametrize('start_method', START_METHODS)
def test_a_killed_worker_does_not_block_the_execution(start_method):
    result = execute_on_another_process(killed, start_method)
    assert result.returncode == 1
    assert 'A worker process was terminated (exit code -9)' in result.stderr


@pytest.mark.parametrize('exec_mode', ['single', 'multi'])
def test_easy_run_assigns_the_parameters_of_the_runs_that_finished(exec_mode):
    blocks = [{'policies': {}, 'variables': {'x': divide}}]
    with pytest.warns(UserWarning, match='1 of the 3 runs failed'):
        df = easy_run({'x': 0}, {'k': [1, 2, 3], 'other': ['a', 'b', 'c']}, blocks, 3, 1,
                      exec_mode=exec_mode, supress_print=True, raise_errors=False)
    last = df[df.timestep == 3]
    assert last[['x', 'k', 'other']].values.tolist() == [[1, 1, 'a'], [3, 3, 'c']]


def test_easy_run_raises_the_error_when_no_run_finishes():
    blocks = [{'policies': {}, 'variables': {'x': divide}}]
    with pytest.warns(UserWarning), pytest.raises(ZeroDivisionError):
        easy_run({'x': 0}, {'k': [2]}, blocks, 3, 2, supress_print=True, raise_errors=False)
