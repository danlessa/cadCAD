"""What happens to a parallel execution when its runs raise an error, or do not finish."""
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import multiprocess  # type: ignore
import pytest

import cadCAD
from cadCAD.configuration import Experiment
from cadCAD.configuration.utils import config_sim
from cadCAD.engine import ExecutionContext, Executor

START_METHODS = multiprocess.get_all_start_methods()


class CustomError(Exception):
    """An exception that can't be unpickled, as it does not give its arguments to the base class."""
    def __init__(self, code, detail):
        super().__init__(f'{code}: {detail}')


def raise_custom_error(_p, _ss, _h, _s, _i):
    raise CustomError(3, 'boom')


def exit_program(_p, _ss, _h, _s, _i):
    sys.exit(3)


def killed(_p, _ss, _h, _s, _i):
    os.kill(os.getpid(), signal.SIGKILL)


def executor(function, mode) -> Executor:
    exp = Experiment()
    exp.append_model(
        sim_configs=config_sim({'N': 2, 'T': range(3), 'M': {'k': [1, 2, 3]}}),
        initial_state={'x': 0},
        partial_state_update_blocks=[{'policies': {}, 'variables': {'x': function}}],
    )
    return Executor(ExecutionContext(mode), exp.configs, supress_print=True)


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
