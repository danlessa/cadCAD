import pandas as pd  # type: ignore
import pytest

from cadCAD.engine import ExecutionContext, ExecutionMode, Executor
from testing.models import param_sweep
from testing.results_comparison import compare_results_pytest, dataframe_difference
from testing.utils import comparable, read_expected_results


@pytest.fixture(scope='module')
def results() -> pd.DataFrame:
    executor = Executor(ExecutionContext(ExecutionMode.local_mode), param_sweep.exp.configs)
    records, _, _ = executor.execute()
    return comparable(records)


def test_first_run_of_the_first_subset(results: pd.DataFrame):
    rows = results[(results.index > 0) & (results.subset == 0) & (results.run == 1)].reset_index(drop=True)
    compare_results_pytest(dataframe_difference(rows, read_expected_results('param_sweep_run1_subset0')))


def test_its_first_timestep(results: pd.DataFrame):
    rows = results[
        (results.index > 0) & (results.subset == 0) & (results.run == 1) & (results.timestep == 1)
    ].reset_index(drop=True)
    compare_results_pytest(dataframe_difference(rows, read_expected_results('param_sweep_run1_subset0_timestep1')))
