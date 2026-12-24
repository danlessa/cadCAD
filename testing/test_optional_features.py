"""Smoke tests for the features that depend on optional packages."""
import pandas as pd  # type: ignore
import pytest

from cadCAD.configuration import Experiment
from cadCAD.configuration.utils import config_sim


def grow(params, _substep, _history, state):
    return {'growth': params['rate'] * state['population']}


def update_population(_params, _substep, _history, state, signal):
    return 'population', state['population'] + signal['growth']


STATE = {'population': 10.0}
PARAMS = {'rate': 0.1}
BLOCKS = [
    {'label': 'Growth', 'policies': {'grow': grow}, 'variables': {'population': update_population}},
    {'label': 'Growth again', 'policies': {'grow': grow}, 'variables': {'population': update_population}},
]


def test_diagram():
    pytest.importorskip('graphviz')
    from cadCAD.diagram import diagram_from_config

    exp = Experiment()
    exp.append_model(
        sim_configs=config_sim({'N': 1, 'T': range(1), 'M': PARAMS}),
        initial_state=STATE,
        partial_state_update_blocks=BLOCKS
    )
    source = diagram_from_config(exp.configs[0]).source
    for i in range(2):
        assert f'param_rate_{i} -> policy_grow_{i}' in source
        assert f'variable_population_{i} -> policy_grow_{i}' in source
        assert f'agg_{i} -> suf_population_{i}' in source


def test_diagram_of_a_block_without_state_update_functions():
    pytest.importorskip('graphviz')
    from cadCAD.diagram import diagram

    source = diagram(STATE, PARAMS, [{'policies': {'grow': grow}, 'variables': {}}]).source
    assert 'variable_population_0 -> policy_grow_0' in source


@pytest.mark.parametrize('relative', [True, False])
@pytest.mark.parametrize('use_label', [True, False])
def test_profiling_plots(relative, use_label):
    pytest.importorskip('plotly')
    from cadCAD.tools import profile_run
    from cadCAD.tools.profiling.visualizations import visualize_elapsed_time_per_ts, visualize_substep_impact

    df = profile_run(STATE, PARAMS, BLOCKS, 20, 2, use_label=use_label, supress_print=True)
    assert len(visualize_elapsed_time_per_ts(df, relative=relative).data) == 1

    figure = visualize_substep_impact(df, relative=relative)
    expected = {'Growth', 'Growth again'} if use_label else {1, 2}
    assert set(figure.data[0].x) == expected
    if relative:
        assert all(0 < share < 1 for share in figure.data[0].y)


def test_profiling_plots_tell_the_runs_of_a_sweep_apart():
    pytest.importorskip('plotly')
    from cadCAD.tools.profiling.visualizations import visualize_elapsed_time_per_ts, visualize_substep_impact

    # On each run, the block takes as many seconds as its parameter
    index = [(subset, run, t, substep) for subset in (0, 1) for run in (1, 2) for t in (1, 2) for substep in (1, 2, 3)]
    df = pd.DataFrame(index, columns=['subset', 'run', 'timestep', 'substep']).assign(simulation=0)
    df['run_time'] = 100 * df.run + (df.subset + 1) * (2 * df.timestep + (df.substep > 1))

    elapsed = visualize_elapsed_time_per_ts(df).data[0]
    assert sorted(zip(elapsed.x, elapsed.y)) == [(1, 1), (1, 1), (1, 2), (1, 2), (2, 3), (2, 3), (2, 6), (2, 6)]
    assert len(visualize_substep_impact(df, relative=False).data) == 1
