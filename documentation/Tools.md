Tools
==

`cadCAD.tools` has functions for running models with less code. They cover what most projects need, while the 
[Experiment](README.md#experiments) and [Executor](Simulation_Execution.md) classes give access to all options.

The examples on this page use the same model, of a population that grows and is harvested:

```python
from cadCAD.tools import generic_suf

def p_growth(params, substep, state_history, state):
    return {'growth': params['growth_rate'] * state['population']}

def p_harvest(params, substep, state_history, state):
    return {'harvested': params['harvest_rate'] * state['population']}

def s_population(params, substep, state_history, state, signals):
    return 'population', state['population'] + signals['growth']

def s_harvested_population(params, substep, state_history, state, signals):
    return 'population', state['population'] - signals['harvested']

initial_state = {'population': 100.0, 'harvested': 0.0}

params = {
    'growth_rate': [0.05, 0.10],
    'harvest_rate': [0.04]
}

blocks = [
    {
        'label': 'Growth',
        'policies': {'growth': p_growth},
        'variables': {'population': s_population}
    },
    {
        'label': 'Harvest',
        'policies': {'harvest': p_harvest},
        'variables': {'population': s_harvested_population, 'harvested': generic_suf('harvested')}
    }
]
```

`generic_suf(variable, signal)` creates a State Update Function that assigns a signal to a variable. The signal has the 
name of the variable when it is not given.

## Running a model

`easy_run` configures and executes a model, and returns a Pandas data frame:

```python
from cadCAD.tools import easy_run

N_timesteps = 50
N_samples = 3
df = easy_run(initial_state, params, blocks, N_timesteps, N_samples)
```

There is one row for each timestep of each run, starting with the initial state, and one column for each state variable. 
The columns `simulation`, `subset`, `run` and `timestep` identify the row, on which `subset` is the position in the 
[parameter sweep](System_Model_Parameter_Sweep.md). The parameters are also columns.

| Argument         | Default   | Description |
|------------------|-----------|-------------|
| `state_variables` |          | The initial state |
| `params`         |           | The parameters. As on `M`, a list has the values to sweep |
| `psubs`          |           | The [Partial State Update Blocks](README.md#partial-state-update-blocks) |
| `N_timesteps`    |           | Number of timesteps |
| `N_samples`      |           | Number of runs for each set of parameters |
| `use_label`      | `False`   | Add a `substep_label` column with the `label` of the block |
| `assign_params`  | `True`    | Add the parameters as columns. It can be the names of the ones to add, or `False` |
| `drop_substeps`  | `True`    | Keep only the last substep of each timestep |
| `exec_mode`      | `'local'` | `'local'`, `'single'` or `'multi'`. See the [execution modes](Simulation_Execution.md) |
| `deepcopy_off`   | `False`   | Do not copy the state on each substep, which is faster. See below when it is safe |
| `supress_print`  | `False`   | Do not print the progress |
| `seeds`          | `None`    | An integer, for having reproducible [random numbers](README.md#random-numbers) |
| `raise_errors`   | `True`    | Whether a run that fails stops the execution. Otherwise it is missing from the output |
| `keep_variables` | `None`    | The names of the state variables to have on the output. By default, all of them |

## Running a model faster

cadCAD copies the state on each substep, so that a function that modifies it in place does not change the previous one. 
Most of the time can go into this when the state is large. `find_state_mutations` tells whether any function needs it:

```python
from cadCAD.tools import find_state_mutations

if not find_state_mutations(initial_state, params, blocks, N_timesteps=10):
    df = easy_run(initial_state, params, blocks, N_timesteps, N_samples, deepcopy_off=True)
```

See [what it does not detect](Simulation_Execution.md#additional-objects).

## Sweeping combinations of parameters

The lists of a parameter sweep go together: the first set of parameters has the first value of each one, and so on. 
`sweep_cartesian_product` creates the lists that have all combinations instead:

```python
from cadCAD.tools.preparation import sweep_cartesian_product

all_params = sweep_cartesian_product({
    'growth_rate': [0.05, 0.10],
    'harvest_rate': [0.02, 0.04, 0.06]
})
# {'growth_rate': [0.05, 0.05, 0.05, 0.1, 0.1, 0.1], 'harvest_rate': [0.02, 0.04, 0.06, 0.02, 0.04, 0.06]}

df = easy_run(initial_state, all_params, blocks, N_timesteps, 1)
final_population = df[df.timestep == N_timesteps].pivot(index='growth_rate', columns='harvest_rate', values='population')
```

## Parameters on the results of an `Executor`

`add_parameter_labels` adds the parameters to a data frame that was not created with `easy_run`:

```python
import pandas as pd
from cadCAD.configuration import Experiment
from cadCAD.configuration.utils import config_sim
from cadCAD.engine import ExecutionContext, Executor
from cadCAD.tools import add_parameter_labels

exp = Experiment()
exp.append_model(
    sim_configs=config_sim({'N': N_samples, 'T': range(N_timesteps), 'M': params}),
    initial_state=initial_state,
    partial_state_update_blocks=blocks
)
records, tensor_field, sessions = Executor(ExecutionContext(), exp.configs).execute()
df = add_parameter_labels(exp.configs, pd.DataFrame(records))
```

## Measuring the time of each block

`profile_run` takes the same arguments as `easy_run`, and measures the time before and after each block, which is on the 
`run_time` column. `profile_substeps=False` measures only the complete timesteps. 

The plots need `plotly`, which `pip install cadCAD[profiling]` installs:

```python
from cadCAD.tools import profile_run
from cadCAD.tools.profiling.visualizations import visualize_elapsed_time_per_ts, visualize_substep_impact

profile_df = profile_run(initial_state, params, blocks, N_timesteps, N_samples, use_label=True)

# Share of the time of each timestep that is spent on each block. In seconds with `relative=False`
block_figure = visualize_substep_impact(profile_df)

# Seconds since the start of the run. Seconds that each timestep took with `relative=True`
timestep_figure = visualize_elapsed_time_per_ts(profile_df)
```

Use `.show()` on a figure to display it. The measurements are more precise with `exec_mode='single'`, as no other 
run is executed at the same time.

## Describing the types of a model

The initial state and the parameters can be written together with their types, and then turned into the dictionaries that 
cadCAD uses:

```python
from cadCAD.tools.preparation import ConfigurationWrapper, prepare_params, prepare_state
from cadCAD.tools.types import InitialValue, Param, ParamSweep

typed_state = {
    'population': InitialValue(100.0, float),
    'harvested': InitialValue(0.0, float)
}

typed_params = {
    'growth_rate': ParamSweep([0.05, 0.10], float),
    'harvest_rate': Param(0.04, float)
}

assert prepare_state(typed_state) == initial_state
assert prepare_params(typed_params) == params

df = ConfigurationWrapper(typed_state, typed_params, blocks, N_timesteps, N_samples).run()
```

The types are only documentation, as cadCAD does not verify them. `prepare_params(..., cartesian_sweep=True)` gives all 
combinations of the values of the sweeps. `run` passes any other arguments to `easy_run`.

There is another example on [this notebook](examples/cadCAD_tools_example.ipynb).
