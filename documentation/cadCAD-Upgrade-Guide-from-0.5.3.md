Upgrade Guide from 0.5.3
==

Most models do not need any change, and give the same results. This page has the exceptions.

## Review earlier results

**Monte Carlo simulations with `numpy.random`.** On 0.5.3, the runs that were executed in parallel could all draw the same 
random numbers, as the processes start with a copy of the same generator on Linux. This affects `multi_proc`, and 
`local_proc` (the default) when there is more than one run. Execute them again if their conclusions depend on the variation 
between runs. To see whether a data frame of results is affected, compare the runs of a set of parameters:

```python
final = df[df.timestep == df.timestep.max()]
print(final.groupby(['simulation', 'subset'])['my_random_variable'].nunique()) # 1 means that all runs are the same
```

Models that use the `random` module or `numpy.random.default_rng()` inside of their functions should be checked too. The 
ones that create a generator outside of them, such as a global `rng = np.random.default_rng(42)`, still have this problem: 
each process has its own copy of it.

## What may need a change

| On the model | What happens now | What to do |
|--------------|------------------|------------|
| `np.random.seed(42)` before a parallel execution | The numbers are not the ones of 0.5.3. They are now the same every time, while 0.5.3 only repeated them on a new Python session | Prefer the `seeds` argument, which does not depend on the execution mode |
| `deepcopy_off` on a parallel mode | It was ignored, and now has an effect | Check the model with [`find_state_mutations`](Tools.md#running-a-model-faster) |
| A State Update Function that returns another variable than its key, or one that is not in the initial state | The same as before, with a warning | Fix the key or the name |
| A State Update Function that raises a `ValueError` or a `TypeError` | The original error, instead of one about its return value | Update any code that depends on the message |
| `sim_config['M']` without parameters | `{}` instead of `[{}]` | Update any code that reads it |

## Names that were removed

| Removed | Replacement |
|---------|-------------|
| `ExecutionMode.distributed`, `ExecutionContext(method=...)`, `Executor(sc=...)` | None. Execute parts of the sweep on each machine |
| Optional arguments of `Executor` and `ExecutionContext` by position | Use their names, such as `supress_print=True` |
| `Configuration(state_dict=..., seed=..., mechanisms=...)` | `initial_state`, `seeds` and `partial_state_update_blocks` |
| `subset_window` on the sessions and on `sim_config`, and the `exp_window` and `exp_creation_ts` attributes | None, as they had no information |
| `sys_configs`, `model_job_map`, `model_job_counts` and `model_id_queue` of `Experiment` | `configs` and `model_ids` |
| `configs_as_spec` | `configs_as_objs` |
| `sweep_states`, `sweep_partial_states`, `state_sweep_filter`, `partial_state_sweep_filter` | None, as they could not be executed. Use [`M`](System_Model_Parameter_Sweep.md) |

These were internal, and have no replacement: 
* `cadCAD.configuration`: `Processor`, `Identity`
* `cadCAD.configuration.utils`: `TensorFieldReport`, `apply_state_condition`, and the `depreciationHandler` and 
`policyAggregation` modules
* `cadCAD.engine`: `auto_mode_switcher`, `execution.local_simulations`, `utils.engine_exception`, and the `Executor`, 
`compose` and `policy_scope_tuner` of `simulation`
* `cadCAD.diagram.config_diagram`: `relate_params`, `relate_params_to_sufs`
* `cadCAD.types`: `SubsetWindow`, `ExecutorFunction`, `ExecutionParameter`
* `cadCAD.utils.jupyter`

## Names that are deprecated

The helper functions that cadCAD does not use still work, with a `DeprecationWarning`. The ones of `cadCAD.utils`, 
`cadCAD.engine.utils` and `cadCAD.configuration.utils` are on [this file](../cadCAD/_legacy.py), which can be copied to the 
model. The other ones are the `cadCAD.utils.sys_config` and `cadCAD.configuration.utils.userDefinedObject` modules.

To find them, execute the model with `python -W default::DeprecationWarning model.py`.

## What is new

Everything below is optional, and the default is the behaviour of 0.5.3:

* [`seeds`](README.md#random-numbers): the same random numbers on every execution mode
* [`raise_errors=False`](Simulation_Execution.md#errors): keep the runs that finished when other ones fail
* [`keep_substeps`, `keep_variables` and `output_dir`](Simulation_Execution.md#large-results): use less memory
* [`find_state_mutations`](Simulation_Execution.md#additional-objects): find out whether `deepcopy_off` is safe
