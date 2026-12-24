# Simulation Execution
System Simulations are executed with the execution engine executor (`cadCAD.engine.Executor`) given System Model 
Configurations. There are multiple simulation Execution Modes and Execution Contexts.

## Steps
### 1. *Choose Execution Mode*
#### Simulation Execution Modes:
Each run of each set of parameters of a System Model is a separate Configuration, and they can be executed in parallel.
#### Class: `cadCAD.engine.ExecutionMode`
#### Attributes:
* **Local Mode (Default):** Selects the Single Threaded Mode when there is a single Configuration, and the Multi-Process 
Mode otherwise (Example: 
`cadCAD.engine.ExecutionMode().local_mode`).
* **Single Threaded Mode:** Executes all Configurations one after the other, in the current process (Example: 
`cadCAD.engine.ExecutionMode().single_mode`).
* **Multi-Process Mode:** Executes the Configurations in parallel, with at most one process per available CPU. It needs at 
least two Configurations (Example: `cadCAD.engine.ExecutionMode().multi_mode`).

### 2. *Create Execution Context using Execution Mode*
```python
from cadCAD.engine import ExecutionMode, ExecutionContext
exec_mode = ExecutionMode()
local_mode_ctx = ExecutionContext(context=exec_mode.local_mode)
```

#### Additional Objects
`ExecutionContext` has an optional `additional_objs` argument. It is passed to the policies that have a 5th argument, and 
to the State Update Functions that have a 6th one. The other functions are called as usual.

If it is a dictionary, then its `deepcopy_off` key is an option of the engine. By default, the state is deep copied on 
each substep, so that functions can modify it safely. This dominates the execution time of models with large states. 
If no function modifies the state that it receives, then it can be turned off:

```python
ExecutionContext(context=exec_mode.local_mode, additional_objs={'deepcopy_off': True})
```

A function such as the first one below modifies the state in place. Without the deep copies, it would also change the 
records of the previous substeps:

```python
def pay(params, substep, state_history, state, policy_input):
    agents = state['agents']
    agents[0]['balance'] += 1 # Modifies the agents of the previous substep
    return 'agents', agents

def pay_on_a_copy(params, substep, state_history, state, policy_input):
    agents = {**state['agents'], 0: {**state['agents'][0], 'balance': state['agents'][0]['balance'] + 1}}
    return 'agents', agents
```

`find_state_mutations` executes a model and lists the functions that do so, with the variables that they modify and when 
they first did it:

```python
from cadCAD.tools import find_state_mutations

find_state_mutations(initial_state, params, partial_state_update_blocks, N_timesteps=10)
# [StateMutation(function='pay', variable='agents', simulation=0, subset=0, run=1, timestep=1, substep=1)]
```

`Executor.find_state_mutations` does the same for the configurations of an experiment. An empty list means that no 
function modified the state on that execution. Conditions that only happen later on, or with other parameters, are not 
covered, and neither are changes that a function makes to older records of `state_history`. It is slower than an usual 
execution, so use few timesteps.

### 3. *Create Simulation Executor*
```python
from cadCAD.engine import Executor
from ... import exp # import of an instantiated of an `cadCAD.configuration.Experiment` object 
simulation = Executor(exec_context=local_mode_ctx, configs=exp.configs)
```

#### Errors
By default, an error on a run stops the execution. The error has a note with the run, the timestep, the substep and the 
parameters on which it happened. To keep the results of the runs that finish, use `raise_errors=False`:

```python
simulation = Executor(exec_context=local_mode_ctx, configs=exp.configs, raise_errors=False)
raw_system_events, tensor_field, sessions = simulation.execute()

for failed in simulation.failed_runs:
    print(failed.subset, failed.run, failed.params, repr(failed.error))
    print(failed.traceback)
```

`raw_system_events` only has the runs that finished, while `tensor_field` and `sessions` always have one item per 
Configuration.

On the parallel modes there are two exceptions. An error that can't be sent between processes becomes a `RuntimeError` 
with its name and message. And if the operating system kills a worker process, usually for lack of memory, then the 
execution always stops, even with `raise_errors=False`. The `output_dir` option below keeps the runs that had finished.

#### Large results
By default, the results have every state variable on every substep. There are options for keeping only a part of them:

```python
simulation = Executor(
    exec_context=local_mode_ctx,
    configs=exp.configs,
    keep_substeps='last',       # Or a list of substep numbers
    keep_variables=['s1', 's2'],
)
```

The initial state and the `simulation`, `subset`, `run`, `substep` and `timestep` columns are always kept. The policies 
and State Update Functions still have access to all variables and to the complete history. This means that the process 
that executes a run needs memory for all of its records until it finishes.

For results that do not fit in memory, `output_dir` writes each run to a file as soon as it finishes. It must be a new or 
empty directory. The runs that finished are kept there even if a later one fails:

```python
import pandas as pd
from cadCAD.engine.results import StoredRecords

simulation = Executor(exec_context=local_mode_ctx, configs=exp.configs, output_dir='results')
records, tensor_field, sessions = simulation.execute()

for run in records.runs(): # Reads one run at a time
    df = pd.DataFrame(run)

records = StoredRecords('results') # Later on, or after an error
df = pd.DataFrame(records) # Everything
```

The files use the `pickle` format, as the state can have any Python object. Only load files that you trust.

### 4. *Execute Simulation & Produce System Event Dataset*
A Simulation execution produces a System Event Dataset and the Tensor Field applied to initial states used to create it.

```python
import pandas as pd
raw_system_events, tensor_field, sessions = simulation.execute()

# Simulation Result Types:
# raw_system_events: List[dict] 
# tensor_field: List[pd.DataFrame], one per Configuration

# Result System Events DataFrame
simulation_result = pd.DataFrame(raw_system_events)
```

#### Example Tensor Field
```
+----+-----+--------------------------------+--------------------------------+
|    |   m | b1                             | s1                             |
|----+-----+--------------------------------+--------------------------------|
|  0 |   1 | <function p1m1 at 0x10c458ea0> | <function s1m1 at 0x10c464510> |
|  1 |   2 | <function p1m2 at 0x10c464048> | <function s1m2 at 0x10c464620> |
|  2 |   3 | <function p1m3 at 0x10c464400> | <function s1m3 at 0x10c464730> |
+----+-----+--------------------------------+--------------------------------+
```

#### Example Result: System Events DataFrame
```
+----+------+-----------+------------+--------+-----+---------+----------+
|    |   s1 | s2        | simulation | subset | run | substep | timestep |
|----+------+-----------|------------+--------+-----+---------+----------|
|  0 |    0 | 0.0       |          0 |      0 |   1 |       0 |        0 |
|  1 |    1 | 4         |          0 |      0 |   1 |       1 |        1 |
|  2 |    2 | 6         |          0 |      0 |   1 |       2 |        1 |
|  3 |    3 | [ 30 300] |          0 |      0 |   1 |       3 |        1 |
|  4 |    0 | 0.0       |          1 |      0 |   1 |       0 |        0 |
|  5 |    1 | 4         |          1 |      0 |   1 |       1 |        1 |
|  6 |    2 | 6         |          1 |      0 |   1 |       2 |        1 |
|  7 |    3 | [ 30 300] |          1 |      0 |   1 |       3 |        1 |
+----+------+-----------+------------+--------+-----+---------+----------+
```

## Execution Examples:
### Single Simulation Execution (Single Threaded Execution)
Example System Model Configurations: 
* [System Model A](examples/sys_model_A.py)
* [System Model B](examples/sys_model_B.py)

Example Simulation Executions:
* [System Model A](examples/sys_model_A_exec.py)
* [System Model B](examples/sys_model_B_exec.py)

```python
import pandas as pd
from tabulate import tabulate
from cadCAD.engine import ExecutionMode, ExecutionContext, Executor
from documentation.examples import sys_model_A
from documentation.examples.sys_model_A import exp

exec_mode = ExecutionMode()

# Single Process Execution using a Single System Model Configuration:
# sys_model_A
local_mode_ctx = ExecutionContext(context=exec_mode.local_mode)
sys_model_A_simulation = Executor(exec_context=local_mode_ctx, configs=exp.configs)

sys_model_A_raw_result, sys_model_A_tensor_field, sessions = sys_model_A_simulation.execute()
sys_model_A_result = pd.DataFrame(sys_model_A_raw_result)
print()
print("Tensor Field: sys_model_A")
print(tabulate(sys_model_A_tensor_field, headers='keys', tablefmt='psql'))
print("Result: System Events DataFrame")
print(tabulate(sys_model_A_result, headers='keys', tablefmt='psql'))
print()
```

#### Multiple Simulation Execution
##### Multi-Process / Threaded Execution
Example System Model Configurations: 
* [System Model A](examples/sys_model_A.py)
* [System Model B](examples/sys_model_B.py)

Example Simulation Executions:
* [System Model AB](examples/sys_model_AB_exec.py)

```python
import pandas as pd
from tabulate import tabulate

from cadCAD.engine import ExecutionMode, ExecutionContext, Executor
from documentation.examples import sys_model_A, sys_model_B, system_model_AB_exp

exec_mode = ExecutionMode()

# # Multiple Processes Execution using Multiple System Model Configurations:
# # sys_model_A & sys_model_B
local_mode_ctx = ExecutionContext(context=exec_mode.local_mode)
sys_model_AB_simulation = Executor(exec_context=local_mode_ctx, configs=system_model_AB_exp.configs)

sys_model_AB_raw_result, sys_model_AB_tensor_field, sessions = sys_model_AB_simulation.execute()
sys_model_AB_result = pd.DataFrame(sys_model_AB_raw_result)
print()
print("Tensor Field:")
print(tabulate(sys_model_AB_tensor_field, headers='keys', tablefmt='psql'))
print("Result: System Events DataFrame:")
print(tabulate(sys_model_AB_result, headers='keys', tablefmt='psql'))
print()
```

##### System Model Parameter Sweep [Info](System_Model_Parameter_Sweep.md) 
Example: [Param Sweep](examples/param_sweep.py)

```python
import pandas as pd
from tabulate import tabulate

from cadCAD.engine import ExecutionMode, ExecutionContext, Executor
from documentation.examples import param_sweep
from documentation.examples.param_sweep import exp

exec_mode = ExecutionMode()
local_mode_ctx = ExecutionContext(context=exec_mode.local_mode)
run = Executor(exec_context=local_mode_ctx, configs=exp.configs)

raw_result, tensor_field, sessions = run.execute()
result = pd.DataFrame(raw_result)
print()
print("Tensor Field:")
print(tabulate(tensor_field, headers='keys', tablefmt='psql'))
print("Output:")
print(tabulate(result, headers='keys', tablefmt='psql'))
print()
```
