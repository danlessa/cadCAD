# Changelog:

## Unreleased

The [upgrade guide](documentation/cadCAD-Upgrade-Guide-from-0.5.3.md) has what a model may need to change.

### Changes in results

- Runs that are executed in parallel now draw distinct random numbers. The workers used to start with a copy of the same `numpy.random` state, and so on Linux all the runs of a Monte Carlo simulation could be identical. **Results that were obtained with `numpy.random` on `multi_proc` or `local_proc` modes should be reviewed.**
- Models without Partial State Update Blocks keep the value of all state variables. The last one used to be reset on each timestep.
- `sim_config['M']` is `{}` instead of `[{}]` when there are no parameters.
- `easy_run` does not collect the substeps that it drops. The values are the same, but a column can have a more specific type, such as integer instead of float, when only the dropped rows needed the other one.

### New features

- The `seeds` argument of `Experiment.append_model` (and of `easy_run`) accepts an integer, which makes the random numbers of each run reproducible and independent of the execution mode. Other values are only stored, as before.
- When a run raises an error, a note on it tells which run it was, on which timestep and substep, and with which parameters. Python versions before 3.11 print it instead.
- `Executor(..., raise_errors=False)` and `easy_run(..., raise_errors=False)` keep the results of the runs that finished when other ones fail. There is a warning about the ones that failed, which are on `Executor.failed_runs` with their parameters, error and traceback.
- `Executor` has options for reducing the results: `keep_substeps`, which can be `'last'` or a list of numbers, and `keep_variables`, which `easy_run` also has. Model functions still have access to the complete state and history.
- `Executor(..., output_dir=...)` writes each run to disk as soon as it finishes, and returns a `StoredRecords` that reads one run at a time. This follows the lazy evaluation that zcstarr proposed on [#352](https://github.com/cadCAD-org/cadCAD/pull/352).
- `cadCAD.tools.find_state_mutations` and `Executor.find_state_mutations` find the functions that modify the state in place, which are the ones that prevent using `deepcopy_off`.

### Bugs fixed

- `multi_proc` executes the runs and the parameter sweep of a model in parallel. Only distinct models were. It also starts at most one process per CPU, instead of one per configuration.
- The parallel modes do not wait forever when a model raises an exception that can't be unpickled, exits the program, or has a worker process killed by the operating system, such as for lack of memory. An exception that can't be unpickled is replaced by a `RuntimeError` with its name, message and traceback.
- `additional_objs`, including `deepcopy_off`, are not ignored on `multi_proc` mode.
- `additional_objs` are only passed to the functions that have an argument for them. `easy_run` failed when there was a single configuration, as well as any model with blocks that have no policies.
- `raw_exogenous_states` works, and is updated once per timestep on models with any number of blocks.
- Any callable can be a policy, a State Update Function or an environmental process, including `functools.partial` and objects with a `__call__` method.
- `config_sim` accepts constants next to parameter sweeps, and an empty `M`. They raised an error.
- `access_block` does not add the fields of earlier calls to the exclusion list.
- `generic_suf` works on Python versions before 3.14.
- Models on which no block has State Update Functions can be executed.
- Errors raised inside of a State Update Function are not replaced by one about its return value. When the return value of a function is invalid, then the error has its name, including when it is behind a trigger.
- There is a warning when a State Update Function updates a variable that is not in the initial state.
- There is a warning when a State Update Function is assigned to a variable on its block, but updates another one. The variable that it returns is still the one that is updated ([#259](https://github.com/cadCAD-org/cadCAD/issues/259)).
- `cadCAD.__version__` is defined ([#362](https://github.com/cadCAD-org/cadCAD/issues/362)).
- `easy_run` supports `exec_mode='multi'`, a list of names on `assign_params`, and `use_label` together with `drop_substeps`.
- `profile_run` does not modify the initial state, and executes the model when `profile_substeps=False`.
- `visualize_substep_impact` is not empty when `relative=True`, which is the default.
- `visualize_substep_impact` and `visualize_elapsed_time_per_ts` tell the runs of a parameter sweep apart. They failed, or mixed them up, when there were several runs for each set of parameters.
- `cadCAD.diagram` draws the blocks that only have policies.
- The example notebooks use the modules that are on this package, instead of the older `cadCAD_tools` and `cadCAD_diagram` ones.
- The execution does not modify the Partial State Update Blocks and the `sim_config` of the user.
- The package does not install the `testing` and `documentation` packages, and does not depend on `funcy`, `pathos`, `pytz` and `six`. The packages needed by `cadCAD.diagram` and by the profiling plots can be installed with `pip install cadCAD[diagram,profiling]`.

### Removed

- The `dist_proc` execution mode, and the `method` argument of `ExecutionContext` and `sc` argument of `Executor` that only it had.
- Attributes that were never read: `exp_window`, `subset_window`, `exp_creation_ts`, `labeled_jobs`, `sys_configs`, `model_id_queue`, `model_job_map` and `model_job_counts`. The results of `Executor.execute` do not have a `subset_window` on the sessions. `Configuration` still accepts the first three as arguments, for the models that create it directly, but does not use them.
- `cadCAD.configuration.Processor` and `Identity`, `TensorFieldReport`, `sweep_states` and `sweep_partial_states` (which could not be executed), `cadCAD.configuration.utils.policyAggregation`, `cadCAD.configuration.utils.depreciationHandler` and `cadCAD.utils.jupyter`. The [upgrade guide](documentation/cadCAD-Upgrade-Guide-from-0.5.3.md#names-that-were-removed) has the complete list.
- The `state_dict`, `seed` and `mechanisms` arguments of `Configuration`. The `behaviors` and `states` keys of the Partial State Update Blocks are still supported.

### Deprecated

- `cadCAD.utils.sys_config`, `cadCAD.configuration.utils.userDefinedObject` and the helper functions of `cadCAD.utils`, `cadCAD.engine.utils` and `cadCAD.configuration.utils` that cadCAD does not use. They still work, with a `DeprecationWarning`.

### Documentation and tests

- There are pages for [`cadCAD.tools`](documentation/Tools.md) and [`cadCAD.diagram`](documentation/Diagrams.md) ([#326](https://github.com/cadCAD-org/cadCAD/issues/326)), which have their examples executed by the tests.
- The expected results of the tests are JSON files instead of pickles ([#324](https://github.com/cadCAD-org/cadCAD/issues/324)). Two of the tests that use them compared one file with another, and now execute cadCAD.
- The test coverage is on the summary of each CI execution ([#346](https://github.com/cadCAD-org/cadCAD/issues/346)).
- The test that imports cadCAD on a notebook is skipped when Jupyter is not installed ([#353](https://github.com/cadCAD-org/cadCAD/issues/353)), and fails when the notebook does. It used to read a file from the repository.

## 0.5.3 - April 19, 2024

### Bugs fixed

- Solve issue on which nested initial states are being copied from one run to another ([#357](https://github.com/cadCAD-org/cadCAD/pull/357));
- Created add_parameter_labels ([#360](https://github.com/cadCAD-org/cadCAD/pull/360));
- Add supress_print attribute to the Executor class for silencing prints and tqdm ([#361](https://github.com/cadCAD-org/cadCAD/pull/361));

## 0.5.2 - April 11, 2024

### Bugs fixed

- fix: easy supports list/array/sequence type as parameter ([#348](https://github.com/cadCAD-org/cadCAD/pull/348));
- Update setup.py to include tqdm package ([#342](https://github.com/cadCAD-org/cadCAD/pull/342));
- Debug M dictionairy unpacking in utils ([#343](https://github.com/cadCAD-org/cadCAD/pull/343));
- Add test for counting the parameters argument inside policies and SUFs ([#345](https://github.com/cadCAD-org/cadCAD/pull/345));
- Fix sweep_cartesian_product such that it works nicely with easy_run ([#355](https://github.com/cadCAD-org/cadCAD/pull/355));
- Update easy_run.py ([#356](https://github.com/cadCAD-org/cadCAD/pull/356));

## 0.5.1 - December 21, 2023

### Bugs fixed

- Fixed a bug where the single_proc mode would result in a missing simulation key ([#332](https://github.com/cadCAD-org/cadCAD/issues/332));
- Fixed a bug where the single_proc mode would not return results ([#335](https://github.com/cadCAD-org/cadCAD/issues/335));
- Fixed a wrong parameter order when doing single runs ([#337](https://github.com/cadCAD-org/cadCAD/issues/337)).
- Added a Windows CI pipeline;

## 0.5.0 - December 20, 2023

### New User Features

- Added toggle for enabling users to deactivate deepcopying. This is done by passing an additional object on the `ExecutionContext`, eg. `ExecutionContext(mode, additional_objs={'deepcopy_off': True})`

### New Submodules

- A collection of type annotations for encapsuling `cadCAD` projects is now implemented through the `cadCAD.types` submodules
- Added `cadCAD.tools` as a submodule, which is originated from the `cadCAD_tools` Python package. This submodule contains several helper functions for making the simulation experience more straightforward as well as a collection of performance profiling tools.
- Added `cadCAD.diagram` as a submodule, which is originated from the `cadCAD_diagram` Python package. This submodule contains functions for programatically generating block diagrams from existing models.
- More informative error messages when policies and SUFs are wrongly implemented. (Issues #288 and #258)

### Backend Improvements

- Merged repo with the `cadCAD_legacy_devel`, which includes performance improvements. In particular, simulations will start up faster due to code optimizations.
- `cadCAD` now uses `pytest` as the testing framework. This was made possible by isolating the existing tests and wrapping them into functions.

### Fixes

- cadCAD is now Python 3.10+ compatible (Issue #306 and #301)
- Proper support for `ExecutionMode.single_mode` (Issue #253 and #254)

## September 28, 2021
### New Features:
* **ver. ≥ `0.4.28`:**
    * #### [Experiments](documentation#experiments)
        * #### System Model Configuration
          * Configurations (`cadCAD.utils.Configuration`'s) are now accessed via the `configs` member of `cadCAD.configuration.Experiment`.
            [Example:](documentation#experiments) `cadCAD.configuration.Experiment().configs`
          * `cadCAD.configs` has been re-included for backwards compatibility and has been assigned `cadCAD.experiment.configs`
        * #### Experiments
          * `cadCAD.configuration.Experiment()` is unique representation of an experiment of one or more configured System
          Models.
            * The `cadCAD` module now contains a default Experiment object `cadCAD.experiment` as an instantiation of
                `cadCAD.configuration.Experiment()`
          * An `Experiment`'s `append_model` method stores multiple system model `Configuration`'s for simulation
          execution within `cadCAD.configuration.Experiment().configs`.
          `cadCAD.configuration.Experiment().model_ids` contains system model labels and/or indexes for
          `cadCAD.configuration.Experiment().configs`
              * The `Experiment`'s `append_model` method is defined with `model_id` parameter that accepts a system model
              label.
                * If duplicate `model_id`'s are specified, an index is appended to the label after the `@` symbol.
                (Example: `cadCAD.configuration.Experiment().model_ids = ['sys_model', 'sys_model@1', 'sys_model@2', ...]`)
                * If `model_id`'s are not specified or duplicate, the label is auto-generated as a string indicating the
                system model index within `cadCAD.configuration.Experiment().configs`.
                (Example of unspecified system models at indexes 1, 3, and 4:
                `cadCAD.configuration.Experiment().model_ids = ['sys_model', '1', 'sys_model@2', '3', '4', ...]`)
    * #### [Upgrade Guide:](https://github.com/cadCAD-org/cadCAD/blob/master/documentation/cadCAD-v0.4.28-Model-Upgrade-Guide.md) specific to feature changes / additions


## August 25, 2021
### New Features:
* **ver. ≥ `0.4.27`:**
    * #### [Experiments](documentation#experiments)
        * #### System Model Configurations
          * Configurations (`cadCAD.utils.Configuration`'s) as are no longer a part of the `cadCAD` module
            (as `cadCAD.configs`) and are now accessed via the `configs` member of `cadCAD.configuration.Experiment`.
            [Example:](documentation#experiments) `cadCAD.configuration.Experiment().configs`
        * #### Experiments
          * `cadCAD.configuration.Experiment` is unique representation of an experiment of one or more configured System
          Models. An `Experiment`'s `append_model` method stores multiple system model `Configuration`'s for simulation
          execution.
              * The `Experiment`'s `append_model` method requires a `model_id` parameter that is auto-created as `'sys_model_#'`.
              * **Requirements:**
                * Users must use different `model_id`'s when appending multiple System Model Configurations.
                * Users can no longer use the `config_list` method of `cadCAD.configuration.Experiment`
              * **Backwards Compatibility:** The `append_model` method of `cadCAD.configuration.Experiment` can also be used as
                the `append_configs` method.
    * Removed [Nix](https://nixos.org/)
    * #### [Upgrade Guide:](https://github.com/cadCAD-org/cadCAD/blob/master/documentation/cadCAD-v0.4.27-Model-Upgrade-Guide.md) specific to feature changes / additions
* **Fixes:**
    * [#248](https://github.com/cadCAD-org/cadCAD/issues/248)
        * The previous release was returning partial results. An A/B test for this has been included and will be for
          future releases
    * [#242](https://github.com/cadCAD-org/cadCAD/issues/242)
        * Parallelized simulations enabled with the re-inclusion of `ProcessPool`.
    * [#257](https://github.com/cadCAD-org/cadCAD/issues/257)
        * ValueError for runs accepted by the `cadCAD.configuration.Experiment().append_model` via the `sim_configs` no
          longer gives mis-leading error message if catching a non-related ValueError
    * [#252](https://github.com/cadCAD-org/cadCAD/issues/252)
        * Jupyter lab and Jupyter notebook recognises cadCAD module


## September 22, 2020
#### [Multi - System Model Execution](https://github.com/cadCAD-org/cadCAD/blob/master/documentation/Simulation_Execution.md#multiple-simulation-execution)
* **ver. ≥ `0.4.23`:**
    * **Hot-Fix:** [#203](https://github.com/cadCAD-org/cadCAD/pull/203) (**No Breaking Changes**)
        * Multi - System Model simulation results will no longer return truncated results (exclude the results of the last
        `cadCAD.configuration.Configuration` appended to `cadCAD.configs`).
        * Issue: [#195](https://github.com/cadCAD-org/cadCAD/issues/195)
    * Parameter Sweep value `M` (Params) requires up to a maximum of 2 distinct lengths


## August 5, 2020
#### [Experiments](documentation#experiments)
* `cadCAD.configuration.Experiment` (Alpha) is in development and needed to be released to support the implementation of
web applications and proprietary feature extensions. It is intended to represent a unique identifier of an experiment of
one or more configured System Models. For this reason, `append_configs` is a method of
`cadCAD.configuration.Experiment`. As of now it does not support multi - system model simulation because configurations
are still appended globally despite `append_config` being a method of Experiment.

##### Examples:
* **ver. ≥ `0.4.22`:**
    ```python
    from cadCAD.configuration import Experiment
    exp = Experiment()
    exp.append_configs(...)
    ```
* **ver. `0.3.1`:** *Deprecated*
    ```python
    from cadCAD.configuration import append_configs
    append_configs(...)
    ```


## June 22, 2020
* Bug Fix: Multiprocessing error for Windows


## June 19, 2020

## New Features:
#### [Local Execution Mode (Default)](documentation/Simulation_Execution.md#simulation-execution-modes)
* Local Execution Mode (Default): Implicit parallelization of Monte-Carlo / Stochastic simulations (Automatically
selects Multi-Threaded Mode if simulations are configured for more than a single run)
    * **Backwards Compatibility:** `cadCAD.engine.ExecutionMode` accepts legacy execution modes from ver. `0.3.1`

##### Examples:
* **ver. ≥ `0.4.22`:**
    ```python
    from cadCAD.engine import ExecutionMode, ExecutionContext
    exec_mode = ExecutionMode()
    local_ctx = ExecutionContext(context=exec_mode.local_mode)
    ```
* **ver. `0.3.1`:**

    Multi-Threaded:
    ```python
    from cadCAD.engine import ExecutionMode, ExecutionContext

    exec_mode = ExecutionMode()
    single_ctx = ExecutionContext(context=exec_mode.multi_proc)
    ```

    Single-Thread:
    ```python
    from cadCAD.engine import ExecutionMode, ExecutionContext

    exec_mode = ExecutionMode()
    multi_ctx = ExecutionContext(context=exec_mode.single_proc)
    ```


#### cadCAD Post-Processing Enhancements / Modifications
* 	[**Single Result Dataset**](documentation/Simulation_Execution.md#4-execute-simulation--produce-system-event-dataset)
as a 2 dimensional `list`
    * Returns a single dataset instead of multiple datasets per Monte Carlo simulation as in `0.3.1`:
        * New System Metrics as dataset attributes:
            * **Simulation** (Alpha) is a unique identifier being developed to represent Experiments as stated above and
            will be renamed accordingly
                * **Subset** is a unique identifier of Monte-Carlo simulations produced by parameter sweeps
    * Note: Returning a single dataset was originally specified during the project’s inception instead of multiple per
    simulation

##### Examples:
* **ver. ≥ `0.4.22`:**
    ```python
    import pandas as pd
    from tabulate import tabulate
    from cadCAD.engine import ExecutionMode, ExecutionContext, Executor
    import system_model_A, system_model_B
    from cadCAD import configs

    exec_mode = ExecutionMode()
    local_ctx = ExecutionContext(context=exec_mode.local_mode)
    simulation = Executor(exec_context=local_ctx, configs=configs)
    raw_result, sys_model, _ = simulation.execute()

    result = pd.DataFrame(raw_result)
    print(tabulate(result, headers='keys', tablefmt='psql'))
    ```
    Results:
    ```
    +----+------------+-----------+----+---------------------+------------+--------+-----+---------+----------+
    |    | s1         | s2        | s3 | timestamp           | simulation | subset | run | substep | timestep |
    |----+------------+-----------+----+---------------------+------------+--------+-----+---------+----------|
    |  0 | 0.0        | 0.0       |  1 | 2018-10-01 15:16:24 |          0 |      0 |   1 |       0 |        0 |
    |  1 | 1.0        | 4         |  5 | 2018-10-01 15:16:25 |          0 |      0 |   1 |       1 |        1 |
    |  2 | 2.0        | 6         |  5 | 2018-10-01 15:16:25 |          0 |      0 |   1 |       2 |        1 |
    |  3 | 3.0        | [ 30 300] |  5 | 2018-10-01 15:16:25 |          0 |      0 |   1 |       3 |        1 |
    |  4 | 0          | 0         |  1 | 2018-10-01 15:16:24 |          1 |      0 |   1 |       0 |        0 |
    |  5 | 1          | 0         |  5 | 2018-10-01 15:16:25 |          1 |      0 |   1 |       1 |        1 |
    |  6 | a          | 0         |  5 | 2018-10-01 15:16:25 |          1 |      0 |   1 |       2 |        1 |
    |  7 | ['c', 'd'] | [ 30 300] |  5 | 2018-10-01 15:16:25 |          1 |      0 |   1 |       3 |        1 |
    +----+------------+-----------+----+---------------------+------------+--------+-----+---------+----------+
    ```
* **ver. `0.3.1`:**
    ```python
    import pandas as pd
    from tabulate import tabulate
    from cadCAD.engine import ExecutionMode, ExecutionContext, Executor
    import system_model_A, system_model_B
    from cadCAD import configs

    exec_mode = ExecutionMode()

    multi_ctx = ExecutionContext(context=exec_mode.multi_proc)
    simulation = Executor(exec_context=multi_ctx, configs=configs)

    i = 0
    config_names = ['sys_model_A', 'sys_model_B']
    for raw_result, _ in simulation.execute():
        result = pd.DataFrame(raw_result)
        print()
        print(f"{config_names[i]} Result: System Events DataFrame:")
        print(tabulate(result, headers='keys', tablefmt='psql'))
        print()
        i += 1
    ```
    Results:
    ```
    +----+------------+-----------+----+---------------------+-----+---------+----------+
    |    | s1         | s2        | s3 | timestamp           | run | substep | timestep |
    |----+------------+-----------+----+---------------------+-----+---------+----------|
    |  0 | 0.0        | 0.0       |  1 | 2018-10-01 15:16:24 |   1 |       0 |        0 |
    |  1 | 1.0        | 4         |  5 | 2018-10-01 15:16:25 |   1 |       1 |        1 |
    |  2 | 2.0        | 6         |  5 | 2018-10-01 15:16:25 |   1 |       2 |        1 |
    |  3 | 3.0        | [ 30 300] |  5 | 2018-10-01 15:16:25 |   1 |       3 |        1 |
    |  4 | 0          | 0         |  1 | 2018-10-01 15:16:24 |   1 |       0 |        0 |
    |  5 | 1          | 0         |  5 | 2018-10-01 15:16:25 |   1 |       1 |        1 |
    |  6 | a          | 0         |  5 | 2018-10-01 15:16:25 |   1 |       2 |        1 |
    |  7 | ['c', 'd'] | [ 30 300] |  5 | 2018-10-01 15:16:25 |   1 |       3 |        1 |
    +----+------------+-----------+----+---------------------+-----+---------+----------+
    ```

* **Flattened Configuration list:** The `cadCAD.configs` (System Model Configuration) `list` has been **temporarily**
flattened to contain single run `cadCAD.configuration.Configuration` objects to both fault-tolerant simulation and
elastic workloads. This functionality will be restored in a subsequent release by a class that returns
`cadCAD.configs`'s original representation in ver. `0.3.1`.
    * The conversion utilities have been provided to restore its original representation of configurations with
    runs >= 1
        * [System Configuration Conversions](documentation/System_Configuration.md)
            * Configuration as list of Configuration Objects (as in ver. `0.3.1`)
            * New: System Configuration as a Pandas DataFrame
            * New: System Configuration as list of Dictionaries

##### Examples:
* Notes:
    * `configs` is temporarily returned in a flattened format and reformatted into its intended format
    * `Configuration` objects at `0x10790e470` and `0x1143dd630` are reconstituted into objects at `0x10790e7b8`
    and `0x116268908` respectively.
* **ver. ≥ `0.4.22`:**
    ```python
    from pprint import pprint
    from documentation.examples import sys_model_A, sys_model_B
    from cadCAD.configuration.utils import configs_as_objs, configs_as_dataframe, configs_as_dicts
    from cadCAD import configs

    flattened_configs = configs

    print('Flattened Format: Temporary')
    pprint(flattened_configs)
    print()

    print('Intended Format:')
    intended_configs = configs_as_objs(flattened_configs)
    pprint(intended_configs)
    print()
    ```

    Result:
    ```bash
    Flattened Format: Temporary
    [<cadCAD.configuration.Configuration object at 0x10790e470>,
     <cadCAD.configuration.Configuration object at 0x10790e7b8>,
     <cadCAD.configuration.Configuration object at 0x1143dd630>,
     <cadCAD.configuration.Configuration object at 0x116268908>]

    Intended Format:
    [<cadCAD.configuration.Configuration object at 0x10790e7b8>,
     <cadCAD.configuration.Configuration object at 0x116268908>]
    ```


#### Expandable state and policy update parameter space:
* Enables the development of feature enhancements that involve the use of additional parameters without requiring users
to modify their update parameters spaces when upgrading to newer versions. For this reason state / policy update
examples in documentation include an additional `**kwargs` parameter.
    * [State Updates](documentation/README.md#state-update-functions)
    * [Policy Updates](documentation/README.md#state-update-functions)

##### Examples:
* **ver. ≥ `0.4.22`:**
    ```python
    def state_update(_params, substep, sH, s, _input, **kwargs):
        ...
        return 'state_variable_name', new_value

    def policy(_params, substep, sH, s, **kwargs):
        ...
        return {'signal_1': value_1, ..., 'signal_N': value_N}
    ```
* **ver. `0.3.1`:**

    ```python
    def state_update(_params, substep, sH, s, _input):
        ...
        return 'state_variable_name', new_value

    def policy(_params, substep, sH, s):
        ...
        return {'signal_1': value_1, ..., 'signal_N': value_N}
    ```


## May 29, 2020
* Packaging: Add [Nix](https://nixos.org/) derivation and shell for local development and distribution of cadCAD package
using Nix. Nix is a powerful package manager for Linux and other Unix systems that makes package management reliable and
reproducible, allowing you to share your development and build environments across different machines.
