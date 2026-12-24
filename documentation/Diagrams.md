Diagrams
==

`cadCAD.diagram` draws the structure of a model: the blocks of a timestep, their Policy and State Update Functions, and 
the state variables and parameters that each function reads.

It uses [Graphviz](https://graphviz.org/download/). `pip install cadCAD[diagram]` installs the Python package, while the 
`dot` program that creates the images has to be installed on the system.

```python
from cadCAD.diagram import diagram

def p_growth(params, substep, state_history, state):
    return {'growth': params['growth_rate'] * state['population']}

def s_population(params, substep, state_history, state, signals):
    return 'population', state['population'] + signals['growth']

initial_state = {'population': 100.0}
params = {'growth_rate': 0.05}
blocks = [
    {
        'policies': {'growth': p_growth},
        'variables': {'population': s_population}
    }
]

graph = diagram(initial_state, params, blocks)
```

A notebook displays the `graph` when it is the last line of a cell. Elsewhere, `graph.render('model', format='png')` 
writes an image, and `graph.source` is its text on the DOT language, which does not need the `dot` program.

`diagram_from_config` takes a configuration of an experiment instead:

```python
from cadCAD.configuration import Experiment
from cadCAD.configuration.utils import config_sim
from cadCAD.diagram import diagram_from_config

exp = Experiment()
exp.append_model(
    sim_configs=config_sim({'N': 1, 'T': range(10), 'M': params}),
    initial_state=initial_state,
    partial_state_update_blocks=blocks
)
graph = diagram_from_config(exp.configs[0])
```

## What is on the diagram

The variables and parameters come from the source code of each function, and so:

* Only direct reads are found: `state['name']`, `state.get('name')`, and the same for the parameters, with whatever names 
the arguments of the function have. A read through another function, or with a name that is on a variable, is not. 
* The functions need to have their source code available. Objects such as `functools.partial` are not supported.

There is another example on [this notebook](examples/cadCAD_diagram.ipynb).
