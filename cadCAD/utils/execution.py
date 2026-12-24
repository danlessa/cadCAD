from cadCAD import logo, version
from cadCAD.configuration.utils import configs_as_objs


def print_exec_info(exec_context: str, configs: list) -> None:
    """Print the dimensions of the simulations that `configs` are the individual runs of."""
    print(logo)
    print(f'cadCAD Version: {version}')
    print(f'Execution Mode: {exec_context}')

    timesteps = params = runs = 0
    state_variables: set = set()
    simulations = configs_as_objs(configs)
    descriptions = []
    for i, simulation in enumerate(simulations):
        n_t, n_m, n_n = (len(simulation.sim_config['T']), len(simulation.sim_config['M']), simulation.sim_config['N'])
        timesteps += n_t
        params += n_m
        runs += n_n
        state_variables.update(simulation.initial_state)
        descriptions.append(
            f'     Simulation {i}: (Timesteps, Params, Runs, Sub-States) = '
            f'({n_t}, {n_m}, {n_n}, {len(simulation.initial_state)})')

    print("Simulation Dimensions:")
    print(
        'Entire Simulation: (Models, Unique Timesteps, Params, Total Runs, Sub-States) = '
        f'({len(simulations)}, {timesteps}, {params}, {runs}, {len(state_variables)})'
    )
    for description in descriptions:
        print(description)
