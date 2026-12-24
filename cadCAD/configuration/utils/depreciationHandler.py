from copy import deepcopy


def sanitize_config(config):
    for key, value in config.kwargs.items():
        if key == 'state_dict':
            config.initial_state = value
        elif key == 'seed':
            config.seeds = value
        elif key == 'mechanisms':
            config.partial_state_update_blocks = value

    if config.initial_state == {}:
        raise Exception('The initial conditions of the system have not been set')


def sanitize_partial_state_updates(partial_state_updates):
    def rename_keys(d):
        d = d.copy()  # The blocks of the user are not modified
        if 'behaviors' in d:
            d['policies'] = d.pop('behaviors')

        if 'states' in d:
            d['variables'] = d.pop('states')
        return d

    if isinstance(partial_state_updates, dict):
        return {k: rename_keys(v) for k, v in partial_state_updates.items()}
    return [rename_keys(v) for v in partial_state_updates]
