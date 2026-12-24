"""The detection of the functions that are not safe to execute without copying the state."""
import random
from collections import OrderedDict, defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd  # type: ignore
import pytest

from cadCAD.configuration import Experiment
from cadCAD.configuration.utils import config_sim
from cadCAD.engine import ExecutionContext, ExecutionMode, Executor
from cadCAD.tools import easy_run, find_state_mutations


class Agent:
    """Like most classes, it does not define what makes two objects equal."""
    def __init__(self, balance=1.0):
        self.balance = balance
        self.friend = self

    @cached_property
    def doubled(self):
        return self.balance * 2


class SlotAgent:
    __slots__ = ('balance',)

    def __init__(self):
        self.balance = 1


class AgentWithId:
    """An equality that does not say anything about the contents."""
    def __init__(self):
        self.id, self.balance = 1, 1

    def __eq__(self, other):
        return self.id == other.id

    def __hash__(self):
        return self.id


@dataclass
class Pool:
    shares: dict = field(default_factory=lambda: {'a': 1})


def linked_list(length):
    head = None
    for _ in range(length):
        node = Agent()
        node.friend, head = head, node
    return head


def set_balance(agent):
    agent.balance = 5


def last_node(agent):
    while agent.friend is not None:
        agent = agent.friend
    return agent


# A value, a function that only reads it, and another one that modifies it
CASES = {
    'nested containers': (lambda: {'a': [{'b': (1, [2])}]}, lambda v: v['a'][0]['b'][1][0], lambda v: v['a'][0]['b'][1].append(3)),
    'dictionary value': (lambda: {'a': 1}, lambda v: v['a'], lambda v: v.update(a=2)),
    'same length': (lambda: [1, 2], sorted, lambda v: v.reverse()),
    'NaN': (lambda: [float('nan'), np.nan, np.float64('nan')], sum, lambda v: v.__setitem__(0, 1.0)),
    'array': (lambda: np.array([1.0, np.nan]), np.sum, lambda v: v.__setitem__(0, 2)),
    'array of objects': (lambda: np.array([[1], None], dtype=object), len, lambda v: v[0].append(2)),
    'masked array': (lambda: np.ma.array([1, 2], mask=[0, 1]), np.sum, lambda v: v.__setitem__(1, 2)),
    'data frame': (lambda: pd.DataFrame({'a': [1, None], 'b': ['x', 'y']}), lambda v: v.a.sum(), lambda v: v.__setitem__('c', 1)),
    'series': (lambda: pd.Series([1, None]), lambda v: v.sum(), lambda v: v.__setitem__(0, 3)),
    'object': (Agent, lambda v: v.balance, set_balance),
    'cached property': (Agent, lambda v: v.doubled, set_balance),
    'object with slots': (SlotAgent, lambda v: v.balance, set_balance),
    'object with an id': (AgentWithId, lambda v: v.balance, set_balance),
    'dataclass': (Pool, lambda v: v.shares['a'], lambda v: v.shares.update(b=1)),
    'long linked list': (lambda: linked_list(150), last_node, lambda v: set_balance(last_node(v))),
    'set': (lambda: {1, 'a', (2, 3)}, len, lambda v: v.add(4)),
    'set of objects': (lambda: {Agent(), Agent()}, len, lambda v: set_balance(next(iter(v)))),
    'replaced object in a set': (lambda: {Agent()}, len, lambda v: (v.pop(), v.add(Agent(2.0)))),
    'ordered dictionary': (lambda: OrderedDict(a=1, b=2), len, lambda v: v.move_to_end('a')),
    'default dictionary': (lambda: defaultdict(list), lambda v: v.get('a'), lambda v: v['a']),
    'deque': (lambda: deque([1, 2], maxlen=2), len, lambda v: v.append(3)),
    'random generator': (lambda: np.random.default_rng(1), lambda v: v.bit_generator, lambda v: v.random()),
    'standard library generator': (lambda: random.Random(1), lambda v: v.getstate(), lambda v: v.random()),
}


def suf_block(**variables):
    return {'policies': {}, 'variables': variables}


def executor(blocks, state, M=None, additional_objs=None, **model) -> Executor:
    exp = Experiment()
    exp.append_model(
        sim_configs=config_sim({'N': 1, 'T': range(2), 'M': M or {'k': [1]}}),
        initial_state=state,
        partial_state_update_blocks=blocks,
        **model
    )
    return Executor(ExecutionContext(ExecutionMode.single_mode, additional_objs=additional_objs), exp.configs,
                    supress_print=True)


def found(*args, **kwargs) -> list:
    return [(m.function.split('.')[-1], m.variable) for m in executor(*args, **kwargs).find_state_mutations()]


@pytest.mark.parametrize('case', CASES)
def test_reading_a_value_is_not_a_change(case):
    create, read, _ = CASES[case]

    def suf(_p, _ss, _h, state, _i):
        read(state['value'])
        return 'other', 1
    assert found([suf_block(other=suf)], {'value': create(), 'other': 0}) == []


@pytest.mark.parametrize('case', CASES)
def test_modifying_a_value_is_detected(case):
    create, _, modify = CASES[case]

    def suf(_p, _ss, _h, state, _i):
        modify(state['value'])
        return 'other', 1
    assert found([suf_block(other=suf)], {'value': create(), 'other': 0}) == [('suf', 'value')]


def append(_p, _ss, _h, state, _i):
    state['x'].append(1)
    return 'x', state['x']


def concatenate(_p, _ss, _h, state, _i):
    return 'x', state['x'] + [1]


def assign(_p, _ss, _h, state, _i):
    state['x'] = [*state['x'], 1]  # It only changes the dictionary, which is always copied
    return 'y', 0


@pytest.mark.parametrize('suf,is_safe', [(append, False), (concatenate, True), (assign, True)])
def test_it_tells_whether_deepcopy_off_changes_the_results(suf, is_safe):
    args = ({'x': [], 'y': 0}, {'k': [1]}, [suf_block(x=suf)] if suf is not assign else [suf_block(y=suf)], 3, 1)
    with_copies, without = (
        easy_run(*deepcopy(args), supress_print=True, deepcopy_off=off).x.tolist() for off in (False, True))
    assert with_copies == [[], [1], [1, 1], [1, 1, 1]]
    assert (without == with_copies) is is_safe
    assert (find_state_mutations(*args) == []) is is_safe


def test_the_first_time_of_each_function_is_reported():
    def late(params, _ss, _h, state, _i):
        if params['k'] == 2 and state['timestep'] == 1:
            state['x'].append(1)
        return 'y', 0
    execution = executor([suf_block(y=concatenate_nothing), suf_block(y=late)], {'x': [], 'y': 0}, M={'k': [1, 2]})
    mutation, = execution.find_state_mutations()
    assert mutation.function.endswith('late') and mutation.variable == 'x'
    assert (mutation.simulation, mutation.subset, mutation.run) == (0, 1, 2)
    assert (mutation.timestep, mutation.substep) == (1, 2)


def concatenate_nothing(_p, _ss, _h, state, _i):
    return 'y', len(state['x'])


def test_every_kind_of_function_is_watched():
    def policy(_p, _ss, _h, state):
        state['a'].append(1)
        return {'signal': state['b']}

    def other_policy(_p, _ss, _h, _s):
        return {'signal': [1]}

    def aggregate(x, y):
        x.extend(y)
        return x

    def uses_signal(_p, _ss, _h, _s, signals):
        signals['signal'].append(1)
        return 'y', 0

    def uses_history(_p, _ss, history, _s, _i):
        history[-1][-1]['c'].append(1)
        return 'z', 0

    def exogenous(_p, _ss, _h, state, _i):
        state['d'].append(1)
        return 'w', 0

    def process(_state, _params, value):
        value.append(1)
        return value

    def process_in_list(_params, value):
        value.append(1)
        return value

    state = {name: [] for name in 'abcdef'}
    blocks = [{'policies': {'p': policy, 'q': other_policy}, 'variables': {'y': uses_signal, 'z': uses_history}}]
    assert found(
        blocks, {**state, 'y': 0, 'z': 0, 'w': 0}, policy_ops=(aggregate,), raw_exogenous_states={'w': exogenous},
        env_processes={'e': process, 'f': [process_in_list]},
    ) == [('policy', 'a'), ('aggregate', 'b'), ('uses_signal', 'b'), ('uses_history', 'c'), ('exogenous', 'd'),
          ('process', 'e'), ('process_in_list', 'f')]


def test_it_has_no_side_effects_and_passes_the_additional_objects():
    def suf(_p, _ss, _h, state, _i, objs):
        state['x'].append(objs['item'])
        return 'x', [np.random.rand(), random.random()]
    state = {'x': []}
    np.random.seed(1), random.seed(1)
    before = np.random.get_state()[1].tolist(), random.getstate()
    assert found([suf_block(x=suf)], state, additional_objs={'item': 1}) == [('suf', 'x')]
    assert state == {'x': []}
    assert (np.random.get_state()[1].tolist(), random.getstate()) == before
