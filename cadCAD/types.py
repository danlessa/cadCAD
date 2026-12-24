from typing import Any, TypedDict, Callable, Union, Dict, List, Tuple, Iterable

State = Dict[str, Any]
Parameters = Dict[str, Any]
SweepableParameters = Dict[str, List[Any]]
Substep = int
StateHistory = List[List[State]]
PolicyOutput = Dict[str, Any]
StateVariable = Any
StateUpdateTuple = Tuple[str, StateVariable]

# Both kinds of functions may have an extra argument, for the `additional_objs` of the `ExecutionContext`
PolicyFunction = Callable[..., PolicyOutput]  # (Parameters, Substep, StateHistory, State)
StateUpdateFunction = Callable[..., StateUpdateTuple]  # (Parameters, Substep, StateHistory, State, PolicyOutput)


class StateUpdateBlock(TypedDict):
    policies: Dict[str, PolicyFunction]
    variables: Dict[str, StateUpdateFunction]


StateUpdateBlocks = List[StateUpdateBlock]


class ConfigurationDict(TypedDict):
    T: Iterable # Generator for the timestep variable
    N: int # Number of MC Runs
    M: Union[Parameters, SweepableParameters] # Parameters / List of Parameter to Sweep


TargetValue = Any
EnvProcess = Callable[[State, Parameters, TargetValue], TargetValue]
EnvProcesses = Dict[str, Union[EnvProcess, List[Callable[[Parameters, TargetValue], TargetValue]], TargetValue]]
TimeSeq = Iterable
SimulationID = int
Run = int
SubsetID = int
N_Runs = int


class SessionDict(TypedDict):
    user_id: str
    experiment_id: int
    session_id: str
    simulation_id: int
    run_id: int
    subset_id: int
