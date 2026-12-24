"""Which part of the records of a run is returned, and where it is stored."""
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Iterable, Iterator, List, Optional, Union

import dill  # type: ignore

from cadCAD.types import State, StateHistory

# The columns that identify a record, which are always kept
INDEX = ('simulation', 'subset', 'run', 'substep', 'timestep')

Substeps = Union[None, str, Collection[int]]


@dataclass(frozen=True)
class Selection:
    """
    The records and the variables to keep.

    Arguments:
        substeps - 'last' for the final substep of each timestep, a collection
            of substep numbers, or None for all of them. The initial state,
            which is on substep 0, is always kept.
        variables - names of state variables, or None for all of them
    """
    substeps: Substeps = None
    variables: Optional[Collection[str]] = None

    def __post_init__(self) -> None:
        if isinstance(self.substeps, str) and self.substeps != 'last':
            raise ValueError(f"Invalid substeps {self.substeps!r}. They must be 'last', a list of numbers or None")
        if isinstance(self.variables, str):
            raise ValueError(f"The variables must be a list of names, and not the string {self.variables!r}")

    def check_variables(self, initial_states: Iterable[State]) -> None:
        """Raise an error if there are names that no model has, as they would silently be missing from the results."""
        known = {variable for state in initial_states for variable in state}
        unknown = [name for name in self.variables or () if name not in known and name not in INDEX]
        if unknown:
            raise ValueError(f"The variables {unknown} are not on the initial state")

    def apply(self, history: StateHistory) -> List[State]:
        initial, *timesteps = history
        if self.substeps is None:
            records = [record for timestep in history for record in timestep]
        elif self.substeps == 'last':
            records = initial + [timestep[-1] for timestep in timesteps]
        else:
            records = initial + [
                record for timestep in timesteps for record in timestep if record['substep'] in self.substeps]

        if self.variables is None:
            return records
        kept = {*self.variables, *INDEX}
        return [{name: value for name, value in record.items() if name in kept} for record in records]


class StoredRecords:
    """
    The records that `Executor(..., output_dir=...)` wrote to a directory, with
    one file per run. They are only read when iterating over them, and so the
    results don't need to fit in memory.

    The files use the `pickle` format. Only read the ones that you trust, as
    loading them can execute code.
    """
    def __init__(self, directory: Union[str, 'os.PathLike[str]']) -> None:
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FileNotFoundError(f"There is no directory {str(self.directory)!r}")

    @property
    def files(self) -> List[Path]:
        return sorted(self.directory.glob('*.pkl'))

    def runs(self) -> Iterator[List[State]]:
        """The records of one run at a time."""
        for file in self.files:
            yield pickle.loads(file.read_bytes())

    def __iter__(self) -> Iterator[State]:
        for records in self.runs():
            yield from records

    def __repr__(self) -> str:
        return f"StoredRecords({str(self.directory)!r})"


def prepare_directory(directory: Union[str, 'os.PathLike[str]']) -> Path:
    """Create the directory, making sure that the results are not mixed with other files."""
    path = Path(directory).absolute()
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"The directory {str(path)!r} is not empty")
    return path


def store(records: List[State], file: Path) -> None:
    """Write the records of a run. A file that exists is complete, even if the execution was interrupted."""
    partial = file.with_suffix('.partial')
    partial.write_bytes(serialize(records))
    os.replace(partial, file)


def serialize(value: Any) -> bytes:
    """`pickle.loads` restores it, regardless of which one of the libraries was needed."""
    try:
        return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # Slower, but it supports objects such as a lambda
        return dill.dumps(value)
