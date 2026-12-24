import json
from pathlib import Path

import pandas as pd  # type: ignore

TESTS_PATH = Path(__file__).parent / 'tests'
EXPECTED_RESULTS_PATH = TESTS_PATH / 'expected_results'


def read_expected_results(name: str) -> pd.DataFrame:
    """Read a JSON file with a list of records, on which the functions are represented by their name."""
    return pd.DataFrame(json.loads((EXPECTED_RESULTS_PATH / f'{name}.json').read_text()))


def comparable(records: list) -> pd.DataFrame:
    """Results of cadCAD in the same format as the expected ones."""
    return pd.DataFrame(json.loads(json.dumps(records, default=lambda function: f'<function {function.__name__}>')))


#
# def record_generator(row, cols):
#     return {col: row[col] for col in cols}

def gen_metric_row(row, cols):
    return ((row['run'], row['timestep'], row['substep']), {col: row[col] for col in cols})

# def gen_metric_row(row):
#     return ((row['run'], row['timestep'], row['substep']), {'s1': row['s1'], 'policies': row['policies']})

# def gen_metric_row(row):
#     return {
#         'run': row['run'],
#         'timestep': row['timestep'],
#         'substep': row['substep'],
#         's1': row['s1'],
#         'policies': row['policies']
#     }

def gen_metric_dict(df, cols):
    return dict([gen_metric_row(row, cols) for index, row in df.iterrows()])



def assertEqual(_1, _2, _3=None):
    if _3 == None:
        assert _1 == _2
    else:
        assert _1 == _2, _3