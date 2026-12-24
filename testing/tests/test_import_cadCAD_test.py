import json
import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

import cadCAD

NOTEBOOK = Path(__file__).with_name('import_cadCAD.ipynb')


@pytest.mark.skipif(not (find_spec('nbconvert') and find_spec('ipykernel')), reason='needs jupyter')
def test_cadCAD_can_be_imported_on_a_notebook(tmp_path):
    # The notebook writes to its own directory
    shutil.copy(NOTEBOOK, tmp_path)
    subprocess.run(
        [sys.executable, '-m', 'nbconvert', '--to=notebook', '--execute', str(tmp_path / NOTEBOOK.name)],
        env={**os.environ, 'PYTHONPATH': str(Path(cadCAD.__file__).parents[1])},
        check=True)
    output = json.loads((tmp_path / 'cadCAD_memory_address.json').read_text())
    assert isinstance(output['memory_address'], str)
