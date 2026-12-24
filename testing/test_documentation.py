"""The examples of the documentation, which are executed in order as a single script."""
import re
import runpy
from pathlib import Path

import pytest

DOCUMENTATION = Path(__file__).parent.parent / 'documentation'


@pytest.mark.parametrize('page,package', [('Tools.md', 'plotly'), ('Diagrams.md', 'graphviz')])
def test_the_examples_can_be_executed(page, package, tmp_path):
    pytest.importorskip(package)
    examples = re.findall(r'```python\n(.*?)```', (DOCUMENTATION / page).read_text(encoding='utf-8'), re.DOTALL)
    script = tmp_path / 'examples.py'
    script.write_text('\n'.join(examples), encoding='utf-8')
    results = runpy.run_path(str(script))

    if page == 'Tools.md':
        assert results['final_population'].shape == (2, 3)
        assert set(results['df'].harvest_rate) == {0.04}
        assert set(results['block_figure'].data[0].x) == {'Growth', 'Harvest'}
    else:
        assert 'param_growth_rate_0 -> policy_growth_0' in results['graph'].source


def test_the_links_between_pages_are_valid():
    def anchors(page):
        titles = re.findall(r'^#+ (.*)$', page.read_text(encoding='utf-8'), re.MULTILINE)
        return {re.sub(r'[^\w\- ]', '', title.strip().lower()).replace(' ', '-') for title in titles}

    for name in ('Tools.md', 'Diagrams.md', 'cadCAD-Upgrade-Guide-from-0.5.3.md'):
        for target in re.findall(r'\]\((?!http)([^)]+)\)', (DOCUMENTATION / name).read_text(encoding='utf-8')):
            file, _, anchor = target.partition('#')
            assert (DOCUMENTATION / file).exists(), target
            assert not anchor or anchor in anchors(DOCUMENTATION / file), target
