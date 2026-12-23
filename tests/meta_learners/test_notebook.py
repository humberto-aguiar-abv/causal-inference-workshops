"""Workshop structure and verified-cache, network-disabled fresh-kernel execution."""
import json
from pathlib import Path
import sys
import time

import nbformat
from nbclient import NotebookClient
import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / 'notebooks/7_meta_learners/meta_learners_workshop.ipynb'
CACHE = ROOT / 'data/meta_learners/hillstrom.csv'
MANIFEST = ROOT / 'references/meta_learners/hillstrom_source.json'


def test_eighteen_section_introductions_and_recaps():
    book = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(book)
    markdown = '\n'.join(c.source for c in book.cells if c.cell_type == 'markdown')
    for index in range(18):
        assert f'## {index}. ' in markdown
        assert f'Section {index} — Recap' in markdown
    assert markdown.count('**What we learned.**') >= 18
    assert markdown.count('**Do not infer.**') >= 18


@pytest.mark.parametrize('cwd', [ROOT, NOTEBOOK.parent], ids=['root', 'notebook-directory'])
def test_fresh_kernel_verified_cache_offline(cwd, tmp_path, monkeypatch):
    if not CACHE.is_file() or not json.loads(MANIFEST.read_text()).get('sha256'):
        pytest.skip('reviewed Hillstrom cache unavailable; full offline execution is required for acceptance')
    kernel = tmp_path / 'kernels/workshop'
    kernel.mkdir(parents=True)
    (kernel / 'kernel.json').write_text(json.dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'], 'display_name': 'Workshop interpreter', 'language': 'python'}))
    monkeypatch.setenv('JUPYTER_PATH', str(tmp_path))
    monkeypatch.setenv('JUPYTER_RUNTIME_DIR', str(tmp_path))
    book = nbformat.read(NOTEBOOK, as_version=4)
    guard = nbformat.v4.new_code_cell("import socket\n_old_connect=socket.socket.connect\ndef _offline(self,address):\n    if isinstance(address,tuple) and address[0] not in ('127.0.0.1','localhost','::1'):\n        raise RuntimeError('external network disabled')\n    return _old_connect(self,address)\nsocket.socket.connect=_offline")
    book.cells.insert(0, guard)
    start = time.monotonic()
    result = NotebookClient(book, timeout=600, kernel_name='workshop', resources={'metadata': {'path': str(cwd)}}).execute()
    duration = time.monotonic()-start
    output = ROOT / 'work/meta_learners/notebook-runs'
    output.mkdir(parents=True, exist_ok=True)
    name = 'root' if cwd == ROOT else 'notebook-directory'
    nbformat.write(result, output / f'{name}.ipynb')
    (output / f'{name}.seconds').write_text(f'{duration:.3f}\n')
    output_text = '\n'.join(str(o.get('text', '')) for c in result.cells for o in c.get('outputs', []))
    assert 'Held-out DR ATE' in output_text and 'Frozen development choices' in output_text
