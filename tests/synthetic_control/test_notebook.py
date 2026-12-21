"""Fresh kernel execution from both supported working directories."""
import json
import os
from pathlib import Path
import sys
import time

import nbformat
from nbclient import NotebookClient
import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / 'notebooks/6_synthetic_control/synthetic_control_workshop.ipynb'
CACHE = ROOT / 'data/synthetic_control/california_prop99.csv'


def test_section_markdown_contract():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    markdown = '\n'.join(c.source for c in notebook.cells if c.cell_type == 'markdown')
    for i in range(8):
        assert f'## {i}.' in markdown and f'Section {i} — Recap' in markdown
    assert markdown.count('**Do not infer.**') >= 8


@pytest.mark.parametrize('cwd', [ROOT, NOTEBOOK.parent], ids=['root', 'notebook-directory'])
def test_fresh_kernel_offline(cwd, tmp_path, monkeypatch):
    if not CACHE.is_file():
        pytest.skip('verified California cache missing; explicit acquisition is required')
    kernel_dir = tmp_path / 'kernels' / 'workshop'
    kernel_dir.mkdir(parents=True)
    (kernel_dir / 'kernel.json').write_text(json.dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'Workshop test interpreter', 'language': 'python'}))
    monkeypatch.setenv('JUPYTER_PATH', str(tmp_path))
    monkeypatch.setenv('JUPYTER_RUNTIME_DIR', str(tmp_path))
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    # Disable network in the kernel while retaining local kernel sockets.
    guard = nbformat.v4.new_code_cell("import socket\n_original_connect = socket.socket.connect\ndef _offline_connect(self, address):\n    if isinstance(address, tuple) and address[0] not in ('127.0.0.1', 'localhost', '::1'):\n        raise RuntimeError('network disabled during offline notebook test')\n    return _original_connect(self, address)\nsocket.socket.connect = _offline_connect")
    notebook.cells.insert(0, guard)
    start = time.monotonic()
    result = NotebookClient(notebook, timeout=180, kernel_name='workshop', resources={'metadata': {'path': str(cwd)}}).execute()
    elapsed = time.monotonic() - start
    output_dir = ROOT / 'work' / 'notebook-runs'
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / ('root.ipynb' if cwd == ROOT else 'notebook-directory.ipynb')
    nbformat.write(result, output)
    (output_dir / (output.stem + '.seconds')).write_text(f'{elapsed:.3f}\n')
    text = '\n'.join(o.get('text','') for c in result.cells for o in c.get('outputs',[]) if isinstance(o.get('text',''),str))
    assert 'equally weighted annual mean' in text and 'Word count:' in text
