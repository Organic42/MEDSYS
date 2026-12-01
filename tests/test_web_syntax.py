"""The workbench's inline JavaScript parses (a stray quote in a string breaks the whole page).

Uses `node --check`; skipped where Node.js is not installed.
"""
import os
import re
import shutil
import subprocess

import pytest

PAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'web', 'index.html')


def test_inline_scripts_parse(tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js not installed')
    html = open(PAGE, encoding='utf-8').read()
    scripts = [(attrs, body) for attrs, body in re.findall(r'<script([^>]*)>(.*?)</script>', html, re.S)
               if body.strip() and 'importmap' not in attrs and 'json' not in attrs]
    assert scripts
    for i, (attrs, body) in enumerate(scripts):
        f = tmp_path / f'script{i}.{"mjs" if "module" in attrs else "js"}'
        f.write_text(body, encoding='utf-8')
        r = subprocess.run([node, '--check', str(f)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[:500]
