"""Revision (R1) Kaggle notebooks: valid Python, token never printed or kept, clone errors hidden, built-in smoke step."""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = sorted((ROOT / "notebooks" / "revision").glob("*.ipynb"))


def _code(p):
    nb = json.loads(p.read_text())
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_revision_notebooks_safe():
    assert NB, "no revision notebook found"
    for p in NB:
        src = _code(p)
        compile(src, str(p), "exec")
        assert not re.search(r"hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}", src)
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "print":
                names = {n.id for a in node.args for n in ast.walk(a) if isinstance(n, ast.Name)}
                assert not names & {"tok", "token", "url"}, (p.name, names)
        assert "del tok" in src and "stderr hidden" in src
        assert "SMOKE PASS" in src and "--no-deps" in src
