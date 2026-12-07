"""Generated Kaggle notebooks: valid, GPU flags correct, secrets never printed or stored, discarded-commit guard present."""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = sorted((ROOT / "notebooks").glob("*.ipynb"))


def code(nb):
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebooks_exist():
    assert len(NB) >= 10


def test_gpu_flags_and_guards():
    for p in NB:
        nb = json.loads(p.read_text())
        meta = json.loads((p.parent / p.stem / "kernel-metadata.json").read_text())
        is_gpu = "gpu" in p.stem
        assert nb["metadata"]["kaggle"]["isGpuEnabled"] == is_gpu == meta["enable_gpu"]
        src = code(nb)
        compile(src, str(p), "exec")
        assert "= null" not in src and "= true" not in src and "= false" not in src  # Python literals, not JSON
        assert "discarded_commits" in src and "s1_prepare" in src
        assert src.rstrip().endswith('print(VERDICT or "FAILED")')
        hdr = "".join(nb["cells"][0]["source"])
        for item in ("| Account |", "| Accelerator |", "| Expected run time |", "| Internet |", "| Secret |", "| Previous outputs |", "| Share the output as |", "Datasets to attach", "How to run", "Last printed line"):
            assert item in hdr, (p.name, item)
        if is_gpu:
            assert "torch.cuda.is_available()" in src


def test_no_token_leak():
    for p in NB:
        src = code(json.loads(p.read_text()))
        assert not re.search(r"hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}", src)
        for node in ast.walk(ast.parse(src)):  # no print() may reference a secret-holding variable (string mentions are fine)
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "print":
                names = {n.id for a in node.args for n in ast.walk(a) if isinstance(n, ast.Name)}
                assert not names & {"token", "hf", "url", "api"}, (p.name, names)
        assert "del token" in src and "stderr hidden" in src


def test_names_carry_account():
    for p in NB:
        assert p.stem.startswith(("00_any_account", "01_any_account")) or re.match(r"\d\d_account_[A-E]_", p.stem), p.stem
