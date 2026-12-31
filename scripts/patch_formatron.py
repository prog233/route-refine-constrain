"""Fix two formatron 0.5.0 packaging bugs (run BEFORE importing formatron):

1. pydantic-v1 shim imports: formatron 0.5.0 (MIT, PyPI) declares pydantic>=2
   but some modules still do `from pydantic import typing` (the deprecated v1
   shim), raising `AttributeError: module 'pydantic.typing' has no attribute
   'Type'` at import time under pydantic v2. Rewritten to stdlib `typing`.

2. CUDA-only allocation: formatron/integrations/transformers.py allocates its
   bit masks with `pin_memory=True`, which requires a CUDA/accelerator backend
   and crashes on CPU-only machines (e.g. Kaggle CPU kernels). Rewritten to
   `pin_memory=False` (semantically identical for CPU device tensors).

Idempotent and safe to run multiple times.
"""
import importlib.util
import pathlib


def patch_formatron(verbose: bool = True) -> int:
    spec = importlib.util.find_spec("formatron")
    if spec is None or spec.origin is None:
        raise ImportError("formatron is not installed")
    pkg = pathlib.Path(spec.origin).parent
    n = 0
    for f in pkg.rglob("*.py"):
        src = f.read_text()
        fixed = src.replace("from pydantic import typing", "import typing")
        if f.name == "transformers.py" and "pin_memory=True" in fixed:
            fixed = fixed.replace("pin_memory=True", "pin_memory=False")
        if fixed != src:
            f.write_text(fixed)
            n += 1
            if verbose:
                print(f"[patch_formatron] patched {f.relative_to(pkg)}")
    if verbose and n == 0:
        print("[patch_formatron] nothing to patch (already fixed or upstream fixed)")
    return n


if __name__ == "__main__":
    patch_formatron()
