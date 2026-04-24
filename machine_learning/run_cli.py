"""
Databricks / Notebook / Local entry point for AR Forecast ML pipeline.

Repo uses src-layout:
  machine_learning/
    src/
      ar_forecast_ml/
      common/

This script ensures machine_learning/src is on sys.path before importing.
It is robust even when executed via exec(compile(...)) where __file__ is undefined.
"""

import os
import sys


def _find_src_dir(start_dir: str) -> str | None:
    """
    Walk up from start_dir to find a directory that contains:
      src/ar_forecast_ml  (package folder)
    Return the 'src' absolute path if found, else None.
    """
    d = os.path.abspath(start_dir)
    for _ in range(0, 8):  # search up to 8 levels
        src = os.path.join(d, "src")
        if os.path.isdir(os.path.join(src, "ar_forecast_ml")):
            return src
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


def _ensure_src_on_path() -> None:
    """
    Ensure src-layout folder is available on sys.path.
    Works when __file__ is missing (e.g., exec/compile in notebooks).
    """
    candidates: list[str] = []

    # 1) Normal python file execution
    if "__file__" in globals():
        try:
            candidates.append(os.path.dirname(os.path.abspath(__file__)))
        except Exception:
            pass

    # 2) Some runners set argv[0] to the script path
    if sys.argv and sys.argv[0]:
        candidates.append(os.path.dirname(os.path.abspath(sys.argv[0])))

    # 3) Current working directory (most reliable in notebooks/jobs)
    candidates.append(os.getcwd())

    # 4) Optional environment hints
    for env_key in ("PWD",):
        v = os.environ.get(env_key)
        if v:
            candidates.append(v)

    # de-dup while keeping order
    seen = set()
    candidates = [c for c in candidates if not (c in seen or seen.add(c))]

    # Try each candidate, walk upward to find src/ar_forecast_ml
    for start in candidates:
        src_dir = _find_src_dir(start)
        if src_dir:
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            return

    # If still not found, raise a helpful error
    raise RuntimeError(
        "Cannot locate 'src/ar_forecast_ml' to import package 'ar_forecast_ml'.\n"
        f"Tried from: {candidates}\n"
        f"cwd={os.getcwd()}\n"
        "Fix options:\n"
        "  - Run the job with working directory set to the repo folder (machine_learning)\n"
        "  - Or ensure machine_learning/src exists in the workspace repo\n"
        "  - Or install the package on the cluster (pip install -e .)\n"
    )


_ensure_src_on_path()

from ar_forecast_ml.cli import main  # noqa: E402


if __name__ == "__main__":
    main()