"""Shim: GraphedDecoder lives in submission.py so the judge only needs that one file."""
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from submission import GraphedDecoder, _Seg  # noqa: F401
