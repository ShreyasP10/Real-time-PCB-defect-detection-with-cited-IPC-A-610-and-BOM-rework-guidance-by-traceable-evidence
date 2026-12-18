"""Shared test setup: pcb_rag_core is imported as top-level modules (see run_test.py),
so make its directory importable here once instead of per-file sys.path hacks."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pcb_rag_core"))
