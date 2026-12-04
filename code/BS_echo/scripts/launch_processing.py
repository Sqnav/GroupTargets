#!/usr/bin/env python3
"""Start independent workers so directory locks remain with the coordinator."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import process_echoes


if __name__ == '__main__':
    process_echoes.ProcessPoolExecutor = partial(
        ProcessPoolExecutor, mp_context=multiprocessing.get_context('spawn'))
    raise SystemExit(process_echoes.main())
