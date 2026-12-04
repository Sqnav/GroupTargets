"""Small derived-array artifacts, shared by observer queries and D2."""
import os
from pathlib import Path
import numpy as np


def atomic_npz(path,arrays):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays)
        temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)
