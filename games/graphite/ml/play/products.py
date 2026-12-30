"""Matrix products for the networks that play without PyTorch, fast in the browser too.

numpy multiplies with code tuned for the processor, except in the browser, where its plain loops take
most of a network's time. There products.c does it, built into products.wasm. A change to products.c has
to be built again, from this folder, with clang and wasm-ld (18 or later):

    clang --target=wasm32-unknown-emscripten -O3 -msimd128 -fPIC -shared -nostdlib \\
        -Wl,--experimental-pic,--no-entry,--export=products,--strip-all products.c -o products.wasm
"""

import ctypes
import functools
import sys
from pathlib import Path

import numpy as np


def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a @ b``: any stack of vectors times one matrix, or two equally long stacks of matrices."""

    return multiply_in_c(_browser_library(), a, b) if sys.platform == "emscripten" else a @ b


@functools.cache
def _browser_library() -> ctypes.CDLL:
    return ctypes.CDLL(str(Path(__file__).with_suffix(".wasm")))


def multiply_in_c(library: ctypes.CDLL, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``multiply`` with products.c, whose arrays lie in one piece."""

    a, b = np.ascontiguousarray(a, np.float32), np.ascontiguousarray(b, np.float32)
    count = 1 if b.ndim == 2 else len(b)
    k, m = b.shape[-2:]
    out = np.empty((*a.shape[:-1], m), np.float32)
    first, second, result = (part.ctypes.data_as(ctypes.c_void_p) for part in (a, b, out))
    library.products(first, second, count, a.size // (count * k), k, m, result)
    return out
