"""Read a checkpoint without PyTorch: straight from the file ``save_checkpoint`` writes (ml/models/checkpoint.py)."""

import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np


FORMAT_VERSION = 1  # as ml/models/checkpoint.py


def read_checkpoint(path: str | Path) -> dict:
    """What ``save_checkpoint`` wrote, with every tensor as a numpy array.

    ``torch.save`` writes a zip file: a pickle of the contents, where each tensor
    points at its numbers, stored raw in a file of their own. Only tensors and plain
    Python values are read, as ``torch.load(weights_only=True)`` does, so a file
    holding code is refused.
    """

    with zipfile.ZipFile(path) as archive:
        pickled = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
        folder = pickled.removesuffix("data.pkl")
        if folder + "byteorder" in archive.namelist() and archive.read(folder + "byteorder") != b"little":
            raise ValueError(f"{path} was saved on a big-endian machine, which is not supported here")

        class Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return _rebuild_tensor
                if (module, name) == ("collections", "OrderedDict"):
                    return OrderedDict
                if module == "torch" and name in _STORAGE_TYPES:
                    return _STORAGE_TYPES[name]
                raise pickle.UnpicklingError(f"{path} holds {module}.{name}, which a checkpoint never does")

            def persistent_load(self, saved_id):
                kind, dtype, key, _location, count = saved_id
                if kind != "storage":
                    raise pickle.UnpicklingError(f"{path} holds an unknown kind of data, {kind!r}")
                return np.frombuffer(archive.read(f"{folder}data/{key}"), dtype=dtype, count=count)

        with archive.open(pickled) as file:
            contents = Unpickler(file).load()
    if contents.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path} uses checkpoint format {contents.get('format_version')}, expected {FORMAT_VERSION}")
    return contents


def _rebuild_tensor(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    # np.ndarray refuses a shape, offset or strides that reach outside the storage.
    item = storage.itemsize
    view = np.ndarray(tuple(size), dtype=storage.dtype, buffer=storage, offset=offset * item, strides=tuple(step * item for step in stride))
    return view.copy()


_STORAGE_TYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}
