"""Restore the HF trained EMA partition; the frozen PACE base is separate.

Uses the original export's ema.safetensors.index.json and slash-separated keys.
Importing this module does not download data, handle tokens or construct a model.
"""
import json
from pathlib import Path


def _flatten(tree, prefix=()):
    for key, value in tree.items():
        path = prefix + (str(key),)
        if isinstance(value, dict):
            yield from _flatten(value, path)
        else:
            yield path, value


def load_ema_partition(graph_trainable_state, snapshot_directory):
    import jax
    from flax.traverse_util import unflatten_dict
    from safetensors.numpy import load_file

    directory = Path(snapshot_directory).expanduser().resolve()
    index = json.loads((directory / "ema.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    expected = dict(_flatten(graph_trainable_state.to_pure_dict()))
    expected_names = {"/".join(path) for path in expected}
    if set(weight_map) != expected_names:
        raise ValueError("HF EMA keys do not match the trainable graph partition")
    arrays = {}
    for filename in sorted(set(weight_map.values())):
        path = (directory / filename).resolve()
        if path.parent != directory or path.suffix != ".safetensors":
            raise ValueError(f"Invalid EMA shard path: {filename}")
        for name, array in load_file(str(path)).items():
            if name in arrays or weight_map.get(name) != filename:
                raise ValueError(f"Unexpected or duplicate EMA tensor: {name}")
            spec = expected[tuple(name.split("/"))]
            if tuple(array.shape) != tuple(spec.shape) or str(array.dtype) != str(spec.dtype):
                raise ValueError(f"EMA shape/dtype mismatch: {name}")
            arrays[name] = array
    if set(arrays) != expected_names:
        raise ValueError("HF EMA export is missing indexed tensors")
    graph_trainable_state.replace_by_pure_dict(unflatten_dict({
        tuple(name.split("/")): jax.device_put(array) for name, array in arrays.items()
    }))
    return graph_trainable_state
