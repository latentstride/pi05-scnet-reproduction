"""CPU stdlib contract checks only: no JAX, real weights or simulation loaded."""
import contextlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

DIRECTORY = Path(__file__).resolve().parents[1] / 'experiments/final_clean150_ema'
sys.path.insert(0, str(DIRECTORY))
loader = importlib.import_module('load_ema_partition')
serve = importlib.import_module('serve_ema')


class State:
    def __init__(self):
        self.tree = {'layer': {'kernel': SimpleNamespace(shape=(2,), dtype='float32')}}
        self.replaced = False

    def to_pure_dict(self):
        return self.tree

    def replace_by_pure_dict(self, tree):
        self.tree, self.replaced = tree, True


def unflatten(values):
    tree = {}
    for path, array in values.items():
        cursor = tree
        for name in path[:-1]:
            cursor = cursor.setdefault(name, {})
        cursor[path[-1]] = array
    return tree


class LoadingContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.state = State()
        self.filename = 'ema-00001-of-00001.safetensors'
        self.array = SimpleNamespace(shape=(2,), dtype='float32')

    def index(self, mapping=None):
        (self.root / 'ema.safetensors.index.json').write_text(json.dumps({
            'weight_map': {'layer/kernel': self.filename} if mapping is None else mapping}))

    @contextlib.contextmanager
    def dependencies(self, arrays):
        modules = {name: ModuleType(name) for name in
                   ('jax', 'flax', 'flax.traverse_util', 'safetensors', 'safetensors.numpy')}
        modules['jax'].device_put = lambda array: array
        modules['flax.traverse_util'].unflatten_dict = unflatten
        modules['safetensors.numpy'].load_file = lambda path: arrays
        with patch.dict(sys.modules, modules):
            yield

    def test_valid_partition_replaces_only_matching_trainable_state(self):
        self.index()
        with self.dependencies({'layer/kernel': self.array}):
            self.assertIs(loader.load_ema_partition(self.state, self.root), self.state)
        self.assertIs(self.state.tree['layer']['kernel'], self.array)
        self.assertTrue(self.state.replaced)

    def test_missing_graph_key_rejected_before_mutation(self):
        self.index({})
        with self.dependencies({}), self.assertRaises(ValueError):
            loader.load_ema_partition(self.state, self.root)
        self.assertFalse(self.state.replaced)

    def test_missing_indexed_tensor_rejected_before_mutation(self):
        self.index()
        with self.dependencies({}), self.assertRaises(ValueError):
            loader.load_ema_partition(self.state, self.root)
        self.assertFalse(self.state.replaced)

    def test_wrong_shape_and_dtype_rejected_before_mutation(self):
        self.index()
        for array in (SimpleNamespace(shape=(3,), dtype='float32'),
                      SimpleNamespace(shape=(2,), dtype='float16')):
            with self.subTest(array=array), self.dependencies({'layer/kernel': array}), self.assertRaises(ValueError):
                loader.load_ema_partition(self.state, self.root)
            self.assertFalse(self.state.replaced)

    def test_shard_cannot_escape_snapshot_directory(self):
        self.index({'layer/kernel': '../outside.safetensors'})
        with self.dependencies({'layer/kernel': self.array}), self.assertRaises(ValueError):
            loader.load_ema_partition(self.state, self.root)
        self.assertFalse(self.state.replaced)

    def test_hf_cli_defaults_to_paired_stats(self):
        self.index()
        args = serve.parse_args(['--project-root', str(self.root), '--output', str(self.root/'out'),
                                 '--hf-weights', str(self.root)])
        self.assertEqual(args.norm_stats, self.root/'norm_stats.json')
        self.assertEqual(args.checkpoint, self.root)

    def test_original_positional_orbax_cli_is_preserved(self):
        args = serve.parse_args([str(self.root), str(self.root/'experiment'), str(self.root/'out'), '2000'])
        self.assertEqual(args.checkpoint, self.root/'experiment/checkpoints/step-2000')
        self.assertFalse(args.hf_weights)
        self.assertEqual(args.dataset, self.root/'data/step5-arx-clean150-newnorm-20261126-v1.h5')

    def test_paired_norm_stats_and_malformed_scale(self):
        stats = {k: {'q01': [0.]*14, 'q99': [1.]*14} for k in ('state', 'actions')}
        path = self.root/'norm_stats.json'
        path.write_text(json.dumps(stats))
        self.assertEqual(serve.read_norm_stats(path), stats)
        stats['actions']['q99'][6] = 0.
        path.write_text(json.dumps(stats))
        with self.assertRaises(ValueError):
            serve.read_norm_stats(path)


if __name__ == '__main__':
    unittest.main()
