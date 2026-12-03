"""Syntax/import wiring audit without loading external model or simulator packages."""
import ast
import importlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT/'experiments/final_clean150_ema'
EXTERNAL_RUNTIME = {'scripts.step5_arx', 'lifecycle'}


def main():
    files = sorted(DIRECTORY.glob('*.py'))
    missing = set()
    imports = set()
    for path in files:
        source = path.read_text()
        tree = ast.parse(source, filename=str(path))
        compile(tree, str(path), 'exec')
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.startswith(('/work/', '/root/', '/public/', '/home/', '/Users/')):
                    raise AssertionError(f'Machine-specific path in {path.name}')
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or '']
            else:
                continue
            for name in names:
                if name.startswith('scripts.step5_arx'):
                    imports.add('scripts.step5_arx');missing.add('scripts.step5_arx (external runtime)');continue
                top = name.split('.')[0]
                imports.add(top)
                if (DIRECTORY/(top+'.py')).is_file():
                    continue
                if importlib.util.find_spec(top) is None:
                    missing.add(top)
    # These modules are safe to import without model libraries or hardware.
    sys.path.insert(0, str(DIRECTORY))
    for name in ('runtime_paths', 'load_ema_partition', 'serve_ema', 'evaluate_native'):
        importlib.import_module(name)
    print(json.dumps(dict(status='syntax_and_static_wiring_passed', scripts=len(files),
         safe_imports=['runtime_paths','load_ema_partition','serve_ema','evaluate_native'],
         external_dependencies_missing_here=sorted(missing),
         model_or_simulator_runtime_tested=False), indent=2))


if __name__ == '__main__':
    main()
