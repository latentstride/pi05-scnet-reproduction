"""Serve the final EMA graph from an HF export or a legacy Orbax checkpoint."""
import argparse
import json
import math
import os
from pathlib import Path

from runtime_paths import configure_imports, required_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    # Keep ROOT EXPERIMENT OUTPUT STEP used by the original Orbax invocation.
    parser.add_argument('legacy_root', nargs='?')
    parser.add_argument('legacy_experiment', nargs='?')
    parser.add_argument('legacy_output', nargs='?')
    parser.add_argument('legacy_step', nargs='?', type=int)
    parser.add_argument('--project-root')
    parser.add_argument('--experiment')
    parser.add_argument('--output')
    parser.add_argument('--step', type=int)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--hf-weights', help='Downloaded HF export directory')
    source.add_argument('--orbax-checkpoint', help='Checkpoint containing the ema partition')
    parser.add_argument('--norm-stats', help='Paired norm_stats.json; HF directory default')
    parser.add_argument('--dataset', help='Legacy H5 fallback for normalization statistics')
    parser.add_argument('--base-params', default=os.environ.get('PI05_BASE_PARAMS'),
                        help='Separately downloaded PACE Orbax params directory')
    parser.add_argument('--runtime-root', help='Root supplying scripts.step5_arx')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=52060)
    args = parser.parse_args(argv)
    args.root = required_path(args.project_root or args.legacy_root,
                              'PI05_PROJECT_ROOT', parser, '--project-root')
    args.output = required_path(args.output or args.legacy_output,
                                'PI05_OUTPUT', parser, '--output')
    args.step = args.step or args.legacy_step or 2000
    if args.hf_weights:
        args.checkpoint = Path(args.hf_weights).expanduser().resolve()
        if not (args.checkpoint / 'ema.safetensors.index.json').is_file():
            parser.error('HF directory must contain ema.safetensors.index.json')
    elif args.orbax_checkpoint:
        args.checkpoint = Path(args.orbax_checkpoint).expanduser().resolve()
    else:
        experiment = required_path(args.experiment or args.legacy_experiment,
                                    'PI05_EXPERIMENT', parser, '--experiment')
        args.checkpoint = experiment / f'checkpoints/step-{args.step:04d}'
    args.dataset = args.dataset or os.environ.get('PI05_DATASET')
    if not args.norm_stats and args.hf_weights:
        args.norm_stats = args.checkpoint / 'norm_stats.json'
    if not args.norm_stats and not args.dataset:
        if args.legacy_root:
            args.dataset = args.root / 'data/step5-arx-clean150-newnorm-20261126-v1.h5'
        else:
            parser.error('provide --norm-stats or --dataset / PI05_DATASET')
    return args


def read_norm_stats(path):
    stats = json.loads(Path(path).expanduser().read_text())
    for name in ('state', 'actions'):
        low, high = (stats[name][key] for key in ('q01', 'q99'))
        if len(low) != 14 or len(high) != 14 or any(
                not math.isfinite(a) or not math.isfinite(b) or b - a <= 1e-6
                for a, b in zip(low, high)):
            raise ValueError(f'Invalid 14D {name} normalization statistics')
    return stats


def main(argv=None):
    args = parse_args(argv)
    configure_imports(args.runtime_root)
    import ema_model as model
    from scripts.step5_arx.serve import Session
    from openpi.serving import websocket_policy_server

    if args.norm_stats:
        norm = read_norm_stats(args.norm_stats)
    else:
        from dataset150 import Dataset
        with Dataset(Path(args.dataset).expanduser()) as dataset:
            norm = dataset.norm_stats
    graph, params, frozen, _, _, _ = model.load(
        args.root, with_optimizer=False, base_params=args.base_params)
    if args.hf_weights:
        from load_ema_partition import load_ema_partition
        load_ema_partition(params, args.checkpoint)
    else:
        saved = model.restore(args.checkpoint, dict(ema=params.to_pure_dict()))
        params.replace_by_pure_dict(saved['ema'])
        del saved
    policy = model.NativePolicy(norm)
    metadata = dict(checkpoint=str(args.checkpoint), weights='EMA', ema_decay=.99,
                    format='safetensors' if args.hf_weights else 'orbax',
                    denoise_steps=10, norm_stats=norm)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'model.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('EMA_MODEL_READY', args.step, flush=True)
    websocket_policy_server.WebsocketPolicyServer(
        Session(policy, model.sampler(graph, adapted=True), (params, frozen), 42),
        host=args.host, port=args.port, metadata=metadata).serve_forever()


if __name__ == '__main__':
    main()
