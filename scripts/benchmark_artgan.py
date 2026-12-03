"""Checkpoint-only 224px comparison against matching clean targets."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks' / 'crack_focused_model_v2.ipynb'
ARTGAN_COMMIT = '14020215bf097eea887045fc53f7b0f524b25d3b'
ARTGAN_SHA256 = '744b7227d18cf9ce2a74e9efb292d64f16713a6306d301d0dd26719e3f06dfac'


def notebook_definitions():
    cells = {cell['id']: ''.join(cell['source'])
             for cell in json.loads(NOTEBOOK.read_text())['cells']}
    scope = {}
    os.chdir(ROOT)
    for name in ('v2c02', 'v2c04', 'v2c06', 'v2c08', 'v2c10', 'v2c12', 'v2c14'):
        source = cells[name]
        if name == 'v2c08':
            source, _ = source.split('b = next(iter(val_loader))', 1)  # omit preview
        exec(compile(source, name, 'exec'), scope)
        if name == 'v2c04':
            scope['NUM_WORKERS'] = 0
    return scope


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--limit', type=int)
    selection.add_argument('--indices', nargs='+', type=int, help='Export PNGs for these test indices')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--artgan-repo', required=True, type=Path, help='Path to the pinned ArtGAN checkout')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error('--batch-size and --limit must be positive')
    output = args.output.resolve()
    if output.exists():
        parser.error(f'output already exists: {output}')
    artgan_repo = args.artgan_repo.resolve()
    try:
        commit = subprocess.check_output(
            ['git', '-C', str(artgan_repo), 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        parser.error(f'not an ArtGAN checkout: {artgan_repo}')
    if commit != ARTGAN_COMMIT:
        parser.error(f'ArtGAN checkout must be at {ARTGAN_COMMIT}; found {commit}')
    experiment = artgan_repo / 'src' / 'experiments' / 'best_model'
    gan_path = experiment / 'best_weights' / 'best_after_epoch_163.pth.tar'
    if not gan_path.is_file() or sha256(gan_path) != ARTGAN_SHA256:
        parser.error(f'ArtGAN checkpoint missing or does not match the released weights: {gan_path}')

    n = notebook_definitions()
    torch, pd, device = n['torch'], n['pd'], n['device']
    sys.path.insert(0, str(artgan_repo / 'src'))
    from model.generator import CResUNet

    assert n['cv2'] is not None, 'OpenCV required for Telea baseline'
    params = json.loads((experiment / 'params.json').read_text())
    assert params['image_size'] == 224 and params['num_channels'] == 3 and params['use_noise']
    g = CResUNet(3, params['features_G'], params['use_crelu'], params['use_avgpool'],
                 num_dense_blocks=params['num_dense_blocks'], noise_tensor=torch.zeros(1))
    checkpoint = torch.load(gan_path, map_location='cpu', weights_only=True)
    g.load_state_dict(checkpoint['G_state_dict'], strict=True)
    del checkpoint
    g = g.to(device).eval()
    paths = {
        'U-Net v1': ROOT / 'checkpoints/crack_focused/masked_residual.pt',
        'U-Net v2 ungated': ROOT / 'checkpoints/crack_focused_v2/v2_ungated.pt',
    }
    models = {}
    for name, path in paths.items():
        model = n['UNet'](base=n['BASE'], arch='residual')
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        models[name] = model.to(device).eval()
    ds = n['test_ds']
    assert len(ds) == 1080 and ds.rows['image_id'].is_unique
    if args.indices:
        indices = args.indices
        if len(set(indices)) != len(indices) or any(i not in range(len(ds)) for i in indices):
            parser.error('--indices must be unique and belong to the test set')
        output.mkdir(parents=True, exist_ok=False)
    else:
        indices = range(min(args.limit, len(ds))) if args.limit else range(len(ds))
    assert len(indices) > 0
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, indices),
                                         batch_size=args.batch_size, num_workers=0, shuffle=False)
    # Independent RNG per patch makes outputs reproducible across batch sizes.
    def noise_for(idx):
        rng = torch.Generator(device='cpu').manual_seed(42 + idx)
        return torch.randn((3, 224, 224), generator=rng)

    records = []
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            x, y, m = (batch[k][..., 16:240, 16:240].contiguous().to(device)
                       for k in ('input', 'target', 'mask'))
            assert x.shape == y.shape and x.shape[1:] == (3, 224, 224)
            assert m.shape[1:] == (1, 224, 224)
            ids = batch['idx'].tolist()
            noise = torch.stack([noise_for(idx) for idx in ids]).to(device)
            outputs = {'ArtGAN (2021)': ((g(2 * x - 1, noise) + 1) / 2).clamp(0, 1)}
            outputs.update({name: net(x).clamp(0, 1) for name, net in models.items()})
            outputs.update({name: fn(x, m) for name, fn in n['BASELINES'].items()})
            if args.indices:
                gallery = {'damaged': x, 'artgan': outputs['ArtGAN (2021)'],
                           'unet-v2': outputs['U-Net v2 ungated'],
                           'telea': outputs['inpaint (oracle mask)'], 'clean': y}
                for name, images in gallery.items():
                    for idx, image in zip(ids, n['_to_uint8'](images), strict=True):
                        n['Image'].fromarray(image).save(output / f'{idx:04d}-{name}.png')
            for name, pred in outputs.items():
                assert pred.shape == y.shape and torch.isfinite(pred).all().item(), name
                metric = n['per_image_metrics'](pred, y, m)
                columns = {k: metric[k].cpu().tolist() for k in ('psnr', 'ssim', 'l1_in', 'edge_l1')}
                for j, idx in enumerate(ids):
                    records.append({'idx': idx, 'image_id': ds.rows.iloc[idx]['image_id'],
                                    'method': name, **{k: v[j] for k, v in columns.items()}})
            if step % 25 == 0:
                print(f'{min((step + 1) * args.batch_size, len(indices))}/{len(indices)}', flush=True)
    frame = pd.DataFrame(records)
    assert len(frame) == len(indices) * len(outputs)
    assert frame.groupby('method')['image_id'].nunique().eq(len(indices)).all()
    if not args.indices:
        output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output / 'per_patch.csv', index=False)
    metrics = ['psnr', 'ssim', 'l1_in', 'edge_l1']
    groups = frame.groupby('method')[metrics]
    summary = groups.mean()
    summary.to_csv(output / 'summary.csv')
    groups.count().to_csv(output / 'metric_counts.csv')
    metadata = {
        'test_patches': len(indices), 'crop': '[16:240, 16:240] on input, target, mask',
        'device': device, 'noise_seed': '42 + test index',
        'metrics_source': str(NOTEBOOK.relative_to(ROOT)), 'metrics_source_sha256': sha256(NOTEBOOK),
        'test_manifest_sha256': sha256(ROOT / 'data/damaged/manifest.csv'),
        'artgan_commit': commit,
        'checkpoints_sha256': {k: sha256(v) for k, v in {**paths, 'ArtGAN (2021)': gan_path}.items()},
    }
    (output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(summary.to_string(float_format=lambda x: f'{x:.5f}'), flush=True)


if __name__ == '__main__':
    main()
