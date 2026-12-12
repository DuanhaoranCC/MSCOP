"""Main entry point for MSCOP multi-source pretraining and few-shot LODO evaluation.

Example:
    python main.py --dataset Politifact --data_dir ./data --shots 5 10 --cuda 0
    python main.py --dataset Politifact --data_dir ./data --checkpoint ./results/Politifact_mscop.pt --shots 5 10
"""
import argparse
import gc
import json
from pathlib import Path
import time

import torch
from torch.utils.data import ConcatDataset
from torch_geometric import seed_everything
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from augmentation import make_pretrain_views
from data import (
    DATA_FOLDERS,
    UnlabeledGraphs,
    apply_source_statistics,
    fit_source_statistics,
    load_domain_dataset,
)
from evaluate import evaluate_fewshot, load_overlap_exclusions
from model import MSCOP


def parse_args():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='MSCOP pretraining and few-shot LODO evaluation')

    # Task & paths
    parser.add_argument('--dataset', choices=tuple(DATA_FOLDERS), default='Politifact',
                        help='Held-out unseen target dataset under the LODO protocol')
    parser.add_argument('--data_dir', type=Path, default=root / 'data',
                        help='Root directory containing processed PyG dataset folders')
    parser.add_argument('--upfd_dir', type=Path, default=None,
                        help='Optional directory for UPFD (Politifact/Gossipcop) XLM-R processed caches')
    parser.add_argument('--output_dir', type=Path, default=root / 'results')
    parser.add_argument('--checkpoint', type=Path, default=None,
                        help='Optional pretrained checkpoint to skip pretraining and run evaluation only')
    parser.add_argument('--overlap_manifest', type=Path, default=root / 'eval_overlap.json',
                        help='Optional cross-dataset overlap exclusion manifest')
    parser.add_argument('--no_overlap_filter', action='store_true',
                        help='Disable cross-dataset overlap exclusion before few-shot evaluation')
    parser.add_argument('--save_checkpoint', action='store_true', default=True)
    parser.add_argument('--no_save_checkpoint', action='store_false', dest='save_checkpoint')
    parser.add_argument('--cuda', type=int, default=0, help='GPU index (-1 for CPU)')
    parser.add_argument('--seed', type=int, default=0)

    # Model & pretraining hyperparameters (unified defaults across all seven datasets)
    parser.add_argument('--in_feats', type=int, default=768)
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--beta', type=float, default=2.0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--rec_weight', type=float, default=0.5)
    parser.add_argument('--sce_gamma', type=float, default=2.0)

    # Data augmentation
    parser.add_argument('--edge_drop', type=float, default=0.3)
    parser.add_argument('--node_drop', type=float, default=0.3)
    parser.add_argument('--edge_threshold', type=float, default=0.7)
    parser.add_argument('--node_threshold', type=float, default=0.7)
    parser.add_argument('--mask_rate', type=float, default=0.35)
    parser.add_argument('--root_mask_prob_view1', type=float, default=0.15)
    parser.add_argument('--root_mask_prob_view2', type=float, default=0.35)

    # Few-shot prompt adaptation
    parser.add_argument('--shots', type=int, nargs='+', default=[5, 10])
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--ft_epochs', type=int, default=50)
    parser.add_argument('--ft_lr', type=float, default=0.01)
    parser.add_argument('--ft_weight_decay', type=float, default=0.0)
    parser.add_argument('--ft_batch_size', type=int, default=32)
    parser.add_argument('--ft_dropout', type=float, default=0.5)
    return parser.parse_args()


def setup_device(cuda: int) -> torch.device:
    if cuda < 0 or not torch.cuda.is_available():
        return torch.device('cpu')
    device = torch.device(f'cuda:{cuda}')
    torch.cuda.set_device(device)
    return device


def pretrain_one_epoch(model, loader, optimizer, device, args):
    model.train()
    total_loss, con_loss_sum, rec_loss_sum, steps = 0.0, 0.0, 0.0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        batch = batch.to(device, non_blocking=True)
        view_a, view_b = make_pretrain_views(batch, args)

        out_a = model.forward_pretrain(view_a)
        out_b = model.forward_pretrain(view_b)

        loss_con = model.contrastive_loss(out_a['proj'], out_b['proj'])
        loss_rec = 0.5 * (model.reconstruction_loss(view_a, out_a) + model.reconstruction_loss(view_b, out_b))
        loss = loss_con + args.rec_weight * loss_rec
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite pretraining loss')

        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        total_loss += float(loss.detach())
        con_loss_sum += float(loss_con.detach())
        rec_loss_sum += float(loss_rec.detach())
        steps += 1
    return total_loss / steps, con_loss_sum / steps, rec_loss_sum / steps


def _unwrap_statistics(stats: dict) -> dict:
    if 'mean' in stats and 'scale' in stats:
        return stats
    return next(iter(stats.values()))


def main():
    args = parse_args()
    device = setup_device(args.cuda)
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / f'{args.dataset}_mscop'

    if args.checkpoint is not None:
        saved = torch.load(str(args.checkpoint), map_location='cpu', weights_only=False)
        if saved['dataset'] != args.dataset:
            raise ValueError(f"Checkpoint dataset {saved['dataset']} != {args.dataset}")
        raw_model_args = saved['model_args']
        model_args = {
            k: raw_model_args[k]
            for k in ('in_feats', 'dim', 'num_layers', 'dropout', 'beta', 'temperature', 'sce_gamma')
            if k in raw_model_args
        }
        encoder = MSCOP(**model_args).to(device)
        encoder.load_state_dict(saved['model'], strict=True)
        statistics = _unwrap_statistics(saved['statistics'])
        sources = statistics['sources']
        target = load_domain_dataset(args.dataset, args.data_dir, upfd_dir=args.upfd_dir)
        apply_source_statistics({args.dataset: target}, statistics)
        checkpoint_path = args.checkpoint
        print(f'Loaded checkpoint: {checkpoint_path}', flush=True)
    else:
        sources = [name for name in DATA_FOLDERS if name != args.dataset]
        datasets = {}
        for name in sources + [args.dataset]:
            datasets[name] = load_domain_dataset(name, args.data_dir, upfd_dir=args.upfd_dir)
            print(f'Loaded {name}: {len(datasets[name])} graphs', flush=True)

        # Strictly source-only z-score standardization.
        statistics = fit_source_statistics(datasets, sources)
        apply_source_statistics(datasets, statistics)

        # Mixed-source unlabeled pretraining (zero veracity labels, zero domain IDs).
        source_graphs = [UnlabeledGraphs(datasets[name]) for name in sources]
        loader = DataLoader(
            ConcatDataset(source_graphs),
            batch_size=args.batch_size,
            shuffle=True,
            pin_memory=(device.type == 'cuda'),
        )

        model_args = dict(
            in_feats=args.in_feats,
            dim=args.dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            beta=args.beta,
            temperature=args.temperature,
            sce_gamma=args.sce_gamma,
        )
        encoder = MSCOP(**model_args).to(device)
        optimizer = torch.optim.Adam(encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        print(f'Pretraining MSCOP | target={args.dataset} | sources={sources} | steps/epoch={len(loader)}', flush=True)
        with tqdm(range(1, args.epochs + 1), desc=f'Pretrain/{args.dataset}', unit='epoch') as bar:
            for epoch in bar:
                t0 = time.monotonic()
                tot, con, rec = pretrain_one_epoch(encoder, loader, optimizer, device, args)
                bar.set_postfix(tot=f'{tot:.3f}', con=f'{con:.3f}', rec=f'{rec:.3f}')
                if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                    print(f'Epoch {epoch:03d} | total={tot:.4f} con={con:.4f} rec={rec:.4f} | {time.monotonic()-t0:.1f}s',
                          flush=True)

        checkpoint_path = None
        if args.save_checkpoint:
            checkpoint_path = prefix.with_suffix('.pt')
            torch.save({
                'dataset': args.dataset,
                'model_args': model_args,
                'statistics': statistics,
                'model': {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
                'seed': args.seed,
            }, str(checkpoint_path))
            print(f'Saved checkpoint: {checkpoint_path}', flush=True)

        target = datasets[args.dataset]
        del datasets, source_graphs, loader, optimizer

    encoder.zero_grad(set_to_none=True)
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    manifest = None if args.no_overlap_filter else args.overlap_manifest
    excluded, overlap_report = load_overlap_exclusions(args.dataset, sources, target, manifest)

    for shots in sorted(set(args.shots)):
        values = evaluate_fewshot(
            encoder,
            target,
            device,
            shots=shots,
            repeats=args.repeats,
            seed=args.seed,
            lr=args.ft_lr,
            weight_decay=args.ft_weight_decay,
            epochs=args.ft_epochs,
            batch_size=args.ft_batch_size,
            dropout=args.ft_dropout,
            excluded_indices=excluded,
        )
        metrics_summary = {
            key: {'mean': float(values[:, i].mean()), 'std': float(values[:, i].std())}
            for i, key in enumerate(('macro_f1', 'micro_f1', 'auc'))
        }
        result = {
            'dataset': args.dataset,
            'sources': sources,
            'shots': shots,
            'repeats': args.repeats,
            'checkpoint': str(checkpoint_path) if checkpoint_path is not None else None,
            'target_filter': overlap_report,
            'metrics': metrics_summary,
        }
        out_path = args.output_dir / f'{args.dataset}_mscop_{shots}shot.json'
        out_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(
            f"{shots}-shot {args.dataset} | "
            f"Macro-F1={metrics_summary['macro_f1']['mean']*100:.2f}+/-{metrics_summary['macro_f1']['std']*100:.2f} | "
            f"Micro-F1={metrics_summary['micro_f1']['mean']*100:.2f}+/-{metrics_summary['micro_f1']['std']*100:.2f} | "
            f"AUC={metrics_summary['auc']['mean']*100:.2f}+/-{metrics_summary['auc']['std']*100:.2f}",
            flush=True,
        )


if __name__ == '__main__':
    main()
