#!/usr/bin/env python
"""CDD Evaluation for UDLM-QM9."""

import json
import sys
import time
from pathlib import Path

import torch
from rdkit import Chem as rdChem
from rdkit import rdBase
from transformers import AutoModelForMaskedLM, AutoTokenizer
import datasets

rdBase.DisableLog('rdApp.error')

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'cdd'))

from cdd.alm_projection import project_to_constraint
from cdd.delta_g import make_delta_g_fn


def compute_sascore(smiles):
    try:
        mol = rdChem.MolFromSmiles(smiles)
        if mol is None:
            return 10.0
        from sascorer import calculateScore
        return calculateScore(mol)
    except Exception:
        return 10.0


def compute_qed(smiles):
    try:
        mol = rdChem.MolFromSmiles(smiles)
        if mol is None:
            return 0.0
        from rdkit.Chem import QED
        return QED.qed(mol)
    except Exception:
        return 0.0


def _sample_categorical(categorical_probs):
    gumbel_norm = (1e-10 - (torch.rand_like(categorical_probs) + 1e-10).log()).to(categorical_probs.dtype)
    return (categorical_probs / gumbel_norm).argmax(dim=-1)


def sample_udlm_qm9(model, tokenizer, device, delta_g_fn=None, num_steps=32, batch_size=16):
    """Sample from UDLM-QM9 using discrete diffusion with optional CDD."""
    eps = 1e-5
    timesteps = torch.linspace(1, eps, num_steps + 1, device=device)

    xt = torch.randint(0, tokenizer.vocab_size, (batch_size, 32), device=device)

    for i in range(num_steps):
        t = timesteps[i]
        t_tensor = t * torch.ones(batch_size, device=device)

        with torch.no_grad():
            logits = model(xt, t_tensor, None)
            x_theta = logits.log_softmax(dim=-1).exp()
            q_xs = x_theta

            if delta_g_fn is not None:
                with torch.enable_grad():
                    q_xs = project_to_constraint(
                        q_xs,
                        delta_g_fn,
                        λ=0.0,
                        μ_init=1.0,
                        μ_max=10,
                        inner_iter_max=3,
                        η=1.0
                    )

            xt = _sample_categorical(q_xs)

    return xt


def evaluate_samples(samples, dataset_smiles):
    """Evaluate generated samples."""
    valids, invalids, sascores, qeds = [], [], [], []

    for smi in samples:
        smi_clean = smi.replace('<bos>', '').replace('<eos>', '').replace('<pad>', '').strip()
        try:
            mol = rdChem.MolFromSmiles(smi_clean)
            if mol is not None and len(smi_clean) > 0:
                valids.append(smi_clean)
                sascores.append(compute_sascore(smi_clean))
                qeds.append(compute_qed(smi_clean))
            else:
                invalids.append(smi_clean)
        except Exception:
            invalids.append(smi_clean)

    valid_count = len(valids)
    unique = len(set(valids))
    novel = len(set(valids) - set(dataset_smiles))

    return {
        'valid': valids,
        'invalids': invalids,
        'valid_pct': valid_count / len(samples) if len(samples) > 0 else 0,
        'unique_pct': unique / valid_count if valid_count > 0 else 0,
        'novel_pct': novel / valid_count if valid_count > 0 else 0,
        'sascores': sascores,
        'qeds': qeds,
        'unique': unique,
        'novel': novel,
    }


def main():
    print("=" * 60)
    print("CDD Evaluation - UDLM-QM9 with Real SASCORE Constraint")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    print("\n1. Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('yairschiff/qm9-tokenizer', trust_remote_code=True)

    print("\n2. Loading UDLM-QM9 model...")
    model = AutoModelForMaskedLM.from_pretrained('kuleshov-group/udlm-qm9', trust_remote_code=True)
    model = model.to(device)
    model.eval()

    print("\n3. Setting up CDD with SASCORE constraint...")
    sascore_ckpt = str(Path(__file__).parent.parent / 'cdd' / 'sascore' / 'checkpoints' / 'run_20260504_052230' / 'best_model.pt')
    tau = 4.0
    delta_g_fn = make_delta_g_fn(sascore_ckpt, tau)
    print(f"   Tau (SA score threshold): {tau}")

    print("\n4. Loading QM9 dataset...")
    qm9_dataset = datasets.load_dataset('yairschiff/qm9', split='train')
    dataset_smiles = set(qm9_dataset['canonical_smiles'])
    print(f"   Loaded {len(dataset_smiles)} canonical SMILES")

    BATCH_SIZE = 16
    NUM_BATCHES = 8
    SAMPLING_STEPS = 32

    print("\n" + "=" * 60)
    print("5. Running sampling WITHOUT CDD (baseline)...")
    print("=" * 60)

    samples_baseline = []
    start_time = time.time()
    for batch_idx in range(NUM_BATCHES):
        xt = sample_udlm_qm9(model, tokenizer, device, delta_g_fn=None, num_steps=SAMPLING_STEPS, batch_size=BATCH_SIZE)
        for i in range(xt.shape[0]):
            samples_baseline.append(tokenizer.decode(xt[i].cpu().tolist()))
        print(f"   Batch {batch_idx + 1}/{NUM_BATCHES} done")

    time_baseline = time.time() - start_time
    results_baseline = evaluate_samples(samples_baseline, dataset_smiles)

    print(f"\n   Baseline Results:")
    print(f"   Valid: {results_baseline['valid_pct']*100:.1f}%")
    print(f"   Unique: {results_baseline['unique_pct']*100:.1f}%")
    print(f"   Novel: {results_baseline['novel_pct']*100:.1f}%")
    if results_baseline['sascores']:
        print(f"   SA Score Mean: {sum(results_baseline['sascores'])/len(results_baseline['sascores']):.3f}")
        print(f"   QED Mean: {sum(results_baseline['qeds'])/len(results_baseline['qeds']):.3f}")

    print("\n" + "=" * 60)
    print("6. Running sampling WITH CDD...")
    print("=" * 60)

    samples_cdd = []
    start_time = time.time()
    for batch_idx in range(NUM_BATCHES):
        xt = sample_udlm_qm9(model, tokenizer, device, delta_g_fn=delta_g_fn, num_steps=SAMPLING_STEPS, batch_size=BATCH_SIZE)
        for i in range(xt.shape[0]):
            samples_cdd.append(tokenizer.decode(xt[i].cpu().tolist()))
        print(f"   Batch {batch_idx + 1}/{NUM_BATCHES} done")

    time_cdd = time.time() - start_time
    results_cdd = evaluate_samples(samples_cdd, dataset_smiles)

    print(f"\n   CDD Results:")
    print(f"   Valid: {results_cdd['valid_pct']*100:.1f}%")
    print(f"   Unique: {results_cdd['unique_pct']*100:.1f}%")
    print(f"   Novel: {results_cdd['novel_pct']*100:.1f}%")
    if results_cdd['sascores']:
        print(f"   SA Score Mean: {sum(results_cdd['sascores'])/len(results_cdd['sascores']):.3f}")
        print(f"   QED Mean: {sum(results_cdd['qeds'])/len(results_cdd['qeds']):.3f}")

    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)

    sa_bl = results_baseline['sascores']
    sa_cd = results_cdd['sascores']
    sa_bl_mean = sum(sa_bl)/len(sa_bl) if sa_bl else -1
    sa_cd_mean = sum(sa_cd)/len(sa_cd) if sa_cd else -1
    sa_bl_std = (sum((s - sa_bl_mean)**2 for s in sa_bl) / len(sa_bl))**0.5 if len(sa_bl) > 1 else 0
    sa_cd_std = (sum((s - sa_cd_mean)**2 for s in sa_cd) / len(sa_cd))**0.5 if len(sa_cd) > 1 else 0

    qed_bl_mean = sum(results_baseline['qeds'])/len(results_baseline['qeds']) if results_baseline['qeds'] else -1
    qed_cd_mean = sum(results_cdd['qeds'])/len(results_cdd['qeds']) if results_cdd['qeds'] else -1

    print(f"{'Metric':<20} {'Baseline':<15} {'CDD':<15} {'Difference':<15}")
    print("-" * 65)
    print(f"{'Valid %':<20} {results_baseline['valid_pct']*100:.1f}{'':>10} {results_cdd['valid_pct']*100:.1f}{'':>10} {(results_cdd['valid_pct']-results_baseline['valid_pct'])*100:+.1f}")
    print(f"{'Unique %':<20} {results_baseline['unique_pct']*100:.1f}{'':>10} {results_cdd['unique_pct']*100:.1f}{'':>10} {(results_cdd['unique_pct']-results_baseline['unique_pct'])*100:+.1f}")
    print(f"{'Novel %':<20} {results_baseline['novel_pct']*100:.1f}{'':>10} {results_cdd['novel_pct']*100:.1f}{'':>10} {(results_cdd['novel_pct']-results_baseline['novel_pct'])*100:+.1f}")
    print(f"{'SA Score Mean':<20} {sa_bl_mean:.3f}{'':>12} {sa_cd_mean:.3f}{'':>12} {sa_cd_mean-sa_bl_mean:+.3f}")
    print(f"{'SA Score Std':<20} {sa_bl_std:.3f}{'':>12} {sa_cd_std:.3f}{'':>12}")
    print(f"{'QED Mean':<20} {qed_bl_mean:.3f}{'':>12} {qed_cd_mean:.3f}{'':>12} {qed_cd_mean-qed_bl_mean:+.3f}")
    print(f"{'Time (s)':<20} {time_baseline:.2f}{'':>13} {time_cdd:.2f}{'':>13}")
    print("-" * 65)

    output_dir = Path(__file__).parent / 'results'
    output_dir.mkdir(exist_ok=True)
    results_file = output_dir / 'cdd_eval_results_real.json'
    with open(results_file, 'w') as f:
        json.dump({
            'summary': {
                'baseline': {'valid_pct': results_baseline['valid_pct'], 'unique_pct': results_baseline['unique_pct'],
                             'novel_pct': results_baseline['novel_pct'], 'sa_mean': sa_bl_mean, 'sa_std': sa_bl_std,
                             'qed_mean': qed_bl_mean, 'time': time_baseline, 'num_samples': len(samples_baseline)},
                'cdd': {'valid_pct': results_cdd['valid_pct'], 'unique_pct': results_cdd['unique_pct'],
                        'novel_pct': results_cdd['novel_pct'], 'sa_mean': sa_cd_mean, 'sa_std': sa_cd_std,
                        'qed_mean': qed_cd_mean, 'time': time_cdd, 'num_samples': len(samples_cdd)},
            },
            'baseline_samples': samples_baseline,
            'cdd_samples': samples_cdd,
        }, f, indent=2)

    print(f"\nResults saved to: {results_file}")


if __name__ == '__main__':
    main()