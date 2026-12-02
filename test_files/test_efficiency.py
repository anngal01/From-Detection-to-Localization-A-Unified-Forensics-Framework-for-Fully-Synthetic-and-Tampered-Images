"""
benchmark_efficiency.py — standalone efficiency benchmark, independent of the eval/test loop.
"""
import argparse
import multiprocessing
import sys, os, time, json
import numpy as np
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from src.segmentation_head import TamperSegHead
from src.utils_localization import get_model
from src.paths import OUTPUT_DIR, ensure_dir

try:
    from fvcore.nn import FlopCountAnalysis
    HAS_FVCORE = True
except ImportError:
    HAS_FVCORE = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model):
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Frozen: {frozen:,} | Trainable: {trainable:,}")

    # Also check per-submodule
    for name, module in model.named_children():
        n_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in module.parameters())
        print(f"{name}: {n_trainable:,}/{n_total:,} trainable")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def model_size_mb(model):
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


def measure_flops(model, device, input_size=(3, 518, 518)):
    dummy = torch.randn(1, *input_size, device=device)
    model.eval()
    with torch.no_grad():
        analyzer = FlopCountAnalysis(model, dummy)
        analyzer.unsupported_ops_warnings(False)
        macs = analyzer.total()
    return macs


def benchmark_latency_memory(model, device, input_size=(3, 518, 518),
                              batch_sizes=(1, 8, 32), n_warmup=10, n_iters=50):
    model.eval()
    results = {}
    for bs in batch_sizes:
        dummy = torch.randn(bs, *input_size, device=device)

        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(dummy)

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        times = []
        with torch.no_grad():
            for _ in range(n_iters):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(dummy)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)

        times = np.array(times)
        peak_mem_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                       if device.type == "cuda" else None)

        results[bs] = {
            "mean_ms": float(times.mean() * 1000),
            "std_ms": float(times.std() * 1000),
            "throughput_imgs_per_sec": float(bs / times.mean()),
            "peak_gpu_mem_mb": peak_mem_mb,
        }
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="RINE-extended efficiency benchmark")
    parser.add_argument("--ckpt_cls", required=True,
                        help="Path to the classification checkpoint (.pth)")
    parser.add_argument("--ckpt_seg", required=True,
                        help="Path to the segmentation head checkpoint (.pth)")
    parser.add_argument("--output", default=str(OUTPUT_DIR / "efficiency.json"),
                        help="Where to write the benchmark results as JSON")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    ckpt_cls_path = args.ckpt_cls
    ckpt_seg_path = args.ckpt_seg

    proj_dim = 512
    nproj = 2
    frozen_backbone = "vit_base_patch14_dinov2"
    selected_layers = [2, 5, 8, 11]

    cls_model = get_model(device, frozen_backbone, ckpt_cls_path, selected_layers,
                           nproj=nproj, proj_dim=proj_dim)
    cls_model.eval()

    seg_head = TamperSegHead().to(device)
    ckpt = torch.load(ckpt_seg_path, map_location="cpu")
    seg_head.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    seg_head.eval()

    results = {}
    results["params_cls_trainable"], results["params_cls_total"] = count_params(cls_model)
    print(f"Classification model parameters: Trainable: {results['params_cls_trainable']}, Total: {results['params_cls_total']}")
    results["params_seg_trainable"], results["params_seg_total"] = count_params(seg_head)
    print(f"Segmentation head parameters: Trainable: {results['params_seg_trainable']}, Total: {results['params_seg_total']}")
    results["params_total_trainable"] = results["params_cls_trainable"] + results["params_seg_trainable"]
    results["params_total"] = results["params_cls_total"] + results["params_seg_total"]
    results["model_size_mb"] = model_size_mb(cls_model) + model_size_mb(seg_head)
    print(f"Total parameters: {results['params_total']}, Trainable: {results['params_total_trainable']}, Model size: {results['model_size_mb']:.2f} MB")
    
    if HAS_FVCORE:
        try:
            macs = measure_flops(cls_model, device)
            results["macs_cls"] = macs
            results["gflops_cls"] = macs * 2 / 1e9
        except Exception as e:
            print(f"FLOPs measurement failed: {e}")
    print("Done measuring FLOPs, parameters, and model size.")
    results["latency_memory"] = benchmark_latency_memory(cls_model, device)
    print("Done measuring latency and memory usage.")
    print(json.dumps(results, indent=2))
    ensure_dir(os.path.dirname(args.output) or ".")
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    main()