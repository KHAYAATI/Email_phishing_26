"""Pre-flight check before the v2.1 GPU run (Quadro P6000 = Pascal sm_61, FP32).

    python tools/gpu_check.py            # checks torch/CUDA, downloads and caches the two Hugging Face models
Fails loudly when the installed PyTorch build has no kernels for the GPU (e.g. a cu128/cu129/cu13x wheel on Pascal).
Fix for Pascal:  pip install "torch<2.15" --index-url https://download.pytorch.org/whl/cu126
"""
from __future__ import annotations

import sys
import time


def main() -> int:
    try:
        import torch
    except ImportError:
        print("PyTorch missing. Pascal GPU:  pip install \"torch<2.15\" --index-url https://download.pytorch.org/whl/cu126")
        return 1
    print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
    if not torch.cuda.is_available():
        print("CUDA NOT available: the run would fall back to CPU (DistilBERT would take days). Check the driver and the wheel.")
        return 1
    name, cap = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    archs = torch.cuda.get_arch_list()
    print(f"GPU {name} | compute capability {arch} | {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
    print("kernels in this build:", archs)
    # A cubin built for sm_XY runs on any GPU of the same major version with minor >= Y (e.g. sm_86 kernels on an
    # L4 = sm_89); PTX (compute_XY) is JIT-compiled for any newer GPU. The decisive test is a real kernel launch.
    def _num(a):
        return int("".join(ch for ch in a.split("_")[1] if ch.isdigit()))
    cc = cap[0] * 10 + cap[1]
    compatible = arch in archs or any(a.startswith("sm_") and _num(a) // 10 == cap[0] and _num(a) <= cc for a in archs) \
        or any(a.startswith("compute_") and _num(a) <= cc for a in archs)
    try:
        x = torch.randn(256, 256, device="cuda", requires_grad=True)
        (torch.nn.functional.gelu(x @ x).sum()).backward(); torch.cuda.synchronize()
        launched = True
    except Exception as exc:  # noqa: BLE001
        print("kernel launch failed:", exc); launched = False
    if not launched:
        print(f"ERROR: this PyTorch build cannot run kernels on {arch}"
              + ("" if compatible else " (no compatible kernels in the build)")
              + ". Pascal GPUs: pip install \"torch<2.15\" --index-url https://download.pytorch.org/whl/cu126")
        return 1
    print(f"kernels for {arch}: {'exact' if arch in archs else 'binary-compatible'} - test kernel launch OK")
    a = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10):
        a @ a
    torch.cuda.synchronize()
    print(f"FP32 matmul: {10 * 2 * 4096**3 / (time.time() - t) / 1e12:.1f} TFLOP/s  "
          f"(mixed precision {'OFF: PACEX_FORCE_FP32=1' if __import__('os').environ.get('PACEX_FORCE_FP32') == '1' else 'ON' if cap[0] >= 7 else 'OFF: Pascal has slow FP16, FP32 is used'})")
    try:
        from transformers import AutoModel, AutoTokenizer
        for m in ("sentence-transformers/all-MiniLM-L6-v2", "distilbert-base-uncased"):
            AutoTokenizer.from_pretrained(m); AutoModel.from_pretrained(m)
            print("cached:", m)
    except Exception as exc:  # noqa: BLE001
        print("Hugging Face download failed:", exc)
        return 1
    print("OK: ready for tools/run_v21_safe.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
