"""Nearest-neighbour search of the novelty score, in a process of its own so that the one that starts the experts never
opens the GPU. Reads pairs of row lists from in.npz (q0, r0, q1, r1, ...), writes the novelty of the q rows to out.npz."""
import sys

import numpy as np
import torch


def novelty(E, q, r, k=10, chunk=4096):
    R = E[torch.as_tensor(r, device=E.device)].T; q = torch.as_tensor(q, device=E.device); out, i = [], 0
    while i < len(q):
        try:
            out.append(1.0 - torch.topk(E[q[i:i + chunk]] @ R, k, dim=1).values.mean(1)); i += chunk
        except torch.cuda.OutOfMemoryError:
            if chunk <= 64: raise
            chunk //= 2; torch.cuda.empty_cache()
    return torch.cat(out).cpu().numpy()


if __name__ == "__main__":
    folder = sys.argv[1]; dev = "cuda" if torch.cuda.is_available() else "cpu"
    E = torch.as_tensor(np.load(f"{folder}/emb.npy").astype(np.float32), device=dev); print("ready", flush=True)
    for line in sys.stdin:
        with np.load(f"{folder}/knn_in.npz") as z: job = {k: z[k] for k in z.files}
        with torch.inference_mode(): res = {str(i): novelty(E, job[f"q{i}"], job[f"r{i}"]) for i in range(len(job) // 2)}
        np.savez(f"{folder}/knn_out.npz", **res)
        if dev == "cuda": torch.cuda.empty_cache()
        print("ok", flush=True)
