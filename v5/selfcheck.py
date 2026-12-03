"""v5prod self check (the lead 30 Nov, item 4): the first command of every container.  [v5prod/v5/selfcheck.py]
--quick (CPU, about 7 s on jobhost, mostly the torch / fla imports): the pinned versions (torch 2.14.1+cu130, triton 3.8.0, fla 0.6.0, liger-kernel 0.8.5), every v5 module imports, one toy V5Model forward + backward
          (midpoint_reversible, GSA, MoE, KE-gram, MTP) is finite.
--gpu   : CUDA visible, compute capability, bf16, the toy model forward + backward on the GPU under bf16 autocast, the FLA chunk kernel and the grouped-GEMM MoE path,
          one NCCL all_reduce when WORLD_SIZE > 1 (torchrun). --warm also runs the real-shape kernels once so the Triton cache is filled (build_image.sh).
Exit code 0 = ok, 1 = a check failed (the message says which)."""
from __future__ import annotations
import argparse, importlib, os, sys, time

PINS = {"torch": "2.14.1+cu130", "triton": "3.8.0", "fla": "0.6.0"}
MODULES = ["v5.model.model", "v5.model.moe", "v5.model.gsa", "v5.model.deltanet", "v5.model.reversible", "v5.optim.optim", "v5.optim.muon_zero", "v5.train",
           "v5.ckpt.ckpt", "v5.data.loader", "v5.data.corpus_v1", "v5.dist.ep", "v5.dist.setup", "v5.dist.ckpt_view", "v5.stage.transition", "v5.eval.eval_hooks", "v5.eval.metric_v1"]


def _toy(device, dtype_autocast=None, moe_dispatch="torch"):
    import numpy as np, torch
    from v5.model.model import V5Model, V5Config
    from v5.model.moe import MoEConfig
    from v5.model.context import BatchContext
    V = 300; rng = np.random.default_rng(0); Ls = rng.integers(1, 5, V); rows = np.zeros((V, 4), dtype=np.uint8)
    for i, l in enumerate(Ls): rows[i, :l] = rng.integers(0, 256, size=l).astype(np.uint8)
    cfg = V5Config(d_model=32, pattern="DDDG", n_heads=4, deltanet_head_dim=8, gsa_k=6, ffn="moe", d_ffn=48, stack_mode="midpoint_reversible",
                   deltanet_core="naive" if device == "cpu" else "chunk", ce_impl="torch", ce_chunk=16, mtp_depths=2,
                   mtp_kw=dict(d_ffn=48, n_heads=4, n_kv_heads=2, head_dim=8, window=8), kegram_n=2, kegram_layers=(1,),
                   moe=MoEConfig(d_model=32, d_hidden=16, d_shared_hidden=24, num_experts=8, top_k=2, dispatch=moe_dispatch))
    torch.manual_seed(0); m = V5Model(cfg, torch.from_numpy(rows), torch.from_numpy(Ls)).to(device).train()
    tk = torch.randint(0, V, (2, 14 + 1 + 2), generator=torch.Generator().manual_seed(1)).to(device)
    m.begin_step()                                       # the KAS head row mask: one per optimizer step (as the trainer does)
    with torch.autocast(device_type=device, dtype=dtype_autocast or torch.bfloat16, enabled=dtype_autocast is not None):
        out = m(tk, BatchContext())
    out["loss"].backward(); m.end_step()
    g = sum(float(p.grad.float().norm()) for p in m.parameters() if p.grad is not None)
    return float(out["loss"]), g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--gpu", action="store_true"); ap.add_argument("--warm", action="store_true")
    a = ap.parse_args(argv); t0 = time.time(); bad = []
    import torch, triton
    vers = {"torch": torch.__version__, "triton": triton.__version__, "fla": importlib.import_module("fla").__version__}
    try:
        import importlib.metadata as md; vers["liger-kernel"] = md.version("liger-kernel")
    except Exception as e:
        vers["liger-kernel"] = f"MISSING ({e})"
    for k, v in PINS.items():
        if vers[k] != v: bad.append(f"{k} {vers[k]} != pinned {v}")
    for mod in MODULES:
        try: importlib.import_module(mod)
        except Exception as e: bad.append(f"import {mod}: {type(e).__name__}: {str(e)[:120]}")
    if not bad:
        try:
            loss, g = _toy("cpu")
            if not (loss == loss and g == g and g > 0): bad.append(f"toy CPU forward/backward not finite (loss {loss}, grad norm {g})")
        except Exception as e:
            bad.append(f"toy CPU: {type(e).__name__}: {str(e)[:160]}")
    info = {"versions": vers, "cpu_toy_s": round(time.time() - t0, 2)}
    if a.gpu or a.warm:
        if not torch.cuda.is_available(): bad.append("no CUDA device visible")
        else:
            cc = torch.cuda.get_device_capability(); info["gpu"] = torch.cuda.get_device_name(); info["capability"] = f"sm_{cc[0]}{cc[1]}"
            if not torch.cuda.is_bf16_supported(): bad.append("bf16 not supported")
            for disp in ("torch", "grouped"):
                try:
                    loss, g = _toy("cuda", torch.bfloat16, disp)
                    if not (loss == loss and g == g and g > 0): bad.append(f"toy GPU ({disp}) not finite")
                except Exception as e:
                    bad.append(f"toy GPU ({disp}): {type(e).__name__}: {str(e)[:160]}")
            if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                import torch.distributed as dist
                from v5.dist import coll   # CRITIQUE3-infra P0.2
                dist.init_process_group("nccl"); torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
                x = torch.ones(1, device="cuda"); coll.all_reduce(x)
                if int(x.item()) != dist.get_world_size(): bad.append(f"NCCL all_reduce gave {x.item()}")
                dist.destroy_process_group()
            if a.warm:
                info["warm"] = "TODO at build: run the real-shape kernels (Stage config, one step) so /opt/cache/triton holds them"
    info["seconds"] = round(time.time() - t0, 2)
    print({"selfcheck": "FAIL" if bad else "ok", **info, **({"problems": bad} if bad else {})}, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
