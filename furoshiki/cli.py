"""Command line entry point: ``furoshiki <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_budget(args: argparse.Namespace) -> int:
    from .budget import estimate, format_report, memory_fit
    from .recipe import load_recipe

    for path in args.recipes:
        b = estimate(load_recipe(path))
        fit = None
        if args.ram is not None:
            fit = memory_fit(
                b,
                ram_gb=args.ram,
                vram_gb=args.vram,
                ctx=args.ctx,
                kv_type=args.kv_type,
                os_reserve_gb=args.os_reserve,
            )
        print(format_report(b, fit, args.bandwidth))
        print()
    return 0


def _cmd_arch(args: argparse.Namespace) -> int:
    from .arch import load_arch

    a = load_arch(args.arch)
    b = a.param_breakdown()
    out = {k: round(v / 1e9, 3) for k, v in b.items()}
    out["TOTAL_B"] = round(a.total_params() / 1e9, 2)
    out["ACTIVE_B"] = round(a.active_params() / 1e9, 2)
    out["expert_params_M"] = round(a.expert_params / 1e6, 2)
    out["kv_GiB_at_1M_fp8"] = round(a.kv_bytes(1_048_576, 1.0) / 1024**3, 2)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from .arch import load_arch
    from .profiler.planner import PlanConfig, plan_pruning, save_plan
    from .profiler.stats import RoutingStats

    stats = RoutingStats.load(args.stats)
    arch = load_arch(args.arch)
    weights = dict(kv.split("=") for kv in args.weights.split(","))
    cfg = PlanConfig(
        total_keep=args.total,
        domain_weights={k: float(v) for k, v in weights.items()},
        protect_layers=args.protect,
        protect_top_frac=args.protect_top_frac,
        min_keep=args.min_keep,
        allocation=args.allocation,
        saliency_prior=args.prior,
    )
    plan = plan_pruning(stats, cfg, layer_ids=arch.moe_layers, top_k=arch.top_k)
    save_plan(plan, args.out)
    counts = list(plan["counts"].values())
    print(f"wrote {args.out}: {sum(counts):,} experts kept (min {min(counts)}, max {max(counts)})")
    for d, v in plan["summary"].items():
        print(f"  {d}: routing mass kept {v['mean_routing_mass_kept']:.1%} (worst layer {v['min_layer']:.1%})")
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    from .eval.client import load_profile
    from .eval.ja_smoke import run_smoke

    prof = load_profile(args.profile)
    return run_smoke(prof, out_path=args.out, limit=args.limit)


def _cmd_mcq(args: argparse.Namespace) -> int:
    from .eval.client import load_profile
    from .eval.mcq import run_mcq

    prof = load_profile(args.profile)
    return run_mcq(prof, args.data, out_path=args.out, limit=args.limit)


def _cmd_compare(args: argparse.Namespace) -> int:
    from .eval.ja_smoke import compare_reports

    print(compare_reports(args.a, args.b))
    return 0


def _cmd_kld(args: argparse.Namespace) -> int:
    from .eval.fidelity import run_kld

    res = run_kld(
        perplexity_bin=args.bin,
        base_logits=args.base_logits,
        model=args.model,
        text_file=args.text,
        extra=args.extra or [],
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_calib(args: argparse.Namespace) -> int:
    from .calib.build import build_calibration

    build_calibration(args.config, args.out_dir, seed=args.seed)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="furoshiki", description="Language-aware compression for giant MoE models")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("arch", help="show parameter breakdown of an architecture")
    s.add_argument("arch", nargs="?", default="ergo-1.0")
    s.set_defaults(fn=_cmd_arch)

    s = sub.add_parser("budget", help="size / memory fit / decode bound for recipes")
    s.add_argument("recipes", nargs="+")
    s.add_argument("--ram", type=float, help="system RAM in GB (enables fit check)")
    s.add_argument("--vram", type=float, default=0.0, help="GPU memory in GB added to the pool")
    s.add_argument("--ctx", type=int, default=131072)
    s.add_argument("--kv-type", default="q8_0", choices=["f16", "bf16", "q8_0", "fp8", "q4_0"])
    s.add_argument("--os-reserve", type=float, default=8.0)
    s.add_argument("--bandwidth", type=float, help="RAM bandwidth GB/s for decode upper bound")
    s.set_defaults(fn=_cmd_budget)

    s = sub.add_parser("plan", help="make a pruning plan from routing stats")
    s.add_argument("stats", help="routing stats .npz from the profiler")
    s.add_argument("--arch", default="ergo-1.0")
    s.add_argument("--total", type=int, required=True, help="routed experts to keep in total")
    s.add_argument("--weights", default="ja=0.5,code=0.3,en=0.2", help="domain weights for saliency")
    s.add_argument("--protect", default="", help='layers kept whole, e.g. "1-2,62-63"')
    s.add_argument("--protect-top-frac", type=float, default=0.05,
                   help="always keep each domain's top fraction of experts per layer")
    s.add_argument("--min-keep", type=int, default=64)
    s.add_argument("--allocation", choices=["uniform", "entropy", "global"], default="entropy")
    s.add_argument("--prior", type=float, default=32.0, help="REAP shrinkage pseudo-count")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_cmd_plan)

    s = sub.add_parser("smoke", help="run the built-in Japanese smoke set against an endpoint")
    s.add_argument("--profile", required=True, help="endpoint profile name or YAML path")
    s.add_argument("--out", required=True)
    s.add_argument("--limit", type=int)
    s.set_defaults(fn=_cmd_smoke)

    s = sub.add_parser("mcq", help="multiple-choice accuracy (e.g. JMMLU) from a JSONL file")
    s.add_argument("--profile", required=True)
    s.add_argument("--data", required=True, help="JSONL: {question, choices[], answer}")
    s.add_argument("--out", required=True)
    s.add_argument("--limit", type=int)
    s.set_defaults(fn=_cmd_mcq)

    s = sub.add_parser("compare", help="side-by-side summary of two smoke reports")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(fn=_cmd_compare)

    s = sub.add_parser("kld", help="KL divergence / top-1 agreement vs the original via llama-perplexity")
    s.add_argument("--bin", default="llama-perplexity")
    s.add_argument("--base-logits", required=True, help="file written with --kl-divergence-base")
    s.add_argument("--model", required=True, help="compressed GGUF to score")
    s.add_argument("--text", required=True, help="evaluation text (same as used for the base logits)")
    s.add_argument("extra", nargs="*", help="extra args passed to llama-perplexity after --")
    s.set_defaults(fn=_cmd_kld)

    s = sub.add_parser("calib", help="build a domain-tagged calibration set (ja/code/en)")
    s.add_argument("config", help="mix YAML, e.g. furoshiki/calib/mix-ja-default.yaml")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_cmd_calib)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
