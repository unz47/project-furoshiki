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
        criterion=args.criterion,
    )
    if args.uniform:
        cfg.allocation, cfg.protect_layers = "uniform", ""
        n = len(arch.moe_layers)
        if cfg.total_keep % n:
            cfg.total_keep = (cfg.total_keep // n) * n
            print(f"--uniform: total rounded down to {cfg.total_keep} ({cfg.total_keep // n} per layer)")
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


def _cmd_quant_args(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .quantize import build_quant_args
    from .recipe import load_recipe

    qa = build_quant_args(load_recipe(args.recipe), has_imatrix=bool(args.imatrix))
    Path(args.types_out).write_text(qa.tensor_type_file())
    for w in qa.warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(qa.command(args.src, args.dst, args.types_out, args.imatrix, binary=args.bin, threads=args.threads))
    return 0


def _cmd_jmmlu(args: argparse.Namespace) -> int:
    import glob
    from pathlib import Path

    from .eval.mcq import csv_to_jsonl

    files = sorted(glob.glob(str(Path(args.csv_dir) / "**" / "*.csv"), recursive=True))
    if not files:
        print(f"no CSV files under {args.csv_dir}", file=sys.stderr)
        return 1
    Path(args.out).unlink(missing_ok=True)
    n = 0
    for f in files:
        n += csv_to_jsonl(f, args.out, has_header=args.header,
                          question_col=args.q_col, choice_cols=tuple(args.choice_cols), answer_col=args.answer_col)
    print(f"wrote {n} items from {len(files)} files to {args.out}")
    print("check the first item looks right:", Path(args.out).read_text(encoding="utf-8").splitlines()[0][:300])
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    from .surgery import DEFAULT_LAYER_REGEX, prune_checkpoint

    r = prune_checkpoint(args.src, args.dst, args.plan, n_experts=args.n_experts,
                         layer_regex=args.layer_regex or DEFAULT_LAYER_REGEX, dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(r, indent=2))
    return 0


def _cmd_stats_import(args: argparse.Namespace) -> int:
    import numpy as np

    from .profiler.frst import merge_frst

    st, meta = merge_frst(args.frst)
    st.save(args.out)
    print(f"wrote {args.out}: {meta['arch']}, {st.n_layers} MoE layers x {st.n_experts} experts, "
          f"domains {st.domains}, norms={'yes' if meta['with_norms'] else 'no (gate-only REAP)'}")
    for d in st.domains:
        tok = st.tokens[st.domains.index(d)].max()
        f = st.frequency(d)
        used = (f > 0).sum(axis=1)
        print(f"  {d}: {tok:,.0f} tokens; experts ever routed per layer: min {used.min()}, mean {used.mean():.1f}")
    if len(st.domains) > 1:
        print("  routing-distribution overlap between domains (mean over layers, 1 = identical):")
        for i, a in enumerate(st.domains):
            for b in st.domains[i + 1:]:
                ov = np.minimum(st.frequency(a), st.frequency(b)).sum(axis=1).mean()
                print(f"    {a} vs {b}: {ov:.3f}")
    return 0


def _cmd_prune_gguf(args: argparse.Namespace) -> int:
    from .surgery_gguf import prune_gguf

    print(json.dumps(prune_gguf(args.src, args.dst, args.plan), indent=2))
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    import yaml

    from .fit import fit, write_ladder

    if args.ladder:
        targets = [float(x) for x in args.ladder.split(",")]
        rows = write_ladder(targets, args.out_dir, args.arch)
        print(f"{'recipe':<22}{'est. GB':>9}  policy  experts/layer")
        for f, size, pol, keep in rows:
            print(f"{f:<22}{size:>9.1f}  {pol:<6}  {keep}")
        return 0
    r = fit(args.target_gb, args.arch)
    if r is None:
        print(f"nothing fits in {args.target_gb} GB", file=sys.stderr)
        return 1
    d, size = r
    text = yaml.safe_dump(d, sort_keys=False, allow_unicode=True)
    if args.out:
        from pathlib import Path
        Path(args.out).write_text(f"# target {args.target_gb:g} GB -> estimated {size:.1f} GB\n" + text)
        print(f"wrote {args.out} ({size:.1f} GB, {d['experts']['keep']['default']} experts/layer)")
    else:
        print(text)
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    from .eval.agent import run_agent_eval
    from .eval.client import load_profile

    run_agent_eval(load_profile(args.profile), args.out, tasks_path=args.tasks, limit=args.limit,
                   max_steps=args.max_steps, repeats=args.repeats, traces_path=args.traces)
    return 0


def _cmd_tasks_gen(args: argparse.Namespace) -> int:
    from .calib.agent_traces import synthesize_tasks
    from .eval.client import load_profile

    made = synthesize_tasks(load_profile(args.profile), args.n, args.out, seed=args.seed)
    return 0 if made else 1


def _cmd_render_traces(args: argparse.Namespace) -> int:
    from .calib.agent_traces import chat_template_from_gguf, render_traces

    tmpl, bos, eos = None, "", ""
    if args.gguf:
        tmpl, bos, eos = chat_template_from_gguf(args.gguf)
    elif args.template:
        from pathlib import Path
        tmpl = Path(args.template).read_text(encoding="utf-8")
    r = render_traces(args.traces, args.out, tmpl, bos, eos, only_success=not args.include_failed,
                      eval_out=args.eval_out, eval_fraction=args.eval_fraction)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    if tmpl and r["generic_fallback"]:
        print("warning: some transcripts fell back to the generic format; check the template", file=sys.stderr)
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
    s.add_argument("--weights", default="agent=0.6,ja=0.2,code=0.1,en=0.1",
                   help="domain weights for saliency (domains missing from the stats are ignored)")
    s.add_argument("--protect", default="", help='layers kept whole, e.g. "1-2,62-63"')
    s.add_argument("--protect-top-frac", type=float, default=0.05,
                   help="always keep each domain's top fraction of experts per layer")
    s.add_argument("--min-keep", type=int, default=64)
    s.add_argument("--allocation", choices=["uniform", "entropy", "global"], default="entropy")
    s.add_argument("--prior", type=float, default=32.0, help="REAP shrinkage pseudo-count")
    s.add_argument("--criterion", choices=["reap", "mass"], default="reap")
    s.add_argument("--uniform", action="store_true",
                   help="same expert count in every layer (required by stock llama.cpp); ignores --protect")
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

    s = sub.add_parser("quant-args", help="llama-quantize --tensor-type-file + command for a recipe")
    s.add_argument("recipe")
    s.add_argument("--src", default="ergo-bf16.gguf", help="input GGUF (BF16/F16 or MXFP4-converted)")
    s.add_argument("--dst", default="out.gguf")
    s.add_argument("--imatrix", help="importance matrix file (strongly recommended for IQ/Q2 types)")
    s.add_argument("--types-out", default="tensor-types.txt")
    s.add_argument("--bin", default="llama-quantize")
    s.add_argument("--threads", type=int)
    s.set_defaults(fn=_cmd_quant_args)

    s = sub.add_parser("jmmlu", help="convert JMMLU-style CSV files to the MCQ JSONL format")
    s.add_argument("csv_dir")
    s.add_argument("--out", default="data/jmmlu.jsonl")
    s.add_argument("--header", action="store_true", help="CSV files have a header row")
    s.add_argument("--q-col", type=int, default=0)
    s.add_argument("--choice-cols", type=int, nargs="+", default=[1, 2, 3, 4])
    s.add_argument("--answer-col", type=int, default=5)
    s.set_defaults(fn=_cmd_jmmlu)

    s = sub.add_parser("prune", help="drop routed experts from a safetensors checkpoint following a plan")
    s.add_argument("src", help="checkpoint directory (original MXFP4/BF16 or HF format)")
    s.add_argument("dst", help="output directory")
    s.add_argument("--plan", required=True, help="plan JSON from `furoshiki plan`")
    s.add_argument("--n-experts", type=int, default=256)
    s.add_argument("--layer-regex", help="regex with one group capturing the layer id of MoE FFN tensors")
    s.add_argument("--dry-run", action="store_true", help="only report sizes")
    s.set_defaults(fn=_cmd_prune)

    s = sub.add_parser("stats-import", help="convert furoshiki-route-dump output (.frst) to routing stats (.npz)")
    s.add_argument("frst", nargs="+", help="one or more .frst files to merge")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_cmd_stats_import)

    s = sub.add_parser("prune-gguf", help="drop routed experts from a GGUF (uniform plans; stock llama.cpp)")
    s.add_argument("src")
    s.add_argument("dst")
    s.add_argument("--plan", required=True)
    s.set_defaults(fn=_cmd_prune_gguf)

    s = sub.add_parser("fit", help="most faithful recipe for a size budget (or a ladder of budgets)")
    s.add_argument("target_gb", type=float, nargs="?", default=0)
    s.add_argument("--arch", default="ergo-1.0")
    s.add_argument("--out")
    s.add_argument("--ladder", help='comma-separated targets, e.g. "200,164,137,113,96,80,64"')
    s.add_argument("--out-dir", default="recipes/ergo/ladder")
    s.set_defaults(fn=_cmd_fit)

    s = sub.add_parser("agent", help="agentic coding eval: fix small repos with tools until tests pass")
    s.add_argument("--profile", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--tasks", help="tasks YAML/JSONL (default: built-in held-out set)")
    s.add_argument("--limit", type=int)
    s.add_argument("--max-steps", type=int, default=25)
    s.add_argument("--repeats", type=int, default=1, help="run each task N times (sampling variance)")
    s.add_argument("--traces", help="append full transcripts (JSONL) here, e.g. for calibration")
    s.set_defaults(fn=_cmd_agent)

    s = sub.add_parser("agent-tasks-gen", help="have the original model write + validate agent tasks (calibration)")
    s.add_argument("--profile", required=True)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--out", required=True, help="JSONL; appended to, ids deduplicated")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_cmd_tasks_gen)

    s = sub.add_parser("render-traces", help="agent transcripts -> calibration text via the model's chat template")
    s.add_argument("traces")
    s.add_argument("--out", required=True)
    g = s.add_mutually_exclusive_group()
    g.add_argument("--gguf", help="read tokenizer.chat_template from this GGUF")
    g.add_argument("--template", help="jinja chat template file")
    s.add_argument("--include-failed", action="store_true", help="also render unsuccessful transcripts")
    s.add_argument("--eval-out", help="hold out whole transcripts here for KL evaluation (not calibration)")
    s.add_argument("--eval-fraction", type=float, default=0.1)
    s.set_defaults(fn=_cmd_render_traces)

    s = sub.add_parser("calib", help="build a domain-tagged calibration set (ja/code/en)")
    s.add_argument("config", help="mix YAML, e.g. furoshiki/calib/mix-ja-default.yaml")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_cmd_calib)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
