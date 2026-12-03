"""Turn one results folder (server or laptop) into plottable insights and an index. CPU only.

    python eval3/insights.py                                   # results/ (server copy)
    EVAL3_RESULTS=results_laptop python eval3/insights.py      # laptop run
    python eval3/insights.py --size 512 --quality ladder_512
Runs the existing reports (ablation_report, amdahl, roofline_report; each may fail on missing data, which is listed, not hidden) and adds:
  pareto_<size>.png      step time (CUDA Graph, median over repeats since CLEAN_SINCE) vs mean LPIPS to bf16, one point per variant that has
                         both a step-time config (profiling/configs.sh) and a quality row; the noise-floor band is drawn if a noise-floor
                         run exists (bf16 compiled vs eager)
  kernel_isolation.png   quantize time per backend and shape (torchao eager/compiled vs ours), from kernel_isolation.json
  attention.png          attention microbenchmark TFLOP/s per backend and shape, from attention_backends.jsonl
Writes $RESULTS/eval3/INSIGHTS.md: what each figure shows, the generated numbers behind it, and the source file of every number.
"""
import argparse
import json
import pathlib
import statistics
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import RESULTS  # noqa: E402

E3 = RESULTS / "eval3"


def plt_mod():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def config_variants():
    """config name -> variant string, from profiling/configs.sh (the single definition)."""
    lists = "$EVAL3_LADDER $EVAL3_LOO $EVAL3_STATIC $EVAL3_ATTN $EVAL3_HEAD $EVAL3_XGPU $EVAL3_LEVERS $EVAL3_COMBOS $EVAL3_KEY"
    out = subprocess.run(["bash", "-c", f"source profiling/configs.sh; for c in {lists}; do echo \"$c $(cfg_args $c)\"; done"],
                         cwd=ROOT, capture_output=True, text=True).stdout
    m = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "--variant":
            m[parts[0]] = parts[2]
        elif len(parts) >= 3 and parts[1] == "--mode" and parts[2] == "stock" and "--compile" in parts:
            m[parts[0]] = "stock+compile"
    return m


def step_medians():
    f = E3 / "CLEAN_SINCE"
    since = f.read_text().strip() if f.exists() else "2000"
    p = RESULTS / "step_target.jsonl"
    by = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("time", "") >= since and "graph_ms" in r and r.get("config"):
                    by.setdefault((r["config"], r["size"]), []).append(r["graph_ms"]["median"])
    return {k: (statistics.median(v), len(v)) for k, v in by.items()}, since


def quality_means(tag):
    p = E3 / "quality" / tag / "summary.json"
    if not p.exists():
        return {}
    s = json.loads(p.read_text())["summary"]
    return {n: v["lpips"] for n, v in s.items()}  # (mean, lo, hi)


def short(v):
    return (v.replace("module+be=cuda_swizzled", "ours").replace("module+be=triton", "ours(triton)").replace("+compile", "")
             .replace("+concat", "+cat").replace("+selective", "+sel"))


def pareto(size, tag, L):
    cv = config_variants()
    steps, since = step_medians()
    q = quality_means(tag)
    nf = quality_means(f"noise_floor_{size}")
    pts = []
    for cfg, var in cv.items():
        key = var if var in q else var.replace("+compile", "") if var.replace("+compile", "") in q else None
        if key and (cfg, size) in steps:
            ms, n = steps[(cfg, size)]
            pts.append((short(var), ms, n, *q[key]))
    if "stock" in q and ("stock_compile", size) in steps:
        ms, n = steps[("stock_compile", size)]
        pts.append(("stock NVFP4", ms, n, *q["stock"]))
    pts = sorted(set(pts), key=lambda p: p[1])
    if not pts:
        L.append(f"- pareto_{size}.png: not drawn (no variant has both step rows at {size} px and quality rows in '{tag}').")
        return
    plt = plt_mod()
    fig, ax = plt.subplots(figsize=(10, 6))
    if "bf16+compile" in nf:
        m, lo, hi = nf["bf16+compile"]
        ax.axhspan(lo, hi, color="#2ca02c", alpha=0.15, label=f"noise floor: bf16 compiled vs eager ({m:.3f})")
    if "fp8+compile" in nf:
        ax.axhline(nf["fp8+compile"][0], color="#ff7f0e", ls="--", lw=1, label=f"fp8 compiled ({nf['fp8+compile'][0]:.3f})")
    for name, ms, n, m, lo, hi in pts:
        ax.errorbar(ms, m, yerr=[[m - lo], [hi - m]], fmt="o", capsize=3)
        ax.annotate(name, (ms, m), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel(f"step time at {size} px, ms (CUDA Graph, median)")
    ax.set_ylabel("LPIPS to bf16 eager, mean [95% CI] (lower is better)")
    ax.set_title(f"Speed vs quality, PixArt-Sigma {size} px (quality tag {tag})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(E3 / f"pareto_{size}.png", dpi=140)
    plt.close(fig)
    L += [f"### pareto_{size}.png: speed vs quality\n", f"Step rows since {since} (`step_target.jsonl`), quality from `eval3/quality/{tag}/summary.json`.\n",
          "| variant | step ms (repeats) | LPIPS [95% CI] |", "|---|---|---|"]
    L += [f"| {n} | {ms:.2f} ({k}) | {m:.3f} [{lo:.3f}, {hi:.3f}] |" for n, ms, k, m, lo, hi in pts]
    L.append("")


def kernel_chart(L):
    p = E3 / "kernel_isolation.json"
    if not p.exists():
        L.append("- kernel_isolation.png: not drawn (no kernel_isolation.json).")
        return
    d = json.loads(p.read_text())
    rows = [r for r in d["rows"] if "quant_us" in r]
    shapes = list(dict.fromkeys(r["shape"] for r in rows))
    bes = list(dict.fromkeys(r["backend"] for r in rows))
    plt = plt_mod()
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.8 / max(len(bes), 1)
    for j, b in enumerate(bes):
        ys = [next((r["quant_us"] for r in rows if r["shape"] == s and r["backend"] == b), 0) for s in shapes]
        ax.bar([i + j * w for i in range(len(shapes))], ys, w, label=b)
    ax.set_xticks([i + w * (len(bes) - 1) / 2 for i in range(len(shapes))])
    ax.set_xticklabels(shapes, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("microseconds per quantize call (CUDA Graph)")
    ax.set_title(f"Activation quantize kernel alone; copy roof {d.get('copy_roof_gbs') or 0:.0f} GB/s")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(E3 / "kernel_isolation.png", dpi=140)
    plt.close(fig)
    L += ["### kernel_isolation.png: the quantize kernel itself\n", "Source `eval3/kernel_isolation.json`. Speed-up of ours_cuda over torchao_compiled per shape:\n"]
    for s in shapes:
        a = next((r for r in rows if r["shape"] == s and r["backend"] == "torchao_compiled"), None)
        b = next((r for r in rows if r["shape"] == s and r["backend"] == "ours_cuda"), None)
        if a and b:
            L.append(f"- {s}: {a['quant_us']:.1f} -> {b['quant_us']:.1f} us ({a['quant_us'] / b['quant_us']:.2f}x), ours at "
                     f"{b['quant_gbs']:.0f} GB/s; bit-exact {b['bit_exact']}")
    L.append(f"- not bit-exact: {d['not_bit_exact'] or 'none'}\n")


def attention_chart(L):
    p = RESULTS / "attention_backends.jsonl"
    if not p.exists():
        L.append("- attention.png: not drawn (no attention_backends.jsonl).")
        return
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    last = {}
    for r in rows:  # the newest row per (shape, backend)
        last[(r.get("shape"), r.get("backend"))] = r
    rows = [r for r in last.values() if r.get("tflops") and r.get("tflops") == r.get("tflops")]
    shapes = list(dict.fromkeys(r["shape"] for r in rows))
    bes = list(dict.fromkeys(r["backend"] for r in rows))
    if not rows:
        L.append("- attention.png: not drawn (no successful rows).")
        return
    plt = plt_mod()
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.8 / len(bes)
    for j, b in enumerate(bes):
        ys = [next((r["tflops"] for r in rows if r["shape"] == s and r["backend"] == b), 0) for s in shapes]
        ax.bar([i + j * w for i in range(len(shapes))], ys, w, label=b)
    ax.set_xticks([i + w * (len(bes) - 1) / 2 for i in range(len(shapes))])
    ax.set_xticklabels(shapes, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("TFLOP/s")
    ax.set_title("Attention kernels at the real shapes (rel L2 vs fp32 in attention_backends.md)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(E3 / "attention.png", dpi=140)
    plt.close(fig)
    L.append("### attention.png: attention backends\n\nSource `attention_backends.jsonl` (newest row per shape and backend).\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=None, help="Pareto size (default: SIZE_Q env or 512)")
    ap.add_argument("--quality", default=None, help="quality tag (default ladder_<size>)")
    ap.add_argument("--sizes", default=None, help="sizes for the ablation report (default: STEP_SIZES env or '512 1024')")
    a = ap.parse_args()
    import os
    size = a.size or int(os.environ.get("SIZE_Q", "512"))
    tag = a.quality or f"ladder_{size}{os.environ.get('TAG_SFX', '')}"
    sizes = a.sizes or os.environ.get("STEP_SIZES", "512 1024")
    E3.mkdir(parents=True, exist_ok=True)
    meta = json.loads((E3 / "env_meta.json").read_text()) if (E3 / "env_meta.json").exists() else {}
    L = [f"# Insights from `{RESULTS.name}`\n", f"GPU: {meta.get('gpu', '?')}, commit {str(meta.get('sha', '?'))[:10]}, torch {meta.get('torch', '?')}. "
         "Every number below comes from the named file; nothing is typed by hand.\n", "## Reports\n"]
    for name, cmd in (("ablation (waterfall_<size>.png, report.md)", ["eval3/ablation_report.py", "--sizes", sizes, "--min-reps", "2", "--quality", tag]),
                      ("amdahl (amdahl_pixart_sigma.png)", ["eval3/amdahl.py"]), ("roofline (roofline_*.png, report.md)", ["eval3/roofline_report.py"])):
        r = subprocess.run([sys.executable] + cmd, cwd=ROOT, capture_output=True, text=True)
        L.append(f"- {name}: {'ok' if r.returncode == 0 else 'problems: ' + ' / '.join((r.stdout + r.stderr).strip().splitlines()[-2:])}")
    L.append("\n## Figures\n")
    for fn in (lambda: pareto(size, tag, L), lambda: kernel_chart(L), lambda: attention_chart(L)):
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (one broken figure must not lose the others)
            L.append(f"- figure failed: {type(e).__name__}: {str(e)[:160]}")
    figs = sorted(p.relative_to(E3) for p in E3.rglob("*.png") if "images" not in p.parts)
    L += ["\n## All figures in this folder\n", *[f"- `{f}`" for f in figs]]
    (E3 / "INSIGHTS.md").write_text("\n".join(L) + "\n")
    print("wrote", E3 / "INSIGHTS.md", f"({len(figs)} figures)")


if __name__ == "__main__":
    main()
