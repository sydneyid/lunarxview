#!/usr/bin/env python3
"""Compare BEV training runs side by side, and keep a log of Kelvins submissions.

Reads every *_run_config.json under the given folders, with the matching
*_val_history.jsonl (honest validation during training), *_metrics.jsonl
(per-source training metrics) and test_diagnostics.json, and writes:

  runs_comparison.md     one table: settings, best validation, where it
                         fails, test-side warning signs, Kelvins score
  runs_curves.png        validation score vs step for every run (matplotlib)

The Kelvins scores come from submissions.csv (created as a template if
missing). Add one line per submission: date, run folder, checkpoint, public
score, panoramas within 100 m, note.

Usage:
  python compare_runs.py /scratch/lunarx/runs/bev /scratch/lunarx/runs/bev_v2 --out /scratch/lunarx/runs
"""
import argparse
import csv
import json
from pathlib import Path

SUB_FIELDS = ["date", "run_folder", "checkpoint", "public_score", "within_100m_public", "note"]


def load_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def worst_bin(breakdown, key):
    b = (breakdown or {}).get(key) or {}
    if not b:
        return ""
    k, v = min(b.items(), key=lambda kv: kv[1]["within_100m"])
    return f"{k}: {100 * v['within_100m']:.0f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+", help="run output folders (bev.py --out)")
    ap.add_argument("--out", default=".", help="where to write the report")
    ap.add_argument("--submissions", help="submissions.csv (default OUT/submissions.csv)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    subs_path = Path(a.submissions or out / "submissions.csv")
    if not subs_path.exists():
        with open(subs_path, "w", newline="") as f:
            csv.writer(f).writerow(SUB_FIELDS)
        print(f"created submission log template {subs_path} - add a line after each Kelvins submission")
    with open(subs_path, newline="") as f:
        subs = list(csv.DictReader(f))

    rows, curves = [], {}
    for folder in a.folders:
        folder = Path(folder)
        for cfg_path in sorted(folder.glob("*_run_config.json")):
            cfg = json.loads(cfg_path.read_text())
            tag = cfg["tag"]
            hist = load_jsonl(folder / f"{tag}_val_history.jsonl")
            met = load_jsonl(folder / f"{tag}_metrics.jsonl")
            best = min(hist, key=lambda h: h["competition_score_per_10000"]) if hist else {}
            last_src = met[-1]["per_source"] if met else {}
            diag_p = folder / "test_diagnostics.json"
            diag = json.loads(diag_p.read_text()) if diag_p.exists() else {}
            sub = [s for s in subs if s.get("run_folder") and Path(s["run_folder"]).name == folder.name]
            args = cfg["args"]
            name = f"{folder.name}/{tag}"
            curves[name] = [(h["step"], h["competition_score_per_10000"]) for h in hist]
            rows.append(
                {
                    "run": name,
                    "started": cfg.get("started", ""),
                    "init": Path(cfg["init_checkpoint"]).name if cfg.get("init_checkpoint") else "-",
                    "sources": ", ".join(f"{s['name']}({s['panoramas']},w{s['weight']:.2f})" for s in cfg["sources"]),
                    "steps / lr": f"{args.get('steps')} / {args.get('lr')}",
                    "map_aug": args.get("map_aug"),
                    "best val score": f"{best['competition_score_per_10000']:.0f} @ {best['step']}" if best else "-",
                    "val <=5m / <=100m": f"{100 * best['within_5m']:.0f}% / {100 * best['within_100m']:.0f}%" if best else "-",
                    "weakest lighting bin": worst_bin(best.get("breakdown"), "by_lit_strength"),
                    "weakest edge-distance bin": worst_bin(best.get("breakdown"), "by_distance_to_map_edge_m"),
                    "last train loss by source": ", ".join(f"{n}:{v['loss']:.2f}" for n, v in last_src.items()),
                    "test margin p50 (val p50)": f"{diag.get('margin_quantiles', {}).get('p50', '-')} ({diag.get('validation_margin_quantiles', {}).get('p50', '-')})",
                    "test hubs": diag.get("positions_shared_by_3plus_panoramas", "-"),
                    "Kelvins score": "; ".join(f"{s['public_score']} ({s['date']})" for s in sub) or "-",
                }
            )
    if not rows:
        print("no *_run_config.json found (runs started before reporting was added are not listed)")
        return
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (out / "runs_comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 5))
        for name, pts in curves.items():
            if pts:
                ax.plot(*zip(*pts), marker="o", label=name)
        ax.set_xlabel("training step")
        ax.set_ylabel("honest validation score (lower is better)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "runs_curves.png", dpi=120)
        print(f"wrote {out / 'runs_curves.png'}")
    except ImportError:
        print("matplotlib not installed: skipped curves plot")
    print(f"wrote {out / 'runs_comparison.md'}")


if __name__ == "__main__":
    main()
