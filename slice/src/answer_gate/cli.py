"""Command line.

    gate ask "How long do I have to respond?" --region Northvale
    gate ingest                      # what the weekly update would report to staff
    gate eval --split test           # safety, usefulness and retrieval metrics
    gate eval --check                # fail (exit 1) if safety or usefulness regressed vs baseline
    gate eval --variants             # same eval with the reranker off, and with no models at all
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_DATE = date(2026, 12, 12)  # fixed so results are reproducible; review dates are judged against it


def _build(args, reranker=True, embedder=None):
    from . import build_gate

    today = date.fromisoformat(args.today) if args.today else EVAL_DATE
    return build_gate(args.kb, today=today, embedder=embedder, reranker=reranker, policy_path=args.policy)


def cmd_ask(args) -> int:
    gate, _ = _build(args)
    d = gate.decide(args.question, args.region)
    if args.json:
        print(json.dumps(d.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"[{d.action.value.upper()}] reasons={d.reasons} flags={d.flags}\n")
        print(d.message)
        if d.alerts:
            print("\n(staff only) " + "\n(staff only) ".join(d.alerts))
    return 0


def cmd_ingest(args) -> int:
    """What the weekly update would report to the content owners."""
    gate, report = _build(args, reranker=None)
    print(report.as_text())
    if gate.disputes:
        print(f"- conflicting facts ({len(gate.disputes)}): these chunks are treated as disputed until fixed")
        for d in gate.disputes:
            print(f"    {d.describe()}")
    return 0


def _print_table(title: str, rows: dict[str, dict]) -> None:
    """Metrics down the side, configurations across the top."""
    print(f"\n{title}")
    names = list(rows)
    keys = list(next(iter(rows.values())).keys())
    print(f"  {'':<22}" + "".join(f"{n:>15}" for n in names))
    for k in keys:
        print(f"  {k:<22}" + "".join(f"{rows[n].get(k)!s:>15}" for n in names))


def cmd_eval(args) -> int:
    from .embed import BrokenEmbedder
    from .evaluate import (
        gate_metrics,
        load_questions,
        regression_check,
        retrieval_eval,
        run_gate_eval,
        write_report,
    )

    questions = load_questions(args.questions, args.split)
    gate, report = _build(args)
    results = run_gate_eval(gate, questions)
    metrics = gate_metrics(results, questions)
    sections: dict = {"split": args.split, "gate": metrics}

    print(f"Split: {args.split} ({len(questions)} questions)")
    _print_table("Gate", {"full": metrics})
    failures = [r for r in results if not r.ok]
    if failures:
        print("\nProblems:")
        for r in failures:
            print(f"  {r.id:<5} expected {'/'.join(r.expect):<15} got {r.got:<8} {', '.join(r.problems)}  cited={r.cited}")
    sections["problems"] = {r.id: r.problems for r in failures}

    if args.variants:
        variants = {}
        g2, _ = _build(args, reranker=None, embedder=gate.index.embedder)
        variants["no_reranker"] = gate_metrics(run_gate_eval(g2, questions), questions)
        g3, _ = _build(args, reranker=None, embedder=BrokenEmbedder())
        variants["lexical_only"] = gate_metrics(run_gate_eval(g3, questions), questions)
        _print_table("Degraded modes (what happens when a model is down)", {"full": metrics, **variants})
        sections["variants"] = variants

    if not args.no_retrieval:
        ret = retrieval_eval(gate, questions)
        _print_table("Retrieval (document level)", ret)
        sections["retrieval"] = ret

    out = ROOT / "eval" / "out" / f"report-{args.split}.json"
    write_report(out, sections)
    print(f"\nFull report: {out}")

    baseline_path = ROOT / "eval" / f"baseline-{args.split}.json"
    if args.write_baseline:
        baseline_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Baseline written: {baseline_path}")
    if args.check:
        if not baseline_path.exists():
            print("No baseline to check against; run with --write-baseline first.")
            return 1
        fails = regression_check(metrics, json.loads(baseline_path.read_text()))
        if fails:
            print("\nREGRESSION CHECK FAILED:\n  " + "\n  ".join(fails))
            return 1
        print("\nRegression check passed.")
    return 0


def cmd_calibrate(args) -> int:
    from .evaluate import calibrate, load_questions

    questions = load_questions(args.questions, "dev")
    gate, _ = _build(args)
    rows, best = calibrate(gate, questions)
    print(f"Calibration on dev ({len(questions)} questions). Rule: no unsafe answers, no forbidden")
    print("citations, no wrong deadlines; then highest accuracy; ties go to the more cautious setting.\n")
    cols = list(rows[0].keys())
    print("  " + "".join(f"{c:>14}" for c in cols))
    for r in rows:
        mark = "  <- chosen" if r is best else ""
        print("  " + "".join(f"{r[c]!s:>14}" for c in cols) + mark)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.ERROR)
    p = argparse.ArgumentParser(prog="gate", description="Answer-or-abstain gate")
    p.add_argument("--kb", default=str(ROOT / "kb"), help="knowledge base folder")
    p.add_argument("--policy", default=None, help="policy.yaml to use instead of the built-in one")
    p.add_argument("--today", default=None, help="date used to judge review-by dates (default 2026-12-12)")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="ask one question")
    a.add_argument("question")
    a.add_argument("--region", default=None)
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_ask)

    i = sub.add_parser("ingest", help="print the ingest report")
    i.set_defaults(func=cmd_ingest)

    e = sub.add_parser("eval", help="run the evaluation")
    e.add_argument("--questions", default=str(ROOT / "eval" / "questions.yaml"))
    e.add_argument("--split", choices=["dev", "test", "holdout2", "regression", "all"], default="all")
    e.add_argument("--check", action="store_true", help="fail if metrics regressed against the baseline")
    e.add_argument("--write-baseline", action="store_true")
    e.add_argument("--variants", action="store_true", help="also run with models switched off")
    e.add_argument("--no-retrieval", action="store_true")
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("calibrate", help="sweep reranker thresholds on the dev split")
    c.add_argument("--questions", default=str(ROOT / "eval" / "questions.yaml"))
    c.set_defaults(func=cmd_calibrate)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
