#!/usr/bin/env python3
"""
gpu_log.py  —  query and manage the GPU onboarding log (gpu_onboard_log.csv)

Subcommands
-----------
  runs    List all test runs with a per-run summary table.
  cards   List each unique GPU (by UUID) showing its latest result.
  report  Reproduce a formatted text report for a complete run.
  history Show every recorded test for one card.
  delete  Remove rows: 'delete run <id>' or 'delete gpu <uuid>'.
  clean   Keep only the most-recent test row per GPU.

Filtering flags (runs / cards)
-------------------------------
  -p / --passed      Only passing runs/cards
  -f / --failed      Only failing runs/cards
  --arch  NAME       Architecture name: pascal, turing, ampere, ada, maxwell …
  --vram  EXPR       VRAM in MiB: exact (8192), comparison (>=8192),
                     or range (4096-16384)

Global flags
------------
  --log  PATH        CSV log file  (default: gpu_onboard_log.csv)
  -y / --yes         Skip confirmation prompts on destructive operations

Examples
--------
  gpu_log.py runs
  gpu_log.py runs --failed
  gpu_log.py runs --arch turing --vram >=8192
  gpu_log.py cards --passed
  gpu_log.py cards --arch ada
  gpu_log.py report 20260416_005218
  gpu_log.py history GPU-34c746a6
  gpu_log.py delete run 20260415_144454
  gpu_log.py delete gpu GPU-34c746a6
  gpu_log.py clean
  gpu_log.py clean GPU-34c746a6 -y
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_LOG = "gpu_onboard_log.csv"

# Compute capability → microarchitecture name
ARCH_MAP = {
    "5.0": "Maxwell", "5.1": "Maxwell", "5.2": "Maxwell", "5.3": "Maxwell",
    "6.0": "Pascal",  "6.1": "Pascal",  "6.2": "Pascal",
    "7.0": "Volta",   "7.2": "Xavier",
    "7.5": "Turing",
    "8.0": "Ampere",  "8.6": "Ampere",  "8.7": "Ampere",
    "8.9": "Ada",
    "9.0": "Hopper",
    "10.0": "Blackwell",
}


def arch_for(compute_cap):
    return ARCH_MAP.get(str(compute_cap).strip(), f"CC{compute_cap}")


# ── CSV helpers ───────────────────────────────────────────────────────────────

def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    if not rows:
        # Preserve header even when all rows deleted
        Path(path).write_text("")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def match_uuid(rows, prefix):
    """Return rows whose UUID starts with prefix (case-insensitive)."""
    prefix = prefix.lower()
    return [r for r in rows if r.get("uuid", "").lower().startswith(prefix)]


# ── Filtering ─────────────────────────────────────────────────────────────────

def parse_vram_expr(expr):
    """
    Parse a VRAM filter expression into a callable (mib: int) -> bool.
    Accepts: "8192", ">=8192", ">8192", "<=8192", "<8192", "4096-16384"
    """
    expr = expr.strip()
    m = re.match(r'^(>=|>|<=|<)(\d+)$', expr)
    if m:
        op, val = m.group(1), int(m.group(2))
        return {">=": lambda x: x >= val, ">":  lambda x: x > val,
                "<=": lambda x: x <= val, "<":  lambda x: x < val}[op]
    m = re.match(r'^(\d+)-(\d+)$', expr)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        return lambda x: lo <= x <= hi
    m = re.match(r'^(\d+)$', expr)
    if m:
        val = int(m.group(1))
        return lambda x: x == val
    raise SystemExit(f"Cannot parse --vram expression: {expr!r}\n"
                     "  Use: 8192  or  >=8192  or  4096-16384")


def filter_rows(rows, *, passed=False, failed=False, arch=None, vram=None, name=None):
    out = rows
    if passed:
        out = [r for r in out if r.get("overall") == "PASS"]
    if failed:
        out = [r for r in out if r.get("overall") == "FAIL"]
    if arch:
        arch_lower = arch.lower()
        out = [r for r in out
               if arch_for(r.get("compute_cap", "")).lower().startswith(arch_lower)]
    if vram:
        pred = parse_vram_expr(vram)
        out = [r for r in out
               if r.get("vram_mib") and pred(int(r["vram_mib"]))]
    if name:
        try:
            pat = re.compile(name, re.IGNORECASE)
        except re.error as e:
            raise SystemExit(f"Invalid --name pattern: {e}")
        out = [r for r in out if pat.search(r.get("gpu_name", ""))]
    return out


# ── UI helpers ────────────────────────────────────────────────────────────────

def confirm(prompt):
    try:
        return input(f"{prompt} [y/N] ").strip().lower() == "y"
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def fmt(value, suffix=""):
    """Format a CSV field for display, returning '—' for empty/N/A."""
    s = str(value).strip()
    if not s or s in ("N/A", "[N/A]"):
        return "—"
    return s + suffix


# ── Subcommands ───────────────────────────────────────────────────────────────

def cmd_runs(args, rows):
    """List all test runs, one summary line per run."""
    by_run = defaultdict(list)
    for r in rows:
        by_run[r["timestamp"]].append(r)

    result_runs = []
    for ts, run_rows in sorted(by_run.items()):
        # --passed: every GPU in the run must have passed
        if args.passed and any(r.get("overall") != "PASS" for r in run_rows):
            continue
        # --failed: at least one GPU must have failed
        if args.failed and all(r.get("overall") == "PASS" for r in run_rows):
            continue
        # --arch / --vram / --name: run is shown if at least one GPU in it matches
        if args.arch or args.vram or args.name:
            if not filter_rows(run_rows, arch=args.arch, vram=args.vram, name=args.name):
                continue
        result_runs.append((ts, run_rows))

    if not result_runs:
        print("No runs match the given filters.")
        return

    print(f"\n  {'Run ID':<20} {'Host':<12} {'GPUs':>4}  {'Pass':>4}  {'Fail':>4}  Result")
    print(f"  {'─'*20} {'─'*12} {'─'*4}  {'─'*4}  {'─'*4}  {'─'*6}")
    for ts, run_rows in result_runs:
        host    = (run_rows[0].get("hostname") or "")[:12]
        n       = len(run_rows)
        n_pass  = sum(1 for r in run_rows if r.get("overall") == "PASS")
        n_fail  = n - n_pass
        verdict = "PASS" if n_fail == 0 else "FAIL"
        print(f"  {ts:<20} {host:<12} {n:>4}  {n_pass:>4}  {n_fail:>4}  {verdict}")
    print()


def cmd_cards(args, rows):
    """List unique GPUs showing their latest test result."""
    # Keep only the latest row per UUID
    latest = {}
    for r in rows:
        uuid = r.get("uuid", "")
        if uuid not in latest or r["timestamp"] > latest[uuid]["timestamp"]:
            latest[uuid] = r

    cards = filter_rows(
        list(latest.values()),
        passed=args.passed, failed=args.failed,
        arch=args.arch, vram=args.vram, name=args.name,
    )
    if not cards:
        print("No cards match the given filters.")
        return

    cards.sort(key=lambda r: (r.get("gpu_name", ""), r.get("uuid", "")))

    print(f"\n  {'Name':<32} {'VRAM':>6}  {'Arch':<10} {'CC':<5} {'Latest run':<20} {'Result'}  UUID")
    print(f"  {'─'*32} {'─'*6}  {'─'*10} {'─'*5} {'─'*20} {'─'*6}  {'─'*24}")
    for r in cards:
        name    = (r.get("gpu_name") or "")[:32]
        vram    = r.get("vram_mib", "")
        cc      = r.get("compute_cap", "")
        arch    = arch_for(cc)[:10]
        ts      = r.get("timestamp", "")
        verdict = r.get("overall", "")
        uuid    = (r.get("uuid") or "")[:24]
        print(f"  {name:<32} {vram:>6}  {arch:<10} {cc:<5} {ts:<20} {verdict:<6}  {uuid}")
    print()


def cmd_report(args, rows):
    """Reproduce a formatted text report for a run from CSV data."""
    run_rows = [r for r in rows if r.get("timestamp") == args.run_id]
    if not run_rows:
        sys.exit(f"No rows found for run: {args.run_id}")

    sep  = "=" * 62
    dash = "─" * 58
    ts   = run_rows[0].get("timestamp", "")

    print(sep)
    print("  NVIDIA GPU Onboarding Report")
    print(f"  Run ID : {ts}")
    print(sep)

    # Machine info (only present for runs recorded with new schema)
    host    = run_rows[0].get("hostname", "")
    os_     = run_rows[0].get("os", "")
    kernel  = run_rows[0].get("kernel", "")
    cpu     = run_rows[0].get("cpu", "")
    ram     = run_rows[0].get("ram_gib", "")
    print()
    print("  TEST MACHINE")
    print("  " + dash)
    print(f"  Hostname : {fmt(host)}")
    if os_:     print(f"  OS       : {fmt(os_)}")
    if kernel:  print(f"  Kernel   : {fmt(kernel)}")
    if cpu:     print(f"  CPU      : {fmt(cpu)}")
    if ram:     print(f"  RAM      : {fmt(ram)}")

    for i, r in enumerate(run_rows):
        print()
        print(f"  GPU {i} — {r.get('gpu_name', '')}")
        print("  " + dash)
        print(f"  VRAM            : {fmt(r.get('vram_mib'))} MiB")
        print(f"  Driver          : {fmt(r.get('driver'))}")
        print(f"  VBIOS           : {fmt(r.get('vbios'))}")
        print(f"  UUID            : {fmt(r.get('uuid'))}")
        serial = r.get("serial", "")
        if serial and serial not in ("", "[N/A]", "N/A"):
            print(f"  Serial          : {serial}")
        print(f"  PCIe (running)  : {fmt(r.get('pcie_running'))}  "
              f"(~{fmt(r.get('pcie_bw_gbps'))} GB/s)")
        print(f"  PCIe (card max) : {fmt(r.get('pcie_card_max'))}")
        cc = r.get("compute_cap", "")
        print(f"  Compute cap     : {fmt(cc)}  ({arch_for(cc)})")
        print(f"  Idle temp       : {fmt(r.get('idle_temp_c'))} °C")
        print(f"  Idle fan        : {fmt(r.get('idle_fan_pct'))} %")
        print(f"  Idle power      : {fmt(r.get('idle_power_w'))} W  "
              f"(limit {fmt(r.get('power_limit_w'))} W)")
        print(f"  ECC corrected   : {fmt(r.get('ecc_corrected'))}")
        print(f"  ECC uncorrected : {fmt(r.get('ecc_uncorrected'))}")

        mem_r    = r.get("memtest", "")
        mem_mib  = r.get("vram_tested_mib", "")
        vram_mib = r.get("vram_mib", "")
        if mem_mib:
            print(f"  VRAM test       : {fmt(mem_r)}  ({mem_mib}/{vram_mib} MiB tested)")
        else:
            print(f"  VRAM test       : {fmt(mem_r)}")

        stress_r = r.get("stress_result", "")
        dur      = r.get("stress_duration_s", "")
        print(f"  Stress test     : {fmt(stress_r)}" + (f"  ({dur}s)" if dur else ""))

        # Stress stats — show only when data is present
        stats = [
            ("Temp (°C)",   "peak_temp_c",         "stress_avg_temp_c",  "stress_min_temp_c"),
            ("Fan (%)",     "peak_fan_pct",         "stress_avg_fan_pct", "stress_min_fan_pct"),
            ("Power (W)",   "peak_power_w",         "stress_avg_power_w", "stress_min_power_w"),
            ("Util (%)",    "stress_peak_util_pct", "stress_avg_util_pct", ""),
            ("Clock (MHz)", "stress_peak_clock_mhz","stress_avg_clock_mhz", ""),
        ]
        for label, peak_k, avg_k, min_k in stats:
            peak = r.get(peak_k, "")
            avg  = r.get(avg_k, "")
            min_ = r.get(min_k, "") if min_k else ""
            if peak:
                parts = []
                if min_:  parts.append(f"min={min_}")
                if avg:   parts.append(f"avg={avg}")
                parts.append(f"max={peak}")
                print(f"  {label:<16}: {' '.join(parts)}")

        print(f"  Max gfx clock   : {fmt(r.get('max_graphics_mhz'))} MHz  (spec)")
        print(f"  Max mem clock   : {fmt(r.get('max_memory_mhz'))} MHz  (spec)")

        bw_avg  = r.get("vram_bw_avg_gbps", "")
        bw_peak = r.get("vram_bw_peak_gbps", "")
        bw_eff  = r.get("vram_bw_eff_pct", "")
        ref_bw  = r.get("ref_bw_gbps", "")
        if bw_avg:
            print(f"  VRAM bandwidth  : {bw_avg} GB/s avg  / {bw_peak} GB/s peak")
        if ref_bw:
            print(f"  Ref BW (spec)   : {ref_bw} GB/s  → achieved {bw_eff}%")

        fp32_avg  = r.get("fp32_avg_tflops", "")
        fp32_peak = r.get("fp32_peak_tflops", "")
        ref_fp32  = r.get("ref_fp32_tflops", "")
        if fp32_avg:
            print(f"  FP32 TFLOPS     : {fp32_avg} avg  / {fp32_peak} peak")
        if ref_fp32:
            try:
                achieved = round(float(fp32_avg) / float(ref_fp32) * 100, 1)
                print(f"  Ref FP32 (spec) : {ref_fp32} TFLOPS  → achieved {achieved}%")
            except (ValueError, ZeroDivisionError):
                print(f"  Ref FP32 (spec) : {ref_fp32} TFLOPS")

        fp16_avg  = r.get("fp16_avg_tflops", "")
        fp16_peak = r.get("fp16_peak_tflops", "")
        if fp16_avg:
            print(f"  FP16 TFLOPS     : {fp16_avg} avg  / {fp16_peak} peak")

        h2d = r.get("pcie_h2d_gbps", "")
        d2h = r.get("pcie_d2h_gbps", "")
        if h2d:
            print(f"  PCIe H→D        : {h2d} GB/s")
            print(f"  PCIe D→H        : {d2h} GB/s")

        ref_tdp = r.get("ref_tdp_w", "")
        if ref_tdp:
            print(f"  Ref TDP (spec)  : {ref_tdp} W")

        verdict = r.get("overall", "")
        print(f"  OVERALL         : {verdict}")
        issues = r.get("issues", "").strip()
        if issues:
            for iss in issues.split(";"):
                iss = iss.strip()
                if iss:
                    print(f"    ! {iss}")

    print()
    print(sep)
    print()


def cmd_history(args, rows):
    """Show all test results across runs for one card."""
    matched = match_uuid(rows, args.uuid_prefix)
    if not matched:
        sys.exit(f"No card found matching UUID prefix: {args.uuid_prefix!r}")

    latest = max(matched, key=lambda r: r["timestamp"])
    cc = latest.get("compute_cap", "")
    print(f"\n  Card  : {latest.get('gpu_name', '')}")
    print(f"  UUID  : {latest.get('uuid', '')}")
    print(f"  VRAM  : {latest.get('vram_mib', '')} MiB  |  "
          f"Arch : {arch_for(cc)}  |  CC : {cc}")
    print()
    print(f"  {'Run ID':<20} {'VRAM BW':>8}  {'FP32':>6}  {'Temp°C':>6}  {'Result'}  Issues")
    print(f"  {'─'*20} {'─'*8}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*40}")
    for r in sorted(matched, key=lambda r: r["timestamp"]):
        ts      = r.get("timestamp", "")
        bw      = r.get("vram_bw_avg_gbps", "—")
        fp32    = r.get("fp32_avg_tflops", "—")
        temp    = r.get("peak_temp_c", "—")
        verdict = r.get("overall", "")
        issues  = r.get("issues", "").strip()
        print(f"  {ts:<20} {bw:>8}  {fp32:>6}  {temp:>6}  {verdict:<6}  {issues}")
    print()


def cmd_delete(args, rows):
    """Delete all rows for a run or a GPU."""
    if args.target == "run":
        to_remove = [r for r in rows if r.get("timestamp") == args.id]
        remaining = [r for r in rows if r.get("timestamp") != args.id]
        desc = f"run  {args.id}"
    else:  # gpu
        matched_uuids = {r["uuid"] for r in match_uuid(rows, args.id)}
        if not matched_uuids:
            sys.exit(f"No GPU found matching UUID prefix: {args.id!r}")
        to_remove = [r for r in rows if r.get("uuid") in matched_uuids]
        remaining = [r for r in rows if r.get("uuid") not in matched_uuids]
        desc = f"GPU  {args.id}"

    if not to_remove:
        print(f"No rows found for {desc}.")
        return

    print(f"\n  Will delete {len(to_remove)} row(s) for {desc}:")
    for r in to_remove:
        print(f"    {r.get('timestamp','')}  "
              f"{(r.get('gpu_name') or '')[:30]}  "
              f"{(r.get('uuid') or '')[:24]}  "
              f"{r.get('overall','')}")

    if not args.yes and not confirm(f"\n  Delete {len(to_remove)} row(s)?"):
        print("  Aborted.")
        return

    save_csv(args.log, remaining)
    print(f"  Done — removed {len(to_remove)} row(s), {len(remaining)} remaining.")
    print()


def cmd_clean(args, rows):
    """Keep only the latest test row per GPU (optionally scoped to one GPU)."""
    if args.uuid_prefix:
        scope_uuids = {r["uuid"] for r in match_uuid(rows, args.uuid_prefix)}
        if not scope_uuids:
            sys.exit(f"No GPU found matching UUID prefix: {args.uuid_prefix!r}")
    else:
        scope_uuids = None  # all GPUs

    # Find the latest timestamp for each UUID within scope
    latest_ts: dict[str, str] = {}
    for r in rows:
        uuid = r.get("uuid", "")
        if scope_uuids is not None and uuid not in scope_uuids:
            continue
        if uuid not in latest_ts or r["timestamp"] > latest_ts[uuid]:
            latest_ts[uuid] = r["timestamp"]

    def should_keep(r):
        uuid = r.get("uuid", "")
        if scope_uuids is not None and uuid not in scope_uuids:
            return True  # outside scope — always keep
        return r.get("timestamp") == latest_ts.get(uuid)

    to_remove = [r for r in rows if not should_keep(r)]
    remaining = [r for r in rows if should_keep(r)]

    if not to_remove:
        print("  Nothing to clean — each GPU already has at most one row in scope.")
        return

    # Summarise what will be removed, grouped by UUID
    by_uuid: dict[str, list] = defaultdict(list)
    for r in to_remove:
        by_uuid[r["uuid"]].append(r["timestamp"])

    print(f"\n  Will remove {len(to_remove)} older row(s), keeping latest per GPU:")
    for uuid, timestamps in sorted(by_uuid.items()):
        name = next((r["gpu_name"] for r in to_remove if r["uuid"] == uuid), "")
        kept = latest_ts.get(uuid, "?")
        print(f"    {uuid[:24]}  {name[:30]}")
        print(f"      removing : {', '.join(sorted(timestamps))}")
        print(f"      keeping  : {kept}")

    if not args.yes and not confirm(f"\n  Remove {len(to_remove)} row(s)?"):
        print("  Aborted.")
        return

    save_csv(args.log, remaining)
    print(f"  Done — removed {len(to_remove)} row(s), {len(remaining)} remaining.")
    print()


# ── Argument parser ───────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        prog="gpu_log.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--log", default=DEFAULT_LOG, metavar="PATH",
                   help=f"Path to CSV log file (default: {DEFAULT_LOG})")

    sub = p.add_subparsers(dest="cmd", required=True)

    # ── runs ────────────────────────────────────────────────────────────────
    sp = sub.add_parser("runs", help="List all test runs")
    sp.add_argument("-p", "--passed", action="store_true",
                    help="Only runs where every GPU passed")
    sp.add_argument("-f", "--failed", action="store_true",
                    help="Only runs with at least one GPU failure")
    sp.add_argument("--arch", metavar="NAME",
                    help="Filter by architecture name (pascal, turing, ampere, ada, …)")
    sp.add_argument("--vram", metavar="EXPR",
                    help="Filter by VRAM MiB (e.g. 8192  >=8192  4096-16384)")
    sp.add_argument("--name", metavar="PATTERN",
                    help="Filter by GPU name — substring or regex (e.g. RTX, '2060', '10[68]0')")

    # ── cards ───────────────────────────────────────────────────────────────
    sp = sub.add_parser("cards", help="List unique GPU cards (latest result per card)")
    sp.add_argument("-p", "--passed", action="store_true",
                    help="Only cards whose latest test passed")
    sp.add_argument("-f", "--failed", action="store_true",
                    help="Only cards whose latest test failed")
    sp.add_argument("--arch", metavar="NAME",
                    help="Filter by architecture name")
    sp.add_argument("--vram", metavar="EXPR",
                    help="Filter by VRAM MiB")
    sp.add_argument("--name", metavar="PATTERN",
                    help="Filter by GPU name — substring or regex (e.g. RTX, '2060', '10[68]0')")

    # ── report ──────────────────────────────────────────────────────────────
    sp = sub.add_parser("report", help="Reproduce a full text report for one run")
    sp.add_argument("run_id", help="Run timestamp, e.g. 20260416_005218")

    # ── history ─────────────────────────────────────────────────────────────
    sp = sub.add_parser("history", help="Show all test results for one card")
    sp.add_argument("uuid_prefix", help="UUID or UUID prefix (e.g. GPU-34c746a6)")

    # ── delete ──────────────────────────────────────────────────────────────
    sp = sub.add_parser("delete", help="Remove rows for a run or GPU")
    sp.add_argument("target", choices=["run", "gpu"],
                    help="'run' removes one test run; 'gpu' removes all rows for a card")
    sp.add_argument("id", help="Run timestamp or GPU UUID prefix")
    sp.add_argument("-y", "--yes", action="store_true",
                    help="Skip confirmation prompt")

    # ── clean ───────────────────────────────────────────────────────────────
    sp = sub.add_parser("clean",
                        help="Keep only the latest test per GPU, discard older rows")
    sp.add_argument("uuid_prefix", nargs="?", default=None,
                    help="Limit to one GPU (UUID prefix); omit to clean all GPUs")
    sp.add_argument("-y", "--yes", action="store_true",
                    help="Skip confirmation prompt")

    return p


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    p = build_parser()
    args = p.parse_args()

    if not Path(args.log).exists():
        sys.exit(f"Log file not found: {args.log}")

    rows = load_csv(args.log)
    if not rows:
        print("Log file is empty.")
        return

    dispatch = {
        "runs":    cmd_runs,
        "cards":   cmd_cards,
        "report":  cmd_report,
        "history": cmd_history,
        "delete":  cmd_delete,
        "clean":   cmd_clean,
    }
    dispatch[args.cmd](args, rows)


if __name__ == "__main__":
    main()
