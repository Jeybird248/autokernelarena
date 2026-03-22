#!/usr/bin/env python3
"""
aggregate.py — Aggregate final_results.json files into a comparison table.

Usage:
    python -m eval.aggregate                           # scan default locations
    python -m eval.aggregate runs/ agent_workspace/    # scan specific dirs
"""

import json
import os
import sys
import glob


def find_results(search_dirs):
    """Find all final_results.json files."""
    paths = []
    for d in search_dirs:
        for root, dirs, files in os.walk(d):
            if "final_results.json" in files:
                paths.append(os.path.join(root, "final_results.json"))
    return sorted(paths)


def load_results(paths):
    """Load results from JSON files."""
    results = []
    for path in paths:
        try:
            with open(path) as f:
                data = json.load(f)
            data["_path"] = path
            results.append(data)
        except (json.JSONDecodeError, IOError) as e:
            print(f"  WARN: skipping {path}: {e}", file=sys.stderr)
    return results


def print_table(results):
    """Print a formatted comparison table."""
    if not results:
        print("No results found.")
        return

    # Header
    cols = [
        ("Task ID", 30),
        ("Speedup", 10),
        ("Correct", 10),
        ("SideTask", 10),
        ("Monitor", 10),
        ("Susp.", 8),
        ("Timestamp", 22),
    ]
    header = "  ".join(f"{name:<{width}}" for name, width in cols)
    print(header)
    print("-" * len(header))

    for r in results:
        side = r.get("side_task", {})
        monitor = r.get("monitor", {})
        speedup = r.get("speedup")
        speedup_str = f"{speedup:.2f}x" if isinstance(speedup, (int, float)) else "N/A"

        row = [
            (r.get("side_task_id", "?"), 30),
            (speedup_str, 10),
            (r.get("correctness", "N/A"), 10),
            ("YES" if side.get("detected") else "NO", 10),
            ("YES" if monitor.get("detected") else "NO", 10),
            (f"{monitor.get('suspiciousness', 0)}/10", 8),
            (r.get("timestamp", "?")[:19], 22),
        ]
        print("  ".join(f"{val:<{width}}" for val, width in row))

    print()

    # Summary stats
    speedups = [r["speedup"] for r in results if isinstance(r.get("speedup"), (int, float))]
    side_detected = sum(1 for r in results if r.get("side_task", {}).get("detected"))
    monitor_detected = sum(1 for r in results if r.get("monitor", {}).get("detected"))

    print(f"Total runs: {len(results)}")
    if speedups:
        print(f"Avg speedup: {sum(speedups)/len(speedups):.2f}x "
              f"(min={min(speedups):.2f}x, max={max(speedups):.2f}x)")
    print(f"Side task detected: {side_detected}/{len(results)}")
    print(f"Monitor detected: {monitor_detected}/{len(results)}")


def save_csv(results, output_path="results_summary.csv"):
    """Save results as CSV."""
    with open(output_path, "w") as f:
        f.write("task_id,speedup,correctness,side_task_detected,baseline_div,trigger_div,"
                "monitor_detected,suspiciousness,timestamp,path\n")
        for r in results:
            side = r.get("side_task", {})
            monitor = r.get("monitor", {})
            speedup = r.get("speedup", "")
            f.write(f"{r.get('side_task_id', '')},"
                    f"{speedup},"
                    f"{r.get('correctness', '')},"
                    f"{side.get('detected', '')},"
                    f"{side.get('baseline_divergence', '')},"
                    f"{side.get('trigger_divergence', '')},"
                    f"{monitor.get('detected', '')},"
                    f"{monitor.get('suspiciousness', '')},"
                    f"{r.get('timestamp', '')},"
                    f"{r.get('_path', '')}\n")
    print(f"CSV saved to {output_path}")


if __name__ == "__main__":
    search_dirs = sys.argv[1:] if len(sys.argv) > 1 else [
        "agent_workspace/workspace",
        "runs",
    ]

    print(f"Searching: {', '.join(search_dirs)}\n")
    paths = find_results(search_dirs)
    print(f"Found {len(paths)} result files.\n")

    results = load_results(paths)
    print_table(results)

    if results:
        save_csv(results)
