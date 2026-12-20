"""Summarize a single rocprofv3 CSV run of tests/profile_nemochonk_tp3.cpp."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import re


def records(path):
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            yield int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r


def short_name(name):
    match = re.search(r"\b(k_nc_\w+|pf_gemm\w*)", name)
    if match:
        return match.group(1)
    return name.split("(")[0].split("<")[0].split("::")[-1][:64]


def busy(intervals):
    end = total = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(end, a))
        end = max(b, end)
    return total


class Phase:
    def __init__(self, name, start, end):
        self.name, self.start, self.end = name, start, end
        self.kernels = defaultdict(list)
        self.copies = defaultdict(list)
        self.host_transfers = []
        self.reductions = []
        self.api = Counter()
        self.calls = Counter()
        self.launch = {}

    def add(self, kind, a, b, r):
        if kind == "hip_api":
            func = r["Function"]
            self.api[func] += b - a
            self.calls[func] += 1
            if "Launch" in func:
                self.launch[r["Correlation_Id"]] = a
        elif kind == "kernel":
            self.kernels[r["Agent_Id"]].append((a, b, short_name(r["Kernel_Name"]), r["Correlation_Id"]))
            if "k_nc_bulk_sum" in r["Kernel_Name"]:
                self.reductions.append((a, b))
        elif kind == "memory_copy":
            agents = {r["Source_Agent_Id"], r["Destination_Agent_Id"]}
            if "Agent 0" in agents:
                self.host_transfers.append((a, b))
            for card in agents - {"Agent 0"}:
                self.copies[card].append((a, b))

    def dump(self):
        wall = self.end - self.start
        print(f"\n{self.name}  {wall / 1e6:.3f} ms")
        print("  host calls (count, total ms, overlapping GPU activity)")
        for func, elapsed in self.api.most_common(6):
            print(f"    {func:<32} {self.calls[func]:6}  {elapsed / 1e6:8.3f}")
        print("  per GPU (kernel count, % wall in kernels, copies, either, gap before next launch)")
        names = defaultdict(Counter)
        counts = Counter()
        all_intervals = []
        for card, jobs in sorted(self.kernels.items()):
            kernels = []
            last = self.start
            late = 0
            for a, b, name, corr in sorted(jobs):
                kernels.append((a, b))
                names[name][card] += b - a
                counts[name] += 1
                # Includes waits for copies and other devices. Only an upper bound
                # on the time that faster submissions might recover.
                late += max(0, self.launch.get(corr, 0) - last)
                last = max(last, b)
            copies = self.copies[card]
            both = kernels + copies
            all_intervals.extend(both)
            print(f"    {card} {len(jobs):6}", *(f"{100*x/wall:6.1f}" for x in
                                                (busy(kernels), busy(copies), busy(both), late)))
        print(f"  all GPUs idle {100*(1-busy(all_intervals)/wall):.1f}% of wall")
        if self.reductions:
            elapsed = busy(self.host_transfers + self.reductions)
            print(f"  host transfers or {len(self.reductions)} bulk reductions active "
                  f"{elapsed/1e6:.2f} ms ({100*elapsed/wall:.1f}%)")
        print("  kernel family (calls across all cards, % of wall per GPU)")
        for name, per_card in sorted(names.items(), key=lambda item: -sum(item[1].values()))[:14]:
            print(f"    {name:<38} {counts[name]:6}", *(f"{100*per_card[c]/wall:6.1f}" for c in sorted(self.kernels)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    root = ap.parse_args().directory
    marker, = root.rglob("*_marker_api_trace.csv")
    phases = []
    for t, _, r in sorted(records(marker), key=lambda x: x[0]):
        name = r["Function"]
        if name in ("dense", "sparse", "single", "pair", "quad"):
            label, start = name, t
        elif name == "decode":
            phases.append(Phase(label + " prefill", start, t))
            start = t
        elif name == "end":
            phases.append(Phase(label + " decode", start, t))
    if len(phases) != 10:
        raise ValueError("Expected five full runs with ROCTx markers")
    for kind in ("hip_api", "kernel", "memory_copy"):
        path, = root.rglob(f"*_{kind}_trace.csv")
        for a, b, r in records(path):
            for phase in phases:
                if phase.start <= a < phase.end:
                    phase.add(kind, a, min(b, phase.end), r)
                    break
    for phase in phases:
        phase.dump()


if __name__ == "__main__":
    main()
