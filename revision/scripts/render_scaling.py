"""Insert measured topic-scaling times into the paper's standalone figure."""
import argparse
import csv
import math
from pathlib import Path


NETWORKS = ("Stanford", "Twitter", "Pokec", "cit-Patents")
METHODS = {"Forest": "forestcurve", "RandomWalk": "walkcurve", "Iterative": "iterativecurve"}
LABELS = {"Forest": "Forest", "RandomWalk": "RandomWalk", "Iterative": "Iterative (BiCGSTAB)"}
TOPIC_COUNTS = (2, 4, 6, 8, 10)


def read_times(result_dir):
    times = {}
    for phase in ("iterative", "sampling"):
        with (result_dir / f"{phase}.tsv").open() as source:
            for row in csv.DictReader(source, delimiter="\t"):
                if phase == "iterative" and (
                    row["method"] != "Iterative"
                    or row.get("status") not in {"certified_optimal", "tolerance_met"}
                ):
                    raise ValueError(f"Unsuccessful or legacy iterative run: {row}")
                key = (row["graph"], row["method"], int(row["k"]))
                seconds = float(row["seconds"])
                if key in times or not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError(f"Invalid measurement: {key}")
                times[key] = seconds
    expected = {(g, m, k) for g in NETWORKS for m in METHODS for k in TOPIC_COUNTS}
    if set(times) != expected:
        raise ValueError(f"Incomplete sweep: {expected - times.keys()}")
    return times


def ticks(lower, upper):
    candidates = [
        multiple * 10.0**power
        for power in range(math.floor(math.log10(lower)), math.ceil(math.log10(upper)) + 1)
        for multiple in (1, 2, 5)
    ]
    selected = [value for value in candidates if lower <= value <= upper]
    return selected[::2] if len(selected) > 5 else selected


def panels(times):
    output = []
    for index, graph in enumerate(NETWORKS):
        values = [times[graph, method, k] for method in METHODS for k in TOPIC_COUNTS]
        lower, upper = min(values) / 1.55, max(values) * 1.25
        labels = ",".join(format(value, ".8g") for value in ticks(lower, upper))
        output.extend([
            f"% ({chr(ord('a') + index)}) {graph}",
            r"\nextgroupplot[",
            f"  ymin={lower:.9g}, ymax={upper:.9g}, ytick={{{labels}}},",
            f"  yticklabels={{{labels}}},",
        ])
        if index == 0:
            output.extend([
                "  legend to name=runtimelegend, legend columns=3, legend cell align=left,",
                r"  legend style={draw=none, fill=none, font=\fontsize{6.5pt}{7.3pt}\selectfont, nodes={text=textcolor},",
                "                /tikz/every even column/.append style={column sep=5pt}},",
            ])
        output.append("]")
        for method, style in METHODS.items():
            coords = " ".join(f"({k},{times[graph, method, k]:.10g})" for k in TOPIC_COUNTS)
            output.append(rf"\addplot[{style}] coordinates {{{coords}}};")
            if index == 0:
                output.append(rf"\addlegendentry{{{LABELS[method]}}}")
        output.append("")
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = args.template.read_text()
    start = "% BEGIN MEASURED DATA\n"
    end = "% END MEASURED DATA"
    left, remaining = base.split(start, 1)
    _, right = remaining.split(end, 1)
    args.output.write_text(left + start + panels(read_times(args.result_dir)) + end + right)


if __name__ == "__main__":
    main()
