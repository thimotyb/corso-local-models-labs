"""Draw the sweet-spot detail for the M7 quantization lab, experiment 1.

The chart reads the saved BF16, Q8_0 and Q6_K reports. It does not rerun
inference: the plotted accuracy, VRAM and latency come directly from those
reports so the figure can be regenerated without loading a model or GPU.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


# Resolve paths from this script so the command works from any directory.
LAB_DIR = Path(__file__).resolve().parent
REPORT_DIR = LAB_DIR / "results" / "lab4-experiment-1"

# The numbered entries use the same order as the results table in M7.
# Each color and marker distinguishes one GGUF weight format.
RUNS = (
    (1, "BF16 · llama.cpp", "bf16.json", "#3977b8", "o"),
    (2, "Q8_0", "q8_0.json", "#d88735", "s"),
    (3, "Q6_K", "q6_k.json", "#3a8b59", "D"),
)


def load_reports():
    """Load only the measurements needed for the chart from each JSON report."""
    rows = []
    for number, name, filename, color, marker in RUNS:
        # Keep the full report on disk, but use these four numeric fields for
        # the chart: memory is the horizontal axis, accuracy the vertical one,
        # and latency controls marker size and its legend label.
        with (REPORT_DIR / filename).open(encoding="utf-8") as report_file:
            report = json.load(report_file)
        rows.append(
            {
                "number": number,
                "name": name,
                "correct": report["correct"],
                "vram_mib": report["additional_peak_mib"],
                "latency_ms": report["median_label_latency_ms"],
                "color": color,
                "marker": marker,
            }
        )
    return rows


def make_chart(output_path: Path):
    """Plot the three measured runs and zoom the axes around the target zone."""
    rows = load_reports()

    # Experiment 1 uses the M7.2 point-6 student as its quality and memory
    # target: at least 98 correct labels and less than 1,405 MiB of VRAM.
    correct_target = 98
    vram_limit = 1405

    # The crop is deliberately tighter than Figure M7.2. It keeps all three
    # experiment points visible while focusing attention on the sweet-spot
    # boundary; the BF16 and Q8_0 points remain visible just outside it.
    x_min, x_max = 800, 1700
    y_min, y_max = 92, 107

    fig, ax = plt.subplots(figsize=(10.8, 5.6), layout="constrained")

    # Shade only the part of this close-up that meets both experiment targets.
    ax.fill_between(
        [x_min, vram_limit],
        correct_target,
        y_max,
        color="#dcefe1",
        alpha=0.8,
        linewidth=0,
        zorder=0,
    )
    ax.axvline(vram_limit, color="#568765", linestyle="--", linewidth=1)
    ax.axhline(correct_target, color="#8896a5", linestyle="--", linewidth=1)

    # Scale marker area inversely with latency, as in Figure M7.2: a larger
    # point means a shorter median label latency. The exact value is also
    # printed in the legend because the three latencies are close together.
    fastest_latency = min(row["latency_ms"] for row in rows)
    for row in rows:
        marker_area = 230 * fastest_latency / row["latency_ms"]
        ax.scatter(
            row["vram_mib"],
            row["correct"],
            s=marker_area,
            marker=row["marker"],
            color=row["color"],
            edgecolors="white",
            linewidths=1,
            zorder=4,
            label=(
                f'{row["number"]} · {row["name"]} · '
                f'{row["latency_ms"]:.1f} ms'
            ),
        )
        # Put the experiment number directly on its point to make the link
        # between chart and numbered results table immediate.
        ax.annotate(
            str(row["number"]),
            (row["vram_mib"], row["correct"]),
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            fontweight="bold",
            zorder=5,
        )

    ax.text(
        0.03,
        0.96,
        "Sweet spot\n≥ 98 correct · < 1,405 MiB",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#26583a",
    )
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Additional peak device VRAM (MiB) · lower is better")
    ax.set_ylabel("Correct use case tickets out of 120")
    ax.set_title(
        "Experiment 1 · Quantization near the sweet spot",
        loc="left",
        fontweight="bold",
    )
    ax.set_axisbelow(True)
    ax.grid(color="#e1e7ee", linewidth=0.8)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)

    # Save a portable PNG for the course page and print the path for the user.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    """Accept an optional PNG destination, defaulting to the course asset path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../../corso-local-models/site/assets/images/m7-lab4-experiment1-sweet-spot.png"),
        help="PNG output path (default: sibling course repository image asset)",
    )
    args = parser.parse_args()
    make_chart(args.output.expanduser().resolve())


if __name__ == "__main__":
    main()
