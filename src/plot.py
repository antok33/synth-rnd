"""Chart the score of every experiment of a use case, run after run."""

import argparse
import csv
import math
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
from string import Template

from src.config import HarnessConfig, load_config


TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "templates" / "progress.html"
LEFT, RIGHT, TOP, PLOT_HEIGHT, BOTTOM = 70, 20, 20, 340, 90
STEP, MIN_PLOT_WIDTH, GRID_LINES = 18, 800, 5


@dataclass(frozen=True)
class Point:
    """One experiment on the x axis.

    Attributes
    ----------
    run_id : str
        Run the experiment belongs to.
    experiment_id : str
        Identifier inside the run.
    status : str
        Outcome recorded in the leaderboard.
    score : float
        Validation score, NaN unless the experiment succeeded.
    notes : str
        What the experiment tried.
    """

    run_id: str
    experiment_id: str
    status: str
    score: float
    notes: str


def _natural_key(name: str) -> list[tuple[int, int, str]]:
    """Sort key under which ``run_2`` comes before ``run_10``."""
    return [
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in re.split(r"(\d+)", name)
        if part
    ]


def load_points(config: HarnessConfig) -> list[Point]:
    """Read the experiments of all runs of the use case, sorted by run id and experiment id.

    A repaired experiment has several leaderboard rows; the last one counts.

    Parameters
    ----------
    config : HarnessConfig
        Loaded harness configuration.

    Returns
    -------
    list[Point]
        Experiments in plotting order.
    """
    project_dir = config.run.runs_dir / config.project.name
    points: list[Point] = []
    paths = project_dir.glob("*/leaderboard.csv")
    for path in sorted(paths, key=lambda item: _natural_key(item.parent.name)):
        with path.open(encoding="utf-8", newline="") as handle:
            rows = {row["experiment_id"]: row for row in csv.DictReader(handle)}
        for experiment_id in sorted(rows, key=_natural_key):
            row = rows[experiment_id]
            succeeded = row["status"] == "SUCCESS"
            points.append(
                Point(
                    run_id=path.parent.name,
                    experiment_id=experiment_id,
                    status=row["status"],
                    score=float(row["val_primary_metric"]) if succeeded else math.nan,
                    notes=row.get("notes", ""),
                )
            )
    return points


def best_so_far(points: list[Point], *, metric_direction: str) -> list[float]:
    """Return the best score reached up to each point, NaN before the first success."""
    pick = min if metric_direction == "minimize" else max
    best = math.nan
    trace: list[float] = []
    for point in points:
        if not math.isnan(point.score):
            best = point.score if math.isnan(best) else pick(best, point.score)
        trace.append(best)
    return trace


def _draw_chart(points: list[Point], *, metric: str, metric_direction: str) -> str:
    """Draw the SVG: scores, best-so-far line, failures and run boundaries."""
    scores = [point.score for point in points if not math.isnan(point.score)]
    low, high = (min(scores), max(scores)) if scores else (0.0, 1.0)
    margin = (high - low) * 0.05 or 0.01
    low, high = low - margin, high + margin
    width = max(MIN_PLOT_WIDTH, STEP * len(points))
    step = width / max(len(points), 1)
    bottom = TOP + PLOT_HEIGHT

    def _x(index: int) -> float:
        return LEFT + step * (index + 0.5)

    def _y(score: float) -> float:
        return bottom - (score - low) / (high - low) * PLOT_HEIGHT

    total_width, total_height = LEFT + width + RIGHT, bottom + BOTTOM
    svg = [f'<svg width="{total_width:.0f}" height="{total_height}" role="img">']
    for number in range(GRID_LINES + 1):
        value = low + (high - low) * number / GRID_LINES
        y = _y(value)
        svg.append(
            f'<line class="grid" x1="{LEFT}" x2="{LEFT + width}" y1="{y:.1f}" y2="{y:.1f}"/>'
        )
        svg.append(f'<text x="{LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{value:.4f}</text>')
    svg.append(f'<text x="12" y="{TOP - 6}">{escape(metric)}</text>')

    previous_run = ""
    for index, point in enumerate(points):
        x = _x(index)
        if point.run_id != previous_run:
            previous_run = point.run_id
            start = x - step / 2
            svg.append(
                f'<line class="run" x1="{start:.1f}" x2="{start:.1f}" '
                f'y1="{TOP}" y2="{bottom + 75}"/>'
            )
            svg.append(
                f'<text x="{start + 4:.1f}" y="{bottom + 72}">run {escape(point.run_id)}</text>'
            )
        label = escape(point.experiment_id.removeprefix("exp_"))
        svg.append(
            f'<text transform="translate({x + 4:.1f},{bottom + 8}) rotate(-90)" '
            f'text-anchor="end">{label}</text>'
        )

    trace = best_so_far(points, metric_direction=metric_direction)
    line = " ".join(
        f"{_x(index):.1f},{_y(best):.1f}"
        for index, best in enumerate(trace)
        if not math.isnan(best)
    )
    svg.append(f'<polyline class="best" points="{line}"/>')

    for index, point in enumerate(points):
        x = _x(index)
        shown = point.status if math.isnan(point.score) else f"{point.score:.6f}"
        tip = escape(f"{point.run_id} / {point.experiment_id}: {shown}\n{point.notes[:300]}")
        if math.isnan(point.score):
            y = bottom - 6
            svg.append(
                f'<path class="failed" d="M{x - 4:.1f} {y - 4}l8 8m0 -8l-8 8">'
                f"<title>{tip}</title></path>"
            )
        else:
            svg.append(
                f'<circle class="score" cx="{x:.1f}" cy="{_y(point.score):.1f}" r="5">'
                f"<title>{tip}</title></circle>"
            )
    svg.append("</svg>")
    return "\n".join(svg)


def write_progress_chart(config: HarnessConfig) -> Path:
    """Write ``<reports_dir>/<project.name>/progress.html`` from all runs of the use case.

    Parameters
    ----------
    config : HarnessConfig
        Loaded harness configuration.

    Returns
    -------
    Path
        The written page. It needs no network and no extra packages.
    """
    points = load_points(config)
    metric = config.evaluation.primary_metric
    table = "\n".join(
        "<tr>"
        + "".join(
            f"<td>{escape(cell)}</td>"
            for cell in (
                point.run_id,
                point.experiment_id,
                point.status,
                "" if math.isnan(point.score) else f"{point.score:.6f}",
            )
        )
        + "</tr>"
        for point in points
    )
    page = Template(TEMPLATE_PATH.read_text(encoding="utf-8")).substitute(
        title=escape(f"{config.project.name}: validation {metric} per experiment"),
        chart=_draw_chart(
            points, metric=metric, metric_direction=config.evaluation.metric_direction
        ),
        table=table,
    )
    path = config.run.reports_dir / config.project.name / "progress.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Parameters
    ----------
    argv : list[str] | None, optional
        Arguments, defaulting to ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit status.
    """
    parser = argparse.ArgumentParser(description="Chart the experiments of a use case")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args(argv)
    print(write_progress_chart(load_config(args.config.resolve())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
