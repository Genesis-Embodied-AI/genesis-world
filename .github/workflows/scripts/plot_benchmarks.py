"""Generate the interactive Plotly benchmark time-series HTML report for `.github/workflows/alarm.yml`.

Maintains a gzipped JSON cache of finished W&B benchmark runs queried via GraphQL, overlays the
current PR's local benchmark artifacts, and writes a self-contained static HTML dashboard with linked
Runtime FPS, Compile Time, and Peak Memory subplots.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, NamedTuple

from frozendict import frozendict
import plotly.colors as pc
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import wandb
from wandb_gql import gql

from alarm import config_params_str_to_fdict

CACHE_SCHEMA_VERSION = 2
WATERMARK_OVERLAP_HOURS = 4
GQL_PAGE_SIZE = 500
WANDB_ENTITY_DEFAULT = "genesis-ai-company"

METRICS_SPEC = (
    ("runtime_fps", "Runtime FPS", "FPS", True),
    ("compile_time", "Compile Time (s)", "s", False),
    ("max_mem_mb", "Peak Memory (MB)", "MB", False),
)

_RUNS_GQL = gql(
    """
    query BenchmarkRuns(
        $project: String!,
        $entity: String!,
        $cursor: String,
        $perPage: Int,
        $filters: JSONString,
        $order: String
    ) {
      project(name: $project, entityName: $entity) {
        runs(first: $perPage, after: $cursor, filters: $filters, order: $order) {
          edges {
            node {
              name
              displayName
              state
              createdAt
              config
              summaryMetrics
            }
          }
          pageInfo {
            hasNextPage
            endCursor
          }
        }
      }
    }
    """
)


@dataclass(frozen=True)
class BenchmarkRun:
    created_at: str
    display_name: str
    commit: str
    branch: str
    metrics: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at,
            "display_name": self.display_name,
            "commit": self.commit,
            "branch": self.branch,
            "metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkRun:
        return cls(
            created_at=data["created_at"],
            display_name=data["display_name"],
            commit=data["commit"],
            branch=data["branch"],
            metrics=data["metrics"],
        )


@dataclass
class RunCache:
    query_key: str
    watermark: str | None
    runs: dict[str, BenchmarkRun]


class SeriesPoint(NamedTuple):
    timestamp: str
    value: float
    commit: str
    subject: str


def _parse_iso_utc(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_benchmark_label(params: frozendict[str, str]) -> str:
    env = params.get("env", "unknown")
    meta = []
    if "batch_size" in params:
        meta.append(f"B={params['batch_size']}")
    if "backend" in params:
        meta.append(params["backend"])
    if "dtype" in params:
        meta.append(params["dtype"])
    for k in sorted(params.keys()):
        if k not in ("env", "batch_size", "dtype", "backend"):
            meta.append(f"{k}={params[k]}")
    return f"{env} ({', '.join(meta)})" if meta else env


def _canonical_benchmark_key(params: frozendict[str, str]) -> str:
    # Memory monitoring (Linux/CUDA only) logs the pytest 'gs.gpu' alias while speed logs 'gs.backend.name' ('cuda').
    return "-".join(
        f"{k}={'cuda' if k == 'backend' and params[k] == 'gpu' else params[k]}" for k in sorted(params.keys())
    )


def _make_query_key(entity: str, project: str, wandb_filters: dict[str, Any]) -> str:
    return json.dumps(
        {"entity": entity, "project": project, "filters": wandb_filters},
        sort_keys=True,
        separators=(",", ":"),
    )


def _load_cache(cache_path: Path, query_key: str) -> RunCache:
    empty = RunCache(query_key=query_key, watermark=None, runs={})
    if not cache_path.exists():
        return empty
    try:
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, EOFError, json.JSONDecodeError) as e:
        print(f"Warning: ignoring unreadable cache {cache_path}: {e}", file=sys.stderr)
        return empty
    if not isinstance(data, dict) or data.get("version") != CACHE_SCHEMA_VERSION or data.get("query_key") != query_key:
        return empty
    runs = {run_id: BenchmarkRun.from_dict(raw) for run_id, raw in data["runs"].items()}
    return RunCache(query_key=query_key, watermark=data["watermark"], runs=runs)


def _save_cache(cache_path: Path, cache: RunCache) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CACHE_SCHEMA_VERSION,
        "query_key": cache.query_key,
        "watermark": cache.watermark,
        "runs": {run_id: run.to_dict() for run_id, run in cache.runs.items()},
    }
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(payload, f, separators=(",", ":"))
    tmp_path.replace(cache_path)


def _parse_gql_run(node: dict[str, Any]) -> BenchmarkRun | None:
    if node.get("state") != "finished":
        return None
    raw_config = node.get("config")
    raw_summary = node.get("summaryMetrics")
    if not raw_config or not raw_summary:
        return None
    cfg_obj = json.loads(raw_config) if isinstance(raw_config, str) else raw_config
    config = {
        k: (v["value"] if isinstance(v, dict) and "value" in v else v)
        for k, v in cfg_obj.items()
        if not k.startswith("_")
    }
    summary = json.loads(raw_summary) if isinstance(raw_summary, str) else raw_summary

    revision = config.get("revision")
    if not isinstance(revision, str) or "@" not in revision:
        return None
    commit_hash, branch = revision.split("@", 1)
    if not branch.startswith("Genesis-Embodied-AI/"):
        return None

    display_name = node.get("displayName") or node.get("name") or ""
    if not (display_name.startswith("speed-") or display_name.startswith("mem-")):
        return None

    metrics: dict[str, dict[str, float]] = {}
    tracked_metrics = {spec[0] for spec in METRICS_SPEC}
    for k, v in summary.items():
        if k.startswith("_") or not isinstance(v, (int, float)):
            continue
        metric_name, sep, kv_str = k.partition("-")
        if not sep or metric_name not in tracked_metrics:
            continue
        params = config_params_str_to_fdict(kv_str)
        if params:
            metrics.setdefault(_canonical_benchmark_key(params), {})[metric_name] = float(v)

    if not metrics:
        return None

    return BenchmarkRun(
        created_at=node["createdAt"],
        display_name=display_name,
        commit=commit_hash,
        branch=branch,
        metrics=metrics,
    )


def fetch_and_update_cache(
    entity: str,
    project: str,
    cache_path: Path,
    wandb_filters: dict[str, Any],
) -> RunCache:
    """Fetch new finished W&B runs incrementally and persist them to `cache_path`."""
    query_key = _make_query_key(entity, project, wandb_filters)
    cache = _load_cache(cache_path, query_key)
    watermark = cache.watermark

    filters: dict[str, Any] = {"state": "finished", **wandb_filters}
    if watermark is not None:
        since_dt = _parse_iso_utc(watermark) - timedelta(hours=WATERMARK_OVERLAP_HOURS)
        watermark_filter = {"created_at": {"$gt": since_dt.strftime("%Y-%m-%dT%H:%M:%SZ")}}
        if "created_at" in filters or "$and" in filters:
            filters = {"$and": [filters, watermark_filter]}
        else:
            filters.update(watermark_filter)

    api = wandb.Api(timeout=60)
    cursor: str | None = None
    fetched_total = 0
    added_count = 0
    t0 = time.perf_counter()

    while True:
        res = api.client.execute(
            _RUNS_GQL,
            variable_values={
                "entity": entity,
                "project": project,
                "cursor": cursor,
                "perPage": GQL_PAGE_SIZE,
                "filters": json.dumps(filters),
                "order": "-created_at",
            },
        )
        project_data = res.get("project")
        if not project_data or not project_data.get("runs"):
            break
        runs_conn = project_data["runs"]
        edges = runs_conn["edges"]
        if not edges:
            break

        for edge in edges:
            node = edge["node"]
            run_id = node["name"]
            created_at = node.get("createdAt")
            if created_at and (watermark is None or created_at > watermark):
                watermark = created_at
            if run_id in cache.runs:
                continue
            parsed = _parse_gql_run(node)
            if parsed is not None:
                cache.runs[run_id] = parsed
                added_count += 1

        fetched_total += len(edges)
        page_info = runs_conn["pageInfo"]
        if not page_info.get("hasNextPage") or not page_info.get("endCursor"):
            break
        cursor = page_info["endCursor"]

    cache.watermark = watermark
    _save_cache(cache_path, cache)
    elapsed = time.perf_counter() - t0
    print(
        f"W&B sync ({entity}/{project}): inspected {fetched_total} runs, "
        f"added {added_count} new ({len(cache.runs)} total cached) in {elapsed:.2f}s"
    )
    return cache


def _parse_local_artifacts(
    artifacts_dir: Path | None, glob_pattern: str, metric_keys: tuple[str, ...]
) -> dict[str, dict[str, float]]:
    if artifacts_dir is None or not artifacts_dir.exists():
        return {}
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for path in sorted(artifacts_dir.rglob(glob_pattern)):
        for line in path.read_text(encoding="utf-8").splitlines():
            params_raw: dict[str, str] = {}
            for part in line.split("|"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    params_raw[k.strip()] = v.strip()
            if not params_raw:
                continue
            metrics = {m: float(params_raw.pop(m)) for m in metric_keys if m in params_raw}
            if not metrics:
                continue
            params_raw.pop("realtime_factor", None)
            out[_canonical_benchmark_key(frozendict(params_raw))].update(metrics)
    return out


def _resolve_git_metadata(commits: set[str], repo_dir: Path) -> dict[str, tuple[str, str]]:
    if not commits:
        return {}
    out = subprocess.check_output(
        ["git", "-C", str(repo_dir), "log", "--all", "--format=%H\t%cI\t%s"],
        text=True,
    )
    meta: dict[str, tuple[str, str]] = {}
    for line in out.splitlines():
        parts = line.split("\t", 2)
        if len(parts) == 3 and parts[0] in commits:
            meta[parts[0]] = (parts[1], parts[2])
    return meta


def _build_series(cache: RunCache, repo_dir: Path) -> tuple[dict[str, dict[str, list[SeriesPoint]]], dict[str, str]]:
    commit_created_at: dict[str, str] = {}
    commit_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for run in sorted(cache.runs.values(), key=lambda r: r.created_at):
        commit = run.commit
        if commit not in commit_created_at:
            commit_created_at[commit] = run.created_at
            commit_metrics[commit] = defaultdict(dict)
        elif run.created_at > commit_created_at[commit]:
            commit_created_at[commit] = run.created_at
        for bench_key, m_dict in run.metrics.items():
            bench_key = _canonical_benchmark_key(config_params_str_to_fdict(bench_key))
            commit_metrics[commit][bench_key].update(m_dict)

    git_meta = _resolve_git_metadata(set(commit_created_at.keys()), repo_dir)
    ordered_commits = sorted(
        commit_created_at.keys(),
        key=lambda c: _parse_iso_utc(git_meta[c][0] if c in git_meta else commit_created_at[c]),
    )

    series: dict[str, dict[str, list[SeriesPoint]]] = defaultdict(lambda: defaultdict(list))
    labels: dict[str, str] = {}

    for commit in ordered_commits:
        ts_str = git_meta[commit][0] if commit in git_meta else commit_created_at[commit]
        ts_utc = _parse_iso_utc(ts_str).strftime("%Y-%m-%d %H:%M:%S")
        subject = git_meta[commit][1] if commit in git_meta else ""
        for bench_key, m_dict in commit_metrics[commit].items():
            if bench_key not in labels:
                labels[bench_key] = _format_benchmark_label(config_params_str_to_fdict(bench_key))
            for metric_name, val in m_dict.items():
                series[bench_key][metric_name].append(SeriesPoint(ts_utc, val, commit[:10], subject))
    return series, labels


def build_plotly_html(
    series: dict[str, dict[str, list[SeriesPoint]]],
    labels: dict[str, str],
    output_path: Path,
    pr_results: dict[str, dict[str, float]],
    pr_label: str,
) -> None:
    """Build the self-contained interactive Plotly HTML dashboard with linked subplots."""
    bench_keys = sorted(labels.keys(), key=lambda k: labels[k])
    all_hist_ts = [pt.timestamp for m_map in series.values() for pts in m_map.values() for pt in pts]
    if pr_results:
        bench_keys = [k for k in bench_keys if k in pr_results]
    elif bench_keys and all_hist_ts:
        latest_ts = max(all_hist_ts)
        cutoff = (_parse_iso_utc(latest_ts) - timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
        bench_keys = [
            k for k in bench_keys if any(pts and pts[-1].timestamp >= cutoff for pts in series.get(k, {}).values())
        ]

    palette = pc.qualitative.Dark24 + pc.qualitative.Light24 + pc.qualitative.Alphabet
    color_by_bench = {k: palette[i % len(palette)] for i, k in enumerate(bench_keys)}

    fig = make_subplots(
        rows=len(METRICS_SPEC),
        cols=1,
        shared_xaxes=True,
        subplot_titles=[spec[1] for spec in METRICS_SPEC],
        vertical_spacing=0.06,
    )

    raw_y_list: list[list[float]] = []
    pct_y_list: list[list[float]] = []
    legend_shown: set[str] = set()

    if all_hist_ts:
        pr_x = (_parse_iso_utc(max(all_hist_ts)) + timedelta(hours=6)).strftime("%Y-%m-%d %H:%M:%S")
    else:
        pr_x = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    for row_idx, (metric_name, metric_title, unit, is_int) in enumerate(METRICS_SPEC, start=1):
        val_fmt = ",.0f" if is_int else ".2f"
        for bench_key in bench_keys:
            pts = series.get(bench_key, {}).get(metric_name, [])
            pr_val = pr_results.get(bench_key, {}).get(metric_name)
            if not pts and pr_val is None:
                continue

            label = labels[bench_key]
            color = color_by_bench[bench_key]
            show_legend = bench_key not in legend_shown
            legend_shown.add(bench_key)

            if pts:
                xs = [p.timestamp for p in pts]
                ys = [round(p.value, 2) if not is_int else round(p.value) for p in pts]
                base = ys[0] if ys[0] != 0 else 1.0
                pct_ys = [round((y - base) / abs(base) * 100.0, 2) for y in ys]

                deltas = ["-"]
                for prev, cur in zip(ys[:-1], ys[1:]):
                    deltas.append(f"{(cur - prev) / abs(prev) * 100.0:+.1f}%" if prev != 0 else "-")

                # Store formatted absolute values in customdata so tooltips stay accurate in relative (%) mode.
                customdata = [
                    [
                        p.commit,
                        (p.subject[:72] + "...") if len(p.subject) > 72 else p.subject,
                        d,
                        f"{(p.value - base) / abs(base) * 100.0:+.1f}%",
                        format(y, val_fmt),
                    ]
                    for p, y, d in zip(pts, ys, deltas)
                ]
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines+markers",
                        name=label,
                        legendgroup=bench_key,
                        showlegend=show_legend,
                        line=dict(color=color, width=1.8),
                        marker=dict(size=4, color=color),
                        customdata=customdata,
                        hovertemplate=(
                            f"<b>{label}</b><br>"
                            f"{metric_title}: <b>%{{customdata[4]}}</b> {unit} "
                            f"(&Delta;prev: %{{customdata[2]}}, vs start: %{{customdata[3]}})<br>"
                            "Commit: <code>%{customdata[0]}</code><br>"
                            "%{customdata[1]}<br>"
                            "Date: %{x}<extra></extra>"
                        ),
                    ),
                    row=row_idx,
                    col=1,
                )
                raw_y_list.append(ys)
                pct_y_list.append(pct_ys)

            if pr_val is not None:
                ref = pts[-1].value if pts else pr_val
                base = pts[0].value if pts and pts[0].value != 0 else (pr_val if pr_val != 0 else 1.0)
                delta_last = f"{(pr_val - ref) / abs(ref) * 100.0:+.1f}%" if ref != 0 else "-"
                pr_val_r = round(pr_val, 2) if not is_int else round(pr_val)
                pr_pct = round((pr_val - base) / abs(base) * 100.0, 2)
                fig.add_trace(
                    go.Scatter(
                        x=[pr_x],
                        y=[pr_val_r],
                        mode="markers",
                        name=label if not pts else f"{label} [{pr_label}]",
                        legendgroup=bench_key,
                        showlegend=show_legend and not pts,
                        marker=dict(
                            size=11,
                            symbol="star",
                            color=color,
                            line=dict(color="black", width=1.2),
                        ),
                        customdata=[[pr_label, delta_last, f"{pr_pct:+.1f}%", format(pr_val_r, val_fmt)]],
                        hovertemplate=(
                            f"<b>{label} ({pr_label})</b><br>"
                            f"{metric_title}: <b>%{{customdata[3]}}</b> {unit} "
                            f"(&Delta;last: %{{customdata[1]}}, vs start: %{{customdata[2]}})<extra></extra>"
                        ),
                    ),
                    row=row_idx,
                    col=1,
                )
                raw_y_list.append([pr_val_r])
                pct_y_list.append([pr_pct])

    fig.update_yaxes(title_text="FPS", type="log", row=1, col=1)
    fig.update_yaxes(title_text="Seconds", row=2, col=1)
    fig.update_yaxes(title_text="MB", row=3, col=1)

    fig.update_xaxes(
        rangeselector=dict(
            buttons=[
                dict(count=7, label="7d", step="day", stepmode="backward"),
                dict(count=1, label="1m", step="month", stepmode="backward"),
                dict(count=3, label="3m", step="month", stepmode="backward"),
                dict(count=6, label="6m", step="month", stepmode="backward"),
                dict(count=1, label="1y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ]
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Date (UTC)", row=len(METRICS_SPEC), col=1)

    fig.update_layout(
        title=dict(
            text=(
                "Genesis Benchmark History<br>"
                "<sup>Click a benchmark in the legend to hide/show; double-click to isolate across all plots.</sup>"
            ),
            x=0.01,
            y=0.985,
        ),
        height=1150,
        template="plotly_white",
        hovermode="closest",
        hoverlabel=dict(align="left"),
        legend=dict(orientation="v", x=1.01, y=1.0, font=dict(size=11), tracegroupgap=2),
        margin=dict(l=70, r=280, t=145, b=50),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=1.0,
                y=1.03,
                xanchor="right",
                yanchor="bottom",
                buttons=[
                    dict(
                        label="Absolute (Log FPS)",
                        method="update",
                        args=[
                            {"y": raw_y_list},
                            {
                                "yaxis.type": "log",
                                "yaxis.title.text": "FPS",
                                "yaxis2.title.text": "Seconds",
                                "yaxis3.title.text": "MB",
                            },
                        ],
                    ),
                    dict(
                        label="Absolute (Linear FPS)",
                        method="update",
                        args=[
                            {"y": raw_y_list},
                            {
                                "yaxis.type": "linear",
                                "yaxis.title.text": "FPS",
                                "yaxis2.title.text": "Seconds",
                                "yaxis3.title.text": "MB",
                            },
                        ],
                    ),
                    dict(
                        label="Relative (% vs first)",
                        method="update",
                        args=[
                            {"y": pct_y_list},
                            {
                                "yaxis.type": "linear",
                                "yaxis.title.text": "Delta FPS (%)",
                                "yaxis2.title.text": "Delta Compile (%)",
                                "yaxis3.title.text": "Delta Mem (%)",
                            },
                        ],
                    ),
                ],
            )
        ],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(output_path),
        include_plotlyjs=True,
        full_html=True,
        config={"displaylogo": False, "responsive": True},
    )
    print(
        f"Wrote Plotly report ({len(bench_keys)} benchmarks) to {output_path} ({output_path.stat().st_size / 1024:.1f} KB)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate static Plotly benchmark time-series HTML for alarm.yml.")
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-filters", type=json.loads, default={})
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--output-html", type=Path, required=True)
    parser.add_argument("--speed-artifacts-dir", type=Path, default=None)
    parser.add_argument("--mem-artifacts-dir", type=Path, default=None)
    parser.add_argument("--pr-label", required=True)
    parser.add_argument("--repo-dir", type=Path, required=True)
    args = parser.parse_args()

    entity = os.environ.get("WANDB_ENTITY", WANDB_ENTITY_DEFAULT)
    cache = fetch_and_update_cache(entity, args.wandb_project, args.cache_path, args.wandb_filters)

    pr_results: dict[str, dict[str, float]] = defaultdict(dict)
    for bench_key, m in _parse_local_artifacts(
        args.speed_artifacts_dir, "speed_test*.txt", ("runtime_fps", "compile_time")
    ).items():
        pr_results[bench_key].update(m)
    for bench_key, m in _parse_local_artifacts(args.mem_artifacts_dir, "mem_test*.txt", ("max_mem_mb",)).items():
        pr_results[bench_key].update(m)

    series, labels = _build_series(cache, args.repo_dir)
    for bench_key in pr_results:
        if bench_key not in labels:
            labels[bench_key] = _format_benchmark_label(config_params_str_to_fdict(bench_key))

    build_plotly_html(series, labels, args.output_html, pr_results, args.pr_label)


if __name__ == "__main__":
    main()
