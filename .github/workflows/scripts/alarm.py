"""
This script runs from alarm.yml

Terminology/variable names:
- benchmark suite results: the results of running all benchmark tests once, for a specific code base
- the code base could be conceptually:
    - the current code under test
    - some past revision of the code, described by a git commit hash
- metric: the string name of something we are measuring, such as 'runtime_fps'
- configuration parameter: something we vary/control, such as batch_size, or env
- config_params_str: a string like "backend=cpu-n_envs=64", which specifies specific configuration
  parameters, in string format
      - note that, two config_params_str might represent the same configuration, but be different strings,
        because the configuration parameters can appear in a different order
- config_params_fdict: a frozen dict that represents a specific set of configuration parameters
      - by comparison with config_str, two identical config_params_fdict's always represent the same configuration
      - note that config_params_fdict's are hashable
      - (fdict is an abbreviation for 'frozendict')
- config_param_names: ordered list of the config parameter names, that we have almost certainly derived
  from a config_params_fdict, by simply returning the ordered list of keys (though we may have merged
  such a list over multiple config_params_fdict's)
  - we are prefixing with 'config' to make explicit that this does not include the names of metrics
- 'pipeline format':
   a string having format like:
   "solver=PBD | backend=cpu | n_envs=128 | compile_time=2.52 | runtime_fps=990.0 | realtime_factor=49.5"
"""

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable, TypeAlias

from frozendict import frozendict
import wandb
from wandb.apis.public import Run


SPEED_METRICS = ("compile_time", "runtime_fps", "realtime_factor")
MEMORY_METRICS = ("max_mem_mb",)
BenchmarkResults: TypeAlias = dict[frozendict[str, str], dict[str, float]]


def config_params_str_to_fdict(config_params_str: str) -> frozendict[str, str]:
    """
    Expects a config_params_str in the string format like:
    solver=PBD-backend=cpu-n_envs=128

    Returns this as a frozen dict of key value pairs.

    Note that the values are strings, not converted into numbers.
    """
    kv = {}
    if config_params_str:
        for token in config_params_str.split("-"):
            token = token.strip()
            if token and "=" in token:
                k, v = token.split("=", 1)
                kv[k.strip()] = v.strip()
    return frozendict(kv)


def merge_string_tuples(tuples: tuple[tuple[str, ...], ...]) -> tuple[str, ...]:
    """
    Merge tuples of strings into a single tuple of strings which:
    - preserves the relative order of keys within each tuple
    - gives precedence to later tuples when conflicts arise
    """
    merged_keys = list(tuples[-1])
    merged_keys_set = set(merged_keys)
    for tuple_ in tuples[:-1]:
        for key in tuple_:
            if key not in merged_keys_set:
                merged_keys.append(key)
                merged_keys_set.add(key)
    return tuple(merged_keys)


class SortKey:
    def __init__(self, config_param_names: Iterable[str]) -> None:
        self.config_param_names = config_param_names

    def __call__(self, d: frozendict[str, Any]) -> list[tuple[int, int | float | None]]:
        """
        returns list of tuples that can be used to order
        dictionaries of values. The sort key function returns
        a list of tuples of (True|False, value | None), where the sequence of
        (True|False, value) matches that of config_param_names and:
        - only keys in config_param_names are considered in the sorting
        (in the context of this script, this lets us ignore the values of
        metrics during sorting)
        - when a param_name is present in the dictionary, the tuple
        contains (False, value), otherwise (True, None)

        Since the resulting tuples will be used for sorting, the result
        is that we will first sort the incoming dictionaries by the first param_name,
        then the second, etc
        - for a particular param_name, the dicts without that param_name will
        be placed after the dicts with that param name, since True is after False.
        """
        key_list = []
        for col in self.config_param_names:
            val = d.get(col)
            key_list.append((val is None, val))
        return key_list


def parse_results_files(paths: Iterable[Path], metric_keys: tuple[str, ...]) -> BenchmarkResults:
    """Collect measurements for each configuration across the files produced by benchmark workers.

    Parameters
    ----------
    paths : Iterable[Path]
        Text files with one pipe-delimited row per benchmark, such as
        'solver=PBD | backend=cpu | n_envs=128 | compile_time=2.52 | runtime_fps=990.0 | realtime_factor=49.5'.
    metric_keys : tuple[str, ...]
        Measurement names to separate from the benchmark configuration.

    Returns
    -------
    BenchmarkResults
        Measurements keyed by configuration. For the example above, the key holds the solver, backend and
        environment count when the measurements are compilation time, frame rate and real-time factor.
        Readings with no configuration are reported on standard error and omitted.
    """
    results: BenchmarkResults = {}
    for path in sorted(paths):
        unnamed = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            params = dict(map(str.strip, part.split("=", 1)) for part in line.split("|") if "=" in part)
            metrics = {key: float(params.pop(key)) for key in metric_keys if key in params}
            if not metrics:
                raise ValueError(f"No benchmark measurements in {path.name} for {params}.")
            # All unlabelled readings would share one key and overwrite each other
            if not params:
                unnamed += 1
                continue
            results.setdefault(frozendict(params), {}).update(metrics)
        if unnamed:
            print(f"Skipped {unnamed} unlabelled readings in {path.name}.", file=sys.stderr)
    return results


def fmt_num(value: int | float) -> str:
    """Display each measurement with up to two decimals, omitting a zero fractional part."""
    if math.isnan(value):
        return "NaN"
    return f"{value:,.2f}".removesuffix(".00")


class Alarm:
    def __init__(self, args: argparse.Namespace) -> None:
        self.max_valid_revisions = args.max_valid_revisions
        self.max_fetch_revisions = args.max_fetch_revisions

        self.metric_compile_time = "compile_time"
        self.metric_runtime_fps = "runtime_fps"
        self.metric_max_mem_mb = "max_mem_mb"

        self.metrics_tol = {
            self.metric_runtime_fps: args.runtime_fps_regression_tolerance_pct,
            self.metric_compile_time: args.compile_time_regression_tolerance_pct,
            self.metric_max_mem_mb: args.mem_regression_tolerance_pct,
        }

        self.speed_artifacts_dir = Path(args.speed_artifacts_dir).expanduser().resolve()
        self.mem_artifacts_dir = Path(args.mem_artifacts_dir).expanduser().resolve()
        self.check_body_path = Path(args.check_body_path).expanduser()

        self.csv_out_file_by_metric_name = {
            self.metric_runtime_fps: Path(args.csv_runtime_fps_path).expanduser().resolve(),
            self.metric_compile_time: Path(args.csv_compile_time_path).expanduser().resolve(),
            self.metric_max_mem_mb: Path(args.csv_mem_path).expanduser().resolve(),
        }

        self.dev_skip_speed = args.dev_skip_speed
        self.dev_allow_all_branches = args.dev_allow_all_branches

        assert "WANDB_API_KEY" in os.environ

        self.wandb_entity = os.environ["WANDB_ENTITY"]
        self.wandb_project = args.wandb_project
        self.wandb_filters = args.wandb_filters

    def fetch_wandb_data(self, results: BenchmarkResults, run_name_prefix: str) -> dict[str, BenchmarkResults]:
        # A revision is complete only when it covers every configuration and measurement in the current run
        required = {params: metrics.keys() & self.metrics_tol.keys() for params, metrics in results.items()}
        complete = set()
        api = wandb.Api()
        runs_iter: Iterable[Run] = api.runs(
            f"{self.wandb_entity}/{self.wandb_project}",
            filters=self.wandb_filters,
            order="-created_at",
        )

        records_by_commit_hash: dict[str, BenchmarkResults] = defaultdict(dict)
        for run in runs_iter:
            if not run.name.startswith(run_name_prefix) or run.state != "finished":
                continue

            # The W&B client can return the configuration and summary as serialized JSON
            config = run.config
            if isinstance(config, str):
                config = {k: v["value"] for k, v in json.loads(config).items() if not k.startswith("_")}
            revision = config.get("revision")
            if not isinstance(revision, str) or "@" not in revision:
                continue
            commit_hash, branch = revision.split("@", 1)
            if not branch.startswith("Genesis-Embodied-AI/") and not self.dev_allow_all_branches:
                continue

            # Include all runs of the last revision in the search window
            if commit_hash not in records_by_commit_hash and len(records_by_commit_hash) >= self.max_fetch_revisions:
                break

            summary = run.summary
            if isinstance(summary._json_dict, str):
                summary = json.loads(summary._json_dict)
            record = records_by_commit_hash[commit_hash]
            for key, value in summary.items():
                metric, _, suffix = key.partition("-")
                if metric in self.metrics_tol and value is not None:
                    params = config_params_str_to_fdict(suffix)
                    if params in required:
                        # Runs arrive newest first and a retry can overlap an earlier run of the same revision
                        record.setdefault(params, {}).setdefault(metric, value)
            if all(metrics.issubset(record.get(params, ())) for params, metrics in required.items()):
                complete.add(commit_hash)
                if len(complete) >= self.max_valid_revisions:
                    break

        if self.wandb_filters and not complete:
            raise ValueError("No complete baseline matches the W&B filters.")
        return records_by_commit_hash

    def build_table(
        self,
        alias: str,
        metric: str,
        results: BenchmarkResults,
        records_by_commit_hash: dict[str, BenchmarkResults],
        sign: int,
    ) -> tuple[list[str], bool, bool]:
        markdown_rows = []
        rows = []
        alert_found, reg_found = False, False

        values = {params: metrics[metric] for params, metrics in results.items() if metric in metrics}
        if not values:
            raise ValueError(f"No {metric} measurements found in the benchmark artifacts.")
        if len(values) < len(results):
            print(f"Found {metric} for {len(values)} of {len(results)} configurations.", file=sys.stderr)
        config_param_names = merge_string_tuples(tuple(tuple(params) for params in values))
        header_cells = (
            "status",
            *config_param_names,
            f"current {alias}",
            f"baseline {alias} [last (mean \u00b1 95% margin)] (*1)",
            f"\u0394 {alias} (*2)",
        )
        header = "| " + " | ".join(header_cells) + " |"
        align = "|:------:|" + "|".join([":---" for _ in config_param_names]) + "|---:|---:|---:|"

        baselines = set()
        for params in sorted(values, key=SortKey(config_param_names)):
            value_cur = values[params]
            value_repr = fmt_num(value_cur)

            params_repr = [params.get(k, "-") for k in config_param_names]
            row_data = {
                **dict(zip(config_param_names, params_repr)),
                "current": value_cur,
                "baseline_last": None,
                "baseline_mean": None,
                "baseline_min": None,
                "baseline_max": None,
                "status": None,
            }

            # A configuration can have a newer compile time than frame rate
            values_prev = []
            for commit, record in records_by_commit_hash.items():
                if metric in record.get(params, ()):
                    values_prev.append(record[params][metric])
                    baselines.add(commit)
                    if len(values_prev) == self.max_valid_revisions:
                        break
            if values_prev:
                value_last = values_prev[0]
                value_ref = statistics.fmean(values_prev)
                delta = (value_cur - value_last) / value_last * 100.0

                row_data["baseline_last"] = value_last

                stats_repr = fmt_num(value_last)
                delta_repr = f"{delta:+.1f}%"
                if len(values_prev) >= self.max_valid_revisions:
                    row_data["baseline_mean"] = value_ref
                    row_data["baseline_min"] = min(values_prev)
                    row_data["baseline_max"] = max(values_prev)

                    if len(values_prev) > 1:
                        value_ci95 = statistics.stdev(values_prev) / math.sqrt(len(values_prev)) * 1.96
                        stats_repr += f" ({fmt_num(value_ref)} \u00b1 {fmt_num(value_ci95)})"
                    if sign * delta < -self.metrics_tol[metric]:
                        row_data["status"] = "regression"

                        delta_repr = f"**{delta_repr}**"
                        picto = "\U0001f534"
                        reg_found = True
                    elif sign * delta > self.metrics_tol[metric]:
                        row_data["status"] = "alert"

                        delta_repr = f"**{delta_repr}**"
                        picto = "\u26a0\ufe0f"
                        alert_found = True
                    else:
                        row_data["status"] = "ok"

                        picto = "\u2705"
                else:
                    row_data["status"] = "n/a"

                    picto = "\u2139\ufe0f"
            else:
                picto, stats_repr, delta_repr = "\u2139\ufe0f", "---", "---"

            markdown_rows.append("| " + " | ".join((picto, *params_repr, value_repr, stats_repr, delta_repr)) + " |")
            rows.append(row_data)

        revisions = [sha for sha in records_by_commit_hash if sha in baselines]
        baseline_block = [f"**Baselines considered:** **{len(revisions)}** commits"]
        baseline_block.extend(f"- Commit {i}: {sha}" for i, sha in enumerate(revisions, start=1))

        with self.csv_out_file_by_metric_name[metric].open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        return [header, align] + markdown_rows + [""] + baseline_block, reg_found, alert_found


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-filters", type=json.loads, default={})
    parser.add_argument("--speed-artifacts-dir", type=str, required=True)
    parser.add_argument("--mem-artifacts-dir", type=str, required=True)
    parser.add_argument(
        "--max-valid-revisions",
        type=int,
        default=10,
        help="limits how many git commits are used to build the baseline statistics",
    )
    parser.add_argument("--max-fetch-revisions", type=int, default=10)
    parser.add_argument("--runtime-fps-regression-tolerance-pct", type=float, default=10)
    parser.add_argument("--compile-time-regression-tolerance-pct", type=float, default=10)
    parser.add_argument("--mem-regression-tolerance-pct", type=float, default=10)
    parser.add_argument("--check-body-path", type=str, required=True)
    parser.add_argument("--csv-runtime-fps-path", type=str, required=True)
    parser.add_argument("--csv-compile-time-path", type=str, required=True)
    parser.add_argument("--csv-mem-path", type=str, required=True)
    parser.add_argument("--exit-code-regression", type=int, default=42)
    parser.add_argument("--exit-code-alert", type=int, default=43)
    parser.add_argument("--dev-skip-speed", action="store_true")
    parser.add_argument("--dev-allow-all-branches", action="store_true")
    args = parser.parse_args()
    if not args.wandb_project.strip():
        parser.error("--wandb-project must not be empty")

    alarm = Alarm(args=args)

    speed = parse_results_files(alarm.speed_artifacts_dir.rglob("speed_test*.txt"), SPEED_METRICS)
    if not speed:
        raise ValueError("No speed measurements found in the benchmark artifacts.")
    memory_paths = list(alarm.mem_artifacts_dir.rglob("mem_test*.txt"))
    if not memory_paths:
        raise ValueError("No memory artifacts found.")
    memory = parse_results_files(memory_paths, MEMORY_METRICS)
    speed_history = {} if alarm.dev_skip_speed else alarm.fetch_wandb_data(speed, run_name_prefix="speed-")
    memory_history = alarm.fetch_wandb_data(memory, run_name_prefix="mem-") if memory else {}

    reg_found, alert_found = False, False
    tables = []
    thresholds = []
    for metric, title, alias, sign, results, history in (
        (alarm.metric_runtime_fps, "Runtime FPS", "FPS", 1, speed, speed_history),
        (alarm.metric_compile_time, "Compile Time", "compile", -1, speed, speed_history),
        (alarm.metric_max_mem_mb, "Memory usage", "memory", -1, memory, memory_history),
    ):
        if not results:
            continue
        table, regression, alert = alarm.build_table(alias, metric, results, history, sign)
        tables.extend((f"### {title}", *table, ""))
        thresholds.append(f"{alias} \u00b1 {alarm.metrics_tol[metric]:.0f}%")
        reg_found |= regression
        alert_found |= alert

    check_body = "\n".join(
        [
            f"Thresholds: {', '.join(thresholds)}",
            "",
            *tables,
            f"- (*1) Last selected baseline and statistics over {alarm.max_valid_revisions} revisions when available.",
            "- (*2) \u0394: relative difference from the selected baseline, (PR - baseline) / baseline * 100%.",
        ]
    )

    alarm.check_body_path.write_text(check_body + "\n", encoding="utf-8")

    if reg_found:
        sys.exit(int(args.exit_code_regression))

    if alert_found:
        sys.exit(int(args.exit_code_alert))

    sys.exit(0)
