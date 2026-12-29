# LICENSE HEADER MANAGED BY add-license-header
#
# Copyright 2018 Kornia Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Render docs/source/get-started/performance.rst from benchmarks/results/**.json."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benchmarks" / "results"
OUT = REPO / "docs" / "source" / "get-started" / "performance.rst"
LLMS_FULL = REPO / "docs" / "source" / "_extra" / "llms-full.txt"

BEGIN, END = "<!-- BENCH:BEGIN -->", "<!-- BENCH:END -->"

#: Directory under ``benchmarks/results/`` holding snapshots that are kept for history but are no
#: longer published. A snapshot is identified by its kornia version **and** its ``git_commit``: a
#: version directory spans many commits, so a run taken before a change that altered an op's speed
#: is stale even though it sits in the current version's directory and carries a recent date.
SUPERSEDED_DIR = "superseded"

INTRO = """\
Performance
===========

Numbers below are generated at docs-build time from the committed benchmark result files in
``benchmarks/results/`` — median wall clock over repeated runs with device synchronization and
recorded hardware/software metadata (see ``benchmarks/README.md`` for methodology). Kornia's
regime is batched float tensors on an accelerator, differentiable end-to-end; OpenCV and
albumentations win the single-image uint8 CPU regime and we publish those losses too.

.. warning::

   Each table is a snapshot of one machine. Before contributing a run: close other applications,
   use mains power, and let the machine cool. Expect run-to-run variance (about ±5% on CPU and
   up to ±30% on MPS). Never compare numbers across machines — only across columns of one table.
   Only aggregate load metrics (load average, memory) are recorded, never process names.

Reproduce or contribute a machine with::

   python benchmarks/<dir>/<script>.py --device <cpu|cuda|mps> --contribute benchmarks/results

Most suites are a ``flagship.py``; ``benchmarks/README.md`` maps each suite to its script.

CPU: large batches and the memory allocator
-------------------------------------------

With glibc on Linux, an operation whose temporaries are large gets them as fresh memory from the operating system on
every call and faults it in page by page: glibc serves a buffer above its mmap threshold (which rises to at most 32 MiB
on 64-bit systems) with a fresh mapping and unmaps it when it is freed, and it returns the free top of its heap to the
system once that exceeds the trim threshold. Smaller temporaries stop faulting once those thresholds have adapted to the
process, so a fresh process overstates their cost. Comparing ``resource.getrusage(resource.RUSAGE_SELF).ru_minflt``
before and after a call counts its faults. At batch 32 of 256 x 256 float32 images with 4 threads, on an i7-14700K under
WSL2 with torch 2.14, ``bilateral_blur`` took 544 ms per call, ``ssim`` 270 ms and ``dice_loss`` 390 ms (the median of
three processes), faulting 440,000 to 730,000 pages per call; with those per-call faults removed by::

   GLIBC_TUNABLES=glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=68719476736 python train.py

they took 344 ms, 135 ms and 214 ms, with no faults per call after the first. The setting keeps freed memory in the
process, so its resident memory stays at its peak. Loading jemalloc or tcmalloc through ``LD_PRELOAD`` is an
alternative, not measured here. Faults cost less on native Linux than under WSL2. This is glibc's behaviour: macOS uses
another allocator and is not covered here, and CUDA tensors come from PyTorch's caching allocator, which keeps freed
blocks.

"""


def load_results(results_root: Path) -> dict[str, dict[str, dict]]:
    """Committed snapshots by version directory, excluding anything under ``superseded/``.

    Superseded runs keep their version directory name inside ``superseded/`` so the schema rules
    still apply to them; skipping them by path keeps them out of the page and the digest.
    """
    root = Path(results_root)
    out: dict[str, dict[str, dict]] = {}
    for path in sorted(root.rglob("*.json")):
        if SUPERSEDED_DIR in path.relative_to(root).parts[:-1]:
            continue
        out.setdefault(path.parent.name, {})[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return out


def _version_key(v: str) -> tuple:
    # pad to three numeric parts so digit-less dirs (e.g. "unknown") stay comparable
    nums = ([int(x) for x in re.findall(r"\d+", v)[:3]] + [0, 0, 0])[:3]
    is_final = not re.search(r"(rc|a|b|dev)\d*$", v)
    return (*nums, is_final, v)


def latest_version(versions: list[str]) -> str:
    return max(versions, key=_version_key)


def published_results(data: dict[str, dict[str, dict]]) -> dict[str, tuple[str, dict]]:
    """The published snapshot of each ``<suite>--<machine>--<device>`` file, with its version directory.

    A release re-measures only the suites its changes reach, so its version directory can hold a subset of the
    files. Each file name then takes its newest version directory. Only the machines of the latest directory are
    published: runs of machines it does not measure stay in the older directories, unpublished.
    """
    if not data:
        return {}
    latest = latest_version(list(data))
    machines = {fname[:-5].split("--")[1] for fname in data[latest]}
    out: dict[str, tuple[str, dict]] = {}
    for version in sorted(data, key=_version_key):
        for fname, payload in data[version].items():
            if fname[:-5].split("--")[1] in machines:
                out[fname] = (version, payload)
    return dict(sorted(out.items()))


def _versions_label(published: dict[str, tuple[str, dict]]) -> str:
    versions = sorted({version for version, _ in published.values()}, key=_version_key, reverse=True)
    return ", ".join(versions)


#: Row fields that identify the measurement rather than the configuration it was taken at.
MEASUREMENT_FIELDS = frozenset({"op", "backend", "median_us", "iqr_us", "throughput_per_s", "error"})


def _extra_config_fields(rows: list[dict]) -> list[str]:
    """Config fields besides ``batch`` that differ between rows of one result file.

    ``op`` plus ``batch`` identifies a row in a suite that sweeps batch size alone, which is what
    the flagship suites do; a suite sweeping a second axis (``feature-laf-ops`` varies ``n_lafs``
    at a fixed batch) would otherwise collapse two configs onto one row and render whichever came
    last. Fields that are constant across the file -- image size, dtype -- stay out of the label
    and are already disclosed in the metadata line above the table.
    """
    keys = [k for k in dict.fromkeys(k for r in rows for k in r) if k not in MEASUREMENT_FIELDS and k != "batch"]
    return [k for k in keys if len({repr(r.get(k)) for r in rows}) > 1]


def _config_key(row: dict, extra: list[str]) -> tuple:
    return (row["op"], row["batch"], *(repr(row.get(k)) for k in extra))


def _config_label(row: dict, extra: list[str]) -> str:
    label = f"{row['op']} @ {row['batch']}"
    if extra:
        label += " (" + ", ".join(f"{k}={row.get(k)}" for k in extra) + ")"
    return label


def _table(payload: dict) -> str:
    rows = payload["results"]
    backends = list(dict.fromkeys(r["backend"] for r in rows))
    extra = _extra_config_fields(rows)
    lines = [".. list-table::", "   :header-rows: 1", "", "   * - op @ batch"]
    lines += [f"     - {b}" for b in backends]
    cells = {(_config_key(r, extra), r["backend"]): r.get("throughput_per_s") for r in rows}
    labels = {_config_key(r, extra): _config_label(r, extra) for r in rows}
    for key in dict.fromkeys(_config_key(r, extra) for r in rows):
        lines.append(f"   * - {labels[key]}")
        for b in backends:
            v = cells.get((key, b))
            lines.append(f"     - {v:.0f}" if isinstance(v, (int, float)) else "     - —")
    return "\n".join(lines) + "\n"


def render_page(results_root: Path) -> str:
    data = load_results(results_root)
    if not data:
        return INTRO + "\nNo benchmark results are committed yet.\n"
    version = latest_version(list(data))
    published = published_results(data)
    parts = [INTRO, f"Results for kornia {version}\n{'-' * (20 + len(version))}\n"]
    used = {v for v, _ in published.values()}
    if used != {version}:
        parts.append(
            f"A release re-measures the suites its changes reach; the others keep the snapshot of the release that "
            f"last changed them. These results come from kornia {_versions_label(published)}, and each table names "
            "the kornia version and commit it measured.\n"
        )
    for fname, (_, payload) in published.items():
        suite, slug, device = fname[:-5].split("--")
        meta = payload["metadata"]
        parts.append(f"\n{suite} — {slug} ({device})\n{'^' * (len(suite) + len(slug) + len(device) + 6)}\n")
        parts.append(
            f"``{meta['platform']}`` — torch {meta['torch']}, kornia {meta['kornia']}, "
            f"commit ``{meta['git_commit']}``, {meta['timestamp_utc'][:10]}, "
            f"throughput in {meta.get('units') or 'items/s'}\n\n"
        )
        parts.append(_table(payload))
    older = sorted(set(data) - used, key=_version_key)
    if older:
        parts.append("\nOlder result sets in git: " + ", ".join(f"``benchmarks/results/{v}/``" for v in older) + "\n")
    if (Path(results_root) / SUPERSEDED_DIR).is_dir():
        parts.append(
            f"\nSnapshots measured before a change that altered the numbers they report are kept, unpublished, in "
            f"``benchmarks/results/{SUPERSEDED_DIR}/`` — see the README there for what replaced each one.\n"
        )
    return "\n".join(parts)


def _digest(results_root: Path) -> str:
    data = load_results(results_root)
    if not data:
        return "- No committed benchmark results yet.\n"
    published = published_results(data)
    versions = _versions_label(published)
    where = " and ".join(f"`benchmarks/results/{v}/`" for v in versions.split(", "))
    lines = [f"- Result set: kornia {versions}, committed in {where} (per-machine"]
    lines += ["  snapshots, the newest of each suite; reproduce with `python benchmarks/<dir>/<script>.py"]
    lines += ["  --contribute benchmarks/results`, the script each suite maps to in `benchmarks/README.md`)."]
    for fname, (_, payload) in published.items():
        suite, slug, device = fname[:-5].split("--")
        meta = payload["metadata"]
        rows = [r for r in payload["results"] if isinstance(r.get("throughput_per_s"), (int, float))]
        if not rows:
            continue
        best = max(rows, key=lambda r: r["throughput_per_s"])
        # "kornia (eager)" and "kornia (compiled)", not the separate "kornia-rs" baseline
        kornia_rows = [r for r in rows if r["backend"].startswith("kornia (")]
        worst = min(kornia_rows, key=lambda r: r["throughput_per_s"]) if kornia_rows else None
        extra = _extra_config_fields(rows)
        units = meta.get("units") or "items/s"

        def _at(row: dict, extra: list[str] = extra) -> str:
            tail = "".join(f",{k}={row.get(k)}" for k in extra)
            return f"{row['op']}@{row['batch']}{tail}"

        # kornia version + commit, not only the date: one version directory spans many commits, so
        # the date alone cannot tell a reader which implementation a line describes.
        line = (
            f"- {suite} on {slug}/{device} (kornia {meta['kornia']} @ {meta['git_commit']}, "
            f"{meta['timestamp_utc'][:10]}): fastest overall "
            f"{best['backend']} {_at(best)} at {best['throughput_per_s']:.0f} {units}"
        )
        if worst is not None:
            line += f"; slowest kornia op {_at(worst)} at {worst['throughput_per_s']:.0f} {units}"
        lines.append(line + ".")
    return "\n".join(lines) + "\n"


def refresh_llms(llms_path: Path, results_root: Path) -> None:
    text = Path(llms_path).read_text(encoding="utf-8")
    if BEGIN not in text or END not in text or text.index(BEGIN) > text.index(END):
        raise RuntimeError(f"markers {BEGIN}/{END} not found (in order) in {llms_path}")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    Path(llms_path).write_text(f"{head}{BEGIN}\n{_digest(results_root)}{END}{tail}", encoding="utf-8", newline="\n")


def main() -> None:
    # Explicit UTF-8 and LF: on Windows the defaults are the locale code page (cp1252) and CRLF.
    OUT.write_text(render_page(RESULTS), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if "--refresh-llms" in sys.argv:
        refresh_llms(LLMS_FULL, RESULTS)
    else:
        main()
