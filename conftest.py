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

import contextlib
import functools
import importlib.util
import os
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from functools import partial
from itertools import product
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
import torch
from torch.distributions import Distribution

import kornia
from kornia.core.download import load_state_dict_from_url

from testing import conformance, conformance_promise
from testing.doctest_downloads import DOWNLOAD_ENV_VAR, downloads_allowed, install_download_guard, skip_reason
from testing.half_precision_ci import (
    FailureRecorder,
    KnownFailureTracker,
    ManifestProfile,
    get_profile,
    seed_test_rng,
)
from testing.known_failures import mark_known_failures
from testing.reference_data import TEST_CHECKPOINT_URLS, TEST_DATA_URLS, load_reference_data

try:
    import torch._dynamo

    _backends_non_experimental = torch._dynamo.list_backends()
except ImportError:
    _backends_non_experimental = []


# The CLIDD Triton kernels import ``triton`` at import time, and torch installs it only on Linux: skip the module in
# ``--doctest-modules`` collection elsewhere. It has no doctests; kornia imports it only when the kernels run.
collect_ignore = [] if importlib.util.find_spec("triton") else ["kornia/feature/clidd/_triton.py"]

WEIGHTS_CACHE_DIR = "weights/"


def get_test_devices() -> dict[str, torch.device]:
    """Create a dictionary with the devices to test the source code.

    CUDA devices will be tested only if the current hardware supports it.

    Returns:
        Dictionary mapping device names to torch.device objects.
    """
    devices: dict[str, torch.device] = {"cpu": torch.device("cpu")}

    if torch.cuda.is_available():
        devices["cuda"] = torch.device("cuda:0")

    if kornia.core.utils.xla_is_available():
        import torch_xla.core.xla_model as xm

        devices["tpu"] = xm.xla_device()

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices["mps"] = torch.device("mps:0")

    return devices


@functools.cache
def available_test_devices() -> dict[str, torch.device]:
    """Return :func:`get_test_devices`, probed on first use.

    The probe initializes the CUDA driver, which fixes the visible devices for the process. Deferring it to the
    first use lets :func:`_hide_cuda_from_cpu_only_runs` set ``CUDA_VISIBLE_DEVICES`` from ``pytest_configure``.
    """
    return get_test_devices()


def _hide_cuda_from_cpu_only_runs(config) -> None:
    """Hide CUDA devices from a run whose ``--device`` selection does not include CUDA.

    The first ``torch.compile`` call initializes a CUDA context even when every tensor is on the CPU: Dynamo saves
    and restores the CUDA RNG state around each frame. On a busy GPU that context fails with "CUDA error: out of
    memory" in a CPU test. A CPU-only selection has no use for the GPU, so it gets none; tests that reach CUDA
    without the ``device`` fixture run in CUDA runs instead. Must run before anything probes CUDA, and keeps a
    ``CUDA_VISIBLE_DEVICES`` the caller set. xdist workers and per-test subprocesses inherit the setting.
    """
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return
    selected = set(config.getoption("--device").split(","))
    if selected & {"all", "cuda"}:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def get_test_dtypes() -> dict[str, torch.dtype]:
    """Create a dictionary with the dtypes to test.

    Returns:
        Dictionary mapping dtype names to torch.dtype objects.
    """
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
    }


# setup the devices to test the source code

TEST_DTYPES: dict[str, torch.dtype] = get_test_dtypes()
TEST_OPTIMIZER_BACKEND = {"", None, "jit", *_backends_non_experimental}
# Combinations of device and dtype to be excluded from testing.
# Example: DEVICE_DTYPE_BLACKLIST = {('cpu', 'float16')}
DEVICE_DTYPE_BLACKLIST: set[tuple[str, ...]] = set()

# A test that fails a CUDA device-side assert on purpose, after which its process cannot use CUDA: on CUDA it always
# runs in a fresh subprocess, through the runner of --isolate-half-precision (see _is_subprocess_isolated_test).
CUDA_DEVICE_ASSERT_MARKER = "cuda_device_assert"


@pytest.fixture
def device(device_name) -> torch.device:
    """Return device for testing, skipping if device is unavailable."""
    devices = available_test_devices()
    if device_name not in devices:
        pytest.skip(f"Device '{device_name}' is not available on this system")
    return devices[device_name]


@pytest.fixture
def restore_torch_rng(request):
    """Keep explicitly opted-in tests from shifting later CPU/CUDA/MPS random draws (#4446)."""
    cpu_state = torch.random.get_rng_state()
    # Initialize available generators before snapshotting: a test can make the first accelerator draw. A CUDA test
    # marked cuda_device_assert ends the CUDA context of its own process, so it has no later CUDA draw to protect, and
    # restoring the generators would raise its device-side assert again.
    callspec = getattr(request.node, "callspec", None)
    ends_cuda_context = (
        request.node.get_closest_marker(CUDA_DEVICE_ASSERT_MARKER) is not None
        and callspec is not None
        and callspec.params.get("device_name") == "cuda"
    )
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and not ends_cuda_context else None
    mps_state = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    try:
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)


@pytest.fixture
def dtype(dtype_name) -> torch.dtype:
    """Return dtype for testing."""
    return TEST_DTYPES[dtype_name]


@pytest.fixture(autouse=True)
def keep_distribution_validation():
    """Leave ``torch.distributions`` argument validation as each test found it.

    The first Dynamo entry in a process, ``torch.compile`` included, runs a one-time setup that calls
    ``Distribution.set_default_validate_args(False)`` process-wide. Without this fixture every test after
    that entry runs with validation off, so a test pinned on a validation error passes or fails depending
    on whether a compile test ran before it in the session.
    """
    validate_args = Distribution._validate_args
    try:
        yield
    finally:
        if Distribution._validate_args != validate_args:
            Distribution.set_default_validate_args(validate_args)


@pytest.fixture
def torch_optimizer(optimizer_backend):
    """Return torch optimizer based on backend selection.

    Args:
        optimizer_backend: The optimization backend ('jit', 'inductor', etc.)

    Returns:
        A function that optimizes/compiles torch modules or functions.
    """
    if not optimizer_backend:
        return lambda x: x

    if optimizer_backend == "jit":
        if not hasattr(torch.jit, "script"):
            pytest.skip("PyTorch 2.16 removed torch.jit.script")
        return torch.jit.script

    torch._dynamo.reset()
    return partial(torch.compile, backend=optimizer_backend)


@pytest.fixture
def cudnn_tf32_follows_option(request):
    """Assert that cuDNN precision follows the session's opt-in TF32 setting."""
    if torch.backends.cudnn.allow_tf32 != request.config.getoption("--tf32"):
        pytest.fail("cuDNN TF32 setting does not match --tf32")


def _parse_test_option(config, option: str, all_values: dict | set) -> list[str]:
    """Parse a test option from CLI, expanding 'all' to full list."""
    raw_value = config.getoption(option)
    if raw_value == "all":
        return list(all_values.keys()) if isinstance(all_values, dict) else list(all_values)
    return raw_value.split(",")


def _explicit_option_value(args: tuple[str, ...], option: str) -> str | None:
    """Return an explicitly supplied pytest option value, if present."""
    for index, argument in enumerate(args):
        if argument.startswith(f"{option}="):
            return argument.partition("=")[2]
        if argument == option and index + 1 < len(args):
            return args[index + 1]
    return None


def _configure_known_failure_profile(config) -> ManifestProfile | None:
    """Resolve and apply a CPU-half profile before pytest generates parameter IDs."""
    profile_name = config.getoption("--known-failure-profile")
    verify = config.getoption("--verify-known-failures")
    record = config.getoption("--record-known-failures")
    if profile_name is None:
        if verify or record:
            raise pytest.UsageError("selected complete mode requires --known-failure-profile")
        return None

    try:
        profile = get_profile(profile_name)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error

    args = tuple(config.invocation_params.args)
    required = {"device": "cpu", "dtype": profile.dtype}
    for name, expected in required.items():
        option = f"--{name}"
        environment_name = f"KORNIA_TEST_{name.upper()}"
        explicit = _explicit_option_value(args, option)
        if explicit is None:
            explicit = os.environ.get(environment_name)
        if explicit is not None and explicit != expected:
            raise pytest.UsageError(
                f"explicit {name}={explicit} conflicts with profile {profile.name}, which requires {name}={expected}"
            )
        setattr(config.option, name, expected)
    return profile


def _validate_complete_known_failure_run(config, option: str) -> None:
    normalized_args = set()
    for arg in config.args:
        target = Path(arg.split("::", maxsplit=1)[0])
        if target.is_absolute():
            with contextlib.suppress(ValueError):
                target = target.relative_to(config.rootpath)
        normalized_args.add(target.as_posix().removeprefix("./").rstrip("/"))
    if normalized_args != {"tests"}:
        raise pytest.UsageError(f"{option} requires exactly the full tests/ target")

    partial_options = {
        "-k": config.option.keyword,
        "-m": config.option.markexpr,
        "--deselect": config.option.deselect,
        "--maxfail/-x": config.option.maxfail,
        "--lf": getattr(config.option, "lf", None),
        "--ff": getattr(config.option, "failedfirst", None),
        "--collect-only": config.option.collectonly,
        "--ignore": getattr(config.option, "ignore", None),
        "--ignore-glob": getattr(config.option, "ignore_glob", None),
        "xdist": getattr(config.option, "numprocesses", None),
        "-p": getattr(config.option, "plugins", None),
        "--skip-onnx": getattr(config.option, "skip_onnx", None),
    }
    active = [name for name, value in partial_options.items() if value]
    if active:
        raise pytest.UsageError(f"{option} does not allow partial-selection options; remove: {', '.join(active)}")


def pytest_configure(config) -> None:
    """Apply known-failure profiles before pytest_generate_tests reads device and dtype."""
    _hide_cuda_from_cpu_only_runs(config)
    config._conformance = {}
    for promise in conformance_promise.PROMISES:
        try:
            config._conformance[promise.marker] = conformance.selection(config, promise)
        except ValueError as error:
            raise pytest.UsageError(str(error)) from error
        if config._conformance[promise.marker]:
            plugin = conformance.KnownFailurePlugin(promise)
            config.pluginmanager.register(plugin, f"{promise.field}-conformance-known-failures")
    # The ONNX conformance cases have "onnx" in their node IDs, so --skip-onnx would deselect every selected case.
    onnx_conformance = conformance_promise.ONNX
    if config.getoption("--skip-onnx") and config._conformance[onnx_conformance.marker]:
        raise pytest.UsageError(
            f"--skip-onnx (KORNIA_TEST_SKIP_ONNX) deselects every case {onnx_conformance.option} selects; drop one"
        )
    profile = _configure_known_failure_profile(config)
    config._known_failure_profile = profile
    if profile is None:
        return

    focus = config.getoption("--xfail-known-failures")
    verify = config.getoption("--verify-known-failures")
    record = config.getoption("--record-known-failures")
    if sum((bool(focus), bool(verify), bool(record))) != 1:
        raise pytest.UsageError(
            "a CPU-half profile requires exactly one of --xfail-known-failures, "
            "--verify-known-failures, or --record-known-failures"
        )
    if os.environ.get("KORNIA_TEST_OPTIMIZER", "").strip() or config.getoption("--runslow"):
        raise pytest.UsageError("CPU-half profiles require KORNIA_TEST_OPTIMIZER to be unset and --runslow disabled")
    if getattr(config.option, "numprocesses", None):
        raise pytest.UsageError("CPU-half profiles do not support xdist")

    if verify or record:
        _validate_complete_known_failure_run(config, "--verify-known-failures" if verify else "--record-known-failures")
    manifest_override = config.getoption("--known-failure-manifest")
    if record and manifest_override:
        raise pytest.UsageError("--known-failure-manifest is a replay override and cannot be used while recording")
    if focus or verify:
        manifest_path = Path(manifest_override) if manifest_override else profile.manifest_path
        try:
            tracker = KnownFailureTracker(
                profile,
                manifest_path,
                mode="complete" if verify else "focus",
                selectors=() if verify else config.args,
                rootpath=config.rootpath,
            )
        except (OSError, ValueError) as error:
            raise pytest.UsageError(str(error)) from error
        config.pluginmanager.register(tracker, "known-half-precision-failure-tracker")
    else:
        try:
            recorder = FailureRecorder(profile, Path(record), rootpath=config.rootpath)
        except (OSError, ValueError) as error:
            raise pytest.UsageError(str(error)) from error
        config.pluginmanager.register(recorder, "half-precision-failure-recorder")


def pytest_generate_tests(metafunc) -> None:
    """Generate test parametrization based on fixtures and CLI options."""
    # Build list of (fixture_name, values) for fixtures that are used
    params: list[tuple[str, list]] = []

    if "device_name" in metafunc.fixturenames:
        params.append(("device_name", _parse_test_option(metafunc.config, "--device", available_test_devices())))
    if "dtype_name" in metafunc.fixturenames:
        params.append(("dtype_name", _parse_test_option(metafunc.config, "--dtype", TEST_DTYPES)))
    if "optimizer_backend" in metafunc.fixturenames:
        params.append(("optimizer_backend", _parse_test_option(metafunc.config, "--optimizer", TEST_OPTIMIZER_BACKEND)))

    if not params:
        return

    # Single parameter: pass values directly (not as tuples)
    if len(params) == 1:
        name, values = params[0]
        metafunc.parametrize(name, values)
        return

    # Multiple parameters: generate combinations and filter blacklisted ones
    names = ",".join(name for name, _ in params)
    values = [v for _, v in params]
    combinations = [combo for combo in product(*values) if combo[:2] not in DEVICE_DTYPE_BLACKLIST]
    metafunc.parametrize(names, combinations)


def _apply_device_skips(items) -> None:
    """Skip the test classes a device cannot run at all, before they are executed."""
    # gradcheck requires float64. MPS does not support it at all, and XLA lowers a float64 request
    # to float32, where gradcheck's default eps=1e-6 makes the numerical Jacobian invalid — so a
    # float64 gradcheck on the tpu fixture fails for a pure precision reason. Skip on both.
    skip_gradcheck = pytest.mark.skip(reason="gradcheck requires float64, which this device does not compute in")
    # MPS does not support complex128 (cdouble); skip tests parametrized with it
    skip_mps_cdouble = pytest.mark.skip(reason="MPS does not support complex128 (cdouble)")
    # MPS autocast uses float16 and does not preserve original dtype — skip autocast tests on MPS
    skip_mps_autocast = pytest.mark.skip(reason="MPS autocast changes dtype to float16, not supported the same way")

    for item in items:
        name = item.name.lower()
        on_mps = "[mps" in item.nodeid
        if "gradcheck" in name and (on_mps or "[tpu" in item.nodeid):
            item.add_marker(skip_gradcheck)
        if on_mps and "cdtype1" in item.nodeid:
            item.add_marker(skip_mps_cdouble)
        if on_mps and "autocast" in name:
            item.add_marker(skip_mps_autocast)


def _deselect_cuda_device_assert_dtypes(config, items) -> None:
    """Collect a CUDA test marked cuda_device_assert for one dtype of the matrix only."""
    # A CUDA test marked cuda_device_assert costs a fresh process (about 4 seconds), and whether a value check fires
    # does not depend on the dtype, so on CUDA it runs for one dtype of the matrix: float32 when selected, else the
    # first one. Items without a dtype_name parameter, and other devices, keep every case.
    selected_dtypes = _parse_test_option(config, "--dtype", TEST_DTYPES)
    kept_dtype = "float32" if "float32" in selected_dtypes else selected_dtypes[0]
    device_assert_items = []
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        if (
            params.get("device_name") == "cuda"
            and params.get("dtype_name", kept_dtype) != kept_dtype
            and item.get_closest_marker(CUDA_DEVICE_ASSERT_MARKER) is not None
        ):
            device_assert_items.append(item)
    if device_assert_items:
        config.hook.pytest_deselected(items=device_assert_items)
        device_assert_ids = {id(item) for item in device_assert_items}
        items[:] = [item for item in items if id(item) not in device_assert_ids]
        reporter = config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(
                f"deselected {len(device_assert_items)} cuda_device_assert test(s) on CUDA: each runs in a fresh "
                f"process, so CUDA runs them for {kept_dtype} only.",
                yellow=True,
            )


def _is_device_agnostic(item) -> bool:
    """Return whether an accelerator-only run may deselect ``item`` because a CPU job runs the same code.

    ``uses_accelerator`` keeps a test: it reaches an accelerator without the ``device`` fixture (a hard-coded
    ``"cuda"`` tensor, a ``torch.cuda.is_available()`` guard, an MPS probe), so the accelerator leg is where it does
    its work. Otherwise a test marked ``device_agnostic`` goes, and so does one whose fixture closure has no
    ``device``: nothing hands it the selected device, so it repeats on the accelerator leg exactly what the CPU leg
    did. An item without a fixture closure (not a Python test function) is kept.
    """
    if item.get_closest_marker("uses_accelerator") is not None:
        return False
    # A test that applies only to accelerators (``applies_to(devices=("cuda",))``) has nothing to do on the CPU leg.
    if any(
        mark.kwargs.get("devices") is not None and "cpu" not in mark.kwargs["devices"]
        for mark in item.iter_markers(APPLIES_TO_MARKER)
    ):
        return False
    if item.get_closest_marker("device_agnostic") is not None:
        return True
    fixturenames = getattr(item, "fixturenames", None)
    if fixturenames is None:
        return False
    return "device" not in fixturenames and "device_name" not in fixturenames


APPLIES_TO_MARKER = "applies_to"


def _applies_to_selection(item, selected_devices: Sequence[str]) -> bool:
    """Return whether every ``applies_to`` mark of ``item`` accepts its device, dtype and parameters.

    ``@pytest.mark.applies_to(devices=..., dtypes=..., when=..., reason=...)`` declares the cases a test is written
    for. ``devices`` and ``dtypes`` name the accepted ``device_name`` and ``dtype_name`` values; a test without the
    ``device`` fixture is accepted when one of ``devices`` is in the run's ``--device`` selection. ``when`` receives
    the item's parameters (``device_name``, ``dtype_name`` and every ``parametrize`` argument) as a dict and returns
    whether the case applies. Marks stack: a class mark and a function mark must both accept.
    """
    params = getattr(getattr(item, "callspec", None), "params", {})
    for mark in item.iter_markers(APPLIES_TO_MARKER):
        devices = mark.kwargs.get("devices")
        if devices is not None:
            device_name = params.get("device_name")
            if device_name is None:
                if not set(devices) & set(selected_devices):
                    return False
            elif device_name not in devices:
                return False
        dtypes = mark.kwargs.get("dtypes")
        if dtypes is not None and params.get("dtype_name") not in (None, *dtypes):
            return False
        when = mark.kwargs.get("when")
        if when is not None and not when(params):
            return False
    return True


def _deselect_inapplicable(config, items, selected_devices: Sequence[str]) -> None:
    """Deselect the cases that an ``applies_to`` mark excludes, so they are not reported as skipped.

    A case outside a test's declared device, dtype or parameter scope is not a test that could not run: there is
    nothing to run. Deselecting it at collection keeps "skipped" for tests that could run in another environment
    (a missing optional package, a torch release, ``--runslow``).
    """
    inapplicable = [item for item in items if not _applies_to_selection(item, selected_devices)]
    if not inapplicable:
        return
    config.hook.pytest_deselected(items=inapplicable)
    inapplicable_ids = {id(item) for item in inapplicable}
    items[:] = [item for item in items if id(item) not in inapplicable_ids]


def pytest_collection_modifyitems(config, items):
    """Collect test options."""
    # Device-agnostic tests exercise CPU-only code regardless of the selected test device. Run
    # them once whenever CPU is part of the matrix instead of repeating the same work in every
    # accelerator job. --run-device-agnostic forces them back on, so an accelerator-only run can
    # still cover the whole suite when that is what the caller wants.
    selected_devices = _parse_test_option(config, "--device", available_test_devices())
    if "cpu" not in selected_devices and not config.getoption("--run-device-agnostic"):
        device_agnostic_items = [item for item in items if _is_device_agnostic(item)]
        if device_agnostic_items:
            config.hook.pytest_deselected(items=device_agnostic_items)
            device_agnostic_ids = {id(item) for item in device_agnostic_items}
            items[:] = [item for item in items if id(item) not in device_agnostic_ids]
            # Say so out loud. The deselected set is not incidental -- it holds the ONNX and
            # torch.export suites -- and a bare "N deselected" in the status line is easy to read
            # as noise, so an accelerator-only run should not look like a full-suite run.
            reporter = config.pluginmanager.get_plugin("terminalreporter")
            if reporter is not None:
                reporter.write_line(
                    f"deselected {len(device_agnostic_items)} device-agnostic test(s): they are marked "
                    "device_agnostic or take no device fixture, and CPU is not in --device. Pass "
                    "--run-device-agnostic (or KORNIA_TEST_RUN_DEVICE_AGNOSTIC=true) to run them here too.",
                    yellow=True,
                )

    _deselect_cuda_device_assert_dtypes(config, items)
    _deselect_inapplicable(config, items, selected_devices)

    # ONNX tests depend on the torch release (its exporters) and the onnx packages, not on the Python version or the
    # test dtype, so CI runs them on one CPU leg per torch release and passes --skip-onnx to the others. They are
    # recognised by name: a test whose node ID does not contain "onnx" keeps running everywhere.
    if config.getoption("--skip-onnx"):
        onnx_items = [item for item in items if "onnx" in item.nodeid.lower()]
        if onnx_items:
            config.hook.pytest_deselected(items=onnx_items)
            onnx_ids = {id(item) for item in onnx_items}
            items[:] = [item for item in items if id(item) not in onnx_ids]
            reporter = config.pluginmanager.get_plugin("terminalreporter")
            if reporter is not None:
                reporter.write_line(
                    f"deselected {len(onnx_items)} ONNX test(s) by --skip-onnx (KORNIA_TEST_SKIP_ONNX): another job "
                    "runs them on this torch release.",
                    yellow=True,
                )

    # Deselect dynamo/compile tests when no optimizer is specified
    # Check environment variable directly (not config option which has default "inductor")
    optimizer_env = os.environ.get("KORNIA_TEST_OPTIMIZER", "").strip()
    if not optimizer_env:
        # Filter out tests with "dynamo" or "compile" in their name
        items[:] = [item for item in items if "dynamo" not in item.name.lower() and "compile" not in item.name.lower()]

    # The ONNX and torch.compile conformance tests (#5819) are opt-in: --onnx-conformance and --compile-conformance
    # name the packages whose promised operators they run. When one is given, conformance.KnownFailurePlugin turns its
    # known failures into strict xfails.
    for promise in conformance_promise.PROMISES:
        if config._conformance[promise.marker]:
            continue
        conformance_items = [item for item in items if item.get_closest_marker(promise.marker) is not None]
        if conformance_items:
            config.hook.pytest_deselected(items=conformance_items)
            conformance_ids = {id(item) for item in conformance_items}
            items[:] = [item for item in items if id(item) not in conformance_ids]

    if config.getoption("--xfail-known-failures") and getattr(config, "_known_failure_profile", None) is None:
        devices = _parse_test_option(config, "--device", available_test_devices())
        dtypes = _parse_test_option(config, "--dtype", TEST_DTYPES)
        if len(devices) != 1 or len(dtypes) != 1:
            raise pytest.UsageError("--xfail-known-failures requires exactly one --device and one --dtype")
        try:
            tracker = mark_known_failures(items, devices[0], dtypes[0])
        except (OSError, ValueError) as error:
            raise pytest.UsageError(str(error)) from error
        config.pluginmanager.register(tracker, "known-failure-tracker")

    _apply_device_skips(items)

    tf32_enabled = config.getoption("--tf32")

    if not config.getoption("--runslow"):
        skip_slow = pytest.mark.skip(reason="need --runslow option to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)

    # Tests marked @pytest.mark.tf32 are known to produce incorrect results when
    # TF32 is active (torch.set_float32_matmul_precision("high")).  When running
    # without --tf32 (the default), mark them xfail so the suite stays green.
    # When --tf32 is explicitly passed, run them normally so the failures are visible.
    if not tf32_enabled:
        xfail_tf32 = pytest.mark.xfail(
            reason=(
                "This test is sensitive to TF32 (TensorFloat-32) precision reduction in CUDA matrix "
                "multiplications.  Run with --tf32 to reproduce the failure."
            ),
            strict=False,
        )
        for item in items:
            if "tf32" in item.keywords:
                item.add_marker(xfail_tf32)


def pytest_addoption(parser):
    """Add options with environment variable fallbacks.

    Environment variables (for CI/pixi integration):
        KORNIA_TEST_DEVICE: Device to test on (default: cpu)
        KORNIA_TEST_DTYPE: Data type to test (default: float32)
        KORNIA_TEST_OPTIMIZER: Optimizer backend (default: inductor)
        KORNIA_TEST_RUNSLOW: Run slow tests (default: false)
        KORNIA_TEST_TF32: Enable TF32 (TensorFloat-32) mode for CUDA matrix multiplications (default: false)
        KORNIA_DOCTEST_DOWNLOAD: Let doctests download model weights (default: false)
    """
    parser.addoption(
        "--known-failure-profile",
        action="store",
        help="Select an explicit known-failure profile such as cpu-float16.",
    )
    parser.addoption(
        "--verify-known-failures",
        action="store_true",
        help="Run the complete blocking known-failure verification for the selected profile.",
    )
    parser.addoption(
        "--record-known-failures",
        action="store",
        metavar="PATH",
        help="Record a complete known-failure candidate at a guarded, untracked PATH.",
    )
    parser.addoption(
        "--known-failure-manifest",
        action="store",
        metavar="PATH",
        help="Override the selected profile manifest for candidate replay.",
    )
    parser.addoption(
        "--device",
        action="store",
        default=os.environ.get("KORNIA_TEST_DEVICE", "cpu"),
        help="Device to run tests on (env: KORNIA_TEST_DEVICE)",
    )
    parser.addoption(
        "--dtype",
        action="store",
        default=os.environ.get("KORNIA_TEST_DTYPE", "float32"),
        help="Data type for tests (env: KORNIA_TEST_DTYPE)",
    )
    parser.addoption(
        "--optimizer",
        action="store",
        default=os.environ.get("KORNIA_TEST_OPTIMIZER", "inductor"),
        help="Optimizer backend (env: KORNIA_TEST_OPTIMIZER)",
    )
    parser.addoption(
        "--runslow",
        action="store_true",
        default=os.environ.get("KORNIA_TEST_RUNSLOW", "false").lower() == "true",
        help="Run slow tests (env: KORNIA_TEST_RUNSLOW)",
    )
    parser.addoption(
        "--tf32",
        action="store_true",
        default=os.environ.get("KORNIA_TEST_TF32", "false").lower() == "true",
        help=(
            "Enable TF32 (TensorFloat-32) mode for CUDA matrix multiplications and cuDNN convolutions. "
            "Tests marked @pytest.mark.tf32 are expected to fail under TF32 and are skipped unless this flag is set. "
            "(env: KORNIA_TEST_TF32)"
        ),
    )
    parser.addoption(
        "--doctest-download",
        action="store_true",
        default=downloads_allowed(os.environ),
        help=(
            "Let doctests download pretrained model weights. Without this flag a doctest that "
            "would hit the network is skipped instead, so `pixi run doctest` stays fast and "
            "offline-safe on a cold cache; doctests whose weights are already cached still run. "
            f"(env: {DOWNLOAD_ENV_VAR})"
        ),
    )
    parser.addoption(
        "--isolate-half-precision",
        action="store_true",
        default=os.environ.get("KORNIA_TEST_ISOLATE_HALF", "false").lower() == "true",
        help=(
            "Run float16/bfloat16 CUDA tests in fresh subprocesses via subprocess.run. "
            "Each test gets its own Python process with no shared CUDA state, so a "
            "device-side assert cannot contaminate subsequent tests. "
            "Without this flag, float16/bfloat16 CUDA tests are skipped. "
            "(env: KORNIA_TEST_ISOLATE_HALF)"
        ),
    )
    parser.addoption(
        "--run-device-agnostic",
        action="store_true",
        default=os.environ.get("KORNIA_TEST_RUN_DEVICE_AGNOSTIC", "false").lower() == "true",
        help=(
            "Run device-agnostic tests (marked device_agnostic, or taking no device fixture and not "
            "marked uses_accelerator) even when CPU is not part of the device matrix. "
            "They exercise CPU-only code, so an accelerator-only run deselects them by default "
            "to avoid repeating work the CPU job already did; pass this to run the whole suite "
            "on one device anyway. (env: KORNIA_TEST_RUN_DEVICE_AGNOSTIC)"
        ),
    )
    parser.addoption(
        "--skip-onnx",
        action="store_true",
        default=os.environ.get("KORNIA_TEST_SKIP_ONNX", "false").lower() == "true",
        help=(
            "Deselect every test whose node ID contains 'onnx'. CI passes it to the CPU jobs that share a torch "
            "release with a job that runs them. (env: KORNIA_TEST_SKIP_ONNX)"
        ),
    )
    for promise in conformance_promise.PROMISES:
        parser.addoption(
            promise.option,
            action="store",
            default=os.environ.get(promise.env_var, ""),
            metavar="PACKAGES",
            help=(
                f"Run the {promise.name} conformance test ({promise.test_file}, #5819) for these stable-core "
                "packages, comma-separated (geometry,color,...), or 'all'; it is deselected without this option. "
                f"(env: {promise.env_var})"
            ),
        )
    parser.addoption(
        "--xfail-known-failures",
        action="store_true",
        help=(
            "Strictly xfail the complete recorded baseline for the selected device and dtype. "
            "A new failure, changed exception, skipped pin, or fixed pin fails the run."
        ),
    )


def _setup_torch_compile() -> None:
    """Warm up torch.compile to reduce first-run latency in tests."""
    print("Setting up torch compile...")

    def _dummy_fn(x, y):
        return (x + y).sum()

    class _DummyModule(torch.nn.Module):
        def forward(self, x):
            return (x**2).sum()

    torch.compile(_dummy_fn)
    torch.compile(_DummyModule())


def pytest_sessionstart(session):
    """Start pytest session."""
    # Enable TF32 only when explicitly requested via --tf32 / KORNIA_TEST_TF32=true.
    #
    # TF32 (TensorFloat-32) truncates float32 inputs to a 10-bit mantissa before
    # CUDA matrix multiplications (torch.bmm, torch.mm, etc.), giving ~float16
    # mantissa precision for those ops.  This can cause test failures for
    # numerically sensitive operations even though the same test passes without TF32.
    # By default we run with full float32 precision so that tests are deterministic
    # and correct.  Use --tf32 to reproduce the behaviour of torch.compile("high")
    # and to run the @pytest.mark.tf32-marked tests.
    if session.config.getoption("--tf32"):
        torch.set_float32_matmul_precision("high")
    # cuDNN allows TF32 by default independently of matmul precision; keep it opt-in too.
    torch.backends.cudnn.allow_tf32 = session.config.getoption("--tf32")

    # Warm torch.compile only for explicit optimizer jobs. Ordinary jobs deselect compile tests,
    # while subprocess mode also avoids startup overhead and captured-output pollution.
    should_warm_compile = bool(os.environ.get("KORNIA_TEST_OPTIMIZER", "").strip()) and not os.environ.get(
        "KORNIA_TEST_IN_SUBPROCESS"
    )
    if should_warm_compile:
        try:
            _setup_torch_compile()
        except RuntimeError as ex:
            if "not yet supported for torch.compile" not in str(ex) and "Dynamo is not supported on Python" not in str(
                ex
            ):
                raise ex

    os.makedirs(WEIGHTS_CACHE_DIR, exist_ok=True)
    torch.hub.set_dir(WEIGHTS_CACHE_DIR)
    # For HuggingFace model caching
    os.environ["HF_HOME"] = WEIGHTS_CACHE_DIR


def _get_env_info() -> dict[str, dict[str, str]]:
    if not hasattr(torch.utils, "collect_env"):
        return {}

    run_lmb = torch.utils.collect_env.run
    separator = ":"
    br = "\n"

    def _get_key_value(v: str):
        parts = v.split(separator)
        return parts[0].strip(), parts[-1].strip()

    def _get_cpu_info() -> dict[str, str]:
        cpu_info = {}
        cpu_str = torch.utils.collect_env.get_cpu_info(run_lmb)
        if not cpu_str:
            return {}

        for data in cpu_str.split(br):
            key, value = _get_key_value(data)
            cpu_info[key] = value

        return cpu_info

    def _get_gpu_info() -> dict[str, str]:
        gpu_info = {}
        gpu_str = torch.utils.collect_env.get_gpu_info(run_lmb)

        if not gpu_str:
            return {}

        for data in gpu_str.split(br):
            key, value = _get_key_value(data)
            gpu_info[key] = value

        return gpu_info

    return {
        "cpu": _get_cpu_info(),
        "gpu": _get_gpu_info(),
        "nvidia": torch.utils.collect_env.get_nvidia_driver_version(run_lmb),
        "gcc": torch.utils.collect_env.get_gcc_version(run_lmb),
    }


def pytest_report_header(config):
    """Return report header."""
    try:
        import accelerate

        accelerate_info = f"accelerate-{accelerate.__version__}"
    except ImportError:
        accelerate_info = "`accelerate` not found"

    try:
        import kornia_rs

        rs_version = kornia_rs.__version__
    except ImportError:
        rs_version = "not found"

    try:
        import onnx

        onnx_version = onnx.__version__
    except ImportError:
        onnx_version = "not found"

    env_info = _get_env_info()
    cached_weights = os.listdir(WEIGHTS_CACHE_DIR) if os.path.exists(WEIGHTS_CACHE_DIR) else []
    if "cpu" in env_info:
        desired_cpu_info = ["Model name", "Architecture", "CPU(s)", "Thread(s) per core", "CPU max MHz", "CPU min MHz"]
        cpu_info = "cpu info:\n" + "\n".join(
            f"\t- {i}: {env_info['cpu'][i]}" for i in desired_cpu_info if i in env_info["cpu"]
        )
    else:
        cpu_info = ""
    gpu_info = f"gpu info: {env_info['gpu']}" if "gpu" in env_info else ""
    gcc_info = f"gcc info: {env_info['gcc']}" if "gcc" in env_info else ""

    return f"""
{cpu_info}
{gpu_info}
main deps:
    - kornia-{kornia.__version__}
    - torch-{torch.__version__}
        - commit: {torch.version.git_version}
        - cuda: {torch.version.cuda}
        - nvidia-driver: {env_info.get("nvidia")}
x deps:
    - {accelerate_info}
dev deps:
    - kornia_rs-{rs_version}
    - onnx-{onnx_version}
{gcc_info}
available optimizers: {TEST_OPTIMIZER_BACKEND}
model weights cached: {cached_weights}
"""


def _extract_failure_output(output: str) -> str:
    """Return just the FAILURES/ERRORS section from pytest stdout, or full output as fallback."""
    import re

    m = re.search(r"^=+ (FAILURES|ERRORS) =+", output, re.MULTILINE)
    if m:
        return output[m.start() :].strip()
    return output.strip()


def _is_subprocess_isolated_test(item) -> bool:
    """Return True if this test should be run in a fresh subprocess.

    Never inside such a subprocess (``KORNIA_TEST_IN_SUBPROCESS`` env var), and only for a test parametrised with
    ``device_name="cuda"``. There it is True for:
    - a test marked ``cuda_device_assert``, which fails a device-side assert on purpose, on any dtype and option set
    - with ``--isolate-half-precision``, a test parametrised with a half-precision dtype
    """
    if os.environ.get("KORNIA_TEST_IN_SUBPROCESS"):
        return False
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return False
    params = callspec.params
    if params.get("device_name") != "cuda":
        return False
    if item.get_closest_marker(CUDA_DEVICE_ASSERT_MARKER) is not None:
        return True
    if not item.config.getoption("--isolate-half-precision", default=False):
        return False
    if params.get("dtype_name") in ("float16", "bfloat16"):
        return True
    return any(v in (torch.float16, torch.bfloat16) for v in params.values())


def pytest_runtest_protocol(item, nextitem):
    """Run float16/bfloat16 CUDA tests, and CUDA tests marked ``cuda_device_assert``, in a fresh subprocess.

    ``pytest-forked`` uses ``fork()``, which copies the parent's CUDA context handle
    into the child.  A device-side assert in the child corrupts the *same* underlying
    GPU state the parent holds — so the isolation is illusory for CUDA float16.

    This hook uses ``subprocess.run`` instead, which spawns a completely independent
    Python interpreter with no shared CUDA state.  The child's result (pass / fail /
    skip) is parsed and reported back into the parent's session as a synthetic
    ``TestReport``.
    """
    if not _is_subprocess_isolated_test(item):
        return None  # use the default protocol

    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)

    # Forward device/dtype so pytest_generate_tests in the subprocess produces the
    # same parametrisation as the parent — without these the [cuda-float16] nodeid
    # can't be found because the subprocess defaults to [cpu-float32].
    params = item.callspec.params
    device_name = params.get("device_name", "cpu")
    dtype_name = params.get("dtype_name", "float32")
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        item.nodeid,
        "-o",
        "addopts=",
        "--no-header",
        "--tb=short",
        "-q",
        "--color=no",
        f"--device={device_name}",
        f"--dtype={dtype_name}",
    ]
    # The parent already decided this node runs, so the child must not re-apply a selection rule
    # and collect nothing: it is handed a single --device=cuda, under which the device-agnostic
    # deselection would fire. Exit code 5 is reported back as an ordinary skip, which would hide
    # a test that never executed.
    cmd.append("--run-device-agnostic")
    if item.config.getoption("--runslow"):
        cmd.append("--runslow")
    if item.config.getoption("--tf32"):
        cmd.append("--tf32")
    optimizer_backend = params.get("optimizer_backend")
    if optimizer_backend:
        cmd.append(f"--optimizer={optimizer_backend}")

    env = {**os.environ, "KORNIA_TEST_IN_SUBPROCESS": "1"}
    if item.get_closest_marker(CUDA_DEVICE_ASSERT_MARKER) is not None:
        # The kernel's assert message reaches stderr when the failure surfaces at a synchronization. When a later
        # kernel launch in the block reports the failed context first, as on an RTX 4050 with torch 2.6, the message
        # is printed only at process exit, after capfd has been read. Blocking launches make the assert surface at
        # its own launch, so raises_cuda_device_assert always sees the message.
        env["CUDA_LAUNCH_BLOCKING"] = "1"
    # `-o addopts=` above only clears the ini value; the environment form is inherited and would
    # push the child to -qq, where the summary line the parser relies on is no longer printed.
    env.pop("PYTEST_ADDOPTS", None)
    t0 = time.monotonic()
    proc = subprocess.run(  # noqa: S603
        cmd, capture_output=True, text=True, cwd=str(item.config.rootdir), env=env, check=False
    )
    duration = time.monotonic() - t0
    output = (proc.stdout + proc.stderr).strip()

    # exit code 5 → no tests collected (test was deselected or already parametrised away)
    if proc.returncode == 5:
        outcome: str = "skipped"
        longrepr = ("", 0, "subprocess: no tests collected")
    elif proc.returncode == 0:
        # Distinguish a genuine pass from a skipped test
        if "passed" not in output and "skipped" in output:
            skip_line = next(
                (ln.strip() for ln in output.splitlines() if "SKIP" in ln.upper()), "skipped in subprocess"
            )
            outcome = "skipped"
            longrepr = ("", 0, skip_line)
        else:
            outcome = "passed"
            longrepr = None
    else:
        outcome = "failed"
        longrepr = _extract_failure_output(output)

    def _report(when: str, out: str, rep_longrepr, dur: float = 0.0) -> pytest.TestReport:
        return pytest.TestReport(
            nodeid=item.nodeid,
            location=item.location,
            # Names only, as pytest's own reports carry them: the values include Mark objects, which xdist cannot
            # serialize to send the report from a worker.
            keywords=dict.fromkeys(item.keywords, 1),
            outcome=out,
            longrepr=rep_longrepr,
            when=when,
            duration=dur,
        )

    for rep in [
        _report("setup", "passed", None),
        _report("call", outcome, longrepr, duration),
    ]:
        item.ihook.pytest_runtest_logreport(report=rep)

    # The previous normal item may have kept module/class fixtures alive for this item.
    # Unwind them for the next item without setting up the isolated item's fixtures here.
    # Capture finalizer failures as teardown errors rather than aborting the runner.
    if item.session.shouldfail or item.session.shouldstop:
        nextitem = None
    teardown = pytest.CallInfo.from_call(
        lambda: item.session._setupstate.teardown_exact(nextitem),
        when="teardown",
        reraise=(KeyboardInterrupt, pytest.exit.Exception),
    )
    report = item.ihook.pytest_runtest_makereport(item=item, call=teardown)
    item.ihook.pytest_runtest_logreport(report=report)

    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True


@contextmanager
def _isolated_test_rng(seed: int):
    """Temporarily seed the process-global CPU RNGs and restore their exact states."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()  # noqa: NPY002 - snapshot the process-global RNG used by existing tests.
    torch_state = torch.random.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed)  # noqa: NPY002 - the test suite uses NumPy's process-global RNG.
        torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)  # noqa: NPY002 - restore the process-global RNG exactly.
        torch.random.set_rng_state(torch_state)


@pytest.fixture
def test_rng_seed(request) -> int:
    """Return the stable seed for this pytest node without changing global RNG state."""
    return seed_test_rng(request.node.nodeid)


@pytest.fixture(autouse=True)
def seed_half_precision_manifest_run(request, test_rng_seed: int):
    """Isolate RNG state for explicit CPU-half known-failure profile runs."""
    if getattr(request.config, "_known_failure_profile", None) is None:
        yield
        return
    with _isolated_test_rng(test_rng_seed):
        yield


@pytest.fixture(autouse=True)
def skip_half_precision_on_cuda(request):
    """Skip float16/bfloat16 CUDA tests unless running inside a subprocess.

    CUDA device-side asserts are asynchronous: a failing half-precision kernel does not
    raise immediately but corrupts the CUDA context until the next synchronisation point,
    which may be inside a completely different (float32) test.  Once triggered, the
    context is permanently broken for the process — all subsequent CUDA ops fail.

    Default behaviour (no flag): float16/bfloat16 CUDA tests are *skipped*.

    With ``--isolate-half-precision`` (or ``KORNIA_TEST_ISOLATE_HALF=true``): each
    float16/bfloat16 CUDA test is intercepted by ``pytest_runtest_protocol`` *before*
    any fixture runs and executed in a fresh ``subprocess.run`` process.  This fixture
    only runs inside those subprocesses (where ``KORNIA_TEST_IN_SUBPROCESS=1`` is set)
    and exits immediately so the test proceeds normally.

    Usage::

        pytest tests/color/ --device=cuda --dtype=bfloat16 --isolate-half-precision
        pytest tests/       --device=cuda --dtype=all      --isolate-half-precision
    """
    # Inside a subprocess spawned by pytest_runtest_protocol — run the test normally.
    if os.environ.get("KORNIA_TEST_IN_SUBPROCESS"):
        return

    half_dtype = None
    if "dtype" in request.fixturenames:
        dtype = request.getfixturevalue("dtype")
        if dtype in (torch.bfloat16, torch.float16):
            half_dtype = dtype
    elif hasattr(request.node, "callspec"):
        half_dtype = next(
            (v for v in request.node.callspec.params.values() if v in (torch.bfloat16, torch.float16)),
            None,
        )

    if half_dtype is None:
        return

    if "device" not in request.fixturenames:
        return

    try:
        device = request.getfixturevalue("device")
    except pytest.FixtureLookupError:
        return

    if device.type != "cuda":
        return

    if not request.config.getoption("--isolate-half-precision"):
        dtype_name = "bfloat16" if half_dtype == torch.bfloat16 else "float16"
        pytest.skip(
            f"{dtype_name} on CUDA: skipped by default to prevent device-side assert contamination. "
            "Run with --isolate-half-precision to execute in isolated subprocesses."
        )


@pytest.fixture(autouse=True)
def cuda_device_assert_guard(request):
    """Guard against CUDA device-side assert contamination between tests.

    Active only when running inside a subprocess (``KORNIA_TEST_IN_SUBPROCESS=1``)
    or with ``--isolate-half-precision``, so regular float32 CI is not slowed
    down by the extra host-device synchronisations.

    This fixture synchronises CUDA before each test; if the context is already
    corrupted the test is skipped rather than allowed to fail spuriously.
    After each test a second synchronisation drains the queue so any async
    device-side assert surfaces in the test that caused it, not the next one.
    If a device-side assert is detected in the post-test sync the test is
    failed (not silently passed) so asynchronous errors are always visible.
    """
    in_subprocess = os.environ.get("KORNIA_TEST_IN_SUBPROCESS")
    isolate = request.config.getoption("--isolate-half-precision", default=False)
    if not (in_subprocess or isolate):
        yield
        return

    if "device" not in request.fixturenames:
        yield
        return

    try:
        device = request.getfixturevalue("device")
    except pytest.FixtureLookupError:
        yield
        return

    if device.type != "cuda":
        yield
        return

    # A marked test fails a device-side assert on purpose and checks it itself, in a process of its own.
    if request.node.get_closest_marker(CUDA_DEVICE_ASSERT_MARKER) is not None:
        yield
        return

    # Pre-test: verify the CUDA context is healthy.
    try:
        torch.cuda.synchronize(device)
    except RuntimeError:
        pytest.skip("CUDA context corrupted by a device-side assert in a previous test; run this test in isolation")

    yield

    # Post-test: drain the CUDA queue so any async device-side assert surfaces here,
    # in the test that caused it, rather than at the start of the next test.
    # Fail the test if a device-side assert is detected so it is not silently passed.
    try:
        torch.cuda.synchronize(device)
    except RuntimeError as exc:
        torch.cuda.empty_cache()
        pytest.fail(f"CUDA device-side assert triggered during this test: {exc}")


@pytest.fixture(autouse=True)
def skip_doctests_needing_downloads(request, monkeypatch):
    """Skip doctests that would download pretrained weights.

    A dozen docstring examples in ``kornia/`` build pretrained models, which on a
    cold cache turns ``pixi run doctest`` into a ~950 MB download. The guard
    patches the download primitives, which run only on a cache miss, so an
    example whose weights are already present still runs for real.

    Opt in with ``--doctest-download`` / ``KORNIA_DOCTEST_DOWNLOAD=1``; the
    scheduled main-branch documentation job does, so the examples keep real
    coverage there.
    """
    if not isinstance(request.node, pytest.DoctestItem):
        return
    if request.config.getoption("--doctest-download"):
        return

    install_download_guard(monkeypatch.setattr, lambda url: pytest.skip(skip_reason(url)))


@pytest.fixture(autouse=True)
def add_doctest_deps(doctest_namespace):
    """Add dependencies for doctests."""
    doctest_namespace["np"] = np
    doctest_namespace["torch"] = torch
    doctest_namespace["kornia"] = kornia


@pytest.fixture(scope="session")
def data(request):
    """Load test data from remote URL.

    Use with @pytest.mark.parametrize("data", ["loftr_homo"], indirect=True)
    """
    if request.param in TEST_DATA_URLS:
        return load_reference_data(request.param)
    if request.param in TEST_CHECKPOINT_URLS:
        return load_state_dict_from_url(TEST_CHECKPOINT_URLS[request.param], map_location=torch.device("cpu"))
    raise ValueError(f"Unknown test data: {request.param}. Available: {[*TEST_DATA_URLS, *TEST_CHECKPOINT_URLS]}")
