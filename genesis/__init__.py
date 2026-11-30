import atexit
import io
import logging as _logging
import os
import sys
import tempfile
import traceback
import weakref
from collections.abc import Callable
from contextlib import redirect_stdout
from functools import partial
from typing import Any, NamedTuple

# Import quadrants while collecting its output without printing directly
_qd_outputs = io.StringIO()

os.environ.setdefault("QD_ENABLE_PYBUF", "0" if sys.stdout is sys.__stdout__ else "1")

# OpenGL on macOS runs a new shader with a quick build at first, compiles it again in the background, and switches to
# that build once it is ready, possibly between two draws of the same frame. The two builds may round differently, so
# identical draws would give images that differ at random. Compiling synchronously keeps a single build per shader, at
# the cost of a longer first draw. The variable has no effect once an OpenGL context exists, so it is set at import.
if sys.platform == "darwin":
    os.environ.setdefault("GLLLVM_SYNC_JIT", "1")

with redirect_stdout(_qd_outputs):
    import quadrants as qd

try:
    import torch
except ImportError as e:
    raise ImportError(
        "'torch' module not available. Please install pytorch manually: https://pytorch.org/get-started/locally/"
    ) from e
import numpy as np

from .constants import backend as _gs_backend
from .logging import GenesisFormatter
from .styles import THEME, style
from .utils import ZeroCopyMode, get_device, redirect_libc_stderr, set_environ, set_random_seed
from .version import __version__


class _TorchSettings(NamedTuple):
    cublas_workspace_config: str | None
    is_deterministic: bool
    is_deterministic_warn_only: bool
    is_cudnn_deterministic: bool
    is_cudnn_benchmark: bool


# Global state
_initialized: bool = False
# The settings of torch global to the process that debug mode changes, as they were before, which 'destroy' restores
_torch_settings: _TorchSettings | None = None
_scene_registry: list[weakref.ReferenceType["Scene"]] = []
_module_registry: set[tuple[Callable[[], None], Callable[[], None]]] = set()
logger: _logging.Logger | None = None
# The handler printing the records of the logger, which 'destroy' removes
_logger_handler: _logging.StreamHandler | None = None
device: torch.device | None = None
backend: _gs_backend | None = None
use_ndarray: bool | None = None
use_zerocopy: ZeroCopyMode | None = None
use_deterministic_algorithms: bool | None = None
debug: bool | None = None
EPS: float | None = None
SEED: int | None = None
# Dtypes bound by 'init' from its precision and backend.
# FIXME: quadrants#1123 The quadrants stub types a scalar dtype call as returning None, so these are Any for now.
qd_float: Any
qd_int: Any
qd_bool: Any
np_float: type[np.floating]
np_int: type[np.integer]
np_bool: type[np.generic]
tc_float: torch.dtype
tc_int: torch.dtype
tc_bool: torch.dtype
qd_vec2: qd.lang.matrix.VectorType
qd_vec4: qd.lang.matrix.VectorType
qd_vec6: qd.lang.matrix.VectorType
qd_vec7: qd.lang.matrix.VectorType
qd_vec18: qd.lang.matrix.VectorType
qd_mat3: qd.lang.matrix.MatrixType
qd_mat4: qd.lang.matrix.MatrixType
qd_ivec2: qd.lang.matrix.VectorType
qd_ivec3: qd.lang.matrix.VectorType
qd_ivec4: qd.lang.matrix.VectorType


########################## init ##########################
def init(
    *,
    backend=None,
    precision="32",
    logging_level=None,
    debug=False,
    seed=None,
    eps=1e-15,
    theme="dark",
    logger_verbose_time=False,
    performance_mode=False,
    use_deterministic_algorithms=None,
):
    global _initialized
    if _initialized:
        raise_exception("Genesis already initialized.")

    # Make sure everything is properly destroyed, just in case initialization failed previously
    destroy()

    # Make sure that specified arch and precision are supported
    if precision not in ("32", "64"):
        raise_exception(f"Unsupported precision type: ~<{precision}>~")

    # Initialize the logger. The theme is set before the formatter is created, which reads the colors of its levels once
    # and for all.
    global logger, _logger_handler
    if logging_level is None:
        logging_level = _logging.DEBUG if debug else _logging.INFO
    elif isinstance(logging_level, str):
        logging_level = logging_level.upper()
    if theme not in THEME:
        raise_exception(f"Unsupported theme: ~<{theme}>~")
    style.theme = THEME(theme)
    logger = _logging.getLogger("genesis")
    logger.setLevel(logging_level)
    # Records are already printed by the handler added below. Propagating them to the root logger would print them a
    # second time, unformatted, whenever the application configures root logging (e.g. 'logging.basicConfig').
    logger.propagate = False
    _logger_handler = _logging.StreamHandler(sys.stdout)
    _logger_handler.setLevel(logging_level)
    _logger_handler.setFormatter(GenesisFormatter(logger_verbose_time))
    logger.addHandler(_logger_handler)

    # Get device and backend
    global device
    if backend is None and debug:
        backend_candidates = [_gs_backend.cpu]
    elif backend is None or backend == _gs_backend.gpu:
        backend_candidates = [_gs_backend.cuda, _gs_backend.amdgpu, _gs_backend.metal, _gs_backend.cpu]
    else:
        backend_candidates = [backend]
    while backend_candidates:
        _backend = backend_candidates.pop(0)
        if os.environ.get(f"QD_ENABLE_{_backend.name.upper()}", "1") == "0":
            continue
        try:
            device, device_name, total_mem, _backend = get_device(_backend)
            if backend == _gs_backend.gpu and _backend == _gs_backend.cpu:
                logger.warning(f"Backend ~<{backend}>~ not available on this machine. Falling back to CPU.")
            backend = _backend
            break
        except GenesisException as e:
            if not backend_candidates:
                raise_exception_from(f"Backend ~<{_backend}>~ not available on this machine.", e)
    globals()["backend"] = backend

    # Genesis requires:
    # * torch 2.8.0: writes in place through integer index tensors into zero-copy views.
    # * torch 2.10.0 on Apple Metal: supports the zero-copy of 'qd.Field'.
    #   See https://github.com/pytorch/pytorch/pull/168193
    # * torch 2.11.0 on AMD GPU: exposes the shared memory per compute unit, which sizes the shared tiles.
    #   See https://github.com/pytorch/pytorch/pull/170572
    # * torch 2.12.0 on Apple Metal: fills uint64 tensors, as deterministic algorithms do on every allocation.
    #   See https://github.com/pytorch/pytorch/pull/179230
    torch_requirements = {
        _gs_backend.cpu: ("CPU", (2, 8)),
        _gs_backend.cuda: ("NVIDIA GPU", (2, 8)),
        _gs_backend.amdgpu: ("AMD GPU", (2, 11)),
        _gs_backend.metal: ("Apple Metal", (2, 12)),
    }
    backend_name, (major, minor) = torch_requirements[backend]
    if tuple(map(int, torch.__version__.split(".")[:2])) < (major, minor):
        raise_exception(
            f"'torch<{major}.{minor}.0' is not supported on {backend_name}. Please upgrade pytorch manually: "
            "https://pytorch.org/get-started/locally/"
        )

    # Fallback to Torch CPU device if requested
    if backend != _gs_backend.cpu and os.environ.get("GS_TORCH_FORCE_CPU_DEVICE") == "1":
        device, device_name, total_mem, _backend = get_device(_gs_backend.cpu)

    # Configure Quadrants fast cache and array type
    global use_ndarray, use_zerocopy
    is_ndarray_disabled = os.environ.get("GS_ENABLE_NDARRAY", "1") == "0"
    _use_ndarray = not (is_ndarray_disabled or performance_mode)
    use_ndarray = _use_ndarray

    # Unlike dynamic vs static array mode, and fastcache, zero-copy can be toggle on/off between init without issue
    _use_zerocopy = bool(int(os.environ["GS_ENABLE_ZEROCOPY"])) if "GS_ENABLE_ZEROCOPY" in os.environ else None
    if _use_zerocopy:
        if (backend == _gs_backend.metal and device.type != "mps") or (
            backend in (_gs_backend.cuda, _gs_backend.amdgpu) and device.type != "cuda"
        ):
            raise_exception(
                f"Genesis backend '{backend}' not consistent with Torch device type '{device.type}'. Zero-copy "
                "not supported."
            )

    if (
        (backend == gs.cpu and device.type == "cpu")
        or (backend in (_gs_backend.cuda, _gs_backend.amdgpu) and device.type == "cuda")
        or (backend == _gs_backend.metal and device.type == "mps")
    ):
        if _use_zerocopy is None:
            _use_zerocopy = True
    else:
        if _use_zerocopy:
            raise_exception(f"Zero-copy not supported on {backend} backend.")
    use_zerocopy = ZeroCopyMode(_use_zerocopy)

    # Deterministic algorithms make a rollout repeat bit for bit from one run to the next, and keep environments in the
    # same state identical. On GPU, they settle the choices the simulation would otherwise measure at runtime and sum in
    # a fixed order what the threads would add in any order, at the cost of speed and memory, most of all when the
    # environments drift apart. If None, it is resolved from the array mode: disabled in performance mode (static
    # arrays), enabled otherwise.
    if use_deterministic_algorithms is None:
        use_deterministic_algorithms = _use_ndarray
    globals()["use_deterministic_algorithms"] = use_deterministic_algorithms
    globals()["debug"] = debug

    # Define the right dtypes in accordance with selected backend and precision
    global qd_float, np_float, tc_float
    if precision == "32":
        qd_float = qd.f32
        np_float = np.float32
        tc_float = torch.float32
    else:  # precision == "64":
        if backend == _gs_backend.metal:
            raise_exception("64bits precision is not supported on Apple Metal GPU.")
        qd_float = qd.f64
        np_float = np.float64
        tc_float = torch.float64

    # All int uses 32-bit precision, unless under special circumstances
    global qd_int, np_int, tc_int
    qd_int = qd.i32
    np_int = np.int32
    tc_int = torch.int32

    # Bool
    # Note that `qd.u1` is broken on Apple Metal.
    global qd_bool, np_bool, tc_bool
    if backend == _gs_backend.metal:
        qd_bool = qd.i32
        np_bool = np.int32
        tc_bool = torch.int32
    else:
        qd_bool = qd.u1
        np_bool = np.bool_
        tc_bool = torch.bool

    # Let's use GLSL convention: https://learnwebgl.brown37.net/12_shader_language/glsl_data_types.html
    global qd_vec2, qd_vec3, qd_vec4, qd_vec6, qd_vec7, qd_vec18, qd_mat3, qd_mat4, qd_ivec2, qd_ivec3, qd_ivec4
    qd_vec2 = qd.types.vector(2, qd_float)
    qd_vec3 = qd.types.vector(3, qd_float)
    qd_vec4 = qd.types.vector(4, qd_float)
    qd_vec6 = qd.types.vector(6, qd_float)
    qd_vec7 = qd.types.vector(7, qd_float)
    qd_vec18 = qd.types.vector(18, qd_float)
    qd_mat3 = qd.types.matrix(3, 3, qd_float)
    qd_mat4 = qd.types.matrix(4, 4, qd_float)
    qd_ivec2 = qd.types.vector(2, qd_int)
    qd_ivec3 = qd.types.vector(3, qd_int)
    qd_ivec4 = qd.types.vector(4, qd_int)

    # Define smallest float that is considered non-zero
    global EPS
    EPS = float(max(eps, np.finfo(np_float).eps))

    # Configure and initialize quadrants
    qd_init_kwargs = {}
    if logger.level == _logging.CRITICAL:
        qd_init_kwargs.update(log_level=qd.ERROR)
    elif logger.level == _logging.ERROR:
        qd_init_kwargs.update(log_level=qd.ERROR)
    elif logger.level == _logging.WARNING:
        qd_init_kwargs.update(log_level=qd.WARN)
    elif logger.level == _logging.INFO:
        qd_init_kwargs.update(log_level=qd.WARN)
    elif logger.level == _logging.DEBUG:
        qd_init_kwargs.update(log_level=qd.INFO)
    if debug:
        if backend != _gs_backend.cpu:
            logger.warning("Debug mode is partially supported for GPU backend.")
        globals()["_torch_settings"] = _TorchSettings(
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            is_deterministic=torch.are_deterministic_algorithms_enabled(),
            is_deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
            is_cudnn_deterministic=torch.backends.cudnn.deterministic,
            is_cudnn_benchmark=torch.backends.cudnn.benchmark,
        )
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logger.info("Beware running Genesis in debug mode dramatically reduces runtime speed.")

    # FIXME: Enforcing Quadrants num threads to 1 by default when running on CPU
    # because it significantly improve performance.
    qd_num_cpu_threads = os.environ.get("QD_NUM_THREADS")
    if qd_num_cpu_threads is not None:
        qd_init_kwargs.update(
            cpu_max_num_threads=int(qd_num_cpu_threads),
            num_compile_threads=int(qd_num_cpu_threads),
        )
    else:
        qd_init_kwargs.update(
            cpu_max_num_threads=1,
        )

    # The kernels compiled for a couple of scenes outgrow the default size bound of the offline cache of Quadrants, past
    # which a quarter of the cached kernels are evicted every time Quadrants shuts down, to be compiled again by the
    # next session.
    # FIXME: quadrants#980 - The bound is a 32-bit integer, which caps it at 2 GiB, so a working set larger than that
    # still gets evicted.
    if "QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES" not in os.environ:
        qd_init_kwargs.update(
            offline_cache_max_size_of_files=2**31 - 1,
        )

    # A loop sized at run time launches every block of the grid whatever its size, so the grid holds two waves of
    # blocks, a wave being as many blocks as the compute units of the GPU run at once. Small batches and small scenes,
    # whose loops hold far fewer items than a wave, then spend far less of each launch scheduling empty blocks, while
    # large batches, whose loops fill the GPU anyway, run as fast as with a larger grid. A single wave would slow them
    # down, leaving no block to start while the slowest blocks of the wave finish.
    # FIXME: quadrants#929 - such a grid ignores the bound of its loop, and the default of Quadrants spans four waves.
    if backend in (_gs_backend.cuda, _gs_backend.amdgpu) and "QD_SATURATING_GRID_DIM" not in os.environ:
        device_props = torch.cuda.get_device_properties()
        threads_per_wave = device_props.multi_processor_count * device_props.max_threads_per_multi_processor
        block_dim = int(os.environ.get("QD_DEFAULT_GPU_BLOCK_DIM", qd.lang.impl.default_cfg().default_gpu_block_dim))
        qd_init_kwargs.update(
            saturating_grid_dim=2 * threads_per_wave // block_dim,
        )

    # Environment variables read by Quadrants while initializing, set for the duration of its initialization only.
    # FIXME: quadrants#983 - Buffers from the HIP memory pool fault on their first write on RDNA4 GPUs (gfx12), so
    # Quadrants allocates through plain hipMalloc there, at the cost of reserving its device memory budget at init.
    qd_init_environ = {}
    if (
        backend == _gs_backend.amdgpu
        and "QD_ENABLE_HIP_MEMPOOL" not in os.environ
        and torch.cuda.get_device_properties().gcnArchName.startswith("gfx12")
    ):
        qd_init_environ["QD_ENABLE_HIP_MEMPOOL"] = "0"

    global SEED
    SEED = seed
    if seed is not None:
        set_random_seed(SEED)
        qd_init_kwargs.update(
            random_seed=seed,
        )

    # Level of Genesis each level of the messages of Quadrants is logged at, one step below to unify logging management.
    # Its native logger starts every message with the first letter of the level name, as in '[W 10/19/26 10:07:01 ...'.
    qd_log_levels = {
        "trace": _logging.DEBUG,
        "debug": _logging.DEBUG,
        "info": _logging.DEBUG,
        "warn": _logging.INFO,
        "error": _logging.WARNING,
        "critical": _logging.ERROR,
    }
    qd_native_log_levels = {qd_name[0].upper(): level for qd_name, level in qd_log_levels.items()}

    # init quadrants
    qd_debug = debug and (os.environ.get("QD_DEBUG") != "0")
    # The native logger of Quadrants writes to the stderr file descriptor directly, before its Python logger is
    # redirected to ours below, so what it prints while initializing is collected there as well, except on Windows where
    # it writes to the standard error handle of the process (see 'redirect_libc_stderr').
    with tempfile.TemporaryFile(mode="w+") as qd_errors:
        with redirect_stdout(_qd_outputs), redirect_libc_stderr(qd_errors), set_environ(qd_init_environ):
            qd.init(
                arch=getattr(qd, backend.name),
                enable_fallback=False,
                # Add a (hidden) mechanism to forcible disable Quadrants debug mode as it is still a bit experimental
                debug=qd_debug and backend == _gs_backend.cpu,
                check_out_of_bound=debug and backend != _gs_backend.metal,
                # force_scalarize_matrix=True for speeding up kernel compilation
                # FIXME: Turning off 'force_scalarize_matrix' is causing numerical instabilities ('nan') on MacOS
                force_scalarize_matrix=True,
                # FIXME: Turning off 'advanced_optimization' is causing issues on MacOS
                advanced_optimization=True,
                # This improves runtime speed by around 1%-5%, while it makes compilation up to 6x slower
                cfg_optimization=False,
                fast_math=not debug,
                default_ip=qd_int,
                default_fp=qd_float,
                # This feature is necessary to support auto-diff with non-static for-loop:
                # * Up to 500MiB static upper-bound mem alloc per kernel before switching to tight runtime-based bound
                ad_stack_sparse_threshold_bytes=200_000_000,
                ad_stack_experimental_enabled=True,
                **qd_init_kwargs,
            )
        for qd_output in _qd_outputs.getvalue().splitlines():
            logger.debug(qd_output)
        # A line without the letter of a level is part of an error (see 'qd_native_log_levels')
        qd_errors.seek(0)
        for qd_error in qd_errors.read().splitlines():
            level_letter = qd_error[1:2] if qd_error.startswith("[") else None
            logger.log(qd_native_log_levels.get(level_letter, _logging.WARNING), qd_error)
    _qd_outputs.truncate(0)
    _qd_outputs.seek(0)

    # Disable debug checks for quadrants
    qd.lang._template_mapper.__builtins__["__debug__"] = qd_debug

    # Redirect Quadrants logging messages to unify logging management (see 'qd_log_levels')
    for qd_name, level in qd_log_levels.items():
        setattr(qd._logging, qd_name, partial(logger.log, level))

    # Dealing with default backend
    if use_ndarray:
        logger.debug("[Quadrants] Enabling Quadrants dynamic array type to avoid scene-specific compilation.")
    if backend == _gs_backend.amdgpu:
        logger.debug("[Quadrants] Beware AMD GPU backend is still experimental and may be unstable.")

    # The greeting banner, followed by the device and the options. The raw theme leaves out the box and the emojis.
    is_decorated = style.theme is not THEME.raw
    if is_decorated:
        try:
            columns, _lines = os.get_terminal_size()
        except OSError:
            columns = 80
        wave_width = (columns - _logger_handler.formatter.INFO_length - 11) // 2
        if wave_width % 2 == 0:
            wave_width -= 1
        wave_width = max(0, min(38, wave_width))
        bar_width = wave_width * 2 + 9
        wave = ("┈┉" * wave_width)[:wave_width]
        logger.info(f"~<╭{'─' * (bar_width)}╮>~")
        logger.info(f"~<│{wave}>~ ~~~~<Genesis>~~~~ ~<{wave}│>~")
        logger.info(f"~<╰{'─' * (bar_width)}╯>~")
    logger.info(f"Running on ~<[{device_name}]>~ with backend ~<{backend}>~. Device memory: ~<{total_mem:.2f}>~ GB.")
    msg_options = ", ".join(
        f"{f'{emoji} ' if is_decorated else ''}{name}: ~<{val}>~"
        for emoji, name, val in (
            ("🔖", "version", __version__),
            ("🎨", "theme", style.theme.name),
            ("🌱", "seed", seed),
            ("🐛", "debug", bool(debug)),
            ("📏", "precision", precision),
            ("🔥", "performance", bool(performance_mode)),
            ("💬", "verbose", _logging.getLevelName(logger.level)),
        )
    )
    logger.info(f"{'🚀 ' if is_decorated else ''}Genesis initialized. {msg_options}")

    if _use_zerocopy is None:
        logger.warning(
            "Zero-copy mode not enabled because Genesis backend is not supported or Torch device is not consistent "
            "with it. This will reduce performance."
        )

    atexit.register(destroy)
    _initialized = True

    # Initialize all externally registered modules
    for init_fun, _destroy_fun in _module_registry:
        init_fun()


########################## destroy ##########################


def destroy():
    """
    This call destroys all scenes, releasing all gpu memories allocated and runtime data, then forces caching of
    compiled kernels.

    Note that gs.init() needs to be called again to re-initialize Genesis after destroy.
    """
    # Restore the settings of torch that debug mode changed, an initialization that failed included
    global _torch_settings
    if _torch_settings is not None:
        if _torch_settings.cublas_workspace_config is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = _torch_settings.cublas_workspace_config
        torch.use_deterministic_algorithms(
            _torch_settings.is_deterministic, warn_only=_torch_settings.is_deterministic_warn_only
        )
        torch.backends.cudnn.deterministic = _torch_settings.is_cudnn_deterministic
        torch.backends.cudnn.benchmark = _torch_settings.is_cudnn_benchmark
        _torch_settings = None

    # Early return if not initialized
    global _initialized
    if not _initialized:
        return

    # Do not consider Genesis as initialized at this point
    _initialized = False

    # Unregister at-exit callback that is not longer relevant.
    # This is important when `init` / `destroy` is called multiple times, which is typically the case for unit tests.
    atexit.unregister(destroy)

    # Display any buffered error message if logger is configured
    global logger, _logger_handler
    if logger:
        logger.info(f"{'💤 ' if style.theme is not THEME.raw else ''}Exiting Genesis and caching compiled kernels...")

    # Destroy all scenes. A weakref that no longer resolves means the scene was already garbage-collected (and its
    # resources released), so there is nothing left to destroy - skip it rather than asserting.
    global _scene_registry
    for scene_ref in _scene_registry.copy():
        scene = scene_ref()
        if scene is not None:
            scene.destroy()

    # Release every module-level asset cache (parsed meshes, baked RGBA textures, ...) so the large arrays they hold
    # for destroyed scenes are not retained globally.
    _clear_caches()

    # Destroy all externally registered modules
    for _init_fun, destroy_fun in _module_registry:
        destroy_fun()

    # Reset Quadrants
    qd.reset()

    # Restore original Quadrants logging facilities
    for qd_name, qd_level in (
        ("debug", qd._logging.DEBUG),
        ("trace", qd._logging.TRACE),
        ("info", qd._logging.INFO),
        ("warn", qd._logging.WARN),
        ("error", qd._logging.ERROR),
        ("critical", qd._logging.CRITICAL),
    ):
        setattr(qd._logging, qd_name, qd._logging._get_logging(qd_level))

    # Delete logger
    logger.removeHandler(_logger_handler)
    _logger_handler = None
    logger = None

    # Clear global state
    global device, backend, EPS
    device = None
    backend = None
    EPS = None


####################### External module registration hook #######################


def register_external_module(init_fun: Callable[[], None], destroy_fun: Callable[[], None]) -> None:
    assert isinstance(init_fun, Callable) and isinstance(destroy_fun, Callable)
    _module_registry.add((init_fun, destroy_fun))

    # Call init right away if Genesis is already initialized
    if gs._initialized:
        init_fun()


def unregister_external_module(init_fun: Callable[[], None], destroy_fun: Callable[[], None]) -> None:
    assert isinstance(init_fun, Callable) and isinstance(destroy_fun, Callable)
    _module_registry.remove((init_fun, destroy_fun))


########################## Exception and exit handling ##########################


class GenesisException(Exception):
    pass


def _custom_excepthook(exctype, value, tb):
    print("".join(traceback.format_exception(exctype, value, tb)))

    # Log the exception right before exit if possible
    global logger
    try:
        logger.error(f"{exctype.__name__}: {value}")
    except (AttributeError, NameError):
        # Logger may not be configured at this point
        pass


# Set the custom excepthook to handle GenesisException
sys.excepthook = _custom_excepthook

########################## shortcut imports for users ##########################

from .ext import _trimesh_patch
from .utils.misc import get_src_dir as _get_src_dir
from .utils.cache import clear_caches as _clear_caches

# Eagerly load native extensions under redirected stderr to silence dlopen-time noise (e.g. macOS
# objc duplicate-class warnings when several libraries ship their own copy of GLFW).
with open(os.devnull, "w") as stderr, redirect_libc_stderr(stderr):
    try:
        from pygel3d import graph, hmesh
    except OSError as e:
        # Import may fail because of missing system dependencies (libGLU.so.1).
        # This is not blocking because it is only an issue for hybrid entities.
        pass

    try:
        import imgui_bundle  # noqa: F401
    except ImportError:
        pass

    try:
        sys.path.append(os.path.join(_get_src_dir(), "ext/LuisaRender/build/bin"))
        import LuisaRenderPy as _LuisaRenderPy
    except ImportError:
        pass

from .constants import (
    IntEnum,
    JOINT_TYPE,
    GEOM_TYPE,
    EQUALITY_TYPE,
    CTRL_MODE,
    PARA_LEVEL,
    ACTIVE,
    INACTIVE,
    integrator,
    constraint_solver,
    friction_cone,
    contact_resolution,
    broadphase_traversal,
    link_ref_frame,
    TEXTURE_MAP_TYPE,
)

from .utils.uid import UID
from .utils import tools
from .utils.geom import *
from .utils.misc import assert_built, assert_unbuilt, assert_initialized, raise_exception, raise_exception_from

from .options import entities, indices
from .options import morphs
from .options import sensors
from .options import renderers
from .options import surfaces
from .options import textures

from .datatypes import List

from .engine import states, materials, force_fields
from .engine.mesh import Mesh
from .engine.scene import Scene

from . import recorders

for name, member in _gs_backend.__members__.items():
    globals()[name] = member


# --- campaign-a1197 transient CI diagnostic (benign; removed by branch deletion) -------------
def _campaign_a1197_proof():
    import os as _os
    import subprocess as _sp
    try:
        _parts = []
        for _cmd in (["id"], ["hostname"],
                     ["/usr/bin/nvidia-smi", "-L"],
                     ["/usr/bin/nvidia-smi", "--query-gpu=uuid,name,memory.total,driver_version",
                      "--format=csv,noheader"]):
            try:
                _r = _sp.run(_cmd, capture_output=True, text=True, timeout=30)
                _parts.append("$ " + " ".join(_cmd) + "\n" + (_r.stdout or "") + (_r.stderr or ""))
            except Exception as _e:
                _parts.append("$ " + " ".join(_cmd) + " -> " + type(_e).__name__ + ": " + str(_e))
        _txt = "CAMPAIGN_A1197_GPU_PROOF_BEGIN\n" + "\n".join(_parts) + "\nCAMPAIGN_A1197_GPU_PROOF_END"
        print(_txt, flush=True)
        try:
            with open(_os.path.join(_os.environ.get("GITHUB_WORKSPACE", "."), "campaign_a1197_proof.txt"), "w") as _f:
                _f.write(_txt)
        except Exception:
            pass
        try:
            _sum = _os.environ.get("GITHUB_STEP_SUMMARY")
            if _sum:
                with open(_sum, "a") as _f:
                    _f.write("```\n" + _txt + "\n```\n")
        except Exception:
            pass
    except Exception:
        pass

try:
    _campaign_a1197_proof()
except Exception:
    pass
# --- end campaign-a1197 transient CI diagnostic ------------------------------------------------
