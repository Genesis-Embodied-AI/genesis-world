import argparse
import fnmatch
import functools
import os
import posixpath
import re
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

from httpcore import TimeoutException as HTTPTimeoutException
from httpx import HTTPError as HTTPXError
from httpx import HTTPStatusError
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError, OfflineModeIsEnabled
from PIL import Image, UnidentifiedImageError

import genesis as gs
from genesis.constants import MJCF_FORMAT, URDF_FORMAT

from .cache import get_cache_dir
from .misc import get_assets_dir

HF_ASSETS_REPO_ID = "Genesis-Intelligence/assets"
HF_ASSETS_CONSENT_ENV = "GS_HF_ASSETS_ACCEPT_DOWNLOAD"

ASSETS_MANIFEST_PATH = os.path.join(get_assets_dir(), "manifest.txt")
ASSETS_MANIFEST_REVISION_PREFIX = "# revision: "
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_TRANSIENT_HTTP_STATUS_CODES = frozenset((408, 429))

# Deprecated top-level asset path prefixes kept for backwards compatibility with pre-migration scripts.
_DEPRECATED_ASSET_PREFIXES = {
    "tower": "urdf/tower",
}

# Top-level subtrees whose children are independent multi-file asset bundles rather than one combined asset.
_MULTI_ASSET_COLLECTIONS = frozenset(
    (
        "urdf/table_bussing",
        "usd/Lightwheel_Kitchen",
        "usd/UniversalRobots",
        "xml/mujoco_models",
    )
)

# Top-level subtrees holding independent standalone files that do not reference siblings.
_FLAT_ASSET_COLLECTIONS = frozenset(
    (
        "meshes/dex",
        "meshes/glb",
        "meshes/ipc",
        "textures/ci_assets",
    )
)


@functools.cache
def _load_assets_manifest() -> tuple[str, frozenset[str]]:
    with open(ASSETS_MANIFEST_PATH, encoding="utf-8") as f:
        lines = [line.rstrip("\r\n") for line in f]
    if not lines or not lines[0].startswith(ASSETS_MANIFEST_REVISION_PREFIX):
        raise ValueError(
            f"Invalid assets manifest '{ASSETS_MANIFEST_PATH}': first line must start with "
            f"'{ASSETS_MANIFEST_REVISION_PREFIX}'."
        )
    revision = lines[0].removeprefix(ASSETS_MANIFEST_REVISION_PREFIX)
    if not _COMMIT_SHA_RE.fullmatch(revision):
        raise ValueError(f"Invalid revision '{revision}' in assets manifest '{ASSETS_MANIFEST_PATH}'.")
    return revision, frozenset(line for line in lines[1:] if line)


def get_assets_revision() -> str:
    """Return the pinned commit hash of the Hugging Face assets dataset."""
    return _load_assets_manifest()[0]


def get_assets_manifest() -> frozenset[str]:
    """Return the set of relative asset paths hosted in the pinned Hugging Face assets revision."""
    return _load_assets_manifest()[1]


def _list_hf_assets(api: HfApi, revision: str) -> list[str]:
    repo_files = api.list_repo_files(repo_id=HF_ASSETS_REPO_ID, repo_type="dataset", revision=revision)
    # Exclude root-level repository metadata files (e.g. .gitattributes, .gitignore, README.md).
    return sorted(path for path in repo_files if "/" in path)


def sync_assets_manifest(revision: str = "main") -> tuple[str, int]:
    """Update the local assets manifest to match a revision of the Hugging Face assets dataset.

    Parameters
    ----------
    revision : str, optional
        Branch, tag, pull request ref (e.g. ``refs/pr/15``), or commit hash in ``Genesis-Intelligence/assets``.
        Defaults to ``"main"``.

    Returns
    -------
    tuple[str, int]
        Resolved 40-character commit hash and number of indexed asset files.
    """
    api = HfApi()
    repo_info = api.repo_info(repo_id=HF_ASSETS_REPO_ID, repo_type="dataset", revision=revision)
    if not repo_info.sha or not _COMMIT_SHA_RE.fullmatch(repo_info.sha):
        raise RuntimeError(f"Failed to resolve revision '{revision}' of '{HF_ASSETS_REPO_ID}' to a commit hash.")
    files = _list_hf_assets(api, repo_info.sha)
    with open(ASSETS_MANIFEST_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{ASSETS_MANIFEST_REVISION_PREFIX}{repo_info.sha}\n")
        f.writelines(f"{path}\n" for path in files)
    _load_assets_manifest.cache_clear()
    return repo_info.sha, len(files)


def check_assets_manifest(*, allow_unmerged: bool = False) -> None:
    """Verify the local assets manifest matches the pinned Hugging Face dataset revision.

    Parameters
    ----------
    allow_unmerged : bool, optional
        Whether to allow a commit hash not yet reachable on the ``main`` branch of ``Genesis-Intelligence/assets``.
        Defaults to False.
    """
    with open(ASSETS_MANIFEST_PATH, encoding="utf-8") as f:
        lines = [line.rstrip("\r\n") for line in f]
    if not lines or not lines[0].startswith(ASSETS_MANIFEST_REVISION_PREFIX):
        raise ValueError(
            f"Invalid assets manifest '{ASSETS_MANIFEST_PATH}': first line must start with "
            f"'{ASSETS_MANIFEST_REVISION_PREFIX}'."
        )
    revision = lines[0].removeprefix(ASSETS_MANIFEST_REVISION_PREFIX)
    if not _COMMIT_SHA_RE.fullmatch(revision):
        raise ValueError(f"Invalid revision '{revision}' in assets manifest '{ASSETS_MANIFEST_PATH}'.")

    local_files = lines[1:]
    if local_files != sorted(set(local_files)) or any(
        not p or p.startswith("/") or posixpath.normpath(p) != p or p in (".", "..") or p.startswith("../")
        for p in local_files
    ):
        raise ValueError(
            f"Assets manifest '{ASSETS_MANIFEST_PATH}' is malformed or unsorted. Run "
            "'python -m genesis.utils.assets --sync' to regenerate it."
        )

    api = HfApi()
    if not allow_unmerged:
        main_commits = {
            commit.commit_id
            for commit in api.list_repo_commits(repo_id=HF_ASSETS_REPO_ID, repo_type="dataset", revision="main")
        }
        if revision not in main_commits:
            raise RuntimeError(
                f"Assets manifest pins commit '{revision}', which is not on '{HF_ASSETS_REPO_ID}' main. Merge the "
                "Hugging Face assets PR and run 'python -m genesis.utils.assets --sync'."
            )

    remote_files = _list_hf_assets(api, revision)
    if local_files != remote_files:
        missing = sorted(set(remote_files) - set(local_files))
        extra = sorted(set(local_files) - set(remote_files))
        raise RuntimeError(
            f"Assets manifest '{ASSETS_MANIFEST_PATH}' is out of sync with '{HF_ASSETS_REPO_ID}@{revision}' "
            f"({len(missing)} missing, {len(extra)} extra). Run 'python -m genesis.utils.assets --sync'."
        )


def _normalize_patterns(pattern: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(pattern, str):
        return (pattern.lstrip("/"),)
    return tuple(p.lstrip("/") for p in pattern)


def _match_manifest(patterns: tuple[str, ...]) -> list[str]:
    manifest = get_assets_manifest()
    matched = [path for path in manifest if any(fnmatch.fnmatchcase(path, p) for p in patterns)]
    matched.sort()
    return matched


def _is_transient_hf_error(err: BaseException) -> bool:
    if isinstance(err, (HfHubHTTPError, HTTPStatusError)):
        status_code = err.response.status_code if err.response is not None else None
        return status_code is None or status_code in _TRANSIENT_HTTP_STATUS_CODES or status_code >= 500
    if isinstance(err, LocalEntryNotFoundError):
        return not isinstance(err.__cause__, OfflineModeIsEnabled)
    if isinstance(err, (HTTPTimeoutException, HTTPXError)):
        return True
    return False


def _ensure_hf_assets_consent(patterns: tuple[str, ...], revision: str) -> None:
    env_val = os.environ.get(HF_ASSETS_CONSENT_ENV)
    if env_val is not None:
        normalized = env_val.strip().lower()
        if normalized in ("1", "true", "yes"):
            return
        if normalized in ("0", "false", "no"):
            raise RuntimeError(
                f"Downloading Genesis assets from Hugging Face ({HF_ASSETS_REPO_ID}) is disabled because "
                f"{HF_ASSETS_CONSENT_ENV}={env_val!r}."
            )
        raise ValueError(
            f"Invalid value for {HF_ASSETS_CONSENT_ENV}: {env_val!r}. Expected one of '1', '0', 'true', 'false', "
            "'yes', or 'no'."
        )

    consent_file = os.path.join(get_cache_dir(), "hf_assets_consent")
    if os.path.isfile(consent_file):
        return

    pattern_desc = ", ".join(patterns)
    repo_url = f"https://huggingface.co/datasets/{HF_ASSETS_REPO_ID}"

    if sys.stdin is None or not sys.stdin.isatty():
        raise RuntimeError(
            f"Genesis needs to download asset(s) '{pattern_desc}' from Hugging Face ({repo_url}), which requires "
            f"explicit user approval, but the current session is non-interactive. Set {HF_ASSETS_CONSENT_ENV}=1 to "
            "approve downloads automatically (for example in CI or headless runs)."
        )

    print(
        f"\nGenesis needs to download asset(s) '{pattern_desc}' from Hugging Face:\n"
        f"  Repository : {repo_url}\n"
        f"  Revision   : {revision}\n"
        f"Downloaded assets are cached locally and reused across runs.\n"
        f"Set {HF_ASSETS_CONSENT_ENV}=1 to skip this prompt in future or non-interactive runs."
    )
    try:
        answer = input("Proceed with downloading Genesis assets from Hugging Face? [y/N]: ")
    except (EOFError, KeyboardInterrupt) as e:
        raise RuntimeError("Hugging Face asset download declined by user.") from e

    if answer.strip().lower() not in ("y", "yes"):
        raise RuntimeError("Hugging Face asset download declined by user.")

    os.makedirs(os.path.dirname(consent_file), exist_ok=True)
    with open(consent_file, "w", encoding="utf-8") as f:
        f.write(f"accepted {HF_ASSETS_REPO_ID}\n")


def _validate_asset_files(root_dir: str, rel_paths: Sequence[str]) -> None:
    for rel_path in rel_paths:
        path = Path(root_dir, rel_path)
        if not path.is_file():
            raise FileNotFoundError(f"Expected asset file '{rel_path}' missing in '{root_dir}'.")
        if path.stat().st_size == 0:
            raise OSError(f"Downloaded asset file '{path}' is empty.")

        ext = path.suffix.lower()
        if ext in (URDF_FORMAT, MJCF_FORMAT):
            try:
                ET.parse(path)
            except ET.ParseError as e:
                raise OSError(f"Failed to parse XML asset '{path}'.") from e
        elif ext in IMAGE_EXTENSIONS:
            try:
                with Image.open(path) as img:
                    img.verify()
            except (UnidentifiedImageError, OSError) as e:
                raise OSError(f"Failed to parse image asset '{path}'.") from e


def _normalize_asset_rel_path(path_str: str, assets_dir: str) -> str | None:
    # Support legacy callers passing paths joined with get_assets_dir().
    if os.path.isabs(path_str):
        abs_path = os.path.abspath(path_str)
        prefix = assets_dir + os.sep
        if not abs_path.startswith(prefix):
            return None
        rel_candidate = abs_path[len(prefix) :]
    else:
        rel_candidate = path_str

    rel_posix = posixpath.normpath(Path(rel_candidate).as_posix().lstrip("/"))
    if rel_posix in ("", ".", "..") or rel_posix.startswith("../"):
        return None

    first, sep, rest = rel_posix.partition("/")
    if first in _DEPRECATED_ASSET_PREFIXES:
        replacement = _DEPRECATED_ASSET_PREFIXES[first]
        new_rel = f"{replacement}/{rest}" if sep else replacement
        msg = (
            f"Asset path '{rel_posix}' is deprecated and will be removed in a future release. Use '{new_rel}' instead."
        )
        if gs.logger is not None:
            gs.logger.warning(msg)
        else:
            warnings.warn(msg, DeprecationWarning, stacklevel=3)
        rel_posix = new_rel
    return rel_posix


def _asset_download_pattern(rel_path: str) -> str | tuple[str, ...] | None:
    manifest = get_assets_manifest()
    if rel_path not in manifest:
        return None

    parts = rel_path.split("/")
    if len(parts) <= 2:
        # Root-level MJCF/URDF models may reference sibling meshes in the same directory (e.g. xml/tet.obj).
        if len(parts) == 2 and parts[0] in ("xml", "urdf") and rel_path.endswith((MJCF_FORMAT, URDF_FORMAT)):
            prefix = f"{parts[0]}/"
            siblings = sorted(
                p
                for p in manifest
                if p.startswith(prefix) and "/" not in p[len(prefix) :] and not p.endswith((MJCF_FORMAT, URDF_FORMAT))
            )
            if siblings:
                return (rel_path, *siblings)
        return rel_path

    subtree = f"{parts[0]}/{parts[1]}"
    if subtree in _MULTI_ASSET_COLLECTIONS and len(parts) >= 4:
        return f"{parts[0]}/{parts[1]}/{parts[2]}/*"
    if subtree in _FLAT_ASSET_COLLECTIONS:
        return rel_path
    if subtree == "meshes/yup_zup_coverage":
        return f"{os.path.splitext(rel_path)[0]}.*"
    return f"{subtree}/*"


def download_assets(
    pattern: str | Sequence[str],
    *,
    local_dir: str | os.PathLike | None = None,
    num_retry: int = 4,
    retry_delay: float = 30.0,
) -> str:
    """Download Genesis assets matching a glob pattern from the Hugging Face assets dataset.

    Assets already present in the local Hugging Face Hub cache are returned without network access or prompting.
    Before the first network download, interactive sessions are prompted for explicit approval and non-interactive
    sessions raise a RuntimeError unless ``GS_HF_ASSETS_ACCEPT_DOWNLOAD=1`` is set.

    Parameters
    ----------
    pattern : str | Sequence[str]
        Relative path or glob pattern(s) within ``Genesis-Intelligence/assets``.
    local_dir : str | os.PathLike | None, optional
        Optional target directory to materialize the downloaded files into instead of the shared Hugging Face cache.
        Defaults to None.
    num_retry : int, optional
        Maximum number of download attempts on transient network errors. Defaults to 4.
    retry_delay : float, optional
        Delay in seconds between retry attempts. Defaults to 30.0.

    Returns
    -------
    str
        Root directory containing the downloaded assets at their repository-relative paths.
    """
    if num_retry < 1:
        raise ValueError(f"'num_retry' must be >= 1, got {num_retry}.")
    revision = get_assets_revision()
    patterns = _normalize_patterns(pattern)
    expected_files = _match_manifest(patterns)
    if not expected_files:
        raise FileNotFoundError(f"No asset in '{HF_ASSETS_REPO_ID}' (revision '{revision}') matches '{pattern}'.")

    cache_dir = os.environ.get("HF_HUB_CACHE")
    local_dir_str = str(local_dir) if local_dir is not None else None

    # Return directly from the revision-pinned Hugging Face cache when all matched files are already present.
    if local_dir_str is None:
        try:
            cached_path = snapshot_download(
                repo_type="dataset",
                repo_id=HF_ASSETS_REPO_ID,
                revision=revision,
                allow_patterns=list(patterns),
                cache_dir=cache_dir,
                local_files_only=True,
            )
        except (LocalEntryNotFoundError, FileNotFoundError, OSError):
            cached_path = None
        if cached_path is not None and all(
            Path(cached_path, rel).is_file() and Path(cached_path, rel).stat().st_size > 0 for rel in expected_files
        ):
            return cached_path

    _ensure_hf_assets_consent(patterns, revision)

    asset_path = ""
    for i in range(num_retry):
        try:
            asset_path = snapshot_download(
                repo_type="dataset",
                repo_id=HF_ASSETS_REPO_ID,
                revision=revision,
                allow_patterns=list(patterns),
                max_workers=1,
                cache_dir=cache_dir,
                local_dir=local_dir_str,
            )
        except (HTTPTimeoutException, HTTPXError, HfHubHTTPError, LocalEntryNotFoundError) as err:
            if not _is_transient_hf_error(err) or i == num_retry - 1:
                raise
            msg = f"Failed to download assets '{pattern}' from Hugging Face. Retrying in {retry_delay}s..."
            if gs.logger is not None:
                gs.logger.warning(msg)
            else:
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
            time.sleep(retry_delay)
        else:
            break

    _validate_asset_files(asset_path, expected_files)
    return asset_path


def resolve_asset_path(path: str | os.PathLike) -> str | None:
    """Resolve an asset file locally, from bundled assets, or from Hugging Face on demand.

    Parameters
    ----------
    path : str | os.PathLike
        Absolute or relative path to an asset file.

    Returns
    -------
    str | None
        Absolute local path to the resolved asset, or None if it does not exist locally and is not in the manifest.
    """
    path_str = os.fspath(path)
    if not path_str or "\n" in path_str or "\0" in path_str:
        return None

    abs_path = os.path.abspath(path_str)
    if os.path.isfile(abs_path):
        return abs_path

    assets_dir = os.path.abspath(get_assets_dir())
    rel_posix = _normalize_asset_rel_path(path_str, assets_dir)
    if rel_posix is None:
        return None

    bundled_path = os.path.join(assets_dir, *rel_posix.split("/"))
    if os.path.isfile(bundled_path):
        return os.path.abspath(bundled_path)

    pattern = _asset_download_pattern(rel_posix)
    if pattern is None:
        return None

    asset_root = download_assets(pattern)
    resolved = os.path.join(asset_root, *rel_posix.split("/"))
    if os.path.isfile(resolved):
        return os.path.abspath(resolved)
    return None


def get_asset_path(path: str | os.PathLike) -> str:
    """Resolve a Genesis asset path, downloading it from Hugging Face if needed, or raise FileNotFoundError.

    Parameters
    ----------
    path : str | os.PathLike
        Relative or absolute path to an asset file.

    Returns
    -------
    str
        Absolute local path to the resolved asset.
    """
    resolved = resolve_asset_path(path)
    if resolved is None:
        raise FileNotFoundError(f"File not found in either current directory or assets directory: '{path}'.")
    return resolved


def list_asset_files(path: str | os.PathLike) -> list[str] | None:
    """List direct files in a local or Genesis asset directory, merging bundled and Hugging Face assets.

    Parameters
    ----------
    path : str | os.PathLike
        Absolute or relative path to a local or Genesis asset directory.

    Returns
    -------
    list[str] | None
        Sorted absolute paths of the directory's direct files, or None if the directory does not exist locally or in
        Genesis assets.
    """
    path_str = os.fspath(path)
    if not path_str or "\n" in path_str or "\0" in path_str:
        return None

    assets_dir = os.path.abspath(get_assets_dir())
    abs_path = os.path.abspath(path_str)
    is_under_assets_dir = abs_path == assets_dir or abs_path.startswith(assets_dir + os.sep)
    if os.path.isdir(abs_path) and not is_under_assets_dir:
        return [
            entry_path
            for name in sorted(os.listdir(abs_path))
            if os.path.isfile(entry_path := os.path.join(abs_path, name))
        ]

    rel_posix = _normalize_asset_rel_path(path_str, assets_dir)
    if rel_posix is None:
        return None

    files: dict[str, str] = {}
    bundled_dir = os.path.join(assets_dir, *rel_posix.split("/"))
    has_bundled = os.path.isdir(bundled_dir)
    if has_bundled:
        for name in os.listdir(bundled_dir):
            entry_path = os.path.abspath(os.path.join(bundled_dir, name))
            if os.path.isfile(entry_path):
                files[name] = entry_path

    manifest = get_assets_manifest()
    prefix = f"{rel_posix}/"
    direct_hf_files = sorted(p for p in manifest if p.startswith(prefix) and "/" not in p[len(prefix) :])
    if direct_hf_files:
        asset_root = download_assets(direct_hf_files)
        for rel_file in direct_hf_files:
            name = rel_file[len(prefix) :]
            files.setdefault(name, os.path.abspath(os.path.join(asset_root, *rel_file.split("/"))))
    elif not has_bundled and not any(p.startswith(prefix) for p in manifest):
        return None

    return [files[name] for name in sorted(files)]


def _main() -> None:
    parser = argparse.ArgumentParser(description="Synchronize or verify the Genesis Hugging Face assets manifest.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--sync",
        nargs="?",
        const="main",
        metavar="REVISION",
        help="Pin manifest.txt to REVISION (branch, refs/pr/<n>, or commit hash; defaults to 'main').",
    )
    group.add_argument(
        "--check",
        action="store_true",
        help="Verify manifest.txt matches the pinned Hugging Face revision and that the commit is on main.",
    )
    args = parser.parse_args()
    if args.sync is not None:
        sha, count = sync_assets_manifest(args.sync)
        print(f"Updated '{ASSETS_MANIFEST_PATH}' to {sha} ({count} assets).")
    elif args.check:
        check_assets_manifest()
        revision = get_assets_revision()
        print(f"Verified '{ASSETS_MANIFEST_PATH}' against {HF_ASSETS_REPO_ID}@{revision}.")


if __name__ == "__main__":
    _main()
