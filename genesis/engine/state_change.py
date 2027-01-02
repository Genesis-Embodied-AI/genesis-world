"""Track writes and refresh stale arrays.

'ChangeLog' records writes from kernel launches, tagged methods (see 'mutates') and explicit calls to 'add'. A commit
records a complete update. 'Tracker' reports the changes since its last pull.

State arrays persist across steps. A registered callback refreshes them according to its 'REFRESH_POLICY'. Derived
arrays instead depend on the sources of their last computation (see '_Production'). A guarded read of a stale derived
array returns None when no callback can recompute it.
"""

import copy
import dataclasses
import enum
import functools
import inspect
import weakref
from collections.abc import Callable, Collection, Iterable, Iterator, KeysView
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import chain
from typing import Any, NamedTuple, Protocol

import numpy as np
import torch

import quadrants as qd
from quadrants.lang import impl

import genesis as gs
from genesis.engine.entities.base_entity import Entity
from genesis.typing import IndexType
from genesis.utils.data import ArrayItem, DataItem, DataKind
from genesis.utils.kernel_access import get_accessed_paths
from genesis.utils.misc import indices_to_mask, register_fast_launch_tracker


class StateChange(gs.IntEnum):
    """The kind of change a write records. Each trackable defines its own item indices."""

    GEOMETRY = 0
    """Configuration and model parameters that place or deform a surface."""

    DYNAMICS = 1
    """Velocity state."""

    MODEL = 2
    """Parameters and constraints that affect future steps without moving a surface."""

    VISUAL = 3
    """Appearance data used only for rendering."""

    INPUT = 4
    """External commands. An input leaves derived arrays fresh and does not count towards 'ChangeLog.is_modified()'."""


# The first entries of a change log are the change categories. One entry per tracked array follows.
_STATE_CHANGES = tuple(StateChange)
_N_CHANGES = len(_STATE_CHANGES)
_ALL_CHANGES = tuple(range(_N_CHANGES))
# The categories modifying the state, a command leaving what was derived from it as it is
_MODIFIED_CHANGES = tuple(change for change in _ALL_CHANGES if change != StateChange.INPUT)
# The categories a commit changes in every environment, every array of the state being written (see 'ChangeLog.commit')
_COMMIT_CHANGES = frozenset((StateChange.GEOMETRY, StateChange.DYNAMICS))

# Only masks retained across steps need a limit. A commit drops the geometry and dynamics masks.
_MAX_MASKS = 32

# The kinds of the arrays a change log tracks: the state, the model and what is computed from them, the derived arrays
# and the scratch ones (see 'scoped_kind').
_COMPUTED_KINDS = (DataKind.DERIVED, DataKind.SCRATCH)
_TRACKED_KINDS = (DataKind.INFO, DataKind.STATE, DataKind.WARM_START, *_COMPUTED_KINDS)


class REFRESH_POLICY(enum.Enum):
    """How a registered state refresh determines which values are stale."""

    INVALIDATION = enum.auto()
    """Refresh environments affected by the categories in 'invalidated_by'. An explicit mark selects all environments."""

    EXPLICIT = enum.auto()
    """Refresh every environment only when 'mark_stale' marks the array."""

    TRACKED = enum.auto()
    """Refresh the items and environments reported by the registered tracker."""


class ItemsMask(NamedTuple):
    """The environments and named item indices affected by one write (see 'ChangeLog')."""

    envs_idx: IndexType | None
    """The environments, None for every one of them."""
    items: tuple[tuple[str, IndexType], ...] | None
    """The indices of the items, each with the name of the argument holding them, None for every item."""


class ChangeRecord:
    """The categories of the changes a tracker pulled, and the environments and items they reached.

    The environments are resolved on the device as they are first read, so that a consumer reading the categories alone
    does no work on the device.
    """

    __slots__ = ("changes", "_n_envs", "_masks", "_true", "_envs_mask", "_is_envs_mask_resolved")

    def __init__(
        self,
        changes: frozenset[StateChange],
        n_envs: int,
        masks: list[ItemsMask | IndexType] | None,
        true: torch.Tensor,
    ) -> None:
        # The categories of the changes, empty for a change of the state of no category
        self.changes = changes
        # What the changes reached, None for every environment and item (see '_Counters')
        self._n_envs, self._masks, self._true = n_envs, masks, true
        self._envs_mask: torch.Tensor | None = None
        self._is_envs_mask_resolved = masks is None

    @property
    def envs(self) -> torch.Tensor | None:
        """Whether the changes reached each environment, on the device, None for every environment.

        A scene without parallel environments counts as a single one.
        """
        if not self._is_envs_mask_resolved:
            self._envs_mask = _get_envs_mask(self._n_envs, self._masks, self._true)
            self._is_envs_mask_resolved = True
        return self._envs_mask

    @property
    def masks(self) -> tuple[ItemsMask, ...] | None:
        """The masks of the recorded writes, or None for all items in all environments.

        With 'track_item_indices', the environment indices stay paired with the named item indices from the
        setter, such as 'particles_idx'. A write without item indices covers all items.
        """
        if self._masks is None:
            return None
        return tuple(mask if isinstance(mask, ItemsMask) else ItemsMask(mask, items=None) for mask in self._masks)


class _Counters:
    """The changes of one category since the last one reaching every environment and item.

    A write to all items in all environments stamps 'all_clock' and replaces the previous masks. A partial write
    keeps the indices as given so that only a consumer needs to resolve them on the device. Categories cleared at
    each commit keep every mask until then. Widening a partial write can discard a valid warm start in another
    environment. Counting dropped masks lets each tracker find where it left off.
    """

    __slots__ = ("all_clock", "masks", "n_dropped", "is_tracking_item_indices")

    def __init__(self) -> None:
        self.all_clock = 0
        self.masks: list[ItemsMask | IndexType] = []
        self.n_dropped = 0
        # Keep item indices only for categories where a consumer needs them.
        self.is_tracking_item_indices = False

    def drop(self) -> None:
        """Drop the masks recorded, which a change of every environment and item stands for."""
        self.n_dropped += len(self.masks)
        self.masks.clear()


class Tracker:
    """The changes of some categories and arrays of a trackable since its consumer last pulled them.

    A tracker reports everything it follows as modified in every environment until its first pull, so that a consumer
    computes its results once before it relies on the tracker.

    Parameters
    ----------
    log : ChangeLog
        The change log of the trackable.
    *items : StateChange | qd.Tensor
        The categories and the arrays the tracker reports, every category if none. An array counts as written by the
        launches, the refreshes, the additions and the restores writing it, a commit leaving it as it is.
    follow_commits : bool, optional
        Whether a commit counts as a change of every environment and item, as for a consumer of what the state holds.
        Without, the tracker follows the writes from outside a step alone, such as a refresh of the state putting back
        the state of the items they reached (see 'ChangeLog.register_refresh'). Defaults to True.
    track_item_indices : bool, optional
        Keep the indices of the items written in each environment (see 'ChangeRecord.masks'). By default the log
        keeps only the environment indices unless another consumer tracks item indices for the same category.
    """

    def __init__(
        self, log: "ChangeLog", *items: StateChange | Any, follow_commits: bool = True, track_item_indices: bool = False
    ) -> None:
        self._log = log
        if not items:
            tracked_items = _ALL_CHANGES
        else:
            tracked_list: list[int] = []
            for item in items:
                if isinstance(item, StateChange):
                    tracked_list.append(int(item))
                else:
                    tracked = _tracked_entry(item)
                    assert tracked is not None and tracked[0] is log, "A tracker follows arrays of its change log."
                    tracked_list.append(tracked[1])
            tracked_items = tuple(dict.fromkeys(tracked_list))
        log._follow(tracked_items, track_item_indices=track_item_indices)
        # Each tracked category or array entry and whether a commit changes it (see 'ChangeLog.commit')
        self._items = tuple((change, follow_commits and change in _COMMIT_CHANGES) for change in tracked_items)
        # The clock of the change log, and per item the number of masks recorded, dropped ones included, as
        # the tracker last pulled them (see '_Counters'), before any clock value for a tracker never pulled.
        self._seen_clock = -1
        self._seen_n_masks = (0,) * len(self._items)

    def is_modified(self, *changes: StateChange) -> bool:
        """Whether the trackable changed since the tracker was last pulled, read on the host.

        Parameters
        ----------
        *changes : StateChange
            The categories checked among those of the tracker, all of them if none.
        """
        log, seen_clock = self._log, self._seen_clock
        if log._clock == seen_clock:
            return False
        has_commit_since = log._commit_clock > seen_clock
        versions = log._versions
        for change, is_committed in self._items:
            if (not changes or change in changes) and (
                versions[change] > seen_clock or (is_committed and has_commit_since)
            ):
                return True
        return False

    def pull(self) -> ChangeRecord | None:
        """Return the changes since the tracker was last pulled, None if none, which it reports no more from then on."""
        log, seen_clock = self._log, self._seen_clock
        if log._clock == seen_clock:
            return None
        has_commit_since = log._commit_clock > seen_clock
        versions, log_counters = log._versions, log._counters
        changes: list[int] = []
        # Whether the changes reached every environment and item, and the masks they reached otherwise
        is_all, masks = False, []
        for (change, is_committed), seen_n_masks in zip(self._items, self._seen_n_masks):
            is_change_all = is_committed and has_commit_since
            if not is_change_all and versions[change] <= seen_clock:
                continue
            changes.append(change)
            counters = log_counters[change]
            # Masks dropped before the tracker read them stand for every environment and item
            if is_change_all or counters.all_clock > seen_clock or seen_n_masks < counters.n_dropped:
                is_all = True
            elif not is_all:
                masks += counters.masks[seen_n_masks - counters.n_dropped :]
        self._seen_clock = log._clock
        self._seen_n_masks = tuple(
            [log_counters[change].n_dropped + len(log_counters[change].masks) for change, _ in self._items]
        )
        if not changes:
            return None
        state_changes = frozenset(_STATE_CHANGES[change] for change in changes if change < _N_CHANGES)
        return ChangeRecord(state_changes, log.n_envs, None if is_all else masks, log._true)


class TrackedCache:
    """Values computed from some tracked arrays in every environment, kept until a change of the arrays.

    The values are dropped after a write of one of the arrays, a commit, or a change of a category one of them is
    invalidated by (see 'field'), whatever the environments it reaches. A read names the environments it reads, and the
    values are read as None while one of the arrays is neither fresh nor refreshable in one of them, as a copy to the
    host does (see 'qd_to_torch'), so that whatever computes them reads the arrays as they stand. The values are kept
    only while the arrays are fresh in every environment.

    Parameters
    ----------
    *arrays : qd.Tensor
        The arrays the values are computed from, tracked by one change log, the refresh computing any of them being
        registered first (see 'ChangeLog.register_refresh').
    """

    def __init__(self, *arrays: Any) -> None:
        self._arrays = arrays
        assert arrays, "A cache must follow at least one array."
        self._log = None
        changes: set[int] = set()
        for array in arrays:
            log, entry = _tracked_entry(array)
            if self._log is None:
                self._log = log
            assert log is self._log, "A cache follows the arrays of a single change log."
            invalidated_by = log._entries_meta[entry].invalidated_by
            changes.update(_ALL_CHANGES if invalidated_by is None else invalidated_by)
        self._tracker = self._log.track(*[StateChange(change) for change in sorted(changes)], *arrays)
        # A commit writes every derived array, which a tracker of the arrays leaves out (see 'ChangeLog.track')
        self._seen_n_commits = self._log._n_commits
        self._values: dict[Any, Any] = {}

    def get(self, envs_idx: IndexType | None = None) -> dict[Any, Any] | None:
        """Return the values kept since the arrays last changed, by key, None while one of the arrays is stale.

        Values are kept until an array changes. A full read can return None even when the pending mask is all
        false, because the host does not read the mask (see 'ChangeLog.is_fresh'). A partial read that succeeds
        while other environments may be stale gets a temporary dict.

        Parameters
        ----------
        envs_idx : IndexType | None, optional
            The environments read, in which the arrays must be fresh, all of them for None. A read of some environments
            alone synchronizes the device while one of the arrays is stale in some environment (see
            'ChangeLog.is_fresh'). Defaults to None.
        """
        log = self._log
        if self._tracker.pull() is not None or self._seen_n_commits != log._n_commits:
            self._values.clear()
            self._seen_n_commits = log._n_commits
        # A read past the guard computes from the arrays as they stand, stale or not, so nothing it stores is kept
        if not _IS_READ_GUARDED.get():
            return {}
        # The values were stored while the arrays were fresh, which they stay until a change the tracker reports
        if self._values and not _LAUNCH_TRACKER.is_suspended:
            return self._values
        is_fresh = True
        for array in self._arrays:
            read = _ARRAY_READERS.get(array)
            if read is not None and not read():
                if envs_idx is None or not read(envs_idx):
                    return None
                is_fresh = False
        # The values computed while some environment is stale hold for the environments read alone, and the launches of
        # an untracked block write the arrays without recording it (see 'untracked_launches'), so neither is kept.
        return self._values if is_fresh and not _LAUNCH_TRACKER.is_suspended else {}


def _is_same_envs_idx(mask: ItemsMask | IndexType | None, other: IndexType) -> bool:
    envs_idx = mask.envs_idx if isinstance(mask, ItemsMask) else mask
    if envs_idx is other:
        return True
    if type(envs_idx) is not type(other):
        return False
    if isinstance(envs_idx, (int, slice, range)):
        return envs_idx == other
    if isinstance(envs_idx, (list, tuple)):
        return len(envs_idx) == len(other) and all(type(a) is type(b) and a == b for a, b in zip(envs_idx, other))
    return False


def _get_envs_mask(
    n_envs: int,
    masks: Iterable[ItemsMask | IndexType | None],
    true: torch.Tensor,
) -> torch.Tensor | None:
    """Combine the writes in '_Counters' into a boolean environment mask, or None for all environments.

    The mask is of torch booleans, which the refreshes tell from indices by its dtype.
    """
    # Reuse a single mask. Combining writes must leave the caller's mask untouched.
    base_mask = changed_envs_mask = None
    for mask in masks:
        envs_idx = mask.envs_idx if isinstance(mask, ItemsMask) else mask
        if envs_idx is None:
            return None
        (envs_mask,) = indices_to_mask(envs_idx)
        if changed_envs_mask is None:
            if isinstance(envs_mask, torch.Tensor) and envs_mask.dtype == torch.bool:
                if base_mask is not None:
                    changed_envs_mask = base_mask | envs_mask
                    continue
                if envs_mask.shape == (n_envs,):
                    base_mask = envs_mask
                    continue
            if base_mask is None:
                changed_envs_mask = torch.zeros(n_envs, dtype=torch.bool, device=gs.device)
            else:
                changed_envs_mask = base_mask.clone()
        # Writing a scalar through an index tensor would synchronize the device
        if not isinstance(envs_mask, torch.Tensor):
            changed_envs_mask[envs_mask] = True
        elif envs_mask.dtype == torch.bool:
            changed_envs_mask |= envs_mask
        else:
            changed_envs_mask.index_put_((envs_mask,), true)
    # A refresh kernel needs a contiguous mask before the Torch stream is synchronized on Metal
    if changed_envs_mask is None and base_mask is not None:
        return base_mask.contiguous()
    if changed_envs_mask is None:
        return torch.zeros(n_envs, dtype=torch.bool, device=gs.device)
    return changed_envs_mask


@dataclasses.dataclass(slots=True, eq=False)
class _LogMark:
    """The log clock, commit count and number of masks per change category at a given write."""

    clock: int = 0
    n_commits: int = 0
    masks_version: int = -1
    n_masks_by_change: tuple[int, ...] = ()

    def update(self, log: "ChangeLog") -> None:
        self.clock, self.n_commits = log._clock, log._n_commits
        # Recount only when the log has added or dropped masks.
        if self.masks_version != log._masks_version:
            self.masks_version = log._masks_version
            self.n_masks_by_change = tuple(
                [0 if counters is None else len(counters.masks) for counters in log._counters[:_N_CHANGES]]
            )

    def copy_from(self, other: "_LogMark") -> None:
        self.clock, self.n_commits = other.clock, other.n_commits
        self.n_masks_by_change = other.n_masks_by_change
        self.masks_version = other.masks_version

    def get_change_masks(self, log: "ChangeLog", changes: tuple[int, ...]) -> list[ItemsMask | IndexType] | None:
        """Return the masks of writes to these categories since this mark, or None for all items and environments."""
        if log._clock == self.clock:
            return []
        masks: list[ItemsMask | IndexType] = []
        for change in changes:
            counters = log._counters[change]
            if (
                counters is None
                or counters.all_clock > self.clock
                or (change in _COMMIT_CHANGES and log._commit_clock > self.clock)
            ):
                return None
            masks += counters.masks[self.n_masks_by_change[change] :]
        return masks


class _Invalidation:
    """Track which environments need a refresh after a change to a state array's dependencies.

    A commit updates all environments consistently. The next query picks up the commit mark lazily.
    """

    __slots__ = ("changes", "mark", "pending_envs_mask", "is_all_stale", "n_commits")

    def __init__(self, changes: tuple[int, ...], log: "ChangeLog") -> None:
        self.changes = changes
        self.mark = _LogMark()
        self.reset(log, is_all_stale=log._commit_production is None)

    def reset(self, log: "ChangeLog", is_all_stale: bool) -> None:
        self.n_commits = log._n_commits
        # Environments left stale before the last partial write, None for none, ignored when 'is_all_stale'
        self.pending_envs_mask: torch.Tensor | None = None
        self.is_all_stale = is_all_stale
        if not is_all_stale:
            self.mark.copy_from(log._commit_mark)

    def _sync_commit(self, log: "ChangeLog") -> None:
        if self.n_commits != log._n_commits:
            self.reset(log, is_all_stale=log._commit_production is None)

    def is_stale(self, log: "ChangeLog") -> bool:
        self._sync_commit(log)
        if self.is_all_stale or self.pending_envs_mask is not None:
            return True
        if log._clock == self.mark.clock:
            return False
        mark_clock, versions = self.mark.clock, log._versions
        for change in self.changes:
            if versions[change] > mark_clock:
                return True
        return False

    def get_stale_masks(self, log: "ChangeLog") -> list[ItemsMask | IndexType] | None:
        """Return the masks of stale items and environments, or None if all items in all environments are stale.

        Keep the item indices until the caller decides whether to refresh individual items or entire environments.
        """
        self._sync_commit(log)
        if self.is_all_stale:
            return None
        masks = self.mark.get_change_masks(log, self.changes)
        if masks is not None and self.pending_envs_mask is not None:
            masks.append(self.pending_envs_mask)
        return masks

    def mark_fresh(self, log: "ChangeLog", envs_idx: IndexType | None, was_stale: bool) -> None:
        """Record that a write or a refresh updated this array in the given environments."""
        # Leave the caller's indices untouched and avoid synchronizing to check whether any environments remain.
        pending_mask = None
        if (
            was_stale
            and envs_idx is not None
            and _refresh_depth == 0
            and not any(envs_idx is envs_all for envs_all in log._envs_idx_all)
        ):
            masks = self.get_stale_masks(log)
            # Reusing the same indices covers the pending edits without building a device mask.
            if masks is None or not all(_is_same_envs_idx(mask, envs_idx) for mask in masks):
                stale_envs_mask = None if masks is None else _get_envs_mask(log.n_envs, masks, log._true)
                pending_mask = ~_get_envs_mask(log.n_envs, (envs_idx,), log._true)
                if stale_envs_mask is not None:
                    pending_mask &= stale_envs_mask
        self.n_commits = log._n_commits
        self.is_all_stale = False
        self.pending_envs_mask = pending_mask
        self.mark.update(log)


@dataclasses.dataclass(slots=True, eq=False)
class _SourceSet:
    """The arrays a computation depends on in one change log and the clock of their latest write."""

    entries: frozenset[int]
    clock: int
    # A commit writes state arrays without visiting their individual versions.
    has_committed_source: bool


class _WriteSources(NamedTuple):
    """Inputs of one computation that a write changed together."""

    log: "ChangeLog"
    entries: frozenset[int]


class _Production:
    """Record which inputs produced a group of derived arrays and when.

    A partial write leaves earlier values in the other environments. Outputs can share this record only when
    those values have the same dependencies and the same pending environments.
    """

    __slots__ = ("sources", "marks", "pending", "_source_sets", "resolved_mask")

    def __init__(
        self,
        sources: dict["ChangeLog", tuple[int, ...]],
        marks: dict["ChangeLog", _LogMark] | None = None,
        pending: dict[_WriteSources | None, torch.Tensor] | None = None,
    ) -> None:
        self.sources = sources
        self.marks = {log: _LogMark(log._clock, log._n_commits) for log in sources} if marks is None else marks
        # Keep the inputs that invalidated each skipped environment so a later query can exclude them.
        # A mask with no source represents an uncomputed output and applies even when every input is excluded.
        self.pending = pending
        # Each query can exclude arrays or restrict the changes it follows. Resolve its sources once for both
        # the host freshness check and the environment mask.
        self._source_sets: dict[tuple, dict[ChangeLog, _SourceSet]] = {}
        # The last mask passed to a kernel lets '_produce' recognize a complete refresh without reading the device.
        self.resolved_mask: tuple[list[IndexType | None], torch.Tensor] | None = None

    def merge_sources_into(self, sources: dict["ChangeLog", tuple[int, ...]]) -> None:
        """Include the dependencies of this computation in those of a subsequent read or partial write."""
        for log, entries in self.sources.items():
            current = sources.get(log)
            if current is None:
                sources[log] = entries
            elif current != entries:
                sources[log] = tuple(sorted(set(current).union(entries)))

    def _get_source_sets(
        self, excluded: tuple[tuple["ChangeLog", int], ...], changes: tuple[int, ...] | None
    ) -> dict["ChangeLog", _SourceSet]:
        key = (excluded, changes)
        source_sets = self._source_sets.get(key)
        if source_sets is None:
            source_sets = {}
            for log, entries in self.sources.items():
                if excluded or changes is not None:
                    entries = tuple(
                        entry
                        for entry in entries
                        if (log, entry) not in excluded
                        and (changes is None or log._entries_meta[entry].change in changes)
                    )
                if entries:
                    source_sets[log] = log._source_set(entries)
            self._source_sets[key] = source_sets
        return source_sets

    def is_stale(
        self, changes: tuple[int, ...] | None = None, excluded: tuple[tuple["ChangeLog", int], ...] = ()
    ) -> bool:
        """Check source clocks without resolving any environment indices on the device."""
        if self.pending:
            return not excluded or bool(self.get_stale_masks(changes, excluded))
        for log, sources in self._get_source_sets(excluded, changes).items():
            mark = self.marks[log]
            if sources.clock > mark.clock or (sources.has_committed_source and log._n_commits != mark.n_commits):
                return True
        return False

    def get_stale_masks(
        self, changes: tuple[int, ...] | None = None, excluded: tuple[tuple["ChangeLog", int], ...] = ()
    ) -> dict[_WriteSources | None, list[IndexType | None]]:
        """Group stale environments by the inputs that changed. An index of None reaches every environment."""
        source_sets = self._get_source_sets(excluded, changes)
        masks: dict[_WriteSources | None, list[IndexType | None]] = {}
        if self.pending:
            for inputs, mask in self.pending.items():
                if inputs is not None and excluded and all((inputs.log, entry) in excluded for entry in inputs.entries):
                    continue
                masks[inputs] = [mask]
        for log, sources in source_sets.items():
            mark = self.marks[log]
            if log._n_commits != mark.n_commits and (sources.has_committed_source or sources.clock > mark.clock):
                masks[_WriteSources(log, sources.entries)] = [None]
            elif sources.clock > mark.clock:
                for entries, writes in log._source_writes.items():
                    shared = sources.entries.intersection(entries)
                    if not shared:
                        continue
                    inputs = _WriteSources(log, shared)
                    for clock, envs_idx in reversed(writes):
                        if clock <= mark.clock:
                            break
                        masks.setdefault(inputs, []).append(envs_idx)
        return masks

    def get_uncovered_masks(
        self, changes: tuple[int, ...] | None, envs_idx: IndexType
    ) -> dict[_WriteSources | None, list[IndexType | None]]:
        """Return the writes whose coverage cannot be established on the host.

        A kernel passed the mask from 'get_stale_envs_mask' covers every pending write only if the inputs
        used to build that mask still match.
        """
        stale = self.get_stale_masks(changes)
        if self.resolved_mask is not None:
            previous, envs_mask = self.resolved_mask
            if envs_mask is envs_idx:
                masks = list(chain.from_iterable(stale.values()))
                if len(masks) == len(previous) and all(mask is old for mask, old in zip(masks, previous)):
                    return {}
        return {
            inputs: masks
            for inputs, masks in stale.items()
            if not all(_is_same_envs_idx(mask, envs_idx) for mask in masks)
        }


class _ArrayMeta:
    """Registration-time metadata and attached records for one tracked array entry."""

    __slots__ = (
        "name",
        "kind",
        "change",
        "invalidated_by",
        "arrays",
        "envs_axis",
        "is_committed",
        "is_source",
        "source_sets",
        "production",
        "production_commit",
        "commit_production",
        "derived_refresh",
        "state_refresh_idx",
        "invalidation",
    )

    def __init__(self, item: ArrayItem, arrays: tuple[Any, ...]) -> None:
        # A write of the model changes it, unless its field places or shapes the surface (see 'StateChange')
        change = StateChange.MODEL if item.kind == DataKind.INFO and item.change is None else item.change
        self.name, self.kind = item.name, item.kind
        self.change = None if change is None else int(change)
        self.invalidated_by = None if item.invalidated_by is None else tuple(map(int, item.invalidated_by))
        self.arrays, self.envs_axis = arrays, item.envs_axis
        self.is_committed = item.kind != DataKind.INFO
        # Commands and state arrays with declared invalidation categories leave derived arrays fresh.
        self.is_source = (
            item.kind not in _COMPUTED_KINDS
            and self.change != StateChange.INPUT
            and (item.kind == DataKind.INFO or self.invalidated_by is None)
        )
        self.source_sets: list[_SourceSet] = []
        self.production: _Production | None = None
        self.production_commit = -1
        self.commit_production: _Production | None = None
        self.derived_refresh: _DerivedRefresh | None = None
        self.state_refresh_idx: int | None = None
        self.invalidation: _Invalidation | None = None


class _DerivedRefresh(NamedTuple):
    """A registered refresh computing derived arrays, with the entries it writes and reads."""

    refresh: Callable[[torch.Tensor | None], None]
    entries: tuple[int, ...]
    sources: frozenset[int]
    reads: frozenset[int]


@dataclasses.dataclass(slots=True, eq=False)
class _StateRefresh:
    refresh: Callable[..., None]
    policy: REFRESH_POLICY
    entries: tuple[int, ...]
    tracker: Tracker | None
    is_tracking_item_indices: bool
    is_marked: bool = False
    # Repeated marks need no further EXPLICIT refresh until a write changes one of these versions.
    versions: tuple[int, ...] | None = None


class ChangeLog:
    """Record changes to one trackable and maintain the freshness of its arrays.

    Each write advances the log clock and stamps the affected arrays and change categories. The log keeps partial
    writes to the state until the next commit. Trackers resolve the masks on the device when a consumer asks.

    Parameters
    ----------
    n_envs : int
        Number of parallel environments, or one for an unbatched scene.
    envs_idx : Iterable[torch.Tensor], optional
        Index tensors known to select every environment. The log recognizes them by identity without reading the device.
        Defaults to ().
    run_refresh : Callable[[Callable[[torch.Tensor | None], None], torch.Tensor | None], None] | None, optional
        Run a refresh on the selected environments, for example to record it as one operation in a differentiable
        rollout. Defaults to None to call the refresh directly.
    on_model_change : Callable[[], None] | None, optional
        Called on a model edit, including an INFO array that changes the geometry. Defaults to None.
    items_args : tuple[str, ...], optional
        Names of tagged method arguments that select items. A write without any of these arguments reaches all items.
        Defaults to ().
    """

    def __init__(
        self,
        n_envs: int,
        *,
        envs_idx: Iterable[torch.Tensor] = (),
        run_refresh: Callable[[Callable[[torch.Tensor | None], None], torch.Tensor | None], None] | None = None,
        on_model_change: Callable[[], None] | None = None,
        items_args: tuple[str, ...] = (),
    ) -> None:
        self.n_envs = n_envs
        self._run_refresh = run_refresh
        self._on_model_change = on_model_change
        self._items_args = items_args
        # The innermost tagged setter names the environments and items together on both write paths (see 'mutates').
        self._is_tracking_item_indices = False
        self._write_mask: ItemsMask | None = None
        # Each version is the clock at the last write. A commit stamps one clock for all its entries (see 'commit').
        self._versions = [0] * _N_CHANGES
        self._clock = 0
        self._commit_clock = 0
        self._n_commits = 0
        # For a derived array only writes to its own sources count. A full write replaces earlier masks of
        # the same sources. A commit supersedes them all.
        self._source_writes: dict[tuple[int, ...], list[tuple[int, IndexType | None]]] = {}
        self._n_recorded_launches = 0
        self._true = torch.ones((), dtype=torch.bool, device=gs.device)
        # Keep masks only for entries that a consumer follows.
        self._counters: list[_Counters | None] = [None] * _N_CHANGES
        self._masks_version = 0
        # The counters of the categories a commit changes, whose masks it drops (see 'commit')
        self._commit_counters: list[_Counters] = []
        # The outermost tagged call notifies subscribers once for all nested changes.
        self._subscribers: list[Subscriber] = []
        self._mutation_changes: set[int] = set()
        self._entries_meta: list[_ArrayMeta | None] = [None] * _N_CHANGES
        self._source_entries: tuple[int, ...] = ()
        self._source_sets: dict[tuple[int, ...], _SourceSet] = {}
        # A registered derived refresh narrows the default set of all sources to those its callback reads.
        self._commit_production: _Production | None = None
        self._commit_productions: dict[tuple[int, ...], _Production] = {}
        self._commit_mark = _LogMark()
        self._envs_idx_all = tuple(envs_idx)
        self._derived_refreshes: list[_DerivedRefresh] = []
        self._state_refreshes: list[_StateRefresh] = []
        self._n_state_refreshes_marked = 0
        self._has_tracker_state_refreshes = False
        # Last clock at which all per-environment invalidations had been applied, or -1 if unknown.
        self._invalidations_applied_at = -1
        self._state_refreshes_by_changes: dict[tuple[StateChange, ...], tuple[_StateRefresh, ...]] = {}
        self._added_writes: dict[tuple[int, ...], _LogWrite] = {}
        self._arrays: list[Any] = []
        weakref.finalize(self, _untrack_arrays, self._arrays)

    # ------------------------------------------------------------------------------------
    # ------------------------------------- arrays ---------------------------------------
    # ------------------------------------------------------------------------------------

    def register_arrays(self, items: Iterable[DataItem]) -> None:
        """Track the arrays of the state, of the model and derived from them among some data items.

        An array already tracked is skipped, so that a component tracking its arrays as it builds them leaves the
        registration of all the data of its trackable valid.

        Parameters
        ----------
        items : Iterable[DataItem]
            The log tracks INFO, DERIVED and SCRATCH arrays and state arrays declaring 'change' or 'invalidated_by'.
            It skips gradients and unclassified state arrays such as error flags.
        """
        self._added_writes.clear()
        log_ref = weakref.ref(self)
        _install_launch_tracker()
        _LAUNCH_TRACKER.clear()
        for item in items:
            if not isinstance(item, ArrayItem) or item.kind not in _TRACKED_KINDS or item.name.endswith(".grad"):
                continue
            if item.kind == DataKind.STATE and item.change is None and item.invalidated_by is None:
                continue
            # A torch tensor, such as the step counts of the simulator, is no quadrants array, and an array several
            # items reach is tracked once.
            if isinstance(item.array, torch.Tensor) or item.array in _TRACKED_ARRAYS:
                continue
            # A placeholder of data allocated on first use is tracked too, so that the methods allocating it are known
            # to write the state or the model before they do.
            entry = len(self._versions)
            # A kernel taking the array alone receives it unwrapped
            arrays = (item.array, item.array._impl) if isinstance(item.array, qd.Tensor) else (item.array,)
            self._versions.append(0)
            self._counters.append(None)
            self._entries_meta.append(_ArrayMeta(item, arrays))
            for array in arrays:
                _TRACKED_ARRAYS[array] = (log_ref, entry)
            self._arrays += arrays
        self._source_entries = tuple(
            entry for entry, meta in enumerate(self._entries_meta) if meta is not None and meta.is_source
        )
        if self._commit_production is not None:
            self._commit_production = _Production({self: self._source_entries}, {self: self._commit_mark})
        for invalidated_by in {
            meta.invalidated_by for meta in self._entries_meta if meta is not None and meta.invalidated_by is not None
        }:
            self._follow(invalidated_by)
        self._invalidations_applied_at = -1
        self._set_readers()

    def register_refresh(
        self, refresh: Callable[..., None], *, tracker: Tracker | None = None, track_item_indices: bool = False
    ) -> None:
        """Make a function bring some stale arrays to their valid value, from the current data alone, as they are read.

        A function that writes derived arrays refreshes them from their sources (see 'is_fresh'). It may also normalize
        state arrays. A function that writes only state arrays reads its sources as they stand and records no change to
        the state. The log infers its policy at registration (see 'REFRESH_POLICY').

        A launch refreshes stale state before reading or writing it. A host copy does the same except for EXPLICIT
        refreshes, so the caller can still inspect an expired value. Untracked launches rely on 'refresh_states'.

        Parameters
        ----------
        refresh : Callable[..., None]
            The function whose kernel writes identify the arrays to refresh (see 'get_accessed_paths'). A derived or
            INVALIDATION refresh takes environment indices or a mask, with None selecting all environments. An EXPLICIT
            refresh takes no arguments. A TRACKED refresh takes a 'ChangeRecord'. The log holds bound methods weakly.
        tracker : Tracker | None, optional
            A tracker of item writes in this log selects TRACKED. It must ignore commits. Without a tracker, state
            fields that declare 'invalidated_by' select INVALIDATION and the others select EXPLICIT. Defaults to None.
        track_item_indices : bool, optional
            For an INVALIDATION refresh, pass one 'ItemsMask' per write so the callback can refresh individual
            items within each environment. By default it receives one environment mask. In both cases None means
            all items in all environments.
        """
        refresh = _weakly_bound(refresh)
        fn, objects = _bound_objects(refresh)
        access = get_accessed_paths(fn)
        written = [entry for log, entry in _resolve_paths(access.paths_written, objects) if log is self]
        entries = tuple(entry for entry in written if self._entries_meta[entry].kind in _COMPUTED_KINDS)
        if not entries:
            entries = tuple(
                entry for entry in written if self._entries_meta[entry].kind in (DataKind.STATE, DataKind.WARM_START)
            )
            assert entries, "A refresh writes no tracked array."
            if tracker is not None:
                assert tracker._log is self, "A refresh of the state of the items takes a tracker of its change log."
                assert not any(is_committed for _, is_committed in tracker._items), (
                    "A refresh of the state of the items follows no commit."
                )
                tracker.pull()
                self._has_tracker_state_refreshes = True
                policy = REFRESH_POLICY.TRACKED
            elif any(self._entries_meta[entry].invalidated_by is not None for entry in entries):
                policy = REFRESH_POLICY.INVALIDATION
            else:
                policy = REFRESH_POLICY.EXPLICIT
            state_refresh_idx = len(self._state_refreshes)
            assert not track_item_indices or policy is REFRESH_POLICY.INVALIDATION
            self._state_refreshes.append(_StateRefresh(refresh, policy, entries, tracker, track_item_indices))
            log_ref, launch_tracker = weakref.ref(self), _LAUNCH_TRACKER

            # A direct read in an untracked block takes the arrays as they stand, while a refresh in that block brings
            # the arrays it reads to their valid value first (see '_ARRAY_READERS').
            def read(envs_idx: IndexType | None = None) -> bool:
                log = log_ref()
                if log is not None and (not launch_tracker.is_suspended or _refresh_depth > 0):
                    log._refresh_state(log._state_refreshes[state_refresh_idx])
                return True

            for entry in entries:
                meta = self._entries_meta[entry]
                assert meta.state_refresh_idx is None, "Two refreshes write the same array."
                meta.state_refresh_idx = state_refresh_idx
                if policy is REFRESH_POLICY.INVALIDATION:
                    assert meta.invalidated_by is not None, (
                        "A state refresh cannot mix INVALIDATION and EXPLICIT fields."
                    )
                    meta.invalidation = _Invalidation(meta.invalidated_by, self)
                    if track_item_indices:
                        self._follow(meta.invalidated_by, track_item_indices=True)
                if policy is not REFRESH_POLICY.EXPLICIT:
                    for array in meta.arrays:
                        _ARRAY_READERS[array] = read
            self._state_refreshes_by_changes.clear()
            self._added_writes.clear()
            self._invalidations_applied_at = -1
            _LAUNCH_TRACKER.clear()
            return
        assert tracker is None and not track_item_indices, "A refresh of derived arrays follows its sources."
        # A derived refresh treats state writes as normalization and would bypass per-environment invalidation.
        entries_dependent = tuple(
            entry
            for entry in written
            if self._entries_meta[entry].kind in (DataKind.STATE, DataKind.WARM_START)
            and self._entries_meta[entry].invalidated_by is not None
        )
        assert not entries_dependent, (
            f"The refresh '{fn.__qualname__}' writes the derived arrays "
            f"{[self._entries_meta[entry].name for entry in entries]} and state arrays with invalidation rules "
            f"{[self._entries_meta[entry].name for entry in entries_dependent]}. Register separate refreshes."
        )
        used = [entry for log, entry in _resolve_paths(access.paths_used, objects) if log is self]
        sources_direct = frozenset(entry for entry in used if self._entries_meta[entry].kind not in _COMPUTED_KINDS)
        reads_computed = frozenset(entry for entry in used if self._entries_meta[entry].kind in _COMPUTED_KINDS)
        derived_refresh = _DerivedRefresh(refresh, entries, sources_direct, reads_computed)
        self._derived_refreshes.append(derived_refresh)
        for entry in entries:
            meta = self._entries_meta[entry]
            assert meta.derived_refresh is None, "Two refreshes compute the same array."
            # A registered computation follows its actual sources, regardless of category.
            meta.derived_refresh = derived_refresh
            meta.invalidated_by = None
        # A derived array a refresh computes depends on the sources of the refresh, through the derived arrays it reads
        # as well, computed by the refreshes registered so far, which a commit leaves fresh until one of them is written
        # (see 'commit').
        for registered_refresh in self._derived_refreshes:
            sources, pending, refreshes_visited = set(), [registered_refresh], set()
            while pending:
                refresh_read = pending.pop()
                if refresh_read in refreshes_visited:
                    continue
                refreshes_visited.add(refresh_read)
                sources |= refresh_read.sources
                for entry in refresh_read.reads:
                    entry_refresh = self._entries_meta[entry].derived_refresh
                    if entry_refresh is not None:
                        pending.append(entry_refresh)
            sources = tuple(sorted(sources))
            production = self._commit_productions.get(sources)
            if production is None:
                production = self._commit_productions[sources] = _Production({self: sources}, {self: self._commit_mark})
            for entry in registered_refresh.entries:
                self._entries_meta[entry].commit_production = production
        _LAUNCH_TRACKER.clear()
        self._set_readers()

    def mark_stale(self, *items: StateChange | Any) -> None:
        """Request a refresh in every environment before the next launch accesses the selected arrays.

        Parameters
        ----------
        *items : StateChange | qd.Tensor
            Arrays or their change categories. With no arguments, mark every EXPLICIT and INVALIDATION refresh.
            TRACKED refreshes follow their trackers exclusively.
        """
        for state_refresh in self._state_refreshes_of(items):
            if not state_refresh.is_marked:
                state_refresh.is_marked = True
                self._n_state_refreshes_marked += 1

    def is_stale(self, *items: StateChange | Any) -> bool:
        """Whether any of the given state arrays may need a refresh.

        This host check treats a pending device mask as stale even if all its bits are false. The refresh uses
        the mask on the device so that checking for work never synchronizes the device.

        Parameters
        ----------
        *items : StateChange | qd.Tensor
            Arrays or their change categories, selected as in 'mark_stale'.
        """
        for refresh in self._state_refreshes_of(items):
            if refresh.is_marked:
                return True
            if refresh.policy is REFRESH_POLICY.INVALIDATION:
                for entry in refresh.entries:
                    if self._entries_meta[entry].invalidation.is_stale(self):
                        return True
        return False

    def _resolve_items(self, items: tuple[StateChange | Any, ...]) -> tuple[list[int], tuple[int, ...]]:
        """Separate change categories from the arrays registered with this log."""
        changes, entries = [], []
        for item in items:
            if isinstance(item, StateChange):
                changes.append(int(item))
            elif (tracked := _tracked_entry(item)) is not None and tracked[0] is self:
                entries.append(tracked[1])
        return changes, tuple(entries)

    def _state_refreshes_of(self, items: tuple[StateChange | Any, ...]) -> tuple[_StateRefresh, ...]:
        # Only requests by category repeat at each step. Caching arrays here would keep them alive.
        is_by_category = all(isinstance(item, StateChange) for item in items)
        if is_by_category and (cached := self._state_refreshes_by_changes.get(items)) is not None:
            return cached
        changes, entries = self._resolve_items(items)
        refreshes = tuple(
            refresh
            for refresh in self._state_refreshes
            if refresh.policy is not REFRESH_POLICY.TRACKED
            and (
                not items
                or any(entry in entries or self._entries_meta[entry].change in changes for entry in refresh.entries)
            )
        )
        if is_by_category:
            self._state_refreshes_by_changes[items] = refreshes
        return refreshes

    def refresh_states(self, *, policy: REFRESH_POLICY | None = None, before_partial_write: bool = False) -> None:
        """Refresh stale state arrays before an untracked read or a partial overwrite.

        Parameters
        ----------
        policy : REFRESH_POLICY | None, optional
            Restrict the refresh to this policy and leave the others pending. Defaults to None for all policies.
        before_partial_write : bool, optional
            Consume only batch-wide marks and pending item edits. A partial write preserves invalidations in
            other environments but loses the individual item indices in them (see '_Invalidation.mark_fresh').
            Defaults to False.
        """
        if (
            self._invalidations_applied_at == self._clock
            and not self._n_state_refreshes_marked
            and not self._has_tracker_state_refreshes
        ):
            return
        for state_refresh in self._state_refreshes:
            if policy is not None and state_refresh.policy is not policy:
                continue
            if before_partial_write and not (state_refresh.is_marked or state_refresh.is_tracking_item_indices):
                continue
            self._refresh_state(state_refresh)
        if not before_partial_write and (policy is None or policy is REFRESH_POLICY.INVALIDATION):
            self._invalidations_applied_at = self._clock

    def _refresh_state(self, state_refresh: _StateRefresh) -> None:
        """Run a refresh of the state in the environments where one of its arrays is stale, if any."""
        refresh, policy = state_refresh.refresh, state_refresh.policy
        recording = _RECORDED_STATE_REFRESHES.get()
        if recording is not None and recording.run_replayed is not None:
            # Replay the original mask even if the restored log reports different pending changes.
            args = recording.args_by_refresh.pop(refresh, None)
            if args is not None:
                with _refreshing_state():
                    recording.run_replayed(refresh, args)
            return

        envs_mask = None
        if policy is REFRESH_POLICY.TRACKED:
            record = state_refresh.tracker.pull()
            if record is None:
                return
            args = (record,)
        elif state_refresh.is_marked:
            state_refresh.is_marked = False
            self._n_state_refreshes_marked -= 1
            if policy is REFRESH_POLICY.EXPLICIT:
                versions = tuple(self._versions[self._entries_meta[entry].change] for entry in state_refresh.entries)
                if state_refresh.versions == versions:
                    return
                state_refresh.versions = versions
                args = ()
            else:
                args = (None,)
        elif policy is REFRESH_POLICY.EXPLICIT or self._invalidations_applied_at == self._clock:
            return
        else:
            # One write can invalidate several outputs of this refresh. They reference the same mask, so process
            # it once without comparing index tensors on the device.
            masks: dict[int, ItemsMask | IndexType] | None = {}
            for entry in state_refresh.entries:
                invalidation = self._entries_meta[entry].invalidation
                if not invalidation.is_stale(self):
                    continue
                stale_masks = invalidation.get_stale_masks(self)
                if stale_masks is None:
                    masks = None
                    break
                masks.update((id(mask), mask) for mask in stale_masks)
            if masks is None:
                args = (None,)
            elif not masks:
                return
            elif state_refresh.is_tracking_item_indices:
                item_masks = tuple(
                    mask if isinstance(mask, ItemsMask) else ItemsMask(mask, items=None) for mask in masks.values()
                )
                args = (item_masks,)
            else:
                # A recorded refresh retains its mask for replay. Autodiff on another tape requires a full launch
                if recording is not None or impl.get_runtime().target_tape in (None, _LAUNCH_TRACKER):
                    envs_mask = _get_envs_mask(self.n_envs, masks.values(), self._true)
                if envs_mask is not None and gs.backend == gs.metal:
                    torch.mps.synchronize()
                args = (envs_mask,)

        with _refreshing_state():
            if recording is not None:
                recording.args_by_refresh[refresh] = (envs_mask.clone(),) if envs_mask is not None else args
            if recording is None and self._run_refresh is not None:
                self._run_refresh(lambda envs_idx: refresh(*args), None)
            else:
                refresh(*args)
        if policy is REFRESH_POLICY.INVALIDATION:
            for entry in state_refresh.entries:
                self._entries_meta[entry].invalidation.mark_fresh(self, envs_idx=None, was_stale=False)

    def _set_readers(self) -> None:
        for entry, meta in enumerate(self._entries_meta):
            if meta is not None and meta.kind in _COMPUTED_KINDS:
                read = self._reader(entry)
                for array in meta.arrays:
                    _ARRAY_READERS[array] = read

    def _reader(self, entry: int) -> Callable[[IndexType | None], bool]:
        """Return the function a read of a derived or scratch array calls first (see '_ARRAY_READERS').

        It refreshes the array if it is not fresh and a refresh of its trackable computes it, and tells whether the read
        goes on, which it does for a refreshable array alone: fresh in the environments read, or computed by a refresh.
        A read within a block of untracked launches finds the arrays as the block left them (see 'untracked_launches').
        """
        meta = self._entries_meta[entry]
        log_ref, launch_tracker, array = weakref.ref(self), _LAUNCH_TRACKER, meta.arrays[0]
        is_scratch = meta.kind == DataKind.SCRATCH
        has_refresh = meta.derived_refresh is not None

        def read(envs_idx: IndexType | None = None) -> bool:
            if launch_tracker.is_suspended and not launch_tracker.is_refreshing:
                return True
            log = log_ref()
            if log is None:
                return True
            if _KIND_SCOPES:
                if _effective_kind(log, entry) != DataKind.DERIVED:
                    return True
            elif is_scratch:
                return True
            if has_refresh:
                production = log._production_of(entry)
                if production is None or production.is_stale():
                    log._refresh(log._entries_meta[entry].derived_refresh)
                return True
            return log.is_fresh(array, envs_idx=envs_idx)

        return read

    def _source_set(self, sources: tuple[int, ...]) -> _SourceSet:
        """Return the source set of some sources, made on its first request and kept up to date by every write since."""
        source_set = self._source_sets.get(sources)
        if source_set is None:
            source_set = self._source_sets[sources] = _SourceSet(
                frozenset(sources),
                max(self._versions[source] for source in sources),
                any([self._entries_meta[source].is_committed for source in sources]),
            )
            for source in sources:
                self._entries_meta[source].source_sets.append(source_set)
        return source_set

    def _production_of(self, entry: int) -> _Production | None:
        # A commit supersedes earlier writes in constant time. Scratch arrays never inherit a commit's production.
        meta = self._entries_meta[entry]
        if meta.production_commit == self._n_commits:
            return meta.production
        if self._commit_production is None or meta.kind == DataKind.SCRATCH:
            return None
        return self._commit_production if meta.commit_production is None else meta.commit_production

    def is_fresh(self, array: Any, *, excluded: tuple[Any, ...] = (), envs_idx: IndexType | None = None) -> bool:
        """Whether a tracked array is known to be fresh in the requested environments.

        A derived array is fresh until a write of a category it is invalidated by (see 'field'), every category by
        default, reaches an array of the state or of the model it was computed from. A derived array that a refresh
        computes follows every such array the refresh reads, whatever its category. An array of the state counts as
        the last commit left it, such as the accelerations, fresh until any array of the state or of the model is
        written. The first call resolves the sources to follow. Later calls check their clocks on the host.

        With no 'envs_idx', this check never reads the device. A pending mask makes it return False even when
        every bit is false. Use 'get_stale_envs_mask' to check which environments need work on the device.

        Parameters
        ----------
        array : qd.Tensor
            An array of the trackable, never fresh until the trackable tracks it.
        excluded : tuple[qd.Tensor, ...], optional
            The arrays whose writes do not count, such as the configuration for a quantity of the static links alone.
            Defaults to ().
        envs_idx : IndexType | None, optional
            The environments to check. Passing indices can synchronize the device to inspect a pending mask.
            Defaults to None for the whole batch.
        """
        production, changes = self._get_array_dependencies(array)
        if production is None:
            return False
        excluded_entries = ()
        if excluded:
            excluded_entries = tuple(tracked for item in excluded if (tracked := _tracked_entry(item)) is not None)
        if envs_idx is None:
            return not production.is_stale(changes, excluded_entries)
        masks = production.get_stale_masks(changes, excluded_entries)
        if not masks:
            return True
        stale_envs_mask = _get_envs_mask(self.n_envs, chain.from_iterable(masks.values()), self._true)
        return stale_envs_mask is not None and not stale_envs_mask[indices_to_mask(envs_idx)].any()

    def _get_array_dependencies(self, array: Any) -> tuple[_Production | None, tuple[int, ...] | None]:
        tracked = _tracked_entry(array)
        if tracked is None or tracked[0] is not self:
            return None, None
        entry = tracked[1]
        return self._production_of(entry), self._entries_meta[entry].invalidated_by

    def get_stale_envs_mask(self, array: Any) -> torch.Tensor | None:
        """Return the device mask of stale environments, or None for all environments.

        The mask is all false when every environment is fresh. Passing it to a kernel that writes the array
        clears its pending changes without a device synchronization. See 'is_fresh' for the conservative host check.

        Parameters
        ----------
        array : qd.Tensor
            A tracked array of this change log.
        """
        production, changes = self._get_array_dependencies(array)
        if production is None:
            return None
        masks = list(chain.from_iterable(production.get_stale_masks(changes).values()))
        envs_mask = _get_envs_mask(self.n_envs, masks, self._true)
        if envs_mask is not None:
            production.resolved_mask = (masks, envs_mask)
        return envs_mask

    def is_stale_mask_covered(self, array: Any, envs_idx: IndexType) -> bool:
        """Check whether a write covers all stale environments using only information available on the host.

        False can mean coverage is unknown. Different device masks may select the same environments or none at all.

        Parameters
        ----------
        array : qd.Tensor
            The array the write updates.
        envs_idx : IndexType
            The environments the write updates. A tensor matches only by identity to avoid a device synchronization.
        """
        production, changes = self._get_array_dependencies(array)
        if production is None:
            return False
        return not production.get_uncovered_masks(changes, envs_idx)

    def refresh(self, array: Any) -> None:
        """Refresh a derived array where it is not fresh, through the function computing it (see 'register_refresh').

        Parameters
        ----------
        array : qd.Tensor
            A derived array that a refresh computes, left as it is until the trackable tracks it.
        """
        tracked = _tracked_entry(array)
        if tracked is not None and tracked[0] is self:
            self._refresh(self._entries_meta[tracked[1]].derived_refresh)

    def _refresh(self, derived_refresh: _DerivedRefresh) -> None:
        global _refresh_depth
        # Scratch arrays count only where a scope makes them derived. Merge the writes before resolving the
        # environment mask so that shared inputs of several outputs are processed just once.
        productions = {
            self._production_of(entry)
            for entry in derived_refresh.entries
            if _effective_kind(self, entry) == DataKind.DERIVED
        }
        stale_envs_mask = None
        if None not in productions:
            masks = {}
            for production in productions:
                for group in production.get_stale_masks().values():
                    masks.update((id(mask), mask) for mask in group)
            if not masks:
                return
            # A different tape reverses the kernel by autodiff, which requires a full launch.
            if impl.get_runtime().target_tape in (None, _LAUNCH_TRACKER):
                stale_envs_mask = _get_envs_mask(self.n_envs, masks.values(), self._true)
        # The mask is computed on the torch stream, which Metal does not share with the kernels reading it
        if stale_envs_mask is not None and gs.backend == gs.metal:
            torch.mps.synchronize()
        # The productions the refresh makes leave no environment pending, since it refreshes every one of them it must
        _refresh_depth += 1
        try:
            if self._run_refresh is None:
                derived_refresh.refresh(stale_envs_mask)
            else:
                self._run_refresh(derived_refresh.refresh, stale_envs_mask)
        finally:
            _refresh_depth -= 1

    def _produce(
        self,
        logs_entries: dict["ChangeLog", tuple[int, ...]],
        sources: dict["ChangeLog", tuple[int, ...]],
        envs_idx: IndexType | None,
    ) -> None:
        """Record the dependencies of a write to derived arrays, keeping skipped environments pending."""
        # A refresh covers every stale environment. A full write also replaces every previous computation.
        if envs_idx is None or _refresh_depth > 0 or any(envs_idx is envs_all for envs_all in self._envs_idx_all):
            production = _Production(sources)
            for log, entries in logs_entries.items():
                for entry in entries:
                    meta = log._entries_meta[entry]
                    meta.production = production
                    meta.production_commit = log._n_commits
            return

        # A single masked launch can update arrays with different pending environments. Resolve each distinct
        # set of dependencies once, without merging stale environments across unrelated outputs.
        groups: dict[tuple[_Production | None, tuple[int, ...] | None], list[_ArrayMeta]] = {}
        for log, entries in logs_entries.items():
            for entry in entries:
                meta = log._entries_meta[entry]
                groups.setdefault((log._production_of(entry), meta.invalidated_by), []).append(meta)
                meta.production_commit = log._n_commits

        skipped_envs_mask = None
        for (previous, changes), outputs in groups.items():
            dependencies = sources.copy()
            if previous is None:
                # A first partial write leaves every skipped environment uncomputed.
                stale = {None: [None]}
            else:
                previous.merge_sources_into(dependencies)
                stale = previous.get_uncovered_masks(changes, envs_idx)
            pending = {}
            for inputs, masks in stale.items():
                if skipped_envs_mask is None:
                    skipped_envs_mask = ~_get_envs_mask(self.n_envs, (envs_idx,), self._true)
                mask = _get_envs_mask(self.n_envs, masks, self._true)
                pending[inputs] = skipped_envs_mask if mask is None else mask & skipped_envs_mask
            production = _Production(dependencies, pending=pending or None)
            for meta in outputs:
                meta.production = production

    def restore(self, is_modified: bool, *, invalidations_applied: bool = False) -> None:
        """Restore the freshness of the saved state. The owner reapplies explicit marks with 'mark_stale'.

        Parameters
        ----------
        is_modified : bool
            Whether the state changed since the last commit, leaving derived arrays stale.
        invalidations_applied : bool, optional
            Whether the saved state already incorporates all per-environment invalidations. Defaults to False.
        """
        if is_modified:
            self._n_commits += 1
            self._source_writes.clear()
            self._commit_production = None
        else:
            # Loading an exact frame supersedes derived writes from the previous trajectory.
            self.commit()

        # Report scratch writes before resetting trackers so the restore itself triggers no item refresh.
        entries_scratch = tuple(
            entry for entry, meta in enumerate(self._entries_meta) if meta is not None and meta.kind == DataKind.SCRATCH
        )
        self._invalidate_entries(entries_scratch)
        self._record(*entries_scratch)
        self._n_state_refreshes_marked = 0
        self._invalidations_applied_at = -1
        for refresh in self._state_refreshes:
            refresh.is_marked = False
            if refresh.policy is REFRESH_POLICY.TRACKED:
                refresh.tracker.pull()
            elif refresh.policy is REFRESH_POLICY.EXPLICIT:
                refresh.versions = None
            else:
                # An exact snapshot can include all per-environment updates while its derived arrays are still stale.
                for entry in refresh.entries:
                    invalidation = self._entries_meta[entry].invalidation
                    if is_modified and invalidations_applied:
                        invalidation.mark_fresh(self, envs_idx=None, was_stale=False)
                    else:
                        invalidation.reset(self, is_all_stale=is_modified)

    def _invalidate_entries(self, entries: tuple[int, ...], envs_idx: IndexType | None = None) -> None:
        """Leave some computed arrays in need of a refresh in some environments, until a refresh or a commit.

        The environments are all of them for None, and the others keep the arrays as fresh as they were, those of an
        array without environments being written whole.
        """
        # A step launches its kernels over every environment, which this plain loop serves at no extra cost
        if envs_idx is None or any(envs_idx is envs_all for envs_all in self._envs_idx_all):
            for entry in entries:
                meta = self._entries_meta[entry]
                meta.production = None
                meta.production_commit = self._n_commits
            return
        # Other arrays may still use the same production. Preserve their freshness and snapshot any shared commit
        # marks before the next commit advances them.
        productions: dict[_Production, _Production] = {}
        for entry in entries:
            meta = self._entries_meta[entry]
            production = None
            if meta.envs_axis is not None:
                production = self._production_of(entry)
            if production is not None:
                previous, production = production, productions.get(production)
                if production is None:
                    pending = previous.pending.copy() if previous.pending else {}
                    mask = _get_envs_mask(self.n_envs, (envs_idx,), self._true)
                    pending[None] = mask if None not in pending else pending[None] | mask
                    production = productions[previous] = _Production(
                        previous.sources, {log: copy.copy(mark) for log, mark in previous.marks.items()}, pending
                    )
            meta.production = production
            meta.production_commit = self._n_commits

    @property
    def is_committed(self) -> bool:
        """Whether nothing was recorded since the last commit, which leaves every derived array fresh."""
        return self._clock == self._commit_clock and self._commit_production is not None

    def is_modified(self, *changes: StateChange) -> bool:
        """Whether a change of some categories was recorded since the last commit, read on the host.

        A restore of a state recorded unmodified counts as a commit (see 'restore'), and a refresh changes no category.

        Parameters
        ----------
        *changes : StateChange
            The categories checked, all of them but INPUT if none.
        """
        clock, versions = self._commit_mark.clock, self._versions
        return any([versions[change] > clock for change in changes or _MODIFIED_CHANGES])

    def commit(self) -> None:
        """Record that every array of the state was written and every derived one computed, in every environment.

        The derived arrays are fresh from then on, until an array they are computed from is written. The trackers of
        the geometry and of the dynamics report the commit as a change of every environment.
        """
        # One clock stands for all committed writes. No source or derived array needs to be visited at a substep.
        clock = self._clock
        self._clock += 1
        self._n_commits += 1
        self._source_writes.clear()
        self._commit_clock = self._clock
        # A commit preserves the result of the last invalidation pass (see 'refresh_states').
        if self._invalidations_applied_at == clock:
            self._invalidations_applied_at = self._clock
        for counters in self._commit_counters:
            if counters.masks:
                counters.drop()
                self._masks_version += 1
        self._commit_mark.update(self)
        # The productions of a commit share its mark of the change log, fixing their sources (see 'register_refresh')
        if self._commit_production is None:
            self._commit_production = _Production({self: self._source_entries}, {self: self._commit_mark})

    def add(self, *items: StateChange | Any, envs_idx: IndexType | None = None) -> None:
        """Record changes of some categories and writes of some tracked arrays outside any tagged method or launch.

        It records a change of a component that holds no tracked array, such as the parameters of a sensor, and a write
        through a view or a restore, which no launch records. The derived arrays written are fresh in the environments
        written, as computed from the state.

        Parameters
        ----------
        *items : StateChange | qd.Tensor
            The categories changed and the arrays written, those the trackable does not track left out.
        envs_idx : IndexType | None, optional
            The environments changed, all of them for None. They are kept as given, without a copy, and read only when
            a tracker reads the change: the caller must never write them in place afterward, which corrupts the
            record. Defaults to None.
        """
        if _noop_depth > 0:
            return
        changes, entries = self._resolve_items(items)
        if not entries:
            if changes:
                self._record(*changes, envs_idx=envs_idx)
            return
        write = self._added_writes.get(entries)
        if write is None:
            write = self._added_writes[entries] = self._log_write(entries)
        self._record_write(write, envs_idx, changes)
        entries_derived = tuple(
            entry for entry in write.entries_computed if self._entries_meta[entry].kind == DataKind.DERIVED
        )
        if entries_derived:
            self._produce({self: entries_derived}, {self: self._source_entries}, envs_idx)

    def _log_write(self, entries: tuple[int, ...], *, inferred: bool = False) -> "_LogWrite":
        entries_meta = self._entries_meta
        entries_state = tuple(entry for entry in entries if entries_meta[entry].kind not in _COMPUTED_KINDS)
        changes = {entries_meta[entry].change for entry in entries_state if entries_meta[entry].change is not None}
        is_model = any(entries_meta[entry].kind == DataKind.INFO for entry in entries_state)
        entries_sources = tuple(entry for entry in entries_state if entries_meta[entry].is_source)
        entries_computed = tuple(entry for entry in entries if entries_meta[entry].kind in _COMPUTED_KINDS)
        # A tagged method can take a branch that skips some outputs. Only confirmed writes clear invalidations.
        entries_dependent = ()
        if not inferred:
            entries_dependent = tuple(entry for entry in entries_state if entries_meta[entry].invalidation is not None)
        return _LogWrite(
            weakref.ref(self), entries, entries_computed, entries_dependent, tuple(changes), entries_sources, is_model
        )

    def _record_write(
        self, write: "_LogWrite", envs_idx: IndexType | None, extra_changes: list[int] | None = None
    ) -> None:
        # A write can change dependencies and update their dependents together. Check staleness before advancing
        # any version, then mark the written environments fresh against the new versions.
        if write.entries_dependent and envs_idx is not None and _refresh_depth == 0:
            stale_entries = {
                entry for entry in write.entries_dependent if self._entries_meta[entry].invalidation.is_stale(self)
            }
        else:
            stale_entries = ()
        # Maintenance writes normalize state without invalidating the arrays derived from it.
        if _refresh_depth > 0:
            entries, changes, is_model = write.entries_computed, (), False
        else:
            entries, changes, is_model = write.entries, write.changes, write.is_model
        if extra_changes:
            changes = (*changes, *extra_changes)
        if entries or changes:
            envs_idx = self._record(*changes, *entries, envs_idx=envs_idx, is_model=is_model)
        if write.entries_sources and _refresh_depth == 0:
            writes = self._source_writes.get(write.entries_sources)
            if writes is None:
                writes = self._source_writes[write.entries_sources] = []
            elif envs_idx is None:
                writes.clear()
            writes.append((self._clock, envs_idx))
            if write.n_source_sets != len(self._source_sets):
                write.n_source_sets = len(self._source_sets)
                write.source_sets = tuple(
                    dict.fromkeys(
                        source_set
                        for entry in write.entries_sources
                        for source_set in self._entries_meta[entry].source_sets
                    )
                )
            for source_set in write.source_sets:
                source_set.clock = self._clock
        for entry in write.entries_dependent:
            invalidation = self._entries_meta[entry].invalidation
            invalidation.mark_fresh(self, envs_idx, entry in stale_entries)
            if invalidation.pending_envs_mask is not None:
                self._invalidations_applied_at = -1

    def _record(self, *changes: int, envs_idx: IndexType | None = None, is_model: bool = False) -> IndexType | None:
        """Record a change of some categories and tracked arrays in some environments, all of them for None.

        The change reaches the items the innermost tagged call running names (see 'mutates'). A category no tracker
        follows only bumps its version, its environments and items left unresolved.
        """
        # A local pose changes GEOMETRY alone but is still part of the model a backward pass needs.
        if self._on_model_change is not None and (is_model or StateChange.MODEL in changes):
            self._on_model_change()
        self._clock += 1
        clock = self._clock
        # Kernels receive the full index tensor even in an unbatched scene. Only the canonical index tensor stands
        # for None. A permutation of all environments must stay paired with the corresponding rows of items.
        if envs_idx is not None and any(envs_idx is envs_all for envs_all in self._envs_idx_all):
            envs_idx = None
        for change in changes:
            self._versions[change] = clock
        items = None
        if self._write_mask is not None and _refresh_depth == 0:
            if self._subscribers:
                self._mutation_changes.update([change for change in changes if change < _N_CHANGES])
            # A kernel can receive a new tensor for the same environments. Keep the caller's tensor so the
            # next read can recognize it without a device synchronization. Host indices are already resolved.
            if envs_idx is not None and isinstance(self._write_mask.envs_idx, torch.Tensor):
                envs_idx = self._write_mask.envs_idx
            items = self._write_mask.items
        items_mask = envs_idx if items is None else ItemsMask(envs_idx, items)
        for change in changes:
            counters = self._counters[change]
            if counters is None:
                continue
            self._masks_version += 1
            mask = items_mask if counters.is_tracking_item_indices else envs_idx
            if mask is None or (len(counters.masks) >= _MAX_MASKS and change not in _COMMIT_CHANGES):
                counters.all_clock = clock
                counters.drop()
            else:
                counters.masks.append(mask)
        return envs_idx

    # ------------------------------------------------------------------------------------
    # ----------------------------------- consumers --------------------------------------
    # ------------------------------------------------------------------------------------

    def subscribe(self, subscriber: "Subscriber") -> None:
        """Register an eager subscriber, called back after the subscribers registered before it.

        Parameters
        ----------
        subscriber : Subscriber
            The subscriber, called back as a tagged method that changed any of its categories returns.
        """
        self._subscribers.append(subscriber)

    def track(self, *items: StateChange | Any) -> Tracker:
        """Return a tracker of the changes of some categories and of the writes of some tracked arrays.

        Parameters
        ----------
        *items : StateChange | qd.Tensor
            The categories and the arrays the tracker reports, every category if none. An array counts as written by
            the launches, the refreshes, the additions and the restores writing it, a commit leaving it as it is.
        """
        return Tracker(self, *items)

    def _follow(self, changes: Iterable[int], *, track_item_indices: bool = False) -> None:
        """Keep the environments the changes of some categories and arrays reach, which a commit drops for its own."""
        for change in changes:
            if self._counters[change] is None:
                self._counters[change] = _Counters()
                if change in _COMMIT_CHANGES:
                    self._commit_counters.append(self._counters[change])
            if track_item_indices:
                self._is_tracking_item_indices = True
                self._counters[change].is_tracking_item_indices = True


class SubscriberCallback(Protocol):
    """The function a subscriber calls back with the categories that changed and the indices they changed at.

    The indices name the environments the changes reached by 'envs_idx', None for all of them.
    """

    def __call__(self, changes: frozenset[StateChange], **indices: IndexType | None) -> None: ...


class Subscriber:
    """A callback that a trackable calls as a tagged method returns, for the changes of its state the method made.

    A consumer registers it through 'ChangeLog.subscribe'. It is reserved for a consumer that must react before the
    setter returns, such as the interactive viewer showing a setter at once. Any other consumer reads a tracker when it
    chooses (see 'Tracker'), since a callback runs inside every setter of its categories and costs time in each.

    Parameters
    ----------
    to : frozenset[StateChange]
        The categories the subscriber is called back for.
    callback : SubscriberCallback
        The function called back with the categories that changed and the indices they changed at.
    """

    def __init__(self, to: frozenset[StateChange], callback: SubscriberCallback):
        self.to = to
        self.callback = callback

    def notify(self, changes: Collection[int], **indices: IndexType | None) -> None:
        """Call back the subscriber once for changes at some indices, ignoring the changes outside its categories.

        Parameters
        ----------
        changes : Collection[int]
            The categories that changed.
        **indices : IndexType | None
            The indices the changes happened at (see 'SubscriberCallback').
        """
        changes = frozenset(change for change in self.to if change in changes)
        if changes:
            self.callback(changes, **indices)


class mutation_scope:
    """Notify the subscribers of some trackables once for the changes a block makes, as the outermost block ends.

    Every call of a tagged method is such a block (see 'mutates'). A subscriber of several of the trackables is called
    back once for all of them. A block that raises notifies the changes it made.

    Parameters
    ----------
    *trackables : TrackableMixin
        The trackables the block changes, such as solvers.
    envs_idx : IndexType | None, optional
        The environments the block changes, all of them if None. Defaults to None.
    """

    # A class, cheaper to enter than a generator, since every setter enters one
    __slots__ = ("_logs_items", "_envs_idx", "_previous_masks")

    def __init__(self, *trackables: "TrackableMixin", envs_idx: IndexType | None = None) -> None:
        # The items each change log is written at, which the tagged methods alone name (see 'ItemsMask')
        self._logs_items = [(trackable.changelog, None) for trackable in trackables]
        self._envs_idx = envs_idx

    def __enter__(self) -> None:
        # The innermost block supplies the mask, and the outermost one gathers the changes of all of them
        self._previous_masks = []
        for log, items in self._logs_items:
            self._previous_masks.append((log, log._write_mask))
            if log._write_mask is None:
                log._mutation_changes.clear()
            log._write_mask = ItemsMask(self._envs_idx, items)

    def __exit__(self, *exc_info: Any) -> None:
        subscribers_changes: dict[Subscriber, set[int]] = {}
        for log, previous_mask in self._previous_masks:
            log._write_mask = previous_mask
            if previous_mask is None:
                for subscriber in log._subscribers:
                    subscribers_changes.setdefault(subscriber, set()).update(log._mutation_changes)
        for subscriber, changes in subscribers_changes.items():
            subscriber.notify(changes, envs_idx=self._envs_idx)


class TrackableMixin:
    """A component whose state changes, which it records in its change log for its consumers.

    A trackable is identified by itself, whatever the equality of a class it is mixed in, so that it keys what its
    consumers follow (see 'Shape.invalidated_by').
    """

    changelog: ChangeLog | None = None
    """The changes of the state of the trackable, made as it builds."""

    __eq__ = object.__eq__
    __hash__ = object.__hash__


# ------------------------------------------------------------------------------------
# ------------------------------ launches and reads ----------------------------------
# ------------------------------------------------------------------------------------

# The change log and the entry of each tracked array, as long as its change log lives, a plain dictionary being the
# fastest lookup of the read hook. The module-level records reach the change logs weakly, since a change log reaches its
# trackable and what it holds through its subscribers.
_TRACKED_ARRAYS: dict[Any, tuple["weakref.ref[ChangeLog]", int]] = {}

# Each reader refreshes its array when possible and tells whether the read can proceed (see 'ChangeLog._reader').
# These tables use weak references to logs and store state refreshes by index so they keep no trackable alive.
_ARRAY_READERS: dict[Any, Callable[[IndexType | None], bool]] = {}

# Whether the reads of the tracked arrays are guarded, which 'no_read_guard' lifts within its block
_IS_READ_GUARDED: ContextVar[bool] = ContextVar("is_read_guarded", default=True)


@contextmanager
def no_read_guard() -> Iterator[None]:
    """Lift the read guard within the block, the tracked arrays being read as they stand (see 'qd_to_torch').

    A copy of the data itself, such as a checkpoint or the save of a backward pass, holds what the arrays hold, while a
    consumer of their values reads them current.
    """
    token = _IS_READ_GUARDED.set(False)
    try:
        yield
    finally:
        _IS_READ_GUARDED.reset(token)


def check_state_refreshes(items: Iterable[DataItem]) -> None:
    """Check the resolved state declarations once every component has registered its refreshes."""
    for item in items:
        if not isinstance(item, ArrayItem):
            assert item.kind != DataKind.WARM_START, f"'{item.name}' must be an array."
            continue
        is_invalidated_by_motion = not {StateChange.GEOMETRY, StateChange.DYNAMICS}.isdisjoint(
            item.invalidated_by or ()
        )
        if item.kind == DataKind.WARM_START:
            assert is_invalidated_by_motion, f"'{item.name}' must be invalidated by GEOMETRY or DYNAMICS."
            tracked = _tracked_entry(item.array)
            assert tracked is not None, f"'{item.name}' is untracked."
            log, entry = tracked
            assert log._entries_meta[entry].state_refresh_idx is not None, f"'{item.name}' has no registered refresh."
        elif item.kind == DataKind.STATE:
            assert not is_invalidated_by_motion, f"'{item.name}' cannot be invalidated by GEOMETRY or DYNAMICS."


def maybe_refresh(
    value: Any, row_mask: IndexType | None = None, col_mask: IndexType | None = None, transpose: bool = False
) -> bool:
    """Refresh a quadrants array where a refresh computes it, and tell whether it is fresh in the environments read.

    An untracked array counts as fresh, and so does every array within a 'no_read_guard' block.

    Parameters
    ----------
    value : qd.Tensor | qd.Field | qd.Ndarray
        The array.
    row_mask : IndexType | None, optional
        The rows the read selects, as 'qd_to_torch' takes them. Defaults to None.
    col_mask : IndexType | None, optional
        The columns the read selects, as 'qd_to_torch' takes them. Defaults to None.
    transpose : bool, optional
        Whether the read moves the last index of the array first, as 'qd_to_torch' does. Defaults to False.
    """
    if not _IS_READ_GUARDED.get():
        return True
    read = _ARRAY_READERS.get(value)
    if read is None:
        return True
    # The environments read are those the mask on the index of the array selecting them names, every one where no mask
    # does, a transposed read moving the last index of the array first (see '_maybe_transpose').
    envs_idx = None
    if row_mask is not None or col_mask is not None:
        log_ref, entry = _TRACKED_ARRAYS[value]
        log = log_ref()
        envs_axis = None if log is None else log._entries_meta[entry].envs_axis
        if envs_axis is not None:
            n_dims = len(value.shape)
            if n_dims < 2:
                envs_idx = row_mask if col_mask is None else col_mask
            else:
                if transpose:
                    envs_axis = 0 if envs_axis == n_dims - 1 else envs_axis + 1
                if envs_axis < 2:
                    envs_idx = (row_mask, col_mask)[envs_axis]
    return read(envs_idx)


def _weakly_bound(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return a bound method as a partial of its function on a weak proxy of its object, any other function as is.

    A change log holds the functions it registers, which keep no trackable alive this way.
    """
    if inspect.ismethod(function):
        return functools.partial(function.__func__, weakref.proxy(function.__self__))
    return function


def _bound_objects(function: Callable[..., Any]) -> tuple[Callable[..., Any], dict[str, Any]]:
    """Return the function a wrapper or a partial stands for, with the objects bound to its names.

    They are those a partial binds to its leading parameters and those it captures, through which the arrays its kernels
    access resolve (see 'get_accessed_paths').
    """
    fn, args = inspect.unwrap(function), ()
    if isinstance(fn, functools.partial):
        fn, args = fn.func, fn.args
    objects = dict(zip(fn.__code__.co_varnames, args))
    objects.update(zip(fn.__code__.co_freevars, [cell.cell_contents for cell in fn.__closure__ or ()]))
    return fn, objects


def _untrack_arrays(arrays: list[Any]) -> None:
    for array in arrays:
        _TRACKED_ARRAYS.pop(array, None)
        _ARRAY_READERS.pop(array, None)


class _RecordedStateRefreshes(NamedTuple):
    """The refreshes of the state a recorded block ran, with the environments of each, saved or replayed."""

    args_by_refresh: dict[Callable[..., None], tuple]
    run_replayed: Callable[[Callable[..., None], tuple], None] | None


# The refreshes of the state the block being saved or replayed runs (see 'recorded_state_refreshes')
_RECORDED_STATE_REFRESHES: ContextVar[_RecordedStateRefreshes | None] = ContextVar(
    "recorded_state_refreshes", default=None
)


@contextmanager
def recorded_state_refreshes(
    args_by_refresh: dict, run_replayed: Callable[[Callable[..., None], tuple], None] | None = None
) -> Iterator[None]:
    """Save in a dict the refreshes of the state a block runs with their arguments, or run them again as it is replayed.

    The replay of a block, as the backward pass of a differentiable rollout runs it, restores the state from a copy,
    from which the change log cannot tell what was stale as the block first ran (see 'ChangeLog.register_refresh').
    'run_replayed', given for a replay, runs a refresh of the state on its saved arguments the first time the replay
    asks for it, taking it out of the dict.
    """
    token = _RECORDED_STATE_REFRESHES.set(_RecordedStateRefreshes(args_by_refresh, run_replayed))
    try:
        yield
    finally:
        _RECORDED_STATE_REFRESHES.reset(token)


# The depth of the refreshes running, whose writes maintain the existing state (see 'ChangeLog._record_write').
_refresh_depth = 0


@contextmanager
def _refreshing_state() -> Iterator[None]:
    """Track maintenance writes while a refresh of the state reads the stored state."""
    global _refresh_depth
    _refresh_depth += 1
    try:
        with no_read_guard():
            yield
    finally:
        _refresh_depth -= 1


# The depth of the guarded methods running, whose launches are skipped once they read an array neither fresh nor
# refreshable (see 'guard_reads')
_guard_depth = 0

# The depth of the empty-selection calls running, whose explicit 'ChangeLog.add' writes are skipped (see 'mutates').
_noop_depth = 0

# The kinds the blocks running give to some computed arrays, innermost last, each with the entries it names by change
# log, None naming every computed array (see 'scoped_kind').
_KIND_SCOPES: list[tuple[DataKind, frozenset[tuple["ChangeLog", int]] | None]] = []


def _effective_kind(log: "ChangeLog", entry: int) -> DataKind:
    """Return the kind of a computed array, as the innermost block naming it gives it, else as declared."""
    for kind, entries in reversed(_KIND_SCOPES):
        if entries is None or (log, entry) in entries:
            return kind
    return log._entries_meta[entry].kind


def _resolve_paths(
    paths: Iterable[tuple[str, ...]],
    objects: dict[str, Any],
    used_argument_paths: set[tuple[str, ...]] | None = None,
) -> KeysView[tuple[ChangeLog, int]]:
    """Return the tracked arrays some paths reach from the objects their first names stand for.

    A path ending on a struct reaches every array of it, and the names past an array are those of its elements. When
    'used_argument_paths' is given from a compiled kernel, dataclass fields absent from it are omitted so dead static
    branches do not register spurious reads or writes.
    """
    arrays = {}
    for path in paths:
        value = objects.get(path[0])
        is_dataclass_root = dataclasses.is_dataclass(value) and not isinstance(value, type)
        cur_path = [path[0]]
        for name in path[1:]:
            if _tracked_entry(value) is not None:
                break
            if dataclasses.is_dataclass(value):
                value = getattr(value, name, None)
            else:
                # An attribute of a plain object, such as a struct a solver holds, its properties left unevaluated
                value = getattr(value, "__dict__", {}).get(name)
            if value is None:
                break
            cur_path.append(name)
        # The arrays of a struct, walked through its members
        pending = [(value, tuple(cur_path))]
        while pending:
            value, value_path = pending.pop()
            entry = _tracked_entry(value)
            if entry is not None:
                # FIXME: quadrants#1001 - Use a public kernel read/write API when available instead of filtering
                # source-derived accesses through private compiled member paths.
                if used_argument_paths is None or not is_dataclass_root or value_path in used_argument_paths:
                    arrays[entry] = None
            elif dataclasses.is_dataclass(value) and not isinstance(value, type):
                pending += [
                    (getattr(value, field.name), (*value_path, field.name)) for field in dataclasses.fields(value)
                ]
    return arrays.keys()


def _tracked_entry(value: Any) -> tuple[ChangeLog, int] | None:
    """Return the change log and the entry of a tracked array, None for any other value."""
    try:
        tracked = _TRACKED_ARRAYS.get(value)
    except TypeError:
        # An unhashable value, such as a list, is no array
        return None
    if tracked is None:
        return None
    log = tracked[0]()
    return None if log is None else (log, tracked[1])


@dataclasses.dataclass(slots=True, eq=False)
class _LogWrite:
    """Resolve the effects of writing a group of arrays once per change log."""

    log: "weakref.ref[ChangeLog]"
    entries: tuple[int, ...]
    entries_computed: tuple[int, ...]
    entries_dependent: tuple[int, ...]
    changes: tuple[int, ...]
    entries_sources: tuple[int, ...]
    is_model: bool
    # New productions can add source sets after registration. Resolve them again only when the count changes.
    n_source_sets: int = -1
    source_sets: tuple[_SourceSet, ...] = ()


class _LaunchEffect(NamedTuple):
    """What a launch of a kernel on given structs reads and writes among the tracked arrays."""

    writes: tuple[_LogWrite, ...]
    # The derived and scratch arrays the launch reads without writing them, and those a refresh computes with it
    reads_computed: tuple[tuple["weakref.ref[ChangeLog]", int], ...]
    reads_refreshed: tuple[tuple["weakref.ref[ChangeLog]", int], ...]
    # The indices into each change log's state-refresh table for the state arrays the launch reads or writes, run first
    # (see 'register_refresh' and '_ARRAY_READERS')
    state_refreshes: tuple[tuple["weakref.ref[ChangeLog]", int], ...]
    # The arrays of the state and of the model the launch reads, by change log
    sources: dict["weakref.ref[ChangeLog]", tuple[int, ...]]
    has_computed_writes: bool
    # Position of the argument holding the environment indices or mask.
    i_envs: int | None


class _LaunchTracker:
    """The hook Quadrants calls before every launch of a forward kernel, recording what the launch reads and writes.

    It refreshes the derived arrays the launch reads, records the arrays it writes, and makes the derived ones fresh
    (see 'ChangeLog'). What a launch accesses depends on the kernel and on the structs it takes, so it is
    computed once per kernel and structs, the structs being compared by identity at each launch.
    """

    # The autograd tape of Quadrants also stands for a gradient checker, which this tracker is not
    grad_checker = None
    validation = False

    def __init__(self) -> None:
        # The positions of the struct/array arguments and non-struct template arguments of each kernel, and the effect of
        # each specialization it took; structs are held weakly, with the first weakref dropping its entry on collection.
        self._kernels_effects: dict[Any, tuple[tuple[int, ...], tuple[int, ...], list[list[Any]]]] = {}
        # Whether the launches go untracked, those another tape forwards included, and whether they still refresh the
        # derived arrays they read first (see 'untracked_launches').
        self.is_suspended = False
        self.is_refreshing = False

    def clear(self) -> None:
        """A new array or refresh can change what both a launch and a tagged method must refresh or write."""
        self._kernels_effects.clear()
        for owners_writes in _METHODS_WRITES:
            owners_writes.clear()

    def insert(self, kernel: Any, args: tuple) -> None:
        """Track the launch of a kernel with some arguments, before it runs (the hook of the autograd tape)."""
        if self.is_suspended and not self.is_refreshing:
            return
        kernel_effects = self._kernels_effects.get(kernel)
        if kernel_effects is None:
            # The structs, arrays, and compile-time template arguments that distinguish specializations of this kernel
            positions = tuple(
                i
                for i, arg in enumerate(args)
                if dataclasses.is_dataclass(arg) or isinstance(arg, (qd.Field, qd.Ndarray))
            )
            template_positions = tuple(
                i
                for i, arg_meta in enumerate(kernel._declared_arg_metas)
                if i not in positions and isinstance(arg_meta.annotation, qd.types.annotations.Template)
            )
            kernel_effects = self._kernels_effects[kernel] = (positions, template_positions, [])
        positions, template_positions, structs_effects = kernel_effects
        if not positions:
            return
        for structs_refs, template_vals, structs_effect in structs_effects:
            for i, struct_ref in zip(positions, structs_refs):
                if args[i] is not struct_ref():
                    break
            else:
                for i, val in zip(template_positions, template_vals):
                    arg = args[i]
                    if isinstance(val, weakref.ref):
                        if arg is not val():
                            break
                    elif arg is not val and (type(arg) is not type(val) or arg != val):
                        break
                else:
                    effect = structs_effect
                    break
        else:
            effect = _compute_launch_effect(kernel, args, positions)
            template_vals = tuple(_template_entry(args[i]) for i in template_positions)
            structs_entry = [(), template_vals, effect]
            structs_entry[0] = tuple(
                weakref.ref(args[i], functools.partial(_drop_structs_entry, structs_effects, structs_entry))
                if j == 0
                else weakref.ref(args[i])
                for j, i in enumerate(positions)
            )
            structs_effects.append(structs_entry)
        if effect is None:
            return

        # A launch within a block lifting the read guard reads the arrays as they stand (see 'no_read_guard')
        is_read_guarded = _IS_READ_GUARDED.get()
        # A stale array of the state is refreshed before a launch reads it, as a derived array (see 'register_refresh').
        # An untracked block leaves it to its reader (see 'refresh_states'), save for the launches of a refresh, which
        # read their inputs at their valid value.
        if is_read_guarded and (not self.is_suspended or _refresh_depth > 0):
            for log_ref, state_refresh_idx in effect.state_refreshes:
                log = log_ref()
                if log is not None:
                    log._refresh_state(log._state_refreshes[state_refresh_idx])
        if is_read_guarded:
            for log_ref, entry in effect.reads_refreshed:
                log = log_ref()
                if log is not None and _effective_kind(log, entry) == DataKind.DERIVED:
                    production = log._production_of(entry)
                    if production is None or production.is_stale():
                        log._refresh(log._entries_meta[entry].derived_refresh)
        envs_idx = None if effect.i_envs is None else args[effect.i_envs]
        # A guarded method returns None in place of a launch reading what no refresh can compute in the environments it
        # runs over (see 'guard_reads')
        if _guard_depth > 0 and _refresh_depth == 0 and is_read_guarded:
            for log_ref, entry in effect.reads_computed:
                log = log_ref()
                if log is not None and not _ARRAY_READERS[log._entries_meta[entry].arrays[0]](envs_idx):
                    raise _UnreadableArray
        # The launches of a refresh are tracked whatever the block running it
        if self.is_suspended and _refresh_depth == 0:
            return
        for write in effect.writes:
            log = write.log()
            if log is not None:
                # A refresh the call triggers writes no array the call itself does
                log._n_recorded_launches += _refresh_depth == 0
                log._record_write(write, envs_idx)
        if effect.has_computed_writes:
            # The sources of the computed arrays read are sources of the arrays computed from them. An array read while
            # it is not fresh leaves them fresh all the same, since the analysis may report reads a static branch never
            # makes (see 'get_accessed_paths'), of arrays only a commit delivers in practice.
            sources = {log: entries for log_ref, entries in effect.sources.items() if (log := log_ref()) is not None}
            for log_ref, entry in effect.reads_computed:
                log = log_ref()
                production = None if log is None else log._production_of(entry)
                if production is not None:
                    production.merge_sources_into(sources)
            # The arrays the launch computes in every change log it writes come from one production
            logs_entries_produced = {}
            for write in effect.writes:
                log, entries_computed = write.log(), write.entries_computed
                if entries_computed and log is not None:
                    # A launch leaves no result in a scratch array in the environments it runs over, whereas a refresh
                    # computes one (see 'scoped_kind').
                    entries_scratch = ()
                    if _refresh_depth == 0:
                        entries_scratch = tuple(
                            entry for entry in entries_computed if _effective_kind(log, entry) == DataKind.SCRATCH
                        )
                    log._invalidate_entries(entries_scratch, envs_idx)
                    entries_produced = tuple(entry for entry in entries_computed if entry not in entries_scratch)
                    if entries_produced:
                        logs_entries_produced[log] = entries_produced
            if logs_entries_produced:
                log_owner = next(iter(logs_entries_produced))
                log_owner._produce(logs_entries_produced, sources, envs_idx)


def _template_entry(arg: Any) -> Any:
    """Store a template argument weakly when weakref-able so cached launch effects never retain solver objects."""
    if isinstance(arg, (bool, int, float, str, bytes, type(None))):
        return arg
    try:
        return weakref.ref(arg)
    except TypeError:
        return arg


def _drop_structs_entry(structs_effects: list, structs_entry: list, _: weakref.ref) -> None:
    for i, entry in enumerate(structs_effects):
        if entry is structs_entry:
            del structs_effects[i]
            break


def _get_write_effects(
    written: Iterable[tuple[ChangeLog, int]], used: Iterable[tuple[ChangeLog, int]], *, inferred: bool = False
) -> tuple[tuple[_LogWrite, ...], tuple[tuple["weakref.ref[ChangeLog]", int], ...]]:
    """Group writes by log and run each required state refresh once, even when it updates several arrays."""
    entries_by_log: dict[ChangeLog, list[int]] = {}
    for log, entry in written:
        entries_by_log.setdefault(log, []).append(entry)
    writes = tuple(log._log_write(tuple(entries), inferred=inferred) for log, entries in entries_by_log.items())
    state_refreshes = dict.fromkeys(
        (weakref.ref(log), idx)
        for log, entry in used
        if (idx := log._entries_meta[entry].state_refresh_idx) is not None
    )
    return writes, tuple(state_refreshes)


def _compute_launch_effect(kernel: Any, args: tuple, positions: tuple[int, ...]) -> _LaunchEffect | None:
    """Return what a launch of a kernel reads and writes among the tracked arrays, None if it reaches none of them."""
    names = [arg_meta.name for arg_meta in kernel._declared_arg_metas]
    # A kernel of Quadrants itself moves data, such as the copy of an array to the host, which reads it as it stands
    is_moving_data = kernel.func.__module__.startswith("quadrants.")
    owner = args[0] if kernel.is_classkernel else None
    access = get_accessed_paths(kernel.func, owner)
    paths_objects = {names[i]: args[i] for i in positions}
    if owner is not None:
        paths_objects[names[0]] = owner
    # Filter dataclass fields against the compiled kernel's used parameter set so dead qd.static(False) branches do not
    # register spurious reads, writes, or refreshes of the state.
    used_argument_paths = None
    if not is_moving_data and any([dataclasses.is_dataclass(args[i]) for i in positions]):
        key = kernel.ensure_compiled(*args)
        used_argument_paths = kernel._used_py_dataclass_parameters_by_key_enforcing.get(key)
    used = _resolve_paths(access.paths_used, paths_objects, used_argument_paths)
    if not used:
        return None
    written = _resolve_paths(access.paths_written, paths_objects, used_argument_paths)
    # A partial write still reads the untouched environments. A host transfer takes the data as it stands.
    writes, state_refreshes = _get_write_effects(written, () if is_moving_data else used)
    reads_computed = tuple(
        (log, entry)
        for log, entry in used
        if (log, entry) not in written and log._entries_meta[entry].kind in _COMPUTED_KINDS and not is_moving_data
    )
    reads_refreshed = tuple(
        (weakref.ref(log), entry)
        for log, entry in reads_computed
        if log._entries_meta[entry].derived_refresh is not None
    )
    reads_computed = tuple((weakref.ref(log), entry) for log, entry in reads_computed)
    sources = {}
    for log, entry in used:
        if log._entries_meta[entry].is_source:
            sources.setdefault(log, []).append(entry)
    sources = {weakref.ref(log): tuple(sorted(entries)) for log, entries in sources.items()}
    has_computed_writes = any(write.entries_computed for write in writes)
    i_envs = next((i for i, name in enumerate(names) if name in ("envs_idx", "envs_mask")), None)
    return _LaunchEffect(writes, reads_computed, reads_refreshed, state_refreshes, sources, has_computed_writes, i_envs)


# The tracker of every launch, installed once the first change log tracks arrays
_LAUNCH_TRACKER = _LaunchTracker()
register_fast_launch_tracker(_LAUNCH_TRACKER)


def _install_launch_tracker() -> None:
    runtime = impl.get_runtime()
    # FIXME: quadrants#1000 - the launch hook of Quadrants is reachable only through this private runtime slot, which a
    # Quadrants autograd tape entered after the build empties, leaving every launch untracked.
    if runtime.target_tape is None:
        runtime.target_tape = _LAUNCH_TRACKER


class untracked_launches:
    """Run a block or a method without recording what its launches write, for a caller recording it at once.

    A commit records the block as one write, whose results are fresh once it is over, while its launches compute the
    derived arrays the next ones read, which a launch tracked alone would refresh first, the analysis reporting more
    reads than the kernels make (see 'get_accessed_paths'). The hook of another tape, such as the recorder of a
    differentiable rollout, stays in place, its launches forwarded to the tracker going untracked all the same. Used as
    the decorator of a method, it runs every call of the method this way.

    Parameters
    ----------
    refresh : bool, optional
        Whether a launch still refreshes the derived arrays it reads first, as a coupler reading the poses of the links
        written since the last commit, the launches of the refresh being tracked. Defaults to False.
    """

    # A class, cheaper to enter than a generator, the block running on the hot path
    __slots__ = ("_refresh", "_runtime", "_is_installed", "_is_suspended", "_is_refreshing")

    def __init__(self, *, refresh: bool = False) -> None:
        self._refresh = refresh

    def __enter__(self) -> None:
        self._runtime = runtime = impl.get_runtime()
        self._is_installed = runtime.target_tape is _LAUNCH_TRACKER
        self._is_suspended, self._is_refreshing = _LAUNCH_TRACKER.is_suspended, _LAUNCH_TRACKER.is_refreshing
        if self._is_installed and not self._refresh:
            runtime.target_tape = None
        _LAUNCH_TRACKER.is_suspended, _LAUNCH_TRACKER.is_refreshing = True, self._refresh

    def __exit__(self, *exc_info: Any) -> None:
        _LAUNCH_TRACKER.is_suspended, _LAUNCH_TRACKER.is_refreshing = self._is_suspended, self._is_refreshing
        if self._is_installed:
            self._runtime.target_tape = _LAUNCH_TRACKER

    def __call__(self, method: Callable[..., Any]) -> Callable[..., Any]:
        # Each call enters a context of its own, which holds what it restores as it exits
        refresh = self._refresh

        @functools.wraps(method)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with untracked_launches(refresh=refresh):
                return method(*args, **kwargs)

        return wrapper


# ------------------------------------------------------------------------------------
# ------------------------------------ the tags --------------------------------------
# ------------------------------------------------------------------------------------


class _MethodWrites(NamedTuple):
    """What a call of a tagged method on one object writes, resolved once per object (see 'mutates')."""

    writes: tuple[_LogWrite, ...]
    """The arrays the kernels the method names may write, by change log."""
    is_model: bool
    """Whether one of them is an array of the model."""
    state_refreshes: tuple[tuple["weakref.ref[ChangeLog]", int], ...]
    """The indices into each change log's state-refresh table (see 'register_refresh' and '_ARRAY_READERS')."""
    logs_items_params: tuple[tuple["weakref.ref[ChangeLog]", tuple[tuple[str, int], ...]], ...]
    """The arguments naming items a write reaches, with their positional index (-1 if keyword-only), by change log."""
    selection_params: tuple[tuple[str, int], ...]
    """The environment and item selection arguments whose emptiness makes a call a no-op."""


# What each tagged method writes, by object, cleared by a registration of arrays (see 'ChangeLog.register_arrays').
_METHODS_WRITES: list["weakref.WeakKeyDictionary[Any, _MethodWrites]"] = []


def _method_writes(
    method: Callable[..., Any],
    owner: Any,
    owner_log: ChangeLog,
    self_name: str,
    i_arg_by_name: dict[str, int],
    param_names: set[str],
) -> _MethodWrites:
    """Return what a call of a tagged method on an object writes."""
    written = _resolve_paths(get_accessed_paths(method, owner).paths_written, {self_name: owner})
    writes, state_refreshes = _get_write_effects(written, written, inferred=True)
    is_model = any(write.is_model for write in writes)
    logs_items_params = []
    # Only treat an empty 'envs_idx' as a no-op when every written array is per-environment. Shared model setters
    # (e.g. non-batched DOF info) ignore 'envs_idx' and still write the shared array.
    is_env_scoped = bool(written) and all(log._entries_meta[entry].envs_axis is not None for log, entry in written)
    selection_params = (
        [("envs_idx", i_arg_by_name.get("envs_idx", -1))] if is_env_scoped and "envs_idx" in param_names else []
    )
    for log in dict.fromkeys((owner_log, *(log for log, _ in written))):
        items_params = tuple((name, i_arg_by_name.get(name, -1)) for name in log._items_args if name in param_names)
        logs_items_params.append((weakref.ref(log), items_params))
        selection_params.extend(items_params)
    return _MethodWrites(
        writes, is_model, state_refreshes, tuple(logs_items_params), tuple(dict.fromkeys(selection_params))
    )


class scoped_kind:
    """Give some computed arrays another kind, SCRATCH or DERIVED, for the duration of a block.

    What a launch writes in a derived array is fresh by contract, and a read refreshes a derived array that is not,
    while what a launch writes in a scratch array leaves it to refresh and a read takes it as it stands. A block reusing
    a derived array for something else, such as contacts cleared, makes it scratch, and a getter reading a scratch
    array a refresh computes makes it derived, such as the mass matrix a solver uses as its working buffer. What a
    refresh writes is fresh whatever the kind of the array, and a commit leaves no scratch array fresh. Blocks
    nest and compose, the innermost one naming an array deciding its kind. As a context manager it takes the arrays, or
    structs standing for every array of them, and as a decorator of a method, the functions returning them from the
    object the method belongs to, the whole method running in the block.

    Parameters
    ----------
    kind : DataKind
        The kind the arrays take, SCRATCH or DERIVED.
    *arrays : qd.Tensor | Data | Callable[[Any], qd.Tensor | Data]
        The arrays or structs, or as a decorator the functions returning them from the object of the method, every
        derived and scratch array if none.
    """

    def __init__(self, kind: DataKind, *arrays: Any) -> None:
        assert kind in _COMPUTED_KINDS
        self._kind = kind
        self._arrays = arrays

    def __enter__(self) -> "scoped_kind":
        entries = None
        if self._arrays:
            entries = frozenset(
                (log, entry)
                for array in self._arrays
                for log, entry in _resolve_paths([("array",)], {"array": array})
                if log._entries_meta[entry].kind in _COMPUTED_KINDS
            )
        _KIND_SCOPES.append((self._kind, entries))
        return self

    def __exit__(self, *exc_info: Any) -> None:
        _KIND_SCOPES.pop()

    def __call__(self, method: Callable[..., Any]) -> Callable[..., Any]:
        kind, arrays_of = self._kind, self._arrays

        @functools.wraps(method)
        def wrapper(owner: Any, *args: Any, **kwargs: Any) -> Any:
            with scoped_kind(kind, *[array_of(owner) for array_of in arrays_of]):
                return method(owner, *args, **kwargs)

        return wrapper


def has_tracked_tensor(values: Iterable[Any]) -> bool:
    """Return whether any element, nested lists and tuples included, is a tensor tracking gradients."""
    items = list(values)
    seen_ids: set[int] = set()
    while items:
        item = items.pop()
        if isinstance(item, torch.Tensor) and item.requires_grad:
            return True
        if isinstance(item, (list, tuple)) and id(item) not in seen_ids:
            seen_ids.add(id(item))
            items.extend(item)
    return False


def mutates(method: Callable[..., Any] | None = None, *, differentiable: bool = True) -> Callable[..., Any]:
    """Tag a method of a solver or of one of its entities writing its state.

    A method writing the state records the arrays every kernel it names may write, whether it launched them or wrote
    their arrays through zero-copy views instead, so that a zero-copy write lives in a tagged method next to the kernel
    it stands for. The argument 'envs_idx' of the method names the environments written, all of them if it has none.

    The outermost tagged call notifies the eager subscribers once (see 'Subscriber'), so a method calling several tagged
    ones is tagged as well.

    Parameters
    ----------
    method : Callable[..., Any] | None, optional
        The method, for the bare decorator '@mutates', which takes the default options. None returns the decorator
        taking the options given, '@mutates(differentiable=False)'. Defaults to None.
    differentiable : bool, optional
        Whether the inputs of the method carry a gradient. Defaults to True.
    """

    def decorator(method: Callable[..., Any]) -> Callable[..., Any]:
        params = list(inspect.signature(method).parameters.values())
        self_name = params[0].name
        i_arg_by_name = {
            param.name: i_arg
            for i_arg, param in enumerate(params[1:])
            if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        }
        param_names = {param.name for param in params[1:]}
        i_envs = i_arg_by_name.get("envs_idx", -1)
        owners_writes: weakref.WeakKeyDictionary[Any, _MethodWrites] = weakref.WeakKeyDictionary()
        _METHODS_WRITES.append(owners_writes)

        def run_recording(self: Any, *args: Any, **kwargs: Any) -> Any:
            method_writes = owners_writes[self]
            # A call writing through views launches no kernel, whose writes its kernels stand for, so the arrays it may
            # write that a refresh of the state puts back are put back first, as before a launch writing them (see
            # '_LaunchTracker')
            if _IS_READ_GUARDED.get():
                for log_ref, state_refresh_idx in method_writes.state_refreshes:
                    log = log_ref()
                    if log is not None:
                        log._refresh_state(log._state_refreshes[state_refresh_idx])
            # The arrays the launches of the call write are recorded as they launch, so that the derived arrays a later
            # launch of the call computes stay fresh. A call launching no kernel writing a change log took the path
            # writing its arrays through zero-copy views, whose writes the kernels it names stand for as it returns.
            writes = [
                (log, write, log._n_recorded_launches)
                for write in method_writes.writes
                if (log := write.log()) is not None
            ]
            n_args = len(args)
            envs_idx = args[i_envs] if 0 <= i_envs < n_args else kwargs.get("envs_idx")
            scope = mutation_scope(envs_idx=envs_idx)
            for log_ref, items_params in method_writes.logs_items_params:
                log = log_ref()
                if log is None:
                    continue
                items = None
                if log._is_tracking_item_indices and items_params:
                    indices = []
                    for name, i_arg in items_params:
                        item_value = args[i_arg] if 0 <= i_arg < n_args else kwargs.get(name)
                        if item_value is not None:
                            indices.append((name, item_value))
                    items = tuple(indices) or None
                scope._logs_items.append((log, items))
            with scope:
                result = method(self, *args, **kwargs)
                for log, write, n_records in writes:
                    if log._n_recorded_launches == n_records:
                        log._record_write(write, envs_idx)
            return result

        @functools.wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            solver = self._solver if isinstance(self, Entity) else self
            # The table holds the objects weakly, and the solver stays out of their records, so that a destroyed scene
            # can be released.
            method_writes = owners_writes.get(self)
            if method_writes is None:
                method_writes = owners_writes[self] = _method_writes(
                    method, self, solver.changelog, self_name, i_arg_by_name, param_names
                )
            # A call selecting no environment or item modifies no state: run its validation and kernel compilation
            # untracked so the change log, eager subscribers and rollout graph stay untouched.
            n_args = len(args)
            for name, i_arg in method_writes.selection_params:
                selection = args[i_arg] if 0 <= i_arg < n_args else kwargs.get(name)
                if selection is not None and not isinstance(selection, int):
                    is_empty = (
                        (isinstance(selection, (tuple, list, range)) and not selection)
                        or (isinstance(selection, (np.ndarray, torch.Tensor)) and 0 in selection.shape)
                        or (
                            isinstance(selection, slice)
                            and selection.stop is not None
                            and (
                                (selection.start is None and selection.stop == 0 and (selection.step or 1) > 0)
                                or (
                                    selection.start is not None
                                    and (selection.start >= 0) == (selection.stop >= 0)
                                    and (
                                        selection.start <= selection.stop
                                        if (selection.step or 1) < 0
                                        else selection.start >= selection.stop
                                    )
                                )
                            )
                        )
                    )
                    if is_empty:
                        global _noop_depth
                        _noop_depth += 1
                        try:
                            with untracked_launches():
                                return method(self, *args, **kwargs)
                        finally:
                            _noop_depth -= 1
            if method_writes.is_model:
                if solver.is_recording:
                    if has_tracked_tensor((*args, *kwargs.values())):
                        gs.raise_exception("Gradients with respect to model parameters are not supported.")
                    # The change log invalidates the rollout on a model write. Do not record internal refreshes
                    # as nodes the same call invalidates.
                    with torch.no_grad():
                        return run_recording(self, *args, **kwargs)
                return run_recording(self, *args, **kwargs)
            # A call writing no tracked array has nothing to record, nor to notify where no subscriber listens
            run = run_recording if method_writes.writes or solver.changelog._subscribers else method
            # A differentiable rollout records every call writing the state as one operation of its graph, so a
            # differentiable scene takes no shortcut around it. Its inputs are the tensors tracking gradients it takes.
            if solver.is_recording:
                return solver._rollout_graph.run_call(self, run, args, kwargs, differentiable=differentiable)
            result = run(self, *args, **kwargs)
            # A call left unrecorded overwrites the output of the last recorded operation
            if solver.requires_grad:
                solver._rollout_graph.mark_state_changed()
            return result

        return wrapper

    return decorator if method is None else decorator(method)


class _UnreadableArray(Exception):
    """Raised before a launch within a guarded method that reads an array neither fresh nor refreshable."""


def guard_reads(method: Callable[..., Any]) -> Callable[..., Any]:
    """Tag a method returning None once a kernel it launches reads an array neither fresh nor refreshable.

    The launch is skipped, as a copy to the host of such an array returns None (see 'qd_to_torch'), so that a getter
    computing its output with a kernel, such as the accelerations of the links in their own frame, returns None until
    the next step computes what it reads. A kernel taking the environments it runs over ('envs_idx') reads the arrays in
    those environments alone. The launches of a refresh are never skipped, nor those within a block lifting the read
    guard (see 'no_read_guard').
    """

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        global _guard_depth
        _guard_depth += 1
        try:
            return method(*args, **kwargs)
        except _UnreadableArray:
            return None
        finally:
            _guard_depth -= 1

    return wrapper
