"""
Changes of the state of a trackable, recorded per array and per category, the freshness of the arrays derived from it,
and the tags of the methods writing it (see 'mutates').

Every write of a tracked array is recorded where it happens: a kernel launch through the arrays its source may write
(see 'get_accessed_paths'), a tagged method through the kernels it names, a commit at once for every array of a change
log (see 'ChangeLog.commit').

An array a launch writes is fresh by contract, computed from the arrays the launch read, until one of them is written
again (see 'ChangeLog.is_fresh'). An array that a refresh of its trackable computes is refreshable: a read refreshes it
first, whether it is a launch or a copy to the host. A copy to the host of an array that is neither fresh nor
refreshable returns None in its place, and so does a read of a cache of values computed from one (see 'TrackedCache').

An array of the state may go stale too, which a refresh brings back to a valid value from the current data alone: a warm
start once a change of what it was computed from reaches it, an input once marked stale, the state of some items once a
write reaches them. A launch reading or writing it refreshes it first, as it refreshes a derived array (see
'ChangeLog.register_refresh').

The consumers follow the changes through trackers, which report what was modified since they last pulled it (see
'ChangeLog.track').

The module stands outside of the solvers, so that the entities tag their own methods.
"""

import copy
import dataclasses
import functools
import inspect
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, NamedTuple, Protocol

import torch

import quadrants as qd
from quadrants.lang import impl

import genesis as gs
from genesis.engine.entities.base_entity import Entity
from genesis.typing import IndexType
from genesis.utils.data import ArrayItem, DataItem, DataKind
from genesis.utils.kernel_access import get_accessed_paths
from genesis.utils.misc import indices_to_mask


class StateChange(gs.IntEnum):
    """Category of a change of the state of a trackable.

    It names what kind of state changed, never an index space (links, dofs, particles, ...), which differs from one
    trackable to the next. GEOMETRY is what places or deforms the world surface as it stands: the kinematic
    configuration (qpos, vertices), and the model parameters placing or shaping the surface (the pose of a link in its
    parent, the anchor of a joint, the pose of a geom on its link and its size). DYNAMICS is the velocity state. MODEL
    is what changes the future trajectory alone, leaving the world as it stands: the other model parameters (mass,
    inertia, friction, gains, limits, gravity) and the constraints attached to the state (particle and vertex
    constraints). VISUAL is the appearance alone, which the physics never reads, such as the visual vertices of a visual
    geom or the image each environment shows of a dynamic texture, which a scoped render context records. INPUT is a
    command from outside the physics, such as the external wrench applied to the links, which changes the trajectory to
    come alone: it leaves the quantities derived from the state fresh, such as the accelerations, and counts as no
    modification of the state (see 'is_modified').
    """

    GEOMETRY = 0
    DYNAMICS = 1
    MODEL = 2
    VISUAL = 3
    INPUT = 4


# Categories are handled as plain integers below the public interface so a change log indexes its versions by category,
# and each integer gives back its category for consumers. The entry after them is recorded by every state write,
# whatever its category, and tracked arrays follow, one entry each.
_ALL_CHANGES = tuple(range(len(StateChange)))
_STATE_CHANGES = tuple(StateChange)
# Categories modifying the state, a command leaving what was derived from it as it is
_MODIFIED_CHANGES = tuple(change for change in _ALL_CHANGES if change != StateChange.INPUT)
_ANY_STATE = len(StateChange)
_N_FIXED_ENTRIES = _ANY_STATE + 1
# Categories a commit changes in every environment, every array of the state being written (see 'ChangeLog.commit')
_COMMIT_CHANGES = frozenset((StateChange.GEOMETRY, StateChange.DYNAMICS, _ANY_STATE))

# Selections of environments a category keeps before counting as changed in every environment (see '_Counters')
_MAX_SELECTIONS = 32

# Kinds of arrays a change log tracks: state, model and what is computed from them (see 'scoped_kind')
_COMPUTED_KINDS = (DataKind.DERIVED, DataKind.SCRATCH)
_TRACKED_KINDS = (DataKind.INFO, DataKind.STATE, *_COMPUTED_KINDS)

# Key of the production of derived arrays an addition writes (see 'ChangeLog.add'), one per change log
_ADD_PRODUCTION_KEY = object()


# ------------------------------------------------------------------------------------
# ---------------------------------- public types ------------------------------------
# ------------------------------------------------------------------------------------


class Selection(NamedTuple):
    """What a change reached: its environments, and the items its tagged call names (see 'ChangeLog')."""

    envs_idx: IndexType | None
    """The environments, None for every one of them."""
    items: tuple[tuple[str, IndexType], ...] | None
    """The indices of the items, each with the name of the argument holding them, None for every item."""


class ChangeRecord:
    """The categories of the changes a tracker pulled, and the environments and items they reached.

    The environments are resolved on the device as they are first read, so that a consumer reading the categories alone
    does no work on the device.
    """

    __slots__ = ("changes", "_n_envs", "_selections", "_true", "_envs", "_is_envs_resolved")

    def __init__(
        self,
        changes: frozenset[StateChange],
        n_envs: int,
        selections: list[Selection | IndexType] | None,
        true: torch.Tensor,
    ) -> None:
        self.changes = changes
        self._n_envs, self._selections, self._true = n_envs, selections, true
        self._envs: torch.Tensor | None = None
        self._is_envs_resolved = selections is None

    @property
    def envs(self) -> torch.Tensor | None:
        """Whether the changes reached each environment, on the device, None for every environment.

        A scene without parallel environments counts as a single one.
        """
        if not self._is_envs_resolved:
            self._envs = _selections_mask(self._n_envs, self._selections, self._true)
            self._is_envs_resolved = True
        return self._envs

    @property
    def selections(self) -> tuple[Selection, ...] | None:
        """The environments and the items each change reached, as given, None for every one of them.

        The items are the indices the tagged call held in the arguments naming them (see 'ChangeLog'), recorded once a
        tracker reporting them exists (see 'Tracker'). A change naming none of them reached every item.
        """
        if self._selections is None:
            return None
        return tuple(
            selection if isinstance(selection, Selection) else Selection(selection, None)
            for selection in self._selections
        )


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
    report_items : bool, optional
        Whether the records tell the items the changes reached (see 'ChangeRecord.selections'), which costs every tagged
        call naming items a record of them from then on. Defaults to False.
    """

    def __init__(
        self, log: "ChangeLog", *items: StateChange | Any, follow_commits: bool = True, report_items: bool = False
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
        _follow(log, tracked_items)
        if report_items:
            log._is_items_recorded = True
            for change in tracked_items:
                log._counters[change].is_items_reported = True
        # Each tracked category or array entry and whether a commit changes it (see 'ChangeLog.commit')
        self._items = tuple((change, follow_commits and change in _COMMIT_CHANGES) for change in tracked_items)
        # Clock and per-item selection counts (dropped included) at last pull, before any clock value until first pull
        self._seen_clock = -1
        self._seen_n_selections = (0,) * len(self._items)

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
        is_all, selections = False, []
        for (change, is_committed), seen_n_selections in zip(self._items, self._seen_n_selections):
            is_change_all = is_committed and has_commit_since
            if not is_change_all and versions[change] <= seen_clock:
                continue
            changes.append(change)
            counters = log_counters[change]
            # Selections dropped before the tracker read them stand for every environment and item
            if is_change_all or counters.all_clock > seen_clock or seen_n_selections < counters.n_dropped:
                is_all = True
            elif not is_all:
                selections += counters.selections[seen_n_selections - counters.n_dropped :]
        self._seen_clock = log._clock
        self._seen_n_selections = tuple(
            log_counters[change].n_dropped + len(log_counters[change].selections) for change, _ in self._items
        )
        if not changes:
            return None
        changes_state = frozenset(_STATE_CHANGES[change] for change in changes if change < _ANY_STATE)
        return ChangeRecord(changes_state, log.n_envs, None if is_all else selections, log._true)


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
        changes: set[int] = set()
        for array in arrays:
            self._log, entry = _tracked_entry(array)
            meta = self._log._entries[entry]
            # A refreshable array follows every array its refresh reads, whatever its category (see 'is_fresh')
            invalidated_by = None if meta.derived_refresh is not None else meta.invalidated_by
            changes.update(_ALL_CHANGES if invalidated_by is None else invalidated_by)
        self._tracker = self._log.track(*[StateChange(change) for change in sorted(changes)], *arrays)
        # A commit writes every derived array, which a tracker of the arrays leaves out (see 'ChangeLog.track')
        self._seen_n_commits = self._log._n_commits
        self._values: dict[Any, Any] = {}

    def get(self, envs_idx: IndexType | None = None) -> dict[Any, Any] | None:
        """Return the values kept since the arrays last changed, by key, None while one of the arrays is stale.

        The values stored in the dict are kept until the next change of the arrays, and the dict is new at each read
        while one of the arrays is stale in some environment.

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
        # Stored values were computed while fresh and stay valid until the next tracked change
        if self._values and not _LAUNCH_TRACKER.is_suspended:
            return self._values
        is_fresh = True
        for array in self._arrays:
            read = _ARRAY_READERS.get(array)
            if read is not None and not read():
                if envs_idx is None or not read(envs_idx):
                    return None
                is_fresh = False
        # Values computed while some environment is stale or inside an untracked block are not kept
        return self._values if is_fresh and not _LAUNCH_TRACKER.is_suspended else {}


class SubscriberCallback(Protocol):
    """The function a subscriber calls back with the category of a change and the indices it happened at.

    The indices name the environments the change reached by 'envs_idx', None for all of them.
    """

    def __call__(self, change: StateChange, **indices: IndexType | None) -> None: ...


class Subscriber:
    """A callback that a trackable calls inside a tagged method, as a change happens.

    A consumer registers it through 'ChangeLog.subscribe'. It is reserved for a consumer that must react before the
    tagged method returns, such as the interactive viewer showing a setter at once. Any other consumer reads a tracker
    when it chooses (see 'Tracker'), since a callback runs inside every call of its categories and costs time in each.

    Parameters
    ----------
    to : frozenset[StateChange]
        The categories the subscriber is called back for.
    callback : SubscriberCallback
        The function called back with the category of each change and the indices it happened at.
    """

    def __init__(self, to: frozenset[StateChange], callback: SubscriberCallback):
        self.to = to
        self.callback = callback

    def notify(self, change: StateChange, **indices: IndexType | None) -> None:
        """Call back the subscriber for a change at some indices, ignoring any change outside its categories.

        Parameters
        ----------
        change : StateChange
            The category of the change.
        **indices : IndexType | None
            The indices the change happened at (see 'SubscriberCallback').
        """
        if change in self.to:
            self.callback(_STATE_CHANGES[change], **indices)


class TrackableMixin:
    """A component whose state changes, which it records in its change log for its consumers.

    A trackable is identified by itself, whatever the equality of a class it is mixed in, so that it keys what its
    consumers follow (see 'Shape.invalidated_by').
    """

    changelog: "ChangeLog | None" = None

    __eq__ = object.__eq__
    __hash__ = object.__hash__


# ------------------------------------------------------------------------------------
# ------------------------------- internal records -----------------------------------
# ------------------------------------------------------------------------------------


@dataclasses.dataclass(slots=True, eq=False)
class _Counters:
    """The changes of one category since the last one reaching every environment and item.

    A change of every environment and item stamps the counters with the clock of the change log and drops earlier
    selections. Any other change appends its selection as given and resolves it on the device when read, keeping
    setters host-only. Past '_MAX_SELECTIONS', every environment and item counts as changed.
    """

    all_clock: int = 0
    selections: list[Selection | IndexType] = dataclasses.field(default_factory=list)
    n_dropped: int = 0
    is_items_reported: bool = False

    def drop(self) -> None:
        self.n_dropped += len(self.selections)
        self.selections.clear()


class _LogMark:
    """Snapshot of a change log's clock, commit/state counts, and selection offsets as a production saw it."""

    __slots__ = ("clock", "n_commits", "state_total", "n_selections", "n_selections_by_change", "selections_version")

    def __init__(self, log: "ChangeLog") -> None:
        self.selections_version = -1
        self.update(log)

    def update(self, log: "ChangeLog") -> None:
        self.clock, self.n_commits, self.state_total = log._clock, log._n_commits, log._state_total
        if self.selections_version != log._selections_version:
            self.selections_version = log._selections_version
            self.n_selections = len(log._counters[_ANY_STATE].selections)
            self.n_selections_by_change = tuple(
                0 if counters is None else len(counters.selections) for counters in log._counters[:_ANY_STATE]
            )

    def copy_from(self, other: "_LogMark") -> None:
        self.clock, self.n_commits, self.state_total = other.clock, other.n_commits, other.state_total
        self.n_selections, self.n_selections_by_change = other.n_selections, other.n_selections_by_change
        self.selections_version = other.selections_version


class _WarmStart:
    """The staleness of one warm-start array, driven strictly by the categories it is invalidated by.

    Unlike a derived array (see '_Production'), a warm start is part of the state: it stays valid in every environment
    until a change of one of its invalidating categories reaches that environment, regardless of unrelated state
    changes or the sources a writer happened to read. A commit updates every environment consistently, so
    '_sync_commit' advances the mark lazily from the commit mark without touching warm starts inside 'commit'.
    """

    __slots__ = ("changes", "mark", "stale_mask", "is_all_stale", "n_commits")

    def __init__(self, changes: tuple[int, ...], log: "ChangeLog") -> None:
        self.changes = changes
        self.mark = _LogMark(log)
        self.stale_mask: torch.Tensor | None = None
        self.is_all_stale = True
        self.n_commits = -1
        self.reset(log, log._commit_production is None)

    def reset(self, log: "ChangeLog", is_all_stale: bool) -> None:
        self.n_commits = log._n_commits
        self.stale_mask = None
        self.is_all_stale = is_all_stale
        if not is_all_stale:
            self.mark.copy_from(log._commit_mark)

    def _sync_commit(self, log: "ChangeLog") -> None:
        if self.n_commits != log._n_commits:
            self.reset(log, log._commit_production is None)

    def is_stale(self, log: "ChangeLog") -> bool:
        self._sync_commit(log)
        if self.is_all_stale or self.stale_mask is not None:
            return True
        if log._clock == self.mark.clock:
            return False
        mark_clock, versions = self.mark.clock, log._versions
        for change in self.changes:
            if versions[change] > mark_clock:
                return True
        return False

    def envs_stale(self, log: "ChangeLog") -> torch.Tensor | None:
        """Return the mask of stale environments, None for every environment, assuming 'is_stale' holds."""
        self._sync_commit(log)
        if self.is_all_stale:
            return None
        if log._clock == self.mark.clock:
            return self.stale_mask
        return _changed_envs_mask(log.n_envs, log._true, ((log, self.mark),), self.changes, self.stale_mask)

    def mark_fresh(self, log: "ChangeLog", envs_idx: IndexType | None, was_stale: bool) -> None:
        self._sync_commit(log)
        if _refresh_depth > 0 or _is_all_envs(log, envs_idx) or not was_stale:
            self.is_all_stale = False
            self.stale_mask = None
        else:
            envs_stale = self.envs_stale(log)
            if envs_stale is None:
                envs_stale = torch.ones(log.n_envs, dtype=torch.bool, device=gs.device)
            else:
                envs_stale = envs_stale.clone()
            envs_stale &= ~_selections_mask(log.n_envs, (envs_idx,), log._true)
            # Leaving an all-False mask avoids a device-to-host sync on every partial write. At worst the next refresh
            # runs a no-op masked pass before clearing 'stale_mask' to None.
            self.is_all_stale = False
            self.stale_mask = envs_stale
        self.mark.update(log)


@dataclasses.dataclass(slots=True, eq=False)
class _SourceSet:
    """Some sources of a change log, with the clock as their latest write left it (see '_get_source_set')."""

    clock: int
    has_committed: bool


class _Production:
    """The derived arrays a launch, a refresh or a commit last wrote together, and the state they were computed from.

    The sources are the arrays of the state and of the model the writer read, directly or through derived arrays. The
    production is fresh until a source is written again, and only in the refreshed environments while 'pending' is set.
    """

    __slots__ = ("sources", "logs_mark", "pending", "checks")

    def __init__(self) -> None:
        self.sources: dict[ChangeLog, tuple[int, ...]] = {}
        self.logs_mark: dict[ChangeLog, _LogMark] = {}
        self.pending: torch.Tensor | None = None
        self.checks: dict[tuple, Callable[[], bool]] = {}

    def bind(self, sources: dict["ChangeLog", tuple[int, ...]], logs_mark: dict["ChangeLog", _LogMark]) -> None:
        # A writer reads the same arrays from one production to the next and updates its marks in place, keeping its
        # resolved checks valid until sources or marks differ.
        if sources != self.sources or logs_mark is not self.logs_mark:
            self.sources, self.logs_mark = sources, logs_mark
            self.checks.clear()

    def check(
        self, excluded: tuple[tuple["ChangeLog", int], ...] = (), changes: tuple[int, ...] | None = None
    ) -> Callable[[], bool]:
        """Return the function telling whether a source changed since the production was made (see 'is_fresh').

        Writes of excluded entries or of sources outside 'changes' do not count. The source sets and marks are resolved
        once so each call reads a few host counters alone.
        """
        key = (excluded, changes)
        check = self.checks.get(key)
        if check is not None:
            return check
        excluded_by_log: dict[ChangeLog, set[int]] = {}
        for excluded_log, excluded_entry in excluded:
            excluded_by_log.setdefault(excluded_log, set()).add(excluded_entry)
        logs_source_set_mark = tuple(
            (
                log,
                _get_source_set(
                    log,
                    tuple(
                        source
                        for source in sources
                        if source not in excluded_by_log.get(log, ())
                        and (changes is None or log._entries[source].change in changes)
                    ),
                ),
                self.logs_mark[log],
            )
            for log, sources in self.sources.items()
        )
        # Single-log productions are the common case and avoid looping on every substep check
        if len(logs_source_set_mark) == 1:
            log, source_set, log_mark = logs_source_set_mark[0]

            def is_changed() -> bool:
                if self.pending is not None:
                    return True
                if log._state_total == log_mark.state_total:
                    return False
                return source_set.clock > log_mark.clock or (
                    source_set.has_committed and log._n_commits != log_mark.n_commits
                )

        else:

            def is_changed() -> bool:
                if self.pending is not None:
                    return True
                for log, source_set, log_mark in logs_source_set_mark:
                    if log._state_total != log_mark.state_total and (
                        source_set.clock > log_mark.clock
                        or (source_set.has_committed and log._n_commits != log_mark.n_commits)
                    ):
                        return True
                return False

        self.checks[key] = is_changed
        return is_changed

    def envs_to_refresh(self) -> torch.Tensor | None:
        """Return the mask of environments to refresh, on the device, None for all of them."""
        envs_to_refresh = self.pending
        for log, log_mark in self.logs_mark.items():
            if log._state_total == log_mark.state_total:
                continue
            counters = log._counters[_ANY_STATE]
            if log._commit_clock > log_mark.clock or counters.all_clock > log_mark.clock:
                return None
            selections = counters.selections[log_mark.n_selections :]
            if not selections:
                continue
            envs_is_changed = _selections_mask(log.n_envs, selections, log._true)
            if envs_is_changed is None:
                return None
            envs_to_refresh = envs_is_changed if envs_to_refresh is None else envs_to_refresh | envs_is_changed
        return envs_to_refresh


@dataclasses.dataclass(slots=True, eq=False)
class _ArrayMeta:
    """Registration-time and cold metadata for one tracked array entry."""

    name: str
    kind: DataKind
    change: int | None
    invalidated_by: tuple[int, ...] | None
    arrays: tuple[Any, ...]
    envs_axis: int | None
    is_committed: bool = dataclasses.field(init=False)
    is_source: bool = dataclasses.field(init=False)
    source_sets: list[_SourceSet] = dataclasses.field(default_factory=list, init=False)
    commit_production: _Production | None = dataclasses.field(default=None, init=False)
    derived_refresh: "_DerivedRefresh | None" = dataclasses.field(default=None, init=False)
    state_refresh_idx: int | None = dataclasses.field(default=None, init=False)
    warm_start: _WarmStart | None = dataclasses.field(default=None, init=False)

    def __post_init__(self) -> None:
        self.is_committed = self.kind != DataKind.INFO
        # Commands record their category alone, and warm starts (STATE with invalidated_by) record no state change:
        # both leave derived arrays fresh.
        self.is_source = (
            self.kind in (DataKind.INFO, DataKind.STATE)
            and self.change != StateChange.INPUT
            and (self.kind == DataKind.INFO or self.invalidated_by is None)
        )


@dataclasses.dataclass(slots=True, eq=False)
class _DerivedRefresh:
    """A registered refresh computing derived arrays from sources and other derived arrays."""

    fn: Callable[[torch.Tensor | None], None]
    entries: tuple[int, ...]
    sources: set[int]
    reads: set[int]


@dataclasses.dataclass(slots=True, eq=False)
class _StateRefresh:
    """A registered refresh restoring stale state arrays (item-tracked, marked-only, or warm-start)."""

    fn: Callable[..., None]
    entries: tuple[int, ...]
    tracker: Tracker | None
    is_marked_only: bool
    is_marked: bool = False
    # Category versions as this marked-only refresh last ran, so unmodified arrays skip redundant runs
    last_versions: tuple[int, ...] | None = None


@dataclasses.dataclass(slots=True, eq=False)
class _WriteSourceSets:
    """Source sets containing a write's sources, refreshed when new source sets are added to the change log."""

    n_source_sets: int = -1
    source_sets: tuple[_SourceSet, ...] = ()


class _LogWrite(NamedTuple):
    """The arrays of one change log a launch or a tagged method may write, resolved once into what a write records."""

    log: "weakref.ref[ChangeLog]"
    entries: tuple[int, ...]
    entries_computed: tuple[int, ...]
    entries_warm_start: tuple[int, ...]
    changes: tuple[int, ...]
    entries_sources: tuple[int, ...]
    source_sets: _WriteSourceSets


class _LaunchEffect(NamedTuple):
    """What a launch of a kernel on given structs reads and writes among the tracked arrays."""

    writes: tuple[_LogWrite, ...]
    reads_computed: tuple[tuple["weakref.ref[ChangeLog]", int], ...]
    reads_refreshed: tuple[tuple["weakref.ref[ChangeLog]", int], ...]
    state_refreshes: tuple[tuple["weakref.ref[ChangeLog]", int], ...]
    sources: dict["weakref.ref[ChangeLog]", tuple[int, ...]]
    production_key: object | None
    i_envs: int | None


# ------------------------------------------------------------------------------------
# ------------------------------- internal helpers -----------------------------------
# ------------------------------------------------------------------------------------


def _is_all_envs(log: "ChangeLog", envs_idx: IndexType | None) -> bool:
    if envs_idx is None:
        return True
    for envs_all in log._envs_idx_all:
        if envs_idx is envs_all:
            return True
    return False


def _selections_mask(
    n_envs: int, selections: Iterable[Selection | IndexType], true: torch.Tensor
) -> torch.Tensor | None:
    """Return the torch.bool mask of environments some selections reach (see '_Counters'), None for every one."""
    selections_envs_idx = [
        selection.envs_idx if isinstance(selection, Selection) else selection for selection in selections
    ]
    if any(envs_idx is None for envs_idx in selections_envs_idx):
        return None
    envs_is_changed = torch.zeros(n_envs, dtype=torch.bool, device=gs.device)
    for envs_idx in selections_envs_idx:
        (envs_mask,) = indices_to_mask(envs_idx)
        # Set environments in place since scalar assignment through an index tensor synchronizes the device
        if not isinstance(envs_mask, torch.Tensor):
            envs_is_changed[envs_mask] = True
        elif envs_mask.dtype == torch.bool:
            envs_is_changed |= envs_mask
        else:
            envs_is_changed.index_put_((envs_mask,), true)
    return envs_is_changed


def _changed_envs_mask(
    n_envs: int,
    true: torch.Tensor,
    logs_marks: Iterable[tuple["ChangeLog", _LogMark]],
    changes: tuple[int, ...],
    base_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Return the mask of environments where 'changes' occurred since each log mark, OR'd with 'base_mask'."""
    selections = []
    for log, log_mark in logs_marks:
        for change in changes:
            counters = log._counters[change]
            if (
                counters is None
                or counters.all_clock > log_mark.clock
                or (change in _COMMIT_CHANGES and log._commit_clock > log_mark.clock)
            ):
                return None
            selections += counters.selections[log_mark.n_selections_by_change[change] :]
    if not selections:
        return base_mask
    envs_is_selected = _selections_mask(n_envs, selections, true)
    if envs_is_selected is None:
        return None
    return envs_is_selected if base_mask is None else base_mask | envs_is_selected


def _productions_envs_to_refresh(productions: Iterable[_Production | None]) -> tuple[bool, torch.Tensor | None]:
    """Return (is_stale, envs_mask) across productions, where (True, None) means every environment."""
    envs_to_refresh, is_stale = None, False
    for production in productions:
        if production is None:
            return True, None
        if production.check()():
            envs_is_changed = production.envs_to_refresh()
            if envs_is_changed is None:
                return True, None
            envs_to_refresh = envs_is_changed if not is_stale else envs_to_refresh | envs_is_changed
            is_stale = True
    return is_stale, envs_to_refresh


def _production_of(log: "ChangeLog", entry: int) -> _Production | None:
    """Return the production that last wrote a derived or scratch array, None if none did (commits clear scratch)."""
    if log._entries_owner_commit[entry] != log._n_commits:
        meta = log._entries[entry]
        if log._commit_production is None or meta.kind == DataKind.SCRATCH:
            return None
        return meta.commit_production or log._commit_production
    return log._entries_owner[entry]


def _get_source_set(log: "ChangeLog", sources: tuple[int, ...]) -> _SourceSet:
    """Return the source set for 'sources', created on first request and updated by every write since."""
    source_set = log._source_sets.get(sources)
    if source_set is None:
        source_set = log._source_sets[sources] = _SourceSet(
            max((log._versions[source] for source in sources), default=0),
            any(log._entries[source].is_committed for source in sources),
        )
        for source in sources:
            log._entries[source].source_sets.append(source_set)
    return source_set


def _follow(log: "ChangeLog", changes: Iterable[int]) -> None:
    """Enable per-environment selection counters for 'changes', registering commit-cleared categories."""
    for change in changes:
        if log._counters[change] is None:
            counters = _Counters()
            log._counters[change] = counters
            if change in _COMMIT_CHANGES:
                log._commit_counters.append(counters)


def _clear_registration_caches(log: "ChangeLog") -> None:
    log._arrays_is_fresh.clear()
    log._added_writes.clear()
    _LAUNCH_TRACKER.clear()
    for owners_writes in _METHODS_WRITES:
        owners_writes.clear()


def _build_log_write(log: "ChangeLog", entries: tuple[int, ...]) -> _LogWrite:
    """Resolve once what a write of 'entries' records on 'log'."""
    entries_meta = log._entries
    entries_state = tuple(entry for entry in entries if entries_meta[entry].kind not in _COMPUTED_KINDS)
    changes = {entries_meta[entry].change for entry in entries_state if entries_meta[entry].change is not None}
    entries_sources = tuple(entry for entry in entries_state if entries_meta[entry].is_source)
    if entries_sources:
        changes.add(_ANY_STATE)
    entries_computed = tuple(entry for entry in entries if entries_meta[entry].kind in _COMPUTED_KINDS)
    entries_warm_start = tuple(entry for entry in entries_state if entries_meta[entry].warm_start is not None)
    return _LogWrite(
        weakref.ref(log),
        entries,
        entries_computed,
        entries_warm_start,
        tuple(changes),
        entries_sources,
        _WriteSourceSets(),
    )


def _record(log: "ChangeLog", *changes: int, envs_idx: IndexType | None = None) -> None:
    """Record a change of categories and tracked arrays in 'envs_idx' (None for all)."""
    log._clock += 1
    clock = log._clock
    # A launch over every environment passes all unique indices, which stand for None
    if isinstance(envs_idx, torch.Tensor) and envs_idx.dtype != torch.bool and envs_idx.numel() == log.n_envs:
        envs_idx = None
    versions = log._versions
    for change in changes:
        versions[change] = clock
    if log._is_mutating:
        log._mutation_changes.update(change for change in changes if change < _ANY_STATE)
    items = log._call_items
    items_selection = None if items is None else Selection(envs_idx, items)
    log_counters = log._counters
    for change in changes:
        counters = log_counters[change]
        if counters is None:
            continue
        log._selections_version += 1
        selection = items_selection if counters.is_items_reported else None
        if (envs_idx is None and selection is None) or len(counters.selections) >= _MAX_SELECTIONS:
            counters.all_clock = clock
            counters.drop()
        else:
            counters.selections.append(envs_idx if selection is None else selection)


def _record_write(log: "ChangeLog", write: _LogWrite, envs_idx: IndexType | None) -> None:
    """Bump versions of written arrays and record source categories (refreshes normalize state silently)."""
    if _refresh_depth > 0:
        entries, changes = write.entries_computed, ()
    else:
        entries, changes = write.entries, write.changes
    if not entries:
        return
    if changes:
        log._state_total += 1
    _record(log, *changes, *entries, envs_idx=envs_idx)
    if changes:
        write_source_sets = write.source_sets
        if write_source_sets.n_source_sets != len(log._source_sets):
            write_source_sets.n_source_sets = len(log._source_sets)
            write_source_sets.source_sets = tuple(
                source_set for entry in write.entries_sources for source_set in log._entries[entry].source_sets
            )
        clock = log._clock
        for source_set in write_source_sets.source_sets:
            source_set.clock = clock


def _mark_warm_starts_fresh(
    log: "ChangeLog",
    entries: tuple[int, ...],
    envs_idx: IndexType | None,
    stale_before: set[int] | tuple[int, ...],
) -> None:
    for entry in entries:
        ws = log._entries[entry].warm_start
        ws.mark_fresh(log, envs_idx, entry in stale_before)
        if ws.stale_mask is not None or ws.is_all_stale:
            log._warm_starts_fresh_clock = -1


def _invalidate_entries(log: "ChangeLog", entries: tuple[int, ...], envs_idx: IndexType | None = None) -> None:
    """Leave computed arrays in need of a refresh in 'envs_idx' (None for all), preserving freshness elsewhere."""
    if _is_all_envs(log, envs_idx):
        n_commits = log._n_commits
        owners, owners_commit = log._entries_owner, log._entries_owner_commit
        for entry in entries:
            owners[entry] = None
            owners_commit[entry] = n_commits
        return
    # Copy each production with the invalidated environments marked pending so sibling arrays stay unaffected
    productions: dict[_Production, _Production] = {}
    n_commits = log._n_commits
    for entry in entries:
        production = None
        if log._entries[entry].envs_axis is not None:
            production = _production_of(log, entry)
        if production is not None:
            previous, production = production, productions.get(production)
            if production is None:
                production = productions[previous] = _Production()
                production.bind(previous.sources, {k: copy.copy(mark) for k, mark in previous.logs_mark.items()})
                production.pending = _selections_mask(log.n_envs, (envs_idx,), log._true)
                if previous.pending is not None:
                    production.pending |= previous.pending
        log._entries_owner[entry] = production
        log._entries_owner_commit[entry] = n_commits


def _produce(
    log: "ChangeLog",
    production_key: object,
    logs_entries: dict["ChangeLog", tuple[int, ...]],
    sources: dict["ChangeLog", tuple[int, ...]],
    envs_idx: IndexType | None,
) -> None:
    """Make derived arrays fresh in 'envs_idx' (None for all), as computed from 'sources'."""
    production = log._productions.get(production_key)
    if production is None:
        production = log._productions[production_key] = _Production()
    if _refresh_depth > 0 or _is_all_envs(log, envs_idx):
        production.pending = None
    else:
        # Environments left out stay pending if they were stale before, checked on the host first
        previous_productions = {
            _production_of(entry_log, entry) for entry_log, entries in logs_entries.items() for entry in entries
        }
        is_stale, envs_to_refresh = _productions_envs_to_refresh(previous_productions)
        if is_stale:
            envs_is_kept = ~_selections_mask(log.n_envs, (envs_idx,), log._true)
            envs_to_refresh = envs_is_kept if envs_to_refresh is None else envs_to_refresh & envs_is_kept
        production.pending = envs_to_refresh
    # Update marks in place so cached source checks stay valid (see '_Production.bind')
    logs_mark = production.logs_mark
    if logs_mark.keys() == sources.keys():
        for src_log, log_mark in logs_mark.items():
            log_mark.update(src_log)
    else:
        logs_mark = {src_log: _LogMark(src_log) for src_log in sources}
    production.bind(sources, logs_mark)
    for entry_log, entries in logs_entries.items():
        n_commits = entry_log._n_commits
        owners, owners_commit = entry_log._entries_owner, entry_log._entries_owner_commit
        for entry in entries:
            owners[entry] = production
            owners_commit[entry] = n_commits


def _make_reader(log: "ChangeLog", entry: int) -> Callable[[IndexType | None], bool]:
    """Return the read hook for a derived or scratch array (see '_ARRAY_READERS')."""
    log_ref, launch_tracker = weakref.ref(log), _LAUNCH_TRACKER
    meta = log._entries[entry]
    array = meta.arrays[0]
    is_scratch = meta.kind == DataKind.SCRATCH
    # Store only a flag so the module-level table never retains a refresh closure that captures its trackable
    has_refresh = meta.derived_refresh is not None

    def read(envs_idx: IndexType | None = None) -> bool:
        if launch_tracker.is_suspended and not launch_tracker.is_refreshing:
            return True
        cur_log = log_ref()
        if cur_log is None:
            return True
        if _KIND_SCOPES:
            if _effective_kind(cur_log, entry) != DataKind.DERIVED:
                return True
        elif is_scratch:
            return True
        if has_refresh:
            production = _production_of(cur_log, entry)
            if production is None or production.check()():
                _refresh_derived(cur_log, cur_log._entries[entry].derived_refresh)
            return True
        return cur_log.is_fresh(array, envs_idx=envs_idx)

    return read


def _set_readers(log: "ChangeLog") -> None:
    """Install read hooks for every derived and scratch array of 'log'."""
    for entry in range(_N_FIXED_ENTRIES, len(log._entries)):
        meta = log._entries[entry]
        if meta.kind in _COMPUTED_KINDS:
            read = _make_reader(log, entry)
            for array in meta.arrays:
                _ARRAY_READERS[array] = read


def _state_refreshes_of(log: "ChangeLog", items: tuple[StateChange | Any, ...]) -> set[_StateRefresh]:
    """Return non-tracker state refreshes matching 'items', all of them for empty 'items'."""
    is_by_changes = all(isinstance(item, StateChange) for item in items)
    state_refreshes = log._state_refreshes_by_changes.get(items) if is_by_changes else None
    if state_refreshes is not None:
        return state_refreshes
    if not items:
        state_refreshes = log._state_refreshes_by_changes[items] = {
            sr for sr in log._state_refreshes if sr.tracker is None
        }
        return state_refreshes
    changes = {int(item) for item in items if isinstance(item, StateChange)}
    entries = {
        tracked[1]
        for item in items
        if not isinstance(item, StateChange) and (tracked := _tracked_entry(item)) is not None and tracked[0] is log
    }
    state_refreshes = {
        log._state_refreshes[meta.state_refresh_idx]
        for entry in range(_N_FIXED_ENTRIES, len(log._entries))
        if (meta := log._entries[entry]).state_refresh_idx is not None
        and log._state_refreshes[meta.state_refresh_idx].tracker is None
        and (entry in entries or meta.change in changes)
    }
    if is_by_changes:
        log._state_refreshes_by_changes[items] = state_refreshes
    return state_refreshes


def _is_state_refresh_stale(log: "ChangeLog", state_refresh: _StateRefresh) -> bool:
    if state_refresh.tracker is not None:
        return state_refresh.tracker.is_modified()
    if state_refresh.is_marked:
        return True
    if state_refresh.is_marked_only:
        return False
    return any(log._entries[entry].warm_start.is_stale(log) for entry in state_refresh.entries)


def _refresh_state(log: "ChangeLog", state_refresh: _StateRefresh) -> None:
    """Run a refresh of the state in the environments where one of its arrays is stale, if any."""
    recorded_state_refreshes = _RECORDED_STATE_REFRESHES.get()
    if recorded_state_refreshes is not None and recorded_state_refreshes.run_replayed is not None:
        # Replay runs the state refreshes recorded during forward execution with their saved arguments
        refresh_args = recorded_state_refreshes.args_by_refresh.pop(state_refresh.fn, None)
        if refresh_args is not None:
            with _refreshing_state():
                recorded_state_refreshes.run_replayed(state_refresh.fn, refresh_args)
        return
    if state_refresh.tracker is not None:
        envs_to_put_back = state_refresh.tracker.pull()
        if envs_to_put_back is None:
            return
    elif state_refresh.is_marked:
        state_refresh.is_marked = False
        log._n_marked_state_refreshes -= 1
        if state_refresh.is_marked_only:
            versions = tuple(log._versions[log._entries[entry].change] for entry in state_refresh.entries)
            if state_refresh.last_versions == versions:
                return
            state_refresh.last_versions = versions
        envs_to_put_back = None
    elif state_refresh.is_marked_only or log._warm_starts_fresh_clock == log._clock:
        return
    else:
        envs_to_put_back, is_stale = None, False
        for entry in state_refresh.entries:
            ws = log._entries[entry].warm_start
            if ws.is_stale(log):
                envs_is_changed = ws.envs_stale(log)
                if envs_is_changed is None:
                    is_stale, envs_to_put_back = True, None
                    break
                envs_to_put_back = envs_is_changed if not is_stale else envs_to_put_back | envs_is_changed
                is_stale = True
        if not is_stale:
            return
    # A launch another tape records is reversed by autodiff, which requires full-environment kernels. Masks are built
    # on the torch stream, which Metal does not share with Quadrants kernels.
    is_mask = isinstance(envs_to_put_back, torch.Tensor)
    if is_mask and recorded_state_refreshes is None and impl.get_runtime().target_tape not in (None, _LAUNCH_TRACKER):
        envs_to_put_back, is_mask = None, False
    if is_mask and gs.backend == gs.metal:
        torch.mps.synchronize()
    with _refreshing_state():
        refresh_args = () if state_refresh.is_marked_only else (envs_to_put_back,)
        if recorded_state_refreshes is not None:
            recorded_state_refreshes.args_by_refresh[state_refresh.fn] = (
                (envs_to_put_back.clone(),) if is_mask else refresh_args
            )
            state_refresh.fn(*refresh_args)
        elif log._run_refresh is None:
            state_refresh.fn(*refresh_args)
        else:
            log._run_refresh(lambda envs_idx: state_refresh.fn(*refresh_args), None)
    if state_refresh.tracker is None and not state_refresh.is_marked_only:
        _mark_warm_starts_fresh(log, state_refresh.entries, None, ())


def _refresh_derived(log: "ChangeLog", derived_refresh: _DerivedRefresh) -> None:
    global _refresh_depth
    # Scratch arrays written along the way count only where a scoped_kind block makes them derived
    entries = [entry for entry in derived_refresh.entries if _effective_kind(log, entry) == DataKind.DERIVED]
    is_refreshing, envs_to_refresh = _productions_envs_to_refresh({_production_of(log, entry) for entry in entries})
    if not is_refreshing:
        return
    # Autodiff reversal of kernels recorded by another tape requires running over every environment
    if impl.get_runtime().target_tape not in (None, _LAUNCH_TRACKER):
        envs_to_refresh = None
    if envs_to_refresh is not None and gs.backend == gs.metal:
        torch.mps.synchronize()
    _refresh_depth += 1
    try:
        if log._run_refresh is None:
            derived_refresh.fn(envs_to_refresh)
        else:
            log._run_refresh(derived_refresh.fn, envs_to_refresh)
    finally:
        _refresh_depth -= 1


def _register_state_refresh(
    log: "ChangeLog", refresh: Callable[..., None], entries: tuple[int, ...], tracker: Tracker | None
) -> None:
    is_marked_only = tracker is None and all(log._entries[entry].invalidated_by is None for entry in entries)
    if tracker is not None:
        assert tracker._log is log, "A refresh of the state of the items takes a tracker of its change log."
        assert not any(is_committed for _, is_committed in tracker._items), (
            "A refresh of the state of the items follows no commit."
        )
        tracker.pull()
        log._has_tracker_state_refreshes = True
    state_refresh_idx = len(log._state_refreshes)
    log._state_refreshes.append(_StateRefresh(refresh, entries, tracker, is_marked_only))
    log_ref, launch_tracker = weakref.ref(log), _LAUNCH_TRACKER

    # Direct reads in an untracked block take arrays as they stand, while refreshes bring inputs to their valid value.
    # Capture only the refresh index so '_ARRAY_READERS' never retains a refresh closure capturing its trackable.
    def read(envs_idx: IndexType | None = None) -> bool:
        cur_log = log_ref()
        if cur_log is not None and (not launch_tracker.is_suspended or _refresh_depth > 0):
            _refresh_state(cur_log, cur_log._state_refreshes[state_refresh_idx])
        return True

    for entry in entries:
        meta = log._entries[entry]
        assert meta.state_refresh_idx is None, "Two refreshes write the same array."
        meta.state_refresh_idx = state_refresh_idx
        if tracker is None and not is_marked_only:
            assert meta.invalidated_by is not None, "A warm start declares the categories it is invalidated by."
            meta.warm_start = _WarmStart(meta.invalidated_by, log)
        # Host copies of marked-only arrays take them as they stand, the mark ending their lifetime for launches alone
        if not is_marked_only:
            for array in meta.arrays:
                _ARRAY_READERS[array] = read
    log._state_refreshes_by_changes.clear()
    log._warm_starts_fresh_clock = -1
    _clear_registration_caches(log)


def _register_derived_refresh(
    log: "ChangeLog",
    refresh: Callable[[torch.Tensor | None], None],
    fn: Callable[..., Any],
    objects: dict[str, Any],
    access: Any,
    written: list[int],
    entries: tuple[int, ...],
) -> None:
    # A derived refresh treats its state writes as normalizations, so warm starts must have a refresh of their own
    warm_starts = tuple(
        entry
        for entry in written
        if log._entries[entry].kind == DataKind.STATE and log._entries[entry].invalidated_by is not None
    )
    assert not warm_starts, (
        f"The refresh '{fn.__qualname__}' writes the derived arrays "
        f"{[log._entries[entry].name for entry in entries]} and the warm starts "
        f"{[log._entries[entry].name for entry in warm_starts]}: a warm start takes a refresh of its own."
    )
    used = [entry for entry_log, entry in _resolve_paths(access.paths_used, objects) if entry_log is log]
    sources = {entry for entry in used if log._entries[entry].kind not in _COMPUTED_KINDS}
    reads = {entry for entry in used if log._entries[entry].kind in _COMPUTED_KINDS}
    derived_refresh = _DerivedRefresh(refresh, entries, sources, reads)
    log._derived_refreshes.append(derived_refresh)
    for entry in entries:
        meta = log._entries[entry]
        assert meta.derived_refresh is None, "Two refreshes compute the same array."
        meta.derived_refresh = derived_refresh
    # Recompute transitive commit productions for every derived refresh so commits leave each fresh until its sources
    # are written (see 'ChangeLog.commit')
    for cur_refresh in log._derived_refreshes:
        all_sources, pending, visited = set(), [cur_refresh], set()
        while pending:
            refresh_read = pending.pop()
            if refresh_read in visited:
                continue
            visited.add(refresh_read)
            all_sources |= refresh_read.sources
            for entry in refresh_read.reads:
                dep_refresh = log._entries[entry].derived_refresh
                if dep_refresh is not None:
                    pending.append(dep_refresh)
        sources_key = tuple(sorted(all_sources))
        production = log._commit_productions.get(sources_key)
        if production is None:
            production = log._commit_productions[sources_key] = _Production()
            production.bind({log: sources_key}, {log: log._commit_mark})
        for entry in cur_refresh.entries:
            log._entries[entry].commit_production = production
    _clear_registration_caches(log)
    _set_readers(log)


# ------------------------------------------------------------------------------------
# ----------------------------------- ChangeLog --------------------------------------
# ------------------------------------------------------------------------------------


class ChangeLog:
    """The changes of the state of a trackable, which it reports to its consumers.

    A change bumps the versions of its categories, and records the environments and the items it reached: every one of
    them as a host count, some of them as the selection given, which a tracker resolves on the device as it is read (see
    '_Counters'). The items are those the arguments of a tagged method name (see 'mutates'), kept as given by the name
    of the argument, which the trackable alone maps onto an index space of its own (see 'ChangeRecord.selections'). The
    memory is bounded whatever the number of changes recorded in between.

    The arrays the trackable registers are tracked one by one (see 'register_arrays'): each write of one of them bumps
    its version and records the category of the array, and each derived array knows the production that last wrote it
    (see '_Production'), so that a read refreshes it when it is not fresh (see 'refresh').

    Parameters
    ----------
    n_envs : int
        The number of parallel environments of the scene, one for a scene without them, which the indices of the
        argument 'envs_idx' of a write name.
    envs_idx : Iterable[torch.Tensor], optional
        The index tensors naming every environment, which a launch reaching them all takes, so that it leaves every one
        of them fresh whatever they were before, read on the host. Defaults to ().
    run_refresh : Callable[[Callable[[torch.Tensor | None], None], torch.Tensor | None], None] | None, optional
        The function running a refresh on the environments to refresh, such as the trackable recording it as one
        operation of a differentiable rollout. None runs it as it is. Defaults to None.
    items_args : tuple[str, ...], optional
        The names of the arguments of the tagged methods holding the indices of the items a write reaches, such as
        'links_idx'. A write naming none of them reaches every item. Defaults to ().
    """

    def __init__(
        self,
        n_envs: int,
        *,
        envs_idx: Iterable[torch.Tensor] = (),
        run_refresh: Callable[[Callable[[torch.Tensor | None], None], torch.Tensor | None], None] | None = None,
        items_args: tuple[str, ...] = (),
    ) -> None:
        self.n_envs = n_envs
        self._run_refresh = run_refresh
        self._items_args = items_args
        self._is_items_recorded = False
        self._call_items: tuple[tuple[str, IndexType], ...] | None = None
        # Flat hot-path tables indexed by entry id (0.._N_FIXED_ENTRIES - 1 are categories, tracked arrays follow)
        self._versions = [0] * _N_FIXED_ENTRIES
        self._counters: list[_Counters | None] = [None] * _N_FIXED_ENTRIES
        self._counters[_ANY_STATE] = _Counters()
        self._commit_counters = [self._counters[_ANY_STATE]]
        self._entries_owner: list[_Production | None] = [None] * _N_FIXED_ENTRIES
        self._entries_owner_commit: list[int] = [-1] * _N_FIXED_ENTRIES
        # Cold per-array metadata aligned with entry ids (None for category entries)
        self._entries: list[_ArrayMeta | None] = [None] * _N_FIXED_ENTRIES
        # Clocks and scalar counters
        self._clock = 0
        self._commit_clock = 0
        self._n_commits = 0
        self._state_total = 0
        self._n_launches_records = 0
        self._selections_version = 0
        self._true = torch.ones((), dtype=torch.bool, device=gs.device)
        # Eager subscribers and nested '@mutates' accumulator
        self._subscribers: list[Subscriber] = []
        self._is_mutating = False
        self._mutation_changes: set[int] = set()
        # Cached lookups and productions
        self._arrays_is_fresh: dict[tuple[Any, tuple[Any, ...]], Callable[[], bool]] = {}
        self._source_entries: tuple[int, ...] = ()
        self._source_sets: dict[tuple[int, ...], _SourceSet] = {}
        self._commit_production: _Production | None = None
        self._commit_productions: dict[tuple[int, ...], _Production] = {}
        self._commit_mark = _LogMark(self)
        self._envs_idx_all = tuple(envs_idx)
        self._productions: dict[object, _Production] = {}
        self._added_writes: dict[tuple[int, ...], _LogWrite] = {}
        # Registered refreshes (owned by the change log so module-level tables never retain trackables)
        self._derived_refreshes: list[_DerivedRefresh] = []
        self._state_refreshes: list[_StateRefresh] = []
        self._n_marked_state_refreshes = 0
        self._has_tracker_state_refreshes = False
        self._warm_starts_fresh_clock = -1
        self._state_refreshes_by_changes: dict[tuple[StateChange, ...], set[_StateRefresh]] = {}
        # Tracked arrays owned by this change log, removed from module-level tables on collection
        self._arrays: list[Any] = []
        weakref.finalize(self, _untrack_arrays, self._arrays)

    def register_arrays(self, items: Iterable[DataItem]) -> None:
        """Track the arrays of the state, of the model and derived from them among some data items.

        An array already tracked is skipped, so that a component tracking its arrays as it builds them leaves the
        registration of all the data of its trackable valid.

        Parameters
        ----------
        items : Iterable[DataItem]
            The data of the trackable, such as 'Solver.data', whose quadrants arrays of kind INFO, DERIVED or SCRATCH
            are tracked, and those of kind STATE declaring the category of their changes or the categories they are
            invalidated by, the warm starts, gradients aside, a write of an INFO array changing the model. The other
            arrays of the state, such as the error flags, are left untracked: no refresh reads them, and what a commit
            delivers from them stays delivered after a write of them, until the next commit.
        """
        _clear_registration_caches(self)
        log_ref = weakref.ref(self)
        _install_launch_tracker()
        for item in items:
            if not isinstance(item, ArrayItem) or item.kind not in _TRACKED_KINDS or item.name.endswith(".grad"):
                continue
            if item.kind == DataKind.STATE and item.change is None and item.invalidated_by is None:
                continue
            if isinstance(item.array, torch.Tensor) or item.array in _TRACKED_ARRAYS:
                continue
            entry = len(self._versions)
            change = StateChange.MODEL if item.kind == DataKind.INFO and item.change is None else item.change
            invalidated_by = None if item.invalidated_by is None else tuple(map(int, item.invalidated_by))
            # A kernel taking the array alone receives it unwrapped
            arrays = (item.array, item.array._unwrap()) if isinstance(item.array, qd.Tensor) else (item.array,)
            self._versions.append(0)
            self._counters.append(None)
            self._entries_owner.append(None)
            self._entries_owner_commit.append(-1)
            self._entries.append(
                _ArrayMeta(
                    item.name,
                    item.kind,
                    None if change is None else int(change),
                    invalidated_by,
                    arrays,
                    item.envs_axis,
                )
            )
            for array in arrays:
                _TRACKED_ARRAYS[array] = (log_ref, entry)
            self._arrays += arrays
        self._source_entries = tuple(
            entry for entry in range(_N_FIXED_ENTRIES, len(self._entries)) if self._entries[entry].is_source
        )
        if self._commit_production is not None:
            self._commit_production.bind({self: self._source_entries}, {self: self._commit_mark})
        for invalidated_by in {
            meta.invalidated_by for meta in self._entries[_N_FIXED_ENTRIES:] if meta.invalidated_by is not None
        }:
            _follow(self, invalidated_by)
        self._warm_starts_fresh_clock = -1
        _set_readers(self)

    def register_refresh(self, refresh: Callable[..., None], *, tracker: Tracker | None = None) -> None:
        """Make a function bring some stale arrays to their valid value, from the current data alone, as they are read.

        A function writing derived arrays refreshes them, its writes of the state, if any, normalizing it, such as the
        quaternions of the configuration. A derived array is stale where what it was computed from changed (see
        'is_fresh'), and a read refreshes it first, a launch or a copy to the host. A function writing arrays of the
        state alone refreshes those, recording no change of the state, so that nothing derived from it goes stale. An
        array of the state is stale in three ways: a warm start, declaring the categories it is invalidated by (see
        'field'), where a change of these categories reached since it was last written, whatever else changed; any array
        of the state, such as an input, once marked so (see 'mark_stale'); the state of the items of the trackable, such
        as the sleep of its links, where the writes a tracker follows reached some of them. A launch reading or writing
        such an array refreshes it first where it is stale, and so does a reader whose launches go untracked (see
        'refresh_states'). A copy of a warm start or of the state of the items to the host does too, while a copy of an
        array only a mark leaves stale takes it as it stands. The value the function gives is its own choice: the change
        log writes none.

        A refresh of the state reads the other arrays as they stand, such as the contacts from before a link moved. A
        refresh of derived arrays first brings the stale arrays it reads to their valid value, in untracked blocks too.

        Parameters
        ----------
        refresh : Callable[..., None]
            The function, a bound method being held through a weak reference to its object (see '_weakly_bound'). It
            writes the arrays its kernels may write through the objects it captures or a partial binds to its leading
            parameters (see 'get_accessed_paths'), a wrapper counting as the function it wraps. It takes the
            environments to refresh as indices or as a mask, None for all of them, a refresh of arrays only a mark
            leaves stale none, refreshing them in every environment, and a refresh of the state of the items the record
            of the changes its tracker pulled, which tells the environments and the items they reached (see
            'ChangeRecord'). It refreshes a scratch array only where a block makes it derived (see 'scoped_kind').
        tracker : Tracker | None, optional
            The tracker of the writes reaching the items, which makes the function a refresh of the state of the items.
            It follows no commit, a step bringing the state of the items to its value itself, and reports the items
            (see 'Tracker'), what was written from its registration on. Defaults to None.
        """
        refresh = _weakly_bound(refresh)
        fn, objects = _bound_objects(refresh)
        access = get_accessed_paths(fn)
        written = [entry for log, entry in _resolve_paths(access.paths_written, objects) if log is self]
        entries = tuple(entry for entry in written if self._entries[entry].kind in _COMPUTED_KINDS)
        if not entries:
            entries = tuple(entry for entry in written if self._entries[entry].kind == DataKind.STATE)
            assert entries, "A refresh writes no tracked array."
            _register_state_refresh(self, refresh, entries, tracker)
            return
        assert tracker is None, "A refresh of derived arrays follows the arrays they are computed from."
        _register_derived_refresh(self, refresh, fn, objects, access, written, entries)

    def mark_stale(self, *items: StateChange | Any) -> None:
        """Mark some arrays of the state stale, which their refreshes bring back before their next read or write.

        The trackable marks them as their lifetime ends, whatever that lifetime means to it, and they are put back in
        every environment (see 'register_refresh').

        Parameters
        ----------
        *items : StateChange | qd.Tensor
            The arrays, and the categories of the arrays recording their changes in them, every array a refresh of the
            state writes if none.
        """
        for state_refresh in _state_refreshes_of(self, items):
            if not state_refresh.is_marked:
                state_refresh.is_marked = True
                self._n_marked_state_refreshes += 1

    def is_stale(self, *items: StateChange | Any) -> bool:
        """Whether some arrays a refresh of the state writes are stale, to be put back before their next read or write.

        Parameters
        ----------
        *items : StateChange | qd.Tensor
            The arrays, and the categories of the arrays recording their changes in them, every array a refresh of the
            state writes if none.
        """
        return any(_is_state_refresh_stale(self, sr) for sr in _state_refreshes_of(self, items))

    def refresh_states(self) -> None:
        """Refresh every array of the state where it is stale, for a reader whose launches go untracked."""
        if (
            self._warm_starts_fresh_clock == self._clock
            and self._n_marked_state_refreshes == 0
            and not self._has_tracker_state_refreshes
            and _replay_depth == 0
        ):
            return
        for state_refresh in self._state_refreshes:
            _refresh_state(self, state_refresh)
        if _replay_depth == 0:
            self._warm_starts_fresh_clock = self._clock

    def is_fresh(self, array: Any, *, excluded: tuple[Any, ...] = (), envs_idx: IndexType | None = None) -> bool:
        """Whether a tracked array is fresh in some environments, read on the host.

        A derived array is fresh until a write of a category it is invalidated by (see 'field'), every category by
        default, reaches an array of the state or of the model it was computed from. A derived array that a refresh
        computes follows every such array the refresh reads, whatever its category. An array of the state counts as
        the last commit left it, such as the accelerations, fresh until any array of the state or of the model is
        written. The answer is resolved as it is first asked, until another registration of arrays changes the
        structure of the change log (see 'register_arrays'), so that a caller asking often, such as a substep, reads a
        few counters alone.

        Parameters
        ----------
        array : qd.Tensor
            An array of the trackable, never fresh until the trackable tracks it.
        excluded : tuple[qd.Tensor, ...], optional
            The arrays whose writes do not count, such as the configuration for a quantity of the static links alone.
            Defaults to ().
        envs_idx : IndexType | None, optional
            The environments asked about. None for all of them. An answer for some environments alone synchronizes the
            device once the array is not fresh in every environment. Defaults to None.
        """
        if envs_idx is not None:
            if self.is_fresh(array, excluded=excluded):
                return True
            tracked = _tracked_entry(array)
            if tracked is None or tracked[0] is not self:
                return False
            entry = tracked[1]
            meta = self._entries[entry]
            production = _production_of(self, entry) if meta.kind in _COMPUTED_KINDS else self._commit_production
            if production is None:
                return False
            changes = None if meta.derived_refresh is not None else meta.invalidated_by
            if changes is not None:
                logs_marks = ((src_log, production.logs_mark[src_log]) for src_log in production.sources)
                envs_is_changed = _changed_envs_mask(self.n_envs, self._true, logs_marks, changes, production.pending)
            else:
                envs_is_changed = production.envs_to_refresh()
            return envs_is_changed is not None and not envs_is_changed[indices_to_mask(envs_idx)].any()
        key = (array, excluded)
        is_array_fresh = self._arrays_is_fresh.get(key)
        if is_array_fresh is not None:
            return is_array_fresh()
        tracked = _tracked_entry(array)
        if tracked is None or tracked[0] is not self:
            return False
        entry = tracked[1]
        meta = self._entries[entry]
        excluded_entries = tuple(
            tracked_excluded
            for excluded_array in excluded
            if (tracked_excluded := _tracked_entry(excluded_array)) is not None
        )
        changes = None if meta.derived_refresh is not None else meta.invalidated_by
        check_key = (excluded_entries, changes)
        if meta.kind not in _COMPUTED_KINDS:

            def is_array_fresh() -> bool:
                production = self._commit_production
                if production is None:
                    return False
                check = production.checks.get(check_key)
                if check is None:
                    check = production.check(excluded_entries, changes)
                return not check()

        else:
            owners, owners_commit = self._entries_owner, self._entries_owner_commit
            commit_production = meta.commit_production
            is_scratch = meta.kind == DataKind.SCRATCH

            # Inline '_production_of' and check lookup because every substep queries this closure several times
            def is_array_fresh() -> bool:
                if owners_commit[entry] != self._n_commits:
                    production = self._commit_production
                    if production is None or is_scratch:
                        return False
                    if commit_production is not None:
                        production = commit_production
                else:
                    production = owners[entry]
                    if production is None:
                        return False
                check = production.checks.get(check_key)
                if check is None:
                    check = production.check(excluded_entries, changes)
                return not check()

        self._arrays_is_fresh[key] = is_array_fresh
        return is_array_fresh()

    def refresh(self, array: Any) -> None:
        """Refresh a derived array where it is not fresh, through the function computing it (see 'register_refresh').

        Parameters
        ----------
        array : qd.Tensor
            A derived array that a refresh computes, left as it is until the trackable tracks it.
        """
        tracked = _tracked_entry(array)
        if tracked is not None and tracked[0] is self:
            _refresh_derived(self, self._entries[tracked[1]].derived_refresh)

    def restore(self, is_modified: bool) -> None:
        """Record the restore of a state, with the derived arrays a commit delivers as they were recorded.

        The scratch arrays hold what the run before the restore left in them, until a refresh computes them anew.

        Parameters
        ----------
        is_modified : bool
            Whether the state was recorded modified since its last commit (see 'is_modified'), its derived arrays being
            neither fresh nor its last commit standing again then.
        """
        if is_modified:
            self._n_commits += 1
            self._state_total += 1
            self._commit_production = None
        else:
            self._commit_mark.update(self)
            if self._commit_production is None:
                self._commit_production = _Production()
                self._commit_production.bind({self: self._source_entries}, {self: self._commit_mark})
        # Clear state-refresh marks, version caches, and pending item writes (the restored state holds its saved flags)
        self._n_marked_state_refreshes = 0
        self._warm_starts_fresh_clock = -1
        for sr in self._state_refreshes:
            sr.is_marked = False
            sr.last_versions = None
            if sr.tracker is not None:
                sr.tracker.pull()
        for meta in self._entries[_N_FIXED_ENTRIES:]:
            if meta.warm_start is not None:
                meta.warm_start.reset(self, is_modified)
        # Scratch arrays retain values from before the restore and must be marked invalidated and written
        entries_scratch = tuple(
            entry
            for entry in range(_N_FIXED_ENTRIES, len(self._entries))
            if self._entries[entry].kind == DataKind.SCRATCH
        )
        _invalidate_entries(self, entries_scratch)
        _record(self, *entries_scratch)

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
        for change in changes or _MODIFIED_CHANGES:
            if versions[change] > clock:
                return True
        return False

    def commit(self) -> None:
        """Record that every array of the state was written and every derived one computed, in every environment.

        The derived arrays are fresh from then on, until an array they are computed from is written. The trackers of
        the geometry and of the dynamics report the commit as a change of every environment.
        """
        # Runs every substep so it updates only scalar counters, commit-cleared selections, and the shared commit mark
        clock = self._clock
        self._clock += 1
        self._n_commits += 1
        self._state_total += 1
        self._commit_clock = self._clock
        if self._warm_starts_fresh_clock == clock:
            self._warm_starts_fresh_clock = self._clock
        for counters in self._commit_counters:
            if counters.selections:
                counters.drop()
                self._selections_version += 1
        self._commit_mark.update(self)
        self._commit_mark.n_selections = 0
        if self._commit_production is None:
            self._commit_production = _Production()
            self._commit_production.bind({self: self._source_entries}, {self: self._commit_mark})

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
        changes = [int(item) for item in items if isinstance(item, StateChange)]
        entries = tuple(
            tracked[1]
            for item in items
            if not isinstance(item, StateChange)
            and (tracked := _tracked_entry(item)) is not None
            and tracked[0] is self
        )
        # Snapshot warm starts already stale before the write so environments left out stay stale
        stale_before = {
            entry for entry in entries if (ws := self._entries[entry].warm_start) is not None and ws.is_stale(self)
        }
        if changes:
            _record(self, *changes, envs_idx=envs_idx)
        if entries:
            write = self._added_writes.get(entries)
            if write is None:
                write = self._added_writes[entries] = _build_log_write(self, entries)
            _record_write(self, write, envs_idx)
            if write.entries_warm_start:
                _mark_warm_starts_fresh(self, write.entries_warm_start, envs_idx, stale_before)
            entries_derived = tuple(entry for entry in entries if self._entries[entry].kind == DataKind.DERIVED)
            if entries_derived:
                _produce(self, _ADD_PRODUCTION_KEY, {self: entries_derived}, {self: self._source_entries}, envs_idx)

    def subscribe(self, subscriber: Subscriber) -> None:
        """Register an eager subscriber, called back after the subscribers registered before it.

        Parameters
        ----------
        subscriber : Subscriber
            The subscriber, called back inside each tagged method recording a change of its categories.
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


# ------------------------------------------------------------------------------------
# ------------------------------ launches and reads ----------------------------------
# ------------------------------------------------------------------------------------

# Module-level lookup tables reaching change logs weakly so destroyed scenes and trackables are released
_TRACKED_ARRAYS: dict[Any, tuple["weakref.ref[ChangeLog]", int]] = {}
_ARRAY_READERS: dict[Any, Callable[[IndexType | None], bool]] = {}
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
    envs_idx = None
    if row_mask is not None or col_mask is not None:
        log_ref, entry = _TRACKED_ARRAYS[value]
        log = log_ref()
        envs_axis = None if log is None else log._entries[entry].envs_axis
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
    """Return a bound method as a partial on a weak proxy of its object, keeping no trackable alive."""
    if inspect.ismethod(function):
        return functools.partial(function.__func__, weakref.proxy(function.__self__))
    return function


def _bound_objects(function: Callable[..., Any]) -> tuple[Callable[..., Any], dict[str, Any]]:
    """Return the unwrapped function with objects bound via partial arguments and closure cells."""
    fn, args = inspect.unwrap(function), ()
    if isinstance(fn, functools.partial):
        fn, args = fn.func, fn.args
    objects = dict(zip(fn.__code__.co_varnames, args))
    objects.update(zip(fn.__code__.co_freevars, (cell.cell_contents for cell in fn.__closure__ or ())))
    return fn, objects


def _untrack_arrays(arrays: list[Any]) -> None:
    for array in arrays:
        _TRACKED_ARRAYS.pop(array, None)
        _ARRAY_READERS.pop(array, None)


class _RecordedStateRefreshes(NamedTuple):
    args_by_refresh: dict[Callable[..., None], tuple]
    run_replayed: Callable[[Callable[..., None], tuple], None] | None


_RECORDED_STATE_REFRESHES: ContextVar[_RecordedStateRefreshes | None] = ContextVar(
    "recorded_state_refreshes", default=None
)
_replay_depth = 0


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
    global _replay_depth
    is_replaying = run_replayed is not None
    if is_replaying:
        _replay_depth += 1
    token = _RECORDED_STATE_REFRESHES.set(_RecordedStateRefreshes(args_by_refresh, run_replayed))
    try:
        yield
    finally:
        _RECORDED_STATE_REFRESHES.reset(token)
        if is_replaying:
            _replay_depth -= 1


_refresh_depth = 0
_guard_depth = 0
_KIND_SCOPES: list[tuple[DataKind, frozenset[tuple[ChangeLog, int]] | None]] = []


@contextmanager
def _refreshing_state() -> Iterator[None]:
    global _refresh_depth
    _refresh_depth += 1
    try:
        with no_read_guard():
            yield
    finally:
        _refresh_depth -= 1


def _effective_kind(log: ChangeLog, entry: int) -> DataKind:
    for kind, entries in reversed(_KIND_SCOPES):
        if entries is None or (log, entry) in entries:
            return kind
    return log._entries[entry].kind


def _resolve_paths(
    paths: Iterable[tuple[str, ...]],
    objects: dict[str, Any],
    flat_names_used: set[str] | None = None,
) -> list[tuple[ChangeLog, int]]:
    """Return tracked arrays reached from 'objects' along 'paths', filtering dead dataclass fields when compiled."""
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
                # Inspect __dict__ directly so properties on plain objects (e.g. solvers) stay unevaluated
                value = getattr(value, "__dict__", {}).get(name)
            if value is None:
                break
            cur_path.append(name)
        pending = [(value, tuple(cur_path))]
        while pending:
            value, value_path = pending.pop()
            entry = _tracked_entry(value)
            if entry is not None:
                if (
                    flat_names_used is None
                    or not is_dataclass_root
                    or "__qd_" + "__qd_".join(value_path) in flat_names_used
                ):
                    arrays[entry] = None
            elif dataclasses.is_dataclass(value) and not isinstance(value, type):
                pending += [
                    (getattr(value, field.name), (*value_path, field.name)) for field in dataclasses.fields(value)
                ]
    return list(arrays)


def _tracked_entry(value: Any) -> tuple[ChangeLog, int] | None:
    try:
        tracked = _TRACKED_ARRAYS.get(value)
    except TypeError:
        return None
    if tracked is None:
        return None
    log = tracked[0]()
    return None if log is None else (log, tracked[1])


def _group_log_writes(pairs: Iterable[tuple[ChangeLog, int]]) -> tuple[_LogWrite, ...]:
    by_log: dict[ChangeLog, list[int]] = {}
    for log, entry in pairs:
        by_log.setdefault(log, []).append(entry)
    return tuple(_build_log_write(log, tuple(entries)) for log, entries in by_log.items())


def _collect_state_refreshes(
    pairs: Iterable[tuple[ChangeLog, int]],
) -> tuple[tuple["weakref.ref[ChangeLog]", int], ...]:
    # Store refresh indices rather than callables so module-level caches never retain closures capturing trackables
    return tuple(
        {
            (weakref.ref(log), state_refresh_idx): None
            for log, entry in pairs
            if (state_refresh_idx := log._entries[entry].state_refresh_idx) is not None
        }
    )


class _LaunchTracker:
    """The hook Quadrants calls before every launch of a forward kernel, recording what the launch reads and writes.

    It refreshes the derived arrays the launch reads, records the arrays it writes, and makes the derived ones fresh
    (see 'ChangeLog'). What a launch accesses depends on the kernel and on the structs it takes, so it is computed once
    per kernel and structs, compared by identity at each launch.
    """

    grad_checker = None
    validation = False

    def __init__(self) -> None:
        # Per kernel: (struct/array arg positions, template arg positions, cached specializations held weakly)
        self._kernels_effects: dict[Any, tuple[tuple[int, ...], tuple[int, ...], list[list[Any]]]] = {}
        self.is_suspended = False
        self.is_refreshing = False

    def clear(self) -> None:
        self._kernels_effects.clear()

    def insert(self, kernel: Any, args: tuple) -> None:
        """Track the launch of a kernel with some arguments, before it runs (the hook of the autograd tape)."""
        if self.is_suspended and not self.is_refreshing:
            return
        kernel_effects = self._kernels_effects.get(kernel)
        if kernel_effects is None:
            positions = tuple(
                i
                for i, arg in enumerate(args)
                if dataclasses.is_dataclass(arg) or isinstance(arg, (qd.Field, qd.Ndarray))
            )
            template_positions = tuple(
                i
                for i, arg_meta in enumerate(kernel.arg_metas)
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

        is_read_guarded = _IS_READ_GUARDED.get()
        if is_read_guarded and (not self.is_suspended or _refresh_depth > 0):
            for log_ref, state_refresh_idx in effect.state_refreshes:
                if (log := log_ref()) is not None:
                    _refresh_state(log, log._state_refreshes[state_refresh_idx])
        if is_read_guarded:
            for log_ref, entry in effect.reads_refreshed:
                if (log := log_ref()) is not None and _effective_kind(log, entry) == DataKind.DERIVED:
                    production = _production_of(log, entry)
                    if production is None or production.check()():
                        _refresh_derived(log, log._entries[entry].derived_refresh)
        envs_idx = None if effect.i_envs is None else args[effect.i_envs]
        # A guarded method returns None when a launch reads an array that is neither fresh nor refreshable
        if _guard_depth > 0 and _refresh_depth == 0 and is_read_guarded:
            for log_ref, entry in effect.reads_computed:
                if (log := log_ref()) is not None and not _ARRAY_READERS[log._entries[entry].arrays[0]](envs_idx):
                    raise _UnreadableArray
        if self.is_suspended and _refresh_depth == 0:
            return
        warm_start_stale = None
        for write in effect.writes:
            if write.entries_warm_start and (log := write.log()) is not None:
                if warm_start_stale is None:
                    warm_start_stale = []
                warm_start_stale.append(
                    (
                        log,
                        write.entries_warm_start,
                        {entry for entry in write.entries_warm_start if log._entries[entry].warm_start.is_stale(log)},
                    )
                )
        for write in effect.writes:
            if (log := write.log()) is not None:
                log._n_launches_records += _refresh_depth == 0
                _record_write(log, write, envs_idx)
        if warm_start_stale is not None:
            for log, entries_ws, stale_before in warm_start_stale:
                _mark_warm_starts_fresh(log, entries_ws, envs_idx, stale_before)
        if effect.production_key is not None:
            # Propagate sources from computed arrays read. Stale reads still leave outputs fresh because static
            # analysis over-approximates reads across dead branches.
            sources = {log: entries for log_ref, entries in effect.sources.items() if (log := log_ref()) is not None}
            if effect.reads_computed:
                merged: dict[ChangeLog, set[int]] | None = None
                for log_ref, entry in effect.reads_computed:
                    log = log_ref()
                    production = None if log is None else _production_of(log, entry)
                    if production is not None:
                        for source_log, source_entries in production.sources.items():
                            if sources.get(source_log) == source_entries:
                                continue
                            if merged is None:
                                merged = {k: set(v) for k, v in sources.items()}
                            merged.setdefault(source_log, set()).update(source_entries)
                if merged is not None:
                    sources = {k: tuple(sorted(v)) for k, v in merged.items()}
            logs_entries_produced = {}
            for write in effect.writes:
                entries_computed = write.entries_computed
                if entries_computed and (log := write.log()) is not None:
                    # Launches leave scratch arrays invalidated, whereas refreshes produce fresh results
                    entries_scratch = ()
                    if _refresh_depth == 0:
                        entries_scratch = tuple(
                            entry for entry in entries_computed if _effective_kind(log, entry) == DataKind.SCRATCH
                        )
                    _invalidate_entries(log, entries_scratch, envs_idx)
                    entries_produced = tuple(entry for entry in entries_computed if entry not in entries_scratch)
                    if entries_produced:
                        logs_entries_produced[log] = entries_produced
            if logs_entries_produced:
                log_owner = next(iter(logs_entries_produced))
                _produce(log_owner, effect.production_key, logs_entries_produced, sources, envs_idx)


def _template_entry(arg: Any) -> Any:
    """Store weakref-able template arguments weakly so cached launch effects never retain solver objects."""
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


def _compute_launch_effect(kernel: Any, args: tuple, positions: tuple[int, ...]) -> _LaunchEffect | None:
    names = [arg_meta.name for arg_meta in kernel.arg_metas]
    # Quadrants internal kernels move data (e.g. host copies) and read arrays as they stand
    is_moving_data = kernel.func.__module__.startswith("quadrants.")
    owner = args[0] if kernel.is_classkernel else None
    access = get_accessed_paths(kernel.func, owner)
    paths_objects = {names[i]: args[i] for i in positions}
    if owner is not None:
        paths_objects[names[0]] = owner
    # Filter dataclass fields against compiled kernel usage so dead qd.static(False) branches are ignored
    flat_names_used = None
    if not is_moving_data and any(dataclasses.is_dataclass(args[i]) for i in positions):
        key = kernel.ensure_compiled(*args)
        flat_names_used = kernel.used_py_dataclass_parameters_by_key_enforcing.get(key)
    used = _resolve_paths(access.paths_used, paths_objects, flat_names_used)
    written = set(_resolve_paths(access.paths_written, paths_objects, flat_names_used))
    if not used:
        return None
    writes = _group_log_writes(written)
    reads_computed_logs = tuple(
        (log, entry)
        for log, entry in used
        if (log, entry) not in written and log._entries[entry].kind in _COMPUTED_KINDS and not is_moving_data
    )
    reads_refreshed = tuple(
        (weakref.ref(log), entry)
        for log, entry in reads_computed_logs
        if log._entries[entry].derived_refresh is not None
    )
    state_refreshes = () if is_moving_data else _collect_state_refreshes(used)
    reads_computed = tuple((weakref.ref(log), entry) for log, entry in reads_computed_logs)
    sources_by_log: dict[ChangeLog, list[int]] = {}
    for log, entry in used:
        if log._entries[entry].is_source:
            sources_by_log.setdefault(log, []).append(entry)
    sources = {weakref.ref(log): tuple(entries) for log, entries in sources_by_log.items()}
    is_producing = any(write.entries_computed for write in writes)
    i_envs = next((i for i, name in enumerate(names) if name in ("envs_idx", "envs_mask")), None)
    return _LaunchEffect(
        writes,
        reads_computed,
        reads_refreshed,
        state_refreshes,
        sources,
        object() if is_producing else None,
        i_envs,
    )


_LAUNCH_TRACKER = _LaunchTracker()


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

    # Class context manager avoids generator allocation on the substep hot path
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
    is_model: bool
    state_refreshes: tuple[tuple["weakref.ref[ChangeLog]", int], ...]
    logs_items_params: tuple[tuple["weakref.ref[ChangeLog]", tuple[tuple[str, int], ...]], ...]


_METHODS_WRITES: list["weakref.WeakKeyDictionary[Any, _MethodWrites]"] = []


def _positional_param_indices(method: Callable[..., Any]) -> tuple[str, dict[str, int], set[str]]:
    params = list(inspect.signature(method).parameters.items())
    self_name = params[0][0]
    pos_indices = {
        name: i
        for i, (name, param) in enumerate(params[1:])
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    }
    all_names = {name for name, _ in params[1:]}
    return self_name, pos_indices, all_names


def _method_writes(
    method: Callable[..., Any], owner: Any, self_name: str, pos_indices: dict[str, int], param_names: set[str]
) -> _MethodWrites:
    written = _resolve_paths(get_accessed_paths(method, owner).paths_written, {self_name: owner})
    writes = _group_log_writes(written)
    is_model = any(log._entries[entry].kind == DataKind.INFO for log, entry in written)
    state_refreshes = _collect_state_refreshes(written)
    owner_log = (owner._solver if isinstance(owner, Entity) else owner).changelog
    logs_items_params = []
    for log in {owner_log: None, **{log: None for log, _ in written}}:
        if log._items_args:
            items_params = tuple((name, pos_indices.get(name, -1)) for name in log._items_args if name in param_names)
            logs_items_params.append((weakref.ref(log), items_params))
    return _MethodWrites(writes, is_model, state_refreshes, tuple(logs_items_params))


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
                if log._entries[entry].kind in _COMPUTED_KINDS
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
    The outermost tagged call notifies the eager subscribers once (see 'Subscriber').

    Parameters
    ----------
    method : Callable[..., Any] | None, optional
        The method, for the bare decorator '@mutates', which takes the default options. None returns the decorator
        taking the options given, '@mutates(differentiable=False)'. Defaults to None.
    differentiable : bool, optional
        Whether the inputs of the method carry a gradient. Defaults to True.
    """

    def decorator(method: Callable[..., Any]) -> Callable[..., Any]:
        self_name, pos_indices, param_names = _positional_param_indices(method)
        i_envs = pos_indices.get("envs_idx", -1)
        owners_writes: weakref.WeakKeyDictionary[Any, _MethodWrites] = weakref.WeakKeyDictionary()
        _METHODS_WRITES.append(owners_writes)

        def run_recording(self: Any, *args: Any, **kwargs: Any) -> Any:
            method_writes = owners_writes[self]
            # Zero-copy paths skip kernel launches, so refresh stale state arrays upfront before writing
            if _IS_READ_GUARDED.get():
                for log_ref, state_refresh_idx in method_writes.state_refreshes:
                    if (log := log_ref()) is not None:
                        _refresh_state(log, log._state_refreshes[state_refresh_idx])
            writes = [(log, write) for write in method_writes.writes if (log := write.log()) is not None]
            n_launches_records = [log._n_launches_records for log, _ in writes]
            owner_log = (self._solver if isinstance(self, Entity) else self).changelog
            # Track outermost mutating logs so nested tagged calls notify subscribers once on exit
            logs_outermost = []
            if not owner_log._is_mutating:
                owner_log._is_mutating = True
                owner_log._mutation_changes.clear()
                logs_outermost.append(owner_log)
            for log, _ in writes:
                if not log._is_mutating:
                    log._is_mutating = True
                    log._mutation_changes.clear()
                    logs_outermost.append(log)
            n_args = len(args)
            envs_idx = args[i_envs] if 0 <= i_envs < n_args else kwargs.get("envs_idx")
            logs_call_items = []
            for log_ref, items_params in method_writes.logs_items_params:
                if (log := log_ref()) is not None and log._is_items_recorded:
                    logs_call_items.append((log, log._call_items))
                    items = []
                    for name, i_arg in items_params:
                        val = args[i_arg] if 0 <= i_arg < n_args else kwargs.get(name)
                        if val is not None:
                            items.append((name, val))
                    log._call_items = tuple(items) or None
            try:
                result = method(self, *args, **kwargs)
                # Calls that launched no kernel writing a change log took a zero-copy view path: record declared writes
                for (log, write), n_records in zip(writes, n_launches_records):
                    if log._n_launches_records == n_records:
                        _record_write(log, write, envs_idx)
            finally:
                for log in logs_outermost:
                    log._is_mutating = False
                for log, call_items in logs_call_items:
                    log._call_items = call_items
            for log in logs_outermost:
                for subscriber in log._subscribers:
                    for changed in log._mutation_changes & subscriber.to:
                        subscriber.notify(changed, envs_idx=envs_idx)
            return result

        @functools.wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            method_writes = owners_writes.get(self)
            if method_writes is None:
                method_writes = owners_writes[self] = _method_writes(method, self, self_name, pos_indices, param_names)
            solver = self._solver if isinstance(self, Entity) else self
            if method_writes.is_model:
                if solver.is_recording:
                    if has_tracked_tensor((*args, *kwargs.values())):
                        gs.raise_exception("Gradients with respect to model parameters are not supported.")
                    # Model writes invalidate the rollout graph. Suppress recording so internal refreshes do not append
                    # nodes that the same call invalidates.
                    with torch.no_grad():
                        return run_recording(self, *args, **kwargs)
                return run_recording(self, *args, **kwargs)
            run = run_recording if method_writes.writes or solver.changelog._subscribers else method
            if solver.is_recording:
                return solver._rollout_graph.run_call(self, run, args, kwargs, differentiable=differentiable)
            result = run(self, *args, **kwargs)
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
