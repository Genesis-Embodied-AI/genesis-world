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


# The categories are handled as plain integers below the public interface, which number them from zero so that a change
# log indexes its versions by category, and each integer gives back its category for the consumers. The entry after
# them is recorded by every write of the state, whatever its category, and the tracked arrays follow, one entry each.
_ALL_CHANGES = tuple(range(len(StateChange)))
_STATE_CHANGES = tuple(StateChange)
# The categories modifying the state, a command leaving what was derived from it as it is
_MODIFIED_CHANGES = tuple(change for change in _ALL_CHANGES if change != StateChange.INPUT)
_ANY_STATE = len(StateChange)
_N_FIXED_ENTRIES = _ANY_STATE + 1
# The categories a commit changes in every environment, every array of the state being written (see 'ChangeLog.commit')
_COMMIT_CHANGES = frozenset((StateChange.GEOMETRY, StateChange.DYNAMICS, _ANY_STATE))

# The selections of environments a category keeps before counting as changed in every environment (see '_Counters')
_MAX_SELECTIONS = 32

# The kinds of the arrays a change log tracks: the state, the model and what is computed from them, the derived arrays
# and the scratch ones (see 'scoped_kind').
_COMPUTED_KINDS = (DataKind.DERIVED, DataKind.SCRATCH)
_TRACKED_KINDS = (DataKind.INFO, DataKind.STATE, *_COMPUTED_KINDS)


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
        # The categories of the changes, empty for a change of the state of no category
        self.changes = changes
        # What the changes reached, None for every environment and item (see '_Counters')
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
            [
                selection if isinstance(selection, Selection) else Selection(selection, None)
                for selection in self._selections
            ]
        )


class _Counters:
    """The changes of one category since the last one reaching every environment and item.

    A change of every environment and item stamps the counters with the clock of the change log and drops the
    selections recorded before it. Any other change appends its selection as given, which a tracker resolves on the
    device as it is read, so that a setter does no work on the device. A change naming no item, or of a category no
    tracker reporting the items follows, keeps its environments alone in place of a selection. Past a few selections,
    every environment and item counts as changed. The selections dropped are counted, so that a tracker finds where it
    left off.
    """

    __slots__ = ("all_clock", "selections", "n_dropped", "is_items_reported")

    def __init__(self) -> None:
        self.all_clock = 0
        self.selections: list[Selection | IndexType] = []
        self.n_dropped = 0
        # Whether a tracker reporting the items follows the category, whose selections hold the items then
        self.is_items_reported = False

    def drop(self) -> None:
        """Drop the selections recorded, which a change of every environment and item stands for."""
        self.n_dropped += len(self.selections)
        self.selections.clear()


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
            tracked_items = tuple((log, change) for change in _ALL_CHANGES)
        else:
            tracked_list: list[tuple[ChangeLog, int]] = []
            for item in items:
                if isinstance(item, StateChange):
                    tracked_list.append((log, int(item)))
                else:
                    tracked = _tracked_entry(item)
                    assert tracked is not None and tracked[0] in log._aggregated, (
                        "A tracker follows arrays of its change log or of those it aggregates."
                    )
                    tracked_list.append(tracked)
            tracked_items = tuple(dict.fromkeys(tracked_list))
        for item_log, change in tracked_items:
            item_log._follow((change,))
            if report_items:
                item_log._is_items_recorded = True
                item_log._counters[change].is_items_reported = True
        # Each tracked (change log, category or array entry) and whether a commit changes it (see 'ChangeLog.commit')
        self._items = tuple(
            (item_log, change, follow_commits and change in _COMMIT_CHANGES) for item_log, change in tracked_items
        )
        # The clock of the change log, and per item the number of selections recorded, dropped ones included, as
        # the tracker last pulled them (see '_Counters'), before any clock value for a tracker never pulled.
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
        if log._history.clock == seen_clock:
            return False
        has_commit_since = log._history.commit_clock > seen_clock
        return any(
            [
                item_log._versions[change] > seen_clock or (is_committed and has_commit_since)
                for item_log, change, is_committed in self._items
                if not changes or change in changes
            ]
        )

    def pull(self) -> ChangeRecord | None:
        """Return the changes since the tracker was last pulled, None if none, which it reports no more from then on."""
        log, seen_clock = self._log, self._seen_clock
        if log._history.clock == seen_clock:
            return None
        has_commit_since = log._history.commit_clock > seen_clock
        changes: list[int] = []
        # Whether the changes reached every environment and item, and the selections they reached otherwise
        is_all, selections = False, []
        for (item_log, change, is_committed), seen_n_selections in zip(self._items, self._seen_n_selections):
            is_change_all = is_committed and has_commit_since
            if not is_change_all and item_log._versions[change] <= seen_clock:
                continue
            changes.append(change)
            counters = item_log._counters[change]
            # Selections dropped before the tracker read them stand for every environment and item
            if is_change_all or counters.all_clock > seen_clock or seen_n_selections < counters.n_dropped:
                is_all = True
            elif not is_all:
                selections += counters.selections[seen_n_selections - counters.n_dropped :]
        self._seen_clock = log._history.clock
        self._seen_n_selections = tuple(
            [
                item_log._counters[change].n_dropped + len(item_log._counters[change].selections)
                for item_log, change, _ in self._items
            ]
        )
        if not changes:
            return None
        changes_state = frozenset(_STATE_CHANGES[change] for change in changes if change < _ANY_STATE)
        return ChangeRecord(changes_state, log.n_envs, None if is_all else selections, log._true)


class TrackedCache:
    """Values computed from some tracked arrays in every environment, kept until a change of the arrays.

    The values are dropped after a write of one of the arrays, a commit, or a change of a category one of them is
    invalidated by (see 'field') anywhere in the system of their change log (see 'ChangeLog.aggregate'), whatever the
    environments it reaches. A read names the environments it reads, and the values are read as None while one of the
    arrays is neither fresh nor refreshable in one of them, as a copy to the host does (see 'qd_to_torch'), so that
    whatever computes them reads the arrays as they stand. The values are kept only while the arrays are fresh in every
    environment.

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
            # A refreshable array follows every array its refresh reads, whatever its category (see 'is_fresh')
            invalidated_by = None if entry in self._log._entries_refresh else self._log._entries_invalidated_by[entry]
            changes.update(_ALL_CHANGES if invalidated_by is None else invalidated_by)
        self._changes = [StateChange(change) for change in sorted(changes)]
        self._tracker = self._log.track(*self._changes, *arrays)
        # The tracker of the categories of the system the change log joins after the values were declared, made as they
        # are first read (see 'ChangeLog.aggregate')
        self._system_tracker: Tracker | None = None
        # A commit writes every derived array, which a tracker of the arrays leaves out (see 'ChangeLog.track')
        self._seen_n_commits = self._log._history.n_commits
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
        if log._system_root is not log and (
            self._system_tracker is None or self._system_tracker._log is not log._system_root
        ):
            self._system_tracker = log._system_root.track(*self._changes)
        is_changed = self._tracker.pull() is not None or self._seen_n_commits != log._history.n_commits
        if self._system_tracker is not None and self._system_tracker.pull() is not None:
            is_changed = True
        if is_changed:
            self._values.clear()
            self._seen_n_commits = log._history.n_commits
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


def _selections_mask(
    n_envs: int, selections: Iterable[Selection | IndexType], true: torch.Tensor
) -> torch.Tensor | None:
    """Return the mask of the environments some selections reach (see '_Counters'), None for every one of them.

    The mask is of torch booleans, which the refreshes tell from indices by its dtype.
    """
    selections_envs_idx = [
        selection.envs_idx if isinstance(selection, Selection) else selection for selection in selections
    ]
    if any([envs_idx is None for envs_idx in selections_envs_idx]):
        return None
    envs_is_changed = torch.zeros(n_envs, dtype=torch.bool, device=gs.device)
    for envs_idx in selections_envs_idx:
        (envs_mask,) = indices_to_mask(envs_idx)
        # The environments are set in place, a write of a scalar through an index tensor synchronizing the device
        if not isinstance(envs_mask, torch.Tensor):
            envs_is_changed[envs_mask] = True
        elif envs_mask.dtype == torch.bool:
            envs_is_changed |= envs_mask
        else:
            envs_is_changed.index_put_((envs_mask,), true)
    return envs_is_changed


class _History:
    """The clock of some change logs, and their counts of commits, of records of the state and of launches recorded.

    The count of launches tells a tagged method whether it wrote through a launch or through zero-copy views (see
    'mutates'), for the whole system of the change logs sharing the history.
    """

    __slots__ = ("clock", "commit_clock", "n_commits", "state_total", "n_launches_records")

    def __init__(self) -> None:
        self.clock = 0
        self.commit_clock = 0
        self.n_commits = 0
        self.state_total = 0
        self.n_launches_records = 0


class _LogMark:
    """A change log as a production saw it.

    It holds the clock of the change log, its counts of commits and of records of the state (see
    'ChangeLog._history'), the number of selections of the changes of its state (see 'envs_to_refresh'), and of the
    changes of each category some consumer follows (see 'ChangeLog._envs_changed').
    """

    __slots__ = ("clock", "n_commits", "state_total", "n_selections", "n_selections_by_change", "selections_version")

    def __init__(self, log: "ChangeLog") -> None:
        self.selections_version = -1
        self.update(log)

    def update(self, log: "ChangeLog") -> None:
        history = log._history
        self.clock, self.n_commits, self.state_total = history.clock, history.n_commits, history.state_total
        # The counts of selections are read anew once the selections of the change log changed alone, the marks of a
        # system being updated at every commit of any of its change logs
        if self.selections_version != log._selections_version:
            self.selections_version = log._selections_version
            self.n_selections = len(log._counters[_ANY_STATE].selections)
            self.n_selections_by_change = tuple(
                [0 if counters is None else len(counters.selections) for counters in log._counters[:_ANY_STATE]]
            )

    def copy_from(self, other: "_LogMark") -> None:
        self.clock, self.n_commits, self.state_total = other.clock, other.n_commits, other.state_total
        self.n_selections, self.n_selections_by_change = other.n_selections, other.n_selections_by_change
        self.selections_version = other.selections_version


class _WarmStart:
    """The staleness of one warm-start array, driven strictly by the categories it is invalidated by.

    Unlike a derived array (see '_Production'), a warm start is part of the state: it stays valid in every environment
    until a change of one of its invalidating categories reaches that environment, regardless of unrelated state
    changes or the sources a writer happened to read. The changes are those of the whole system of its change log,
    which every change log of the system records into the one at its top (see 'ChangeLog.aggregate'), whose versions
    and selections the mark follows. A commit updates every environment of the state consistently, so '_sync_commit'
    advances the mark lazily from the commit mark of that change log without touching warm starts inside 'commit'.
    """

    __slots__ = ("changes", "system_log", "mark", "stale_mask", "is_all_stale", "n_commits")

    def __init__(self, changes: tuple[int, ...], log: "ChangeLog") -> None:
        self.changes = changes
        # The change log at the top of the system the mark follows, which an aggregation of the system replaces (see
        # 'ChangeLog._bind_sources')
        self.system_log = log._system_root
        self.mark = _LogMark(self.system_log)
        # Environments left stale before the last partial write, None for none, ignored when 'is_all_stale'
        self.stale_mask: torch.Tensor | None = None
        self.is_all_stale = log._commit_production is None
        if not self.is_all_stale:
            self.mark.copy_from(self.system_log._commit_mark)
        self.n_commits = log._history.n_commits

    def _sync_commit(self, log: "ChangeLog") -> None:
        if self.n_commits != log._history.n_commits:
            self.n_commits = log._history.n_commits
            self.stale_mask = None
            if log._commit_production is None:
                self.is_all_stale = True
            else:
                self.is_all_stale = False
                self.mark.copy_from(self.system_log._commit_mark)

    def is_stale(self, log: "ChangeLog") -> bool:
        self._sync_commit(log)
        if self.is_all_stale or self.stale_mask is not None:
            return True
        if log._history.clock == self.mark.clock:
            return False
        mark_clock, versions = self.mark.clock, self.system_log._versions
        return any([versions[change] > mark_clock for change in self.changes])

    def envs_stale(self, log: "ChangeLog") -> torch.Tensor | None:
        """Return the mask of stale environments, None for every environment, assuming 'is_stale' holds."""
        self._sync_commit(log)
        if self.is_all_stale:
            return None
        envs_stale = self.stale_mask
        if log._history.clock == self.mark.clock:
            return envs_stale
        mark_clock, n_selections_by_change = self.mark.clock, self.mark.n_selections_by_change
        selections = []
        for change in self.changes:
            counters = self.system_log._counters[change]
            if counters.all_clock > mark_clock:
                return None
            selections += counters.selections[n_selections_by_change[change] :]
        if not selections:
            return envs_stale
        envs_is_selected = _selections_mask(log.n_envs, selections, log._true)
        if envs_is_selected is None:
            return None
        return envs_is_selected if envs_stale is None else envs_stale | envs_is_selected

    def mark_fresh(self, log: "ChangeLog", envs_idx: IndexType | None, was_stale: bool) -> None:
        """Record that a write or a refresh populated this warm start in 'envs_idx' (None for every environment)."""
        self._sync_commit(log)
        if envs_idx is None or _refresh_depth > 0 or any([envs_idx is envs_all for envs_all in log._envs_idx_all]):
            self.is_all_stale = False
            self.stale_mask = None
        elif not was_stale:
            # No environment was stale before this write, so writing a subset leaves every environment fresh.
            self.is_all_stale = False
            self.stale_mask = None
        else:
            envs_stale = self.envs_stale(log)
            if envs_stale is None:
                envs_stale = torch.ones(log.n_envs, dtype=torch.bool, device=gs.device)
            else:
                envs_stale = envs_stale.clone()
            envs_stale &= ~_selections_mask(log.n_envs, (envs_idx,), log._true)
            # Leaving an all-False mask avoids a GPU-to-host sync on every partial write; at worst the next 'clean'
            # runs a no-op masked pass before clearing 'stale_mask' to None.
            self.is_all_stale = False
            self.stale_mask = envs_stale
        self.mark.update(self.system_log)


class _SourceSet:
    """Some sources of a change log, with the clock as their latest write left it (see 'ChangeLog._source_set')."""

    __slots__ = ("clock", "has_committed")

    def __init__(self, clock: int, has_committed: bool) -> None:
        self.clock = clock
        # Whether a commit writes one of the sources, which no clock records (see 'ChangeLog.commit')
        self.has_committed = has_committed


class _Production:
    """The derived arrays a launch, a refresh or a commit last wrote together, and the state they were computed from.

    The sources are the arrays of the state and of the model the writer read, directly or through the derived arrays it
    read. The production is fresh until a source is written again, and in the environments the writer refreshed alone
    while it left some of them pending (see 'pending').
    """

    __slots__ = ("sources", "logs_mark", "pending", "checks")

    def __init__(self) -> None:
        # The entries of the sources, by change log
        self.sources: dict[ChangeLog, tuple[int, ...]] = {}
        # Each change log as the production was made
        self.logs_mark: dict[ChangeLog, _LogMark] = {}
        # The environments to refresh that the writer skipped, None for none
        self.pending: torch.Tensor | None = None
        # The check of each selection of the sources, by excluded entries and categories (see 'check')
        self.checks: dict[tuple, Callable[[], bool]] = {}

    def bind(self, sources: dict["ChangeLog", tuple[int, ...]], logs_mark: dict["ChangeLog", _LogMark]) -> None:
        # A writer reads the same arrays from one production to the next and updates its marks in place, so the checks
        # resolved for them are kept until they differ (see 'check').
        if sources != self.sources or logs_mark is not self.logs_mark:
            self.sources, self.logs_mark = sources, logs_mark
            self.checks.clear()

    def check(
        self, excluded: tuple[tuple["ChangeLog", int], ...] = (), changes: tuple[int, ...] | None = None
    ) -> Callable[[], bool]:
        """Return the function telling whether a source changed since the production was made (see 'is_fresh').

        The writes of the excluded entries do not count, nor those of the sources outside the given categories, all of
        them counting for None. The selection of the sources, the source sets it reaches and the marks of their change
        logs are resolved once, since the structure of the change logs stays fixed between two registrations of arrays,
        so that the function reads a few counters alone.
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
                log._source_set(
                    tuple(
                        source
                        for source in sources
                        if source not in excluded_by_log.get(log, ())
                        and (changes is None or log._entries_change[source] in changes)
                    )
                ),
                self.logs_mark[log],
            )
            for log, sources in self.sources.items()
        )
        # The change logs of a system share their history (see 'ChangeLog.aggregate'), so that a production of one
        # system, the common case, reads one count of records of the state before any source set, every substep asking
        # it several times. Histories only merge, which leaves such a check valid.
        if len({id(log._history) for log, _, _ in logs_source_set_mark}) == 1:
            log_shared, _, log_mark_shared = logs_source_set_mark[0]
            source_sets_mark = tuple((source_set, log_mark) for _, source_set, log_mark in logs_source_set_mark)

            def is_changed() -> bool:
                if self.pending is not None:
                    return True
                history = log_shared._history
                if history.state_total == log_mark_shared.state_total:
                    return False
                for source_set, log_mark in source_sets_mark:
                    if source_set.clock > log_mark.clock or (
                        source_set.has_committed and history.n_commits != log_mark.n_commits
                    ):
                        return True
                return False

        else:

            def is_changed() -> bool:
                if self.pending is not None:
                    return True
                for log, source_set, log_mark in logs_source_set_mark:
                    if log._history.state_total != log_mark.state_total and (
                        source_set.clock > log_mark.clock
                        or (source_set.has_committed and log._history.n_commits != log_mark.n_commits)
                    ):
                        return True
                return False

        self.checks[key] = is_changed
        return is_changed

    def envs_to_refresh(self) -> torch.Tensor | None:
        """Return the mask of the environments to refresh, on the device, None for all of them.

        They are those where a source changed since the production was made, and those the writer left pending.
        """
        envs_to_refresh = self.pending
        for log, log_mark in self.logs_mark.items():
            if log._history.state_total == log_mark.state_total:
                continue
            counters = log._counters[_ANY_STATE]
            if log._history.commit_clock > log_mark.clock or counters.all_clock > log_mark.clock:
                return None
            selections = counters.selections[log_mark.n_selections :]
            if not selections:
                continue
            envs_is_changed = _selections_mask(log.n_envs, selections, log._true)
            if envs_is_changed is None:
                return None
            envs_to_refresh = envs_is_changed if envs_to_refresh is None else envs_to_refresh | envs_is_changed
        return envs_to_refresh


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

    Each component of a system records into a change log of its own, which the component requiring it aggregates (see
    'aggregate'). The derived arrays and the warm starts of a change log are computed from the state of its whole
    system, whose changes reach them through their productions.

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
        # The change logs this one aggregates, itself first, directly or not and without repeat, those aggregating it,
        # and the change log at the top of the system they form (see 'aggregate').
        self._aggregated: list[ChangeLog] = [self]
        self._aggregators: list[ChangeLog] = []
        self._system_root: ChangeLog = self
        # The change logs the derived arrays and the warm starts of this one are computed from, those of its system,
        # itself first (see '_bind_sources')
        self._source_logs: tuple[ChangeLog, ...] = (self,)
        # Whether a tracker reports the items a change reached, and the items the innermost tagged call writing the
        # change log names then, None for every item (see 'mutates')
        self._is_items_recorded = False
        self._call_items: tuple[tuple[str, IndexType], ...] | None = None
        # The version of each entry, the value of the clock of the change log as it last changed, which every change
        # advances, so that a production compares the versions of its sources with the clock as it was made. A commit
        # stamps its own clock alone, which stands for the versions of the categories it changes (see 'commit').
        self._versions = [0] * _N_FIXED_ENTRIES
        # The clock and the counts of commits and of records of the state, which the change logs of a system share (see
        # 'aggregate')
        self._history = _History()
        # The value the trackers set the environments some changes reached with (see 'ChangeRecord.envs')
        self._true = torch.ones((), dtype=torch.bool, device=gs.device)
        # The changes of each category some tracker follows, made with its first tracker, the arrays having none, and
        # the count of changes of their selections (see '_LogMark')
        self._counters: list[_Counters | None] = [None] * _N_FIXED_ENTRIES
        self._selections_version = 0
        self._counters[_ANY_STATE] = _Counters()
        # The counters of the categories a commit changes, whose selections it drops (see 'commit')
        self._commit_counters = [self._counters[_ANY_STATE]]
        # The eager subscribers, called back inside the outermost tagged call, whose nested tagged calls accumulate
        # their changes here.
        self._subscribers: list[Subscriber] = []
        # The function telling whether each tracked array is fresh, by array and by the arrays whose writes do not
        # count, resolved as it is first asked until the next registration (see 'is_fresh').
        self._arrays_is_fresh: dict[tuple[Any, tuple[Any, ...]], Callable[[], bool]] = {}
        self._is_mutating = False
        self._mutation_changes: set[int] = set()
        # The number of writes of the tracked arrays of the state and of the model, and of commits. A commit writes
        # every array of the state and every derived one at once, which counts in the version of each of them,
        # '_entries_is_committed' telling which (see 'commit').
        self._entries_is_committed = [False] * _N_FIXED_ENTRIES
        for change in _COMMIT_CHANGES:
            self._entries_is_committed[change] = True
        # The name, the kind and the category of each tracked array by entry, the entries of the arrays of the state and
        # of the model, and the production of each derived array with the count of commits at its write (see
        # '_production_of').
        self._entries_name: list[str | None] = [None] * _N_FIXED_ENTRIES
        self._entries_kind: list[DataKind | None] = [None] * _N_FIXED_ENTRIES
        self._entries_change: list[int | None] = [None] * _N_FIXED_ENTRIES
        self._entries_invalidated_by: list[tuple[int, ...] | None] = [None] * _N_FIXED_ENTRIES
        self._source_entries: tuple[int, ...] = ()
        self._entries_owner: list[_Production | None] = [None] * _N_FIXED_ENTRIES
        self._entries_owner_commit: list[int] = [-1] * _N_FIXED_ENTRIES
        # The source sets of the productions by their entries, and those each entry belongs to (see '_source_set')
        self._source_sets: dict[tuple[int, ...], _SourceSet] = {}
        self._entries_source_sets: list[list[_SourceSet]] = [[] for _ in range(_N_FIXED_ENTRIES)]
        # The production of every derived array as a commit leaves it, None before the first commit, depending on every
        # array of the state and of the model, and those of the derived arrays a refresh computes, depending on what the
        # refresh reads alone, by their sources (see 'register_refresh').
        self._commit_production: _Production | None = None
        self._commit_productions: dict[tuple[int, ...], _Production] = {}
        # The change log as the last commit left it, which every production of a commit shares, updated in place, and
        # the marks and the sources of the change logs of these productions (see '_bind_sources').
        self._commit_mark = _LogMark(self)
        self._commit_logs_mark: dict[ChangeLog, _LogMark] = {self: self._commit_mark}
        self._commit_sources: dict[ChangeLog, tuple[int, ...]] = {self: ()}
        self._entries_commit_production: dict[int, _Production] = {}
        # The index tensors naming every environment, which a launch over all of them takes (see '_produce')
        self._envs_idx_all = tuple(envs_idx)
        # The production of the derived arrays each launch writes, by key of the launch (see '_produce'), owned by the
        # change log so that the module-level records of the launches reach no change log but weakly.
        self._productions: dict[object, _Production] = {}
        # The refresh computing each derived array, the entries each refresh writes, and the sources and the computed
        # arrays it reads (see 'register_refresh'). Only the change log holds the refreshes, which capture the
        # trackable, so that the module-level records of the launches and the reads reach no trackable.
        self._entries_refresh: dict[int, Callable[[torch.Tensor | None], None]] = {}
        self._refresh_entries: dict[Callable[[torch.Tensor | None], None], tuple[int, ...]] = {}
        self._refreshes_sources: dict[Callable[[torch.Tensor | None], None], set[int]] = {}
        self._refreshes_reads: dict[Callable[[torch.Tensor | None], None], set[int]] = {}
        # The refresh of each array of the state it puts back, and the arrays each one writes (see 'register_refresh').
        # The change log holds them for the reason it holds the refreshes of the derived arrays.
        self._entries_state_refresh: dict[int, Callable[[torch.Tensor | None], None]] = {}
        self._state_refreshes_entries: dict[Callable[[torch.Tensor | None], None], tuple[int, ...]] = {}
        # The warm starts by entry, tracked independently of derived-array productions (see '_WarmStart'), the
        # refreshes of the arrays only a mark leaves stale, and the refreshes marked stale since they last ran (see
        # 'mark_stale')
        self._entries_warm_start: dict[int, _WarmStart] = {}
        self._state_refreshes_marked_only: list[Callable[[], None]] = []
        self._marked_state_refreshes: set[Callable[..., None]] = set()
        # The clock at which every warm start was last found fresh, -1 for none, carried over across commits (see
        # 'refresh_states')
        self._warm_starts_fresh_clock = -1
        # The versions of the categories of the arrays of each refresh only a mark leaves stale, as it last ran, whose
        # arrays hold what it left until they move (see '_refresh_state')
        self._state_refreshes_versions: dict[Callable[[], None], tuple[int, ...]] = {}
        # The refreshes of the arrays of the state of the categories given to 'mark_stale' and 'is_stale', by categories
        # (see '_state_refreshes_of')
        self._state_refreshes_by_changes: dict[tuple[StateChange, ...], set[Callable[..., None]]] = {}
        # The refreshes of the arrays of the state of the categories given to 'mark_stale', by change log of the system,
        # by categories
        self._aggregated_state_refreshes: dict[tuple[StateChange, ...], tuple[tuple[ChangeLog, set], ...]] = {}
        # The tracker of the writes each refresh of the state of the items follows (see 'register_refresh')
        self._state_refreshes_tracker: dict[Callable[[ChangeRecord], None], Tracker] = {}
        # The record of each write 'add' makes, by entries written, resolved once since a restore repeats them at every
        # reset (see '_log_write')
        self._added_writes: dict[tuple[int, ...], _LogWrite] = {}
        # The arrays the change log tracks, which leave the module-level records as it is collected, and those of each
        # entry (see 'register_arrays').
        self._arrays: list[Any] = []
        self._entries_arrays: dict[int, tuple[Any, ...]] = {}
        # The index of the arrays of each entry selecting their environment, as their fields declare it, None if none
        self._entries_envs_axis: dict[int, int | None] = {}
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
            The data of the trackable, such as 'Solver.data', whose quadrants arrays of kind INFO, DERIVED or SCRATCH
            are tracked, and those of kind STATE declaring the category of their changes or the categories they are
            invalidated by, the warm starts, gradients aside, a write of an INFO array changing the model. The other
            arrays of the state, such as the error flags, are left untracked: no refresh reads them, and what a commit
            delivers from them stays delivered after a write of them, until the next commit.
        """
        self._arrays_is_fresh.clear()
        self._added_writes.clear()
        log_ref = weakref.ref(self)
        _install_launch_tracker()
        _LAUNCH_TRACKER.clear()
        for owners_writes in _METHODS_WRITES:
            owners_writes.clear()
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
            # A write of the model changes it, unless its field places or shapes the surface (see 'StateChange')
            change = StateChange.MODEL if item.kind == DataKind.INFO and item.change is None else item.change
            self._versions.append(0)
            self._counters.append(None)
            self._entries_is_committed.append(item.kind != DataKind.INFO)
            self._entries_name.append(item.name)
            self._entries_kind.append(item.kind)
            self._entries_change.append(None if change is None else int(change))
            invalidated_by = None if item.invalidated_by is None else tuple(map(int, item.invalidated_by))
            self._entries_invalidated_by.append(invalidated_by)
            self._entries_owner.append(None)
            self._entries_owner_commit.append(-1)
            self._entries_source_sets.append([])
            # A kernel taking the array alone receives it unwrapped
            arrays = (item.array, item.array._unwrap()) if isinstance(item.array, qd.Tensor) else (item.array,)
            for array in arrays:
                _TRACKED_ARRAYS[array] = (log_ref, entry)
            self._arrays += arrays
            self._entries_arrays[entry] = arrays
            self._entries_envs_axis[entry] = item.envs_axis
        self._source_entries = tuple(
            entry
            for entry, kind in enumerate(self._entries_kind)
            if kind in (DataKind.INFO, DataKind.STATE) and self._is_source(entry)
        )
        for log in self._system_root._aggregated:
            log._bind_sources()
        self._set_readers()

    def aggregate(self, log: "ChangeLog") -> None:
        """Aggregate the change log of a component the trackable requires, which joins the system of this one.

        The categories the change log records are recorded here as well, so that the consumers of the trackable follow
        them, and committing, refreshing the state, restoring or marking this change log does the same to it. The
        derived arrays and the warm starts of both are computed from the state of the whole system (see 'is_fresh'). The
        change log runs its refreshes as this one does, unless it was given a function to run them. A change log reached
        through several requirers counts once.

        Parameters
        ----------
        log : ChangeLog
            The change log of the required component, with the same number of environments.
        """
        assert log.n_envs == self.n_envs, "A system holds one number of environments."
        if log in self._aggregated:
            return
        # The change logs aggregating this one, directly or not, aggregate the new ones as well, without repeat
        aggregators = (self, *self._aggregators)
        for aggregator in aggregators:
            aggregator._aggregated += [child for child in log._aggregated if child not in aggregator._aggregated]
        # The change logs of a system share one history, which never goes back for any of them
        root = self._system_root
        history = root._history
        for child in log._aggregated:
            child._aggregators += [aggregator for aggregator in aggregators if aggregator not in child._aggregators]
            if child._run_refresh is None:
                child._run_refresh = self._run_refresh
            if not child._envs_idx_all:
                child._envs_idx_all = self._envs_idx_all
            child._system_root = root
            child_history = child._history
            history.clock = max(history.clock, child_history.clock)
            history.commit_clock = max(history.commit_clock, child_history.commit_clock)
            history.n_commits = max(history.n_commits, child_history.n_commits)
            history.state_total = max(history.state_total, child_history.state_total)
            history.n_launches_records = max(history.n_launches_records, child_history.n_launches_records)
            child._history = history
        for system_log in root._aggregated:
            system_log._aggregated_state_refreshes.clear()
            system_log._commit_mark.update(system_log)
            system_log._bind_sources()

    def _bind_sources(self) -> None:
        """Resolve the change logs the derived arrays and the warm starts are computed from, anew as they change.

        A commit leaves the derived arrays computed from the state of every change log of the system, which they mark as
        they commit together (see 'commit').
        """
        system = self._system_root._aggregated
        self._source_logs = (self, *[log for log in system if log is not self])
        self._commit_logs_mark = {log: log._commit_mark for log in system}
        self._commit_sources = {log: log._source_entries for log in self._source_logs}
        if self._commit_production is not None:
            self._commit_production.bind(self._commit_sources, self._commit_logs_mark)
        for production in self._commit_productions.values():
            production.bind(production.sources, self._commit_logs_mark)
        # The environments an array is stale in follow the changes of the categories it is invalidated by in each of
        # them (see '_envs_changed'), the change log at the top of the system recording those of all of them for the
        # warm starts, whose marks follow it (see '_WarmStart')
        for invalidated_by in {changes for changes in self._entries_invalidated_by if changes is not None}:
            for log in self._source_logs:
                log._follow(invalidated_by)
        for entry, warm_start in self._entries_warm_start.items():
            if warm_start.system_log is not self._system_root:
                self._entries_warm_start[entry] = _WarmStart(warm_start.changes, self)
        self._arrays_is_fresh.clear()
        self._warm_starts_fresh_clock = -1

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
        entries = tuple(entry for entry in written if self._entries_kind[entry] in _COMPUTED_KINDS)
        if not entries:
            entries = tuple(entry for entry in written if self._entries_kind[entry] == DataKind.STATE)
            assert entries, "A refresh writes no tracked array."
            is_marked_only = tracker is None and all([self._entries_invalidated_by[entry] is None for entry in entries])
            if tracker is not None:
                assert tracker._log is self, "A refresh of the state of the items takes a tracker of its change log."
                assert not any(is_committed for _, _, is_committed in tracker._items), (
                    "A refresh of the state of the items follows no commit."
                )
                tracker.pull()
                self._state_refreshes_tracker[refresh] = tracker
            elif is_marked_only:
                self._state_refreshes_marked_only.append(refresh)
            log_ref, launch_tracker = weakref.ref(self), _LAUNCH_TRACKER

            # A direct read in an untracked block takes the arrays as they stand, while a refresh in that block brings
            # the arrays it reads to their valid value first
            def read(envs_idx: IndexType | None = None) -> bool:
                log = log_ref()
                if log is not None and (not launch_tracker.is_suspended or _refresh_depth > 0):
                    log._refresh_state(refresh)
                return True

            for entry in entries:
                assert entry not in self._entries_state_refresh, "Two refreshes write the same array."
                self._entries_state_refresh[entry] = refresh
                if tracker is None and not is_marked_only:
                    assert self._entries_invalidated_by[entry] is not None, (
                        "A warm start declares the categories it is invalidated by."
                    )
                    # The environments a warm start is stale in follow the changes of its categories in its system,
                    # which the change log at the top of the system records (see '_bind_sources')
                    self._entries_warm_start[entry] = _WarmStart(self._entries_invalidated_by[entry], self)
                # A copy to the host of an array only a mark leaves stale takes it as it stands, the mark ending its
                # lifetime for the launches alone (see 'mark_stale')
                if not is_marked_only:
                    for array in self._entries_arrays[entry]:
                        _ARRAY_READERS[array] = read
            self._state_refreshes_entries[refresh] = entries
            self._state_refreshes_by_changes.clear()
            self._added_writes.clear()
            for log in self._system_root._aggregated:
                log._aggregated_state_refreshes.clear()
            self._warm_starts_fresh_clock = -1
            # The launches and the tagged methods find the refresh as they are next tracked (see
            # '_LaunchTracker.insert')
            _LAUNCH_TRACKER.clear()
            for owners_writes in _METHODS_WRITES:
                owners_writes.clear()
            return
        assert tracker is None, "A refresh of derived arrays follows the arrays they are computed from."
        # A refresh of derived arrays takes its writes of the state for a normalization, so a warm start among them would
        # never be tracked, nor put back where it goes stale (see '_WarmStart')
        warm_starts = tuple(
            entry
            for entry in written
            if self._entries_kind[entry] == DataKind.STATE and self._entries_invalidated_by[entry] is not None
        )
        assert not warm_starts, (
            f"The refresh '{fn.__qualname__}' writes the derived arrays "
            f"{[self._entries_name[entry] for entry in entries]} and the warm starts "
            f"{[self._entries_name[entry] for entry in warm_starts]}: a warm start takes a refresh of its own."
        )
        self._refresh_entries[refresh] = entries
        for entry in entries:
            assert entry not in self._entries_refresh, "Two refreshes compute the same array."
            self._entries_refresh[entry] = refresh
        used = [entry for log, entry in _resolve_paths(access.paths_used, objects) if log is self]
        self._refreshes_sources[refresh] = {entry for entry in used if self._entries_kind[entry] not in _COMPUTED_KINDS}
        self._refreshes_reads[refresh] = {entry for entry in used if self._entries_kind[entry] in _COMPUTED_KINDS}
        # A derived array a refresh computes depends on the sources of the refresh, through the derived arrays it reads
        # as well, computed by the refreshes registered so far, which a commit leaves fresh until one of them is written
        # (see 'commit').
        for refresh, entries in self._refresh_entries.items():
            sources, pending, refreshes_visited = set(), [refresh], set()
            while pending:
                refresh_read = pending.pop()
                if refresh_read in refreshes_visited:
                    continue
                refreshes_visited.add(refresh_read)
                sources |= self._refreshes_sources[refresh_read]
                for entry in self._refreshes_reads[refresh_read]:
                    if entry in self._entries_refresh:
                        pending.append(self._entries_refresh[entry])
            sources = tuple(sorted(sources))
            production = self._commit_productions.get(sources)
            if production is None:
                production = self._commit_productions[sources] = _Production()
                production.bind({self: sources}, self._commit_logs_mark)
            for entry in entries:
                self._entries_commit_production[entry] = production
        self._set_readers()

    def _envs_changed(self, production: _Production, changes: tuple[int, ...]) -> torch.Tensor | None:
        """Return the mask of the environments some categories changed in since a production, None for all of them.

        It follows the changes of these categories alone, in every change log the production read, which an array
        declaring the categories it is invalidated by relies on to stay fresh in every other environment (see
        'is_fresh'), where 'envs_to_refresh' follows every change of the state.
        """
        envs_is_changed = production.pending
        selections = []
        for log in production.sources:
            log_mark = production.logs_mark[log]
            for change in changes:
                counters = log._counters[change]
                if (
                    counters is None
                    or counters.all_clock > log_mark.clock
                    or (change in _COMMIT_CHANGES and log._history.commit_clock > log_mark.clock)
                ):
                    return None
                selections += counters.selections[log_mark.n_selections_by_change[change] :]
        if not selections:
            return envs_is_changed
        envs_is_selected = _selections_mask(self.n_envs, selections, self._true)
        if envs_is_selected is None:
            return None
        return envs_is_selected if envs_is_changed is None else envs_is_changed | envs_is_selected

    def _is_source(self, entry: int) -> bool:
        """Whether a write of an array of the state or of the model counts as a change of what is derived from them.

        A command records its category alone, and an array of the state declaring the categories it is invalidated by,
        a starting point of a computation such as a warm start, records no change: both leave every derived array
        fresh.
        """
        return self._entries_change[entry] != StateChange.INPUT and (
            self._entries_kind[entry] == DataKind.INFO or self._entries_invalidated_by[entry] is None
        )

    def mark_stale(self, *items: StateChange | Any) -> None:
        """Mark some arrays of the state stale, which their refreshes bring back before their next read or write.

        The trackable marks them as their lifetime ends, whatever that lifetime means to it, and they are put back in
        every environment (see 'register_refresh'). The change logs it aggregates mark theirs as well (see 'aggregate').

        Parameters
        ----------
        *items : StateChange | qd.Tensor
            The arrays, and the categories of the arrays recording their changes in them, every array a refresh of the
            state writes if none.
        """
        # A trackable marks its arrays stale by category at every step, which looks the refreshes of its system up once
        logs_refreshes = self._aggregated_state_refreshes.get(items)
        if logs_refreshes is None:
            logs_refreshes = tuple(
                (log, refreshes) for log in self._aggregated if (refreshes := log._state_refreshes_of(items))
            )
            if all([isinstance(item, StateChange) for item in items]):
                self._aggregated_state_refreshes[items] = logs_refreshes
        for log, refreshes in logs_refreshes:
            log._marked_state_refreshes.update(refreshes)

    def is_stale(self, *items: StateChange | Any) -> bool:
        """Whether some arrays a refresh of the state writes are stale, to be put back before their next read or write.

        The arrays of the change logs it aggregates count as well (see 'aggregate').

        Parameters
        ----------
        *items : StateChange | qd.Tensor
            The arrays, and the categories of the arrays recording their changes in them, every array a refresh of the
            state writes if none.
        """
        return any(
            [
                log._is_state_refresh_stale(state_refresh)
                for log in self._aggregated
                for state_refresh in log._state_refreshes_of(items)
            ]
        )

    def _is_state_refresh_stale(self, state_refresh: Callable[..., None]) -> bool:
        """Whether one of the arrays a refresh of the state writes is stale in some environment."""
        tracker = self._state_refreshes_tracker.get(state_refresh)
        if tracker is not None:
            return tracker.is_modified()
        if state_refresh in self._marked_state_refreshes:
            return True
        if state_refresh in self._state_refreshes_marked_only:
            return False
        return any(
            [self._entries_warm_start[entry].is_stale(self) for entry in self._state_refreshes_entries[state_refresh]]
        )

    def _state_refreshes_of(self, items: tuple[StateChange | Any, ...]) -> set[Callable[..., None]]:
        """Return the refreshes of the arrays of the state and of the categories given, of every one for none."""
        # A trackable marks its arrays stale by category at every step, which looks them up once
        is_by_changes = all([isinstance(item, StateChange) for item in items])
        state_refreshes = self._state_refreshes_by_changes.get(items) if is_by_changes else None
        if state_refreshes is not None:
            return state_refreshes
        if not items:
            state_refreshes = self._state_refreshes_by_changes[items] = set(self._state_refreshes_entries) - set(
                self._state_refreshes_tracker
            )
            return state_refreshes
        changes = {int(item) for item in items if isinstance(item, StateChange)}
        arrays = [_tracked_entry(item) for item in items if not isinstance(item, StateChange)]
        entries = {entry for log, entry in [tracked or (None, None) for tracked in arrays] if log is self}
        state_refreshes = {
            state_refresh
            for entry, state_refresh in self._entries_state_refresh.items()
            if state_refresh not in self._state_refreshes_tracker
            and (entry in entries or self._entries_change[entry] in changes)
        }
        if is_by_changes:
            self._state_refreshes_by_changes[items] = state_refreshes
        return state_refreshes

    def refresh_states(self) -> None:
        """Refresh every array of the state where it is stale, for a reader whose launches go untracked.

        The change logs it aggregates put back theirs as well (see 'aggregate').
        """
        history = self._history
        for log in self._aggregated:
            # A change log whose warm starts were found fresh at this clock, with no array marked stale nor items to
            # refresh, has nothing to refresh (see '_refresh_state')
            if (
                log._warm_starts_fresh_clock == history.clock
                and not log._marked_state_refreshes
                and not log._state_refreshes_tracker
            ):
                continue
            for state_refresh in log._state_refreshes_entries:
                log._refresh_state(state_refresh)
            # Every warm start is fresh now, until any change is recorded or a partial write leaves some stale (see
            # '_refresh_state')
            log._warm_starts_fresh_clock = history.clock

    def _refresh_state(self, state_refresh: Callable[[torch.Tensor | None], None]) -> None:
        """Run a refresh of the state in the environments where one of its arrays is stale, if any."""
        entries = self._state_refreshes_entries[state_refresh]
        # The replay of a recorded operation runs the refreshes of the state the operation ran, in the same
        # environments, whatever the change log tells of the state the replay restored (see 'recorded_state_refreshes')
        recorded_state_refreshes = _RECORDED_STATE_REFRESHES.get()
        if recorded_state_refreshes is not None and recorded_state_refreshes.run_replayed is not None:
            # The block ran each refresh of the state once at most (see 'refresh_states'), which its replay runs as many
            # times
            refresh_args = recorded_state_refreshes.args_by_refresh.pop(state_refresh, None)
            if refresh_args is not None:
                with _refreshing_state():
                    recorded_state_refreshes.run_replayed(state_refresh, refresh_args)
            return
        tracker = self._state_refreshes_tracker.get(state_refresh)
        if tracker is not None:
            # A refresh of the state of the items takes what the writes since it last ran reached in place of the
            # environments
            envs_to_put_back = tracker.pull()
            if envs_to_put_back is None:
                return
        elif state_refresh in self._marked_state_refreshes:
            # An array marked stale is put back in every environment, unless nothing wrote it since the refresh ran
            self._marked_state_refreshes.discard(state_refresh)
            if state_refresh in self._state_refreshes_marked_only:
                versions = tuple([self._versions[self._entries_change[entry]] for entry in entries])
                if self._state_refreshes_versions.get(state_refresh) == versions:
                    return
                self._state_refreshes_versions[state_refresh] = versions
            envs_to_put_back = None
        elif state_refresh in self._state_refreshes_marked_only:
            return
        elif self._warm_starts_fresh_clock == self._history.clock:
            return
        else:
            # The warm starts are put back in the environments the changes of their categories reached
            envs_to_put_back, is_stale = None, False
            for entry in entries:
                ws = self._entries_warm_start[entry]
                if ws.is_stale(self):
                    envs_is_changed = ws.envs_stale(self)
                    if envs_is_changed is None:
                        is_stale, envs_to_put_back = True, None
                        break
                    envs_to_put_back = envs_is_changed if not is_stale else envs_to_put_back | envs_is_changed
                    is_stale = True
            if not is_stale:
                return
        # A launch another tape records is reversed by the autodiff of its kernel, which takes every environment (see
        # '_refresh'), and the mask is computed on the torch stream, which Metal does not share with the kernels.
        is_mask = isinstance(envs_to_put_back, torch.Tensor)
        if (
            is_mask
            and recorded_state_refreshes is None
            and impl.get_runtime().target_tape not in (None, _LAUNCH_TRACKER)
        ):
            envs_to_put_back, is_mask = None, False
        if is_mask and gs.backend == gs.metal:
            torch.mps.synchronize()
        with _refreshing_state():
            # A refresh of the state of the arrays only a mark leaves stale puts them back in every environment
            refresh_args = () if state_refresh in self._state_refreshes_marked_only else (envs_to_put_back,)
            if recorded_state_refreshes is not None:
                recorded_state_refreshes.args_by_refresh[state_refresh] = (
                    (envs_to_put_back.clone(),) if is_mask else refresh_args
                )
                state_refresh(*refresh_args)
            elif self._run_refresh is None:
                state_refresh(*refresh_args)
            else:
                self._run_refresh(lambda envs_idx: state_refresh(*refresh_args), None)
        # The warm starts are as valid in every environment as computed from the state as it stands
        if tracker is None and state_refresh not in self._state_refreshes_marked_only:
            self._mark_warm_starts_fresh(entries, None, ())

    def _mark_warm_starts_fresh(
        self, entries: tuple[int, ...], envs_idx: IndexType | None, stale_before: set[int] | tuple[int, ...]
    ) -> None:
        """Mark warm-start entries fresh in 'envs_idx' (None for all), preserving staleness outside 'envs_idx'."""
        for entry in entries:
            ws = self._entries_warm_start[entry]
            ws.mark_fresh(self, envs_idx, entry in stale_before)
            if ws.stale_mask is not None or ws.is_all_stale:
                self._warm_starts_fresh_clock = -1

    def _set_readers(self) -> None:
        """Resolve the reader of every derived and scratch array, anew at each registration of arrays or refreshes."""
        for entry, arrays in self._entries_arrays.items():
            if self._entries_kind[entry] in _COMPUTED_KINDS:
                read = self._reader(entry)
                for array in arrays:
                    _ARRAY_READERS[array] = read

    def _reader(self, entry: int) -> Callable[[IndexType | None], bool]:
        """Return the function a read of a derived or scratch array calls first (see '_ARRAY_READERS').

        It refreshes the array if it is not fresh and a refresh of its trackable computes it, and tells whether the read
        goes on, which it does for a refreshable array alone: fresh in the environments read, or computed by a refresh.
        A read within a block of untracked launches finds the arrays as the block left them (see 'untracked_launches').
        """
        log_ref, launch_tracker, array = weakref.ref(self), _LAUNCH_TRACKER, self._entries_arrays[entry][0]
        is_scratch = self._entries_kind[entry] == DataKind.SCRATCH
        has_refresh = entry in self._entries_refresh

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
                if production is None or production.check()():
                    log._refresh(log._entries_refresh[entry])
                return True
            return log.is_fresh(array, envs_idx=envs_idx)

        return read

    def _source_set(self, sources: tuple[int, ...]) -> _SourceSet:
        """Return the source set of some sources, made on its first request and kept up to date by every write since."""
        source_set = self._source_sets.get(sources)
        if source_set is None:
            source_set = self._source_sets[sources] = _SourceSet(
                max([self._versions[source] for source in sources], default=0),
                any([self._entries_is_committed[source] for source in sources]),
            )
            for source in sources:
                self._entries_source_sets[source].append(source_set)
        return source_set

    def _production_of(self, entry: int) -> _Production | None:
        """Return the production that last wrote a derived or scratch array, None if none did.

        A commit leaves no scratch array fresh, whatever was written in them.
        """
        if self._entries_owner_commit[entry] != self._history.n_commits:
            if self._commit_production is None or self._entries_kind[entry] == DataKind.SCRATCH:
                return None
            return self._entries_commit_production.get(entry, self._commit_production)
        return self._entries_owner[entry]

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
            if tracked is None:
                return False
            # An array of a change log this one aggregates is fresh as that change log tells
            if tracked[0] is not self:
                return tracked[0] in self._aggregated and tracked[0].is_fresh(
                    array, excluded=excluded, envs_idx=envs_idx
                )
            entry = tracked[1]
            if self._entries_kind[entry] in _COMPUTED_KINDS:
                production = self._production_of(entry)
            else:
                production = self._commit_production
            if production is None:
                return False
            changes = None if entry in self._entries_refresh else self._entries_invalidated_by[entry]
            if changes is not None:
                envs_is_changed = self._envs_changed(production, changes)
            else:
                envs_is_changed = production.envs_to_refresh()
            return envs_is_changed is not None and not envs_is_changed[indices_to_mask(envs_idx)].any()
        key = (array, excluded)
        is_array_fresh = self._arrays_is_fresh.get(key)
        if is_array_fresh is not None:
            return is_array_fresh()
        tracked = _tracked_entry(array)
        if tracked is None:
            return False
        if tracked[0] is not self:
            return tracked[0] in self._aggregated and tracked[0].is_fresh(array, excluded=excluded)
        entry = tracked[1]
        excluded_entries = tuple(_tracked_entry(excluded_array) for excluded_array in excluded)
        changes = None if entry in self._entries_refresh else self._entries_invalidated_by[entry]
        owners, owners_commit = self._entries_owner, self._entries_owner_commit
        commit_production = self._entries_commit_production.get(entry)
        is_scratch = self._entries_kind[entry] == DataKind.SCRATCH
        if self._entries_kind[entry] not in _COMPUTED_KINDS:

            def is_array_fresh() -> bool:
                production = self._commit_production
                return production is not None and not production.check(excluded_entries, changes)()

        else:
            # The function inlines '_production_of' and the lookup of the cached check of the production, since a
            # substep asks it several times.
            def is_array_fresh() -> bool:
                if owners_commit[entry] != self._history.n_commits:
                    production = self._commit_production
                    if production is None or is_scratch:
                        return False
                    if commit_production is not None:
                        production = commit_production
                else:
                    production = owners[entry]
                    if production is None:
                        return False
                check = production.checks.get((excluded_entries, changes))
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
        if tracked is not None and tracked[0] in self._aggregated:
            tracked[0]._refresh(tracked[0]._entries_refresh[tracked[1]])

    def _refresh(self, refresh: Callable[[torch.Tensor | None], None]) -> None:
        global _refresh_depth
        envs_to_refresh, is_refreshing = None, False
        # The scratch arrays the refresh writes along the way count only where a block makes them derived
        entries = [
            entry for entry in self._refresh_entries[refresh] if _effective_kind(self, entry) == DataKind.DERIVED
        ]
        for production in {self._production_of(entry) for entry in entries}:
            if production is None:
                is_refreshing, envs_to_refresh = True, None
                break
            if production.check()():
                envs_is_changed = production.envs_to_refresh()
                if envs_is_changed is None:
                    is_refreshing, envs_to_refresh = True, None
                    break
                envs_to_refresh = envs_is_changed if not is_refreshing else envs_to_refresh | envs_is_changed
                is_refreshing = True
        if not is_refreshing:
            return
        # A launch another tape records, such as the recorder of a differentiable rollout, is reversed by the autodiff
        # of its kernel, which only the kernels running over every environment allow.
        if impl.get_runtime().target_tape not in (None, _LAUNCH_TRACKER):
            envs_to_refresh = None
        # The mask is computed on the torch stream, which Metal does not share with the kernels reading it
        if envs_to_refresh is not None and gs.backend == gs.metal:
            torch.mps.synchronize()
        # The productions the refresh makes leave no environment pending, since it refreshes every one of them it must
        _refresh_depth += 1
        try:
            if self._run_refresh is None:
                refresh(envs_to_refresh)
            else:
                self._run_refresh(refresh, envs_to_refresh)
        finally:
            _refresh_depth -= 1

    def _produce(
        self,
        production_key: object,
        logs_entries: dict["ChangeLog", tuple[int, ...]],
        sources: dict["ChangeLog", tuple[int, ...]],
        envs_idx: IndexType | None,
    ) -> None:
        """Make derived arrays fresh in some environments, all of them for None, as computed from some sources.

        The production is the one of the given key, that of a launch, made on its first use. It is one for the arrays
        of every change log written together, such as those of a system, whose bookkeeping it does once.
        """
        production = self._productions.get(production_key)
        if production is None:
            production = self._productions[production_key] = _Production()
        if envs_idx is None or _refresh_depth > 0 or any([envs_idx is envs_all for envs_all in self._envs_idx_all]):
            production.pending = None
        else:
            # The environments left out stay to refresh if they were, whichever production they came from. They are
            # accounted for on the host first, which spares the device any work where none was.
            envs_to_refresh, is_all = None, False
            previous_productions = {
                log._production_of(entry) for log, entries in logs_entries.items() for entry in entries
            }
            for previous in previous_productions:
                if previous is None:
                    is_all = True
                    break
                if previous.check()():
                    envs_is_changed = previous.envs_to_refresh()
                    if envs_is_changed is None:
                        is_all = True
                        break
                    envs_to_refresh = envs_is_changed if envs_to_refresh is None else envs_to_refresh | envs_is_changed
            if is_all or envs_to_refresh is not None:
                envs_is_kept = ~_selections_mask(self.n_envs, (envs_idx,), self._true)
                envs_to_refresh = envs_is_kept if is_all else envs_to_refresh & envs_is_kept
            production.pending = envs_to_refresh
        # The marks of a production are updated in place, which keeps its checks resolved (see '_Production.bind')
        logs_mark = production.logs_mark
        if logs_mark.keys() == sources.keys():
            for log, log_mark in logs_mark.items():
                log_mark.update(log)
        else:
            logs_mark = {log: _LogMark(log) for log in sources}
        production.bind(sources, logs_mark)
        for log, entries in logs_entries.items():
            n_commits = log._history.n_commits
            for entry in entries:
                log._entries_owner[entry] = production
                log._entries_owner_commit[entry] = n_commits

    def restore(self, is_modified: bool) -> None:
        """Record the restore of a state, with the derived arrays a commit delivers as they were recorded.

        The scratch arrays hold what the run before the restore left in them, until a refresh computes them anew.

        The change logs it aggregates record the restore of theirs as well (see 'aggregate').

        Parameters
        ----------
        is_modified : bool
            Whether the state was recorded modified since its last commit (see 'is_modified'), its derived arrays being
            neither fresh nor its last commit standing again then.
        """
        if is_modified:
            self._history.n_commits += 1
            self._history.state_total += 1
        for log in self._aggregated:
            # The arrays a refresh of the state writes are stale as the state restored says, which its owner marks again
            # (see 'mark_stale')
            log._marked_state_refreshes.clear()
            # The arrays restored hold the values of the state recorded, whatever the refreshes of the state last left
            # in them
            log._warm_starts_fresh_clock = -1
            log._state_refreshes_versions.clear()
            if is_modified:
                log._commit_production = None
            else:
                log._mark_committed()
            # The warm starts restored are as valid as the state recorded: stale everywhere if it was recorded
            # modified, else as fresh as at its commit, whose mark the change log at the top of the system updated first
            for ws in log._entries_warm_start.values():
                ws.n_commits = self._history.n_commits
                ws.stale_mask = None
                ws.is_all_stale = is_modified
                if not is_modified:
                    ws.mark.copy_from(log._system_root._commit_mark)
            # A scratch array holds what the run before the restore left in it, such as the mass matrix of a sleeping
            # tree, which a tracker of the array reports as a write.
            entries_scratch = tuple(entry for entry, kind in enumerate(log._entries_kind) if kind == DataKind.SCRATCH)
            log._invalidate_entries(entries_scratch)
            log._record(*entries_scratch)
        # The restored state already holds its items as saved (including any hibernation flags), so item-tracking state
        # refreshes drop pre-restore writes and the writes made by the restore itself.
        for log in self._aggregated:
            for tracker in log._state_refreshes_tracker.values():
                tracker.pull()

    def _invalidate_entries(self, entries: tuple[int, ...], envs_idx: IndexType | None = None) -> None:
        """Leave some computed arrays in need of a refresh in some environments, until a refresh or a commit.

        The environments are all of them for None, and the others keep the arrays as fresh as they were, those of an
        array without environments being written whole.
        """
        # A step launches its kernels over every environment, which this plain loop serves at no extra cost
        if envs_idx is None or any([envs_idx is envs_all for envs_all in self._envs_idx_all]):
            for entry in entries:
                self._entries_owner[entry] = None
                self._entries_owner_commit[entry] = self._history.n_commits
            return
        # Each array takes a copy of the production it came from, pending in the environments given as well, which
        # leaves that production as it was for the other arrays it wrote. The marks are copied, since a production
        # updates its own in place as it is made anew (see '_produce').
        productions: dict[_Production, _Production] = {}
        for entry in entries:
            production = None
            if self._entries_envs_axis[entry] is not None:
                production = self._production_of(entry)
            if production is not None:
                previous, production = production, productions.get(production)
                if production is None:
                    production = productions[previous] = _Production()
                    production.bind(
                        previous.sources, {log: copy.copy(mark) for log, mark in previous.logs_mark.items()}
                    )
                    production.pending = _selections_mask(self.n_envs, (envs_idx,), self._true)
                    if previous.pending is not None:
                        production.pending |= previous.pending
            self._entries_owner[entry] = production
            self._entries_owner_commit[entry] = self._history.n_commits

    @property
    def is_committed(self) -> bool:
        """Whether nothing was recorded since the last commit, which leaves every derived array fresh."""
        return self._history.clock == self._history.commit_clock and self._commit_production is not None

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
        the geometry and of the dynamics report the commit as a change of every environment. The change logs it
        aggregates commit with it (see 'aggregate').
        """
        # A step commits at every substep, so the commit writes the fields of the change logs alone, the history they
        # share once. Its clock stands for the versions of the categories it changes, read by the trackers, and the
        # selections of these categories are dropped, which leaves its marks with none.
        history = self._history
        clock = history.clock
        history.clock += 1
        history.n_commits += 1
        history.state_total += 1
        history.commit_clock = history.clock
        for log in self._aggregated:
            # A commit leaves the warm starts as fresh as it found them (see 'refresh_states')
            if log._warm_starts_fresh_clock == clock:
                log._warm_starts_fresh_clock = history.clock
            for counters in log._commit_counters:
                if counters.selections:
                    counters.drop()
                    log._selections_version += 1
            log._commit_mark.update(log)
            log._commit_mark.n_selections = 0
            # A restore of a state recorded modified drops the production of the commit (see 'restore')
            if log._commit_production is None:
                log._mark_committed()

    def _mark_committed(self) -> None:
        self._commit_mark.update(self)
        # The productions of a commit share its marks of the change logs, fixing their sources (see 'register_refresh').
        # The change logs of a system commit together from the same sources and marks, which one production stands for.
        if self._commit_production is None:
            root = self._system_root
            production = None if root is self else root._commit_production
            if production is None:
                production = _Production()
                production.bind(self._commit_sources, self._commit_logs_mark)
            self._commit_production = production

    def add(self, *items: StateChange | Any, envs_idx: IndexType | None = None) -> None:
        """Record changes of some categories and writes of some tracked arrays outside any tagged method or launch.

        It records a change of a component that holds no tracked array, such as the parameters of a sensor, and a write
        through a view or a restore, which no launch records. The derived arrays written are fresh in the environments
        written, as computed from the state. The arrays of the change logs it aggregates are recorded in theirs.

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
        logs_entries: dict[ChangeLog, list[int]] = {}
        for tracked in [_tracked_entry(item) for item in items if not isinstance(item, StateChange)]:
            if tracked is not None and tracked[0] in self._aggregated:
                logs_entries.setdefault(tracked[0], []).append(tracked[1])
        # The warm starts written that were stale before, which stay stale in the environments the write leaves out
        logs_stale_before = {
            log: {
                entry
                for entry in entries
                if entry in log._entries_warm_start and log._entries_warm_start[entry].is_stale(log)
            }
            for log, entries in logs_entries.items()
        }
        if changes:
            self._record(*changes, envs_idx=envs_idx)
        # Every write is recorded before the derived arrays written are made fresh, as computed from the state written
        for log, entries in logs_entries.items():
            entries = tuple(entries)
            write = log._added_writes.get(entries)
            if write is None:
                write = log._added_writes[entries] = log._log_write(entries)
            log._record_write(write, envs_idx=envs_idx)
        logs_entries_derived = {}
        for log, entries in logs_entries.items():
            entries_warm_start = tuple(entry for entry in entries if entry in log._entries_warm_start)
            if entries_warm_start:
                log._mark_warm_starts_fresh(entries_warm_start, envs_idx, logs_stale_before[log])
            entries_derived = tuple(entry for entry in entries if log._entries_kind[entry] == DataKind.DERIVED)
            if entries_derived:
                logs_entries_derived[log] = entries_derived
        if logs_entries_derived:
            self._produce(_ADD_PRODUCTION_KEY, logs_entries_derived, self._commit_sources, envs_idx)

    def _log_write(self, entries: tuple[int, ...]) -> "_LogWrite":
        """Return the record of a write of some tracked arrays, which resolves once what such a write records."""
        entries_kind, entries_change = self._entries_kind, self._entries_change
        entries_state = tuple(entry for entry in entries if entries_kind[entry] not in _COMPUTED_KINDS)
        changes = {entries_change[entry] for entry in entries_state if entries_change[entry] is not None}
        entries_sources = tuple(entry for entry in entries_state if self._is_source(entry))
        if entries_sources:
            changes.add(_ANY_STATE)
        entries_computed = tuple(entry for entry in entries if entries_kind[entry] in _COMPUTED_KINDS)
        entries_warm_start = tuple(entry for entry in entries_state if entry in self._entries_warm_start)
        return _LogWrite(
            weakref.ref(self),
            entries,
            entries_computed,
            entries_warm_start,
            tuple(changes),
            entries_sources,
            _WriteSourceSets(),
        )

    def _record_write(self, write: "_LogWrite", envs_idx: IndexType | None) -> None:
        """Bump the versions of the arrays a write reaches and record the categories of those of the state and model.

        A refresh writes the state only to normalize it, such as the quaternions of the configuration, which counts as
        no change of it.
        """
        if _refresh_depth > 0:
            entries, changes = write.entries_computed, ()
        else:
            entries, changes = write.entries, write.changes
        if not entries:
            return
        if changes:
            self._history.state_total += 1
        self._record(*changes, *entries, envs_idx=envs_idx)
        if changes:
            write_source_sets = write.source_sets
            if write_source_sets.n_source_sets != len(self._source_sets):
                write_source_sets.n_source_sets = len(self._source_sets)
                write_source_sets.source_sets = tuple(
                    source_set for entry in write.entries_sources for source_set in self._entries_source_sets[entry]
                )
            clock = self._history.clock
            for source_set in write_source_sets.source_sets:
                source_set.clock = clock

    def _record_local(self, changes: Iterable[int], envs_idx: IndexType | None, clock: int) -> None:
        """Record a change into this change log alone at the given clock."""
        for change in changes:
            self._versions[change] = clock
        # The categories a tagged method changed, which its outermost call notifies to the subscribers (see 'mutates')
        if self._is_mutating:
            self._mutation_changes.update([change for change in changes if change < _ANY_STATE])
        items = self._call_items
        items_selection = None if items is None else Selection(envs_idx, items)
        for change in changes:
            counters = self._counters[change]
            if counters is None:
                continue
            self._selections_version += 1
            # A category no tracker reporting the items follows keeps the environments alone
            selection = items_selection if counters.is_items_reported else None
            if (envs_idx is None and selection is None) or len(counters.selections) >= _MAX_SELECTIONS:
                counters.all_clock = clock
                counters.drop()
            else:
                counters.selections.append(envs_idx if selection is None else selection)

    def _record(self, *changes: int, envs_idx: IndexType | None = None) -> None:
        """Record a change of some categories and tracked arrays in some environments, all of them for None.

        The change reaches the items the innermost tagged call running names (see 'mutates'). A category no tracker
        follows only bumps its version, its environments and items left unresolved.
        """
        self._history.clock += 1
        clock = self._history.clock
        # A launch over every environment takes their indices, without repeat once sanitized, which name them all as
        # None does.
        if isinstance(envs_idx, torch.Tensor) and envs_idx.dtype != torch.bool and envs_idx.numel() == self.n_envs:
            envs_idx = None
        self._record_local(changes, envs_idx, clock)
        # The change logs aggregating this one record its categories as well, its arrays being its own (see 'aggregate')
        if self._aggregators:
            changes_fixed = [change for change in changes if change < _N_FIXED_ENTRIES]
            if changes_fixed:
                for log in self._aggregators:
                    log._record_local(changes_fixed, envs_idx, clock)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- consumers --------------------------------------
    # ------------------------------------------------------------------------------------

    def subscribe(self, subscriber: "Subscriber") -> None:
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

    def _follow(self, changes: Iterable[int]) -> None:
        """Keep the environments the changes of some categories and arrays reach, which a commit drops for its own."""
        for change in changes:
            if self._counters[change] is None:
                self._counters[change] = _Counters()
                if change in _COMMIT_CHANGES:
                    self._commit_counters.append(self._counters[change])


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

    # The changes of the state of the trackable, made as it builds
    changelog: ChangeLog | None = None

    __eq__ = object.__eq__
    __hash__ = object.__hash__


# ------------------------------------------------------------------------------------
# ------------------------------ launches and reads ----------------------------------
# ------------------------------------------------------------------------------------

# The change log and the entry of each tracked array, as long as its change log lives, a plain dictionary being the
# fastest lookup of the read hook. The module-level records reach the change logs weakly, since a change log reaches its
# trackable and what it holds through its subscribers.
_TRACKED_ARRAYS: dict[Any, tuple["weakref.ref[ChangeLog]", int]] = {}

# The function each read of a derived or scratch array calls first, which refreshes it if a refresh of its trackable
# computes it and tells whether the read of some environments goes on, resolved once per array (see
# 'ChangeLog._reader'). It reaches its change log weakly, as the record above does.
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
        envs_axis = None if log is None else log._entries_envs_axis[entry]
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


# The key of the production of the derived arrays an addition writes (see 'ChangeLog.add'), one per change log
_ADD_PRODUCTION_KEY = object()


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

# The kinds the blocks running give to some computed arrays, innermost last, each with the entries it names by change
# log, None naming every computed array (see 'scoped_kind').
_KIND_SCOPES: list[tuple[DataKind, frozenset[tuple["ChangeLog", int]] | None]] = []


def _effective_kind(log: "ChangeLog", entry: int) -> DataKind:
    """Return the kind of a computed array, as the innermost block naming it gives it, else as declared."""
    for kind, entries in reversed(_KIND_SCOPES):
        if entries is None or (log, entry) in entries:
            return kind
    return log._entries_kind[entry]


def _resolve_paths(
    paths: Iterable[tuple[str, ...]],
    objects: dict[str, Any],
    flat_names_used: set[str] | None = None,
) -> list[tuple[ChangeLog, int]]:
    """Return the tracked arrays some paths reach from the objects their first names stand for.

    A path ending on a struct reaches every array of it, and the names past an array are those of its elements. When
    'flat_names_used' is given from a compiled kernel, dataclass fields absent from it are omitted so dead static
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


class _WriteSourceSets:
    """The source sets the sources of a write belong to, with the number of source sets of the change log they were
    resolved at, which grows as productions ask for new ones (see 'ChangeLog._source_set')."""

    __slots__ = ("n_source_sets", "source_sets")

    def __init__(self) -> None:
        self.n_source_sets = -1
        self.source_sets: tuple[_SourceSet, ...] = ()


class _LogWrite(NamedTuple):
    """The arrays of one change log a launch or a tagged method may write, resolved once into what a write records."""

    log: "weakref.ref[ChangeLog]"
    entries: tuple[int, ...]
    entries_computed: tuple[int, ...]
    """The derived and scratch arrays among them."""
    entries_warm_start: tuple[int, ...]
    """The warm starts among them, which a launch writing them computes as it does a derived array."""
    changes: tuple[int, ...]
    """The categories a write of the sources records, every change of the state included."""
    entries_sources: tuple[int, ...]
    """The arrays of the state and of the model among them."""
    source_sets: _WriteSourceSets


class _LaunchEffect(NamedTuple):
    """What a launch of a kernel on given structs reads and writes among the tracked arrays."""

    writes: tuple[_LogWrite, ...]
    # The derived and scratch arrays the launch reads without writing them, and those a refresh computes with it
    reads_computed: tuple[tuple["weakref.ref[ChangeLog]", int], ...]
    reads_refreshed: tuple[tuple["weakref.ref[ChangeLog]", int], ...]
    # The refreshes of the arrays of the state the launch reads or writes, which it runs first (see 'register_refresh')
    state_refreshes: tuple[tuple["weakref.ref[ChangeLog]", Callable[[torch.Tensor | None], None]], ...]
    # The arrays of the state and of the model the launch reads, by change log
    sources: dict["weakref.ref[ChangeLog]", tuple[int, ...]]
    # The key of the production of the computed arrays the launch writes (see 'ChangeLog._produce'), and the position
    # of its argument selecting the environments, 'envs_idx' or the mask 'envs_mask'.
    production_key: object | None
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
        """Forget the effects computed, which a registration of arrays makes out of date."""
        self._kernels_effects.clear()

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

        # A launch within a block lifting the read guard reads the arrays as they stand (see 'no_read_guard')
        is_read_guarded = _IS_READ_GUARDED.get()
        # A stale array of the state is refreshed before a launch reads it, as a derived array (see 'register_refresh').
        # An untracked block leaves it to its reader (see 'refresh_states'), save for the launches of a refresh, which
        # read their inputs at their valid value.
        if is_read_guarded and (not self.is_suspended or _refresh_depth > 0):
            for log_ref, state_refresh in effect.state_refreshes:
                log = log_ref()
                if log is not None:
                    log._refresh_state(state_refresh)
        if is_read_guarded:
            for log_ref, entry in effect.reads_refreshed:
                log = log_ref()
                if log is not None and _effective_kind(log, entry) == DataKind.DERIVED:
                    production = log._production_of(entry)
                    if production is None or production.check()():
                        log._refresh(log._entries_refresh[entry])
        envs_idx = None if effect.i_envs is None else args[effect.i_envs]
        # A guarded method returns None in place of a launch reading what no refresh can compute in the environments it
        # runs over (see 'guard_reads')
        if _guard_depth > 0 and _refresh_depth == 0 and is_read_guarded:
            for log_ref, entry in effect.reads_computed:
                log = log_ref()
                if log is not None and not _ARRAY_READERS[log._entries_arrays[entry][0]](envs_idx):
                    raise _UnreadableArray
        # The launches of a refresh are tracked whatever the block running it
        if self.is_suspended and _refresh_depth == 0:
            return
        warm_start_stale = None
        for write in effect.writes:
            if write.entries_warm_start:
                log = write.log()
                if log is not None:
                    if warm_start_stale is None:
                        warm_start_stale = {}
                    warm_start_stale[log] = (
                        write.entries_warm_start,
                        {entry for entry in write.entries_warm_start if log._entries_warm_start[entry].is_stale(log)},
                    )
        for write in effect.writes:
            log = write.log()
            if log is not None:
                # A refresh the call triggers writes no array the call itself does
                log._history.n_launches_records += _refresh_depth == 0
                log._record_write(write, envs_idx)
        if warm_start_stale is not None:
            for log, (entries_ws, stale_before) in warm_start_stale.items():
                log._mark_warm_starts_fresh(entries_ws, envs_idx, stale_before)
        if effect.production_key is not None:
            # The sources of the computed arrays read are sources of the arrays computed from them. An array read while
            # it is not fresh leaves them fresh all the same, since the analysis may report reads a static branch never
            # makes (see 'get_accessed_paths'), of arrays only a commit delivers in practice.
            sources = {log_ref(): entries for log_ref, entries in effect.sources.items() if log_ref() is not None}
            for log_ref, entry in effect.reads_computed:
                log = log_ref()
                production = None if log is None else log._production_of(entry)
                if production is not None:
                    for source_log, source_entries in production.sources.items():
                        sources[source_log] = tuple(sorted(set(sources.get(source_log, ())) | set(source_entries)))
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
                log_owner._produce(effect.production_key, logs_entries_produced, sources, envs_idx)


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


def _compute_launch_effect(kernel: Any, args: tuple, positions: tuple[int, ...]) -> _LaunchEffect | None:
    """Return what a launch of a kernel reads and writes among the tracked arrays, None if it reaches none of them."""
    names = [arg_meta.name for arg_meta in kernel.arg_metas]
    # A kernel of Quadrants itself moves data, such as the copy of an array to the host, which reads it as it stands
    is_moving_data = kernel.func.__module__.startswith("quadrants.")
    owner = args[0] if kernel.is_classkernel else None
    access = get_accessed_paths(kernel.func, owner)
    paths_objects = {names[i]: args[i] for i in positions}
    if owner is not None:
        paths_objects[names[0]] = owner
    # Filter dataclass fields against the compiled kernel's used parameter set so dead qd.static(False) branches do not
    # register spurious reads, writes, or refreshes of the state.
    flat_names_used = None
    if not is_moving_data and any([dataclasses.is_dataclass(args[i]) for i in positions]):
        key = kernel.ensure_compiled(*args)
        flat_names_used = kernel.used_py_dataclass_parameters_by_key_enforcing.get(key)
    used = _resolve_paths(access.paths_used, paths_objects, flat_names_used)
    written = set(_resolve_paths(access.paths_written, paths_objects, flat_names_used))
    if not used:
        return None
    writes = []
    logs = {log: None for log, _ in used}
    for log in logs:
        entries = tuple(entry for entry_log, entry in written if entry_log is log)
        if not entries:
            continue
        writes.append(log._log_write(entries))
    reads_computed = tuple(
        (log, entry)
        for log, entry in used
        if (log, entry) not in written and log._entries_kind[entry] in _COMPUTED_KINDS and not is_moving_data
    )
    reads_refreshed = tuple((weakref.ref(log), entry) for log, entry in reads_computed if entry in log._entries_refresh)
    # A launch writing an array that a refresh of the state puts back in some environments alone reads the others as
    # they stand. A copy to or from the host takes it as it stands.
    state_refreshes = ()
    if not is_moving_data:
        state_refreshes = tuple(
            {
                (weakref.ref(log), log._entries_state_refresh[entry]): None
                for log, entry in used
                if entry in log._entries_state_refresh
            }
        )
    reads_computed = tuple((weakref.ref(log), entry) for log, entry in reads_computed)
    sources = {}
    for log, entry in used:
        if log._entries_kind[entry] not in _COMPUTED_KINDS and log._is_source(entry):
            sources.setdefault(log, []).append(entry)
    sources = {weakref.ref(log): tuple(entries) for log, entries in sources.items()}
    is_producing = any([write.entries_computed for write in writes])
    i_envs = next((i for i, name in enumerate(names) if name in ("envs_idx", "envs_mask")), None)
    return _LaunchEffect(
        tuple(writes),
        reads_computed,
        reads_refreshed,
        state_refreshes,
        sources,
        object() if is_producing else None,
        i_envs,
    )


# The tracker of every launch, installed once the first change log tracks arrays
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
    state_refreshes: tuple[tuple["weakref.ref[ChangeLog]", Callable[..., None]], ...]
    """The refreshes of the arrays of the state among them, by change log (see 'register_refresh')."""
    logs_items_names: tuple[tuple["weakref.ref[ChangeLog]", tuple[str, ...]], ...]
    """The arguments of the method naming the items a write reaches, by change log with items it may write."""


# What each tagged method writes, by object, cleared by a registration of arrays (see 'ChangeLog.register_arrays').
_METHODS_WRITES: list["weakref.WeakKeyDictionary[Any, _MethodWrites]"] = []


def _method_writes(method: Callable[..., Any], owner: Any) -> _MethodWrites:
    """Return what a call of a tagged method on an object writes."""
    names = list(inspect.signature(method).parameters)
    written = _resolve_paths(get_accessed_paths(method, owner).paths_written, {names[0]: owner})
    writes = []
    for log in {log: None for log, _ in written}:
        entries = tuple(entry for entry_log, entry in written if entry_log is log)
        writes.append(log._log_write(entries))
    is_model = any([written_log._entries_kind[entry] == DataKind.INFO for written_log, entry in written])
    state_refreshes = tuple(
        {
            (weakref.ref(log), log._entries_state_refresh[entry]): None
            for log, entry in written
            if entry in log._entries_state_refresh
        }
    )
    owner_log = (owner._solver if isinstance(owner, Entity) else owner).changelog
    logs_items_names = []
    for log in {owner_log: None, **{log: None for log, _ in written}}:
        # A call naming none of the items reaches every one of them, whichever items the calls around it name
        if log._items_args:
            logs_items_names.append((weakref.ref(log), tuple(name for name in log._items_args if name in names)))
    return _MethodWrites(tuple(writes), is_model, state_refreshes, tuple(logs_items_names))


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
                if log._entries_kind[entry] in _COMPUTED_KINDS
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
        names = list(inspect.signature(method).parameters)[1:]
        owners_writes: weakref.WeakKeyDictionary[Any, _MethodWrites] = weakref.WeakKeyDictionary()
        _METHODS_WRITES.append(owners_writes)

        def run_recording(self: Any, *args: Any, **kwargs: Any) -> Any:
            method_writes = owners_writes[self]
            # A call writing through views launches no kernel, whose writes its kernels stand for, so the arrays it may
            # write that a refresh of the state puts back are put back first, as before a launch writing them (see
            # '_LaunchTracker')
            if _IS_READ_GUARDED.get():
                for log_ref, state_refresh in method_writes.state_refreshes:
                    log = log_ref()
                    if log is not None:
                        log._refresh_state(state_refresh)
            writes = method_writes.writes
            # The arrays the launches of the call write are recorded as they launch, so that the derived arrays a later
            # launch of the call computes stay fresh. A call launching no kernel writing a change log of the system of
            # one written took the path writing its arrays through zero-copy views, whose writes the kernels it names
            # stand for as it returns (see '_History').
            writes = [(write.log(), write) for write in writes if write.log() is not None]
            n_launches_records = [log._history.n_launches_records for log, _ in writes]
            # The change logs written and that of the trackable, whose subscribers the outermost tagged call of each
            # calls back once with every category recorded in between, by launches and restores included.
            owner_log = (self._solver if isinstance(self, Entity) else self).changelog
            logs = {owner_log: None, **{log: None for log, _ in writes}}
            logs_outermost = [log for log in logs if not log._is_mutating]
            for log in logs_outermost:
                log._is_mutating = True
                log._mutation_changes.clear()
            call_args = dict(zip(names, args)) | kwargs
            envs_idx = call_args.get("envs_idx")
            # The items a call reaches are named by its arguments, whichever path its writes take, those of the
            # innermost tagged call standing for the calls around it, recorded once a tracker reports them (see
            # 'ChangeLog._record')
            logs_call_items = []
            for log_ref, items_names in method_writes.logs_items_names:
                log = log_ref()
                if log is not None and log._is_items_recorded:
                    logs_call_items.append((log, log._call_items))
                    items = [(name, call_args[name]) for name in items_names if call_args.get(name) is not None]
                    log._call_items = tuple(items) or None
            try:
                result = method(self, *args, **kwargs)
                for (log, write), n_records in zip(writes, n_launches_records):
                    if log._history.n_launches_records == n_records:
                        log._record_write(write, envs_idx)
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
            # The table holds the objects weakly, and the solver stays out of their records, so that a destroyed scene
            # can be released.
            method_writes = owners_writes.get(self)
            if method_writes is None:
                method_writes = owners_writes[self] = _method_writes(method, self)
            solver = self._solver if isinstance(self, Entity) else self
            if method_writes.is_model:
                if solver.is_recording:
                    if has_tracked_tensor((*args, *kwargs.values())):
                        gs.raise_exception("Gradients with respect to model parameters are not supported.")
                    # Model writes invalidate the rollout graph via StateChange.MODEL. Suppress recording inside the
                    # call so internal refreshes do not append nodes that the same call invalidates.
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
