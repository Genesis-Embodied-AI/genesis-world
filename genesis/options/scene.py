"""Every option a scene is created with, gathered as one object."""

from collections.abc import Sequence
from typing import ClassVar, TypeVar

import numpy as np

from pydantic import Field, model_validator

import genesis as gs

from .options import Options
from .profiling import ProfilingOptions
from .renderers import Rasterizer, RendererOptions
from .solvers import (
    BaseCouplerOptions,
    FEMOptions,
    KinematicOptions,
    LegacyCouplerOptions,
    MPMOptions,
    PBDOptions,
    RigidOptions,
    SimOptions,
    SolverOptions,
    SPHOptions,
)
from .vis import ViewerOptions, VisOptions


SolverOptionsT = TypeVar("SolverOptionsT", bound=SolverOptions)


def _solver_sort_key(options: SolverOptions) -> tuple[str, str]:
    cls = type(options)
    return (cls.__module__, cls.__qualname__)


class SceneOptions(Options):
    """Every option a scene is created with, as one object.

    Solver options are gathered in ``solvers``, one member per options class sorted canonically so argument order
    changes neither the scene nor its exported file. The built-in solver names (``rigid``, ``kinematic``, ``mpm``,
    ``sph``, ``fem``, ``pbd``) are accepted at construction as shortcuts into ``solvers`` and exposed as properties
    resolving the matching member or its defaults through ``get_member``.

    Every option inherits from the simulation options the quantities it declares and leaves unset, which in practice
    is the solvers, since no other option shares a field with them. That resolution happens here, so every consumer
    reads the resolved value.
    """

    _SOLVER_FIELDS: ClassVar[dict[str, type[SolverOptions]]] = {
        "rigid": RigidOptions,
        "kinematic": KinematicOptions,
        "mpm": MPMOptions,
        "sph": SPHOptions,
        "fem": FEMOptions,
        "pbd": PBDOptions,
    }

    sim: SimOptions = Field(default_factory=SimOptions)
    solvers: tuple[SolverOptions, ...] = ()
    coupler: BaseCouplerOptions = Field(default_factory=LegacyCouplerOptions)
    vis: VisOptions = Field(default_factory=VisOptions)
    viewer: ViewerOptions = Field(default_factory=ViewerOptions)
    profiling: ProfilingOptions = Field(default_factory=ProfilingOptions)
    renderer: RendererOptions = Field(default_factory=Rasterizer)

    @model_validator(mode="before")
    @classmethod
    def _given_or_declared(cls, values):
        """Normalize None values and fold solver shortcut arguments into ``solvers``.

        'Scene.__init__' passes every field, as None where the caller gave nothing, so the declared default is
        reached here rather than by omission.
        """
        if not isinstance(values, dict):
            return values
        cleaned = {name: value for name, value in values.items() if value is not None}
        solvers: list[SolverOptions] = []
        if "solvers" in cleaned:
            raw_solvers = cleaned.pop("solvers")
            if isinstance(raw_solvers, (SolverOptions, str, bytes)) or not isinstance(raw_solvers, Sequence):
                gs.raise_exception(f"'solvers' takes a sequence of SolverOptions, got {type(raw_solvers).__name__}.")
            solvers.extend(raw_solvers)
        for name, options_cls in cls._SOLVER_FIELDS.items():
            if name in cleaned:
                value = cleaned.pop(name)
                if isinstance(value, dict):
                    value = options_cls(**value)
                elif not isinstance(value, options_cls):
                    gs.raise_exception(
                        f"Invalid attribute '{name}': should be a valid {options_cls.__name__}. Got {value!r}."
                    )
                solvers.append(value)
        if solvers:
            seen_classes: set[type[SolverOptions]] = set()
            for solver_options in solvers:
                if not isinstance(solver_options, SolverOptions):
                    gs.raise_exception(
                        f"Each entry of 'solvers' must be a SolverOptions instance, got {solver_options!r}."
                    )
                options_cls = type(solver_options)
                if options_cls in seen_classes:
                    gs.raise_exception(f"Duplicate solver options of type {options_cls.__name__} passed in 'solvers'.")
                seen_classes.add(options_cls)
            cleaned["solvers"] = tuple(sorted(solvers, key=_solver_sort_key))
        return cleaned

    def _resolve_member(self, solver_options: SolverOptionsT) -> SolverOptionsT:
        """Resolve a solver options instance against ``sim`` and deprecated ``vis`` fields."""
        resolved = solver_options.model_copy_from(self.sim)
        vis = self.vis
        updates: dict[str, object] = {}
        if isinstance(resolved, RigidOptions):
            updates = dict(
                link_frames=vis.show_link_frame,
                link_frame_size=vis.link_frame_size,
                contact_force_scale=vis.contact_force_scale,
            )
        elif isinstance(resolved, KinematicOptions):
            updates = dict(link_frames=vis.show_link_frame, link_frame_size=vis.link_frame_size)
        elif isinstance(resolved, MPMOptions):
            updates = dict(boundary=vis.visualize_mpm_boundary, n_support_neighbors=vis.n_support_neighbors)
        elif isinstance(resolved, SPHOptions):
            updates = dict(boundary=vis.visualize_sph_boundary)
        elif isinstance(resolved, PBDOptions):
            updates = dict(boundary=vis.visualize_pbd_boundary, n_support_neighbors=vis.n_support_neighbors)
        updates = {name: value for name, value in updates.items() if value is not None}
        if updates:
            conflicts = []
            values_set = resolved.vis.model_dump(include=updates.keys() & resolved.vis.model_fields_set)
            for name, value in values_set.items():
                if not np.isclose(value, updates[name], rtol=0.0, atol=gs.EPS):
                    conflicts.append(f"'{type(resolved.vis).__name__}.{name}'")
            if conflicts:
                gs.raise_exception(
                    f"Conflicting values set for {', '.join(conflicts)} and their deprecated counterpart of "
                    "VisOptions. Set the solver options alone."
                )
            resolved.vis = resolved.vis.model_copy(update=updates)

        if isinstance(resolved, RigidOptions):
            if resolved.box_box_detection is None:
                resolved.box_box_detection = not self.sim.requires_grad
            elif resolved.box_box_detection and self.sim.requires_grad:
                gs.raise_exception(
                    "`rigid_options.box_box_detection` cannot be True when `sim_options.requires_grad` is True."
                )
            if resolved.use_gjk_collision is None:
                resolved.use_gjk_collision = self.sim.requires_grad
            elif not resolved.use_gjk_collision and self.sim.requires_grad:
                gs.raise_exception(
                    "`rigid_options.use_gjk_collision` cannot be False when `sim_options.requires_grad` is True."
                )
            if resolved.enable_mujoco_compatibility and self.sim.requires_grad:
                gs.raise_exception(
                    "`rigid_options.enable_mujoco_compatibility` cannot be True when `sim_options.requires_grad` is "
                    "True."
                )
        return resolved

    def model_post_init(self, context) -> None:
        # Each option inherits from the simulation options the values it leaves unset, on fields it declares.
        # 'model_copy_from' fills only fields both sides declare, so one loop covers every option by name.
        for name, option in dict(self).items():
            if name not in ("sim", "solvers"):
                self.__dict__[name] = option.model_copy_from(self.sim)
        self.__dict__["solvers"] = tuple(self._resolve_member(option) for option in self.solvers)

    def get_member(self, options_cls: type[SolverOptionsT]) -> SolverOptionsT:
        """Return the member of ``solvers`` matching ``options_cls``, or its resolved defaults if absent.

        An exact class match takes precedence over a subclass match.
        """
        for member in self.solvers:
            if type(member) is options_cls:
                return member
        for member in self.solvers:
            if isinstance(member, options_cls):
                return member
        return self._resolve_member(options_cls())

    def _add_solver(self, solver_options: SolverOptions) -> None:
        """Record a solver's resolved options in ``solvers`` when its first entity joins the scene."""
        if any(type(member) is type(solver_options) for member in self.solvers):
            return
        self.__dict__["solvers"] = tuple(sorted((*self.solvers, solver_options), key=_solver_sort_key))

    @property
    def rigid(self) -> RigidOptions:
        return self.get_member(RigidOptions)

    @property
    def kinematic(self) -> KinematicOptions:
        return self.get_member(KinematicOptions)

    @property
    def mpm(self) -> MPMOptions:
        return self.get_member(MPMOptions)

    @property
    def sph(self) -> SPHOptions:
        return self.get_member(SPHOptions)

    @property
    def fem(self) -> FEMOptions:
        return self.get_member(FEMOptions)

    @property
    def pbd(self) -> PBDOptions:
        return self.get_member(PBDOptions)
