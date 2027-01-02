import dataclasses
import gc
import hashlib
import io
import json
import math
import os
import sys
import weakref
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from functools import cached_property, partial
from typing import TYPE_CHECKING, BinaryIO, Literal, NamedTuple, TypeVar, overload

import numpy as np
import torch

import trimesh

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.mesh as mu
from genesis.engine.entities.base_entity import Entity, EntityDescription
from genesis.engine.entities.particle_entity import ParticleEntity
from genesis.engine.entities.rigid_entity import KinematicEntity
from genesis.engine.force_fields import ForceField
from genesis.engine.light import Light, LightArray, LightDescription, LightsData
from genesis.engine.material_pair import MaterialPairDescription
from genesis.engine.materials.base import Material
from genesis.engine.materials.rigid import Rigid
from genesis.engine.render_context import (
    ArrayRef,
    Arrows,
    CircularArrows,
    Lines,
    MeshGeometry,
    Points,
    RenderContext,
    RuntimeAppearance,
    ScopedRenderContext,
    Shape,
    StaticMeshBatch,
)
from genesis.engine.sensors.base_sensor import SensorDescription
from genesis.engine.state_change import StateChange
from genesis.engine.states.solvers import SimState, SimulatorCheckpoint
from genesis.options import (
    BaseCouplerOptions,
    FEMOptions,
    FisheyeLens,
    KinematicOptions,
    MPMOptions,
    PBDOptions,
    ProfilingOptions,
    RigidContact,
    RigidOptions,
    SceneOptions,
    SimOptions,
    SolverOptions,
    SPHOptions,
    ThinLens,
    ViewerOptions,
    VisOptions,
)
from genesis.options.entities import EntityT, get_default_surface, get_entity_spec
from genesis.options.lights import DEFAULT_LIGHT, LightOptions
from genesis.options.morphs import Morph
from genesis.options.recorders import RecorderOptions, TrajectoryFile
from genesis.options.renderers import RendererOptions
from genesis.options.sensors import KinematicSensorOptionsMixin, RaytracerCameraOptions
from genesis.options.surfaces import Surface
from genesis.recorders import RecorderManager
from genesis.recorders.trajectory import Trajectory, save_checkpoint
from genesis.repr_base import RBC
from genesis.typing import IndexType, UnitIntervalVec4Type
from genesis.utils import serialization
from genesis.utils.data import Namespace, namespace
from genesis.utils.misc import (
    BuildableMixin,
    indices_to_mask,
    qd_from_torch,
    qd_to_torch,
    sanitize_index,
    tensor_to_array,
)
from genesis.utils.serialization import ARRAY_MEMBER, MANIFEST_NAME, pixel_less_textures
from genesis.utils.tools import RunningMean
from genesis.utils.warnings import warn_once
from genesis.vis import Visualizer

if TYPE_CHECKING:
    from genesis.engine.entities.base_entity import Entity
    from genesis.engine.entities.emitter import Emitter
    from genesis.engine.entities.rigid_entity import RigidEntity
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.sensors.base_sensor import Sensor
    from genesis.engine.simulator import Simulator
    from genesis.engine.solvers.base_solver import Solver
    from genesis.options.sensors.options import SensorOptions
    from genesis.recorders import Recorder


SolverT = TypeVar("SolverT", bound="Solver")


SCENE_FORMAT = ".gscene"
# The stepping time each sample of the step rate log covers, so that its smoothing spans a fixed time whatever the rate
STEP_RATE_LOG_INTERVAL = 0.05


@dataclasses.dataclass
class SceneDescription:
    """Describe one scene as it was authored: its options, and every entity, sensor and light added to it.

    Each entity, sensor and light stands as its own description (see 'EntityDescription', 'SensorDescription' and
    'LightDescription'), so a scene is created from this alone. A scene created from one is built by whoever loads it,
    with the environment layout they ask for.
    """

    options: SceneOptions
    entities: list[EntityDescription] = dataclasses.field(default_factory=list)
    sensors: list[SensorDescription] = dataclasses.field(default_factory=list)
    lights: list[LightDescription] = dataclasses.field(default_factory=list)
    material_pairs: list[MaterialPairDescription] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class EnvironmentLayout:
    """The environment layout given to 'Scene.build'. It sizes every array of the state."""

    n_envs: int
    env_spacing: tuple[float, float]
    n_envs_per_row: int
    center_envs_at_origin: bool


@dataclasses.dataclass
class SceneCheckpoint:
    """The checkpoint of a built scene, which 'Scene.__getstate__' returns and a pickled scene serializes."""

    scene: SceneDescription
    digest: str
    layout: EnvironmentLayout
    sim: SimulatorCheckpoint


class TrajectorySource(NamedTuple):
    """The simulator, scene description and environment layout a trajectory recorder reads at build."""

    sim: "Simulator"
    desc: SceneDescription
    layout: EnvironmentLayout


def description_digest(desc: SceneDescription) -> str:
    """Digest what a description states of the physics.

    The digest covers the entities, the sensors and every option group but the visual ones, which 'Scene.load' replaces.
    It leaves the lights out as visual too. Two scenes sharing the digest allocate the same state, so a record of one
    restores into the other. The Genesis version and sources are left out, so a record survives the code moving on.

    The digest exports the description in memory, meshes included, so a scene takes it on its first save or restore
    and keeps it, and a trajectory takes it once when opened.
    """
    defaults = SceneOptions()
    visual = {
        "vis": defaults.vis,
        "viewer": defaults.viewer,
        "renderer": defaults.renderer,
        "profiling": defaults.profiling,
    }
    buffer = io.BytesIO()
    desc = dataclasses.replace(desc, options=desc.options.model_copy(update=visual), lights=[])
    serialization.export(buffer, {"scene": desc})
    with zipfile.ZipFile(buffer) as archive:
        manifest = json.loads(archive.read(MANIFEST_NAME))
        arrays = np.load(io.BytesIO(archive.read(ARRAY_MEMBER)))
        digest = hashlib.sha256(json.dumps((manifest["schema"], manifest["held"]), sort_keys=True).encode())
        for name in sorted(arrays):
            digest.update(f"{name}{arrays[name].shape}{arrays[name].dtype.str}".encode())
            digest.update(arrays[name].tobytes())
    return digest.hexdigest()


@gs.assert_initialized
class Scene(BuildableMixin, RBC):
    """
    A ``genesis.Scene`` object wraps all components in a simulation environment, including a simulator (containing
    multiple physics solvers), entities, and a visualizer (controlling both the viewer and all the cameras). Basically,
    everything happens inside a scene.

    Parameters
    ----------
    sim_options : gs.options.SimOptions
        The options configuring the overarching `simulator`, which in turn manages all the solvers.
    rigid_options : gs.options.RigidOptions
        The options configuring the rigid_solver (``scene.rigid_solver``).
    mpm_options : gs.options.MPMOptions
        The options configuring the mpm_solver (``scene.mpm_solver``).
    sph_options : gs.options.SPHOptions
        The options configuring the sph_solver (``scene.sph_solver``).
    fem_options : gs.options.FEMOptions
        The options configuring the fem_solver (``scene.fem_solver``).
    pbd_options : gs.options.PBDOptions
        The options configuring the pbd_solver (``scene.pbd_solver``).
    coupler_options : gs.options.CouplerOptions
        The options configuring the `coupler` between different solvers.
    vis_options : gs.options.VisOptions
        The options configuring the visualization system (``scene.visualizer``). Visualizer controls both the
        interactive viewer and the cameras.
    viewer_options : gs.options.ViewerOptions
        The options configuring the viewer (``scene.visualizer.viewer``).
    renderer : gs.renderers.RendererOptions
        The renderer options used by `camera` for rendering images. This doesn't affect the behavior of the interactive
        viewer.
    show_viewer : bool
        Whether to show the interactive viewer. Set it to False if you only need headless rendering.
    show_FPS : bool
        Whether to show the FPS in the terminal.
    options : SceneOptions
        Every option above as one object, which is how a scene holds them. It is given alone, and passing another
        scene's ``options`` here creates a scene from what that scene was created with.
    solvers : Sequence[gs.options.SolverOptions]
        Options configuring any solver of the scene, built-in or custom. Combined with any of the per-solver
        convenience arguments (``rigid_options``, ``fem_options``, etc.) into ``SceneOptions.solvers``.
    """

    def __init__(
        self,
        sim_options: SimOptions | None = None,
        rigid_options: RigidOptions | None = None,
        kinematic_options: KinematicOptions | None = None,
        mpm_options: MPMOptions | None = None,
        sph_options: SPHOptions | None = None,
        fem_options: FEMOptions | None = None,
        pbd_options: PBDOptions | None = None,
        coupler_options: BaseCouplerOptions | None = None,
        vis_options: VisOptions | None = None,
        viewer_options: ViewerOptions | None = None,
        profiling_options: ProfilingOptions | None = None,
        renderer: RendererOptions | None = None,
        show_viewer: bool | None = None,
        show_FPS: bool | None = None,  # deprecated, use Scene.options.profiling.show_FPS instead
        options: SceneOptions | None = None,
        *,
        solvers: Sequence[SolverOptions] | None = None,
    ):
        # Delay simulator import to allow specifying Quadrants array type at init
        from genesis.engine.simulator import Simulator

        individual_options = (
            sim_options,
            rigid_options,
            kinematic_options,
            mpm_options,
            sph_options,
            fem_options,
            pbd_options,
            coupler_options,
            vis_options,
            viewer_options,
            profiling_options,
            renderer,
            solvers,
        )
        if options is not None:
            if any(option is not None for option in individual_options):
                gs.raise_exception("`options` holds every option a scene is created with, so it is given alone.")
            self.options = options
        else:
            self.options = SceneOptions(
                sim=sim_options,
                solvers=solvers,
                rigid=rigid_options,
                kinematic=kinematic_options,
                mpm=mpm_options,
                sph=sph_options,
                fem=fem_options,
                pbd=pbd_options,
                coupler=coupler_options,
                vis=vis_options,
                viewer=viewer_options,
                profiling=profiling_options,
                renderer=renderer,
            )
        if show_FPS is not None:
            warn_once(self, "Scene.show_FPS is deprecated. Please use Scene.options.profiling.show_FPS")
            self.options.profiling.show_FPS = show_FPS

        # description
        self._desc = SceneDescription(options=self.options)

        # simulator, its components opting in the data of one another within the namespace of the scene (see Namespace)
        self._namespace = Namespace("scene")
        with namespace(self._namespace):
            self._sim = Simulator(scene=self, options=self.options)
        # The smoothed step rate the log reports, and the steps and stepping time of the sample being gathered
        self._step_rate_mean = RunningMean(alpha=self.options.profiling.FPS_tracker_alpha)
        self._n_sample_steps = 0
        self._sample_periods_sum = 0.0

        # The part of the render context holding the markers drawn with 'draw_debug_*', set as the scene builds
        self._render_context: "SceneScopedRenderContext | None" = None

        # Every light of the scene in the order it is declared, those of 'VisOptions.lights' first
        self._lights = LightArray(self._sim.solvers, [light.to_light() for light in self.options.vis.lights or ()])

        # visualizer
        self._visualizer = Visualizer(
            scene=self,
            show_viewer=show_viewer,
            vis_options=self.options.vis,
            viewer_options=self.options.viewer,
            renderer_options=self.options.renderer,
        )

        # recorders
        self._recorder_manager = RecorderManager(self._sim.dt)

        # emitters
        self._emitters = gs.List()

        self._uid = gs.UID()
        self._pre_step_callbacks: list = []

        gs.logger.info(f"Scene ~~~<{self._uid}>~~~ created.")

    def __del__(self):
        self.destroy()

    def destroy(self):
        # Stop tracking this scene right away
        try:
            gs._scene_registry.remove(weakref.ref(self))
        except ValueError:
            # This scene may have been destroyed previously
            pass

        # The recorders are the first to go, and a failure they raise leaves nothing of the scene alive behind it
        try:
            if getattr(self, "_recorder_manager", None) is not None and self._recorder_manager.is_recording:
                self.stop_recording()
        finally:
            if getattr(self, "_recorder_manager", None) is not None:
                self._recorder_manager.destroy()
            self._recorder_manager = None

            if getattr(self, "_visualizer", None) is not None:
                self._visualizer.destroy()
                self._visualizer = None

            if getattr(self, "_sim", None) is not None:
                self._sim.destroy()
                self._sim = None
                # The opt-in requests of the namespace hold callables bound to the components of the simulator, and the
                # scoped render context of the scene its render context, either of which would keep the data of the
                # simulator alive with the scene (see 'opt_in').
                self._namespace = None
                self._render_context = None
                self._lights = None

                # Reference cycles leave the Quadrants arrays of the simulator to a later garbage collection, which
                # aborts the process if it runs on a thread without their CUDA context, e.g. the viewer render thread.
                # FIXME: quadrants#981 - Quadrants frees device memory without making its CUDA context current.
                gc.collect()

            # The viewer plugins stopped by the visualizer still require a built scene
            self._is_built = False

    @overload
    def add_entity(self, *, spec: gs.entities.Spec[EntityT]) -> EntityT: ...

    @overload
    def add_entity(self, *, spec: gs.entities.Spec) -> "Entity": ...

    @overload
    def add_entity(
        self,
        morph: Morph | Iterable[Morph],
        material: gs.materials.Rigid | None = ...,
        surface: Surface | None = ...,
        visualize_contact: bool | None = ...,
        vis_mode: str | None = ...,
        name: str | None = ...,
    ) -> "RigidEntity": ...

    @overload
    def add_entity(
        self,
        morph: Morph | Iterable[Morph],
        material: gs.materials.Kinematic,
        surface: Surface | None = ...,
        visualize_contact: Literal[False] | None = ...,
        vis_mode: str | None = ...,
        name: str | None = ...,
    ) -> KinematicEntity: ...

    @overload
    def add_entity[MaterialEntityT: "Entity"](
        self,
        morph: Morph | Iterable[Morph],
        material: Material[MaterialEntityT],
        surface: Surface | None = ...,
        visualize_contact: Literal[False] | None = ...,
        vis_mode: str | None = ...,
        name: str | None = ...,
    ) -> MaterialEntityT: ...

    @gs.assert_unbuilt
    def add_entity(
        self,
        morph: Morph | Iterable[Morph] | None = None,
        material: Material | None = None,
        surface: Surface | None = None,
        visualize_contact: bool | None = None,
        vis_mode: str | None = None,
        name: str | None = None,
        *,
        spec: gs.entities.Spec | None = None,
    ) -> "Entity":
        """Add an entity to the scene, constructed from an entity spec or from individual arguments.

        The class of ``spec``, such as ``gs.entities.Rigid``, ``gs.entities.Kinematic`` or ``gs.entities.FEM``,
        decides the kind of entity and the solver simulating it. The entity holds it as ``entity.spec``.

        The individual arguments are a shorthand for the spec of the entities the material is given to, such as
        ``spec=gs.entities.Rigid(...)`` for ``gs.materials.Rigid``, and stand for that spec alone. Passing
        spec and individual arguments together raises an error.

        Parameters
        ----------
        morph : gs.morphs.Morph | list[gs.morphs.Morph]
            The morph of the entity. If a list of morphs is provided, the entity is heterogeneous (rigid and kinematic
            entities only): each parallel environment simulates one of them, the environments being split into
            contiguous blocks of nearly equal size. The morphs must share their kinematic topology (the same links,
            connected by joints of the same names, types and numbers of degrees of freedom), while their geometry,
            inertia, link frames (e.g. a different 'scale', or a different pose for a fixed base) and joint parameters
            may differ.
        material : gs.materials.Material | None, optional
            The material of the entity. If None, use ``gs.materials.Rigid()``.
        surface : gs.surfaces.Surface | None, optional
            The surface of the entity. If None, resolved based on the morph and the material:
            ``gs.surfaces.Default(roughness=0.0)`` for a plane, ``gs.surfaces.Water()`` for a liquid,
            and ``gs.surfaces.Default()`` otherwise. Defaults to None.
        visualize_contact : bool | None, optional
            Whether the contacts of the entity are drawn as markers, arrows that the interactive viewer and the debug
            cameras draw. Each contact is read back and drawn at every frame, so reserve it for the entities being
            inspected. If None, defaults to False.
        vis_mode : str | None, optional
            Deprecated: the material decides how the entity is drawn. The shortcut of ``surface.vis_mode`` (see
            ``Surface.vis_mode``).
        name : str | None, optional
            User-specified name for the entity. If not provided, an auto-generated name will be assigned
            based on the morph type and entity UID (e.g., "box_a1b2c3d4"). Must be unique within the scene.
        spec : gs.entities.Spec | None, optional
            The spec to construct the entity from, an instance of a subclass of ``gs.entities.Spec``.

        Returns
        -------
        entity : genesis.Entity
            The created entity, of the kind its spec class decides.
        """
        if spec is None:
            spec = get_entity_spec(morph, material, surface, visualize_contact, vis_mode, name)
        elif any(value is not None for value in (morph, material, surface, visualize_contact, vis_mode, name)):
            gs.raise_exception("Pass either an entity spec or individual entity arguments, never both.")
        if spec.morph is None:
            gs.raise_exception("Entity construction requires a morph.")
        material = spec.material
        # The surface resolves on a copy, since other entities may share it. The morph resolves in place, as shared
        # morphs rely on (see 'Entity.spec').
        if spec.surface is None:
            surface = get_default_surface(spec.morphs[0], material)
        else:
            surface = spec.surface.model_copy()

        # some morph should not smooth surface normal
        if isinstance(spec.morphs[0], (gs.morphs.Box, gs.morphs.Cylinder, gs.morphs.Terrain)):
            surface.smooth = False

        if surface.double_sided is None:
            surface.double_sided = isinstance(material, (gs.materials.PBD.Cloth, gs.materials.FEM.Cloth))

        # The material decides how the entity is drawn (see 'Material.structure'). How the debug view draws the entity
        # resolves here on a copy of its vis options (see 'Spec._check_vis'), the parts of a hybrid entity resolving
        # their own. A deprecated 'vis_mode' naming a debug representation stays on the surface, the scoped contexts
        # showing the entity in that representation in the scene as it looks too, and is cleared otherwise.
        vis = gs.options.EntityVisOptions() if spec.vis is None else spec.vis.model_copy()
        if surface.vis_mode is not None:
            if surface.vis_mode in spec._debug_vis_modes:
                # The default debug representation of the entity needs no 'debug_vis_mode'
                vis_repr = "debug=True"
                if surface.vis_mode != spec._debug_vis_modes[0]:
                    vis_repr = f'debug=True, debug_vis_mode="{surface.vis_mode}"'
                warn_once(
                    self,
                    f"'vis_mode=\"{surface.vis_mode}\"' is deprecated. Set "
                    f"'vis=gs.options.EntityVisOptions({vis_repr})' on the entity spec instead, which the interactive "
                    "viewer and the debug cameras show.",
                )
                vis.debug_vis_mode = surface.vis_mode
            else:
                warn_once(
                    self,
                    f"'vis_mode=\"{surface.vis_mode}\"' is deprecated. Leave it unset, since the material decides how "
                    "an entity is drawn.",
                )
                surface.vis_mode = None
        if not isinstance(spec, gs.entities.Hybrid) and vis.debug_vis_mode is None and spec._debug_vis_modes:
            vis.debug_vis_mode = spec._debug_vis_modes[0]
        spec = spec._held_copy(update={"vis": vis})

        return self._sim.add_entity(surface, spec)

    @overload
    def add_stage(self, *, spec: gs.entities.Kinematic) -> list[KinematicEntity]: ...

    @overload
    def add_stage(self, *, spec: gs.entities.Rigid) -> list["RigidEntity"]: ...

    @overload
    def add_stage(
        self,
        morph: gs.morphs.USD,
        material: gs.materials.Rigid | None = ...,
        surface: Surface | None = ...,
        visualize_contact: bool | None = ...,
        vis_mode: Literal["visual", "collision"] | None = ...,
    ) -> list["RigidEntity"]: ...

    @overload
    def add_stage(
        self,
        morph: gs.morphs.USD,
        material: gs.materials.Kinematic,
        surface: Surface | None = ...,
        visualize_contact: Literal[False] | None = ...,
        vis_mode: Literal["visual", "collision"] | None = ...,
    ) -> list[KinematicEntity]: ...

    @gs.assert_unbuilt
    def add_stage(
        self,
        morph: gs.morphs.USD | None = None,
        material: gs.materials.Rigid | gs.materials.Kinematic | None = None,
        surface: Surface | None = None,
        visualize_contact: bool | None = None,
        vis_mode: Literal["visual", "collision"] | None = None,
        *,
        spec: gs.entities.Rigid | gs.entities.Kinematic | None = None,
    ) -> list:
        """Add a USD stage to the scene, as one entity per articulation or rigid body it holds.

        The class of ``spec`` decides the kind of every entity of the stage, ``gs.entities.Rigid`` or
        ``gs.entities.Kinematic``, its morph being the stage. The spec names no entity, since a stage
        adds several. As for ``Scene.add_entity``, the individual arguments are a shorthand for the spec of the
        entities their material is given to, and passing both raises an error.

        Parameters
        ----------
        morph : gs.morphs.USD | None, optional
            The stage to add to the scene.
        material : gs.materials.Material | None, optional
            The material of the stage. If None, use ``gs.materials.Rigid()`` for all morphs.
        surface : gs.surfaces.Surface | None, optional
            The surface of the stage. If None, use ``gs.surfaces.Default()`` for all morphs.
        visualize_contact : bool | None, optional
            Whether the contacts of the entities of the stage are drawn as markers (see ``visualize_contact`` of
            ``Scene.add_entity``). If None, defaults to False.
        vis_mode : str | None, optional
            Deprecated: the material decides how the entities are drawn (see ``vis_mode`` of ``Scene.add_entity``).
        spec : gs.entities.Rigid | gs.entities.Kinematic | None, optional
            The spec to construct the entities of the stage from.

        Returns
        -------
        entities : list[genesis.Entity]
            The created entities.
        """
        if spec is None:
            stage_spec = get_entity_spec(morph, material, surface, visualize_contact, vis_mode)
        else:
            if any(value is not None for value in (morph, material, surface, visualize_contact, vis_mode)):
                gs.raise_exception("Pass either an entity spec or individual entity arguments, never both.")
            stage_spec = spec
        if not isinstance(stage_spec, (gs.entities.Rigid, gs.entities.Kinematic)):
            gs.raise_exception(
                f"A stage holds rigid or kinematic entities, which gs.entities.{type(stage_spec).__name__} cannot "
                "construct."
            )
        if stage_spec.name is not None:
            gs.raise_exception("A stage adds several entities, so its spec takes no name.")
        if stage_spec.patches:
            gs.raise_exception("A stage adds entities of different links, so its spec selects no part.")
        if not isinstance(stage_spec.morph, gs.morphs.USD):
            gs.raise_exception(f"Unsupported morph: {stage_spec.morph}.")
        from genesis.utils.usd import parse_usd_stage

        # One `gs.morphs.USD` per entity of the stage, added while the stage it was split from stays open.
        with parse_usd_stage(stage_spec.morph) as entity_morphs:
            return [
                self.add_entity(spec=stage_spec.model_copy(update={"morph": entity_morph}))
                for entity_morph in entity_morphs
            ]

    @gs.assert_unbuilt
    def add_mesh_light(
        self,
        morph: Morph | None = None,
        color: "np.typing.ArrayLike | None" = (1.0, 1.0, 1.0, 1.0),
        intensity: float = 20.0,
        revert_dir: bool | None = False,
        double_sided: bool | None = False,
        cutoff: float | None = 180.0,
    ):
        """
        Add a mesh light to the scene. Only supported by RayTracer.

        Parameters
        ----------
        morph : gs.morphs.Morph
            The morph of the light. Must be an instance of `gs.morphs.Primitive` or `gs.morphs.Mesh`.
        color : tuple of float, shape (3,)
            The color of the light, specified as (r, g, b).
        intensity : float
            The intensity of the light.
        revert_dir : bool
            Whether to revert the direction of the light. If True, the light will be emitted towards the mesh's inside.
        double_sided : bool
            Whether to emit light from both sides of surface.
        cutoff : float
            The cutoff angle of the light in degrees. Range: [0.0, 180.0].
        """
        if not isinstance(self.options.renderer, gs.renderers.RayTracer):
            gs.raise_exception(
                "This method is only supported by RayTracer. Please use 'add_light' when using BatchRenderer."
            )

        if not isinstance(morph, (gs.morphs.Primitive, gs.morphs.Mesh)):
            gs.raise_exception("Light morph only supports `gs.morphs.Primitive` or `gs.morphs.Mesh`.")
        meshes = gs.Mesh.from_morph_surface(morph, gs.surfaces.Plastic(smooth=False))
        for mesh in meshes:
            self._visualizer.renderer.add_mesh_light(
                mesh, color, intensity, morph.pos, morph.quat, revert_dir, double_sided, cutoff
            )

    @overload
    def add_light(self, options: LightOptions) -> Light: ...

    @overload
    def add_light(
        self,
        pos: "np.typing.ArrayLike | None",
        dir: "np.typing.ArrayLike | None",
        color: "np.typing.ArrayLike | None" = (1.0, 1.0, 1.0),
        intensity: float = 1.0,
        directional: bool = False,
        castshadow: bool = True,
        cutoff: float = 45.0,
        attenuation: float = 0.0,
    ) -> None: ...

    @gs.assert_unbuilt
    def add_light(self, *args, **kwargs) -> Light | None:
        """
        Add a light to every environment of the scene, which the rasterizer draws.

        The options give the light the same color, dimmer and pose in every environment. Once the scene is built, its
        handle sets each of them per environment, until a reset of the scene restores those of the build.
        ``link.attach_light(light)`` makes it follow a link, before or after the scene builds.

        The rasterizer draws the lights in the interactive viewer, the cameras of the scene and the rasterizer camera
        sensors. The interactive viewer and the debug cameras show the environments side by side (see
        ``VisOptions.split_envs``), where the shadows of a light get coarser as the square root of their number, if its
        pose varies across them or if it is a point, spot or area light and ``env_spacing`` moves them apart. A scene
        declaring no light is lit by one white directional light. The batch renderer requires each light to stay as its
        options state it, and to be attached to no link.

        Parameters
        ----------
        options : gs.lights.LightOptions
            The options of the light, such as ``gs.lights.PointLight``, its pose in the frame of each environment.
        pos : tuple of float, shape (3,)
            The position of a light of the batch renderer.
        dir : tuple of float, shape (3,)
            The direction of a light of the batch renderer.
        color : tuple of float, shape (3,), optional
            The color of a light of the batch renderer. Defaults to white.
        intensity : float, optional
            The intensity of a light of the batch renderer. Defaults to 1.
        directional : bool, optional
            Whether a light of the batch renderer is directional. Defaults to False.
        castshadow : bool, optional
            Whether a light of the batch renderer casts shadows. Defaults to True.
        cutoff : float, optional
            The cutoff angle of a light of the batch renderer in degrees, in (0, 90). Defaults to 45.
        attenuation : float, optional
            The attenuation factor of a light of the batch renderer, whose intensity falls with the distance as
            1 / (1 + attenuation * distance^2). Defaults to 0.

        Returns
        -------
        light : Light | None
            The handle of the light, None for a light of the batch renderer.
        """
        options = args[0] if args else kwargs.get("options")
        if isinstance(options, (gs.options.vis.DirectionalLight, gs.options.vis.PointLight, gs.options.vis.SpotLight)):
            options = options.to_light()
        if isinstance(options, LightOptions) and not isinstance(
            options, (gs.lights.DirectionalLight, gs.lights.PointLight, gs.lights.SpotLight, gs.lights.AreaLight)
        ):
            gs.raise_exception(
                f"'{type(options).__name__}' is a base class. Pass a concrete light such as "
                "'gs.lights.DirectionalLight', 'gs.lights.PointLight', 'gs.lights.SpotLight' or 'gs.lights.AreaLight'."
            )
        if not isinstance(options, LightOptions):
            if not isinstance(self.options.renderer, gs.renderers.BatchRenderer):
                gs.raise_exception(
                    "'scene.add_light(pos, dir, ...)' is specific to BatchRenderer. Use 'scene.add_light(options)' "
                    "with the options of a light, such as 'gs.lights.DirectionalLight'."
                )
            self._visualizer.renderer.add_light(*args, **kwargs)
            return None

        if len(args) + len(kwargs) > 1:
            gs.raise_exception("'scene.add_light(options)' takes the options of the light alone.")
        if isinstance(self.options.renderer, gs.renderers.RayTracer):
            gs.logger.warning(
                "The interactive viewer, the debug cameras and the rasterizer camera sensors draw the lights of "
                "'scene.add_light(options)', and the RayTracer cameras ignore them. Use 'scene.add_mesh_light' with "
                "RayTracer."
            )
        light = self._lights.add(LightDescription(options))
        self._desc.lights.append(light.desc)
        return light

    @overload
    def add_sensor[SensorT: "Sensor"](self, options: "SensorOptions[SensorT]") -> SensorT: ...

    @overload
    def add_sensor[SensorT: "Sensor"](
        self, anchor: "Entity | KinematicLink | None", /, options: "SensorOptions[SensorT]"
    ) -> SensorT: ...

    @gs.assert_unbuilt
    def add_sensor(self, anchor=None, /, options=None):
        """
        Add a sensor to the scene.

        Sensors extract information from the scene without modifying the physics simulation.

        Parameters
        ----------
        anchor : Entity | KinematicLink, optional
            The entity the sensor is attached to, or the link of an entity. Omitted or None for a static sensor.
        options : SensorOptions
            The options for the sensor, describing it relative to its anchor, so the same options attach the same sensor
            to any identical entity.
        """
        # A single argument is the options of the sensor
        if options is None:
            anchor, options = None, anchor
        if anchor is not None:
            if (anchor if isinstance(anchor, Entity) else anchor.entity).scene is not self:
                gs.raise_exception("The anchor of the sensor belongs to another scene.")
            if options.model_fields_set.intersection(("entity_idx", "link_idx_local")):
                gs.raise_exception(
                    "The anchor designates what the sensor is attached to, which the deprecated 'entity_idx' and "
                    "'link_idx_local' would designate a second time. Leave them unset."
                )
        elif isinstance(options, KinematicSensorOptionsMixin) and options.entity_idx >= 0:
            # FIXME: Legacy path designating the link of the sensor by the deprecated 'entity_idx' and 'link_idx_local',
            # to remove along with them.
            if options.entity_idx >= len(self.entities) or not isinstance(
                self.entities[options.entity_idx], KinematicEntity
            ):
                gs.raise_exception(f"No entity at index {options.entity_idx} takes sensors.")
            entity = self.entities[options.entity_idx]
            if options.link_idx_local >= entity.n_links:
                gs.raise_exception(f"Invalid link index {options.link_idx_local} for entity '{entity.name}'.")
            anchor = entity.links[options.link_idx_local]
        with namespace(self._namespace):
            sensor = self._sim.add_sensor(options, anchor)
        if sensor.entity is not None:
            sensor.entity._sensors.append(sensor)
        return sensor

    @gs.assert_built
    def read_sensors(
        self, envs_idx=None, entity_idx: int | None = None, is_ground_truth: bool = False
    ) -> "dict[int, NamedTuple | torch.Tensor]":
        """
        Read every sensor in the scene, or every sensor attached to an entity, as one structured value per sensor type.

        Always returns fresh tensors independent of the internal sensor storage; the caller is free to mutate the
        result.

        Parameters
        ----------
        envs_idx : array-like | int | slice | None
            Environment selection. Defaults to all environments.
        entity_idx : int | None
            The index of the entity whose sensors are read, -1 for the static sensors. Defaults to None, for every
            sensor of the scene.
        is_ground_truth : bool
            When True, return ground-truth readings instead of measured readings.

        Returns
        -------
        dict[int, NamedTuple | torch.Tensor]
            For each sensor type present in the selection (keyed by ``gs.sensors.types.<Name>``), its structured
            ``DataT`` aggregate with shape ``([B,] [history,] count, *elem_shape)`` per field (omitting ``B`` when
            ``n_envs == 0``).
        """
        return self._sim.read_sensors(envs_idx, entity_idx, is_ground_truth)

    @gs.assert_unbuilt
    def add_recorder(self, data_func: Callable, rec_options: "RecorderOptions") -> "Recorder":
        """
        Automatically read and process data. See RecorderOptions for more details.

        Data from `data_func` is automatically read and processed using the recorder at the frequency `rec_options.hz`
        (or every step if not specified) as the scene is stepped. Recording starts with the build and every recorder
        stops with 'stop_recording'.

        Parameters
        ----------
        data_func: Callable
            A function with no arguments that returns the data to be recorded.
        rec_options : RecorderOptions
            The options for the recording.

        Returns
        -------
        recorder : Recorder
            The created recorder object.
        """
        return self._recorder_manager.add_recorder(data_func, rec_options)

    @gs.assert_unbuilt
    def start_recording(self, rec_options: TrajectoryFile) -> "Recorder":
        """Record the state of the scene at every step to a trajectory file, which 'load_trajectory' opens to seek and
        replay.

        Recording starts with the build and stops with 'stop_recording'. See 'TrajectoryFile' for what a frame holds,
        how the file is written and what makes it grow.

        Parameters
        ----------
        rec_options : TrajectoryFile
            The file to write and the mode to record in.

        Returns
        -------
        recorder : Recorder
            The created recorder object.
        """

        def data_func() -> TrajectorySource:
            self._reject_unexportable()
            return TrajectorySource(self._sim, self.desc, self._layout)

        return self._recorder_manager.add_recorder(data_func, rec_options)

    @gs.assert_unbuilt
    def add_camera(
        self,
        model=None,
        res=(320, 320),
        pos=(0.5, 2.5, 3.5),
        lookat=(0.5, 0.5, 0.5),
        up=(0.0, 0.0, 1.0),
        fov=None,
        aperture=None,
        focus_dist=None,
        GUI=False,
        spp=256,
        denoise=None,
        near=0.1,
        far=20.0,
        env_idx=None,
        debug=False,
        lens=None,
    ):
        """
        Add a camera to the scene.

        The camera model can be either 'pinhole' or 'fisheye':
        - The 'pinhole' model is a simple camera model that captures light rays from a single point in space. Given a
          `lens`, it becomes a thin-lens camera simulating a lens of finite aperture, which blurs what lies away from
          its focus distance (depth of field). A lens is only supported by the Raytracer.
        - The 'fisheye' model simulates a fisheye lens, whose wide view may span more than the half space in front of
          the camera. Given a `lens` (gs.options.FisheyeLens), it follows the calibration of a real camera, its
          intrinsics and its distortion in the Kannala-Brandt model of OpenCV. Without lens, it is an equidistant
          projection, the circle inscribed in the image spanning `fov`. Its depth image holds the distance of each
          pixel to the camera along its ray. The Rasterizer renders the faces of a cube map around the camera that the
          image reaches, up to six passes of the scene per image, and resamples them. The BatchRenderer renders an
          equidistant fisheye alone, and the RayTracer renders none.

        Parameters
        ----------
        model : str | None
            The projection of the camera: 'pinhole' or 'fisheye', None for that of its `lens`, pinhole without lens.
            Deprecated: 'thinlens' stands for a pinhole camera with a `lens`.
        res : tuple of int, shape (2,)
            The resolution of the camera, specified as a tuple (width, height).
        pos : tuple of float, shape (3,)
            The position of the camera in the scene, specified as (x, y, z).
        lookat : tuple of float, shape (3,)
            The point in the scene that the camera is looking at, specified as (x, y, z).
        up : tuple of float, shape (3,)
            The up vector of the camera, defining its orientation, specified as (x, y, z).
        fov : float | None
            The vertical field of view of the camera in degrees, or for a fisheye camera the angle that the circle
            inscribed in its image spans. A calibrated fisheye lens gives it. None for 30 degrees otherwise.
        aperture : float | None
            Deprecated: use `lens`. The f-number of the lens of a 'thinlens' camera, 2.0 if None.
        focus_dist : float | None
            Deprecated: use `lens`. The focus distance of the lens of a 'thinlens' camera.
        GUI : bool
            Whether to display the camera's rendered image in a separate GUI window.
        spp : int, optional
            Samples per pixel. Only available when using RayTracer renderer. Defaults to 256.
        denoise : bool
            Whether to denoise the camera's rendered image. Only available when using the RayTracer renderer. Defaults
            to True on Linux, otherwise False. If OptiX denoiser is not available in your platform, consider enabling
            the OIDN denoiser option when building the RayTracer.
        near : float
            Distance from camera center to near plane in meters.
            Only available when using rasterizer in Rasterizer and BatchRender renderer. Defaults to 0.1.
        far : float
            Distance from camera center to far plane in meters.
            Only available when using rasterizer in Rasterizer and BatchRender renderer. Defaults to 20.0.
        env_idx : int, optional
            The index of the environment to bind the camera to, which it then renders alone. It follows or is attached
            to the entities of this environment. If None, the camera returns one image per rendered environment (see
            ``VisOptions.rendered_envs_idx``), at the cost of one render and one image in memory for each, holding a
            pose in each. A renderer that cannot render environments apart, such as the RayTracer, requires it when
            several environments are rendered. The BatchRenderer supports None alone. Defaults to None.
        debug : bool
            Whether the camera is a debug camera, which draws what the interactive viewer draws without its
            interaction: the markers, and each entity in its debug representation while the viewer shows it (see
            ``VisOptions.debug``). The Rasterizer renders it whatever the renderer of the scene, so that it records the
            simulation at any resolution and from any pose without interfering with what robots perceive from their
            environment. It returns a single image of every rendered environment, laid out side by side, its pose
            being in the frame of the environment `env_idx`, the first rendered one if None. Given
            ``VisOptions.split_envs``, it returns the same images as any other camera. Defaults to False.
        lens : gs.options.ThinLens | gs.options.FisheyeLens | None
            The lens of a pinhole camera, which makes it a thin-lens camera, or the calibrated lens of a fisheye camera,
            None for a sharp pinhole image or an equidistant fisheye. Defaults to None.

        Returns
        -------
        camera : genesis.Camera
            The created camera object.
        """
        if model == "thinlens" or aperture is not None or focus_dist is not None:
            gs.logger.warning(
                "'model=\"thinlens\"', 'aperture' and 'focus_dist' are deprecated. Use 'lens=gs.options.ThinLens(...)' "
                "instead."
            )
            if model == "thinlens":
                if lens is not None:
                    gs.raise_exception("'lens' and the deprecated 'model=\"thinlens\"' cannot be given together.")
                lens = ThinLens(aperture=2.0 if aperture is None else aperture, focus_dist=focus_dist)
                model = "pinhole"
        if model is None:
            model = "fisheye" if isinstance(lens, FisheyeLens) else "pinhole"
        if isinstance(lens, FisheyeLens) and fov is not None:
            gs.raise_exception("The field of view of a camera with a calibrated fisheye lens comes from its lens.")
        if fov is None and not isinstance(lens, FisheyeLens):
            fov = 30
        if denoise is None:
            denoise = sys.platform != "darwin"
        return self._visualizer.add_camera(
            res, pos, lookat, up, model, fov, lens, GUI, spp, denoise, near, far, env_idx, debug
        )

    @overload
    def add_emitter(
        self, *, spec: gs.entities.MPM | gs.entities.SPH | gs.entities.PBD, max_particles: int = ...
    ) -> "Emitter": ...

    @overload
    def add_emitter(
        self,
        material: gs.materials.MPM.Base | gs.materials.SPH.Base | gs.materials.PBD.Liquid | gs.materials.PBD.Particle,
        max_particles: int = ...,
        surface: Surface | None = ...,
    ) -> "Emitter": ...

    @gs.assert_unbuilt
    def add_emitter(
        self,
        material: Material | None = None,
        max_particles: int = 20000,
        surface: Surface | None = None,
        *,
        spec: gs.entities.MPM | gs.entities.SPH | gs.entities.PBD | None = None,
    ) -> "Emitter":
        """
        Add a fluid emitter to the scene.

        Parameters
        ----------
        material : gs.materials.Material | None, optional
            The material of the fluid to be emitted. Must be an instance of `gs.materials.MPM.Base`,
            `gs.materials.SPH.Base`, `gs.materials.PBD.Particle` or `gs.materials.PBD.Liquid`.
        max_particles : int, optional
            The maximum number of particles the emitter holds at once, recycled once all are emitted. Each one costs
            memory and simulation time from the start, emitted or not. Default is 20000.
        surface : gs.surfaces.Surface | None, optional
            The surface of the emitted particles. If None, resolved as ``Scene.add_entity`` does:
            ``gs.surfaces.Water()`` for a liquid and ``gs.surfaces.Default()`` otherwise. Defaults to None.
        spec : gs.entities.MPM | gs.entities.SPH | gs.entities.PBD | None, optional
            The entity spec of the emitted particles, which replaces the material and the surface.

        Returns
        -------
        emitter : genesis.Emitter
            The created emitter object.
        """
        if self.requires_grad:
            gs.raise_exception("Emitter is not supported in differentiable mode.")

        if spec is None:
            if material is None:
                gs.raise_exception("An emitter requires a material or an entity spec.")
            emitter_spec = get_entity_spec(material=material, surface=surface)
        else:
            if material is not None or surface is not None:
                gs.raise_exception("Pass either an entity spec or a material and a surface, never both.")
            emitter_spec = spec
        if not isinstance(emitter_spec, (gs.entities.MPM, gs.entities.SPH)) and not (
            isinstance(emitter_spec, gs.entities.PBD)
            and isinstance(emitter_spec.material, (gs.materials.PBD.Liquid, gs.materials.PBD.Particle))
        ):
            gs.raise_exception(
                f"Non-supported entity spec class for emitter: gs.entities.{type(emitter_spec).__name__}. Supported "
                "ones are gs.entities.MPM, gs.entities.SPH and gs.entities.PBD with a Liquid or a Particle material."
            )
        if emitter_spec.morph is not None:
            gs.raise_exception("The emitter sets the morph of its entity spec. Leave it None.")

        morph = gs.morphs.Nowhere(n_particles=max_particles)
        entity = self.add_entity(spec=emitter_spec.model_copy(update={"morph": morph}))
        emitter = entity.solver.add_emitter(entity, max_particles)
        self._emitters.append(emitter)
        return emitter

    @gs.assert_unbuilt
    def add_force_field(self, force_field: ForceField):
        """
        Add a force field to the scene.

        Parameters
        ----------
        force_field : gs.force_fields.ForceField
            The force field to add to the scene.

        Returns
        -------
        force_field : gs.force_fields.ForceField
            The added force field.
        """
        self._sim.add_force_field(force_field)
        return force_field

    @gs.assert_unbuilt
    def set_material_pair(
        self,
        material_a: str | Rigid | type[Material],
        material_b: str | Rigid | type[Material],
        options: RigidContact,
    ) -> None:
        """
        Set the options of the contacts between two materials, in place of those deduced from each material.

        Each material is given by its name (as a string or through a named material instance), or as a class standing
        for every material deriving from it. The same material may be given twice, for the contacts between entities
        made of it. Entities whose materials share a name match the same pairs and must use the same material class.

        Every option is resolved on its own for each contact, from the pairs setting it, in this order:

        1. The pair of the two named materials.
        2. A pair of one named material and a class of the other.
        3. A pair of two classes. It is a default: it applies only if neither geom has a value of its own, stated by its
           material, by its asset or through ``gs.entities.Rigid.select``. MJCF files state every coefficient.
        4. The largest value of the two geoms.

        The nearest class prevails among pairs of the same kind, and building the scene raises an exception if two pairs
        match as closely. It raises too if no rigid entity uses a material named in a pair.

        The options are resolved when the scene is built. Afterwards, ``set_friction`` leaves the contacts whose friction
        a pair sets unchanged, while ``set_friction_ratio`` scales the friction of every contact.

        Parameters
        ----------
        material_a : str | gs.materials.Rigid | type
            The first material. The order of the two materials is irrelevant.
        material_b : str | gs.materials.Rigid | type
            The second material.
        options : gs.options.RigidContact
            The options of the contacts. They replace those set before for the same two materials.
        """
        sides = []
        for side in (material_a, material_b):
            if isinstance(side, Rigid):
                if side.name is None:
                    gs.raise_exception("A material given to 'set_material_pair' must carry a 'name'.")
                side = side.name
            sides.append(side)
        self._sim.set_material_pair(MaterialPairDescription(*sides, options))

    @gs.assert_unbuilt
    def build(
        self,
        n_envs=0,
        env_spacing=(0.0, 0.0),
        n_envs_per_row: int | None = None,
        center_envs_at_origin=True,
    ):
        """
        Builds the scene once all entities have been added. This operation is required before running the simulation.

        Parameters
        ----------
        n_envs : int
            Number of parallel environments to create.
            If `n_envs` is 0, the scene will not have a batching dimension. When greater than 0, the first dimension of
            all the input and returned states will be the batch dimension.
        env_spacing : tuple of float, shape (2,)
            The spacing between adjacent environments in the scene.
            This is for visualization purposes only and does not change simulation-related poses.
        n_envs_per_row : int
            The number of environments per row for visualization. If None, it will be set to `sqrt(n_envs)`.
        center_envs_at_origin : bool
            Whether to put the center of all the environments at the origin (for visualization only).
        """

        # Start tracking the scene right away, so that destroy is called even if some error fires during build
        def _destroy_callback(scene_ref: weakref.ReferenceType["Scene"]):
            scene = scene_ref()
            for i, scene_ref_i in enumerate(gs._scene_registry):
                if scene is scene_ref_i():
                    del gs._scene_registry[i]
                    break

        gs._scene_registry.append(weakref.ref(self, _destroy_callback))

        # A failed build destroys the scene, so that it never stays half built
        is_done = False
        try:
            gs.logger.info(f"Building scene ~~~<{self._uid}>~~~...")
            self.env_spacing = env_spacing
            self.n_envs_per_row = n_envs_per_row
            self._center_envs_at_origin = center_envs_at_origin

            # A scene without parallel environments lays out one
            n_envs_ = max(1, n_envs)
            if self.n_envs_per_row is None:
                self.n_envs_per_row = math.ceil(math.sqrt(n_envs_))

            # compute offset values for visualizing each env
            if not isinstance(env_spacing, (list, tuple)) or len(env_spacing) != 2:
                gs.raise_exception("`env_spacing` should be a tuple of length 2.")
            self._layout = EnvironmentLayout(n_envs, tuple(env_spacing), self.n_envs_per_row, center_envs_at_origin)
            offset_x = (np.arange(n_envs_) // self.n_envs_per_row) * self.env_spacing[0]
            offset_y = (np.arange(n_envs_) % self.n_envs_per_row) * self.env_spacing[1]
            offset_z = np.zeros((n_envs_,))
            self.envs_offset = np.stack((offset_x, offset_y, offset_z), axis=-1, dtype=gs.np_float)

            # move to center
            if center_envs_at_origin:
                center = (np.max(self.envs_offset, axis=0) + np.min(self.envs_offset, axis=0)) / 2.0
                self.envs_offset -= center

            # The deprecated 'VisOptions.lights=[]' asks for a scene without any light
            if not self._lights.lights and self.options.vis.lights is None:
                self._lights.add(LightDescription(DEFAULT_LIGHT))
            attachments = [light.desc.attachment for light in self._lights.lights]
            # Built before the simulator so camera sensors building with it can read the lights
            self._lights.build(
                n_envs,
                links=[None if attachment is None else attachment.anchor.resolve(self) for attachment in attachments],
                invalidate=partial(self._sim.render_context.invalidate, (), change=StateChange.VISUAL),
            )

            # The selectors resolved as the scene builds select among its entities
            with namespace(self._namespace), gs.indices.scope(self):
                self._sim.build(n_envs)
            self._render_context = self._sim.render_context.register(
                self, rendered_envs_idx=self.options.vis.rendered_envs_idx, n_envs=self._sim.n_envs
            )

            # Building the scene, its warmup step, visualizer, and recorders stay outside the rollout graph
            with torch.no_grad():
                # On a fresh reset the configuration invalidates the omitted warm starts. Sensors initialize their
                # caches and sample their own calibration.
                solvers = {
                    type(system).__name__: system._boundary_items.save(initial=True)
                    for system in (*self._sim.active_solvers, self._sim.coupler)
                    if system.is_checkpointable
                }
                self._init_state = SimState(self, self._sim.cur_step_global, solvers)
                self._restart()

                gs.logger.info("Compiling simulation kernels...")
                self._sim.step()
                try:
                    self._sim.check_errno()
                except gs.GenesisException as e:
                    gs.logger.warning(
                        "The initial state is invalid. Register a valid one with 'scene.reset(state)', or overwrite it "
                        "manually following 'scene.build' and every call to 'scene.reset()', otherwise stepping will "
                        f"fail with: {e}"
                    )
                self._reset(self._init_state)
                self._lights.record_init()

                # visualizer
                gs.logger.info("Building visualizer...")
                self._visualizer.build()

                # recorders, which lay out the phases a step times once (see 'StepTimer.add_phases')
                self._sim.step_timer.add_phases("recorders", "rendering", "video")
                self._recorder_manager.build()

            self._is_built = True
            is_done = True
        finally:
            if not is_done:
                self.destroy()

    @gs.assert_built
    def reset(self, state: SimState | None = None, envs_idx=None):
        """
        Resets the scene to its initial state.

        Parameters
        ----------
        state : SimState | None
            The state to reset the scene to. If None, the scene will be reset to its initial state.
            A supplied state becomes the new initial state, including its warm starts and sensor readings.
            The lights return to their values at the build in any case.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        if state is not None and not isinstance(state, SimState):
            gs.raise_exception("`state` must be a SimState object.")
        self._sim._check_envs_idx(envs_idx)
        gs.logger.debug(f"Resetting Scene ~~~<{self._uid}>~~~.")
        # The recorders finish the run first: a reset of the whole scene records the state it leaves behind, and a file
        # rotated on reset ends with it.
        if envs_idx is None:
            self._recorder_manager.record(self._sim.cur_step_global)
        self._recorder_manager.reset(envs_idx)
        self._lights.reset(envs_idx)
        self._reset(self._init_state if state is None else state, envs_idx=envs_idx)
        if state is not None:
            self._init_state = state

    def _reset(self, state: SimState, *, envs_idx: IndexType | None = None) -> None:
        with torch.no_grad():
            self._sim.reset(state, envs_idx)
            self._restart()

    def _restart(self, refresh_viewer=True):
        """Restart what surrounds the state: the cache of the visualizer.

        'refresh_viewer' repaints the interactive viewer right away (see 'Visualizer.reset').
        """
        # Clear the entire cache of the visualizer.
        # TODO: Could be optimized to only clear cache associated the the environments being reset.
        if self._visualizer.is_built:
            with torch.no_grad():
                self._visualizer.reset(refresh_viewer)

    @gs.assert_built
    def backward(self, loss: torch.Tensor, *args, **kwargs):
        """
        Differentiates `loss` through the recorded rollout and restores the pre-backward physics state.

        The backward pass of each step restores the state the step started from, which rewinds the physics state to the
        first step the loss reaches, so this method snapshots the current state first, runs the backward pass, and
        restores the snapshot afterwards. The scene then sits at the same physics state as before the call, with
        gradients populated and forward / backward re-armed, ready to continue the rollout or to be reset. The
        registered initial state (`reset()` with no argument) is preserved.

        Parameters
        ----------
        loss : torch.Tensor
            Scalar loss to differentiate. Extra positional and keyword arguments (e.g. `gradient`, `retain_graph`)
            are forwarded to `torch.autograd.backward`.

        Returns
        -------
        snapshot : SimState
            The physics state the scene was restored to.
        """
        # Snapshot the current state before the backward pass rewinds the physics. The clocks go with it: the backward
        # pass of each step winds them down, and the restore below puts the physics back where they were.
        snapshot = self._sim.get_state()
        steps = qd_to_torch(self._sim.sim_state.steps, copy=True)
        # The autograd nodes of the steps unroll the rollout within this backward pass (see genesis.grad.bridge).
        torch.autograd.backward(loss, *args, **kwargs)
        # Resume the same rollout without replacing the state registered by 'reset'
        self._reset(snapshot)
        qd_from_torch(self._sim.sim_state.steps, steps)
        if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
            torch.mps.synchronize()
        return snapshot

    @gs.assert_built
    def get_state(self):
        """
        Returns the current state of the scene, which 'reset' restores.

        This copy lives outside the autograd graph. It includes valid solver and coupler warm starts, delayed sensor
        samples and the noise streams of checkpointable sensors. Reset restarts the clock in the selected environments
        and keeps the current model parameters. Components with no checkpoint support run their usual reset.
        Use a checkpoint to restore the clock and model too. For values with gradients, use the entity getters.

        Returns
        -------
        state : genesis.SimState
            The state of the scene at the current time step.
        """
        return self._sim.get_state()

    def register_pre_step_callback(self, callback):
        """Register a callback invoked at the start of each ``step()``, on the stepping thread. A callback
        may run deferred work there and veto the advance of that step by returning ``True``. The scene calls
        them opaquely; use this to drive a scene from an external controller without coupling the scene to it."""
        self._pre_step_callbacks.append(callback)

    @gs.assert_built
    def step(self, update_visualizer=True, refresh_visualizer=True):
        """
        Runs a simulation step forward in time.
        """
        # Run pre-step callbacks on the stepping thread. A callback may perform deferred work and veto this
        # frame's advance by returning True. The scene treats them opaquely, without knowing what they do or who
        # registered them (e.g. an InteractiveScene driving GUI-requested rebuild/pause). The visualizer is still
        # refreshed when the advance is vetoed, so the viewer keeps rendering and stays responsive while paused.
        step_timer = self._sim.step_timer
        step_timer.start()
        advance = not any([callback() for callback in tuple(self._pre_step_callbacks)])

        if advance:
            if not self._sim.is_forward_ready:
                gs.raise_exception("Forward simulation not allowed after backward pass. Please reset scene state.")
            # The recorders read the state a step starts from, with the inputs the step consumes: 'Simulator.step'
            # zeroes the applied forces at its end. The pre-step callbacks ran, so their inputs are read as well.
            # The recorders read the state for themselves, outside of the autograd graph of a differentiable rollout
            with step_timer.phase("recorders"), torch.no_grad():
                self._recorder_manager.step(self._sim.cur_step_global)
            self._sim.step()

        if update_visualizer:
            with step_timer.phase("rendering"):
                self._visualizer.update_on_sim_step(advanced=advance, auto=refresh_visualizer)

        # A vetoed step never happened for the timings: the next 'start' discards the one it opened
        if not advance:
            return
        with step_timer.phase("video"), torch.no_grad():
            for camera in self._visualizer.cameras:
                camera.update_recording()
        step_timer.step()
        # The step rate the loop achieves is the inverse of the period of its steps (see 'StepTimer'), sampled over
        # STEP_RATE_LOG_INTERVAL of stepping and logged for every environment and per environment
        period = step_timer.timings.get("period")
        if self.options.profiling.show_FPS and period is not None:
            self._n_sample_steps += 1
            self._sample_periods_sum += period
            if self._sample_periods_sum >= STEP_RATE_LOG_INTERVAL:
                self._step_rate_mean.update(self._n_sample_steps / self._sample_periods_sum)
                self._n_sample_steps = 0
                self._sample_periods_sum = 0.0
                rate = self._step_rate_mean.value
                if self.n_envs > 0:
                    gs.logger.info(
                        f"Running at ~<{rate * self.n_envs:,.2f}>~ FPS "
                        f"(~<{rate:.2f}>~ FPS per env, ~<{self.n_envs}>~ envs)."
                    )
                else:
                    gs.logger.info(f"Running at ~<{rate:.2f}>~ FPS.")

    @gs.assert_built
    def get_error_envs_mask(self) -> torch.Tensor:
        """
        Return whether each environment flagged an error since its last reset, such as a contact overflow or a 'nan'.

        A flagged error raises at the beginning of the next step, before anything else, until it is cleared: by
        resetting the state of the environment, or with 'clear_errno'.
        """
        return self._sim.get_error_envs_mask()

    @gs.assert_built
    def clear_errno(self, envs_idx=None):
        """Clear the errors flagged for the given environments, all of them if None (see 'get_error_envs_mask')."""
        self._sim.clear_errno(envs_idx)

    def stop_recording(self):
        # The recorders read before each step, so the state the last step left is recorded here, whatever the
        # sampling rate: it is the state a stopped run is resumed or studied from.
        try:
            self._recorder_manager.record(self._sim.cur_step_global)
        finally:
            self._recorder_manager.stop()

    @gs.assert_built
    def draw_debug_line(self, start, end, radius=0.002, color=(1.0, 0.0, 0.0, 0.5)):
        """
        Draws a line in the scene for visualization.

        The line is a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        start : array_like, shape (3,)
            The starting point of the line.
        end : array_like, shape (3,)
            The ending point of the line.
        radius : float, optional
            The radius of the line (represented as a cylinder)
        color : array_like, shape (4,), optional
            The color of the line in RGBA format.

        Returns
        -------
        marker : genesis.engine.render_context.Lines
            The created debug object.
        """
        (start, end), is_shared = self._render_context.broadcast_to_envs((start, end), value_ndim=1, is_tiled=False)
        with self._visualizer.viewer_lock:
            return self._render_context.add(
                Lines(start[:, None], end[:, None], radius, tuple(color), is_shared=is_shared)
            )

    @gs.assert_built
    def draw_debug_arrow(self, pos, vec=(0, 0, 1), radius=0.01, color=(1.0, 0.0, 0.0, 0.5)):
        """
        Draws an arrow in the scene for visualization.

        The arrow is a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        pos : array_like, shape (3,)
            The starting position of the arrow.
        vec : array_like, shape (3,), optional
            The vector of the arrow.
        radius : float, optional
            The radius of the arrow body (represented as a cylinder).
        color : array_like, shape (4,), optional
            The color of the arrow in RGBA format.

        Returns
        -------
        marker : genesis.engine.render_context.Arrows | None
            The created debug object, None for a vector of zero length.
        """
        (pos, vec), is_shared = self._render_context.broadcast_to_envs((pos, vec), value_ndim=1, is_tiled=False)
        if (torch.linalg.norm(vec, dim=-1) <= gs.EPS).all():
            return None
        with self._visualizer.viewer_lock:
            return self._render_context.add(
                Arrows(pos[:, None], vec[:, None], radius, tuple(color), is_shared=is_shared)
            )

    @gs.assert_built
    def draw_debug_circular_arrow(self, pos, vec=(0, 0, 0.1), radius=0.01, color=(1.0, 0.0, 0.0, 0.5)):
        """
        Draws a circular arrow revolving around an axis in the scene for visualization.

        The circular arrow lies in the plane perpendicular to `vec`, sweeping counterclockwise around it (right-hand
        rule) at a ring radius equal to the norm of `vec`, with a translucent cylinder marking the axis. It is a marker
        drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        pos : array_like, shape (3,)
            The center position of the circular arrow.
        vec : array_like, shape (3,), optional
            The axis vector of the circular arrow, whose norm is its ring radius. Defaults to (0, 0, 0.1).
        radius : float, optional
            The radius of the circular arrow tube cross-section. Defaults to 0.01.
        color : array_like, shape (4,), optional
            The color of the circular arrow in RGBA format. Defaults to (1.0, 0.0, 0.0, 0.5).

        Returns
        -------
        marker : genesis.engine.render_context.CircularArrows | None
            The created debug object, None for a vector of zero length.
        """
        (pos, vec), is_shared = self._render_context.broadcast_to_envs((pos, vec), value_ndim=1, is_tiled=False)
        if (torch.linalg.norm(vec, dim=-1) <= gs.EPS).all():
            return None
        with self._visualizer.viewer_lock:
            return self._render_context.add(
                CircularArrows(pos[:, None], vec[:, None], radius, tuple(color), is_shared=is_shared)
            )

    @gs.assert_built
    def draw_debug_frame(self, T, axis_length=1.0, origin_size=0.015, axis_radius=0.01, color=None):
        """
        Draws a 3-axis coordinate frame in the scene for visualization.

        The frame is a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        T : array_like, shape (4, 4)
            The transformation matrix of the frame.
        axis_length : float, optional
            The length of the axes.
        origin_size : float, optional
            The size of the origin point (represented as a sphere).
        axis_radius : float, optional
            The radius of the axes (represented as cylinders).
        color : array_like, shape (4,), optional
            Uniform RGBA color override for the entire frame. If None, uses standard RGB axis coloring.

        Returns
        -------
        marker : genesis.engine.render_context.StaticMeshBatch
            The created debug object.
        """
        (T,), _ = self._render_context.broadcast_to_envs((T,), value_ndim=2, is_tiled=True)
        with self._visualizer.viewer_lock:
            return self._render_context.add_frames(T[:, None], axis_length, origin_size, axis_radius, color)

    @gs.assert_built
    def draw_debug_frames(self, Ts, axis_length=1.0, origin_size=0.015, axis_radius=0.01, color=None):
        """
        Draws 3-axis coordinate frames in the scene for visualization.

        The frames are a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        Ts : array_like, shape (n, 4, 4)
            The transformation matrices of frames.
        axis_length : float, optional
            The length of the axes.
        origin_size : float, optional
            The size of the origin point (represented as a sphere).
        axis_radius : float, optional
            The radius of the axes (represented as cylinders).
        color : array_like, shape (4,), optional
            Uniform RGBA color override for the entire frame. If None, uses standard RGB axis coloring.

        Returns
        -------
        marker : genesis.engine.render_context.StaticMeshBatch
            The created debug object.
        """
        (Ts,), is_shared = self._render_context.broadcast_to_envs((Ts,), value_ndim=3, is_tiled=False)
        with self._visualizer.viewer_lock:
            return self._render_context.add_frames(Ts, axis_length, origin_size, axis_radius, color, is_shared)

    @gs.assert_built
    def draw_debug_mesh(self, mesh, pos=np.zeros(3), T=None):
        """
        Draws a mesh in the scene for visualization.

        The mesh is a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        mesh : trimesh.Trimesh
            The mesh to be drawn.
        pos : array_like, shape (3,), optional
            The position of the mesh in the scene.
        T : array_like, shape (4, 4) | None, optional
            The transformation matrix of the mesh. If None, the mesh will be drawn at the position specified by `pos`.
            Otherwise, `T` has a higher priority than `pos`.

        Returns
        -------
        marker : genesis.engine.render_context.StaticMeshBatch
            The created debug object.
        """
        if T is None:
            T = gu.trans_to_T(tensor_to_array(torch.as_tensor(pos, dtype=gs.tc_float)))
        (T,), _ = self._render_context.broadcast_to_envs((T,), value_ndim=2, is_tiled=True)
        with self._visualizer.viewer_lock:
            return self._render_context.add_meshes(mesh, T[:, None], is_shared=False)

    @gs.assert_built
    def draw_debug_sphere(self, pos, radius=0.01, color=(1.0, 0.0, 0.0, 0.5)):
        """
        Draws a sphere in the scene for visualization.

        The sphere is a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        pos : array_like, shape (3,)
            The center position of the sphere.
        radius : float, optional
            radius of the sphere.
        color : array_like, shape (4,), optional
            The color of the sphere in RGBA format.

        Returns
        -------
        marker : genesis.engine.render_context.StaticMeshBatch
            The created debug object.
        """
        (pos,), _ = self._render_context.broadcast_to_envs((pos,), value_ndim=1, is_tiled=True)
        with self._visualizer.viewer_lock:
            return self._render_context.add_meshes(
                mu.create_ellipsoid(radii=radius, color=color),
                gu.trans_to_T(pos)[:, None],
                is_shared=False,
                is_smooth=True,
            )

    @gs.assert_built
    def draw_debug_spheres(self, poss, radius=0.01, color=(1.0, 0.0, 0.0, 0.5)):
        """
        Draws multiple spheres in the scene for visualization.

        The spheres are a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        poss : array_like, shape (N, 3)
            The positions of the spheres.
        radius : float, optional
            The radius of the spheres.
        color : array_like, shape (4,), optional
            The color of the spheres in RGBA format.

        Returns
        -------
        marker : genesis.engine.render_context.Points
            The created debug object.
        """
        (poss,), is_shared = self._render_context.broadcast_to_envs((poss,), value_ndim=2, is_tiled=False)
        with self._visualizer.viewer_lock:
            return self._render_context.add(Points(poss, radius, tuple(color), is_shared=is_shared))

    @gs.assert_built
    def draw_debug_particles(
        self,
        entity: ParticleEntity,
        particles_idx_local: IndexType,
        radius: float | None = None,
        color: UnitIntervalVec4Type = (1.0, 0.0, 0.0, 1.0),
    ) -> Points:
        """Follow a group of particles with colored spheres in the interactive viewer and debug cameras.

        Each sphere follows the same particle in every environment and disappears while that particle is inactive.
        Call once per color to track several groups together.

        Parameters
        ----------
        entity : ParticleEntity
            The entity whose particles to follow.
        particles_idx_local : int or array_like
            Indices of the particles within the entity.
        radius : float | None, optional
            Radius of each sphere. Defaults to the particle radius.
        color : array_like, shape (4,), optional
            Red, green, blue and opacity of the group. Defaults to opaque red.

        Returns
        -------
        Points
            The marker to pass to ``clear_debug_object`` to stop following the group.
        """
        if not isinstance(entity, ParticleEntity) or entity not in self.entities:
            gs.raise_exception("Expected a particle entity of this scene.")
        solver = entity.solver
        if radius is None:
            radius = solver.particle_radius
        if not (radius > 0.0):
            gs.raise_exception("The sphere radius must be positive.")
        indices = sanitize_index(
            particles_idx_local, expected_size=-1, max_size=entity.n_particles, dim=0, name="particles_idx_local"
        )
        if ((indices < 0) | (indices >= entity.n_particles)).any():
            gs.raise_exception("Particle index out of range for this entity.")
        (particles_idx,) = indices_to_mask(indices + entity.particle_start)
        with self._visualizer.viewer_lock:
            return self._render_context.add(
                Points(
                    pos=ArrayRef(solver._particles_pos, particles_idx),
                    radius=radius,
                    color=tuple(color),
                    is_active=ArrayRef(solver._particles_is_active, particles_idx),
                    invalidated_by={solver: (StateChange.GEOMETRY,)},
                )
            )

    @gs.assert_built
    def draw_debug_box(
        self,
        bounds,
        color=(1.0, 0.0, 0.0, 1.0),
        wireframe=True,
        wireframe_radius=0.0015,
    ):
        """
        Draws a box in the scene for visualization.

        The box is a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        bounds : array_like, shape (2, 3)
            The bounds of the box, specified as [[min_x, min_y, min_z], [max_x, max_y, max_z]].
        color : array_like, shape (4,), optional
            The color of the box in RGBA format.
        wireframe : bool, optional
            Whether to draw the box as a wireframe.
        wireframe_radius : float, optional
            The radius of the wireframe lines.

        Returns
        -------
        marker : genesis.engine.render_context.StaticMeshBatch
            The created debug object.
        """
        mesh = mu.create_box(
            bounds=tensor_to_array(torch.as_tensor(bounds)),
            wireframe=wireframe,
            wireframe_radius=wireframe_radius,
            color=color,
        )
        (T,), is_shared = self._render_context.broadcast_to_envs((np.eye(4),), value_ndim=2, is_tiled=False)
        with self._visualizer.viewer_lock:
            return self._render_context.add_meshes(mesh, T[:, None], is_shared)

    @gs.assert_built
    def draw_debug_points(self, poss, colors=(1.0, 0.0, 0.0, 0.5)):
        """
        Draws points in the scene for visualization.

        The points are a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        poss : array_like, shape (N, 3)
            The positions of the points.
        colors : array_like, shape (4,) | shape (N, 4), optional
            The color of the points in RGBA format, one for all of them or one per point.

        Returns
        -------
        marker : genesis.engine.render_context.Points
            The created debug object.
        """
        (poss,), is_shared = self._render_context.broadcast_to_envs((poss,), value_ndim=2, is_tiled=False)
        colors = np.broadcast_to(colors, (poss.shape[1], 4)).astype(gs.np_float)
        with self._visualizer.viewer_lock:
            return self._render_context.add(Points(poss, radius=0.0, color=colors, is_shared=is_shared))

    @gs.assert_built
    def draw_debug_frustum(self, camera, color=(1.0, 1.0, 1.0, 0.3)):
        """
        Draws a camera frustum in the scene for visualization.

        The frustum is a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        camera : Camera
            The camera object whose frustum will be visualized. Works for any
            camera including sensor cameras.
        color : array_like, shape (4,), optional
            The color of the frustum in RGBA format.

        Returns
        -------
        marker : genesis.engine.render_context.StaticMeshBatch
            The created debug object.
        """
        return self.draw_debug_mesh(mu.create_camera_frustum(camera, color), T=camera.transform)

    @gs.assert_built
    def draw_debug_trajectory(self, poss, radius=0.002, color=(1.0, 0.5, 0.0, 0.8)):
        """
        Draws a trajectory as a series of connected lines in the scene for visualization.

        The trajectory is a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        poss : array_like, shape (N, 3)
            The positions of the trajectory points.
        radius : float, optional
            The radius of the trajectory lines.
        color : array_like, shape (4,), optional
            The color of the trajectory in RGBA format.

        Returns
        -------
        marker : genesis.engine.render_context.StaticMeshBatch | None
            The created debug object (a single merged mesh of all segments), None for fewer than two points.
        """
        poss = tensor_to_array(torch.as_tensor(poss))
        if len(poss) < 2:
            return None
        segments = [mu.create_line(poss[i], poss[i + 1], radius, color) for i in range(len(poss) - 1)]
        return self.draw_debug_mesh(trimesh.util.concatenate(segments))

    @gs.assert_built
    def draw_debug_path(self, qposs, entity, link_idx=-1, density=0.3, frame_scaling=1.0):
        """
        Draws a planned joint trajectory in the scene for visualization.

        The path is a marker drawn by the interactive viewer and the debug cameras.

        Parameters
        ----------
        qposs : array_like, shape (N, M)
            The joint positions of the planned points.
            N is the number of configurations (i.e., trajectory points).
            M is the number of degrees of freedom for the entity (i.e., joint dimensions).
        entity : gs.engine.entities.RigidEntity
            The rigid entity whose forward kinematics are used to compute the trajectory path.
        link_idx : int, optional
            The link id of the rigid entity to visualize. Defeault is -1.
        density : float, optional
            Controls the sampling density of the trajectory points to visualize. Default is 0.3.
        frame_scaling : float, optional
            Scaling factor for the visualization frames' size. Affects the length and thickness of the debug frames.
            Default is 1.0.

        Returns
        -------
        marker : genesis.engine.render_context.StaticMeshBatch
            The created debug object representing the visualized trajectory.

        Notes
        -----
        The function uses forward kinematics (FK) to convert joint positions to Cartesian space and render debug frames.
        The density parameter reduces FK computational load by sampling fewer points, with 1.0 representing the whole
        trajectory.
        """
        N = len(qposs)
        density = np.clip(density, 0.0, 1.0)
        n_frames = int(N * density)
        indices = torch.linspace(0, N - 2, n_frames, dtype=int)

        Ts = np.zeros((n_frames, 4, 4))
        for i in range(n_frames):
            pos, quat = self.rigid_solver.forward_kinematics_query(entity, qposs[indices[i]])
            Ts[i] = tensor_to_array(gu.trans_quat_to_T(pos[link_idx], quat[link_idx]))

        return self.draw_debug_frames(
            Ts, axis_length=frame_scaling * 0.1, origin_size=0.001, axis_radius=frame_scaling * 0.005
        )

    @gs.assert_built
    def render_all_cameras(
        self,
        rgb=True,
        depth=False,
        segmentation=False,
        colorize_seg=False,
        normal=False,
        antialiasing=False,
    ):
        """
        Render the scene from all its cameras at once.

        The renderer of the scene must support it, such as the batch renderer. It raises otherwise.

        Parameters
        ----------
        rgb : bool, optional
            Whether to render the rgb image.
        depth : bool, optional
            Whether to render the depth image.
        segmentation : bool, optional
            Whether to render the segmentation image.
        normal : bool, optional
            Whether to render the normal image.
        antialiasing : bool, optional
            Whether to apply anti-aliasing.

        Returns:
            A tuple of tensors of shape (n_envs, H, W, 3) if rgb is not None,
            otherwise a list of tensors of shape (n_envs, H, W) if depth is not None.
            If n_envs == 0, the first dimension of the tensor is squeezed.
        """
        renderer = self._visualizer.renderer
        rgb_out, depth_out, seg_out, normal_out = renderer.render(rgb, depth, segmentation, normal, antialiasing)
        if segmentation and colorize_seg:
            seg_out = tuple(renderer.colorize_seg_idxc_arr(seg) for seg in seg_out)
        return rgb_out, depth_out, seg_out, normal_out

    @gs.assert_built
    def update_debug_objects(self, objs, poses):
        """
        Updates the poses of debug objects previously created by ``draw_debug_*`` methods.

        Parameters
        ----------
        objs : tuple of genesis.engine.render_context.Shape
            The debug objects to update, as returned by ``draw_debug_*`` methods. Only individual sphere, frame, mesh,
            arrow, and circular arrow objects (returned by ``draw_debug_sphere``, ``draw_debug_frame``,
            ``draw_debug_mesh``, ``draw_debug_arrow``, and ``draw_debug_circular_arrow`` respectively) are supported.
        poses : tuple of array_like, each of shape (4, 4)
            The new transformation matrices for each debug object, scale and shear included, one for every environment
            or one per rendered environment, an object drawn once for every environment taking a single one. An arrow
            takes the length its transform scales along its axis, its shaft and its head keeping their size, its length
            standing for the magnitude it shows.
        """
        with self._visualizer.viewer_lock:
            for marker, pose in zip(objs, poses):
                (poses_T,), is_shared = self._render_context.broadcast_to_envs(
                    (pose,), value_ndim=2, is_tiled=not marker.is_shared
                )
                if is_shared != marker.is_shared:
                    gs.raise_exception("A marker shared by every environment takes a single transform.")
                if isinstance(marker, StaticMeshBatch) and len(marker) == 1:
                    marker.pos[:, 0], marker.quat[:, 0], marker.scale[:, 0] = gu.T_to_trans_quat_scale(poses_T)
                elif isinstance(marker, (Arrows, CircularArrows)) and marker.pos.shape[1] == 1:
                    # The arrow keeps its length along the z axis of its new transform
                    marker.vec[:, 0] = poses_T[:, :3, 2] * torch.linalg.norm(marker.vec[:, 0], dim=-1, keepdim=True)
                    marker.pos[:, 0] = poses_T[:, :3, 3]
                else:
                    gs.raise_exception(
                        "This method is only supported by individual spheres, frames, meshes, and arrows."
                    )
            self._sim.render_context.invalidate((self._render_context,))

    @gs.assert_built
    def clear_debug_object(self, obj):
        """
        Clears the specified debug object from the scene.
        """
        with self._visualizer.viewer_lock:
            self._render_context.remove(obj)

    @gs.assert_built
    def clear_debug_objects(self):
        """
        Clears all the debug objects in the scene.
        """
        with self._visualizer.viewer_lock:
            self._render_context.remove()

    @gs.assert_built
    def get_time(self, envs_idx=None):
        """
        Get the simulated time of each environment, in seconds.

        Environments are stepped and reset independently, so each one carries its own simulated time.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments are returned. Defaults to None.

        Returns
        -------
        time : torch.Tensor, shape (n_envs,) or scalar
            The simulated time of each environment.
        """
        return self._sim.get_time(envs_idx)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- utilities --------------------------------------
    # ------------------------------------------------------------------------------------

    def _reject_unexportable(self) -> None:
        """Raise when the scene holds an emitter or a force field, which no description covers, and warn about what
        'export' leaves out.
        """
        # A scene holding what alters the simulation is rejected, since a file leaving it out would restore other
        # physics. Everything else is left out with a warning: what draws the simulation outside sensors, and every
        # callback.
        rejected_kinds = Counter(type(emitter).__name__ for emitter in self._emitters)
        rejected_kinds.update(type(force_field).__name__ for force_field in self._sim._force_fields)
        omitted_kinds: Counter[str] = Counter()
        if self._visualizer is not None:
            omitted_kinds.update(type(camera).__name__ for camera in self._visualizer.cameras)
        if self._pre_step_callbacks:
            omitted_kinds["pre_step_callback"] += len(self._pre_step_callbacks)
        surfaces = [entity.surface for entity in self.entities]
        surfaces += [
            patch.options.surface
            for entity in self.entities
            for patch in entity.spec.patches
            if isinstance(patch.options, gs.options.VGeom) and patch.options.surface is not None
        ]
        surfaces += [value for _, value in self.options.renderer if isinstance(value, gs.surfaces.Surface)]
        surfaces += [
            sensor.options.env_surface
            for sensor in self.sensors
            if isinstance(sensor.options, RaytracerCameraOptions) and sensor.options.env_surface is not None
        ]
        omitted_kinds.update(name for surface in surfaces for name in pixel_less_textures(surface))
        # Visual vertices and dynamic textures set at runtime live in the render context, and a file carries what a
        # scene was authored from.
        omitted_kinds.update(
            f"'{entity.name}' {kind.value}"
            for solver in self.sim.solvers
            if solver.render_context is not None
            for entity, kinds in solver.render_context.entities_written.items()
            for kind in RuntimeAppearance
            if kind in kinds
        )
        for kinds, report, ending in (
            (omitted_kinds, gs.logger.warning, "is exported without it, so a scene loaded from the file holds none."),
            (rejected_kinds, gs.raise_exception, "cannot be exported yet."),
        ):
            if kinds:
                listing = ", ".join(
                    f"{count} {kind}" if kind.endswith("s") else f"{count} {kind}{'s' if count > 1 else ''}"
                    for kind, count in sorted(kinds.items())
                )
                report(f"A scene holding {listing} {ending}")
        if self._lights.data is not None:
            n_lights_changed = int(self._lights.data.is_changed.any(dim=0).sum())
            if n_lights_changed > 0:
                gs.logger.warning(
                    f"{n_lights_changed} light(s) changed since the scene was built. The file holds them as they were "
                    "at the build."
                )

    def export(self, path: str | os.PathLike) -> None:
        """Write a portable copy of this scene to a file that anyone can open.

        What is written is what the scene was authored from and what its build resolved, so the file stands on its
        own: opening it reads no mesh, no model file and no texture from disk, and creates only the options,
        descriptions and meshes Genesis declares. The file is therefore self-contained enough to attach to a bug
        report.

        A scene opened from a file stands at the configuration its entities were given rather than where the
        simulation had run to, so the simulated state has to be reproduced by stepping it again. Adding an entity
        resolves its description, so a scene is exported before it is built as readily as after.

        Not supported, raising on export:

        - an emitter
        - a force field

        Left out of the file, with a warning:

        - a camera added through the visualizer
        - a callback Genesis calls at every step
        - a texture read from an HDR or EXR file
        - the visual vertices an entity was given at runtime
        - what a light was given once the scene was built: its color, its dimmer, its pose or its link

        A recorder neither simulates nor draws, so it is left out without a warning.

        Parameters
        ----------
        path : str or os.PathLike
            Where to write the file.
        """
        self._reject_unexportable()
        serialization.export(path, {"scene": self.desc})

    @classmethod
    def load(
        cls,
        path: str | os.PathLike | BinaryIO,
        show_viewer: bool = False,
        viewer_options: ViewerOptions | None = None,
        vis_options: VisOptions | None = None,
        renderer: RendererOptions | None = None,
    ) -> "Scene":
        """Create the scene a file holds, as written by 'Scene.export'.

        The file names what it holds rather than carrying code to run, and Genesis creates only the options,
        descriptions and meshes it declares, so a scene from a stranger is safe to open. The geometry travels in the
        file, so it opens on a machine holding none of the assets the scene was authored from.

        Parameters
        ----------
        path : str, os.PathLike or binary file
            The file to read.
        show_viewer : bool, optional
            Whether to open an interactive viewer on the scene. Defaults to False.
        viewer_options : ViewerOptions, optional
            Viewer options overriding the recorded ones, for the fields they set. Defaults to None.
        vis_options : VisOptions, optional
            Visualizer options overriding the recorded ones, for the fields they set. Defaults to None.
        renderer : RendererOptions, optional
            Renderer replacing the recorded one. If None, the recorded one stands. Defaults to None.

        Returns
        -------
        scene : Scene
            The scene the file describes, holding every entity it was authored with and waiting to be built.
        """
        described = serialization.load(path, {"scene": SceneDescription})["scene"]
        return cls._from_description(described, show_viewer, viewer_options, vis_options, renderer)

    @classmethod
    def _from_description(
        cls,
        described: SceneDescription,
        show_viewer: bool = False,
        viewer_options: ViewerOptions | None = None,
        vis_options: VisOptions | None = None,
        renderer: RendererOptions | None = None,
    ) -> "Scene":
        """Create the scene a description states, waiting to be built.

        The viewer and visualizer options override the described ones field by field, for the fields they set, and the
        renderer is replaced where given. The physics options stand as described, since they size the arrays a
        recorded state fills.
        """
        # A field left at its default keeps the described value, so asking for one change keeps the lights, the
        # background and the camera the scene was authored with.
        updates = {}
        for name, recorded, given in (
            ("viewer", described.options.viewer, viewer_options),
            ("vis", described.options.vis, vis_options),
        ):
            if given is not None:
                given_fields = {field: value for field, value in dict(given).items() if field in given.model_fields_set}
                updates[name] = recorded.model_copy(update=given_fields)
        if renderer is not None:
            updates["renderer"] = renderer
        options = described.options.model_copy(update=updates)
        scene = cls(show_viewer=show_viewer, options=options)
        for light_desc in described.lights:
            light = scene._lights.add(light_desc)
            scene._desc.lights.append(light.desc)
        # 'add_entity' would resolve a material and a surface the description already holds, and read the asset it
        # replaces.
        for desc in described.entities:
            scene._sim.add_entity(desc=desc)
        for pair in described.material_pairs:
            scene._sim.set_material_pair(pair)
        for sensor_desc in described.sensors:
            anchor = None if sensor_desc.anchor is None else sensor_desc.anchor.resolve(scene)
            with namespace(scene._namespace):
                sensor = scene._sim.add_sensor(sensor_desc.options, anchor)
            if sensor.entity is not None:
                sensor.entity._sensors.append(sensor)
        return scene

    @gs.assert_built
    def __getstate__(self) -> SceneCheckpoint:
        """Return the SceneCheckpoint of this built scene, for '__setstate__' to restore.

        The description travels by reference and the arrays as copies made where they live (see 'Solver.__getstate__'),
        so a save and a restore within one process cost one copy on the device. Pickling a scene reads this record,
        and unpickling creates and builds the scene, then restores the record, preserving sensors as well as solvers.
        What a description leaves out is left out of a copy the same way, and reported as 'export' reports it.

        Returns
        -------
        state : SceneCheckpoint
            The scene as its description, the environment layout it was built with, and the state of its simulator.
        """
        self._reject_unexportable()
        return SceneCheckpoint(
            scene=self.desc, digest=self._desc_digest, layout=self._layout, sim=self._sim.__getstate__()
        )

    def __reduce__(self):
        return (self._from_state, (self.__getstate__(),))

    @gs.assert_built
    def save_checkpoint(self, path: str | os.PathLike) -> None:
        """Save a standalone debugging checkpoint for 'load_checkpoint' to open on any supported backend.

        The file holds the scene as 'export' writes it and every array of the simulation, scratch included, so the
        exact state of a failing run is kept for inspection. It is a trajectory file of one frame (see
        'TrajectoryFile'), and 'load_trajectory' opens it as such.

        Parameters
        ----------
        path : str or os.PathLike
            The '.gstraj' file to write.
        """
        self._reject_unexportable()
        save_checkpoint(path, TrajectorySource(self._sim, self.desc, self._layout))

    @classmethod
    def load_checkpoint(
        cls,
        path: str | os.PathLike,
        show_viewer: bool = False,
        viewer_options: ViewerOptions | None = None,
        vis_options: VisOptions | None = None,
        renderer: RendererOptions | None = None,
    ) -> "Scene":
        """Create and build the scene a checkpoint file holds, standing in the final state the file records.

        The file is one written by 'save_checkpoint' or by recording a 'TrajectoryFile' to its end. The viewer and
        visualizer options may be overridden and the renderer replaced (see 'load').

        Parameters
        ----------
        path : str or os.PathLike
            The file to read.
        show_viewer : bool, optional
            Whether to open an interactive viewer on the scene. Defaults to False.
        viewer_options : ViewerOptions, optional
            Viewer options overriding the recorded ones, for the fields they set. Defaults to None.
        vis_options : VisOptions, optional
            Visualizer options overriding the recorded ones, for the fields they set. Defaults to None.
        renderer : RendererOptions, optional
            Renderer replacing the recorded one. Defaults to None.

        Returns
        -------
        scene : Scene
            The built scene, in the recorded state.
        """
        trajectory = Trajectory(path, None, show_viewer, viewer_options, vis_options, renderer)
        trajectory.seek(len(trajectory) - 1)
        return trajectory.scene

    @classmethod
    def load_trajectory(
        cls,
        path: str | os.PathLike,
        show_viewer: bool = False,
        viewer_options: ViewerOptions | None = None,
        vis_options: VisOptions | None = None,
        renderer: RendererOptions | None = None,
    ) -> Trajectory:
        """Open a recorded trajectory in the scene it was recorded from, created and built here, to seek and replay.

        The file is one written by recording a 'TrajectoryFile'. The viewer and visualizer options may be overridden
        and the renderer replaced (see 'load').

        Parameters
        ----------
        path : str or os.PathLike
            The file to read.
        show_viewer : bool, optional
            Whether to open an interactive viewer on the scene. Defaults to False.
        viewer_options : ViewerOptions, optional
            Viewer options overriding the recorded ones, for the fields they set. Defaults to None.
        vis_options : VisOptions, optional
            Visualizer options overriding the recorded ones, for the fields they set. Defaults to None.
        renderer : RendererOptions, optional
            Renderer replacing the recorded one. Defaults to None.

        Returns
        -------
        trajectory : Trajectory
            The trajectory, holding the built scene as 'Trajectory.scene'.
        """
        return Trajectory(path, None, show_viewer, viewer_options, vis_options, renderer)

    @classmethod
    def _from_state(cls, state: SceneCheckpoint) -> "Scene":
        """Create, build and restore the scene a checkpoint describes. '__reduce__' names it as the loader."""
        scene = cls._from_description(state.scene)
        scene.build(**dataclasses.asdict(state.layout))
        scene.__setstate__(state)
        return scene

    @gs.assert_built
    def __setstate__(self, state: SceneCheckpoint) -> None:
        """Put this built scene in the state a checkpoint holds, as if it had run to there.

        The scene must be built from the description the state was read from, with the same environment layout, since
        the arrays written back are the ones that build allocates. A state from another layout is rejected, and a state
        from another build by the names of the arrays that differ. Sensors are restored as recorded, caches and rings
        included. Everything else restarts as under 'reset': the autograd graph of the rollout and the recorders forget
        the run that led here, and the visualizer redraws (the interactive viewer when a refresh is due).

        Parameters
        ----------
        state : SceneCheckpoint
            The state to put back, as read by '__getstate__' or cut from a trajectory frame.
        """
        if state.layout != self._layout:
            gs.raise_exception(
                f"The state was read from a scene built with {state.layout} and this one was built with {self._layout}."
            )
        if state.digest != self._desc_digest:
            gs.raise_exception("The state was read from another scene: its entities or physics options differ.")
        # The record is checked before anything is touched, so a record from another scene leaves this one as it was,
        # the recorders included
        self._sim.check_checkpoint(state.sim)
        # The recorders finish the run first (see 'reset'), and the restart follows the state, so the visualizer draws
        # the state put back.
        self._recorder_manager.record(self._sim.cur_step_global)
        self._recorder_manager.reset()
        self._sim.__setstate__(state.sim)
        # The restored state is rendered at the scheduled framerate without forcing immediate refresh, as after a step
        self._restart(refresh_viewer=False)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def uid(self):
        """The unique ID of the scene."""
        return self._uid

    @property
    def dt(self):
        """The time duration for each simulation step."""
        return self._sim.dt

    @property
    def substeps(self):
        """The number of substeps per simulation step."""
        return self._sim.substeps

    @property
    def n_envs(self) -> int:
        """The number of parallel environments, 0 for a scene without a batch dimension."""
        return self._sim.n_envs

    @property
    def timings(self):
        """Wall time in seconds of every phase of the latest call to `step` that advanced the simulation, by phase.

        The phases are:

        - physics: the solvers advancing the state over the substeps.
        - sensors: the sensor updates, and sensors/<class name> the share of each sensor class.
        - rendering: the viewer refresh.
        - recorders: the recorders reading the state.
        - video: the cameras rendering and encoding the frame of a recording.
        - step: the whole call to `step`, the pre-step callbacks included.
        - period: the wall time from the start of the previous call to `step` that advanced the simulation to the start
          of this one, the time spent between the two included, so its inverse is the step rate the loop achieves.

        A phase the step left out (the visualizer update skipped) is absent. A step a pre-step callback vetoed never
        happened for the timings, which it leaves as they were. The mapping is empty before the first step, and the
        first step has no `period`. The values are raw, so a quantity read from them every step is smoothed with a
        `RunningMean` (in genesis.utils.tools). On the GPU backends a phase covers the host work of launching its
        kernels, which the device completes asynchronously, so the phases split the step on the CPU backend, and `step`
        holds on every backend once it reads the device back.
        """
        return self._sim.step_timer.timings

    @property
    def requires_grad(self):
        """Whether the scene is in differentiable mode."""
        return self._sim.requires_grad

    @property
    def is_built(self) -> bool:
        """Whether the scene has been built."""
        return self._is_built

    @property
    def show_FPS(self):
        """Whether to print the frames per second (FPS) in the terminal."""
        warn_once(self, "Scene.show_FPS is deprecated. Please use Scene.options.profiling.show_FPS")
        return self.options.profiling.show_FPS

    @property
    def viewer(self):
        """The viewer object for the scene."""
        return self._visualizer.viewer

    @property
    def visualizer(self):
        """The visualizer object for the scene."""
        return self._visualizer

    @property
    def sim(self):
        """The scene's top-level simulator."""
        return self._sim

    @property
    def solvers(self):
        """All the solvers managed by the scene's simulator."""
        return self._sim.solvers

    def get_solver(self, solver_cls: type[SolverT]) -> SolverT | None:
        """Return the solver of ``solver_cls`` managed by this scene's simulator, or None if absent."""
        return self._sim.get_solver(solver_cls)

    @property
    def entities(self) -> list["Entity"]:
        """All the entities in the scene."""
        return self._sim.entities

    @property
    def sensors(self) -> list["Sensor"]:
        """All the sensors in the scene."""
        return self._sim.sensors

    @property
    def lights(self) -> list[Light]:
        """All the lights in the scene.

        Once the scene is built, they include the default light of a scene without any light of its own. A light of
        ``dimmer=0.0`` alone makes a scene without any. The values of the lights are read all at once with
        ``scene.read_lights()``.
        """
        return self._lights.lights

    def read_lights(self) -> LightsData:
        """Return the values of every light in every environment, a light attached to a link being where the link is now.

        A renderer calls it before each render, since the lights attached to a link take its latest pose then. The
        change logs of the record tell which lights changed, and in which environments (see 'LightsData.changelogs').
        The tensors are those the scene updates in place, so clone the ones to keep and leave the writes to the setters.
        """
        if self._lights is None or self._lights.data is None:
            gs.raise_exception("The lights exist from the build of the scene until its destruction.")
        self._lights.refresh()
        return self._lights.data

    @property
    def entity_names(self) -> tuple[str, ...]:
        """
        Get the names of all entities in the scene.

        Returns
        -------
        tuple[str, ...]
            Tuple of entity names in order of creation.
        """
        return tuple(entity.name for entity in self.entities)

    @property
    def desc(self) -> SceneDescription:
        """The description this scene is created from: its options and the description of each entity it holds.

        It suffices to recreate the scene without any asset file. Each entity's description stands here by reference,
        so what an attachment changes is visible. What the build allocates is left out, so this describes the authored
        scene rather than the state it has simulated to.
        """
        return self._desc

    @cached_property
    def _desc_digest(self) -> str:
        """The digest of this scene's description (see 'description_digest'), which a saved state must share."""
        return description_digest(self._desc)

    def get_entity(self, name: str | None = None, *, uid: str | None = None) -> "Entity":
        """
        Get an entity by name or UID. Raises an exception if not found.

        Parameters
        ----------
        name : str, optional
            The exact name of the entity to find.
        uid : str, optional
            The short UID (7-character) of the entity to find.

        Returns
        -------
        Entity
            The matching entity.
        """
        return self._sim.get_entity(name, uid=uid)

    @property
    def emitters(self):
        """All the emitters in the scene."""
        return self._emitters

    @property
    def rigid_solver(self):
        """The scene's `rigid_solver`, managing all the `RigidEntity` in the scene."""
        return self._sim.rigid_solver

    @property
    def kinematic_solver(self):
        """The scene's `kinematic_solver`, managing all the kinematic (visualization-only) entities in the scene."""
        return self._sim.kinematic_solver

    @property
    def mpm_solver(self):
        """The scene's `mpm_solver`, managing all the `MPMEntity` in the scene."""
        return self._sim.mpm_solver

    @property
    def sph_solver(self):
        """The scene's `sph_solver`, managing all the `SPHEntity` in the scene."""
        return self._sim.sph_solver

    @property
    def fem_solver(self):
        """The scene's `fem_solver`, managing all the `FEMEntity` in the scene."""
        return self._sim.fem_solver

    @property
    def pbd_solver(self):
        """The scene's `pbd_solver`, managing all the `PBDEntity` in the scene."""
        return self._sim.pbd_solver

    @property
    def segmentation_idx_dict(self):
        """
        Returns a dictionary mapping segmentation indices to scene entities.

        In the segmentation map:
        - Index 0 corresponds to the background (-1).
        - Indices > 0 correspond to scene elements, which may be represented as:
            - `entity_id`
            - `(entity_id, link_id)`
            - `(entity_id, link_id, geom_id)`
          depending on the material type and the configured segmentation level.
        """
        return self._visualizer.segmentation_idx_dict


class SceneScopedRenderContext(ScopedRenderContext[Scene]):
    """The markers drawn with ``scene.draw_debug_*`` (see 'Scene.draw_debug_line'), until cleared.

    A marker given once is shared by every environment, drawn once where it stands (see 'Shape.is_shared'), except a
    single sphere, frame or mesh, drawn in every environment. A marker given per rendered environment (see
    ``VisOptions.rendered_envs_idx``) is drawn in each of them (see 'broadcast_to_envs').

    `rendered_envs_idx` are the environments the renderers draw, all of them if None, and `n_envs` is the number of
    parallel environments of the scene.
    """

    def __init__(
        self, scene: Scene, context: RenderContext, rendered_envs_idx: "Sequence[int] | None", n_envs: int
    ) -> None:
        super().__init__(scene, context)
        self._markers: list[Shape] = []
        self._n_envs_ = max(n_envs, 1)
        self._rendered_envs_idx = list(range(self._n_envs_) if rendered_envs_idx is None else rendered_envs_idx)

    def broadcast_to_envs(
        self, values: "Sequence[np.typing.ArrayLike]", value_ndim: int, is_tiled: bool
    ) -> tuple[list[torch.Tensor], bool]:
        """Broadcast the values a user passes to ``scene.draw_debug_*`` over the environments of a marker.

        Parameters
        ----------
        values : Sequence[array_like]
            The values, each given once, or once per rendered environment with a leading dimension (see
            ``VisOptions.rendered_envs_idx``).
        value_ndim : int
            The number of dimensions of a value given once.
        is_tiled : bool
            Whether values all given once are repeated in every environment, rather than making a marker shared by every
            environment.

        Returns
        -------
        tuple[list[torch.Tensor], bool]
            The values, holding a single row for a marker shared by every environment, a row per environment otherwise,
            the environments left out of the renders repeating the first. Then whether the marker is shared by every
            environment, which values all given once make unless `is_tiled`.
        """
        # The rows are on the device from the start, since 'Scene.update_debug_objects' writes them in place
        values = [torch.as_tensor(value, dtype=gs.tc_float, device=gs.device) for value in values]
        is_shared = not is_tiled and all(value.ndim == value_ndim for value in values)
        values_rows = []
        for value in values:
            rows = value.new_empty((1 if is_shared else self._n_envs_, *value.shape[value.ndim - value_ndim :]))
            if value.ndim > value_ndim:
                if len(value) != len(self._rendered_envs_idx):
                    gs.raise_exception(
                        f"A value per rendered environment holds {len(self._rendered_envs_idx)} rows, got {len(value)}."
                    )
                rows[:] = value[0]
                rows[self._rendered_envs_idx] = value
            else:
                rows[:] = value
            values_rows.append(rows)
        return values_rows, is_shared

    def update_markers(self, envs_idx: torch.Tensor) -> tuple[Shape, ...]:
        return tuple(self._markers)

    def add(self, marker: Shape | None) -> Shape | None:
        """Draw a marker until it is removed, and return it, nothing for None."""
        if marker is not None:
            self._markers.append(marker)
            self._context.invalidate((self,))
        return marker

    def add_meshes(
        self, mesh: trimesh.Trimesh, poses_T: torch.Tensor, is_shared: bool, is_smooth: bool = False
    ) -> StaticMeshBatch:
        """Draw copies of a mesh at some transforms, scale and shear included.

        Parameters
        ----------
        mesh : trimesh.Trimesh
            The mesh.
        poses_T : torch.Tensor
            The transform of each copy in each environment, or in all of them.
        is_shared : bool
            Whether `poses_T` holds the transforms of every environment at once.
        is_smooth : bool, optional
            Whether the copies are drawn smooth. Defaults to False.
        """
        geometry = MeshGeometry(
            surface=None,
            visual=mesh.visual,
            verts_ref=ArrayRef(mesh.vertices),
            normals_ref=ArrayRef(mesh.vertex_normals),
            faces_ref=ArrayRef(mesh.faces),
            is_smooth=is_smooth,
        )
        pos, quat, scale = gu.T_to_trans_quat_scale(poses_T)
        return self.add(
            StaticMeshBatch(
                geometries=(geometry,) * poses_T.shape[1], pos=pos, quat=quat, scale=scale, is_shared=is_shared
            )
        )

    def add_frames(
        self,
        poses_T: torch.Tensor,
        axis_length: float,
        origin_size: float,
        axis_radius: float,
        color: "Sequence[float] | None",
        is_shared: bool = False,
    ) -> StaticMeshBatch:
        """Draw coordinate frames at some transforms (see 'add_meshes').

        Parameters
        ----------
        poses_T : torch.Tensor
            The transform of each frame (see 'add_meshes').
        axis_length : float
            The length of the axes.
        origin_size : float
            The size of the sphere at the origin.
        axis_radius : float
            The radius of the axes.
        color : Sequence[float] | None
            The RGBA color of every axis, None for the colors of the axes.
        is_shared : bool, optional
            See 'add_meshes'. Defaults to False.
        """
        mesh = trimesh.creation.axis(origin_size=origin_size, axis_radius=axis_radius, axis_length=axis_length)
        if color is not None:
            visual = trimesh.visual.ColorVisuals()
            visual._data["vertex_colors"] = np.tile(mu.color_f32_to_u8(color), (len(mesh.vertices), 1))
            mesh.visual = visual
        return self.add_meshes(mesh, poses_T, is_shared)

    def remove(self, marker: Shape | None = None) -> None:
        """Stop drawing a marker, every marker if None."""
        if marker is None:
            self._markers.clear()
        elif marker in self._markers:
            self._markers.remove(marker)
        self._context.invalidate((self,))
