import contextlib
import dataclasses
from collections.abc import Iterable
from enum import Enum, auto
from typing import TYPE_CHECKING, Any

import genesis as gs
from genesis.engine.entities.mpm_entity import MPMEntityDescription
from genesis.engine.entities.rigid_entity import KinematicEntity
from genesis.options.entities import get_entity_spec
from genesis.utils.cache import disable_owned_cache_release, enable_owned_cache_release, is_owned_cache_release_enabled
from genesis.utils.misc import with_lock
from genesis.vis.viewer_plugins.plugins import DefaultControlsPlugin

if TYPE_CHECKING:
    from genesis.engine.scene import Scene
    from genesis.options.sensors.options import SensorOptions


class InteractiveFeature(Enum):
    """Editing capabilities an InteractiveScene may expose to interactive frontends (e.g. the ImGui
    overlay). A frontend queries InteractiveScene.supported_features and enables the matching controls,
    without needing to know which simulator modes each feature requires."""

    SCALE_ENTITY = auto()
    ADD_ENTITY = auto()
    REMOVE_ENTITY = auto()
    REBUILD = auto()


class InteractiveScene:
    """
    Wraps a built Scene and behaves like an asynchronous scene with extra editing features. Beyond mirroring
    the scene, it offers ``pause()`` / ``resume()`` / ``step()`` / ``rebuild()``. These are not honored on the
    spot: they record intent that is applied at the start of the next underlying ``step()``, on the stepping
    thread. This lets any view (e.g. the ImGui overlay) drive the scene from any thread without performing
    main-thread-only work itself - it just calls these methods.

    ``rebuild()`` reconstructs the wrapped Scene in place - destroying and re-creating its solvers, viewer and
    entities on the same object - so external references to the Scene and its viewer stay valid across edits.

    Scene editing is unavailable in performance mode (gs.init(performance_mode=True)), where a rebuild would
    trigger systematic kernel recompilation; supported_features is then empty and rebuild() raises.
    """

    def __init__(self, scene: "Scene"):
        self._scene: "Scene" = scene
        # Pending interactive intent, applied at the next underlying step (see _pre_step).
        self._paused: bool = False
        self._pending_steps: int = 0
        self._rebuild_pending: bool = False
        self._reset_pending: bool = False
        self._has_new_scene_kwargs: bool = False
        self._entities_kwargs: dict[str, dict[str, Any]] = {
            entity.name: {"spec": entity.spec} for entity in scene.entities
        }
        self._sensors_kwargs: list["SensorOptions"] = []
        scene.register_pre_step_callback(self._pre_step)
        # Capture the wrapped scene's construction so rebuild() can reconstruct it identically. The stored options
        # are already merged with the simulation options, so passing them again changes nothing.
        self._scene_kwargs: dict[str, Any] = dict(
            options=scene.options,
            show_viewer=scene.viewer is not None,
        )
        self._build_kwargs: dict[str, Any] = dict(
            n_envs=scene.n_envs,
            env_spacing=scene.env_spacing,
            n_envs_per_row=scene.n_envs_per_row,
        )

    @property
    def supported_features(self) -> frozenset[InteractiveFeature]:
        """Set of editing features available for the current simulator mode. Empty in performance mode
        since every editing operation reconstructs the scene through rebuild()."""
        if not gs.use_ndarray:
            return frozenset()
        return frozenset(InteractiveFeature)

    @property
    def paused(self) -> bool:
        """Whether the simulation is currently held paused (see ``pause()`` / ``resume()``)."""
        return self._paused

    def pause(self) -> None:
        """Hold the simulation: subsequent underlying steps do not advance until ``resume()`` or ``step()``."""
        self._paused = True

    def resume(self) -> None:
        """Let the simulation advance again on subsequent underlying steps."""
        self._paused = False

    def step(self, n: int = 1) -> None:
        """Advance ``n`` frames even while paused. Asynchronous: the frames are consumed by the next ``n``
        underlying steps rather than executed here."""
        self._pending_steps += n

    @property
    def recording(self) -> bool:
        """Whether the viewer is currently recording its on-screen output to a video file."""
        return self.viewer.recording

    def toggle_recording(self) -> bool:
        """Start or stop recording the viewer's on-screen output, returning the resulting record state.

        Unlike pause/step/reset this takes effect immediately (it is a viewer-thread action, not a queued step
        intent); stopping prompts for a destination file."""
        return self.viewer.toggle_recording()

    def _pre_step(self) -> bool:
        """Scene pre-step callback that runs on the stepping thread.

        Applies the queued intent and returns True to skip the advance this frame: after performing a pending
        rebuild or reset, or while paused with no queued steps."""
        if self._rebuild_pending:
            self._rebuild_pending = False
            self._apply_rebuild()
            return True
        if self._reset_pending:
            self._reset_pending = False
            self.scene.reset()
            return True
        if self._pending_steps > 0:
            self._pending_steps -= 1
            return False
        return self._paused

    @property
    def scene(self) -> "Scene":
        return self._scene

    @property
    def viewer(self):
        return self.scene.viewer

    @property
    def entities(self):
        return self.scene.entities

    @property
    def n_envs(self) -> int:
        return self.scene.n_envs

    @property
    def t(self) -> int:
        return self.scene.sim.cur_step_global

    @property
    def dt(self) -> float:
        return self.scene.sim.dt

    @property
    def _lock(self):
        return self.scene.viewer.lock

    def reset(self):
        """Queue a reset of the wrapped scene to its initial state.

        Asynchronous: it is applied at the start of the next underlying step(), on the stepping thread, so it is
        safe to call from a viewer-thread GUI callback. Applying it directly would re-enter the viewer refresh (and
        thus the ImGui frame) from within the current frame."""
        self._reset_pending = True

    @with_lock
    def set_debug_view(self, debug: bool) -> None:
        """Switch the viewer and the debug cameras between the debug representation of the entities and their looks.

        The initial state is ``VisOptions.debug``.

        Parameters
        ----------
        debug : bool
            Whether each entity is shown in its debug representation, or as it looks.
        """
        self.scene.sim.render_context.set_debug(debug)

    def rebuild(
        self,
        *,
        scene_kwargs: dict[str, Any] | None = None,
        entities_kwargs: dict[str, dict[str, Any]] | None = None,
        sensors_kwargs: Iterable["SensorOptions"] | None = None,
    ):
        """
        Queue an in-place reconstruction of the wrapped scene. Asynchronous: it is applied at the start of the
        next underlying step(), on the stepping thread, so it is safe to call from any thread (e.g. a
        viewer-thread GUI callback). The same Scene object is torn down and re-created with the same viewer
        window, so external ``scene`` / ``scene.viewer`` handles stay valid.

        Any argument left as ``None`` reuses what was supplied previously. Pass an empty ``dict`` / iterable to
        explicitly clear stored state.

        An entity whose kwargs hold the very entity spec it was built from (``entity.spec``) is re-created from
        the description resolved then, without reading its asset again, unless ``scene_kwargs`` is given. To edit an
        entity, pass a new spec (e.g. ``spec.model_copy(update={"morph": ...})``).

        An MPM entity attached to rigid links (see ``MPMEntity.attach``) keeps its particles and their attachments. The
        step applying the rebuild raises and leaves the scene as it is where they cannot be kept: if the rebuild changes
        that entity, the particle size or the domain of the MPM solver, or if it removes the entity of these links or
        changes more than its material and its surface. What was set after the scene was built, such as the attachments
        of ``set_particle_constraints``, is lost.

        Args:
            scene_kwargs: Keyword arguments forwarded to ``gs.Scene(...)`` (sim_options, viewer_options, etc.).
            entities_kwargs: Mapping from entity name to a kwargs dict forwarded to ``scene.add_entity``, either
                ``spec`` or the individual arguments (morph, material, surface, visualize_contact, vis_mode), keyed
                by the name of the entity.
            sensors_kwargs: Iterable of ``SensorOptions`` instances forwarded to ``scene.add_sensor``.
        """
        if InteractiveFeature.REBUILD not in self.supported_features:
            gs.raise_exception(
                "InteractiveScene.rebuild() is not supported in performance mode "
                "(gs.init(performance_mode=True)) since it would trigger systematic kernel recompilation."
            )
        if scene_kwargs is not None:
            self._scene_kwargs = dict(scene_kwargs)
            self._has_new_scene_kwargs = True
        if entities_kwargs is not None:
            self._entities_kwargs = dict(entities_kwargs)
        if sensors_kwargs is not None:
            self._sensors_kwargs = list(sensors_kwargs)
        self._rebuild_pending = True

    def _apply_rebuild(self) -> None:
        """Reconstruct the wrapped scene in place from the stored setup, on the stepping thread.

        The viewer window, the pre-step callback, the non-default plugins, the camera pose and the view state set at
        runtime (the global debug switch, whether the link frames are drawn and their size) survive the rebuild. The
        debug representation each entity asked for starts over with the rebuilt entities.
        """
        scene = self._scene
        cam_pose = None
        plugins_to_reattach: list = []
        viewer_window = None

        if scene.viewer is not None:
            viewer = scene.viewer
            # Capture the full 4x4 camera pose (position, lookat and roll/up), not just pos + lookat, so the user's
            # current viewpoint is restored exactly across the rebuild instead of resetting the roll.
            cam_pose = viewer.camera_pose.copy()
            # Skip default plugins; the rebuilt viewer recreates them based on its ViewerOptions.
            plugins_to_reattach = [p for p in viewer.plugins if not isinstance(p, DefaultControlsPlugin)]
            # Preserve the live window/GL context so the rebuild does not close and reopen it.
            viewer_window = viewer._window

        is_debug = scene.sim.render_context.debug
        is_link_frames_shown = scene.visualizer.link_frames
        links_frame_size = [
            solver.render_context.link_frame_size if solver.is_active else None
            for solver in (scene.sim.kinematic_solver, scene.sim.rigid_solver)
        ]

        lights_desc = scene.desc.lights
        n_lights_changed = int(scene._lights.data.is_changed.any(dim=0).sum())
        if n_lights_changed > 0:
            gs.logger.warning(
                f"{n_lights_changed} light(s) changed since the scene was built. The rebuild restores them as they "
                "were at the build."
            )
        entities_spec = {
            name: kwargs["spec"] if "spec" in kwargs else get_entity_spec(**kwargs)
            for name, kwargs in self._entities_kwargs.items()
        }
        # The scene options take part in resolving a description, so new ones leave none of the previous ones valid
        entities_desc_prev = {entity.name: entity.desc for entity in scene.entities}
        # The fields compared by identity, and the name, which the entity records into its spec. The other fields
        # compare with what was given explicitly, since a patch field given as None differs from unset.
        objects_fields = {"morph", "material", "surface", "name"}
        entities_desc_reusable = {}
        entities_name_same_spec, entities_name_same_links = set(), set()
        for name, spec in entities_spec.items():
            if name not in entities_desc_prev:
                continue
            if isinstance(spec.morph, gs.morphs.USD) and spec.morph.prim_path is None:
                continue
            spec_prev = entities_desc_prev[name].spec
            if spec is not spec_prev and not (
                type(spec) is type(spec_prev)
                and len(spec.morphs) == len(spec_prev.morphs)
                and all(morph is morph_prev for morph, morph_prev in zip(spec.morphs, spec_prev.morphs))
                and spec.model_dump(exclude=objects_fields, exclude_unset=True)
                == spec_prev.model_dump(exclude=objects_fields, exclude_unset=True)
            ):
                continue
            entities_name_same_links.add(name)
            if spec.material is spec_prev.material and spec.surface is spec_prev.surface:
                entities_name_same_spec.add(name)
                if not self._has_new_scene_kwargs:
                    entities_desc_reusable[name] = entities_desc_prev[name]

        entities_order = {name: i_e for i_e, name in enumerate(entities_spec)}
        # An attached MPM entity leaves the description of its parents as it was, and is handled apart below
        coupled_pairs = [
            (parent_name, name)
            for name, desc in entities_desc_prev.items()
            if not isinstance(desc, MPMEntityDescription)
            for parent_name in desc.coupled_entities
        ]
        for parent_name, child_name in coupled_pairs:
            if (
                parent_name in entities_desc_reusable
                and child_name in entities_desc_reusable
                and entities_order[parent_name] >= entities_order[child_name]
            ):
                gs.raise_exception(f"Entity '{child_name}' depends on '{parent_name}' and must appear after it.")

        # Drop descriptions whose cross-entity links broke. A coupled child is invalidated when its parent is not
        # reusable, and a root coupled parent is invalidated once none of its coupled children remain reusable (so its
        # alignment is recomputed cleanly while preserving surviving sibling attachments).
        while True:
            active_coupled_parents = {
                parent_name for parent_name, child_name in coupled_pairs if child_name in entities_desc_reusable
            }
            broken_entity_names = {
                child_name
                for parent_name, child_name in coupled_pairs
                if child_name in entities_desc_reusable and parent_name not in entities_desc_reusable
            }
            broken_entity_names.update(
                parent_name
                for parent_name, _ in coupled_pairs
                if parent_name in entities_desc_reusable
                and not entities_desc_prev[parent_name].coupled_entities
                and parent_name not in active_coupled_parents
            )
            if not broken_entity_names:
                break
            for name in broken_entity_names:
                del entities_desc_reusable[name]

        # The attachments refer to sampled particles and to links by their index, so they hold as long as the particles
        # would be sampled the same and the links stay the same. The particles depend on nothing else than the spec of
        # their entity and these options, so their description is reused even with new scene options.
        mpm_options_prev = scene.options.mpm
        mpm_options = self._scene_kwargs.get("mpm_options")
        if mpm_options is None:
            options = self._scene_kwargs.get("options")
            mpm_options = gs.options.MPMOptions() if options is None else options.mpm
        is_same_sampling = (
            mpm_options.particle_size == mpm_options_prev.particle_size
            and mpm_options.grid_density == mpm_options_prev.grid_density
            and mpm_options.lower_bound == mpm_options_prev.lower_bound
            and mpm_options.upper_bound == mpm_options_prev.upper_bound
        )
        for name, desc in entities_desc_prev.items():
            if name not in entities_spec or not isinstance(desc, MPMEntityDescription) or not desc.coupled_entities:
                continue
            cause = None
            if name not in entities_name_same_spec:
                cause = "it changes this entity"
            elif not is_same_sampling:
                cause = "it changes the particle size, the grid density or the domain of the MPM solver"
            for parent_name in desc.coupled_entities:
                if parent_name not in entities_spec:
                    cause = f"it removes entity '{parent_name}', which holds these links"
                elif entities_order[parent_name] >= entities_order[name]:
                    gs.raise_exception(f"Entity '{name}' depends on '{parent_name}' and must appear after it.")
                elif parent_name not in entities_name_same_links or (
                    # Resolving an entity again detaches it from its own parent, which moves its links
                    entities_desc_prev[parent_name].coupled_entities and parent_name not in entities_desc_reusable
                ):
                    cause = f"it changes entity '{parent_name}', which holds these links"
            if cause is not None:
                gs.raise_exception(
                    f"The rebuild cannot keep the particles of entity '{name}' attached to their rigid links, since "
                    f"{cause}. Leave this entity out of the rebuild, or create a new scene and attach it there."
                )
            entities_desc_reusable[name] = desc
        # Cleared once nothing refuses the rebuild anymore, since the next one still has to apply the scene options
        self._has_new_scene_kwargs = False

        # Serialize against a threaded render loop (run_in_thread=True): holding the preserved window's render_lock
        # blocks on_draw so it never draws the scene while it is being torn down, rebuilt and re-pointed. No-op when
        # there is no window (headless) or the viewer runs on the main thread.
        with viewer_window.render_lock if viewer_window is not None else contextlib.nullcontext():
            if viewer_window is not None:
                # Detach so scene.destroy() does not close the preserved window.
                scene.viewer._window = None
            # The data cached for the destroyed scene is kept until the rebuilt one owns what it uses again
            was_owned_cache_release_enabled = is_owned_cache_release_enabled()
            disable_owned_cache_release()
            try:
                scene.destroy()
                # Re-initialize the SAME object in place so external references survive the rebuild.
                scene.__init__(**self._scene_kwargs)
                # The in-place re-init keeps the digest cached for the previous description
                scene.__dict__.pop("_desc_digest", None)
                # Re-register the pre-step callback: the in-place re-init cleared Scene's callback list.
                scene.register_pre_step_callback(self._pre_step)
                for name, spec in entities_spec.items():
                    desc = entities_desc_reusable.get(name)
                    # A stage-level USD morph (prim_path is None) describes a whole stage of entities, so add_stage
                    # parses and adds them without a name. Every other morph is a single entity added by name.
                    if isinstance(spec.morph, gs.morphs.USD) and spec.morph.prim_path is None:
                        # A stage names each entity it adds, so the spec of an entity of a stage drops its name
                        scene.add_stage(spec=spec.model_copy(update={"name": None}))
                    elif desc is not None:
                        scene.sim.add_entity(desc=desc)
                    else:
                        scene.add_entity(spec=spec.model_copy(update={"name": name}))
                entities = {entity.name: entity for entity in scene.entities}
                for light_desc in lights_desc:
                    attachment = light_desc.attachment
                    if attachment is not None:
                        anchor, entity = attachment.anchor, entities.get(attachment.anchor.entity_name)
                        if not isinstance(entity, KinematicEntity) or anchor.link_idx_local >= entity.n_links:
                            gs.logger.warning(
                                f"The light at index {len(scene.lights)} is detached, since the rebuilt scene does not "
                                f"have its link in entity '{anchor.entity_name}'."
                            )
                            attachment = None
                    light = scene._lights.add(dataclasses.replace(light_desc, attachment=attachment))
                    scene._desc.lights.append(light.desc)
                for sensor_opts in self._sensors_kwargs:
                    scene.add_sensor(sensor_opts)
                # Hand the preserved window to the new viewer so build() reuses it instead of opening a new one.
                if viewer_window is not None and scene.viewer is not None:
                    scene.viewer._window = viewer_window
                scene.build(**self._build_kwargs)
                scene.sim.render_context.set_debug(is_debug)
                scene.visualizer.set_link_frames(is_link_frames_shown)
                for solver, link_frame_size in zip(
                    (scene.sim.kinematic_solver, scene.sim.rigid_solver), links_frame_size
                ):
                    if solver.is_active and link_frame_size is not None:
                        solver.render_context.set_link_frame_size(link_frame_size)
            finally:
                if was_owned_cache_release_enabled:
                    enable_owned_cache_release()

            new_viewer = scene.viewer
            if new_viewer is not None:
                # A scene built with enable_gui=True auto-attaches its own ImGui overlay. When re-attaching the previous
                # overlay (which carries user state - panel width, custom panels, pending edits), drop the fresh
                # auto-attached one of the same type so the viewer does not end up with two overlays.
                reattach_types = {type(p) for p in plugins_to_reattach}
                for plugin in [p for p in new_viewer.plugins if type(p) in reattach_types]:
                    new_viewer.remove_plugin(plugin)

                for plugin in plugins_to_reattach:
                    new_viewer.add_plugin(plugin)
                if cam_pose is not None:
                    new_viewer.set_camera_pose(pose=cam_pose)
