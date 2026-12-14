from typing import TYPE_CHECKING, override

import numpy as np

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.entities.rigid_entity import RigidLink
from genesis.utils.mesh import create_cylinder, create_plane
from genesis.utils.misc import tensor_to_array, with_lock
from genesis.utils.raycast import Ray, RayHit, plane_raycast
from genesis.vis.keybindings import MouseButton

from ..base import EVENT_HANDLE_STATE, EVENT_HANDLED
from ..raycast import RaycasterViewerPlugin

if TYPE_CHECKING:
    from genesis.engine.scene import Scene
    from genesis.ext.pyrender.node import Node


# kg - lightest link a drag stays numerically stable on
MIN_PICKABLE_MASS = 1e-3
# m/s^2 - acceleration a grab pulls with at one 'spring_slack' from the cursor
GRAB_ACC = 10.0


class MouseInteractionPlugin(RaycasterViewerPlugin):
    """
    Drag rigid entities around with the mouse, by a spring attached where the cursor grabbed them.

    Parameters
    ----------
    use_force : bool, optional
        Drag the grabbed link with a spring force, leaving the solver to resolve it against gravity, contacts and the
        rest of the kinematic tree, so the drag never breaks the physics. False instead moves the link onto the cursor
        outright, which tracks exactly but drives it through anything in the way and jolts whatever it is attached to.
        Default is True.
    spring_slack : float, optional
        How far below the cursor a grabbed entity hangs once it settles, in meters, when grabbed by the link holding
        most of its mass. A light link the rest of the entity hangs from lets it hang lower. The stiffness of the spring
        follows from this and the inertia of the entity as seen from the grabbed link, so heavy and light entities
        follow the cursor alike, whichever of their links is grabbed. Lower it for a grab that tracks the cursor
        closely, at the cost of pushing entities through whatever they touch on the way. Raise it to let contacts win
        instead, at the cost of trailing behind a fast cursor. The distance holds at standard gravity, a weaker gravity
        holding entities closer still. Only used when `use_force` is True. Default is 0.02.
    color : tuple of float, optional
        RGBA color of the line, handle and drag plane drawn while an entity is held. Default is (0.2, 0.8, 0.8, 0.6).
    use_visual_geom : bool, optional
        See `RaycasterViewerPlugin`. Default is False.
    """

    def __init__(
        self,
        use_force: bool = True,
        spring_slack: float = 0.02,
        color: tuple[float, float, float, float] = (0.2, 0.8, 0.8, 0.6),
        use_visual_geom: bool = False,
    ) -> None:
        super().__init__(use_visual_geom)
        self.use_force = bool(use_force)
        self.spring_slack = float(spring_slack)
        self.color = tuple(color)

        self._held_link: RigidLink | None = None
        # Whether the last step advanced the simulation, for the mouse handlers and on_draw, which run off the step loop
        self._is_sim_running: bool = False
        self._interact_env_idx: int | None = None
        # The offset of the env of the grabbed link: the cursor and the hits of the raycaster lie in the displayed
        # world, where each env sits at its offset, while the poses of the links are env-local.
        self._env_offset: np.ndarray = np.zeros(3, dtype=gs.np_float)
        self._held_point_local: np.ndarray | None = None
        self._mouse_drag_plane: tuple[np.ndarray, float] | None = None
        self._prev_mouse_screen_pos: tuple[int, int] = (0, 0)
        self._prev_mouse_scene_pos: np.ndarray | None = None
        self._surface_normal: np.ndarray | None = None
        self._plane_rotation_angle: float = 0.0

        # Persistent debug nodes, whose lifecycle on_draw manages
        self._debug_interact_nodes: list["Node"] = []
        self._debug_normal_node: "Node | None" = None
        self._unit_cylinder_mesh = None
        self._plane_mesh = None

    @property
    def _lock(self):
        # Moving a held link syncs the viewer, which takes its render lock, so the plugin shares that lock rather than
        # holding one of its own while waiting for it: the render loop takes the render lock before drawing the plugin.
        return self.viewer.render_lock

    def build(self, viewer, camera: "Node", scene: "Scene"):
        super().build(viewer, camera, scene)
        self._prev_mouse_screen_pos = (self.viewer._viewport_size[0] // 2, self.viewer._viewport_size[1] // 2)

        self._unit_cylinder_mesh = create_cylinder(radius=0.005, height=1.0, color=self.color)
        plane_color = (*self.color[:3], self.color[3] * 0.5)
        plane_vmesh, _ = create_plane(plane_size=(0.3, 0.3), color_or_texture=plane_color, double_sided=True)
        self._plane_mesh = plane_vmesh

    @override
    def on_mouse_motion(self, x: int, y: int, dx: int, dy: int) -> EVENT_HANDLE_STATE:
        self._prev_mouse_screen_pos = (x, y)

    @with_lock
    @override
    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, buttons: int, modifiers: int) -> EVENT_HANDLE_STATE:
        self._prev_mouse_screen_pos = (x, y)
        if self._held_link:
            return EVENT_HANDLED

    @with_lock
    @override
    def on_mouse_scroll(self, x: int, y: int, scroll_x: float, scroll_y: float) -> EVENT_HANDLE_STATE:
        if self._held_link and self._surface_normal is not None:
            # Rotate the drag plane about the surface normal, by 0.1 radians per scroll unit
            self._plane_rotation_angle += scroll_y * 0.1
            self._update_drag_plane()
            return EVENT_HANDLED

    @with_lock
    @override
    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> EVENT_HANDLE_STATE:
        # No grabbing while the simulation is paused
        if not self._is_sim_running:
            return
        if button == MouseButton.LEFT:
            ray = self._screen_position_to_ray(x, y)
            ray_hit = self._raycaster.cast(ray[0], ray[1])
            if ray_hit is None:
                return

            # Dragging applies forces, so only a movable rigid link qualifies: a visual cast also reaches the
            # kinematic solver, whose links carry no mass.
            if ray_hit.geom is not None and isinstance(ray_hit.geom.link, RigidLink) and not ray_hit.geom.link.is_fixed:
                link = ray_hit.geom.link
                hit_env_idx = ray_hit.env_idx
                # The mass a link was built with, which a setter may only ever bring to another valid mass, so the
                # affordance costs no reading of the solver from the thread that draws it.
                mass = link.desc.mass
                # A link too light makes the drag numerically unstable
                if mass < MIN_PICKABLE_MASS:
                    gs.logger.warning(
                        f"Link '{link.name}' has very small mass ({mass:.2e}). "
                        "Skipping interaction to avoid numerical instability."
                    )
                    return

                self._held_link = link
                self._interact_env_idx = hit_env_idx
                self._env_offset = (
                    self.scene.envs_offset[hit_env_idx].astype(gs.np_float, copy=False)
                    if hit_env_idx is not None
                    else np.zeros(3, dtype=gs.np_float)
                )
                # The drag plane rotates about the surface normal on scroll
                self._surface_normal = ray_hit.normal
                self._plane_rotation_angle = 0.0
                self._prev_mouse_scene_pos = ray_hit.position
                # The drag plane goes through the grabbed point
                self._update_drag_plane()

                # The held point in the frame of the link, which is env-local (see '_env_offset')
                link_pos = tensor_to_array(link.get_pos(envs_idx=hit_env_idx, relative=False).squeeze(0))
                link_quat = tensor_to_array(link.get_quat(envs_idx=hit_env_idx, relative=False).squeeze(0))
                hit_env_local = ray_hit.position - self._env_offset
                self._held_point_local = gu.inv_transform_by_trans_quat(hit_env_local, link_pos, link_quat)

    @with_lock
    @override
    def on_mouse_release(self, x: int, y: int, button: int, modifiers: int) -> EVENT_HANDLE_STATE:
        if button == MouseButton.LEFT:
            self._held_link = None
            self._interact_env_idx = None
            self._env_offset = np.zeros(3, dtype=gs.np_float)
            self._held_point_local = None
            self._mouse_drag_plane = None
            self._prev_mouse_scene_pos = None
            self._surface_normal = None
            self._plane_rotation_angle = 0.0

    @with_lock
    @override
    def update_on_sim_step(self, advanced: bool) -> None:
        # A grabbed body is dragged through physics, so a step that did not advance the simulation releases the grip
        self._is_sim_running = advanced
        if not advanced:
            self._held_link = None
            return

        super().update_on_sim_step(advanced)

        if self._held_link:
            mouse_ray: Ray = self._screen_position_to_ray(*self._prev_mouse_screen_pos)
            assert self._mouse_drag_plane is not None
            ray_hit_plane: RayHit | None = plane_raycast(*self._mouse_drag_plane, mouse_ray)
            # The cursor ray missing the drag plane leaves the grab as it is for this step
            if ray_hit_plane is None:
                return

            self._prev_mouse_scene_pos = ray_hit_plane.position
            envs_idx = self._interact_env_idx

            if self.use_force:
                self._apply_spring_force(ray_hit_plane.position, self.scene.sim.dt)
            else:
                assert self._held_point_local is not None
                link_quat = tensor_to_array(self._held_link.get_quat(envs_idx=envs_idx, relative=False).squeeze(0))
                offset_world = gu.transform_by_quat(self._held_point_local, link_quat)
                # The cursor lies in the displayed world, the link pose is env-local (see '_env_offset')
                new_link_pos = ray_hit_plane.position - self._env_offset - offset_world
                self._held_link.entity.set_pos(new_link_pos, envs_idx=envs_idx, relative=False)

    @with_lock
    @override
    def on_draw(self) -> None:
        if self.scene.visualizer is None or not self.scene.visualizer.is_built:
            return
        # Detached at runtime, the plugin is out of viewer.plugins while a dispatch loop in flight may still walk the
        # former list and call it once more, which would create again the debug nodes on_close just cleared.
        if self not in self.viewer.plugins:
            return

        mouse_ray: Ray = self._screen_position_to_ray(*self._prev_mouse_screen_pos)

        if self._held_link:
            # The hover arrow gives way to the drag visuals once a link is held
            if self._debug_normal_node is not None:
                self.scene.clear_debug_object(self._debug_normal_node)
                self._debug_normal_node = None

            assert self._mouse_drag_plane is not None
            assert self._held_point_local is not None

            envs_idx = self._interact_env_idx
            link_pos = tensor_to_array(self._held_link.get_pos(envs_idx=envs_idx, relative=False).squeeze(0))
            link_quat = tensor_to_array(self._held_link.get_quat(envs_idx=envs_idx, relative=False).squeeze(0))
            held_point_env_local = gu.transform_by_trans_quat(self._held_point_local, link_pos, link_quat)
            held_point_world = held_point_env_local + self._env_offset

            plane_hit: RayHit | None = plane_raycast(*self._mouse_drag_plane, mouse_ray)
            if plane_hit is not None:
                control_point = plane_hit.position
                # Sphere at the control point, translated only
                sphere_T = gu.trans_to_T(control_point)
                # Cylinder from the held point to the control point
                line_T = self._compute_line_T(held_point_world, control_point)
                # Drag plane centered on the control point
                plane_T = gu.trans_R_to_T(control_point, gu.z_up_to_R(self._mouse_drag_plane[0]))

                if not self._debug_interact_nodes:
                    self._debug_interact_nodes.append(
                        self.scene.draw_debug_sphere(control_point, radius=0.01, color=self.color)
                    )
                    self._debug_interact_nodes.append(self.scene.draw_debug_mesh(self._unit_cylinder_mesh, T=line_T))
                    self._debug_interact_nodes.append(self.scene.draw_debug_mesh(self._plane_mesh, T=plane_T))
                else:
                    self.scene.update_debug_objects(self._debug_interact_nodes, (sphere_T, line_T, plane_T))
            else:
                # The cursor ray missing the drag plane hides the drag visuals
                for node in self._debug_interact_nodes:
                    self.scene.clear_debug_object(node)
                self._debug_interact_nodes.clear()

        else:
            # No link held, so no drag visuals
            for node in self._debug_interact_nodes:
                self.scene.clear_debug_object(node)
            self._debug_interact_nodes.clear()

            # Hover arrow, shown on the links a press would grab: movable, and heavy enough
            closest_hit: RayHit | None = self._raycaster.cast(mouse_ray[0], mouse_ray[1])
            link = closest_hit.geom.link if closest_hit is not None and closest_hit.geom is not None else None
            is_pickable = (
                self._is_sim_running
                and isinstance(link, RigidLink)
                and not link.is_fixed
                and link.desc.mass >= MIN_PICKABLE_MASS
            )
            if is_pickable:
                arrow_T = gu.trans_R_to_T(closest_hit.position, gu.z_up_to_R(closest_hit.normal))
                if self._debug_normal_node is None:
                    self._debug_normal_node = self.scene.draw_debug_arrow(
                        closest_hit.position, closest_hit.normal * 0.25, color=self.color
                    )
                else:
                    self.scene.update_debug_objects((self._debug_normal_node,), (arrow_T,))
            elif self._debug_normal_node is not None:
                self.scene.clear_debug_object(self._debug_normal_node)
                self._debug_normal_node = None

    @with_lock
    @override
    def on_close(self) -> None:
        # Release any held link and drop the debug visuals, so that detaching the plugin or tearing the viewer down
        # leaves no hover arrow or drag plane behind
        self._held_link = None
        if self.scene.visualizer is not None and self.scene.visualizer.is_built:
            for node in self._debug_interact_nodes:
                self.scene.clear_debug_object(node)
            if self._debug_normal_node is not None:
                self.scene.clear_debug_object(self._debug_normal_node)
        self._debug_interact_nodes.clear()
        self._debug_normal_node = None

    def _compute_line_T(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Compute transform for unit cylinder (height=1, centered at z=0) from start to end."""
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < gs.EPS:
            return gu.trans_to_T(start)
        R_basis = gu.z_up_to_R(direction / length)
        T = np.eye(4, dtype=gs.np_float)
        T[:3, 0] = R_basis[:, 0]
        T[:3, 1] = R_basis[:, 1]
        # The scaled z axis maps the local +/-0.5 of the cylinder to the start and end of the line
        T[:3, 2] = direction
        T[:3, 3] = (start + end) * 0.5
        return T

    def _update_drag_plane(self) -> None:
        if self._surface_normal is None or self._prev_mouse_scene_pos is None:
            return

        # The direction the camera looks at
        cam_forward = np.ascontiguousarray(-self.camera.matrix[:3, 2], dtype=gs.np_float)
        surface_normal_contig = np.ascontiguousarray(self._surface_normal, dtype=gs.np_float)

        # An orthonormal basis with the surface normal as z axis. The drag plane holds the surface normal and faces the
        # camera as much as it can.
        R = gu.z_up_to_R(surface_normal_contig, up=cam_forward)
        plane_normal = R[:, 0] * np.dot(R[:, 0], cam_forward) + R[:, 1] * np.dot(R[:, 1], cam_forward)
        plane_normal = plane_normal / (np.linalg.norm(plane_normal) + gs.EPS)

        if abs(self._plane_rotation_angle) > gs.EPS:
            rotation_matrix = gu.axis_angle_to_R(surface_normal_contig, self._plane_rotation_angle)
            plane_normal = gu.transform_by_R(plane_normal, rotation_matrix)

        # The drag plane goes through the grabbed point
        self._mouse_drag_plane = (plane_normal, -np.dot(plane_normal, self._prev_mouse_scene_pos))

    def _apply_spring_force(self, control_point: np.ndarray, dt: float) -> None:
        if not self._held_link:
            return
        envs_idx = self._interact_env_idx

        # Current link state, the held point and the control point, env-local (see '_env_offset')
        link_pos = tensor_to_array(self._held_link.get_pos(envs_idx=envs_idx, relative=False).squeeze(0))
        link_quat = tensor_to_array(self._held_link.get_quat(envs_idx=envs_idx, relative=False).squeeze(0))
        lin_vel = tensor_to_array(self._held_link.get_vel(envs_idx=envs_idx, relative=False).squeeze(0))
        ang_vel = tensor_to_array(self._held_link.get_ang(envs_idx=envs_idx).squeeze(0))
        held_point_env_local = gu.transform_by_trans_quat(self._held_point_local, link_pos, link_quat)
        control_point_env_local = control_point - self._env_offset

        # What the dynamics spins this link about, read live: a center of mass set at runtime moves it, and a drag
        # worked out around the authored one pulls about a point the solver does not turn on. Per environment only where
        # link info is batched, which is the only case where the grabbed one has its own.
        solver = self._held_link.solver
        envs_idx_info = self._interact_env_idx if solver.rigid_config.batch_links_info else None
        com_local = tensor_to_array(solver.get_links_COM(self._held_link.idx, envs_idx_info))[..., 0, :]
        # The grabbed link drags the rest of its kinematic tree along, so the spring carries the apparent inertia of the
        # tree at that link rather than the inertia of the link alone. Its constraint inverse weights are the inverse
        # apparent mass and inertia at its center of mass in the neutral configuration (see 'func_init_link_invweight').
        # Either is zero where the link cannot move that way, hence inverse quantities throughout.
        invweight = tensor_to_array(solver.get_links_invweight(self._held_link.idx, envs_idx_info))[..., 0, :]
        if envs_idx_info is not None:
            com_local, invweight = com_local[0], invweight[0]
        inv_mass, inv_inertia = invweight
        arm_in_world = gu.transform_by_quat(self._held_point_local - com_local, link_quat)

        pos_err_v = control_point_env_local - held_point_env_local

        # A link at rest hangs below its center of mass with the spring carrying its whole weight, so the slack alone
        # fixes the natural frequency. The correction offsets the step of free fall the softened solve settles short.
        nominal_freq = np.sqrt(GRAB_ACC / self.spring_slack)
        natural_freq = nominal_freq / max(1.0 - dt * nominal_freq, gs.EPS)

        # Approximate spring-damper along each axis
        total_impulse = np.zeros(3, dtype=gs.np_float)
        for i in range(3):
            body_point_vel = lin_vel + np.cross(ang_vel, arm_in_world)
            vel_err_v = -body_point_vel

            direction = np.zeros(3, dtype=gs.np_float)
            direction[i] = 1.0

            pos_err = np.dot(direction, pos_err_v)
            vel_err = np.dot(direction, vel_err_v)

            # Inverse of the virtual mass, the apparent inertia of the grabbed point along the direction. A grabbed
            # point that cannot move along it takes no impulse.
            arm_x_dir = np.cross(arm_in_world, direction)
            inv_virtual_mass = inv_mass + inv_inertia * np.dot(arm_x_dir, arm_x_dir)
            if inv_virtual_mass < gs.EPS:
                continue

            # A critically damped spring on the apparent mass of the grabbed point along the direction, which moves
            # every grabbed point alike, a link whose center of mass cannot translate included.
            damping_coeff = 2.0 * natural_freq
            # Solving for the impulse that lands the end-of-step velocity on the spring-damper response holds that
            # damping ratio at any stiffness. A held force would only do so while dt stays below 1 / frequency.
            softness = inv_virtual_mass / (dt * (damping_coeff + dt * natural_freq**2))
            bias_rate = natural_freq**2 / (damping_coeff + dt * natural_freq**2)
            impulse = (vel_err + bias_rate * pos_err) / (inv_virtual_mass + softness)

            lin_vel += direction * impulse * inv_mass
            ang_vel += inv_inertia * arm_x_dir * impulse

            total_impulse[i] = impulse

        # A rotation about the grabbed point leaves that point where it is, so the spring-damper above is blind to the
        # pendulum swinging under the cursor. Twice its frequency damps it at least critically, and the cap keeps a
        # grab near the center of mass, where the pendulum degenerates, from freezing rotation outright.
        arm_length = np.linalg.norm(arm_in_world)
        swing_freq = min(2.0 * np.sqrt(GRAB_ACC / (arm_length + gs.EPS)), natural_freq)
        # That swing pivots about the grabbed point, hence the inertia about it: the apparent inertia, plus the apparent
        # mass at the arm for the rotations normal to it. Solving for the end-of-step angular velocity keeps the decay
        # from overshooting when the two differ widely. The apparent inertia being isotropic, the solve splits into the
        # rotation about the arm and the rotations normal to it. A link that cannot rotate does not swing.
        torque = np.zeros(3, dtype=gs.np_float)
        if inv_inertia > gs.EPS:
            decay = 1.0 + dt * swing_freq
            ang_vel_next = ang_vel / decay
            if arm_length > gs.EPS:
                arm_dir = arm_in_world / arm_length
                ang_vel_normal = ang_vel - np.dot(ang_vel, arm_dir) * arm_dir
                # The decay of the normal rotations, scaled by 'inv_mass' like the spring-damper above. A link whose
                # center of mass cannot translate cannot swing about the grabbed point: its rotations normal to the arm
                # move that point, which the spring-damper damps already.
                decay_normal = inv_mass * decay + dt * swing_freq * inv_inertia * arm_length**2
                decay_normal_inv = inv_mass / decay_normal if inv_mass > gs.EPS else 1.0
                ang_vel_next += (decay_normal_inv - 1.0 / decay) * ang_vel_normal
            torque = (ang_vel_next - ang_vel) / (inv_inertia * dt)

        # The force acts at the grabbed point, so its moment about the center of mass swings the body to the cursor
        self._held_link.apply_external_wrench(total_impulse / dt, torque, envs_idx=envs_idx, pos=held_point_env_local)
