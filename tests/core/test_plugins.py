import numpy as np
import pytest
import torch

import quadrants as qd

import genesis as gs
from genesis.engine.couplers import Coupler
from genesis.engine.render_context import DynamicMesh, Lines, Points, ScopedRenderContext, select_view_shapes
from genesis.engine.solvers import FEM_STAGE, RIGID_STAGE, FEMSolver, RigidSolver
from genesis.engine.solvers.base_solver import Solver
from genesis.engine.solvers.rigid.constraint.island import func_group_rows_by_island_per_env
from genesis.engine.solvers.rigid.constraint.solver import (
    func_cholesky_solve_per_island,
    func_hessian_and_cholesky_factor_direct,
    func_update_constraint,
)
from genesis.engine.state_change import StateChange
from genesis.options.options import Options
from genesis.utils.misc import tensor_to_array
from genesis.vis.base_renderer import Renderer
from genesis.vis.rasterizer import Rasterizer

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_custom_coupler(n_envs, plugin_registries, tmp_path, show_viewer, tol):
    DT = 0.01
    N_STEPS = 10
    SPEED = 0.5
    SLIP = 0.4

    @qd.kernel
    def kernel_carry(v_start: int, v_end: int, speed: float, vel_next: qd.Tensor):
        for i_v, i_b in qd.ndrange((v_start, v_end), vel_next.shape[1]):
            vel_next[i_v, i_b] = qd.Vector([speed, 0.0, 0.0], dt=gs.qd_float)

    class SlippingElastic(gs.materials.FEM.Elastic):
        slip: float = 0.0

    class ConveyorOptions(gs.options.BaseCouplerOptions):
        speed: float = 0.0

    # The coupler carries the FEM vertices along x, and bears the weight of the rigid entities from the first substep on,
    # which it runs before the rigid solver
    class ConveyorCoupler(Coupler[ConveyorOptions]):
        def resolve_handover(self):
            return {FEMSolver: FEM_STAGE.SUBSTEP_START, RigidSolver: RIGID_STAGE.SUBSTEP_START}

        def build(self, n_envs):
            super().build(n_envs)
            self._is_built = True

        def couple(self, i_substep):
            for entity in self.sim.fem_solver.entities:
                speed = self.options.speed
                if isinstance(entity.material, SlippingElastic):
                    speed = speed * (1.0 - entity.material.slip)
                vel_next = self.sim.fem_solver.fem_state.vertices.vel_next
                kernel_carry(entity.v_start, entity.v_start + entity.n_vertices, speed, vel_next)
            rigid_solver = self.sim.rigid_solver
            for entity in rigid_solver.entities:
                lift = -entity.get_mass() * rigid_solver.get_gravity()[..., None, :]
                rigid_solver.apply_links_external_wrench(force=lift, links_idx=entity.base_link_idx)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=ConveyorOptions(
            speed=SPEED,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.5, 1.5),
            camera_lookat=(0.25, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    soft_box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.5),
        ),
        material=gs.materials.FEM.Elastic(),
    )
    slipping_box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.5, 0.5),
        ),
        material=SlippingElastic(
            slip=SLIP,
        ),
    )
    rigid_box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.5, 0.0, 0.5),
        ),
    )
    pbd_particle = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.02, 0.02, 0.02),
            pos=(0.0, -0.5, 0.8),
        ),
        material=gs.materials.PBD.Particle(
            sampler="regular",
        ),
    )
    scene.build(n_envs=n_envs)
    verts_pos_init = soft_box.get_verts_pos()
    # A hard vertex constraint stays under the coupler's ownership on FEM_STAGE.SUBSTEP_START
    soft_box.set_vertex_constraints(
        verts_idx_local=[0],
        target_poss=verts_pos_init[..., [0], :].clone(),
    )
    slipping_verts_pos_init = slipping_box.get_verts_pos()
    pbd_pos_init = pbd_particle.get_particles_pos()
    pbd_particle.fix_particles()
    for _ in range(N_STEPS):
        scene.step()

    verts_displacement = soft_box.get_verts_pos() - verts_pos_init
    assert_allclose(verts_displacement, (SPEED * N_STEPS * DT, 0.0, 0.0), tol=tol)
    slipping_displacement = slipping_box.get_verts_pos() - slipping_verts_pos_init
    assert_allclose(slipping_displacement, ((1.0 - SLIP) * SPEED * N_STEPS * DT, 0.0, 0.0), tol=tol)
    assert_allclose(rigid_box.get_pos(), (0.5, 0.0, 0.5), tol=tol)
    assert_allclose(pbd_particle.get_particles_pos(), pbd_pos_init, tol=tol)

    # PBD link attachment is owned by PBDSolver and works independently of the active coupler
    rigid_pos_init = rigid_box.get_pos()
    pbd_particle.fix_particles_to_link(rigid_box.base_link_idx)
    rigid_box.set_dofs_velocity((0.0, SPEED, 0.0), dofs_idx_local=[0, 1, 2])
    for _ in range(N_STEPS):
        scene.step()
    pbd_pos_attached = pbd_particle.get_particles_pos()
    assert_allclose(pbd_pos_attached - pbd_pos_init, (rigid_box.get_pos() - rigid_pos_init)[..., None, :], atol=2e-5)

    pbd_particle.release_particles()
    for _ in range(N_STEPS):
        scene.step()
    fall = 0.5 * 9.81 * DT**2 * N_STEPS * (N_STEPS + 1)
    assert_allclose(pbd_particle.get_particles_pos()[..., 2] - pbd_pos_attached[..., 2], -fall, tol=tol)

    # A plugin options class sharing its short name with a built-in Genesis options class stays distinct on export/load
    class PluginEntry(Options):
        gain: float = 1.0

    class SAPCouplerOptions(gs.options.BaseCouplerOptions):
        entry: PluginEntry = PluginEntry()

    class PluginSAPCoupler(ConveyorCoupler, Coupler[SAPCouplerOptions]):
        pass

    plugin_scene = gs.Scene(
        coupler_options=SAPCouplerOptions(
            entry=PluginEntry(
                gain=2.5,
            ),
        ),
        show_viewer=False,
    )
    plugin_scene.export(tmp_path / "plugin_sap.gscene")
    restored = gs.Scene.load(tmp_path / "plugin_sap.gscene", show_viewer=False)
    assert isinstance(restored.sim.coupler, PluginSAPCoupler)
    assert_allclose(restored.options.coupler.entry.gain, 2.5, tol=tol)


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_custom_coupler_fem_full_substep(n_envs, plugin_registries, show_viewer, tol):
    DT = 0.01
    N_STEPS = 5
    SPEED = 0.5

    @qd.kernel
    def kernel_step_selected(
        v_start_skip: int,
        v_end_skip: int,
        i_b_skip: int,
        dt: float,
        speed: float,
        pos: qd.Tensor,
        vel: qd.Tensor,
        vel_next: qd.Tensor,
    ):
        for i_v, i_b in qd.ndrange(*pos.shape):
            # Poison vel_next to prove FEMSolver.substep_post_coupling does not run under FULL_SUBSTEP
            vel_next[i_v, i_b] = qd.Vector([qd.math.nan, qd.math.nan, qd.math.nan])
            if not (i_b == i_b_skip and v_start_skip <= i_v < v_end_skip):
                v = qd.Vector([speed, 0.0, 0.0])
                vel[i_v, i_b] = v
                pos[i_v, i_b] = pos[i_v, i_b] + dt * v

    class FullSubstepOptions(gs.options.BaseCouplerOptions):
        pass

    class FullSubstepCoupler(Coupler[FullSubstepOptions]):
        def resolve_handover(self):
            return {FEMSolver: FEM_STAGE.FULL_SUBSTEP}

        def build(self, n_envs):
            super().build(n_envs)
            self._is_built = True

        def couple(self, i_substep):
            fem_solver = self.sim.fem_solver
            cloth_entity = fem_solver.entities[0]
            kernel_step_selected(
                cloth_entity.v_start,
                cloth_entity.v_start + cloth_entity.n_vertices,
                1 if self.n_envs > 0 else -1,
                fem_solver.substep_dt,
                SPEED,
                fem_solver.fem_state.vertices.pos,
                fem_solver.fem_state.vertices.vel,
                fem_solver.fem_state.vertices.vel_next,
            )

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=FullSubstepOptions(),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.5, 1.0),
            camera_lookat=(0.0, 0.25, 0.5),
        ),
        show_viewer=show_viewer,
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.1,
            pos=(0.0, 0.0, 0.5),
        ),
        material=gs.materials.FEM.Cloth(),
    )
    soft_box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.5, 0.5),
        ),
        material=gs.materials.FEM.Elastic(),
    )
    scene.build(n_envs=n_envs)
    cloth_pos_init = cloth.get_verts_pos()
    cloth_vel_init = cloth.get_verts_vel()
    box_pos_init = soft_box.get_verts_pos()

    for _ in range(N_STEPS):
        scene.step()
    expected_disp = (SPEED * N_STEPS * DT, 0.0, 0.0)
    assert_allclose(soft_box.get_verts_pos() - box_pos_init, expected_disp, tol=tol)
    if n_envs == 0:
        assert_allclose(cloth.get_verts_pos() - cloth_pos_init, expected_disp, tol=tol)
    else:
        assert_allclose(cloth.get_verts_pos()[0] - cloth_pos_init[0], expected_disp, tol=tol)
        assert_equal(cloth.get_verts_pos()[1], cloth_pos_init[1])
        assert_equal(cloth.get_verts_vel()[1], cloth_vel_init[1])

    # Checkpoint save and restore keeps exact vertex states across steps, and partial reset restores the reset env alone
    saved = scene.get_state()
    cloth_pos_saved = cloth.get_verts_pos()
    box_pos_saved = soft_box.get_verts_pos()
    if n_envs > 0:
        scene.reset(envs_idx=[0])
        assert_equal(cloth.get_verts_pos()[0], cloth_pos_init[0])
        assert_equal(soft_box.get_verts_pos()[0], box_pos_init[0])
        assert_equal(soft_box.get_verts_pos()[1], box_pos_saved[1])
    for _ in range(N_STEPS):
        scene.step()
    scene.reset(saved)
    assert_equal(cloth.get_verts_pos(), cloth_pos_saved)
    assert_equal(soft_box.get_verts_pos(), box_pos_saved)


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 3])
def test_custom_coupler_render_context(n_envs, plugin_registries, show_viewer):
    SHIFT = 0.05

    class RetopoOptions(gs.options.BaseCouplerOptions):
        pass

    class RetopoCoupler(Coupler[RetopoOptions]):
        def resolve_handover(self):
            return {FEMSolver: FEM_STAGE.FULL_SUBSTEP}

        def build(self, n_envs):
            super().build(n_envs)
            self._is_built = True

        def couple(self, i_substep):
            for replacement in self.render_context.replacements.values():
                replacement.verts[..., 1] += SHIFT
            if self.render_context.replacements:
                self.render_context.invalidate()

    class RetopoScopedRenderContext(ScopedRenderContext[RetopoCoupler]):
        def build(self):
            self.replacements: dict[int, DynamicMesh] = {}

        def set_replacement(self, i_b, replacement):
            self.replacements[i_b] = replacement
            self.invalidate()

        def update_shapes(self, envs_idx, view):
            return select_view_shapes(self.replacements.values(), view)

        def reset(self, envs_idx=None):
            super().reset(envs_idx)
            for i_b in tensor_to_array(self.sanitize_envs_idx(envs_idx)).tolist():
                self.replacements.pop(i_b, None)

    scene = gs.Scene(
        fem_options=gs.options.FEMOptions(
            vis=gs.options.FEMVisOptions(
                constraints=True,
            ),
        ),
        vis_options=gs.options.VisOptions(
            segmentation_level="entity",
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 0.0, 0.5),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        coupler_options=RetopoOptions(),
        show_viewer=show_viewer,
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.1,
            pos=(0.0, -0.2, 0.5),
        ),
        material=gs.materials.FEM.Cloth(),
    )
    other_cloth = scene.add_entity(
        morph=gs.morphs.Sphere(
            radius=0.1,
            pos=(0.0, 0.2, 0.5),
        ),
        material=gs.materials.FEM.Cloth(),
    )
    camera = scene.add_camera(
        res=(64, 64),
        pos=(1.4, 0.0, 0.5),
        lookat=(0.0, 0.0, 0.5),
        fov=45,
    )
    scene.build(n_envs=n_envs)
    coupler, fem_solver = scene.sim.coupler, scene.sim.fem_solver
    assert isinstance(coupler.render_context, RetopoScopedRenderContext)

    # Pin one vertex on each cloth with an offset target so both point and line constraint markers are drawn
    for entity in (cloth, other_cloth):
        target_pos = entity.get_verts_pos()[..., [0], :] + torch.tensor(
            [0.0, 0.0, 0.1], dtype=gs.tc_float, device=gs.device
        )
        entity.set_vertex_constraints(verts_idx_local=[0], target_poss=target_pos)
    scene.reset(scene.get_state())

    entities_seg_idx = {entity_idx: seg_idx for seg_idx, entity_idx in scene.segmentation_idx_dict.items()}
    cloth_seg = entities_seg_idx[cloth.idx]
    other_seg = entities_seg_idx[other_cloth.idx]

    def render_seg():
        _, _, seg, _ = camera.render(rgb=False, segmentation=True)
        return seg if n_envs > 0 else seg[None]

    def get_markers_count_per_env():
        markers = scene.sim.render_context.get_markers()
        points_marker = next(shape for shape in markers if isinstance(shape, Points))
        lines_marker = next(shape for shape in markers if isinstance(shape, Lines))
        return points_marker.is_active.sum(dim=1), lines_marker.is_active.sum(dim=1)

    seg_init = render_seg()
    cloth_mask_init = seg_init == cloth_seg
    other_mask_init = seg_init == other_seg
    assert cloth_mask_init[0].any() and other_mask_init[0].any()
    assert_equal(seg_init, np.broadcast_to(seg_init[0], seg_init.shape))
    pts_cnt, lines_cnt = get_markers_count_per_env()
    assert_equal(pts_cnt, 2)
    assert_equal(lines_cnt, 2)

    # Hide cloth in selected environments while keeping other_cloth and its markers visible everywhere
    replaced_envs = (1, 2) if n_envs > 0 else (0,)
    if n_envs > 0:
        cloth.set_visible(False, envs_idx=list(replaced_envs))
        assert_equal(cloth.get_visible(), [True, False, False])
    else:
        cloth.set_visible(False)
        assert_equal(cloth.get_visible(), False)
    seg_hidden = render_seg()
    assert_equal(seg_hidden == other_seg, other_mask_init)
    if n_envs > 0:
        assert_equal(seg_hidden[0] == cloth_seg, cloth_mask_init[0])
        assert not (seg_hidden[1:] == cloth_seg).any()
        pts_cnt, lines_cnt = get_markers_count_per_env()
        assert_equal(pts_cnt, [2, 1, 1])
        assert_equal(lines_cnt, [2, 1, 1])
    else:
        assert not (seg_hidden[0] == cloth_seg).any()
        pts_cnt, lines_cnt = get_markers_count_per_env()
        assert_equal(pts_cnt, [1])
        assert_equal(lines_cnt, [1])

    # Coupler draws a larger replacement quad for cloth in the replaced environments
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=gs.tc_int, device=gs.device)
    for i_b in replaced_envs:
        verts = torch.tensor(
            [[[0.0, -0.35, 0.3], [0.0, -0.05, 0.3], [0.0, -0.05, 0.7], [0.0, -0.35, 0.7]]],
            dtype=gs.tc_float,
            device=gs.device,
        )
        coupler.render_context.set_replacement(
            i_b,
            DynamicMesh(
                faces,
                gs.surfaces.Default(),
                verts,
                seg_keys=cloth.vgeoms[0].seg_keys,
                envs_idx=torch.tensor([i_b], dtype=gs.tc_int, device=gs.device),
                invalidated_by={fem_solver: (StateChange.GEOMETRY,)},
            ),
        )
    seg_replaced = render_seg()
    for i_b in replaced_envs:
        assert (seg_replaced[i_b] == cloth_seg).sum() > 2 * cloth_mask_init[0].sum()
    if n_envs > 0:
        assert_equal(seg_replaced[0], seg_init[0])

    # Stepping moves the coupler's replacement meshes right in the image without affecting unreplaced environments
    scene.step()
    seg_stepped = render_seg()
    for i_b in replaced_envs:
        assert (seg_stepped[i_b] == cloth_seg).nonzero()[1].mean() > (seg_replaced[i_b] == cloth_seg).nonzero()[
            1
        ].mean() + 1.0
    if n_envs > 0:
        assert_equal(seg_stepped[0], seg_init[0])

        # Partial reset restores original cloth and markers only in the reset environment
        scene.reset(envs_idx=[1])
        assert_equal(cloth.get_visible(), [True, True, False])
        seg_partial = render_seg()
        assert_equal(seg_partial[0], seg_init[0])
        assert_equal(seg_partial[1], seg_init[0])
        assert_equal(seg_partial[2], seg_stepped[2])
        pts_cnt, lines_cnt = get_markers_count_per_env()
        assert_equal(pts_cnt, [2, 2, 1])
        assert_equal(lines_cnt, [2, 2, 1])

    scene.reset()
    assert_equal(render_seg(), seg_init)
    pts_cnt, lines_cnt = get_markers_count_per_env()
    assert_equal(pts_cnt, 2)
    assert_equal(lines_cnt, 2)


@pytest.mark.required
@pytest.mark.parametrize("model_name", ["long_chain"])
@pytest.mark.parametrize(
    "constraint_solver, enable_mujoco_compatibility",
    [
        # The compatibility mode integrates the forces the coupler solved for, and the default one its accelerations
        (gs.constraint_solver.Newton, True),
        (gs.constraint_solver.CG, False),
    ],
)
def test_custom_coupler_constraint_solve(
    xml_path, constraint_solver, enable_mujoco_compatibility, plugin_registries, show_viewer, tol
):
    DT = 0.01
    N_STEPS = 10
    LIFT = 4.0
    BOX_SIZE = 0.1
    BOX_RHO = 500.0

    @qd.kernel
    def kernel_lift(
        lift: float,
        mass: float,
        dof_z: int,
        n_rows: qd.Tensor,
        acc_smooth: qd.Tensor,
        qacc: qd.Tensor,
        qfrc_constraint: qd.Tensor,
    ):
        for i_d, i_b in qd.ndrange(*qacc.shape):
            qacc[i_d, i_b] = acc_smooth[i_d, i_b]
            qfrc_constraint[i_d, i_b] = 0.0
            if i_d == dof_z and n_rows[i_b] > 0:
                qacc[i_d, i_b] = acc_smooth[i_d, i_b] + lift
                qfrc_constraint[i_d, i_b] = mass * lift

    class LiftOptions(gs.options.BaseCouplerOptions):
        lift: float = 0.0

    class LiftCoupler(Coupler[LiftOptions]):
        def resolve_handover(self):
            return {RigidSolver: RIGID_STAGE.CONSTRAINT_SOLVE}

        def build(self, n_envs):
            super().build(n_envs)
            self._is_built = True

        def couple(self, i_substep):
            rigid_solver = self.sim.rigid_solver
            constraint_state = rigid_solver.constraint_solver.constraint_state
            kernel_lift(
                self.options.lift,
                BOX_RHO * BOX_SIZE**3,
                rigid_solver.entities[1].dof_start + 2,
                constraint_state.n_rows,
                rigid_solver.dyn_state.dofs.acc_smooth,
                constraint_state.qacc,
                constraint_state.qfrc_constraint,
            )

    class MisplacedOptions(gs.options.BaseCouplerOptions):
        pass

    class MisplacedCoupler(LiftCoupler, Coupler[MisplacedOptions]):
        def resolve_handover(self):
            return {FEMSolver: RIGID_STAGE.CONSTRAINT_SOLVE}

    # A solver hands over at one of its own stages alone
    with pytest.raises(gs.GenesisException, match="FEMSolver"):
        gs.Scene(coupler_options=MisplacedOptions(), show_viewer=False).build()

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=LiftOptions(
            lift=LIFT,
        ),
        rigid_options=gs.options.RigidOptions(
            constraint_solver=constraint_solver,
            integrator=gs.integrator.implicitfast,
            enable_mujoco_compatibility=enable_mujoco_compatibility,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.5, 1.0),
            camera_lookat=(0.5, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(0.0, 0.0, 0.5),
        ),
        material=gs.materials.Rigid(
            rho=BOX_RHO,
        ),
    )
    # Resting into the plane so contact constraints are assembled before 'couple' runs
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(1.0, 0.0, 0.45 * BOX_SIZE),
        ),
        material=gs.materials.Rigid(
            rho=BOX_RHO,
        ),
    )
    # The rigid solver factors the mass matrix of a scene holding a long chain in another way
    scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
            pos=(-1.0, 0.0, 1.5),
        ),
    )
    scene.build(n_envs=2)
    for _ in range(N_STEPS):
        scene.step()
    # Semi-implicit Euler integration of the acceleration the coupler solved for, gated on assembled constraints.
    # The pose of a link lags the integration by one step in compatibility mode, unlike the configuration.
    fall = 0.5 * (9.81 - LIFT) * DT**2 * N_STEPS * (N_STEPS + 1)
    assert_allclose(box.get_qpos()[..., :3], (0.0, 0.0, 0.5 - fall), tol=tol)

    # Verify extra_hessian and func_update_constraint hooks on Newton's direct island Cholesky path
    if constraint_solver == gs.constraint_solver.Newton:
        EXTRA_DIAG = 10.0

        @qd.data_oriented
        class DiagonalExtraHessian:
            has_extra_hessian = True

            def __init__(self, shift: float):
                self.shift = shift

            @qd.func
            def func_add_island_hessian_per_island(
                self,
                i_b: int,
                i_island: int,
                island_state,
                constraint_state,
                rigid_config: qd.template(),
            ):
                start = island_state.dof_slices.start[i_island, i_b]
                n_dofs = island_state.dof_slices.n_items[i_island, i_b]
                for i_slot in range(n_dofs):
                    i_d = island_state.dofs_idx[start + i_slot, i_b]
                    constraint_state.nt_H[i_b, i_d, i_d] = constraint_state.nt_H[i_b, i_d, i_d] + self.shift

        @qd.kernel
        def kernel_check_hooks(
            rhs: qd.types.ndarray(),
            out: qd.types.ndarray(),
            cost: qd.types.ndarray(),
            Ma: qd.types.ndarray(),
            dyn_state,
            island_state,
            constraint_state,
            rigid_info,
            rigid_config: qd.template(),
            extra_hessian: qd.template(),
        ):
            n_envs = cost.shape[0]
            func_update_constraint(
                constraint_state.qacc,
                Ma,
                cost,
                dyn_state,
                island_state,
                constraint_state,
                rigid_info,
                rigid_config,
                n_envs,
            )
            N_LANES = qd.static(32 if rigid_config.enable_cooperative_constraint_kernels else 1)
            if qd.static(rigid_config.enable_cooperative_constraint_kernels):
                qd.loop_config(block_dim=N_LANES)
            for i_b, tid in qd.ndrange(n_envs, N_LANES):
                func_group_rows_by_island_per_env(i_b, tid, island_state, constraint_state, rigid_info, rigid_config)
            for i_b in range(n_envs):
                for i_island in range(island_state.n_islands[i_b]):
                    constraint_state.island.is_improved[i_island, i_b] = True
            func_hessian_and_cholesky_factor_direct(
                island_state,
                constraint_state,
                rigid_info,
                rigid_config,
                compute_envelope=True,
                extra_hessian=extra_hessian,
            )
            for i_b in range(n_envs):
                for i_island in range(island_state.n_islands[i_b]):
                    func_cholesky_solve_per_island(
                        i_b, i_island, rhs, out, island_state, constraint_state, rigid_config
                    )

        rigid_solver = scene.rigid_solver
        n_dofs = rigid_solver.n_dofs_
        rhs = np.zeros((n_dofs, 2), dtype=gs.np_float)
        rhs[box.dof_start + 2, :] = 1.0
        out = np.zeros_like(rhs)
        cost = np.zeros((2,), dtype=gs.np_float)
        Ma = np.zeros_like(rhs)
        kernel_check_hooks(
            rhs,
            out,
            cost,
            Ma,
            rigid_solver.dyn_state,
            rigid_solver.island_state,
            rigid_solver.constraint_solver.constraint_state,
            rigid_solver.rigid_info,
            rigid_solver.rigid_config,
            DiagonalExtraHessian(EXTRA_DIAG),
        )
        # Box z-DOF has zero contacts, so (M + EXTRA_DIAG * I)^{-1} e_z = 1 / (m_box + EXTRA_DIAG)
        assert_allclose(out[box.dof_start + 2], 1.0 / (BOX_RHO * BOX_SIZE**3 + EXTRA_DIAG), tol=tol)
        assert (cost >= 0.0).all()


@pytest.mark.required
def test_custom_solver(plugin_registries, show_viewer, tol):
    DT = 0.01
    N_STEPS = 10
    GRAVITY_SCALE = 0.25

    class LightMaterial(gs.materials.Rigid):
        pass

    class LightRigid(gs.entities.Rigid):
        material: LightMaterial = LightMaterial()

    class LightRigidOptions(gs.options.RigidOptions):
        gravity_scale: float = 1.0

    class LightRigidSolver(RigidSolver, Solver[LightRigidOptions]):
        def build(self, n_envs):
            super().build(n_envs)
            self.set_gravity((0.0, 0.0, -9.81 * self._options.gravity_scale))

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        rigid_options=LightRigidOptions(
            gravity_scale=GRAVITY_SCALE,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.0, 1.0),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.5),
        ),
        material=LightMaterial(),
    )
    assert isinstance(box.spec, LightRigid)
    scene.build(n_envs=2)
    for _ in range(N_STEPS):
        scene.step()
    # Semi-implicit Euler integration of the free fall
    fall = 0.5 * GRAVITY_SCALE * 9.81 * DT**2 * N_STEPS * (N_STEPS + 1)
    assert_allclose(box.get_pos(), (0.0, 0.0, 0.5 - fall), tol=tol)

    # Declaring the solver leaves the scenes that do not ask for it to the built-in one
    assert not isinstance(gs.Scene(show_viewer=False).rigid_solver, LightRigidSolver)


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_custom_renderer(n_envs, plugin_registries, tmp_path, show_viewer, tol, caplog):
    GRAVITY = 10.0
    DT = 0.01
    HEIGHT = 2.0

    class HeightOptions(gs.renderers.RendererOptions):
        scale: float
        background: gs.surfaces.Surface | None = None

    # The color of every pixel is the height of the first entity of the environment, the rasterizer drawing the rest
    class HeightRenderer(Renderer[HeightOptions]):
        is_batched = True

        def add_camera(self, camera):
            self._visualizer.rasterizer.add_camera(camera)

        def update_camera(self, camera):
            self._visualizer.rasterizer.update_camera(camera)

        def render_camera(self, camera, rgb=True, depth=False, segmentation=False, normal=False, antialiasing=False):
            images = self._visualizer.rasterizer.render_camera(
                camera, rgb=False, depth=depth, segmentation=segmentation, normal=normal
            )
            if rgb:
                height = tensor_to_array(self._visualizer.scene.entities[0].get_pos())[..., 2]
                color = self._options.scale * height[..., None, None, None]
                images = images._replace(rgb=np.broadcast_to(color, (*height.shape, *camera.res[::-1], 3)))
            return images

    hdr_path = tmp_path / "sky.hdr"
    hdr_path.touch()
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, 0.0, 2.0),
            camera_lookat=(0.0, 0.0, 2.0),
        ),
        renderer=HeightOptions(
            scale=100.0,
            background=gs.surfaces.Default(
                emissive_texture=gs.textures.ImageTexture(
                    image_path=str(hdr_path),
                    encoding="linear",
                ),
            ),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.5, 0.5, 0.5),
            pos=(0.0, 0.0, HEIGHT),
        ),
    )
    camera, debug_camera = (
        scene.add_camera(
            res=(32, 24),
            pos=(3.0, 0.0, HEIGHT),
            lookat=(0.0, 0.0, HEIGHT),
            debug=debug,
        )
        for debug in (False, True)
    )
    scene.build(n_envs=n_envs)

    N_STEPS = 10
    for _ in range(N_STEPS):
        scene.step()
    rgb, depth, segmentation, _ = camera.render(depth=True, segmentation=True)
    # The semi-implicit scheme falls by g * dt^2 * n * (n + 1) / 2
    height = HEIGHT - 0.5 * GRAVITY * DT**2 * N_STEPS * (N_STEPS + 1)
    assert_allclose(rgb, 100.0 * height, tol=tol)
    assert_allclose(depth[..., 12, 16], 2.75, tol=1e-3)
    assert (segmentation[..., 12, 16] > 0).all() and (segmentation[..., 0, 0] == 0).all()

    # A debug camera is drawn by the rasterizer
    debug_rgb, *_ = debug_camera.render()
    assert np.ptp(debug_rgb) > 10

    # The options of the renderer travel with the scene, but for the texture of an HDR file, which no file can carry
    with caplog.at_level("WARNING"):
        scene.export(tmp_path / "renderer.gscene")
    assert "emissive_texture" in caplog.text
    restored = gs.Scene.load(tmp_path / "renderer.gscene", show_viewer=False)
    assert isinstance(restored.visualizer.renderer, HeightRenderer)
    assert restored.options.renderer.background.emissive_texture is None

    # A renderer that cannot render the environments apart requires a camera bound to one of them
    class SingleEnvOptions(HeightOptions):
        pass

    class SingleEnvRenderer(HeightRenderer, Renderer[SingleEnvOptions]):
        is_batched = False

    scene_single_env = gs.Scene(renderer=SingleEnvOptions(scale=1.0), show_viewer=False)
    scene_single_env.add_camera()
    with pytest.raises(gs.GenesisException, match="SingleEnvRenderer"):
        scene_single_env.build(n_envs=2)

    assert isinstance(gs.Scene(show_viewer=False).visualizer.renderer, Rasterizer)
