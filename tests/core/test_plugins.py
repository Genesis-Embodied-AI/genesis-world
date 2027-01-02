import numpy as np
import pytest
import torch

import quadrants as qd

import genesis as gs
from genesis.engine.couplers import Coupler
from genesis.engine.render_context import DynamicMesh, ScopedRenderContext, select_view_shapes
from genesis.engine.solvers import FEM_STAGE, RIGID_STAGE, FEMSolver, KinematicSolver, RigidSolver
from genesis.engine.solvers.base_solver import Solver
from genesis.engine.solvers.rigid.constraint.island import func_group_rows_by_island_per_env
from genesis.engine.solvers.rigid.constraint.solver import (
    func_cholesky_solve_per_island,
    func_hessian_and_cholesky_factor_direct,
    func_update_constraint,
)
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
def test_custom_coupler_render_context(plugin_registries, show_viewer):
    SHIFT = 0.1

    class OverlayOptions(gs.options.BaseCouplerOptions):
        pass

    class OverlayCoupler(Coupler[OverlayOptions]):
        def build(self, n_envs):
            super().build(n_envs)
            self._is_built = True

        def couple(self, i_substep):
            for mesh in self.render_context.overlays.values():
                mesh.verts[..., 1] += SHIFT
            if self.render_context.overlays:
                self.render_context.invalidate()

    class OverlayScopedRenderContext(ScopedRenderContext[OverlayCoupler]):
        def build(self):
            self.overlays: dict[int, DynamicMesh] = {}

        def set_overlay(self, i_b, mesh):
            self.overlays[i_b] = mesh
            self.invalidate()

        def update_shapes(self, envs_idx, view):
            return select_view_shapes(self.overlays.values(), view)

        def reset(self, envs_idx=None):
            super().reset(envs_idx)
            for i_b in tensor_to_array(self.sanitize_envs_idx(envs_idx)).tolist():
                self.overlays.pop(i_b, None)

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, 0.0, 0.5),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        coupler_options=OverlayOptions(),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Box(
            size=(0.15, 0.15, 0.15),
            pos=(0.0, 0.3, 0.5),
            fixed=True,
        ),
    )
    camera = scene.add_camera(
        res=(64, 64),
        pos=(1.4, 0.0, 0.5),
        lookat=(0.0, 0.0, 0.5),
        fov=45,
    )
    scene.build(n_envs=2)

    def red_mask(rgb):
        return (rgb[..., 0] > 180) & (rgb[..., 1] < 60) & (rgb[..., 2] < 60)

    rgb_init = camera.render(rgb=True)[0]
    assert not red_mask(rgb_init).any()

    # Coupler draws a per-env overlay mesh in env 1 alone
    scene.sim.coupler.render_context.set_overlay(
        1,
        DynamicMesh(
            torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=gs.tc_int, device=gs.device),
            gs.surfaces.Default(
                color=(1.0, 0.0, 0.0),
                emissive=(1.0, 0.0, 0.0),
            ),
            torch.tensor(
                [[[0.0, -0.35, 0.35], [0.0, -0.05, 0.35], [0.0, -0.05, 0.65], [0.0, -0.35, 0.65]]],
                dtype=gs.tc_float,
                device=gs.device,
            ),
            envs_idx=torch.tensor([1], dtype=gs.tc_int, device=gs.device),
        ),
    )
    rgb_added = camera.render(rgb=True)[0]
    assert red_mask(rgb_added[1]).any()
    assert_equal(rgb_added[0], rgb_init[0])

    # Stepping shifts the coupler's overlay and invalidates its render context
    scene.step()
    rgb_stepped = camera.render(rgb=True)[0]
    assert red_mask(rgb_stepped[1]).nonzero()[1].mean() > red_mask(rgb_added[1]).nonzero()[1].mean() + 1.0

    # Partial reset invokes ScopedRenderContext.reset(envs_idx) and removes env 1's overlay
    scene.reset(envs_idx=[1])
    assert_equal(camera.render(rgb=True)[0], rgb_init)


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
def test_custom_solver(plugin_registries, tmp_path, show_viewer, tol):
    DT = 0.01
    N_STEPS = 10
    GRAVITY_SCALE = 0.25
    FEM_GRAVITY_SCALE = 0.5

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

    class CustomFEMMaterial(gs.materials.FEM.Elastic):
        pass

    class CustomFEMOptions(gs.options.FEMOptions):
        gravity_scale: float = 1.0

    class CustomFEM(gs.entities.FEM):
        solver_options_cls = CustomFEMOptions
        material: CustomFEMMaterial = CustomFEMMaterial()

    class CustomFEMSolver(FEMSolver, Solver[CustomFEMOptions, CustomFEM]):
        def build(self, n_envs):
            super().build(n_envs)
            self.set_gravity((0.0, 0.0, -9.81 * self._options.gravity_scale))

    class UnregisteredOptions(gs.options.SolverOptions):
        pass

    class OrphanMaterial(gs.materials.base.Material):
        pass

    class OrphanSpec(gs.entities.Spec):
        material: OrphanMaterial = OrphanMaterial()

    # Invalid solver configurations are refused up front
    with pytest.raises(gs.GenesisException, match="sequence of SolverOptions"):
        gs.Scene(solvers=LightRigidOptions(), show_viewer=False)
    with pytest.raises(gs.GenesisException, match="both claim entity spec 'Rigid'"):
        gs.Scene(solvers=[LightRigidOptions(), gs.options.RigidOptions()], show_viewer=False)
    with pytest.raises(gs.GenesisException, match="No class is registered for UnregisteredOptions"):
        gs.Scene(solvers=[UnregisteredOptions()], show_viewer=False)

    # Combine a stock-slot replacement via convenience argument with an independent custom solver via `solvers`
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
        solvers=[
            CustomFEMOptions(
                gravity_scale=FEM_GRAVITY_SCALE,
            ),
        ],
    )
    assert scene.get_solver(LightRigidSolver) is scene.rigid_solver
    assert scene.get_solver(KinematicSolver) is scene.kinematic_solver
    assert isinstance(scene.get_solver(CustomFEMSolver), CustomFEMSolver)
    assert scene.get_solver(CustomFEMSolver) is not scene.fem_solver

    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.5),
        ),
        material=LightMaterial(),
    )
    custom_fem = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.5, 0.0, 0.5),
        ),
        material=CustomFEMMaterial(
            E=1e2,
        ),
    )
    stock_fem = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(-0.5, 0.0, 0.5),
        ),
        material=gs.materials.FEM.Elastic(
            E=1e2,
        ),
    )
    assert isinstance(box.spec, LightRigid)
    assert isinstance(custom_fem.spec, CustomFEM)
    with pytest.raises(gs.GenesisException, match="No solver of the scene simulates OrphanSpec"):
        scene.add_entity(spec=OrphanSpec(morph=gs.morphs.Box(size=(0.1, 0.1, 0.1))))

    # Export and load round-trip preserves custom solvers and their options in SceneOptions.solvers
    exported = tmp_path / "custom_solvers.gscene"
    scene.export(exported)
    restored = gs.Scene.load(exported, show_viewer=False)
    assert isinstance(restored.rigid_solver, LightRigidSolver)
    assert isinstance(restored.get_solver(CustomFEMSolver), CustomFEMSolver)
    assert_equal(restored.get_solver(CustomFEMSolver).options.gravity_scale, FEM_GRAVITY_SCALE)

    scene.build(n_envs=2)
    custom_fem_init = custom_fem.get_verts_pos()
    stock_fem_init = stock_fem.get_verts_pos()
    for _ in range(N_STEPS):
        scene.step()
    # Semi-implicit Euler free fall under each solver's own scaled gravity
    base_fall = 0.5 * 9.81 * DT**2 * N_STEPS * (N_STEPS + 1)
    assert_allclose(box.get_pos(), (0.0, 0.0, 0.5 - GRAVITY_SCALE * base_fall), tol=tol)
    assert_allclose(custom_fem.get_verts_pos() - custom_fem_init, (0.0, 0.0, -FEM_GRAVITY_SCALE * base_fall), tol=tol)
    assert_allclose(stock_fem.get_verts_pos() - stock_fem_init, (0.0, 0.0, -base_fall), tol=tol)

    # Declaring the solvers leaves stock slots untouched, while adding a custom entity instantiates its default solver
    default_scene = gs.Scene(show_viewer=False)
    assert not isinstance(default_scene.rigid_solver, LightRigidSolver)
    assert default_scene.get_solver(CustomFEMSolver) is None
    default_scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.5),
        ),
        material=CustomFEMMaterial(),
    )
    assert isinstance(default_scene.get_solver(CustomFEMSolver), CustomFEMSolver)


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
