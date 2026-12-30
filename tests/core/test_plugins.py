import importlib
import sys
import textwrap

import numpy as np
import pytest

import quadrants as qd

import genesis as gs
from genesis.engine.couplers import Coupler
from genesis.engine.solvers import RIGID_STAGE, FEMSolver, RigidSolver
from genesis.engine.solvers.base_solver import Solver
from genesis.utils.misc import tensor_to_array
from genesis.vis.base_renderer import Renderer
from genesis.vis.rasterizer import Rasterizer

from ..utils.assertions import assert_allclose


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_custom_coupler(n_envs, plugin_registries, show_viewer, tol, tmp_path):
    DT = 0.01
    N_STEPS = 10
    SPEED = 0.5
    SLIP = 0.4

    # The coupler of an extension carries the FEM vertices along x, and bears the weight of the rigid entities from the
    # first substep on, which it runs before the rigid solver
    package = f"coupler_plugin_{n_envs}"
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text(
        textwrap.dedent(
            """\
            from genesis.options import BaseCouplerOptions

            class PackageConveyorOptions(BaseCouplerOptions["PackageConveyorCoupler"]):
                pass
            """
        )
    )
    (tmp_path / package / "options.py").write_text(
        textwrap.dedent(
            """\
            import genesis as gs
            from genesis.options import BaseCouplerOptions

            class SlippingElastic(gs.materials.FEM.Elastic):
                slip: float = 0.0

            class ConveyorOptions(BaseCouplerOptions["ConveyorCoupler"]):
                speed: float = 0.0

            class MissingOptions(BaseCouplerOptions["MissingCoupler"]):
                pass
            """
        )
    )
    (tmp_path / package / "coupler.py").write_text(
        textwrap.dedent(
            """\
            import quadrants as qd

            import genesis as gs
            from genesis.engine.couplers import Coupler
            from genesis.engine.solvers import FEM_STAGE, RIGID_STAGE, FEMSolver, RigidSolver
            from genesis.utils.data import ENVS, Data, DataKind, field

            from . import PackageConveyorOptions
            from .options import ConveyorOptions, SlippingElastic

            class ConveyorState(Data, kind=DataKind.STATE):
                errno: qd.Tensor = field(int, shape=(ENVS,))

            @qd.kernel
            def kernel_carry(v_start: int, v_end: int, speed: float, vel_next: qd.Tensor):
                for i_v, i_b in qd.ndrange((v_start, v_end), vel_next.shape[1]):
                    vel_next[i_v, i_b] = qd.Vector([speed, 0.0, 0.0], dt=gs.qd_float)

            class ConveyorCoupler(Coupler[ConveyorOptions]):
                def resolve_handover(self):
                    return {FEMSolver: FEM_STAGE.SUBSTEP_START, RigidSolver: RIGID_STAGE.SUBSTEP_START}

                def check_entity(self, desc):
                    if isinstance(desc.spec.material, SlippingElastic) and desc.spec.material.slip > 1.0:
                        gs.raise_exception("The conveyor cannot carry an entity with 'slip' above 1.")

                def build(self, n_envs):
                    super().build(n_envs)
                    self.state = ConveyorState(sizes=dict(envs=self.n_envs_))
                    self.register_errors(self.state.errno, {})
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

            class PackageConveyorCoupler(ConveyorCoupler, Coupler[PackageConveyorOptions]):
                pass
            """
        )
    )

    sys.path.insert(0, str(tmp_path))
    try:
        # The coupler of options declared in the '__init__.py' of a package is found in the modules of that package
        package_options = importlib.import_module(package).PackageConveyorOptions()
        package_scene = gs.Scene(coupler_options=package_options, show_viewer=False)
        assert type(package_scene.sim.coupler).__name__ == "PackageConveyorCoupler"

        # The options alone are imported, their coupler being found next to them
        options = importlib.import_module(f"{package}.options")

        class CustomConveyorOptions(options.ConveyorOptions):
            pass

        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=DT,
                gravity=(0.0, 0.0, -9.81),
            ),
            coupler_options=CustomConveyorOptions(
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
            material=options.SlippingElastic(
                slip=SLIP,
            ),
        )
        # The scene stays usable once the coupler refuses an entity
        with pytest.raises(gs.GenesisException, match="slip"):
            scene.add_entity(
                morph=gs.morphs.Box(size=(0.1, 0.1, 0.1)),
                material=options.SlippingElastic(slip=1.5),
            )
        rigid_box = scene.add_entity(
            gs.morphs.Box(
                size=(0.1, 0.1, 0.1),
                pos=(0.5, 0.0, 0.5),
            ),
        )
        scene.build(n_envs=n_envs)
        verts_pos_init = soft_box.get_verts_pos()
        slipping_verts_pos_init = slipping_box.get_verts_pos()
        for _ in range(N_STEPS):
            scene.step()

        verts_displacement = soft_box.get_verts_pos() - verts_pos_init
        assert_allclose(verts_displacement, (SPEED * N_STEPS * DT, 0.0, 0.0), tol=tol)
        slipping_displacement = slipping_box.get_verts_pos() - slipping_verts_pos_init
        assert_allclose(slipping_displacement, ((1.0 - SLIP) * SPEED * N_STEPS * DT, 0.0, 0.0), tol=tol)
        assert_allclose(rigid_box.get_pos(), (0.5, 0.0, 0.5), tol=tol)

        with pytest.raises(gs.GenesisException, match="MissingCoupler"):
            gs.Scene(coupler_options=options.MissingOptions(), show_viewer=False)
        with pytest.raises(gs.GenesisException, match="BaseCouplerOptions"):
            gs.Scene(coupler_options=gs.options.BaseCouplerOptions(), show_viewer=False)

        # Registering another class for the same options raises, while reloading the same qualified name replaces it
        with pytest.raises(gs.GenesisException, match="both registered"):

            class DuplicateConveyorCoupler(Coupler[options.ConveyorOptions]):
                def build(self, n_envs):
                    super().build(n_envs)

                def couple(self, i_substep):
                    pass

        coupler_mod = importlib.reload(sys.modules[f"{package}.coupler"])
        reloaded_scene = gs.Scene(coupler_options=options.ConveyorOptions(), show_viewer=False)
        assert isinstance(reloaded_scene.sim.coupler, coupler_mod.ConveyorCoupler)
    finally:
        sys.path.remove(str(tmp_path))
        for module_name in list(sys.modules):
            if module_name.startswith(package):
                del sys.modules[module_name]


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
def test_custom_renderer(n_envs, plugin_registries, show_viewer, tol):
    GRAVITY = 10.0
    DT = 0.01
    HEIGHT = 2.0

    class HeightOptions(gs.renderers.RendererOptions):
        scale: float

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
    with pytest.raises(gs.GenesisException, match="HeightRenderer"):
        scene.add_mesh_light(gs.morphs.Sphere())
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

    assert isinstance(gs.Scene(show_viewer=False).visualizer.renderer, Rasterizer)
