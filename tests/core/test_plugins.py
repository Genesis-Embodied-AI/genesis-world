import importlib
import sys
import textwrap

import pytest

import quadrants as qd

import genesis as gs
from genesis.engine.couplers import Coupler
from genesis.engine.solvers import RigidSolver
from genesis.engine.solvers.base_solver import Coupling, Solver

from ..utils.assertions import assert_allclose


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_custom_coupler(n_envs, show_viewer, tmp_path):
    DT = 0.01
    N_STEPS = 10
    SPEED = 0.5
    SLIP = 0.4

    # The coupler of an extension carries the FEM vertices along x, the rigid solver simulating its entities as usual
    package = f"coupler_plugin_{n_envs}"
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("")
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
            from genesis.engine.solvers.base_solver import Coupling
            from genesis.utils.data import ENVS, Data, DataKind, field

            from .options import ConveyorOptions, SlippingElastic

            class ConveyorState(Data, kind=DataKind.STATE):
                errno: qd.Tensor = field(int, shape=(ENVS,))

            @qd.kernel
            def kernel_carry(v_start: int, v_end: int, speed: float, vel_next: qd.Tensor):
                for i_v, i_b in qd.ndrange((v_start, v_end), vel_next.shape[1]):
                    vel_next[i_v, i_b] = qd.Vector([speed, 0.0, 0.0], dt=gs.qd_float)

            class ConveyorCoupler(Coupler[ConveyorOptions]):
                @classmethod
                def resolve_coupling(cls, options, solvers_entities):
                    return Coupling(is_fem_simulated=True)

                def check_entity(self, desc):
                    if isinstance(desc.spec.material, SlippingElastic) and desc.spec.material.slip > 1.0:
                        gs.raise_exception("The conveyor cannot carry an entity with 'slip' above 1.")

                def build(self, n_envs):
                    super().build(n_envs)
                    self.state = ConveyorState(sizes=dict(envs=self.n_envs_))
                    self.register_errors(self.state.errno, {})
                    self._is_built = True

                def couple(self):
                    for entity in self.sim.fem_solver.entities:
                        speed = self.options.speed
                        if isinstance(entity.material, SlippingElastic):
                            speed = speed * (1.0 - entity.material.slip)
                        vel_next = self.sim.fem_solver.fem_state.vertices.vel_next
                        kernel_carry(entity.v_start, entity.v_start + entity.n_vertices, speed, vel_next)
            """
        )
    )

    sys.path.insert(0, str(tmp_path))
    try:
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
            morph=gs.morphs.Box(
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
        assert_allclose(verts_displacement, (SPEED * N_STEPS * DT, 0.0, 0.0), tol=1e-6)
        slipping_displacement = slipping_box.get_verts_pos() - slipping_verts_pos_init
        assert_allclose(slipping_displacement, ((1.0 - SLIP) * SPEED * N_STEPS * DT, 0.0, 0.0), tol=1e-6)
        # Semi-implicit Euler integration of the free fall
        assert_allclose(rigid_box.get_pos(), (0.5, 0.0, 0.5 - 0.5 * 9.81 * DT**2 * N_STEPS * (N_STEPS + 1)), tol=1e-5)

        with pytest.raises(gs.GenesisException, match="MissingCoupler"):
            gs.Scene(coupler_options=options.MissingOptions(), show_viewer=False)
        with pytest.raises(gs.GenesisException, match="BaseCouplerOptions"):
            gs.Scene(coupler_options=gs.options.BaseCouplerOptions(), show_viewer=False)
    finally:
        sys.path.remove(str(tmp_path))
        for module_name in list(sys.modules):
            if module_name.startswith(package):
                del sys.modules[module_name]


@pytest.mark.required
def test_custom_coupler_constraint_solve(show_viewer):
    DT = 0.01
    N_STEPS = 10
    LIFT = 4.0
    BOX_SIZE = 0.1
    BOX_RHO = 500.0

    @qd.kernel
    def kernel_lift(lift: float, mass: float, acc_smooth: qd.Tensor, qacc: qd.Tensor, qfrc_constraint: qd.Tensor):
        for i_d, i_b in qd.ndrange(*qacc.shape):
            qacc[i_d, i_b] = acc_smooth[i_d, i_b]
            qfrc_constraint[i_d, i_b] = 0.0
            if i_d == 2:
                qacc[i_d, i_b] = acc_smooth[i_d, i_b] + lift
                qfrc_constraint[i_d, i_b] = mass * lift

    class LiftOptions(gs.options.BaseCouplerOptions):
        lift: float = 0.0

    class LiftCoupler(Coupler[LiftOptions]):
        @classmethod
        def resolve_coupling(cls, options, solvers_entities):
            return Coupling(is_rigid_constraint_solve_deferred=True)

        def build(self, n_envs):
            super().build(n_envs)
            self._is_built = True

        def couple(self):
            rigid_solver = self.sim.rigid_solver
            constraint_state = rigid_solver.constraint_solver.constraint_state
            kernel_lift(
                self.options.lift,
                BOX_RHO * BOX_SIZE**3,
                rigid_solver.dyn_state.dofs.acc_smooth,
                constraint_state.qacc,
                constraint_state.qfrc_constraint,
            )

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=LiftOptions(
            lift=LIFT,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.0, 1.0),
            camera_lookat=(0.0, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(0.0, 0.0, 0.5),
        ),
        material=gs.materials.Rigid(
            rho=BOX_RHO,
        ),
    )
    scene.build(n_envs=2)
    for _ in range(N_STEPS):
        scene.step()
    # Semi-implicit Euler integration of the acceleration the coupler solved for
    fall = 0.5 * (9.81 - LIFT) * DT**2 * N_STEPS * (N_STEPS + 1)
    assert_allclose(box.get_pos(), (0.0, 0.0, 0.5 - fall), tol=1e-5)


@pytest.mark.required
def test_custom_solver(show_viewer):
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
    assert_allclose(box.get_pos(), (0.0, 0.0, 0.5 - fall), tol=1e-5)

    # Declaring the solver leaves the scenes that do not ask for it to the built-in one
    assert not isinstance(gs.Scene(show_viewer=False).rigid_solver, LightRigidSolver)
