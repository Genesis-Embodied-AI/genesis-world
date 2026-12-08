from typing import Any, Literal

import numpy as np
from pydantic import Field, PrivateAttr, StrictBool, StrictInt, field_validator, model_validator

import genesis as gs
from genesis.typing import NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt, StrEnumType, Vec3FType

from .options import Bind, Options

############################ Top level: simulator and coupler ############################
"""
Simulator options specifies the global settings for the simulator and the coupler options specifies whether the
coupling between pairs of solvers is enabled.
"""


class SimOptions(Options):
    """
    Options configuring the top-level simulator.

    Note
    ----
    `SimOptions` specifies the global settings for the simulator. Some parameters exist both in `SimOptions` and
    `SolverOptions`. In this case, if such parameters are given in `SolverOptions`, it will override the one specified
    in `SimOptions` for this specific solver. For example, if `dt` is only given in `SimOptions`, it will be shared by
    all the solvers, while a solver given its own `dt` integrates over that interval instead, and the number of
    substeps of every solver follows from it.

    Parameters
    ----------
    dt : float, optional
        Time duration for each simulation step in seconds. Defaults to 1e-2.
    substeps : int, optional
        Number of substeps per simulation step, i.e. how many times each solver integrates per `scene.step()`. More
        substeps buy accuracy and stability, at a runtime cost that grows linearly with the count in the worst case
        though sub-linearly in practice. Setting both this and a solver `dt` that implies a different count raises an
        exception. Defaults to 1.
    gravity : tuple, optional
        Gravity force in N/kg. Defaults to (0.0, 0.0, -9.81).
    requires_grad : bool, optional
        Whether to enable differentiable mode. Defaults to False.
    use_hydroelastic_contact : bool, optional
        Whether to use hydroelastic contact. Defaults to False.
    enable_mujoco_compatibility : bool, optional
        Whether the rigid solver reproduces the dynamics of MuJoCo to floating-point tolerance, which validates a scene
        against that reference at the cost of the speed and the robustness Genesis adds beyond it. It serves validation
        and debugging, never production. A scene enabling it holds rigid and kinematic entities alone, refuses the SAP
        and IPC couplers, and is not differentiable. Defaults to False.
    """

    dt: PositiveFloat = Field(default=1e-2, frozen=True)
    substeps: PositiveInt = Field(default=1, frozen=True)
    gravity: Vec3FType = Field(default=(0.0, 0.0, -9.81), frozen=True)
    requires_grad: StrictBool = Field(default=False, frozen=True)
    enable_mujoco_compatibility: StrictBool = Field(default=False, frozen=True)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.enable_mujoco_compatibility and self.requires_grad:
            gs.raise_exception("'enable_mujoco_compatibility' cannot be True when 'requires_grad' is True.")


class BaseCouplerOptions(Options):
    """
    Base class for all coupler options.
    """

    pass


class LegacyCouplerOptions(BaseCouplerOptions):
    """
    Options configuring the inter-solver coupling.

    Parameters
    ----------
    rigid_mpm : bool, optional
        Whether to enable coupling between rigid and MPM solvers. Defaults to True.
    rigid_sph : bool, optional
        Whether to enable coupling between rigid and SPH solvers. Defaults to True. The liquid sampled inside a coupled
        rigid body, or within half a particle size of its surface, is removed when the scene is built, with a warning.
        Moving liquid inside a coupled body afterwards, for instance by setting its position, is unsupported.
    rigid_pbd : bool, optional
        Whether to enable coupling between rigid and PBD solvers. Defaults to True.
    rigid_fem : bool, optional
        Whether to enable coupling between rigid and FEM solvers. Defaults to True.
    mpm_sph : bool, optional
        Whether to enable coupling between MPM and SPH solvers. Defaults to True.
    mpm_pbd : bool, optional
        Whether to enable coupling between MPM and PBD solvers. Defaults to True.
    fem_mpm : bool, optional
        Whether to enable coupling between FEM and MPM solvers. Defaults to True.
    fem_sph : bool, optional
        Whether to enable coupling between FEM and SPH solvers. Defaults to True. The liquid sampled inside a coupled
        FEM body, or within half a particle size of its surface, is removed when the scene is built, with a warning.
        Moving liquid inside a coupled body afterwards, for instance by setting its position, is unsupported.
    """

    rigid_mpm: StrictBool = Field(default=True, frozen=True)
    rigid_sph: StrictBool = Field(default=True, frozen=True)
    rigid_pbd: StrictBool = Field(default=True, frozen=True)
    rigid_fem: StrictBool = Field(default=True, frozen=True)
    mpm_sph: StrictBool = Field(default=True, frozen=True)
    mpm_pbd: StrictBool = Field(default=True, frozen=True)
    fem_mpm: StrictBool = Field(default=True, frozen=True)
    fem_sph: StrictBool = Field(default=True, frozen=True)


class SAPCouplerOptions(BaseCouplerOptions):
    """
    Options configuring the inter-solver coupling for the Semi-Analytic Primal (SAP) contact solver used in Drake.

    Note
    ----
    Paper reference: https://arxiv.org/abs/2110.10107
    Drake reference: https://drake.mit.edu/release_notes/v1.5.0.html

    Parameters
    ----------
    n_sap_iterations : int, optional
        Maximum number of Newton iterations of the SAP solver in each substep, which stops earlier once it converges. A
        smaller value bounds the cost of a substep, at the risk of returning velocities that do not satisfy the contacts
        and that inject energy into resting contacts. Defaults to 100.
    n_pcg_iterations : int, optional
        Number of iterations for the Preconditioned Conjugate Gradient solver. Defaults to 100.
    n_linesearch_iterations : int, optional
        Maximum number of iterations of the exact line search of each Newton iteration, which stops earlier once it
        meets its tolerance, usually within a few iterations. A smaller value bounds the cost of a Newton iteration, at
        the risk of taking a step short of the minimum of the cost along the Newton direction, which can stall the
        Newton iterations. Defaults to 100.
    sap_convergence_atol : float, optional
        Absolute tolerance of the SAP solve on the norm of the gradient of its cost, in momentum units, added to the
        relative one. A larger value stops the solves of scenes moving slowly earlier, at the cost of accuracy near
        rest. Defaults to None, which leaves the relative tolerance alone.
    sap_convergence_rtol : float, optional
        Tolerance of the SAP solve on the norm of the gradient of its cost relative to the momentum of the scene, and on
        the share of each kinematic tree and FEM entity relative to its own momentum and the impulses it receives. A
        smaller value solves the contacts more accurately, so that resting contacts slip less within a step, at the cost
        of more Newton iterations per substep. Defaults to None, which takes 1e-4 in double precision and 1e-3 in single
        precision: single precision with its default runs fastest, while double precision solves about ten times more
        accurately for a quarter to two thirds more Newton iterations. A solve also stops once its iterations no longer
        decrease its cost, which bounds the accuracy any value can reach to the precision of the simulation.
    sap_taud : float, optional
        Dissipation time scale for SAP. Defaults to 0.1.
    sap_beta : float, optional
        Stiffness of the contacts of rigid bodies, as the time a resting body takes to settle on what it rests on, in
        substeps. A smaller value makes the contacts stiffer, so that bodies sink less into each other and rock less
        under a push, at the cost of a less robust solve that may take more iterations. A larger value softens them:
        the penetration grows with the square of this value. On the floor, the fixed stiffness of the contact of each
        vertex also bounds how stiff the contact of a heavy body gets. Defaults to 0.125, which keeps resting bodies
        less than a tenth of a millimeter deep at usual substeps.
    sap_sigma : float, optional
        Friction regularization parameter for SAP. Defaults to 1e-3.
    enable_lagged_friction : bool, optional
        Whether the friction of each contact scales with its normal force of the previous substep rather than with the
        normal force solved within the substep. Lagged friction keeps sliding bodies on the surface they slide on,
        decelerating at the rate of Coulomb friction, where SAP friction lifts them off it at a speed growing with
        their sliding speed. In exchange, the friction lags one substep behind changes of the normal force, so that it
        grips harder on impact, and sticking contacts under load creep at a speed up to `stiction_tolerance`. Defaults
        to True.
    stiction_tolerance : float, optional
        Sliding speed below which lagged friction holds a contact as sticking, in m/s. A smaller value lets sticking
        contacts creep less, at the cost of more Newton iterations per substep. Ignored without lagged friction.
        Defaults to 1e-4.
    pcg_threshold : float, optional
        Threshold of the Preconditioned Conjugate Gradient solver on the squared residual of each Newton step, relative
        to its initial value. A smaller value takes fewer and more accurate Newton steps, each costing more conjugate
        gradient iterations, for the same converged result. A value below the square of the precision of the simulation
        acts as that square. Defaults to 1e-2.
    linesearch_ftol : float, optional
        Line search sufficient value close to zero for exact linesearch. Defaults to 1e-6.
    linesearch_max_step_size : float, optional
        Maximum step size for exact linesearch. Defaults to 1.5.
    hydroelastic_stiffness : float, optional
        Stiffness for hydroelastic contact. It also bounds the stiffness of the contact of FEM entities with the floor,
        which otherwise follows the hydroelastic modulus of their material. The floor is the rigid ground plane of the
        scene, which must be a single fixed plane facing up, and the surface vertices of FEM entities and the vertices
        of rigid bodies touch it. A scene without one has no floor. Defaults to 1e8.
    enable_fem_self_collision : bool, optional
        Whether a FEM entity collides with itself where distant parts of it meet, such as a long soft body folding onto
        itself. Distinct FEM entities always collide. Disabling it skips the contact search of a lone FEM entity against
        itself, a cost growing with the resolution of its mesh. With several FEM entities, their contact search still
        runs, and only the contacts within each entity are dropped. Disable it when FEM entities never fold onto
        themselves. Defaults to True.
    enable_fem_neutral_collision : bool, optional
        Whether the parts of a FEM entity adjacent in its rest shape also collide with each other, when
        `enable_fem_self_collision` is on. Enable it for a thin body whose faces get pressed together. It multiplies the
        collision pairs of fine meshes, which then need a much larger `max_collision_pairs`. Defaults to False.
    max_collision_pairs : int, optional
        Maximum number of collision pairs of each kind of contact in each environment: the pairs of overlapping bounding
        boxes the contact detection tests, and the pairs of elements, or of an element and the floor, that may touch. A
        larger value covers larger or more finely meshed contact patches, at the cost of memory proportional to it and
        to the number of environments, capped by the most pairs the scene can produce. Exceeding it at runtime halts
        the simulation with an error naming this option. Defaults to 32768.
    max_contacts : int, optional
        Maximum number of contact points of each kind of contact in each environment. A larger value covers larger or
        more finely meshed contact patches, at the cost of memory proportional to it and to the number of environments,
        capped by the most contact points the scene can produce. Exceeding it at runtime halts the simulation with an
        error naming this option. Defaults to 4096.
    """

    n_sap_iterations: PositiveInt = Field(default=100, frozen=True)
    n_pcg_iterations: PositiveInt = Field(default=100, frozen=True)
    n_linesearch_iterations: PositiveInt = Field(default=100, frozen=True)
    sap_convergence_atol: PositiveFloat | None = Field(default=None, frozen=True)
    sap_convergence_rtol: PositiveFloat | None = Field(default=None, frozen=True)
    sap_taud: PositiveFloat = Field(default=0.1, frozen=True)
    sap_beta: PositiveFloat = Field(default=0.125, frozen=True)
    sap_sigma: PositiveFloat = Field(default=1e-3, frozen=True)
    enable_lagged_friction: StrictBool = Field(default=True, frozen=True)
    stiction_tolerance: PositiveFloat = Field(default=1e-4, frozen=True)
    pcg_threshold: PositiveFloat = Field(default=1e-2, frozen=True)
    linesearch_ftol: PositiveFloat = Field(default=1e-6, frozen=True)
    linesearch_max_step_size: PositiveFloat = Field(default=1.5, frozen=True)
    hydroelastic_stiffness: PositiveFloat = Field(default=1e8, frozen=True)
    enable_fem_self_collision: StrictBool = Field(default=True, frozen=True)
    enable_fem_neutral_collision: StrictBool = Field(default=False, frozen=True)
    max_collision_pairs: NonNegativeInt = Field(default=32768, frozen=True)
    max_contacts: NonNegativeInt = Field(default=4096, frozen=True)


class IPCCouplerOptions(BaseCouplerOptions):
    """
    Options configuring the Incremental Potential Contact (IPC) coupler.

    Time step, gravity, and differentiable simulation mode are derived from ``SimOptions``
    (``dt``, ``gravity``, ``requires_grad``) and should not be set here.

    Parameters
    ----------
    Newton Solver Options
    ---------------------
    newton_max_iterations : int, optional
        Maximum iterations for Newton solver. Defaults to None (use libuipc default: 1024).
    newton_min_iterations : int, optional
        Minimum iterations for Newton solver. Defaults to None (use libuipc default: 1).
    newton_tolerance : float, optional
        Velocity tolerance for Newton solver convergence. Defaults to None (use libuipc default: 0.05).
    newton_ccd_tolerance : float, optional
        CCD (Continuous Collision Detection) tolerance for Newton solver. Defaults to None (use libuipc default: 1.0).
    newton_use_adaptive_tolerance : bool, optional
        Whether Newton solver should use adaptive tolerance. Defaults to None (use libuipc default: False).
    newton_translation_tolerance : float, optional
        Translation rate tolerance for Newton solver. Defaults to None (use libuipc default: 0.1).
    newton_semi_implicit_enable : bool, optional
        Whether to enable semi-implicit Newton solver mode. Defaults to None (use libuipc default: False).
    newton_semi_implicit_beta_tolerance : float, optional
        Beta tolerance for semi-implicit Newton solver. Defaults to None (use libuipc default: 1e-3).

    Line Search Options
    -------------------
    n_linesearch_iterations : int, optional
        Maximum iterations for line search. Defaults to None (use libuipc default: 8).
    linesearch_report_energy : bool, optional
        Whether to report energy during line search. Defaults to None (use libuipc default: False).

    Linear System Options
    ---------------------
    linear_system_solver : str, optional
        Linear system solver type. Options: 'linear_pcg', 'direct', etc. Defaults to None (use libuipc default: 'linear_pcg').
    linear_system_tolerance : float, optional
        Tolerance for linear system solver. Defaults to None (use libuipc default: 1e-3).

    Contact Options
    ---------------
    contact_enable : bool, optional
        Whether to enable contact detection. Defaults to None (use libuipc default: True).
    contact_d_hat : float, optional
        Contact distance threshold. Defaults to None (use libuipc default: 0.01).
    contact_friction_enable : bool, optional
        Whether to enable friction in contact. Defaults to None (use libuipc default: True).
    contact_resistance : float, optional
        Ground/default contact resistance/stiffness. It is used for ground contact pairs and
        as the per-entity fallback when a material does not define ``contact_resistance``.
        For ground pairs, it is combined with entity ``material.contact_resistance`` via
        geometric mean. Defaults to 1e9.
    contact_eps_velocity : float, optional
        Epsilon velocity for contact. Defaults to None (use libuipc default: 0.01).
    contact_constitution : str, optional
        Contact constitution model. Options: 'ipc', 'isometric'. Defaults to None (use libuipc default: 'ipc').

    Collision Detection Options
    ---------------------------
    collision_detection_method : str, optional
        Collision detection method. Options: 'linear_bvh', 'spatial_hash', etc. Defaults to None (use libuipc default: 'linear_bvh').

    CFL Options
    -----------
    cfl_enable : bool, optional
        Whether to enable CFL (Courant-Friedrichs-Lewy) condition. Defaults to None (use libuipc default: False).

    Sanity Check Options
    --------------------
    sanity_check_enable : bool, optional
        Whether to enable sanity checks. Defaults to None (use libuipc default: True).

    Genesis Coupling Options
    ------------------------
    constraint_strength_translation : float, optional
        Translation strength for IPC soft transform constraint coupling.
        Higher values create stiffer position coupling between Genesis rigid bodies and IPC ABD objects.
        Defaults to 100.0.
    constraint_strength_rotation : float, optional
        Rotation strength for IPC soft transform constraint coupling.
        Higher values create stiffer orientation coupling between Genesis rigid bodies and IPC ABD objects.
        Defaults to 100.0.
    enable_rigid_ground_contact : bool, optional
        Whether to enable ground contact in IPC system. When False, objects in IPC will not collide
        with the ground plane. Defaults to True.
    enable_rigid_rigid_contact : bool, optional
        Whether to enable contact detection between rigid bodies (ABD objects) in the IPC system.
        When False, only soft-soft and soft-rigid collisions are detected by IPC; rigid-rigid
        collisions within IPC are skipped. Defaults to True.
    two_way_coupling : bool, optional
        Whether to apply coupling forces/torques from IPC back to Genesis rigid bodies. Defaults to True.
    enable_rigid_dofs_sync : bool, optional
        Whether to synchronize the IPC reference DOF state with Genesis each step for
        external_articulation entities. When True, IPC gets tighter coupling with Genesis joint
        state but may amplify small divergences. When False, IPC uses its own DOF reference
        without per-step updates. Defaults to False.
    free_base_driven_by_ipc : bool, optional
        For external_articulation with non-fixed base: whether base link is fully driven by IPC physics.
        When False, base link uses SoftTransformConstraint controlled by Genesis. When True, base link
        is fully driven by IPC physics. Defaults to False.
    _show_ipc_gui : bool, optional
        [Dev/debug] Enable the libuipc built-in polyscope GUI viewer for inspecting the IPC scene.
        Defaults to False.
    """

    # Newton solver options (None = use libuipc default)
    newton_max_iterations: PositiveInt | None = Field(default=None, frozen=True)
    newton_min_iterations: PositiveInt | None = Field(default=None, frozen=True)
    newton_tolerance: PositiveFloat | None = Field(default=None, frozen=True)
    newton_ccd_tolerance: PositiveFloat | None = Field(default=None, frozen=True)
    newton_use_adaptive_tolerance: StrictBool | None = Field(default=None, frozen=True)
    newton_translation_tolerance: PositiveFloat | None = Field(default=None, frozen=True)
    newton_semi_implicit_enable: StrictBool | None = Field(default=None, frozen=True)
    newton_semi_implicit_beta_tolerance: PositiveFloat | None = Field(default=None, frozen=True)

    # Line search options (None = use libuipc default)
    n_linesearch_iterations: PositiveInt | None = Field(default=None, frozen=True)
    linesearch_report_energy: StrictBool | None = Field(default=None, frozen=True)

    # Linear system options (None = use libuipc default)
    linear_system_solver: Literal["linear_pcg", "direct"] | None = Field(default=None, frozen=True)
    linear_system_tolerance: PositiveFloat | None = Field(default=None, frozen=True)

    # Contact options
    contact_enable: StrictBool | None = Field(default=None, frozen=True)
    contact_d_hat: PositiveFloat | None = Field(default=None, frozen=True)
    contact_friction_enable: StrictBool | None = Field(default=None, frozen=True)
    contact_resistance: PositiveFloat = Field(default=1e9, frozen=True)
    contact_eps_velocity: PositiveFloat | None = Field(default=None, frozen=True)
    contact_constitution: Literal["ipc", "isometric"] | None = Field(default=None, frozen=True)

    # Collision detection options
    collision_detection_method: Literal["linear_bvh", "spatial_hash"] | None = Field(default=None, frozen=True)

    # CFL options
    cfl_enable: StrictBool | None = Field(default=None, frozen=True)

    # Sanity check options
    sanity_check_enable: StrictBool | None = Field(default=None, frozen=True)

    # Genesis coupling options
    constraint_strength_translation: PositiveFloat = Field(default=100.0, frozen=True)
    constraint_strength_rotation: PositiveFloat = Field(default=100.0, frozen=True)
    enable_rigid_ground_contact: StrictBool = Field(default=True, frozen=True)
    enable_rigid_rigid_contact: StrictBool = Field(default=True, frozen=True)
    two_way_coupling: StrictBool = Field(default=True, frozen=True)
    enable_rigid_dofs_sync: StrictBool = Field(default=False, frozen=True)
    free_base_driven_by_ipc: StrictBool = Field(default=False, frozen=True)

    _show_ipc_gui: bool = PrivateAttr(default=False)

    def __init__(self, *, _show_ipc_gui: StrictBool = False, **data) -> None:
        super().__init__(**data)
        self._show_ipc_gui = bool(_show_ipc_gui)


############################ Solvers inside simulator ############################
"""
Parameters in these solver-specific options will override SimOptions if available.
"""


class TimeBasedMixin(Options):
    """
    A mixin adding the integration interval `dt` to the options of the solvers that integrate over one.

    Parameters
    ----------
    dt : float, optional
        The interval this solver integrates over, in seconds. It must divide `SimOptions.dt` an integer number of
        times, and that quotient is the number of substeps this solver runs per scene step. A shorter interval buys
        accuracy and stability where the motion is stiff or fast, at a runtime cost that grows linearly with the number
        of substeps in the worst case though sub-linearly in practice. Every active solver advances together, so an
        interval that disagrees with another solver's, or with `SimOptions.substeps`, raises an exception. If none, this
        solver integrates over the interval the other options settle on. Defaults to None.
    """

    dt: PositiveFloat | None = Field(default=None, frozen=True)


class GravityMixin(Options):
    """
    A mixin adding `gravity` to the options of the solvers that accelerate their bodies under it.

    Parameters
    ----------
    gravity : tuple, optional
        The acceleration applied to the entities of this solver, in m/s^2. Each solver has its own, so one subsystem
        can be simulated weightless next to another. If none, the value carried by `SimOptions` is used. Defaults to
        None.
    """

    gravity: Vec3FType | None = Field(default=None, frozen=True)


class KinematicVisOptions(Options):
    """
    Options configuring the markers of the kinematic solver, which the interactive viewer and the debug cameras draw.

    Parameters
    ----------
    link_frames : bool, optional
        Whether to draw the frame of each link. Many frames clutter the view of an articulated robot. Defaults to False.
    link_frame_size : float, optional
        The length of the axes of the frames of the links, in meters. Longer axes stay legible from afar but hide the
        links of a small robot. Defaults to 0.2.
    """

    link_frames: StrictBool = False
    link_frame_size: PositiveFloat = 0.2


class RigidVisOptions(KinematicVisOptions):
    """
    Options configuring the markers of the rigid solver and the colors of its links, which the interactive viewer and
    the debug cameras draw.

    Parameters
    ----------
    link_frames : bool, optional
        See ``KinematicVisOptions``.
    link_frame_size : float, optional
        See ``KinematicVisOptions``.
    constraints : bool, optional
        Whether to draw the equality constraints between links and joints, as a line joining the two points each one
        binds (the anchors of a connect constraint, the origins of the links or of the joints otherwise). Their poses
        are read back at each frame drawn. Defaults to False.
    contact_force_scale : float, optional
        The length of the arrow of a contact force per newton, in meters, e.g. the arrow of a 10 N force is 0.1 m long
        at 0.01 (see ``gs.options.Geom.visualize_contact``). A larger scale shows small forces at the cost of long
        arrows crossing the scene under heavy loads. Defaults to 0.01.
    islands : bool, optional
        Whether to color each link by its island: the links that contacts, joints and equality constraints couple
        together, which the solver solves as one group. The links of one island share one hue, which changes only when
        the island merges into another. Each geom keeps its own brightness, so the pieces of a convex decomposition
        stay distinct. The links no constraint moves, such as fixed ones, keep their colors. The hues hide the colors
        of the entities, and are computed at each frame drawn. Defaults to False.
    hibernation : bool, optional
        Whether to fade the links that sleep toward grey (see ``RigidOptions.use_hibernation``, which it requires).
        With ``islands``, a sleeping link keeps a faded version of the hue of its island. Defaults to False.
    external_forces : bool, optional
        Whether to draw the external wrenches applied to each link over the last step (see
        ``RigidLink.apply_external_wrench``) as yellow arrows for linear forces and yellow circular arrows for torques,
        scaled as the contact forces, placed along each force's line of action or at the link's position for a pure
        torque. Defaults to True.
    collision_wireframe : bool, optional
        Whether the debug views draw the edges of the triangles of the collision geoms over them, which shows how finely
        each one is tessellated, at the cost of cluttering the view of finely tessellated geoms. The rasterizer alone
        draws them. Defaults to False.
    """

    constraints: StrictBool = False
    contact_force_scale: PositiveFloat = 0.01
    islands: StrictBool = False
    hibernation: StrictBool = False
    external_forces: StrictBool = True
    collision_wireframe: StrictBool = False


class ParticleVisOptions(Options):
    """
    Options configuring how the entities of a particle solver (MPM, SPH or PBD) are drawn.

    Parameters
    ----------
    boundary : bool, optional
        Whether to draw the edges of the box confining the particles as a marker, which the interactive viewer and the
        debug cameras draw. The box of a large domain clutters the view, and its thin edges render unevenly from one
        renderer to the next. Defaults to False.
    recon_backend : str, optional
        How the surface of the entities whose material draws one is reconstructed from their particles. 'splashsurf'
        extracts a smooth and finely tessellated surface from the density of the particles. 'levelset' wraps the union
        of the spheres of the particles, which is faster at the cost of a coarser and bumpier surface. 'openvdb' is a
        deprecated alias of 'levelset'. Defaults to 'splashsurf'.
    n_support_neighbors : int, optional
        The number of particles whose positions place each vertex of a visual mesh skinned on the particles of an MPM
        or PBD entity. More neighbors deform the mesh more smoothly, at the cost of the memory and of the time of
        skinning it at each frame drawn. At least 4, since fewer particles span a plane at most, off which no vertex
        can be placed. Defaults to 12.
    """

    boundary: StrictBool = False
    recon_backend: Literal["splashsurf", "levelset"] = "splashsurf"
    n_support_neighbors: StrictInt = Field(default=12, ge=4)

    @field_validator("recon_backend", mode="before")
    @classmethod
    def _rename_openvdb_backend(cls, value: Any) -> Any:
        if value == "openvdb":
            gs.logger.warning("Surface reconstruction backend 'openvdb' is deprecated. Use 'levelset' instead.")
            return "levelset"
        return value


class MPMVisOptions(ParticleVisOptions):
    """
    Options configuring how the entities of the MPM solver are drawn.

    Parameters
    ----------
    boundary : bool, optional
        See ``ParticleVisOptions``.
    recon_backend : str, optional
        See ``ParticleVisOptions``.
    n_support_neighbors : int, optional
        See ``ParticleVisOptions``.
    muscle_groups : bool, optional
        Whether a muscle holding several muscle groups draws the particles of each group in a color of its own in its
        debug representation, in place of the color of its surface. The groups are read back from the device at each frame
        drawn while the scene holds a muscle. Defaults to True.
    """

    muscle_groups: StrictBool = True


class PBDVisOptions(ParticleVisOptions):
    """
    Options configuring how the entities of the PBD solver are drawn.

    Parameters
    ----------
    boundary : bool, optional
        See ``ParticleVisOptions``.
    recon_backend : str, optional
        See ``ParticleVisOptions``.
    n_support_neighbors : int, optional
        See ``ParticleVisOptions``.
    constraints : bool, optional
        Whether to draw the particles fixed in place or to a rigid link as markers, which the interactive viewer and
        the debug cameras draw. Their state is read back at each frame drawn. Defaults to False.
    """

    constraints: StrictBool = False


class KinematicOptions(Options):
    """
    Options configuring the KinematicSolver (visualization-only solver).

    KinematicSolver is a lightweight solver for ghost/reference entities that only computes
    forward kinematics for visualization. No collision, physics integration, or constraint
    solving is performed.

    Parameters
    ----------
    batch_links_info : bool, optional
        Whether to batch link info. Automatically enabled for heterogeneous simulation. Defaults to False.
    batch_dofs_info : bool, optional
        Whether to batch DOF info. Automatically enabled for heterogeneous simulation. Defaults to False.
    IK_max_targets : int, optional
        Maximum number of IK targets. Increasing this doesn't affect IK solving speed, but will increase memory usage.
        Defaults to 6.
    vis : gs.options.KinematicVisOptions, optional
        The markers the solver draws (see ``gs.options.KinematicVisOptions``).
    """

    batch_links_info: StrictBool = Field(default=False, frozen=True)
    batch_joints_info: StrictBool = Field(default=False, frozen=True)
    batch_dofs_info: StrictBool = Field(default=False, frozen=True)
    IK_max_targets: PositiveInt = Field(default=6, frozen=True)
    vis: KinematicVisOptions = Field(default_factory=KinematicVisOptions)


class ColliderOptions(Options):
    """
    Options configuring the collision detection of the rigid solver.

    They are the field 'collider' of ``gs.options.RigidOptions``, which also takes them positionally.

    Parameters
    ----------
    enable_self_collision : bool, optional
        Whether to enable self collision within each entity. Defaults to True.
    enable_neutral_collision : bool, optional
        Whether to enable self collision occurring in neutral configuration (qpos0) within each entity. Defaults to
        False.
    enable_adjacent_collision : bool, optional
        Whether to enable collision between successive parent-child body pairs within each entity. Defaults to False.
    max_collision_pairs : int, optional
        Maximum number of collision pairs. Defaults to 150.
    max_contacts : int, optional
        Maximum number of simultaneous contact points per environment that collision detection keeps after pruning,
        which also determines the size of the contact constraint buffers (3 to 10 constraint rows per contact point
        depending on 'ConstraintSolverOptions.friction_cone', 'ConstraintSolverOptions.enable_torsional_friction', and
        'ConstraintSolverOptions.enable_rolling_friction'). Defaults to None.

        This limit applies to the final contact points after pruning, not to the contact points that collision
        detection emits before pruning (see 'max_collision_pairs'). Exceeding it at runtime halts the simulation with
        an error. None resolves it automatically: the pre-pruning worst case or, when contact pruning is enabled (see
        'contact_pruning_tolerance'), 32 contact points per link pair that can collide but no less than 512, whichever
        is smaller.
    multiplier_collision_broad_phase : int, optional
        Ratio of the maximum number of geom pairs whose bounding boxes overlap at once in an environment to
        'max_collision_pairs'. Overlapping bounding boxes do not imply contact, so this budget must exceed the number of
        pairs in contact. A larger value increases memory usage and can add extra collision-detection work on terrain
        (capped by the number of colliding geom pairs in the scene). Raise it when the simulation halts with an error
        reporting too many geom pairs whose bounding boxes overlap, as in scenes cluttered with entities close to each
        other. Defaults to 8.
    use_gjk_collision : bool, optional
        Whether to use GJK for collision detection instead of MPR. More stable but much slower. Differentiable
        simulation requires it. If None, enabled when 'SimOptions.requires_grad' is True and disabled otherwise.
        Defaults to None.
    broadphase_traversal : gs.broadphase_traversal, optional
        Broadphase traversal strategy. ``SAP`` (sweep-and-prune) or ``ALL_VS_ALL`` (parallel pair iteration). Defaults
        to ``None`` (auto: ``SAP`` on CPU or with heterogeneous entities, ``ALL_VS_ALL`` on GPU otherwise). See
        ``gs.broadphase_traversal`` for details on each strategy.
    """

    enable_self_collision: StrictBool = Field(default=True, frozen=True)
    enable_neutral_collision: StrictBool = Field(default=False, frozen=True)
    enable_adjacent_collision: StrictBool = Field(default=False, frozen=True)
    max_collision_pairs: NonNegativeInt = Field(default=150, frozen=True)
    max_contacts: NonNegativeInt | None = Field(default=None, frozen=True)
    multiplier_collision_broad_phase: PositiveInt = Field(default=8, frozen=True)
    # The rigid solver disables it under MuJoCo compatibility (see 'RigidSolver.__init__')
    contact_pruning_tolerance: PositiveFloat | None = 0.02
    box_box_detection: StrictBool = Field(default=False, frozen=True)

    # Experimental option mainly intended for debug purpose and unit tests
    enable_multi_contact: StrictBool = Field(default=True, frozen=True)

    # The rigid solver resolves it from 'requires_grad' (see 'RigidSolver.__init__')
    use_gjk_collision: StrictBool | None = None

    broadphase_traversal: StrEnumType[gs.broadphase_traversal] | None = Field(default=None, frozen=True)


class GJKOptions(Options):
    """
    Options configuring the GJK collision detection of the rigid solver.

    They are the field 'gjk' of ``gs.options.RigidOptions``, which also takes them positionally.

    Parameters
    ----------
    enable_contact_patch : bool, optional
        Whether to recover the full contact patch from the touching faces inside GJK, in a single detection pass,
        instead of through perturbed re-detections. The contact patch is cheaper and reports the exact contact
        polygon, but it is discouraged: it is less reliable than the perturbation-based detection, which is extremely
        robust at the cost of extra detection passes. Requires GJK collision detection (see
        ``ColliderOptions.use_gjk_collision``), and raises otherwise. If None, it is enabled when MuJoCo compatibility
        is enabled together with GJK and multi-contact, and disabled otherwise. Defaults to None.
    """

    # The rigid solver resolves it from the options of the collider (see 'RigidSolver.__init__')
    enable_contact_patch: StrictBool | None = None


class ConstraintSolverOptions(Options):
    """
    Options configuring the constraint solver of the rigid solver.

    They are the field 'constraint_solver' of ``gs.options.RigidOptions``, which also takes them positionally.

    Parameters
    ----------
    solver_type : gs.constraint_solver, optional
        Constraint solver type. Current supported constraint solvers are 'gs.constraint_solver.CG' (conjugate gradient)
        and 'gs.constraint_solver.Newton' (Newton's method). Defaults to 'Newton'.
    iterations : int, optional
        Maximum number of iterations of the constraint solver, which exits early once its tolerance is met. A batch of
        parallel environments waits for its slowest one on every step, so raising the bound buys accuracy on the steps
        whose hardest contacts never converge at the price of every such step. Defaults to 25.
    tolerance : float, optional
        Tolerance for the constraint solver. If None, resolved based on the floating-point precision selected via
        `gs.init(precision=...)`: 1e-6 for single precision ("32") and 1e-9 for double precision ("64"), ten times as
        much when MuJoCo compatibility is enabled. Defaults to None.
    ls_iterations : int, optional
        Number of line search iterations for the constraint solver. Defaults to 50.
    ls_tolerance : float, optional
        Tolerance for the line search. Defaults to 1e-2.
    noslip_iterations : int, optional
        Number of iterations for the noslip solver. Defaults to 0 (disabled).
        noslip is a post-processing step after the main solver to suppress slip/drift.
        Recommended to set this value to 5 for manipulation tasks or when slip/drift is a big problem.
        This option should only be enabled if necessary because it is experimental and will slow down the simulation.
    noslip_tolerance : float, optional
        Tolerance for the noslip solver. Defaults to 1e-6.
    friction_cone : gs.friction_cone, optional
        Contact friction cone model, trading numerical robustness for physical accuracy. 'gs.friction_cone.pyramidal'
        is robust and easy to solve; 'gs.friction_cone.elliptic' is the exact isotropic cone, harder to solve but paired
        with a high 'impratio' it holds resting stacks without slow tangential creep. See 'gs.friction_cone' for the
        description of each model. Unsupported with the noslip solver or differentiable simulation. Defaults to None,
        resolving to 'elliptic' when 'contact_resolution' is 'signorini', which requires it, and 'pyramidal' otherwise.
    contact_resolution : gs.contact_resolution, optional
        How a contact's normal force and friction force are resolved against each other.
        'gs.contact_resolution.signorini' bounds friction against the normal force the contact has developed, so sliding
        never inflates it and a body launched horizontally decelerates at mu * g instead of lifting off, at the cost of
        extra solver iterations. 'gs.contact_resolution.convex' poses the contact as a single convex program, which
        converges more predictably on stiff scenes but lets fast sliding buy normal force. See 'gs.contact_resolution'
        for the description of each model. Defaults to None, resolving to 'signorini' with the elliptic cone and the
        Newton solver, and 'convex' otherwise - the pyramidal cone's rows do not separate, and the conjugate gradient
        solver does not reach the fixed point. Always 'convex' when 'enable_mujoco_compatibility' is set.
    enable_torsional_friction : bool, optional
        Whether contacts also resist relative spin about their normal, with strength set per geometry by the material
        option 'friction_torsional' (see 'gs.materials.Rigid'). Enable it when spin resistance matters - a grasped
        object twisting in a gripper, a top spinning in place - motions a point contact transmits no torque against,
        so they persist indefinitely otherwise. The extra spin resistance slows down the constraint solve on every
        contact, including those where spin is irrelevant. Defaults to False.
    enable_rolling_friction : bool, optional
        Whether contacts also resist rolling, with strength set per geometry by the material option 'friction_rolling'
        (see 'gs.materials.Rigid'). Enable it when rolling resistance matters - a ball or wheel coasting to rest, a
        cylinder settling on a slope - motions a point contact otherwise never slows down. The extra rolling
        resistance slows down the constraint solve on every contact, more so than torsional friction (two extra axes),
        and requires 'enable_torsional_friction'. Defaults to False.
    impratio : float, optional
        Ratio of tangential (friction) to normal constraint impedance at contacts. Raising it above 1 stiffens
        friction so resting stacks and piles hold their pose under sustained shear, at the cost of a slower solve that
        turns numerically unstable once pushed too far - a stiffness-versus-stability tradeoff, so use the smallest
        value that holds the contacts. It matters mainly with the elliptic cone, which stiffens friction alone while
        leaving the normal contact response at its own impedance. Defaults to None, resolving to 100 with the elliptic
        cone (1 when 'enable_mujoco_compatibility' is set) and 1 otherwise.
    sparse_solve : bool, optional
        Whether to exploit sparsity (skyline-envelope Cholesky) in the constraint solver.

        Defaults to None, which resolves automatically: enabled on the CPU backend (and not under MuJoCo compatibility)
        when the scene has block structure - at least two DOF-carrying bodies or at least two free joints - so the
        Hessian band stays much tighter than its dimension. Never enabled on GPU, where the dense tiled factorization
        is faster. Set True or False to override the automatic choice; True is ignored with a warning on GPU.
    max_dynamic_constraints : int, optional
        Maximum number of dynamic constraints (like suction cup) per environment. Adding one past it raises. Defaults
        to 8.
    """

    solver_type: StrEnumType[gs.constraint_solver] = Field(default=gs.constraint_solver.Newton, frozen=True)
    iterations: PositiveInt = Field(default=25, frozen=True)
    # The rigid solver resolves it from the precision (see 'RigidSolver.__init__')
    tolerance: PositiveFloat | None = None
    ls_iterations: PositiveInt = Field(default=50, frozen=True)
    ls_tolerance: PositiveFloat = Field(default=1e-2, frozen=True)
    noslip_iterations: NonNegativeInt = Field(default=0, frozen=True)
    noslip_tolerance: PositiveFloat = Field(default=1e-6, frozen=True)
    friction_cone: StrEnumType[gs.friction_cone] | None = Field(default=None, frozen=True)
    # The rigid solver resolves both from the friction model (see 'RigidSolver.__init__')
    contact_resolution: StrEnumType[gs.contact_resolution] | None = None
    impratio: PositiveFloat | None = None
    enable_torsional_friction: StrictBool = Field(default=False, frozen=True)
    enable_rolling_friction: StrictBool = Field(default=False, frozen=True)
    sparse_solve: StrictBool | None = Field(default=None, frozen=True)
    max_dynamic_constraints: NonNegativeInt = Field(default=8, frozen=True)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        # The default is written past the frozen field, and left out of the fields given, so that options rebuilt from
        # the given ones with a value bound to them (see 'Bind') resolve it again
        if self.friction_cone is None:
            self.__dict__["friction_cone"] = (
                gs.friction_cone.elliptic
                if self.contact_resolution == gs.contact_resolution.signorini
                else gs.friction_cone.pyramidal
            )
        if self.friction_cone == gs.friction_cone.elliptic and self.noslip_iterations > 0:
            gs.raise_exception("The elliptic friction cone is not supported with the noslip solver.")
        if self.enable_rolling_friction and not self.enable_torsional_friction:
            gs.raise_exception("'enable_rolling_friction' requires 'enable_torsional_friction'.")
        # Bounding friction against the developed normal force needs the contact to split into a normal row and a
        # friction disc, which only the elliptic cone provides. The disc radius is relatched every iteration, making
        # the solve a successive approximation whose objective moves underneath the solver: only Newton re-derives its
        # curvature each iteration and lands on the fixed point, while conjugate gradient carries a search history that
        # the moving objective invalidates, leaving friction short.
        if self.contact_resolution == gs.contact_resolution.signorini:
            if self.friction_cone != gs.friction_cone.elliptic:
                gs.raise_exception(
                    "'contact_resolution' cannot be 'gs.contact_resolution.signorini' when it requires 'friction_cone' "
                    "to be 'gs.friction_cone.elliptic'."
                )
            if self.solver_type != gs.constraint_solver.Newton:
                gs.raise_exception(
                    "'contact_resolution' cannot be 'gs.contact_resolution.signorini' when it requires 'solver_type' "
                    "to be 'gs.constraint_solver.Newton'."
                )


class RigidOptions(GravityMixin, TimeBasedMixin):
    """
    Options configuring the RigidSolver.

    The rigid solver delegates collision detection and the constraint solve to components configured by options of their
    own, which these options hold. They are given by keyword or positionally, e.g.
    ``RigidOptions(ColliderOptions(max_collision_pairs=500), enable_collision=True)``, and a component options class
    given twice raises. Every field of the options of the collider, GJK and the constraint solver is also accepted flat
    under its own name, e.g. ``RigidOptions(max_collision_pairs=500)``, except the type of the constraint solver, which
    ``constraint_solver`` takes flat. A field given both flat and through its component options raises.

    Parameters
    ----------
    collider : gs.options.ColliderOptions, optional
        The options of the collision detection (see ``gs.options.ColliderOptions``).
    gjk : gs.options.GJKOptions, optional
        The options of the GJK collision detection (see ``gs.options.GJKOptions``).
    constraint_solver : gs.options.ConstraintSolverOptions, optional
        The options of the constraint solver (see ``gs.options.ConstraintSolverOptions``).
    enable_collision : bool, optional
        Whether to enable collision detection. Defaults to True.
    enable_joint_limit : bool, optional
        Whether to enable joint limit. Defaults to True.
    disable_constraint : bool, optional
        Whether to disable all constraints. Defaults to False.
    integrator : gs.integrator, optional
        Integrator type. Current supported integrators are 'gs.integrator.Euler', 'gs.integrator.implicitfast' and
        'gs.integrator.approximate_implicitfast'. 'Euler' and 'implicitfast' are consistent with their Mujoco
        counterpart. 'approximate_implicitfast' is an even faster approximation of 'implicitfast', which avoid
        computing the inverse mass matrix twice by considering the first order correction terms of the implicit
        integration scheme systematically, including for computing the acceleration resulting from the constraints
        and external forces. Although this approximation is wrong in theory, it works reasonably well in practice.
        Defaults to 'approximate_implicitfast'.
    IK_max_targets : int, optional
        Maximum number of IK targets. Increasing this doesn't affect IK solving speed, but will increase memory usage.
        Defaults to 6.
    batch_links_info : bool, optional
        Whether the model parameters of a link, such as its mass or its inertia, are stored per environment rather
        than shared by the whole batch. Storing them per environment is what lets each environment carry its own
        values, which domain randomization needs, and what makes a per-environment write possible at all. It costs one
        copy of every link parameter per environment, in memory and in the bandwidth to read it, which slows down the
        memory-bound kernels. Automatically enabled for heterogeneous simulation. Defaults to False.
    batch_joints_info : bool, optional
        Whether the model parameters of a joint are stored per environment rather than shared by the whole batch,
        with the same tradeoff as `batch_links_info`. Automatically enabled for heterogeneous simulation. Defaults to
        False.
    batch_dofs_info : bool, optional
        Whether the model parameters of a degree of freedom are stored per environment rather than shared by the
        whole batch, with the same tradeoff as `batch_links_info`. Automatically enabled for heterogeneous simulation.
        Defaults to False.
    contact_resolve_time : float, optional
        Please note that this option will be deprecated in a future version. Use 'constraint_timeconst'
        instead.
    constraint_timeconst : float | None
        Time constant of the constraint response, in seconds, used for every geom that does not carry one of its
        own. The smaller it is, the stiffer the constraint, down to a floor of twice the integration interval, below
        which the solve becomes unstable. Set it to None to leave those geoms at that floor: as stiff as the timestep
        allows, and what a model authoring its own values expects, at the cost of contacts that respond more abruptly. This parameter is called
        'timeconst' in Mujoco (https://mujoco.readthedocs.io/en/latest/modeling.html#solver-parameters). Defaults to
        0.01.
    use_hibernation : bool, optional
        Whether to put bodies that have come to rest to sleep, so the solver skips them until they are disturbed. It
        quietly has no effect on a body that is differentiable, prunable, or under no-slip friction. Defaults to False.
    hibernation_thresh_vel : float, optional
        Velocity tolerance for hibernation, in meters per second: a body sleeps once its maximum DOF speed stays below
        this for a few consecutive steps, and a whole island sleeps once all its bodies are ready. Each rotational DOF
        is weighted by the body's swept radius, so the tolerance is a single linear speed that applies uniformly to
        translation and rotation. If None, it is set to 1e-4 when MuJoCo compatibility is enabled (matching MuJoCo's
        default) and 2e-3 otherwise. Defaults to None.
    vis : gs.options.RigidVisOptions, optional
        The markers the solver draws (see ``gs.options.RigidVisOptions``).

    Warning
    -------
    Hibernation hasn't been robustly tested and will be fully supported soon.
    """

    collider: ColliderOptions = Field(default_factory=ColliderOptions, frozen=True)
    gjk: GJKOptions = Field(default_factory=GJKOptions, frozen=True)
    constraint_solver: ConstraintSolverOptions = Field(default_factory=ConstraintSolverOptions, frozen=True)

    enable_collision: StrictBool = Field(default=True, frozen=True)
    enable_joint_limit: StrictBool = Field(default=True, frozen=True)
    disable_constraint: StrictBool = Field(default=False, frozen=True)
    integrator: StrEnumType[gs.integrator] = Field(default=gs.integrator.approximate_implicitfast, frozen=True)
    IK_max_targets: PositiveInt = Field(default=6, frozen=True)

    # batching info
    batch_links_info: StrictBool = Field(default=False, frozen=True)
    batch_joints_info: StrictBool = Field(default=False, frozen=True)
    batch_dofs_info: StrictBool = Field(default=False, frozen=True)

    constraint_timeconst: PositiveFloat | None = Field(default=0.01, frozen=True)

    # hibernation threshold
    use_hibernation: StrictBool = Field(default=False, frozen=True)
    hibernation_thresh_vel: PositiveFloat | None = Field(default=None, frozen=True)

    # The scene options resolve the deprecated visualization options into it (see 'SceneOptions')
    vis: RigidVisOptions = Field(default_factory=RigidVisOptions)

    # Aliases of the fields of the component options, taken flat by keyword. The type of the constraint solver goes flat
    # through 'constraint_solver' (see '__init__').
    enable_self_collision: bool = Bind(ColliderOptions.enable_self_collision)
    enable_neutral_collision: bool = Bind(ColliderOptions.enable_neutral_collision)
    enable_adjacent_collision: bool = Bind(ColliderOptions.enable_adjacent_collision)
    max_collision_pairs: int = Bind(ColliderOptions.max_collision_pairs)
    max_contacts: int | None = Bind(ColliderOptions.max_contacts)
    multiplier_collision_broad_phase: int = Bind(ColliderOptions.multiplier_collision_broad_phase)
    contact_pruning_tolerance: float | None = Bind(ColliderOptions.contact_pruning_tolerance)
    box_box_detection: bool = Bind(ColliderOptions.box_box_detection)
    enable_multi_contact: bool = Bind(ColliderOptions.enable_multi_contact)
    use_gjk_collision: bool | None = Bind(ColliderOptions.use_gjk_collision)
    broadphase_traversal: StrEnumType[gs.broadphase_traversal] | None = Bind(ColliderOptions.broadphase_traversal)
    enable_contact_patch: bool | None = Bind(GJKOptions.enable_contact_patch)
    iterations: int = Bind(ConstraintSolverOptions.iterations)
    tolerance: float | None = Bind(ConstraintSolverOptions.tolerance)
    ls_iterations: int = Bind(ConstraintSolverOptions.ls_iterations)
    ls_tolerance: float = Bind(ConstraintSolverOptions.ls_tolerance)
    noslip_iterations: int = Bind(ConstraintSolverOptions.noslip_iterations)
    noslip_tolerance: float = Bind(ConstraintSolverOptions.noslip_tolerance)
    friction_cone: StrEnumType[gs.friction_cone] | None = Bind(ConstraintSolverOptions.friction_cone)
    contact_resolution: StrEnumType[gs.contact_resolution] | None = Bind(ConstraintSolverOptions.contact_resolution)
    impratio: float | None = Bind(ConstraintSolverOptions.impratio)
    enable_torsional_friction: bool = Bind(ConstraintSolverOptions.enable_torsional_friction)
    enable_rolling_friction: bool = Bind(ConstraintSolverOptions.enable_rolling_friction)
    sparse_solve: bool | None = Bind(ConstraintSolverOptions.sparse_solve)
    max_dynamic_constraints: int = Bind(ConstraintSolverOptions.max_dynamic_constraints)

    def __init__(
        self,
        /,
        *components: ColliderOptions | GJKOptions | ConstraintSolverOptions,
        contact_resolve_time: float | None = None,
        use_contact_island: bool | None = None,
        **data,
    ):
        if "enable_mujoco_compatibility" in data:
            gs.raise_exception(
                "'enable_mujoco_compatibility' is an option of the simulator. Set it through "
                "'gs.options.SimOptions(enable_mujoco_compatibility=...)'."
            )
        # The keyword 'constraint_solver' takes the options of the constraint solver or, flat, the type of the solver.
        # The flat value shares its name with the field holding these options, which no alias can bind (see 'Bind').
        solver_type = data.get("constraint_solver")
        if isinstance(solver_type, str):
            data["constraint_solver"] = ConstraintSolverOptions(solver_type=solver_type)
        super().__init__(*components, **data)
        if contact_resolve_time is not None:
            gs.logger.warning("'contact_resolve_time' is deprecated. Use 'constraint_timeconst' instead.")
        if use_contact_island is not None:
            if not use_contact_island:
                gs.raise_exception(
                    "'use_contact_island=False' is not supported: the constraint solver always solves the contact "
                    "islands of the scene."
                )
            gs.logger.warning("'use_contact_island' is deprecated and has no effect.")

    def model_post_init(self, context):
        super().model_post_init(context)
        if self.vis.hibernation and not self.use_hibernation:
            gs.raise_exception("'RigidVisOptions.hibernation' requires 'RigidOptions.use_hibernation'.")
        # The contact patch spans the options of the collider and of GJK. The rigid solver checks its requirement of GJK
        # once 'use_gjk_collision' is resolved from the scene options (see 'RigidSolver.__init__').
        if self.gjk.enable_contact_patch and not self.collider.enable_multi_contact:
            gs.raise_exception("'enable_contact_patch' requires 'enable_multi_contact'.")


class MPMOptions(GravityMixin, TimeBasedMixin):
    """
    Options configuring the MPMSolver.

    Note
    ----
    MPM is a hybrid lagrangian-eulerian method for simulating soft materials. In the eulerian phase, it uses a grid representation. The `upper_bound` and `lower_bound` specify the simulation domain, but a safety padding will be added to the actual grid boundary. Therefore, the actual boundary could be slightly tighter than the specified one. Note that the size of the domain affects the performance of the simulation, hence you should set it as tight as possible.

    Parameters
    ----------
    particle_size : float, optional
        Particle diameter in meters. If not given, we will compute `particle_size` based on `grid_density`, where `particle_size` will be linearly proportional to the grid cell size. A reference value is `particle_size = 0.01` for `grid_density = 64`. Defaults to None.
    grid_density : float, optional
        Number of grid cells per meter. Defaults to 64.
    enable_CPIC : bool, optional
        Whether to enable CPIC (Compatible Particle-in-Cell) to support coupling with thin objects. Defaults to False.
    lower_bound : tuple, shape (3,), optional
        Lower bound of the simulation domain. Defaults to (-1.0, -1.0, 0.0).
    upper_bound : tuple, shape (3,), optional
        Upper bound of the simulation domain. Defaults to (1.0, 1.0, 1.0).
    use_sparse_grid : bool, optional
        This option is deprecated.
    leaf_block_size : int, optional
        This option is deprecated.
    vis : gs.options.MPMVisOptions, optional
        How the entities of the solver are drawn and the markers it draws (see ``gs.options.MPMVisOptions``).
    """

    # in meters. Will be computed automatically if it's None.
    particle_size: PositiveFloat | None = Field(default=None, frozen=True)
    grid_density: PositiveFloat = Field(default=64, frozen=True)
    enable_CPIC: StrictBool = Field(default=False, frozen=True)

    # These will later be converted to discrete grid bound. The actual grid boundary could be slightly tighter.
    lower_bound: Vec3FType = Field(default=(-1.0, -1.0, 0.0), frozen=True)
    upper_bound: Vec3FType = Field(default=(1.0, 1.0, 1.0), frozen=True)
    vis: MPMVisOptions = Field(default_factory=MPMVisOptions)

    def __init__(self, *, use_sparse_grid: bool = False, leaf_block_size: int = 8, **data):
        super().__init__(**data)
        if use_sparse_grid:
            gs.logger.warning("'use_sparse_grid' is deprecated and has no effect.")
        if leaf_block_size != 8:
            gs.logger.warning("'leaf_block_size' is deprecated and has no effect.")

    @model_validator(mode="before")
    @classmethod
    def _resolve_defaults(cls, data: dict) -> dict:
        if data.get("particle_size") is None:
            data["particle_size"] = 0.01 * 64.0 / data.get("grid_density", 64)
        return data

    def model_post_init(self, context: Any) -> None:
        if not np.all(np.array(self.upper_bound) > np.array(self.lower_bound)):
            gs.raise_exception("Invalid pair of upper_bound and lower_bound.")


class SPHOptions(GravityMixin, TimeBasedMixin):
    """
    Options configuring the SPHSolver, which keeps the liquid incompressible with divergence-free smoothed particle
    hydrodynamics (DFSPH).

    The liquid is a single incompressible phase, without air to cushion its impacts, so the pressure it exerts on a wall
    it strikes exceeds measured values: averaged over a few milliseconds, the first impact of a dam break on the
    opposite wall peaks at about 1.4 to 1.8 times the experimental median, and the instantaneous peak grows sharper as
    the substep shrinks. Read wall pressures and forces averaged over the timescale of interest.

    Note
    ----
    If spatial hashing parameters are not given, we will compute them automatically this way: For `hash_grid_cell_size`, we will set it to be the `support_radius`, which is essentially 2 * `particle_size`. For `hash_grid_res`, if a small bound is given, it's used for the hash grid; otherwise, we use a default value of a 150^3 cube. Any grid bigger than that will results in too many cells hence not ideal.

    Parameters
    ----------
    particle_size : float, optional
        Particle diameter in meters. Defaults to 0.02.
    lower_bound : tuple, shape (3,), optional
        Lower bound of the simulation domain. Defaults to (-100.0, -100.0, 0.0).
    upper_bound : tuple, shape (3,), optional
        Upper bound of the simulation domain. Defaults to (100.0, 100.0, 100.0).
    hash_grid_res : tuple, optional
        Size of the spatially-repetitive spatial hashing grid in meters. If none, it will be computed automatically. Defaults to None.
    hash_grid_cell_size : float, optional
        Size of the lattic cell of the spatial hashing grid in meters. This should be at least 2 * `particle_size`. If none, it will be computed automatically. Defaults to None.
    max_divergence_error : float, optional
        Maximum divergence error for DFSPH. Defaults to 0.1.
    max_density_error_percent : float, optional
        Average density error that DFSPH allows at the end of a substep, in percent of the rest density, so 0.1 means
        0.1%. A lower value keeps the liquid closer to incompressible and its pressure steadier from one substep to the
        next, at the cost of more solver iterations per substep. A larger value saves iterations, but lets the pressure
        swing between substeps, which can shake a liquid at rest and the bodies it carries. Defaults to 0.01.
    max_divergence_solver_iterations : int, optional
        Maximum number of iterations for the divergence solver. Defaults to 100.
    max_density_solver_iterations : int, optional
        Maximum number of iterations for the density solver. Defaults to 100.
    vis : gs.options.ParticleVisOptions, optional
        How the entities of the solver are drawn and the markers it draws (see ``gs.options.ParticleVisOptions``).
    """

    particle_size: PositiveFloat = Field(default=0.02, frozen=True)

    lower_bound: Vec3FType = Field(default=(-100.0, -100.0, 0.0), frozen=True)
    upper_bound: Vec3FType = Field(default=(100.0, 100.0, 100.0), frozen=True)

    # spatial hashing
    # size of the spatially-repetitive hash grid in meters
    hash_grid_res: Vec3FType | None = Field(default=None, frozen=True)
    # size of the cubic cell in meters
    hash_grid_cell_size: PositiveFloat | None = Field(default=None, frozen=True)

    # DFSPH parameters
    max_divergence_error: PositiveFloat = Field(default=0.1, frozen=True)
    max_density_error_percent: PositiveFloat = Field(default=0.01, frozen=True)
    max_divergence_solver_iterations: PositiveInt = Field(default=100, frozen=True)
    max_density_solver_iterations: PositiveInt = Field(default=100, frozen=True)

    vis: ParticleVisOptions = Field(default_factory=ParticleVisOptions)

    _support_radius: float = PrivateAttr(default=0.0)
    _hash_grid_res: np.ndarray = PrivateAttr(default=None)

    @model_validator(mode="before")
    @classmethod
    def _resolve_defaults(cls, data: dict) -> dict:
        particle_size = data.get("particle_size", 0.02)
        support_radius = 2 * particle_size
        if data.get("hash_grid_cell_size") is None:
            data["hash_grid_cell_size"] = support_radius
        return data

    def model_post_init(self, context: Any) -> None:
        if not np.all(np.array(self.upper_bound) > np.array(self.lower_bound)):
            gs.raise_exception("Invalid pair of upper_bound and lower_bound.")

        self._support_radius = 2 * self.particle_size

        if self.hash_grid_cell_size < self._support_radius:
            gs.raise_exception("`hash_grid_cell_size` should not be smaller than 2 * `particle_size`.")

        if self.hash_grid_res is None:
            max_hash_grid_res = np.ceil(
                (np.array(self.upper_bound) - np.array(self.lower_bound)) / self.hash_grid_cell_size
            )
            self._hash_grid_res = np.minimum(max_hash_grid_res, 150).astype(int).tolist()
        else:
            self._hash_grid_res = np.ceil(np.array(self.hash_grid_res) / self.hash_grid_cell_size).astype(int).tolist()


class PBDOptions(GravityMixin, TimeBasedMixin):
    """
    Options configuring the PBDSolver.

    Note
    ----
    If spatial hashing parameters are not given, we will compute them automatically this way: For `hash_grid_cell_size`, we will set it to be 1.25 * `particle_size`. For `hash_grid_res`, if a small bound is given, it's used for the hash grid; otherwise, we use a default value of a 150^3 cube. Any grid bigger than that will results in too many cells hence not ideal.

    Parameters
    ----------
    max_stretch_solver_iterations : int, optional
        Maximum number of iterations for the solving stretch constraints. Defaults to 4.
    max_bending_solver_iterations : int, optional
        Maximum number of iterations for the solving bending constraints. Defaults to 1.
    max_volume_solver_iterations : int, optional
        Maximum number of iterations for the solving volume constraints. Defaults to 1.
    max_density_solver_iterations : int, optional
        Maximum number of iterations for the solving density constraints. Defaults to 1.
    max_viscosity_solver_iterations : int, optional
        Maximum number of iterations for the solving viscosity constraints. Defaults to 1.
    particle_size : float, optional
        Particle diameter in meters. Defaults to 1e-2.
    hash_grid_res : tuple, optional
        Size of the spatially-repetitive spatial hashing grid in meters. If none, it will be computed automatically. Defaults to None.
    hash_grid_cell_size : float, optional
        Size of the lattic cell of the spatial hashing grid in meters. This should be at least 1.25 * `particle_size`. If none, it will be computed automatically. Defaults to None.
    lower_bound : tuple, shape (3,), optional
        Lower bound of the simulation domain. Defaults to (-100.0, -100.0, 0.0).
    upper_bound : tuple, shape (3,), optional
        Upper bound of the simulation domain. Defaults to (100.0, 100.0, 100.0).
    vis : gs.options.PBDVisOptions, optional
        How the entities of the solver are drawn and the markers it draws (see ``gs.options.PBDVisOptions``).
    """

    # constraints solving iterations
    max_stretch_solver_iterations: PositiveInt = Field(default=4, frozen=True)
    max_bending_solver_iterations: PositiveInt = Field(default=1, frozen=True)
    max_volume_solver_iterations: PositiveInt = Field(default=1, frozen=True)
    max_density_solver_iterations: PositiveInt = Field(default=1, frozen=True)
    max_viscosity_solver_iterations: PositiveInt = Field(default=1, frozen=True)

    # self collision
    particle_size: PositiveFloat = Field(default=1e-2, frozen=True)

    # spatial hashing
    # size of the spatially-repetitive hash grid in meters
    hash_grid_res: Vec3FType | None = Field(default=None, frozen=True)
    # size of the cubic cell in meters
    hash_grid_cell_size: PositiveFloat | None = Field(default=None, frozen=True)

    lower_bound: Vec3FType = Field(default=(-100.0, -100.0, 0.0), frozen=True)
    upper_bound: Vec3FType = Field(default=(100.0, 100.0, 100.0), frozen=True)

    vis: PBDVisOptions = Field(default_factory=PBDVisOptions)

    _hash_grid_res: np.ndarray = PrivateAttr(default=None)

    @model_validator(mode="before")
    @classmethod
    def _resolve_defaults(cls, data: dict) -> dict:
        particle_size = data.get("particle_size", 1e-2)
        # NOTE: 1.25 is a safety factor, as inside one single substep, multiple substages can change the position of
        # the particles but we only do spatial hashing once. The grid cell needs to be a bit bigger so that neighbours
        # are not missed.
        if data.get("hash_grid_cell_size") is None:
            data["hash_grid_cell_size"] = 1.25 * particle_size
        return data

    def model_post_init(self, context: Any) -> None:
        if not np.all(np.array(self.upper_bound) > np.array(self.lower_bound)):
            gs.raise_exception("Invalid pair of upper_bound and lower_bound.")

        if self.hash_grid_cell_size < 1.25 * self.particle_size:
            gs.raise_exception("`hash_grid_cell_size` should not be smaller than 1.25 * `particle_size`.")

        if self.hash_grid_res is None:
            max_hash_grid_res = np.ceil(
                (np.array(self.upper_bound) - np.array(self.lower_bound)) / self.hash_grid_cell_size
            )
            self._hash_grid_res = np.minimum(max_hash_grid_res, 150).astype(int).tolist()
        else:
            self._hash_grid_res = np.ceil(np.array(self.hash_grid_res) / self.hash_grid_cell_size).astype(int).tolist()


class FEMVisOptions(Options):
    """
    Options configuring the markers of the FEM solver, which the interactive viewer and the debug cameras draw.

    Parameters
    ----------
    constraints : bool, optional
        Whether to draw the vertex constraints, as a point at each constrained vertex and a line to its target. Their
        state is read back at each frame drawn. Defaults to False.
    """

    constraints: StrictBool = False


class FEMOptions(GravityMixin, TimeBasedMixin):
    """
    Options configuring the FEMSolver.

    Note
    ----
    - Damping coefficients are used to control the damping effect in the simulation.
    They are used in the Rayleigh Damping model, which is a common damping model in FEM simulations.
    Reference: https://doc.comsol.com/5.5/doc/com.comsol.help.sme/sme_ug_modeling.05.083.html
    - TODO Move it to material parameters in the future instead of solver options.

    Parameters
    ----------
    damping : float, optional
        Damping factor. Defaults to 0.0.
    use_implicit_solver : bool, optional
        Whether to use the implicit solver. Defaults to False.
        Implicit solver is a more stable solver for FEM. It can be used with a large time step.
    n_newton_iterations : int, optional
        Maximum number of Newton iterations. Defaults to 1. Only used when `use_implicit_solver` is True.
    n_pcg_iterations : int, optional
        Maximum number of PCG iterations. Defaults to 500. Only used when `use_implicit_solver` is True.
    n_linesearch_iterations : int, optional
        Maximum number of line search iterations. Defaults to 0. Only used when `use_implicit_solver` is True.
    newton_dx_threshold : float, optional
        Displacement of the vertices over a Newton iteration, in meters and root mean square, below which the Newton
        iterations of an environment stop. A larger value saves iterations and leaves a larger error in the solve.
        Defaults to 1e-6. Only used when `use_implicit_solver` is True.
    pcg_threshold : float, optional
        Accuracy of the linear solves of the implicit solver, as the reduction of their squared residual relative to the
        start of each Newton iteration. A smaller value leaves a smaller error in the positions, which scales with the
        square root of this value, each tenfold reduction costing a roughly constant number of extra linear iterations.
        Defaults to None, resolved from the simulation:
        - 1e-6 in single precision, whose rounding caps the accuracy of stiff bodies below that value anyway;
        - 1e-9 in double precision, an error of about 1e-7 of the motion of stiff bodies and 1e-5 of soft ones;
        - the round-off of the simulation precision when `requires_grad` is True, since gradients need the exact
          solution of each substep.
        An explicit value applies in every case, a value below the round-off of the simulation precision acting as that
        round-off. Only used when `use_implicit_solver` is True.
    linesearch_c : float, optional
        Line search sufficient decrease parameter. Defaults to 1e-4. Only used when `use_implicit_solver` is True.
    linesearch_tau : float, optional
        Line search step size reduction factor. Defaults to 0.5. Only used when `use_implicit_solver` is True.
    damping_alpha : float, optional
        Rayleigh Damping factor for the implicit solver. Defaults to 0.5. Only used when `use_implicit_solver` is True.
    damping_beta : float, optional
        Rayleigh Damping factor for the implicit solver. Defaults to 5e-4. Only used when `use_implicit_solver` is True.
    max_vertex_constraints : int, optional
        Maximum number of constrained vertices per environment (see `FEMEntity.set_vertex_constraints`), on top of the
        vertices that the vertex options of the entities fix. Constraining one past it raises. A larger value lets more
        vertices be pinned, at the cost of 56 bytes of memory per slot and per environment in single precision, 100 in
        double precision. Defaults to 64.
    vis : gs.options.FEMVisOptions, optional
        The markers the solver draws (see ``gs.options.FEMVisOptions``).
    """

    damping: NonNegativeFloat = Field(default=0.0, frozen=True)
    use_implicit_solver: StrictBool = Field(default=False, frozen=True)
    n_newton_iterations: PositiveInt = Field(default=1, frozen=True)
    n_pcg_iterations: PositiveInt = Field(default=500, frozen=True)
    n_linesearch_iterations: NonNegativeInt = Field(default=0, frozen=True)
    newton_dx_threshold: PositiveFloat = Field(default=1e-6, frozen=True)
    pcg_threshold: PositiveFloat | None = Field(default=None, frozen=True)
    linesearch_c: PositiveFloat = Field(default=1e-4, frozen=True)
    linesearch_tau: PositiveFloat = Field(default=0.5, frozen=True)
    damping_alpha: NonNegativeFloat = Field(default=0.5, frozen=True)
    damping_beta: NonNegativeFloat = Field(default=5e-4, frozen=True)
    max_vertex_constraints: NonNegativeInt = Field(default=64, frozen=True)
    vis: FEMVisOptions = Field(default_factory=FEMVisOptions)
