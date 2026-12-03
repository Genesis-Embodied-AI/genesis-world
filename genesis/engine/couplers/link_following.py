"""The pull of MPM particles toward the rigid links they follow, run after the coupling of the solvers."""

from typing import TYPE_CHECKING

import numpy as np
import torch

import igl

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.mpm_solver import MPMInfo, MPMSolver, MPMState, func_add_particle_vel
from genesis.engine.solvers.rigid.abd.misc import func_add_external_wrench
from genesis.engine.solvers.rigid.data import LinksState
from genesis.engine.solvers.rigid.rigid_solver import RigidSolver
from genesis.grad.bridge import reversed_with
from genesis.utils.data import Data, DataKind, eoa, field
from genesis.utils.geom import PARTICLES
from genesis.utils.misc import BuildableMixin, qd_from_torch
from genesis.utils.morphs import get_links_neutral_geometry

if TYPE_CHECKING:
    from genesis.engine.entities import MPMEntity


class LinkFollowingInfo(Data, kind=DataKind.CONSTANT):
    """The particles of the MPM entities that follow rigid links (see ``gs.options.LinkAttachment``)."""

    # The index of each bound particle among those of the MPM solver, the link it follows, and its position in the frame
    # of that link when its entity was added
    particles_idx: qd.Tensor = field(int, shape=(PARTICLES,))
    particles_link_idx: qd.Tensor = field(int, shape=(PARTICLES,))
    particles_pos_local: qd.Tensor = field((float, 3), shape=(PARTICLES,))
    # The damping of the velocity closing the gap to the target and the share of it the particle takes
    particles_damping: qd.Tensor = field(float, shape=(PARTICLES,))
    particles_soft_dv_coef: qd.Tensor = field(float, shape=(PARTICLES,))


@reversed_with(is_backward=True)
@qd.kernel(fastcache=True)
def kernel_update_bound_particles(
    dt: float,
    mpm_state: MPMState,
    links_state: LinksState,
    mpm_info: MPMInfo,
    link_following_info: LinkFollowingInfo,
    mpm_config: qd.template(),
    is_backward: qd.template(),
):
    """
    Move the particles that follow rigid links with their links and couple their velocities both ways.

    The particles are read once the substep integrated them, past the grid-to-particle transfer. Their forces add
    exactly to the coupling forces of the links with `is_deterministic` (see func_add_external_wrench), except in the
    variant autodiff reverses (`is_backward`).
    """
    for i_hp, i_b in qd.ndrange(
        link_following_info.particles_idx.shape[0],
        mpm_state.particles.pos.shape[1],
        axes=qd.static(eoa(mpm_state.particles.pos)),
    ):
        i_p = link_following_info.particles_idx[i_hp]
        if mpm_state.particles.is_active[i_p, i_b]:
            i_l = link_following_info.particles_link_idx[i_hp]

            # The target position follows the link in minimal coordinates
            new_x_pos = gu.qd_transform_by_trans_quat(
                link_following_info.particles_pos_local[i_hp],
                trans=links_state.pos[i_l, i_b],
                quat=links_state.quat[i_l, i_b],
            )

            # The velocity closing the gap over the step moves the particles incrementally over its substeps
            x_pos = mpm_state.particles.pos[i_p, i_b]
            xd_vel = (new_x_pos - x_pos) / dt
            vel_d = (xd_vel - mpm_state.particles.vel[i_p, i_b]) * qd.exp(
                -dt * link_following_info.particles_damping[i_hp]
            )

            # Soft-to-rigid coupling, the step integrating the force
            mass_real = mpm_info.particles.mass[i_p] / mpm_info.particle_volume_scale[None]
            # The force on the link is the reaction of the force the link applies the particle
            func_add_external_wrench(
                i_l,
                i_b,
                x_pos,
                force=-mass_real * (vel_d / dt),
                torque=qd.Vector.zero(gs.qd_float, 3),
                links_state=links_state,
                is_exact=mpm_config.is_deterministic and not is_backward,
            )

            # Rigid-to-soft coupling, which may feed an unstable loop back
            func_add_particle_vel(
                i_p, i_b, vel=vel_d * link_following_info.particles_soft_dv_coef[i_hp], mpm_state=mpm_state
            )


class LinkFollowing(BuildableMixin):
    """
    Drive the particles of the MPM entities attached to rigid links toward their links (see
    kernel_update_bound_particles).

    The simulator hands it the MPM entities attached to links, and runs the update once the particles left the grid.
    """

    def __init__(self, entities: list["MPMEntity"], mpm_solver: MPMSolver, rigid_solver: RigidSolver) -> None:
        self._entities = entities
        self.mpm_solver = mpm_solver
        self.rigid_solver = rigid_solver
        self.link_following_info: LinkFollowingInfo | None = None

    @gs.assert_unbuilt
    def build(self) -> None:
        particles_idx, particles_link_idx, particles_pos_local = [], [], []
        particles_damping, particles_soft_dv_coef = [], []
        for entity in self._entities:
            attachment = entity.spec.link_attachment
            links = attachment.links.resolve()
            if any(link.entity.solver is not self.rigid_solver for link in links):
                gs.raise_exception("gs.options.LinkAttachment attaches particles to the links of rigid entities alone.")
            links_pos, links_quat, links_geoms_mesh = get_links_neutral_geometry(links)
            # Each particle attaches to the link whose nearest collision geom lies nearest to it, inside a geom counting
            # as nearer than outside of any
            particles_pos = entity.init_particles
            links_dist = np.stack(
                [
                    np.min([igl.signed_distance(particles_pos, verts, faces)[0] for verts, faces in geoms_mesh], axis=0)
                    if geoms_mesh
                    else np.full(len(particles_pos), np.inf)
                    for geoms_mesh in links_geoms_mesh
                ]
            )
            if np.isinf(links_dist).all():
                gs.raise_exception("gs.options.LinkAttachment attaches particles to links holding collision geoms.")
            particles_link = links_dist.argmin(axis=0)
            n_particles = len(particles_pos)
            particles_idx.append(entity.particle_start + np.arange(n_particles))
            particles_link_idx.append(np.array([link.idx for link in links], dtype=gs.np_int)[particles_link])
            particles_pos_local.append(
                gu.inv_transform_by_trans_quat(particles_pos, links_pos[particles_link], links_quat[particles_link])
            )
            particles_damping.append(np.full(n_particles, attachment.damping, dtype=gs.np_float))
            particles_soft_dv_coef.append(np.full(n_particles, attachment.soft_dv_coef, dtype=gs.np_float))

        info = LinkFollowingInfo(sizes=dict(particles=sum(map(len, particles_idx))))
        for array, values in (
            (info.particles_idx, particles_idx),
            (info.particles_link_idx, particles_link_idx),
            (info.particles_pos_local, particles_pos_local),
            (info.particles_damping, particles_damping),
            (info.particles_soft_dv_coef, particles_soft_dv_coef),
        ):
            qd_from_torch(array, torch.from_numpy(np.concatenate(values)))
        if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
            torch.mps.synchronize()
        self.link_following_info = info

        self._is_built = True

    def destroy(self) -> None:
        self._is_built = False

    @gs.assert_built
    def update_bound_particles(self) -> None:
        kernel_update_bound_particles(
            self.mpm_solver.sim.dt,
            self.mpm_solver.mpm_state,
            self.rigid_solver.dyn_state.links,
            self.mpm_solver.mpm_info,
            self.link_following_info,
            self.mpm_solver.mpm_config,
            is_backward=False,
        )
