"""The pull of MPM particles toward the rigid links they are attached to, run after the coupling of the solvers."""

from typing import TYPE_CHECKING

import numpy as np
import torch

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

if TYPE_CHECKING:
    from genesis.engine.entities import MPMEntity


class RigidMPMAttachmentInfo(Data, kind=DataKind.CONSTANT):
    """The particles of the MPM entities attached to rigid links (see ``gs.options.Particle.attached_link``)."""

    # The index of each bound particle among those of the MPM solver, the link it is attached to, and its position in the frame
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
    rigid_mpm_attachment_info: RigidMPMAttachmentInfo,
    mpm_config: qd.template(),
    is_backward: qd.template(),
):
    """
    Move the particles attached to rigid links with their links and couple their velocities both ways.

    The particles are read once the substep integrated them, past the grid-to-particle transfer. Their forces add
    exactly to the coupling forces of the links with `is_deterministic` (see func_add_external_wrench), except in the
    variant autodiff reverses (`is_backward`).
    """
    for i_hp, i_b in qd.ndrange(
        rigid_mpm_attachment_info.particles_idx.shape[0],
        mpm_state.particles.pos.shape[1],
        axes=qd.static(eoa(mpm_state.particles.pos)),
    ):
        i_p = rigid_mpm_attachment_info.particles_idx[i_hp]
        if mpm_state.particles.is_active[i_p, i_b]:
            i_l = rigid_mpm_attachment_info.particles_link_idx[i_hp]

            # The target position follows the link in minimal coordinates
            new_x_pos = gu.qd_transform_by_trans_quat(
                rigid_mpm_attachment_info.particles_pos_local[i_hp],
                trans=links_state.pos[i_l, i_b],
                quat=links_state.quat[i_l, i_b],
            )

            # The velocity closing the gap over the step moves the particles incrementally over its substeps
            x_pos = mpm_state.particles.pos[i_p, i_b]
            xd_vel = (new_x_pos - x_pos) / dt
            vel_d = (xd_vel - mpm_state.particles.vel[i_p, i_b]) * qd.exp(
                -dt * rigid_mpm_attachment_info.particles_damping[i_hp]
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
                i_p, i_b, vel=vel_d * rigid_mpm_attachment_info.particles_soft_dv_coef[i_hp], mpm_state=mpm_state
            )


class RigidMPMAttachment(BuildableMixin):
    """
    Drive the particles of the MPM entities attached to rigid links toward their links (see
    kernel_update_bound_particles).

    The simulator hands it the MPM entities with particles attached to links (see ``MPMEntity.particles_attachment``),
    and runs the update once the particles left the grid.
    """

    def __init__(self, entities: list["MPMEntity"], mpm_solver: MPMSolver, rigid_solver: RigidSolver) -> None:
        self._entities = entities
        self.mpm_solver = mpm_solver
        self.rigid_solver = rigid_solver
        self.rigid_mpm_attachment_info: RigidMPMAttachmentInfo | None = None

    @gs.assert_unbuilt
    def build(self) -> None:
        attachments = [entity.particles_attachment for entity in self._entities]
        particles_idx = [
            entity.particle_start + attachment.particles_idx for entity, attachment in zip(self._entities, attachments)
        ]
        particles_link_idx = [attachment.links_idx for attachment in attachments]
        particles_pos_local = [attachment.pos_local for attachment in attachments]
        particles_damping = [attachment.damping for attachment in attachments]
        particles_soft_dv_coef = [attachment.soft_dv_coef for attachment in attachments]

        info = RigidMPMAttachmentInfo(sizes=dict(particles=sum(map(len, particles_idx))))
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
        self.rigid_mpm_attachment_info = info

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
            self.rigid_mpm_attachment_info,
            self.mpm_solver.mpm_config,
            is_backward=False,
        )
