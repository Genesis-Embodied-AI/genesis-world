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
from genesis.utils.morphs import get_links_neutral_geometry

if TYPE_CHECKING:
    from genesis.engine.entities import MPMEntity
    from genesis.engine.entities.rigid_entity import RigidLink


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

    The simulator hands it the MPM entities attached to links, and runs the update once the particles left the grid.
    """

    def __init__(self, entities: list["MPMEntity"], mpm_solver: MPMSolver, rigid_solver: RigidSolver) -> None:
        self._entities = entities
        self.mpm_solver = mpm_solver
        self.rigid_solver = rigid_solver
        self.rigid_mpm_attachment_info: RigidMPMAttachmentInfo | None = None

    @gs.assert_unbuilt
    def build(self) -> None:
        particles_idx, particles_link_idx, particles_pos_local = [], [], []
        particles_damping, particles_soft_dv_coef = [], []
        for entity in self._entities:
            # The patches select particles where the entity is added, the later of two patches setting a field of one
            # particle applying
            particles_pos = entity.init_particles
            n_particles = len(particles_pos)
            # The position of the link each particle is attached to among the links attached, -1 for none
            links: list["RigidLink"] = []
            particles_link = np.full(n_particles, -1, dtype=gs.np_int)
            particles_is_tuned = np.zeros(n_particles, dtype=np.bool_)
            particle_defaults = gs.options.Particle()
            entity_particles_damping = np.full(n_particles, particle_defaults.damping, dtype=gs.np_float)
            entity_particles_soft_dv_coef = np.full(n_particles, particle_defaults.soft_dv_coef, dtype=gs.np_float)
            for patch in entity.spec.patches:
                if not isinstance(patch.options, gs.options.Particle):
                    continue
                # Each selector resolves among the particles the selectors before it hold
                patch_particles_idx = np.arange(n_particles)
                for particle_index in patch.selectors:
                    if patch_particles_idx.size == 0:
                        break
                    patch_particles_idx = patch_particles_idx[particle_index.match(particles_pos[patch_particles_idx])]
                if patch_particles_idx.size == 0:
                    gs.raise_exception(f"The selection {patch.selection_repr} holds no particle of the MPM entity.")
                fields_set = patch.options.model_fields_set
                if "attached_link" in fields_set:
                    i_link = -1
                    if patch.options.attached_link is not None:
                        links_followed = patch.options.attached_link.resolve()
                        if len(links_followed) != 1:
                            gs.raise_exception(
                                f"'attached_link' of {patch.selection_repr} selects {len(links_followed)} links, where "
                                "it takes a single one."
                            )
                        if links_followed[0].entity.solver is not self.rigid_solver:
                            gs.raise_exception(
                                f"'attached_link' of {patch.selection_repr} selects link '{links_followed[0].name}', "
                                "which belongs to no rigid entity."
                            )
                        if links_followed[0] not in links:
                            links.append(links_followed[0])
                        i_link = links.index(links_followed[0])
                    particles_link[patch_particles_idx] = i_link
                    # Releasing particles from their link releases them from the tuning of its pull too
                    if i_link < 0:
                        particles_is_tuned[patch_particles_idx] = False
                if "damping" in fields_set:
                    entity_particles_damping[patch_particles_idx] = patch.options.damping
                if "soft_dv_coef" in fields_set:
                    entity_particles_soft_dv_coef[patch_particles_idx] = patch.options.soft_dv_coef
                if fields_set & {"damping", "soft_dv_coef"}:
                    particles_is_tuned[patch_particles_idx] = True

            is_bound = particles_link >= 0
            if (particles_is_tuned & ~is_bound).any():
                gs.raise_exception(
                    "'damping' and 'soft_dv_coef' of gs.options.Particle tune the pull toward a link, and some of the particles "
                    "they are set on are attached to no link."
                )
            bound_idx = np.flatnonzero(is_bound)
            if bound_idx.size == 0:
                continue
            links_pos, links_quat, _ = get_links_neutral_geometry(links)
            bound_link = particles_link[bound_idx]
            particles_idx.append(entity.particle_start + bound_idx)
            particles_link_idx.append(np.array([link.idx for link in links], dtype=gs.np_int)[bound_link])
            particles_pos_local.append(
                gu.inv_transform_by_trans_quat(particles_pos[bound_idx], links_pos[bound_link], links_quat[bound_link])
            )
            particles_damping.append(entity_particles_damping[bound_idx])
            particles_soft_dv_coef.append(entity_particles_soft_dv_coef[bound_idx])

        if not particles_idx:
            self._is_built = True
            return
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
