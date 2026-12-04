import functools
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.constants import STRUCTURE
from genesis.engine.state_change import mutates
from genesis.utils.misc import broadcast_tensor
from genesis.utils.morph_generator import get_links_neutral_geometry

from .particle_entity import ParticleEntity, ParticleEntityDescription, assert_active

if TYPE_CHECKING:
    from genesis.engine.scene import Scene
    from genesis.engine.solvers.mpm_solver import MPMSolver


def assert_muscle(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if not isinstance(self.material, gs.materials.MPM.Muscle):
            gs.raise_exception("This method is only supported by entities with 'MPM.Muscle' material.")
        return method(self, *args, **kwargs)

    return wrapper


class ParticlesAttachment(NamedTuple):
    """The particles of an MPM entity attached to rigid links, as its particle selections set them (see
    ``gs.options.Particle.attached_link``)."""

    particles_idx: np.ndarray
    """The index of each attached particle among those of the entity."""
    links_idx: np.ndarray
    """The index of the link each attached particle is attached to, among the links of its solver."""
    pos_local: np.ndarray
    """The position of each attached particle in the frame of its link, at the neutral configuration of its entity."""
    damping: np.ndarray
    """The damping of the pull toward the link of each attached particle (see ``gs.options.Particle.damping``)."""
    soft_dv_coef: np.ndarray
    """The share of the pull velocity each attached particle takes (see ``gs.options.Particle.soft_dv_coef``)."""


class MPMEntityDescription(ParticleEntityDescription):
    """Describe one MPM entity as its resolution left it: its sampled particles and its posed visual mesh."""


@qd.data_oriented
class MPMEntity(ParticleEntity):
    """
    MPM-based particle entity.

    Parameters
    ----------
    scene : Scene
        Scene object this entity belongs to.
    solver : Solver
        The solver responsible for simulating this entity.
    desc : MPMEntityDescription
        The description the entity is created from, holding its spec, its surface and its sampled particles.
    particle_size : float
        Particle size for discretization.
    idx : int
        Unique index of the entity.
    particle_start : int
        Starting particle index.
    """

    _description_cls = MPMEntityDescription

    def __init__(
        self,
        scene: "Scene",
        solver: "MPMSolver",
        desc: MPMEntityDescription,
        particle_size: float,
        idx: int,
        particle_start: int,
    ) -> None:
        need_skinning = desc.spec.material.structure == STRUCTURE.TEARABLE
        super().__init__(scene, solver, desc, particle_size, idx, particle_start, need_skinning)
        self._particles_attachment: ParticlesAttachment | None = None

    def _add_to_solver(self):
        super()._add_to_solver()
        if isinstance(self.material, gs.materials.MPM.Muscle) and isinstance(self._morph, gs.options.morphs.MeshSet):
            self.set_muscle_group(self.mesh_set_group_ids)

        # The particle selections resolve on the particles where the entity is added, once every rigid entity is added,
        # the later of two selections setting a field of one particle applying
        particles_pos = self.init_particles
        n_particles = len(particles_pos)
        # The position of the link each particle is attached to among the links attached, -1 for none
        links = []
        particles_link = np.full(n_particles, -1, dtype=gs.np_int)
        particles_is_tuned = np.zeros(n_particles, dtype=np.bool_)
        particle_defaults = gs.options.Particle()
        particles_damping = np.full(n_particles, particle_defaults.damping, dtype=gs.np_float)
        particles_soft_dv_coef = np.full(n_particles, particle_defaults.soft_dv_coef, dtype=gs.np_float)
        for patch in self.spec.patches:
            if not isinstance(patch.options, gs.options.Particle):
                continue
            # Each selector resolves among the particles the selectors before it hold
            patch_particles_idx = np.arange(n_particles)
            for particle_index in patch.selectors:
                if patch_particles_idx.size == 0:
                    break
                patch_particles_idx = patch_particles_idx[particle_index.match(particles_pos[patch_particles_idx])]
            if patch_particles_idx.size == 0:
                gs.raise_exception(
                    f"The selection {patch.selection_repr} holds no particle of MPM entity '{self.name}'."
                )
            fields_set = patch.options.model_fields_set
            if "attached_link" in fields_set:
                i_link = -1
                if patch.options.attached_link is not None:
                    links_attached = patch.options.attached_link.resolve()
                    if len(links_attached) != 1:
                        gs.raise_exception(
                            f"'attached_link' of {patch.selection_repr} selects {len(links_attached)} links, where it "
                            "takes a single one."
                        )
                    if not isinstance(links_attached[0], gs.engine.entities.rigid_entity.RigidLink):
                        gs.raise_exception(
                            f"'attached_link' of {patch.selection_repr} selects link '{links_attached[0].name}', which "
                            "belongs to no rigid entity."
                        )
                    if links_attached[0] not in links:
                        links.append(links_attached[0])
                    i_link = links.index(links_attached[0])
                particles_link[patch_particles_idx] = i_link
                # Releasing particles from their link releases them from the tuning of its pull too
                if i_link < 0:
                    particles_is_tuned[patch_particles_idx] = False
            if "damping" in fields_set:
                particles_damping[patch_particles_idx] = patch.options.damping
            if "soft_dv_coef" in fields_set:
                particles_soft_dv_coef[patch_particles_idx] = patch.options.soft_dv_coef
            if fields_set & {"damping", "soft_dv_coef"}:
                particles_is_tuned[patch_particles_idx] = True

        is_attached = particles_link >= 0
        if (particles_is_tuned & ~is_attached).any():
            gs.raise_exception(
                "'damping' and 'soft_dv_coef' of gs.options.Particle tune the pull toward a link, and some of the "
                "particles they are set on are attached to no link."
            )
        attached_idx = np.flatnonzero(is_attached)
        if attached_idx.size > 0:
            links_pos, links_quat, _ = get_links_neutral_geometry(links)
            attached_link = particles_link[attached_idx]
            self._particles_attachment = ParticlesAttachment(
                particles_idx=attached_idx,
                links_idx=np.array([link.idx for link in links], dtype=gs.np_int)[attached_link],
                pos_local=gu.inv_transform_by_trans_quat(
                    particles_pos[attached_idx], links_pos[attached_link], links_quat[attached_link]
                ),
                damping=particles_damping[attached_idx],
                soft_dv_coef=particles_soft_dv_coef[attached_idx],
            )

    @property
    def particles_attachment(self) -> ParticlesAttachment | None:
        """The particles attached to rigid links by the particle selections of the spec, None if there are none."""
        return self._particles_attachment

    def _add_particles_to_solver(self):
        self._solver.add_particles(self.active, self._particle_start, self.material, self._particles)

    # ------------------------------------------------------------------------------------
    # ---------------------------------- io & control ------------------------------------
    # ------------------------------------------------------------------------------------

    @assert_muscle
    def set_actuation(self, actus, envs_idx=None):
        """
        Set actuation values for each muscle group individually.

        Parameters
        ----------
        actus : int | array_like, shape ([M,] [n_particles,] [n_groups,])
            Tensor of actuation values.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        self.set_particles_actu(actus, envs_idx=envs_idx)

    @gs.assert_built
    @assert_muscle
    def set_particles_actu(self, actus, particles_idx_local=None, envs_idx=None):
        """
        Set particle actuation values.

        Parameters
        ----------
        actus: torch.Tensor, shape (M, N, 3)
            Activation value of each particle.
        particles_idx_local : torch.Tensor, shape (M, N)
            Index of the particles relative to this entity.
        envs_idx : torch.Tensor, shape (M,)
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        particles_idx = self._get_global_idx(
            particles_idx_local, self._n_particles, self._particle_start, unsafe=True, batched_idx=True
        )
        self._solver.set_particles_actu(actus, particles_idx, envs_idx, n_groups=self.material.n_groups)

    def get_particles_actu(self, envs_idx=None):
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        return self._solver.get_particles_actu(particles_idx, envs_idx)

    @assert_muscle
    def set_muscle_group(self, muscle_group):
        """
        Set the muscle group index for each particle.

        Parameters
        ----------
        muscle_group : torch.Tensor, shape ([n_particles,])
            A tensor with integer group IDs.
        """
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        self._solver.set_particles_muscle_group(muscle_group, particles_idx)

    @assert_muscle
    @assert_active
    def get_muscle_group(self):
        """
        Retrieve the muscle group index for each particle.

        Returns
        -------
        muscle_group : torch.Tensor, shape (n_particles,)
            A tensor containing the muscle group ID of each particle.
        """
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        return self._solver.get_particles_muscle_group(particles_idx)

    @assert_muscle
    @assert_active
    def set_muscle_direction(self, muscle_direction):
        """
        Set the muscle fiber direction for each particle.

        Parameters
        ----------
        muscle_direction : torch.Tensor, shape ([n_particles,] 3)
            A tensor with unit vectors representing muscle directions.
        """
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        self._solver.set_particles_muscle_direction(muscle_direction, particles_idx)

    @gs.assert_built
    @mutates
    def set_muscle(self, muscle_group=None, muscle_direction=None):
        """
        Set both the muscle group indices and direction vectors.

        Parameters
        ----------
        muscle_group : torch.Tensor, shape ([n_particles,]), optional
            A tensor  with group indices.
        muscle_direction : torch.Tensor, shape ([n_particles,] 3), optional
            A tensor with unit vectors.
        """
        if muscle_group is not None:
            self.set_muscle_group(muscle_group)

        if muscle_direction is not None:
            self.set_muscle_direction(muscle_direction)

    @assert_active
    def set_free(self, free):
        """
        Set particles as free or constrained.

        Parameters
        ----------
        free : torch.Tensor, shape ([n_particles,])
            A tensor indicating if each particle is free (1) or fixed (0).
        """
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        self._solver.set_particles_free(free, particles_idx)

    @assert_active
    def get_free(self):
        """
        Get free/fixed status for all particles.

        Returns
        -------
        free : torch.Tensor, shape (n_particles,)
            A tensor indicating free (1) or fixed (0) status.
        """
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        return self._solver.get_particles_free(particles_idx)

    # ------------------------------------------------------------------------------------
    # ------------------------------ particle constraints --------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def get_particles_in_bbox(self, bbox_min, bbox_max):
        """
        Get boolean mask for particles within a bounding box.

        Parameters
        ----------
        bbox_min : array_like, shape (3,)
            Minimum corner of the bounding box [x, y, z].
        bbox_max : array_like, shape (3,)
            Maximum corner of the bounding box [x, y, z].

        Returns
        -------
        mask : torch.Tensor, shape (n_envs, n_particles)
            Boolean mask where True indicates particle is within the bounding box.
        """
        bbox_min = torch.as_tensor(bbox_min, dtype=gs.tc_float, device=gs.device)
        bbox_max = torch.as_tensor(bbox_max, dtype=gs.tc_float, device=gs.device)

        # Get particle positions: shape (n_envs, n_particles, 3)
        poss = self.get_particles_pos()
        if poss.ndim == 2:
            poss = poss.unsqueeze(0)  # (1, n_particles, 3)

        # Vectorized bbox check: (n_envs, n_particles)
        mask = ((bbox_min <= poss) & (poss <= bbox_max)).all(dim=-1)
        return mask

    @gs.assert_built
    def set_particle_constraints(self, particles_mask, link_idx, stiffness):
        """
        Attach some particles to a rigid link with critically damped springs.

        Each particle is pulled toward the position it holds now, expressed in the frame of the link.

        Parameters
        ----------
        particles_mask : array_like, shape ([n_envs,] n_particles)
            Boolean mask indicating which particles to constrain.
        link_idx : int
            Global index of the rigid link to attach particles to.
        stiffness : float
            Spring stiffness for the constraint.
        """
        particles_mask = broadcast_tensor(
            particles_mask, gs.tc_bool, (self._solver.n_envs_, self._n_particles), ("envs_idx", "particles_idx")
        )
        self._solver.set_particle_constraints(particles_mask, link_idx, stiffness, particles_start=self._particle_start)

    @gs.assert_built
    def remove_particle_constraints(self, particles_mask=None):
        """
        Remove constraints from specified particles, or all if None.

        Parameters
        ----------
        particles_mask : None | array_like, shape ([n_envs,] n_particles), optional
            Boolean mask indicating which particles to unconstrain. If None, removes all constraints for this entity.
        """
        particles_mask = broadcast_tensor(
            True if particles_mask is None else particles_mask,
            gs.tc_bool,
            (self._solver.n_envs_, self._n_particles),
            ("envs_idx", "particles_idx"),
        )
        self._solver.remove_particle_constraints(particles_mask, particles_start=self._particle_start)

    # ------------------------------------------------------------------------------------
    # --------------------------------- naming methods -----------------------------------
    # ------------------------------------------------------------------------------------

    def _get_morph_identifier(self) -> str:
        return f"mpm_{super()._get_morph_identifier()}"
