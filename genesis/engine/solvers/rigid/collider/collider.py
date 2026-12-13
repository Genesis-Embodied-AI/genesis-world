"""
Collider module for the collision detection of the rigid solver.

This module provides the collision detection of the rigid solver,
including broad-phase (sweep-and-prune), narrow-phase (convex-convex, SDF-based,
terrain), and contact management.
"""

from collections.abc import Iterator
from itertools import product
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

import igl

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.mesh as mu
from genesis.engine.entities.rigid_entity.description import _balanced_variant_mapping
from genesis.engine.entities.rigid_entity.rigid_entity import compute_forward_kinematics
from genesis.engine.solvers.rigid.constraint.data import ConstraintState
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.engine.state_change import TrackedCache, no_read_guard, scoped_kind
from genesis.grad.bridge import register_custom_backward
from genesis.utils.data import ConfigItem, DataItem, DataKind, iter_data, opt_in
from genesis.utils.misc import (
    assign_indexed_tensor,
    get_gpu_core_count,
    indices_to_mask,
    qd_to_numpy,
    qd_to_torch,
    tensor_to_array,
    unique_rows,
)
from genesis.utils.sdf import SDF, SDFInfo

from . import gjk, mpr, support_field
from .broadphase import func_broad_phase
from .constants import CCD_ALGORITHM_CODE
from .contact import (
    func_clamp_prune_contacts,
    func_clamp_prune_contacts_coop,
    kernel_collider_clear,
    kernel_collider_get_contact_forces_padded,
    kernel_collider_get_contact_points_padded,
    kernel_collider_get_contacts,
    kernel_collider_reset,
    kernel_get_links_net_contact_force,
    kernel_masked_collider_clear,
    kernel_masked_collider_reset,
    kernel_set_upstream_grad,
)
from .data import ColliderConfig, ColliderInfo, ColliderState, DiffContactInput, GJKInfo, GJKScratch, GJKState
from .mpr import MPRInfo, MPRScratch, MPRState
from .narrowphase import (
    func_narrowphase_any_vs_terrain,
    func_narrowphase_contact_0,
    func_narrowphase_convex_specializations,
    func_narrowphase_convex_vs_convex,
    func_narrowphase_multicontact,
    func_narrowphase_nonconvex_vs_nonterrain,
    kernel_narrowphase_diff_convex_vs_convex,
)
from .support_field import SupportFieldInfo

if TYPE_CHECKING:
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver

# The fields of the contacts 'get_contacts' returns that follow the geometry and the model alone
_CONTACT_POINT_KEYS = ("link_a", "link_b", "geom_a", "geom_b", "penetration", "position", "normal")


class _ContactsCache(NamedTuple):
    keys: tuple[str, ...]
    arrays: tuple[qd.Tensor, ...]
    cache: TrackedCache


class Collider:
    def __init__(self, rigid_solver: "RigidSolver"):
        self._solver = rigid_solver

        self._mc_perturbation = 1e-3 if self._solver._enable_mujoco_compatibility else 5e-3
        self._mc_tolerance = 1e-3 if self._solver._enable_mujoco_compatibility else 1.5e-2
        self._max_box_pair_contacts = 16
        self._diff_pos_tolerance = 1e-2
        self._diff_normal_tolerance = 1e-2
        self._prune_deep_penetration_ratio = 3.0
        self._prune_max_contacts_per_link_pair = 32
        self._prune_max_contacts_floor = 512

        self._init_config()
        self._is_split_narrowphase = gs.backend != gs.cpu and not self._solver._requires_grad

        # Two threads per core fill the warp slots the register use of the terrain pass leaves
        self._n_terrain_threads = 1
        if self.collider_config.has_terrain and gs.backend != gs.cpu:
            self._n_terrain_threads = 2 * self.collider_config.n_gpu_cores
        # The split narrowphase launches one thread per core, its contact_0 pass rounding up to whole environments. An
        # upper-bound estimate of the core count sizes these launches (Genesis-Embodied-AI/Genesis#2616). The scratch
        # states of the passes run are opted in before the narrowphase sub-components build their scratch.
        if self._is_split_narrowphase:
            gpu_cores = self.collider_config.n_gpu_cores
            n_contact0_threads = self._solver.n_envs_ * ((gpu_cores + self._solver.n_envs_ - 1) // self._solver.n_envs_)
            ccd = self.collider_config.ccd_algorithm
            if ccd in (CCD_ALGORITHM_CODE.MPR, CCD_ALGORITHM_CODE.MJ_MPR):
                opt_in(MPRScratch.contact_0, workers=n_contact0_threads)
                opt_in(MPRScratch.multicontact, workers=max(2 * gpu_cores, self._n_terrain_threads))
                if ccd == CCD_ALGORITHM_CODE.MPR:
                    opt_in(GJKScratch.multicontact, workers=2 * gpu_cores)
            else:
                if self.collider_config.has_terrain:
                    opt_in(MPRScratch.multicontact, workers=self._n_terrain_threads)
                opt_in(GJKScratch.contact_0, workers=n_contact0_threads)
                opt_in(GJKScratch.multicontact, workers=2 * gpu_cores)
        else:
            opt_in(MPRScratch.main, workers=self._solver.n_envs_)
            if self.collider_config.has_terrain:
                opt_in(MPRScratch.multicontact, workers=self._n_terrain_threads)
            opt_in(GJKScratch.main, workers=self._solver.n_envs_)

        if self.collider_config.has_nonconvex_nonterrain:
            opt_in(SDFInfo)
        opt_in(SupportFieldInfo)

        # Each narrowphase sub-component builds its own info
        self.sdf = SDF(rigid_solver)
        self.mpr = mpr.MPR(rigid_solver)
        self.gjk = gjk.GJK(rigid_solver)
        self.support_field = support_field.SupportField(rigid_solver)

        self._init_collision_fields()

        # Make sure that the initial state is clean
        self.clear()

        rigid_solver.changelog.register_arrays(self.data)
        rigid_solver.changelog.register_cleaner(self.reset)
        # The results of 'get_contacts' by layout, the contact points apart from their forces, which also follow the
        # dynamics (see 'invalidated_by' in collider/data.py).
        contact_data = self.collider_state.contact_data
        n_contacts, contact_sort_idx = self.collider_state.n_contacts, self.collider_state.contact_sort_idx
        contact_points_arrays = (
            n_contacts,
            contact_sort_idx,
            contact_data.link_a_idx,
            contact_data.link_b_idx,
            contact_data.geom_a_idx,
            contact_data.geom_b_idx,
            contact_data.penetration,
            contact_data.pos,
            contact_data.normal,
        )
        if self._solver.rigid_config.enable_torsional_friction:
            contact_forces_keys = ("force", "torque")
            contact_forces_arrays = (n_contacts, contact_sort_idx, contact_data.force, contact_data.torque)
        else:
            contact_forces_keys = ("force",)
            contact_forces_arrays = (n_contacts, contact_sort_idx, contact_data.force)
        self._contacts_caches = (
            _ContactsCache(_CONTACT_POINT_KEYS, contact_points_arrays, TrackedCache(*contact_points_arrays)),
            _ContactsCache(contact_forces_keys, contact_forces_arrays, TrackedCache(*contact_forces_arrays)),
        )
        # The net contact force of every link (see 'get_links_net_contact_force'), which follows the forces of the
        # contacts and the links they pair
        self._links_net_contact_force_cache = TrackedCache(
            n_contacts, contact_sort_idx, contact_data.link_a_idx, contact_data.link_b_idx, contact_data.force
        )

    @property
    def geom_pair_idx(self) -> np.ndarray:
        """The index of the valid geom pair of every two geoms, -1 for the geoms that never collide, read-only.

        The table is symmetric, so a pair finds its index in whichever order its geoms come. It is computed on the host
        from the descriptions alone, so that it is known before anything is allocated on the device.
        """
        return self._geom_pair_idx

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield every array and static config of the collider (see 'Solver.data')."""
        structs = [
            (self, "collider_config"),
            (self.gjk, "gjk_config"),
            (self, "collider_info"),
            (self.mpr, "mpr_info"),
            (self.gjk, "gjk_info"),
            (self.support_field, "support_field_info"),
            (self.sdf, "sdf_info"),
            (self, "collider_state"),
            *[(self.mpr, name) for name in ("mpr_state", "contact_0_mpr_state", "multicontact_mpr_state")],
            *[(self.gjk, name) for name in ("gjk_state", "contact_0_gjk_state", "multicontact_gjk_state")],
        ]
        for owner, name in structs:
            yield from iter_data(owner, name)

    def _init_config(self) -> None:
        # The contact patch (polygon clipping over the touching faces) skips perturbation whenever it ran (see
        # has_manifold in GJKState). It defaults on under MuJoCo compatibility with GJK because the reference engine
        # builds its manifolds that way inside its GJK/EPA and runs its perturbation scheme only in its legacy fallback
        # pipeline, which the MPR compatibility pipeline mirrors. It defaults off otherwise, as the perturbation-based
        # detection is more reliable on marginal manifolds.
        enable_contact_patch = self._solver._options.enable_contact_patch
        if enable_contact_patch is None:
            enable_contact_patch = (
                self._solver._enable_mujoco_compatibility
                and self._solver._options.use_gjk_collision
                and self._solver._enable_multi_contact
            )
        elif enable_contact_patch:
            if not self._solver._options.use_gjk_collision:
                gs.raise_exception("'enable_contact_patch' requires 'use_gjk_collision'.")
            if not self._solver._enable_multi_contact:
                gs.raise_exception("'enable_contact_patch' requires 'enable_multi_contact'.")
        self._solver._options.enable_contact_patch = enable_contact_patch

        # Identify the convex collision detection (ccd) algorithm
        if self._solver._options.use_gjk_collision:
            if self._solver._enable_mujoco_compatibility:
                ccd_algorithm = CCD_ALGORITHM_CODE.MJ_GJK
            else:
                ccd_algorithm = CCD_ALGORITHM_CODE.GJK
        else:
            if self._solver._enable_mujoco_compatibility:
                ccd_algorithm = CCD_ALGORITHM_CODE.MJ_MPR
            else:
                ccd_algorithm = CCD_ALGORITHM_CODE.MPR

        # The contact patch can hand back the full clipped polygon of a box-box pair, up to 8 contacts (see
        # func_clip_polygon), which the convex budget must hold or the extra witnesses of the patch are lost.
        if self._solver.rigid_config.requires_grad:
            max_contacts_per_convex_pair = 20
        elif self._solver._options.enable_contact_patch:
            max_contacts_per_convex_pair = 8
        else:
            max_contacts_per_convex_pair = 5
        # A terrain pair holds the contacts that best carry the wrench of the patches of all the faces it rests on, a
        # cap that sizes the buffers (see func_reduce_contacts_by_wrench)
        max_contacts_per_terrain_pair = 8

        # Nonconvex pairs and box-box pairs emit a whole contact ring or face patch, so they share a cap of their own,
        # which keeps the buffer of ordinary convex pairs small. Fewer points let parts of an extended patch drop out
        # as the geometry moves, losing constraint directions and letting geoms slip.
        max_contacts_per_nonconvex_pair = 40
        if self._solver._options.box_box_detection and sum(g.type == gs.GEOM_TYPE.BOX for g in self._solver.geoms) > 1:
            max_contacts_per_nonconvex_pair = max(max_contacts_per_nonconvex_pair, self._max_box_pair_contacts)

        # Compute the valid geom pairs and algorithm flags in a single pass
        (
            self._n_valid_geom_pairs,
            self._geom_pair_idx,
            self._valid_geom_pairs,
            has_terrain,
            has_convex_specialization,
            has_nonconvex_nonterrain,
            self._large_contact_pair_mask,
        ) = self._compute_geom_pair_idx()

        # The hull prune drops a contact only from a (link_a_idx, link_b_idx) bucket of at least 3 contacts, the middle
        # one of 3 collinear points being the smallest case, so the pass is compiled in whenever some pair of links can
        # emit 3 contacts, and leaves every contact as it is otherwise. Nonconvex geoms and terrain emit many contacts
        # per pair through their vertex-based narrowphase. A convex pair emits several through multi-contact detection
        # or a box specialization, unless it holds a sphere or an ellipsoid, which leaves it a single point. A disabled
        # prune leaves the pass out too. Outside performance mode the pass is always compiled in, being a no-op wherever
        # it would be left out.
        self._geoms_link_idx = np.array([geom.link.idx for geom in self._solver.geoms], dtype=gs.np_int)
        self._geoms_type = np.array([geom.type for geom in self._solver.geoms])
        self._links_n_geoms = np.bincount(self._geoms_link_idx, minlength=self._solver.n_links_)

        has_prunable_contacts = gs.use_ndarray or has_nonconvex_nonterrain or has_terrain
        if not has_prunable_contacts and len(self._valid_geom_pairs):
            pairs_type = self._geoms_type[self._valid_geom_pairs]
            pairs_link_idx = np.sort(self._geoms_link_idx[self._valid_geom_pairs], axis=1)
            is_point_pair = np.isin(pairs_type, (gs.GEOM_TYPE.SPHERE, gs.GEOM_TYPE.ELLIPSOID)).any(axis=1)
            is_multi_point_pair = ~is_point_pair & (
                self._solver._options.enable_multi_contact | (pairs_type == gs.GEOM_TYPE.BOX).any(axis=1)
            )
            _, _, links_pair_idx, _ = unique_rows(pairs_link_idx)
            links_pair_n_contacts = np.bincount(links_pair_idx, weights=np.where(is_multi_point_pair, 3, 1))
            has_prunable_contacts = bool(links_pair_n_contacts.max() >= 3)
        has_prunable_contacts = has_prunable_contacts and (
            gs.use_ndarray or self._solver._options.contact_pruning_tolerance is not None
        )

        self.collider_config = ColliderConfig(
            n_gpu_cores=get_gpu_core_count(),
            has_terrain=has_terrain,
            # Outside performance mode the box specializations are always compiled in, their pass finding nothing in a
            # scene without box pairs, which every other path leaves to it by geom type.
            has_convex_specialization=has_convex_specialization or gs.use_ndarray,
            has_nonconvex_nonterrain=has_nonconvex_nonterrain,
            has_prunable_contacts=has_prunable_contacts,
            max_contacts_per_convex_pair=max_contacts_per_convex_pair,
            max_contacts_per_terrain_pair=max_contacts_per_terrain_pair,
            max_contacts_per_nonconvex_pair=max_contacts_per_nonconvex_pair,
            ccd_algorithm=ccd_algorithm,
        )

    def _init_collision_fields(self) -> None:
        # Pre-compute fields, as they are needed to initialize the collider state and info.
        verts_neighbors, verts_neighbor_start, verts_n_neighbors = self._compute_verts_connectivity()
        n_verts_neighbors = len(verts_neighbors)

        # The link pairs holding a valid geom pair, oriented with the link carrying the most geoms first, whose geoms
        # the broad phase spreads its work over (see func_broad_phase_geoms).
        valid_link_pairs, *_ = unique_rows(np.sort(self._geoms_link_idx[self._valid_geom_pairs], axis=1))
        is_swapped = self._links_n_geoms[valid_link_pairs[:, 1]] > self._links_n_geoms[valid_link_pairs[:, 0]]
        valid_link_pairs[is_swapped] = valid_link_pairs[is_swapped, ::-1]
        n_valid_link_pairs = len(valid_link_pairs)
        link_pair_idx = np.full((self._solver.n_links_, self._solver.n_links_), fill_value=-1, dtype=gs.np_int)
        link_pair_idx[valid_link_pairs[:, 0], valid_link_pairs[:, 1]] = np.arange(n_valid_link_pairs, dtype=gs.np_int)
        link_pair_idx[valid_link_pairs[:, 1], valid_link_pairs[:, 0]] = np.arange(n_valid_link_pairs, dtype=gs.np_int)

        max_collision_pairs = min(self._solver.max_collision_pairs, self._n_valid_geom_pairs)
        # The worst case fills the pair budget with the pairs of largest cap. The two vertex scans of a nonconvex pair
        # share its cap: the second one only displaces the least-penetrating contact once the pair is full.
        is_terrain_pair = (self._geoms_type[self._valid_geom_pairs] == gs.GEOM_TYPE.TERRAIN).any(axis=1)
        pairs_n_contacts = np.select(
            (self._large_contact_pair_mask, is_terrain_pair),
            (self.collider_config.max_contacts_per_nonconvex_pair, self.collider_config.max_contacts_per_terrain_pair),
            self.collider_config.max_contacts_per_convex_pair,
        )
        max_raw_contacts = int(np.sort(pairs_n_contacts)[::-1][:max_collision_pairs].sum())
        # The broad phase reports each valid geom pair at most once per environment
        max_broad_pairs = min(
            max_collision_pairs * self._solver._options.multiplier_collision_broad_phase, self._n_valid_geom_pairs
        )

        # The constraint solver only sees the contacts surviving link-pair pruning, roughly the support polygon of each
        # link pair, so its budget caps a link pair at _prune_max_contacts_per_link_pair points. A conforming patch is
        # left unpruned and can exceed it, which halts the simulation with a request to increase 'max_contacts'. The
        # floor keeps that risk away from small scenes, where the cap would save no meaningful memory.
        max_contacts = max_raw_contacts
        if (
            self.collider_config.has_prunable_contacts
            and not self._solver._requires_grad
            and self._solver._options.contact_pruning_tolerance is not None
        ):
            geoms_link_idx = np.array([geom.link.idx for geom in self._solver.geoms], dtype=np.int64)
            pairs_link_idx = geoms_link_idx[self._valid_geom_pairs]
            pairs_key = self._solver.n_links * pairs_link_idx.min(axis=1) + pairs_link_idx.max(axis=1)
            _, pairs_group_idx = np.unique(pairs_key, return_inverse=True)
            link_pairs_n_contacts = np.bincount(pairs_group_idx, weights=pairs_n_contacts)
            max_contacts_pruned = np.minimum(link_pairs_n_contacts, self._prune_max_contacts_per_link_pair)
            max_contacts_pruned_total = max(int(max_contacts_pruned.sum()), self._prune_max_contacts_floor)
            max_contacts = min(max_contacts, max_contacts_pruned_total)

        # The option 'max_contacts' replaces the post-pruning budget, capped by the raw-contact budget. It is resolved
        # in place, since the constraint solver reads it.
        options = self._solver._options
        if options.max_contacts is None:
            options.max_contacts = max_contacts
        else:
            options.max_contacts = min(options.max_contacts, max_raw_contacts)

        terrain_hf_shape = (1, 1)
        terrain_aabb_min = terrain_aabb_max = (0.0, 0.0, 0.0)
        for geom in self._solver.geoms:
            if geom.type == gs.GEOM_TYPE.TERRAIN:
                terrain_hf = geom.entity.terrain_hf
                terrain_hf_shape = terrain_hf.shape
                xy_scale = geom.entity.terrain_scale[0]
                terrain_aabb_min = (0.0, 0.0, terrain_hf.min() - 1.0)
                terrain_aabb_max = (terrain_hf_shape[0] * xy_scale, terrain_hf_shape[1] * xy_scale, terrain_hf.max())
                break

        # Initialize [info], which stores every data that must be considered mutable from Quadrants's perspective,
        # i.e. unknown at compile time, but IMMUTABLE from Genesis scene's perspective after build.
        self.collider_info = ColliderInfo(
            sizes=dict(
                geoms=self._solver.n_geoms,
                links=self._solver.n_links,
                verts=self._solver.n_verts,
                verts_neighbors=n_verts_neighbors,
                valid_link_pairs=n_valid_link_pairs,
                terrain_rows=terrain_hf_shape[0],
                terrain_cols=terrain_hf_shape[1],
            ),
            values=dict(
                max_raw_contacts=max_raw_contacts,
                max_broad_pairs=max_broad_pairs,
                max_contacts=options.max_contacts,
                n_valid_link_pairs=n_valid_link_pairs,
                terrain_aabb_min=terrain_aabb_min,
                terrain_aabb_max=terrain_aabb_max,
                MC_PERTURBATION=self._mc_perturbation,
                MC_TOLERANCE=self._mc_tolerance,
                DIFF_POS_TOLERANCE=self._diff_pos_tolerance,
                DIFF_NORMAL_TOLERANCE=self._diff_normal_tolerance,
                # FIXME: Adjust these values based on the case study.
                DIFF_CONTACT_EPS_BOUNDARY=1e-2,
                DIFF_CONTACT_EPS_DISTANCE=1e-2,
                DIFF_CONTACT_EPS_AFFINE=1e-2,
                contact_pruning_tolerance=self._solver._options.contact_pruning_tolerance or 0.0,
                PRUNE_DEEP_PENETRATION_RATIO=self._prune_deep_penetration_ratio,
            ),
        )
        self._init_geom_pair_idx(self._geom_pair_idx)
        self.collider_info.link_pair_idx.from_numpy(link_pair_idx)

        # The box of every link in its own frame, bounding the boxes of its geoms, whose pose in the link is fixed
        if self._solver.n_geoms > 0:
            geoms_corners = gu.transform_by_trans_quat(
                qd_to_numpy(self._solver.rigid_info.geoms_AABB0)[: self._solver.n_geoms],
                np.array([geom.init_pos for geom in self._solver.geoms])[:, None],
                np.array([geom.init_quat for geom in self._solver.geoms])[:, None].repeat(8, axis=1),
            )
            links_aabb0_min = np.full((self._solver.n_links_, 3), np.inf)
            links_aabb0_max = np.full((self._solver.n_links_, 3), -np.inf)
            np.minimum.at(links_aabb0_min, self._geoms_link_idx, geoms_corners.min(axis=1))
            np.maximum.at(links_aabb0_max, self._geoms_link_idx, geoms_corners.max(axis=1))
            self.collider_info.links_aabb0_min.from_numpy(links_aabb0_min.astype(gs.np_float))
            self.collider_info.links_aabb0_max.from_numpy(links_aabb0_max.astype(gs.np_float))
        if n_valid_link_pairs > 0:
            self.collider_info.valid_link_pairs_idx.from_numpy(valid_link_pairs)
        self._init_verts_connectivity(verts_neighbors, verts_neighbor_start, verts_n_neighbors)
        self._init_verts_spatial_grid()
        self._init_terrain_state()

        # The cooperative kernel, a warp or a block of warps per env (see func_clamp_prune_contacts_coop), beats the
        # kernel of one thread per env only while the GPU keeps spare occupancy: past half the cores in envs, the launch
        # oversubscribes the SMs and the other one wins. It runs whether the contacts are pruned or not, for the sort of
        # the contacts of each env it ends with.
        self._is_coop_prune = gs.backend != gs.cpu and self._solver.n_envs_ <= 0.5 * self.collider_config.n_gpu_cores

        # Initialize [state], which stores every data that are may be updated at every single simulation step
        config = self._solver.rigid_config
        self.collider_state = ColliderState(
            sizes=dict(
                envs=self._solver.n_envs_,
                links=self._solver.n_links_,
                valid_link_pairs=n_valid_link_pairs,
                valid_geom_pairs=self._n_valid_geom_pairs,
                broad_pairs=max_broad_pairs,
                raw_contacts=max_raw_contacts,
                contacts_per_nonconvex_pair=self.collider_config.max_contacts_per_nonconvex_pair,
                contact_slots=1 if self._solver._options.enable_contact_patch else 5,
                terrain_threads=self._n_terrain_threads,
            ),
            env_first={
                (ColliderState.contact_sort_key, ColliderState.diff_contact_input): True,
                "warm_start": True,
                "pruning": True,
                "coop_sort": True,
            },
            unused=dict(
                box_box=not config.box_box_detection,
                diff_contacts=not config.requires_grad,
                queued_passes=not (self._is_split_narrowphase or self.collider_config.has_terrain),
                split_narrowphase=not self._is_split_narrowphase,
                perturbed=not (self._is_split_narrowphase and not self._solver._options.enable_contact_patch),
                pruning=not self.collider_config.has_prunable_contacts,
                torsional_friction=not config.enable_torsional_friction,
                # The cooperative kernel alone runs the cooperative sort (see func_clamp_prune_contacts_coop)
                coop_sort=not self._is_coop_prune,
            ),
            requires_grad=config.requires_grad,
        )

    def _compute_geom_pair_idx(self):
        """
        Compute flat indices of all valid geom pairs, plus algorithm flags.

        For each pair of geoms, determine if they can collide based on their properties and the solver configuration.
        Pairs that are already colliding at the initial configuration (qpos0) are filtered out with a warning.

        Returns n_valid_geom_pairs, geom_pair_idx, the valid pairs, the flags has_terrain,
        has_convex_specialization and has_nonconvex_nonterrain, and the mask of the pairs emitting many contacts.
        """
        # Links whose contact is handled by an external solver (e.g. IPC) are excluded from GJK collision.
        # Only applies when the IPC coupler is active. Mirrors the link filtering logic in
        # IPCCoupler._add_rigid_geoms_to_ipc: for two_way_soft_constraint with a link filter,
        # only the filtered links are in IPC; for all other coupling modes, all links are in IPC.
        from genesis.engine.couplers import IPCCoupler

        n_geoms = self._solver.n_geoms
        geoms = self._solver.geoms

        if n_geoms == 0:
            empty_pairs = np.empty((0, 2), dtype=gs.np_int)
            empty_mask = np.zeros((0,), dtype=bool)
            return 0, np.full((0, 0), -1, dtype=gs.np_int), empty_pairs, False, False, False, empty_mask

        # Links delegated to IPC coupler (skip pair only when BOTH are IPC-handled)
        ipc_delegated_link_idxs = set()
        ipc_only_link_idxs = set()
        if isinstance(self._solver.sim.coupler, IPCCoupler):
            for entity in self._solver._entities:
                if not entity.material.needs_coup:
                    continue
                mode = entity.material.coup_type
                if mode is None:
                    continue
                if mode == "ipc_only":
                    ipc_only_link_idxs.update(l.idx for l in entity.links)
                link_filter_names = entity.material.coup_links
                if mode == "two_way_soft_constraint" and link_filter_names is not None:
                    for name in link_filter_names:
                        ipc_delegated_link_idxs.add(entity.get_link(name=name).idx)
                else:
                    ipc_delegated_link_idxs.update(l.idx for l in entity.links)

        # Pre-compute per-geom properties into numpy arrays for vectorized filtering
        geom_link_idx = np.array([g.link.idx for g in geoms], dtype=np.int32)
        geom_root_idx = np.array([g.link.root_idx for g in geoms], dtype=np.int32)
        geom_is_fixed = np.array([g.link.is_fixed for g in geoms], dtype=bool)
        geom_entity_id = np.array([id(g.entity) for g in geoms], dtype=np.int64)
        geom_contype = np.array([g.contype for g in geoms], dtype=np.int64)
        geom_conaffinity = np.array([g.conaffinity for g in geoms], dtype=np.int64)
        geom_local_mask = np.array([g.entity.is_local_collision_mask for g in geoms], dtype=bool)
        geom_is_ipc_only = np.array([g.link.idx in ipc_only_link_idxs for g in geoms], dtype=bool)
        geom_is_ipc_deleg = np.array([g.link.idx in ipc_delegated_link_idxs for g in geoms], dtype=bool)
        geom_type = np.array([g.type for g in geoms], dtype=np.int32)
        geom_is_convex = np.array([g.is_convex for g in geoms], dtype=bool)

        # Build weld pairs set for O(1) lookup (use sorted tuple keys)
        weld_pairs = set()
        for eq in self._solver.equalities:
            if eq.type == gs.EQUALITY_TYPE.WELD:
                a, b = eq.eq_obj1id, eq.eq_obj2id
                weld_pairs.add((min(a, b), max(a, b)))

        # --- Vectorized filtering: build upper-triangular valid-pair mask ---
        row, col = np.triu_indices(n_geoms, k=1)

        link_a = geom_link_idx[row]
        link_b = geom_link_idx[col]

        # geoms in the same link
        valid = link_a != link_b

        # Skip all pairs involving ipc_only links
        valid &= ~geom_is_ipc_only[row]
        valid &= ~geom_is_ipc_only[col]

        # Skip pairs where both links are delegated to IPC
        valid &= ~(geom_is_ipc_deleg[row] & geom_is_ipc_deleg[col])

        # pair of fixed links wrt the world
        valid &= ~(geom_is_fixed[row] & geom_is_fixed[col])

        # contype and conaffinity
        same_entity = geom_entity_id[row] == geom_entity_id[col]
        has_local_mask = geom_local_mask[row] | geom_local_mask[col]
        con_match = (geom_contype[row] & geom_conaffinity[col]) | (geom_contype[col] & geom_conaffinity[row])
        con_skip = (same_entity | ~has_local_mask) & (con_match == 0)
        valid &= ~con_skip

        # self collision (same root), disabled
        same_root = geom_root_idx[row] == geom_root_idx[col]
        if not self._solver._enable_self_collision:
            valid &= ~same_root

        # Weld constraint filtering
        if weld_pairs:
            link_min = np.minimum(link_a, link_b)
            link_max = np.maximum(link_a, link_b)
            is_weld = np.array([(link_min[i], link_max[i]) in weld_pairs for i in range(len(row))], dtype=bool)
            valid &= ~is_weld

        # Link pairs that the description of their entity excludes from collision. Each variant of a heterogeneous
        # entity states its own, which apply to the geoms it gives those links (see 'RigidVariantLinkDescription').
        excluded_geom_pairs = []
        for entity in self._solver.entities:
            variants_links_desc = [entity.desc.links, *[variant.links for variant in entity.desc.variants[1:]]]
            for i_variant, links_desc in enumerate(variants_links_desc):
                for link, l_desc in zip(entity.links, links_desc):
                    for name in l_desc.contact_exclusions:
                        links_geoms_range = [
                            (link_.geom_start, link_.geom_end)
                            if link_._variant_geom_ranges is None
                            else link_._variant_geom_ranges[i_variant]
                            for link_ in (link, entity.get_link(name))
                        ]
                        for i_ga, i_gb in product(*[range(*geoms_range) for geoms_range in links_geoms_range]):
                            excluded_geom_pairs.append(min(i_ga, i_gb) * n_geoms + max(i_ga, i_gb))
        if excluded_geom_pairs:
            valid &= ~np.isin(row * n_geoms + col, excluded_geom_pairs)

        # Heterogeneous variants that no environment carries together never collide, and keeping their pairs would
        # grow the pair count quadratically with the pool size. An entity dispatches the same variant to all of its
        # links in a given environment, so a pair is kept only if some environment carries the variant of both geoms.
        # Each variant of every heterogeneous entity gets its own key, and the key 0 stands for every homogeneous geom.
        geoms_variant_key = np.zeros((n_geoms,), dtype=gs.np_int)
        entities_envs_variant_key = [np.zeros((self._solver.n_envs_,), dtype=gs.np_int)]
        n_variant_keys = 1
        for entity in self._solver.entities:
            if not entity.desc.variants:
                continue
            for link in entity.links:
                for i_variant, (geom_start, geom_end) in enumerate(link._variant_geom_ranges):
                    geoms_variant_key[geom_start:geom_end] = n_variant_keys + i_variant
            n_variants = len(entity.desc.variants)
            entities_envs_variant_key.append(
                n_variant_keys + _balanced_variant_mapping(n_variants, self._solver.n_envs_)
            )
            n_variant_keys += n_variants
        envs_variant_key = np.stack(entities_envs_variant_key)
        variant_keys_is_co_carried = np.zeros((n_variant_keys, n_variant_keys), dtype=bool)
        variant_keys_is_co_carried[envs_variant_key[:, None], envs_variant_key[None, :]] = True
        valid &= variant_keys_is_co_carried[geoms_variant_key[row], geoms_variant_key[col]]

        # --- Self-collision: adjacent and neutral overlap checks (Python loop, only same-root pairs) ---
        # These checks only apply when self_collision is enabled and the pair passed all vectorized filters
        self_colliding_pairs: list[tuple[int, int]] = []

        needs_self_check = self._solver._enable_self_collision and np.any(valid & same_root)
        needs_neutral_check = needs_self_check and not self._solver._enable_neutral_collision

        # Per-geom world mesh data for neutral self-collision checks, with angle-weighted normal-inflated meshes,
        # triangle BVHs, and connected-shell representative vertices computed lazily for AABB-overlapping pairs.
        geoms_world_verts: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
        geoms_inflated_meshes: dict[int, tuple[np.ndarray, np.ndarray, mu.TrisBVH]] = {}
        geoms_shells_verts: dict[int, np.ndarray] = {}
        if needs_neutral_check:
            self_root_indices = np.where(valid & same_root)[0]
            self_root_geom_idxs = np.unique(np.concatenate([row[self_root_indices], col[self_root_indices]]))
            # The pose of a heterogeneous geom is only meaningful in the environments carrying its variant. The pair
            # filter above leaves only variants that some environment carries, and every same-root pair left belongs to
            # a single variant of one entity, so the first environment carrying a geom carries its partner as well.
            _, _, geoms_pos, geoms_quat, _, _ = compute_forward_kinematics(
                self._solver.entities, n_envs=self._solver.n_envs_
            )
            for i_g in self_root_geom_idxs:
                geom = geoms[i_g]
                if len(geom.init_faces) == 0:
                    continue
                i_b = geom.active_envs_idx[0] if geom.active_envs_idx is not None else 0
                verts = np.ascontiguousarray(
                    gu.transform_by_trans_quat(geom.init_verts, geoms_pos[i_b, i_g], geoms_quat[i_b, i_g]),
                    dtype=np.float64,
                )
                verts_min, verts_max = verts.min(axis=0), verts.max(axis=0)
                inflation = min(1e-4, 1e-3 * (verts_max - verts_min).max())
                geoms_world_verts[i_g] = (verts, verts_min - inflation, verts_max + inflation, inflation)

        if needs_self_check:
            self_root_indices = np.where(valid & same_root)[0]
            for idx in self_root_indices:
                i_ga, i_gb = row[idx], col[idx]
                link_ga = geoms[i_ga].link
                link_gb = geoms[i_gb].link

                # adjacent links
                # FIXME: Links should be considered adjacent if connected by only fixed joints.
                if not self._solver._enable_adjacent_collision:
                    is_adjacent = False
                    link_a_, link_b_ = (link_ga, link_gb) if link_ga.idx < link_gb.idx else (link_gb, link_ga)
                    while link_b_.parent_idx != -1:
                        if link_b_.parent_idx == link_a_.idx:
                            is_adjacent = True
                            break
                        if not all(joint.type is gs.JOINT_TYPE.FIXED for joint in link_b_.joints):
                            break
                        link_b_ = self._solver.links[link_b_.parent_idx]
                    if is_adjacent:
                        valid[idx] = False
                        continue

                # active in neutral configuration (qpos0)
                if needs_neutral_check:
                    if i_ga not in geoms_world_verts or i_gb not in geoms_world_verts:
                        continue
                    _, aabb_min_a, aabb_max_a, _ = geoms_world_verts[i_ga]
                    _, aabb_min_b, aabb_max_b, _ = geoms_world_verts[i_gb]
                    if (aabb_max_a < aabb_min_b).any() or (aabb_max_b < aabb_min_a).any():
                        continue
                    # Inflate vertices slightly outward along angle-weighted outward normals to catch grazing or
                    # near-touching neutral pairs while handling cavities and multi-volume shells cleanly.
                    for i_g in (i_ga, i_gb):
                        if i_g not in geoms_inflated_meshes:
                            verts, _, _, inflation = geoms_world_verts[i_g]
                            faces = np.ascontiguousarray(geoms[i_g].init_faces, dtype=np.int64)
                            normals = igl.per_vertex_normals(verts, faces, igl.PER_VERTEX_NORMALS_WEIGHTING_TYPE_ANGLE)
                            verts_inflated = verts + inflation * normals
                            geoms_inflated_meshes[i_g] = (
                                verts_inflated,
                                faces,
                                mu.build_tris_bvh(verts_inflated[faces]),
                            )
                    _, _, bvh_a = geoms_inflated_meshes[i_ga]
                    _, _, bvh_b = geoms_inflated_meshes[i_gb]
                    aabb_min_a, aabb_max_a = bvh_a.nodes_lower[-1], bvh_a.nodes_upper[-1]
                    aabb_min_b, aabb_max_b = bvh_b.nodes_lower[-1], bvh_b.nodes_upper[-1]
                    if (aabb_max_a < aabb_min_b).any() or (aabb_max_b < aabb_min_a).any():
                        continue
                    # Dual-BVH triangle-triangle intersection, followed by an exact winding-number check on one vertex
                    # per connected shell in each direction for disjoint containment. Assumes closed, watertight,
                    # manifold meshes (including multi-volume and hollow ones with inward-oriented cavities).
                    is_overlapping = mu.check_bvh_intersection(bvh_a, bvh_b)
                    if not is_overlapping:
                        for i_g_src, i_g_dst in ((i_ga, i_gb), (i_gb, i_ga)):
                            if geoms[i_g_dst].type in (gs.GEOM_TYPE.PLANE, gs.GEOM_TYPE.TERRAIN):
                                continue
                            verts_src, faces_src, bvh_src = geoms_inflated_meshes[i_g_src]
                            verts_dst, faces_dst, bvh_dst = geoms_inflated_meshes[i_g_dst]
                            aabb_min_dst, aabb_max_dst = bvh_dst.nodes_lower[-1], bvh_dst.nodes_upper[-1]
                            if i_g_src not in geoms_shells_verts:
                                n_shells, faces_shell_idx = igl.facet_components(faces_src)
                                if n_shells == 1:
                                    i_v = faces_src[0, 0]
                                    geoms_shells_verts[i_g_src] = verts_src[i_v : i_v + 1]
                                else:
                                    _, shells_face_idx = np.unique(faces_shell_idx, return_index=True)
                                    geoms_shells_verts[i_g_src] = verts_src[faces_src[shells_face_idx, 0]]
                            shells_verts = geoms_shells_verts[i_g_src]
                            if len(shells_verts) == 1:
                                aabb_min_src, aabb_max_src = bvh_src.nodes_lower[-1], bvh_src.nodes_upper[-1]
                                if not ((aabb_min_src >= aabb_min_dst).all() and (aabb_max_src <= aabb_max_dst).all()):
                                    continue
                            else:
                                inside_mask = (shells_verts >= aabb_min_dst) & (shells_verts <= aabb_max_dst)
                                shells_verts = shells_verts[inside_mask.all(axis=1)]
                                if len(shells_verts) == 0:
                                    continue
                            if (np.abs(igl.winding_number(verts_dst, faces_dst, shells_verts)) > 0.5).any():
                                is_overlapping = True
                                break
                    if is_overlapping:
                        self_colliding_pairs.append((i_ga, i_gb))
                        valid[idx] = False
                        continue

        # Emit warning for self-collision pairs
        if self_colliding_pairs:
            pairs = ", ".join((f"({i_ga}, {i_gb})") for i_ga, i_gb in self_colliding_pairs)
            gs.logger.warning(
                f"Filtered out geometry pairs causing self-collision for the neutral configuration (qpos0): {pairs}. "
                "Consider tuning Morph option 'decompose_robot_error_threshold' or specify dedicated collision meshes. "
                "This behavior can be disabled by setting Morph option 'enable_neutral_collision=True'."
            )

        # --- Build geom_pair_idx, valid pairs list, and count ---
        valid_indices = np.where(valid)[0]
        n_valid_geom_pairs = len(valid_indices)
        # Symmetric, so a pair finds its index in whichever order it comes (see func_broad_phase_geoms)
        geom_pair_idx = np.full((n_geoms, n_geoms), fill_value=-1, dtype=gs.np_int)
        geom_pair_idx[row[valid_indices], col[valid_indices]] = np.arange(n_valid_geom_pairs, dtype=gs.np_int)
        geom_pair_idx[col[valid_indices], row[valid_indices]] = np.arange(n_valid_geom_pairs, dtype=gs.np_int)
        geom_pair_idx.flags.writeable = False

        valid_geom_pairs = np.stack([row[valid_indices], col[valid_indices]], axis=1).astype(gs.np_int)

        # --- Compute algorithm flags from valid pairs ---
        valid_type_a = geom_type[row[valid_indices]]
        valid_type_b = geom_type[col[valid_indices]]
        valid_convex_a = geom_is_convex[row[valid_indices]]
        valid_convex_b = geom_is_convex[col[valid_indices]]

        has_any_vs_terrain = bool(
            np.any((valid_type_a == gs.GEOM_TYPE.TERRAIN) | (valid_type_b == gs.GEOM_TYPE.TERRAIN))
        )
        both_convex = valid_convex_a & valid_convex_b
        if self._solver._requires_grad and np.any(both_convex):
            is_box_a = valid_type_a == gs.GEOM_TYPE.BOX
            is_box_b = valid_type_b == gs.GEOM_TYPE.BOX
            is_plane_a = valid_type_a == gs.GEOM_TYPE.PLANE
            is_plane_b = valid_type_b == gs.GEOM_TYPE.PLANE
            specialized = (is_plane_a & is_box_b) | (is_box_a & is_plane_b)
            if self._solver._options.box_box_detection:
                specialized = specialized | (is_box_a & is_box_b)

            # Differentiable contact detection (diff_gjk) reconstructs each contact from a triangular face of the
            # Minkowski difference. A sphere or ellipsoid has no flat facet, so a pair of them yields an everywhere
            # smoothly curved Minkowski boundary on which EPA never converges, and no contact is ever generated: the
            # geoms silently tunnel. Faceted partners (box, mesh) and the analytical plane branch are unaffected, and
            # an analytic detection is rebuilt by rerunning it (see kernel_narrowphase_diff_convex_vs_convex).
            is_smooth_a = (valid_type_a == gs.GEOM_TYPE.SPHERE) | (valid_type_a == gs.GEOM_TYPE.ELLIPSOID)
            is_smooth_b = (valid_type_b == gs.GEOM_TYPE.SPHERE) | (valid_type_b == gs.GEOM_TYPE.ELLIPSOID)
            is_sphere_sphere = (valid_type_a == gs.GEOM_TYPE.SPHERE) & (valid_type_b == gs.GEOM_TYPE.SPHERE)
            if np.any(both_convex & ~specialized & is_smooth_a & is_smooth_b & ~is_sphere_sphere):
                gs.raise_exception(
                    "Differentiable contact detection is not supported for sphere-ellipsoid or "
                    "ellipsoid-ellipsoid collision pairs (requires_grad=True). Approximate them with a faceted "
                    "geometry (e.g. a convex mesh) or disable requires_grad."
                )

        if self._solver._options.box_box_detection:
            spec_types = [gs.GEOM_TYPE.TERRAIN, gs.GEOM_TYPE.BOX]
            has_convex_specialization = bool(
                np.any(np.isin(valid_type_a, spec_types) | np.isin(valid_type_b, spec_types))
            )
        else:
            has_convex_specialization = bool(
                np.any(
                    ((valid_type_a == gs.GEOM_TYPE.BOX) & (valid_type_b == gs.GEOM_TYPE.PLANE))
                    | ((valid_type_a == gs.GEOM_TYPE.PLANE) & (valid_type_b == gs.GEOM_TYPE.BOX))
                )
            )

        # Pairs routed to the vertex-vs-SDF nonconvex narrowphase (at least one nonconvex geom, neither terrain).
        nonconvex_pair_mask = (
            ~(valid_convex_a & valid_convex_b)
            & (valid_type_a != gs.GEOM_TYPE.TERRAIN)
            & (valid_type_b != gs.GEOM_TYPE.TERRAIN)
        )
        has_nonconvex_vs_nonterrain = bool(np.any(nonconvex_pair_mask))
        # Pairs that emit many contacts per pair, used to size the contact buffer. Box-box pairs (when the specialized
        # detector is enabled) emit up to '_max_box_pair_contacts' contacts, so they join the nonconvex pairs in the
        # large-cap bucket rather than being sized as generic convex pairs.
        large_contact_mask = nonconvex_pair_mask
        if self._solver._options.box_box_detection:
            large_contact_mask = large_contact_mask | (
                (valid_type_a == gs.GEOM_TYPE.BOX) & (valid_type_b == gs.GEOM_TYPE.BOX)
            )

        return (
            n_valid_geom_pairs,
            geom_pair_idx,
            valid_geom_pairs,
            has_any_vs_terrain,
            has_convex_specialization,
            has_nonconvex_vs_nonterrain,
            large_contact_mask,
        )

    def _compute_verts_connectivity(self):
        """
        Compute the vertex connectivity.
        """
        verts_neighbors = []
        verts_neighbor_start = []
        verts_n_neighbors = []
        offset = 0
        for geom in self._solver.geoms:
            verts_neighbors.append(geom.vert_neighbors + geom.vert_start)
            verts_neighbor_start.append(geom.vert_neighbor_start + offset)
            verts_n_neighbors.append(geom.vert_n_neighbors)
            offset = offset + len(geom.vert_neighbors)

        if self._solver.n_verts > 0:
            verts_neighbors = np.concatenate(verts_neighbors, dtype=gs.np_int)
            verts_neighbor_start = np.concatenate(verts_neighbor_start, dtype=gs.np_int)
            verts_n_neighbors = np.concatenate(verts_n_neighbors, dtype=gs.np_int)

        return verts_neighbors, verts_neighbor_start, verts_n_neighbors

    def _init_verts_spatial_grid(self):
        """
        Sort each geom's collision verts into a fixed 8x8x8 grid over its local AABB, as a permutation of vert
        indices ordered by grid cell (z fastest) plus per-cell vert ranges.

        The nonconvex narrowphase visits only the cells overlapping the other geom's pulled-back AABB, skipping far
        verts wholesale. Binning uses the same single-precision cell mapping as the kernel side; that mapping is
        monotone, so a vert inside a (padded) query box always lands inside the visited cell range.
        """
        if self._solver.n_verts == 0:
            return
        n_geoms = len(self._solver.geoms)
        verts_idx = []
        verts_pos = []
        cells_vert_start = []
        geoms_origin = np.zeros((n_geoms, 3), dtype=gs.np_float)
        geoms_inv_cell_size = np.zeros((n_geoms, 3), dtype=gs.np_float)
        offset_vert = 0
        for i_g, geom in enumerate(self._solver.geoms):
            verts = geom.init_verts.astype(gs.np_float)
            if len(verts) == 0:
                verts_idx.append(np.zeros(0, dtype=gs.np_int))
                verts_pos.append(np.zeros((0, 3), dtype=gs.np_float))
                cells_vert_start.append(np.full(8**3 + 1, offset_vert, dtype=gs.np_int))
                continue
            origin = verts.min(axis=0)
            extent = verts.max(axis=0) - origin
            inv_cell_size = np.where(extent > 0.0, 8 / np.maximum(extent, gs.EPS), 0.0).astype(gs.np_float)
            verts_cell = np.clip(np.floor((verts - origin) * inv_cell_size), 0, 7).astype(gs.np_int)
            verts_cell_flat = (verts_cell[:, 0] * 8 + verts_cell[:, 1]) * 8 + verts_cell[:, 2]
            order = np.argsort(verts_cell_flat, kind="stable")
            verts_idx.append(order + geom.vert_start)
            # The positions themselves are duplicated in spatial order: the scan streams them sequentially, where
            # gathering through the permutation would defeat the prefetcher on the hot path.
            verts_pos.append(verts[order])
            counts = np.bincount(verts_cell_flat, minlength=8**3)
            cells_vert_start.append(np.concatenate(([0], counts.cumsum())) + offset_vert)
            geoms_origin[i_g] = origin
            geoms_inv_cell_size[i_g] = inv_cell_size
            offset_vert = offset_vert + len(verts)

        verts_spatial_grid = self.collider_info.verts_spatial_grid
        verts_spatial_grid.verts_idx.from_numpy(np.concatenate(verts_idx, dtype=gs.np_int))
        verts_spatial_grid.verts_pos.from_numpy(np.concatenate(verts_pos, dtype=gs.np_float))
        verts_spatial_grid.cells_vert_start.from_numpy(np.concatenate(cells_vert_start, dtype=gs.np_int))
        verts_spatial_grid.geoms_origin.from_numpy(geoms_origin)
        verts_spatial_grid.geoms_inv_cell_size.from_numpy(geoms_inv_cell_size)

    def _init_geom_pair_idx(self, geom_pair_idx):
        if self._n_valid_geom_pairs == 0:
            self.collider_info.geom_pair_idx.fill(-1)
            return
        self.collider_info.geom_pair_idx.from_numpy(geom_pair_idx)

    def _init_verts_connectivity(self, verts_neighbors, verts_neighbor_start, verts_n_neighbors):
        if self._solver.n_verts > 0:
            self.collider_info.verts_neighbors_idx.from_numpy(verts_neighbors)
            self.collider_info.verts_neighbor_start.from_numpy(verts_neighbor_start)
            self.collider_info.verts_n_neighbors.from_numpy(verts_n_neighbors)

    def _init_terrain_state(self):
        if self.collider_config.has_terrain:
            solver = self._solver
            links_idx = solver.dyn_info.geoms.link_idx.to_numpy()[
                solver.dyn_info.geoms.type.to_numpy() == gs.GEOM_TYPE.TERRAIN
            ]
            entity_idx = solver.dyn_info.links.entity_idx.to_numpy()[links_idx[0]]
            if isinstance(entity_idx, np.ndarray):
                entity_idx = entity_idx[0]
            entity = solver._entities[entity_idx]

            terrain_shape = np.array(entity.terrain_hf.shape, dtype=gs.np_int)

            self.collider_info.terrain_hf.from_numpy(entity.terrain_hf)
            self.collider_info.terrain_shape.from_numpy(terrain_shape)
            self.collider_info.terrain_scale.from_numpy(entity.terrain_scale)

    def reset(self, envs_idx=None) -> None:
        """Drop the warm start of the detection in the environments of a mask or of indices, all of them for None.

        The warm start is dropped where it is stale before the next detection reads it (see
        'ChangeLog.register_cleaner').
        """
        is_bool_mask = isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool
        # A sparse boolean mask over the env-first contact cache skips the unmasked environments in the kernel instead
        # of scanning every environment of the cache through masked_fill_.
        if gs.use_zerocopy and not is_bool_mask:
            envs_mask = indices_to_mask(envs_idx)
            is_first_time = qd_to_torch(self.collider_state.is_first_time, copy=False)
            assign_indexed_tensor(is_first_time, envs_mask, True)

            pairs_mask = (slice(None), *envs_mask)
            normal = qd_to_torch(self.collider_state.contact_cache.normal, copy=False)
            depth_bound = qd_to_torch(self.collider_state.contact_cache.depth_bound, copy=False)
            assign_indexed_tensor(normal, pairs_mask, 0.0)
            assign_indexed_tensor(depth_bound, pairs_mask, 0.0)

            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return

        if is_bool_mask:
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            kernel_masked_collider_reset(
                envs_idx,
                self.collider_state.is_first_time,
                self.collider_state.contact_cache.normal,
                self.collider_state.contact_cache.depth_bound,
                self._solver.rigid_config,
            )
            return
        envs_idx = self._solver.sim.sanitize_envs_idx(envs_idx)
        kernel_collider_reset(envs_idx, self.collider_state, self._solver.rigid_config)

    # What it writes is no result, until the next detection or step computes it anew
    @scoped_kind(DataKind.SCRATCH)
    def clear(self, envs_idx=None, *, reset_warm_start: bool = True):
        """Remove the contacts of the environments 'envs_idx' (None for all of them), with their forces.

        A hibernated entity keeps the contacts it rests on, with the forces of the last solve it took part in, for as
        long as it sleeps. The contact force of every link is then the sum of the forces of the contacts it keeps.

        `reset_warm_start` also resets the warm start of the detection, its contact cache and its first-step flag. A
        reset of the scene to its initial state asks for it, while the restore of a saved state ('set_state') keeps
        the warm start the state holds, so that the restored environments step on exactly as they did when saved.
        """
        # A kernel wipes the live contacts alone, while views over the contact buffers would wipe every slot of them
        if not isinstance(envs_idx, torch.Tensor):
            envs_idx = self._solver.sim.sanitize_envs_idx(envs_idx)
        if isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool:
            fn = kernel_masked_collider_clear
        else:
            fn = kernel_collider_clear
        fn(
            envs_idx,
            self._solver.dyn_state,
            self.collider_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self._solver.rigid_config,
            reset_warm_start,
        )

    def detection(self) -> None:
        # The step launches the same graph (see RigidSolver.substep).
        kernel_detection(
            self._solver.dyn_state,
            self.collider_state,
            self.mpr.mpr_state,
            self.gjk.gjk_state,
            self.gjk.gjk_state.diff_contact_input,
            self.mpr.contact_0_mpr_state,
            self.gjk.contact_0_gjk_state,
            self.mpr.multicontact_mpr_state,
            self.gjk.multicontact_gjk_state,
            self._solver.constraint_solver.constraint_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self.collider_info,
            self.mpr.mpr_info,
            self.gjk.gjk_info,
            self.support_field.support_field_info,
            self.sdf.sdf_info,
            self._solver.rigid_config,
            self.collider_config,
            self.gjk.gjk_config,
            self._n_valid_geom_pairs > 0,
            self._is_split_narrowphase,
            self._is_coop_prune,
            self._solver._errno,
        )

    def get_contacts(
        self,
        as_tensor: bool = True,
        to_torch: bool = True,
        keep_batch_dim: bool = False,
        is_padded: bool = False,
        envs_idx=None,
        *,
        copy: bool | None = True,
    ):
        """Return the contacts the latest step or detection found, None while they are stale in an environment read.

        The environments 'envs_idx' alone are read, all of them for None, in the order given along the batch dimension.
        The contacts of the other environments may be stale. The forces alone are None after a change of the velocities
        or a detection, until the next step.
        """
        raw_envs_idx = envs_idx
        if envs_idx is not None:
            envs_idx = self._solver.sim.sanitize_envs_idx(envs_idx)
        # The forces follow the velocities as well (see 'invalidated_by' in collider/data.py)
        layout = (as_tensor, to_torch, keep_batch_dim, is_padded)
        # Writing fresh sentinel-initialized padded buffers and gathering only the live contacts moves half the memory
        # traffic of cloning cached full-capacity tensors, so skip caching and re-cloning when copy=True for full
        # reads. Partial reads already copy when selecting envs_idx and benefit from caching across queries.
        bypass_cache = bool(copy) and is_padded and gs.use_zerocopy and envs_idx is None
        contacts_results = []
        points_cache_results = None
        for keys, arrays, cache in self._contacts_caches:
            results = cache.get(envs_idx)
            if results is None:
                contacts_results.append(None)
            elif bypass_cache:
                contacts_results.append(self._get_contacts_fields(arrays, keys, *layout))
            else:
                if keys is _CONTACT_POINT_KEYS:
                    points_cache_results = results
                if layout not in results:
                    results[layout] = self._get_contacts_fields(arrays, keys, *layout)
                contacts_results.append(results[layout])
        contact_points, contact_forces = contacts_results
        if contact_points is None:
            return None
        if contact_forces is None:
            if self._solver.rigid_config.enable_torsional_friction:
                contact_forces = {"force": None, "torque": None}
            else:
                contact_forces = {"force": None}
        contact_data = contact_points | contact_forces
        copy_value = torch.clone if to_torch else np.copy
        if envs_idx is not None:
            # Dense selection copies, whereas ragged selection indexes cached per-env entries that still need cloning
            # or read-only protection. Trimmed dense reads also trim the contact axis to the queried environments so
            # unselected or stale environments never inflate the returned shape.
            envs_idx_host = None if to_torch and as_tensor else tensor_to_array(envs_idx)
            n_contacts_sel_max = None
            if as_tensor and not is_padded:
                if len(envs_idx) == 0:
                    n_contacts_sel_max = 0
                elif not (isinstance(raw_envs_idx, torch.Tensor) and raw_envs_idx.device.type != "cpu"):
                    # Reuse cached host-side counts so repeated trimmed partial reads avoid a device->host sync.
                    if "n_contacts_host" not in points_cache_results:
                        with no_read_guard():
                            points_cache_results["n_contacts_host"] = qd_to_numpy(self.collider_state.n_contacts)
                    if isinstance(raw_envs_idx, torch.Tensor):
                        idx_host = raw_envs_idx.numpy()
                    elif isinstance(raw_envs_idx, tuple):
                        idx_host = list(raw_envs_idx)
                    else:
                        idx_host = raw_envs_idx
                    n_contacts_sel_max = int(np.max(points_cache_results["n_contacts_host"][idx_host]))
                else:
                    with no_read_guard():
                        n_contacts_all = qd_to_torch(self.collider_state.n_contacts, copy=None)
                    n_contacts_sel_max = int(n_contacts_all[envs_idx].max().item())
            for key, value in contact_data.items():
                if isinstance(value, (tuple, list)):
                    if copy:
                        selected = [copy_value(value[i_b]) for i_b in envs_idx_host]
                    else:
                        selected = [value[i_b] for i_b in envs_idx_host]
                        if not to_torch:
                            for array in selected:
                                array.flags.writeable = False
                    contact_data[key] = type(value)(selected)
                elif value is not None:
                    idx = envs_idx if to_torch else envs_idx_host
                    contact_data[key] = (
                        value[idx, :n_contacts_sel_max] if n_contacts_sel_max is not None else value[idx]
                    )
        elif bypass_cache:
            contact_data["n_contacts"] = copy_value(contact_data["n_contacts"])
        elif copy:
            # The ragged layout holds one entry per environment, in a tuple or in a list as the split returns it
            for key, value in contact_data.items():
                if isinstance(value, (tuple, list)):
                    contact_data[key] = type(value)(map(copy_value, value))
                elif value is not None:
                    contact_data[key] = copy_value(value)
        elif not to_torch:
            # The reads asking for no copy share the result, which numpy alone can protect from their writes
            for value in contact_data.values():
                if value is not None:
                    for array in value if isinstance(value, (tuple, list)) else (value,):
                        array.flags.writeable = False
        return contact_data

    def get_links_net_contact_force(self, envs_idx=None) -> torch.Tensor | None:
        """Return the net force the contacts apply to every link in every environment, None while the forces are stale.

        The forces must be fresh in the environments 'envs_idx' alone, all of them for None, those of the others being
        left as the contacts stand. The tensor is shared by every read until the contacts change, so a caller handing it
        out copies it first.
        """
        results = self._links_net_contact_force_cache.get(envs_idx)
        if results is None:
            return None
        if "force" not in results:
            tensor = torch.empty((self._solver.n_envs_, self._solver.n_links_, 3), dtype=gs.tc_float, device=gs.device)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            kernel_get_links_net_contact_force(tensor, self.collider_state, self._solver.rigid_config)
            if gs.backend == gs.metal:
                qd.sync()
            results["force"] = tensor
        return results["force"]

    def _get_contacts_fields(
        self,
        arrays: tuple[qd.Tensor, ...],
        keys: tuple[str, ...],
        as_tensor: bool,
        to_torch: bool,
        keep_batch_dim: bool,
        is_padded: bool,
    ) -> dict[str, Any]:
        contact_data = {}
        n_envs = self._solver.n_envs
        # Contacts are permuted through contact_sort_idx: trimmed reads gather via torch.gather over the small live
        # count, while padded reads fill only the live prefix into fresh sentinel-initialized buffers to avoid
        # gathering the full padded capacity.
        if gs.use_zerocopy:
            # The cache of the results checked the freshness of the arrays (see 'TrackedCache')
            n_contacts_t, sort_idx_view, *fields = [qd_to_torch(array, transpose=True, copy=False) for array in arrays]
            # 'is_padded' returns fixed-capacity tensors (plus per-env 'n_contacts'), skipping the
            # 'n_contacts.max().item()' device->host sync that trimming to the live count needs.
            if is_padded:
                n_envs_, max_raw_contacts_ = sort_idx_view.shape
                if keys is _CONTACT_POINT_KEYS:
                    iout = torch.full((4, n_envs_, max_raw_contacts_), -1, dtype=gs.tc_int, device=gs.device)
                    penetration = torch.zeros((n_envs_, max_raw_contacts_), dtype=gs.tc_float, device=gs.device)
                    vout = torch.zeros((2, n_envs_, max_raw_contacts_, 3), dtype=gs.tc_float, device=gs.device)
                    if gs.backend == gs.metal:
                        torch.mps.synchronize()
                    kernel_collider_get_contact_points_padded(
                        iout, penetration, vout, self.collider_state, self._solver.rigid_config
                    )
                    fields = (*iout.unbind(0), penetration, *vout.unbind(0))
                else:
                    vout = torch.zeros((len(keys), n_envs_, max_raw_contacts_, 3), dtype=gs.tc_float, device=gs.device)
                    if gs.backend == gs.metal:
                        torch.mps.synchronize()
                    kernel_collider_get_contact_forces_padded(vout, self.collider_state, self._solver.rigid_config)
                    fields = vout.unbind(0)
                if gs.backend == gs.metal:
                    qd.sync()
            else:
                n_contacts_max = (n_contacts_t if n_envs == 0 else n_contacts_t.max()).item()
                gather_idx_flat = sort_idx_view[:, :n_contacts_max]
                # FIXME: MPS gathers zeros through an expanded index reading a zero-copy view of the quadrants
                # buffers, while a contiguous one reads correctly.
                gather_idx_vec = gather_idx_flat.unsqueeze(-1).expand(-1, -1, 3)
                if gs.backend == gs.metal:
                    gather_idx_vec = gather_idx_vec.contiguous()
                pad_mask = (
                    torch.arange(n_contacts_max, device=sort_idx_view.device)[None, :] >= n_contacts_t[:, None]
                    if as_tensor and n_envs > 0
                    else None
                )

            if n_envs > 0 and not as_tensor and not is_padded:
                # The counts cross to the host once, rather than once per environment and per field
                n_contacts = n_contacts_t.tolist()
            for key, data in zip(keys, fields):
                if not is_padded:
                    # data shape is (n_envs_, max_raw_contacts) for scalars, with a trailing 3 axis for vectors.
                    gidx = gather_idx_vec if data.dim() == 3 else gather_idx_flat
                    data = data.gather(dim=1, index=gidx)
                    if pad_mask is not None:
                        mask = pad_mask if data.dim() == 2 else pad_mask[..., None]
                        data.masked_fill_(mask, -1 if data.dtype == gs.tc_int else 0)
                if n_envs == 0 and not keep_batch_dim:
                    data = data[0]
                if not to_torch:
                    data = tensor_to_array(data)

                if n_envs > 0 and not as_tensor:
                    if is_padded:
                        data = tuple(data[i_b : i_b + 1] if keep_batch_dim else data[i_b] for i_b in range(n_envs))
                    elif keep_batch_dim:
                        data = tuple(data[i_b : i_b + 1, :n_contacts_i] for i_b, n_contacts_i in enumerate(n_contacts))
                    else:
                        data = tuple(data[i_b, :n_contacts_i] for i_b, n_contacts_i in enumerate(n_contacts))

                contact_data[key] = data

            if is_padded and keys is _CONTACT_POINT_KEYS:
                contact_data["n_contacts"] = n_contacts_t if to_torch else tensor_to_array(n_contacts_t)

            return contact_data

        # Find out how much dynamic memory must be allocated (freshness was already checked by TrackedCache).
        with no_read_guard():
            n_contacts = qd_to_numpy(self.collider_state.n_contacts)
        n_contacts_max = n_contacts.max().item()
        # 'is_padded' is honored here too so the result matches the zero-copy path on every backend (this path
        # already syncs to size its buffers, so padding only fixes the shape). Padding needs the dense rectangular
        # layout, so force it even for a ragged (as_tensor=False) request; per-env slices are taken from it below.
        dense = as_tensor or is_padded
        n_contacts_arr = n_contacts
        if dense:
            out_size = n_contacts_max * max(n_envs, 1)
        else:
            *n_contacts_starts, out_size = np.cumsum(n_contacts)
        n_contacts = n_contacts.tolist()

        # Allocate output buffer
        has_torque = self._solver.rigid_config.enable_torsional_friction
        n_floats = 13 if has_torque else 10
        if to_torch:
            iout = torch.full((out_size, 4), -1, dtype=gs.tc_int, device=gs.device)
            fout = torch.zeros((out_size, n_floats), dtype=gs.tc_float, device=gs.device)
        else:
            iout = np.full((out_size, 4), -1, dtype=gs.np_int)
            fout = np.zeros((out_size, n_floats), dtype=gs.np_float)

        # Copy contact data
        if n_contacts_max > 0:
            kernel_collider_get_contacts(
                n_contacts_max, iout, fout, self.collider_state, self._solver.rigid_config, dense
            )

        # Build structured view (no copy)
        if dense:
            n_envs_ = max(n_envs, 1)
            iout = iout.reshape((n_envs_, n_contacts_max, 4))
            fout = fout.reshape((n_envs_, n_contacts_max, n_floats))
            if is_padded:
                # Widen from the live count to the fixed capacity the zero-copy path returns (contact buffers are
                # sized max(max_raw_contacts, 1)). New slots keep the sentinel (-1 ints / 0 floats).
                capacity = max(self.collider_info.max_raw_contacts[None], 1)
                if to_torch:
                    iout_full = torch.full((n_envs_, capacity, 4), -1, dtype=gs.tc_int, device=gs.device)
                    fout_full = torch.zeros((n_envs_, capacity, n_floats), dtype=gs.tc_float, device=gs.device)
                else:
                    iout_full = np.full((n_envs_, capacity, 4), -1, dtype=gs.np_int)
                    fout_full = np.zeros((n_envs_, capacity, n_floats), dtype=gs.np_float)
                iout_full[:, :n_contacts_max] = iout
                fout_full[:, :n_contacts_max] = fout
                iout, fout = iout_full, fout_full
            if n_envs == 0 and not keep_batch_dim:
                iout, fout = iout[0], fout[0]
            if as_tensor or n_envs == 0:
                iout_chunks = (iout[..., 0], iout[..., 1], iout[..., 2], iout[..., 3])
                fout_chunks = (fout[..., 0], fout[..., 1:4], fout[..., 4:7], fout[..., 7:10])
                if has_torque:
                    fout_chunks = (*fout_chunks, fout[..., 10:13])
                values = (*iout_chunks, *fout_chunks)
            else:
                # Ragged + padded, batched: one fixed-capacity slice per env (no host-side trim, no sync).
                iout_envs = (iout[i : i + 1] if keep_batch_dim else iout[i] for i in range(n_envs))
                fout_envs = (fout[i : i + 1] if keep_batch_dim else fout[i] for i in range(n_envs))
                iout_chunks = ((io[..., 0], io[..., 1], io[..., 2], io[..., 3]) for io in iout_envs)
                if has_torque:
                    fout_chunks = (
                        (fo[..., 0], fo[..., 1:4], fo[..., 4:7], fo[..., 7:10], fo[..., 10:13]) for fo in fout_envs
                    )
                else:
                    fout_chunks = ((fo[..., 0], fo[..., 1:4], fo[..., 4:7], fo[..., 7:10]) for fo in fout_envs)
                values = (*zip(*iout_chunks), *zip(*fout_chunks))
        else:
            # Split smallest dimension first, then largest dimension
            if n_envs == 0:
                iout_chunks = (iout[..., 0], iout[..., 1], iout[..., 2], iout[..., 3])
                fout_chunks = (fout[..., 0], fout[..., 1:4], fout[..., 4:7], fout[..., 7:10])
                if has_torque:
                    fout_chunks = (*fout_chunks, fout[..., 10:13])
                values = (*iout_chunks, *fout_chunks)
            elif n_contacts_max >= n_envs:
                if to_torch:
                    iout_chunks = torch.split(iout, n_contacts)
                    fout_chunks = torch.split(fout, n_contacts)
                else:
                    iout_chunks = np.split(iout, n_contacts_starts)
                    fout_chunks = np.split(fout, n_contacts_starts)
                iout_chunks = ((out[..., 0], out[..., 1], out[..., 2], out[..., 3]) for out in iout_chunks)
                if has_torque:
                    fout_chunks = (
                        (out[..., 0], out[..., 1:4], out[..., 4:7], out[..., 7:10], out[..., 10:13])
                        for out in fout_chunks
                    )
                else:
                    fout_chunks = ((out[..., 0], out[..., 1:4], out[..., 4:7], out[..., 7:10]) for out in fout_chunks)
                values = (*zip(*iout_chunks), *zip(*fout_chunks))
            else:
                iout_chunks = (iout[..., 0], iout[..., 1], iout[..., 2], iout[..., 3])
                fout_chunks = (fout[..., 0], fout[..., 1:4], fout[..., 4:7], fout[..., 7:10])
                if has_torque:
                    fout_chunks = (*fout_chunks, fout[..., 10:13])
                if n_envs == 1:
                    values = [(value,) for value in (*iout_chunks, *fout_chunks)]
                else:
                    if to_torch:
                        iout_chunks = (torch.split(out, n_contacts) for out in iout_chunks)
                        fout_chunks = (torch.split(out, n_contacts) for out in fout_chunks)
                    else:
                        iout_chunks = (np.split(out, n_contacts_starts) for out in iout_chunks)
                        fout_chunks = (np.split(out, n_contacts_starts) for out in fout_chunks)
                    values = (*iout_chunks, *fout_chunks)

        names = ("link_a", "link_b", "geom_a", "geom_b", "penetration", "position", "normal", "force")
        if has_torque:
            names = (*names, "torque")
        contact_data.update((key, value) for key, value in zip(names, values) if key in keys)

        if is_padded:
            contact_data["n_contacts"] = (
                torch.as_tensor(n_contacts_arr, device=gs.device) if to_torch else n_contacts_arr
            )

        return contact_data

    def backward(self, dL_dposition, dL_dnormal, dL_dpenetration):
        kernel_set_upstream_grad(dL_dposition, dL_dnormal, dL_dpenetration, self.collider_state)
        reverse_detection(
            self._solver.dyn_state,
            self.collider_state,
            self.mpr.mpr_state,
            self.gjk.gjk_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self.collider_info,
            self.mpr.mpr_info,
            self.gjk.gjk_info,
            self._solver.rigid_config,
            self.collider_config,
            self._solver._errno,
        )


@qd.func
def func_detection(
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    diff_contact_input: DiffContactInput,
    contact_0_mpr_state: MPRState,
    contact_0_gjk_state: GJKState,
    multicontact_mpr_state: MPRState,
    multicontact_gjk_state: GJKState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    gjk_config: qd.template(),
    has_valid_geom_pairs: qd.template(),
    split_narrowphase: qd.template(),
    coop_prune: qd.template(),
    errno: qd.Tensor,
):
    """Run the broad phase, the narrow phase and the contact pruning on the geom boxes of the forward kinematics.

    has_valid_geom_pairs is False when no geom pair can collide, in which case nothing runs. split_narrowphase runs the
    convex narrow phase as a contact 0 pass followed by a multi-contact pass, on their own scratch states. coop_prune
    clamps, prunes and sorts the contacts of each env cooperatively.
    """
    if qd.static(has_valid_geom_pairs):
        func_broad_phase(
            dyn_state,
            collider_state,
            constraint_state,
            dyn_info,
            rigid_info,
            collider_info,
            rigid_config,
            collider_config,
            errno,
        )
        if qd.static(split_narrowphase):
            func_narrowphase_contact_0(
                dyn_state,
                collider_state,
                contact_0_mpr_state,
                contact_0_gjk_state,
                dyn_info,
                rigid_info,
                collider_info,
                mpr_info,
                gjk_info,
                support_field_info,
                rigid_config,
                collider_config,
                errno,
            )
            func_narrowphase_multicontact(
                dyn_state,
                collider_state,
                multicontact_mpr_state,
                multicontact_gjk_state,
                dyn_info,
                rigid_info,
                collider_info,
                mpr_info,
                gjk_info,
                support_field_info,
                rigid_config,
                collider_config,
                gjk_config,
                errno,
            )
        else:
            func_narrowphase_convex_vs_convex(
                dyn_state=dyn_state,
                collider_state=collider_state,
                mpr_state=mpr_state,
                gjk_state=gjk_state,
                diff_contact_input=diff_contact_input,
                dyn_info=dyn_info,
                rigid_info=rigid_info,
                collider_info=collider_info,
                mpr_info=mpr_info,
                gjk_info=gjk_info,
                support_field_info=support_field_info,
                rigid_config=rigid_config,
                collider_config=collider_config,
                gjk_config=gjk_config,
                errno=errno,
            )
        if qd.static(collider_config.has_convex_specialization):
            func_narrowphase_convex_specializations(
                dyn_state,
                collider_state,
                dyn_info,
                rigid_info,
                collider_info,
                rigid_config,
                collider_config,
                errno,
            )
        if qd.static(collider_config.has_terrain):
            func_narrowphase_any_vs_terrain(
                dyn_state,
                collider_state,
                multicontact_mpr_state,
                dyn_info,
                rigid_info,
                collider_info,
                mpr_info,
                support_field_info,
                rigid_config,
                collider_config,
                errno,
            )
        if qd.static(collider_config.has_nonconvex_nonterrain):
            func_narrowphase_nonconvex_vs_nonterrain(
                dyn_state,
                collider_state,
                dyn_info,
                rigid_info,
                collider_info,
                sdf_info,
                rigid_config,
                collider_config,
                errno,
            )
        if qd.static(coop_prune):
            func_clamp_prune_contacts_coop(
                dyn_state, collider_state, dyn_info, rigid_info, collider_info, rigid_config, collider_config, errno
            )
        else:
            func_clamp_prune_contacts(
                dyn_state, collider_state, rigid_info, collider_info, rigid_config, collider_config, errno
            )


def reverse_detection(
    dyn_state,
    collider_state,
    mpr_state,
    gjk_state,
    dyn_info,
    rigid_info,
    collider_info,
    mpr_info,
    gjk_info,
    rigid_config,
    collider_config,
    errno,
):
    """
    Reverse a detection of the collisions, from the contacts it left, through the differentiable narrow phase.

    The narrow phase recomputes each contact from the geom poses and the inputs the detection saved for it, which its
    autodiff reverses in place of the detection itself (see kernel_narrowphase_diff_convex_vs_convex). Autodiff clears
    the adjoint of every contact it recomputes once consumed, so that those of the substep before start from zero.
    """
    kernel_narrowphase_diff_convex_vs_convex.grad(
        dyn_state,
        collider_state,
        mpr_state,
        gjk_state,
        collider_state.diff_contact_input,
        dyn_info,
        rigid_info,
        collider_info,
        mpr_info,
        gjk_info,
        rigid_config,
        collider_config,
        errno,
    )


@register_custom_backward(reverse_detection)
@qd.kernel(graph=True, fastcache=True)
def kernel_detection(
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    diff_contact_input: DiffContactInput,
    contact_0_mpr_state: MPRState,
    contact_0_gjk_state: GJKState,
    multicontact_mpr_state: MPRState,
    multicontact_gjk_state: GJKState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    gjk_config: qd.template(),
    has_valid_geom_pairs: qd.template(),
    split_narrowphase: qd.template(),
    coop_prune: qd.template(),
    errno: qd.Tensor,
):
    """Detect the collisions of every environment, captured as one graph."""
    func_detection(
        dyn_state=dyn_state,
        collider_state=collider_state,
        mpr_state=mpr_state,
        gjk_state=gjk_state,
        diff_contact_input=diff_contact_input,
        contact_0_mpr_state=contact_0_mpr_state,
        contact_0_gjk_state=contact_0_gjk_state,
        multicontact_mpr_state=multicontact_mpr_state,
        multicontact_gjk_state=multicontact_gjk_state,
        constraint_state=constraint_state,
        dyn_info=dyn_info,
        rigid_info=rigid_info,
        collider_info=collider_info,
        mpr_info=mpr_info,
        gjk_info=gjk_info,
        support_field_info=support_field_info,
        sdf_info=sdf_info,
        rigid_config=rigid_config,
        collider_config=collider_config,
        gjk_config=gjk_config,
        has_valid_geom_pairs=has_valid_geom_pairs,
        split_narrowphase=split_narrowphase,
        coop_prune=coop_prune,
        errno=errno,
    )
