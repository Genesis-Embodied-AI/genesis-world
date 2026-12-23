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
from genesis.engine.bvh import PackedInstances, get_meshes_trees
from genesis.engine.entities.rigid_entity.description import _balanced_variant_mapping
from genesis.engine.entities.rigid_entity.rigid_entity import compute_forward_kinematics
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.engine.state_change import StateChange, TrackedCache, no_read_guard, scoped_kind, untracked_launches
from genesis.grad.bridge import is_recording_launches, register_custom_backward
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
from .constants import CCD_ALGORITHM_CODE, MESH_REFINE_MODE, NONCONVEX_PAIR_FLAG
from .contact import (
    func_clamp_prune_contacts,
    func_clamp_prune_contacts_coop,
    kernel_collider_clear,
    kernel_collider_get_contact_forces,
    kernel_collider_get_contact_points,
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
    kernel_manual_narrowphase_plane_bw,
    kernel_narrowphase_diff_nonplane,
)
from .nonconvex import func_narrowphase_nonconvex_vs_nonterrain
from .support_field import SupportFieldInfo

if TYPE_CHECKING:
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver

# The fields of the contacts 'get_contacts' returns that follow the geometry and the model alone
_CONTACT_POINT_KEYS = ("link_a", "link_b", "geom_a", "geom_b", "penetration", "position", "normal")


class _NonconvexData(NamedTuple):
    verts_pnormal: np.ndarray
    edges_pnormal: np.ndarray
    geoms_vert_pn_start: np.ndarray
    geoms_face_pn_start: np.ndarray
    geoms_refine_mode: np.ndarray
    geoms_large_face_start: np.ndarray
    geoms_large_face_end: np.ndarray
    large_faces_idx: np.ndarray
    curved_verts_pos: np.ndarray
    curved_verts_pnormal: np.ndarray
    vert_chunks_center: np.ndarray
    vert_chunks_radius: np.ndarray
    geoms_vert_chunk_start: np.ndarray
    geoms_vert_chunk_end: np.ndarray
    valid_pairs_flags: np.ndarray


class _ContactsCache(NamedTuple):
    keys: tuple[str, ...]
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

        if self._solver._enable_collision:
            # Non-convex collision detection tells the inside from the outside of the solids a mesh bounds
            checked_hashes: set[str] = set()
            for geom in self._solver.geoms:
                if geom.type == gs.GEOM_TYPE.MESH and not geom.is_convex:
                    mesh = geom.mesh
                    if mesh.tmesh_hash in checked_hashes:
                        continue
                    checked_hashes.add(mesh.tmesh_hash)
                    defect = mu.get_solid_surface_defect(mesh.verts.view(np.ndarray), mesh.faces.view(np.ndarray))
                    if defect is not None:
                        mesh_descr = f" ({mesh.metadata['mesh_path']})" if "mesh_path" in mesh.metadata else ""
                        gs.raise_exception(
                            f"The non-convex collision mesh{mesh_descr} is not the surface of solids: {defect}. Enable "
                            "'watertighten' on the morph to repair it, or fix the asset."
                        )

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
        if self.collider_config.has_nonconvex_nonterrain:
            # Build BVH trees only for geoms that participate in at least one valid non-convex pair
            faces_range = tuple(
                (geom.face_start, geom.face_end) if self._nonconvex_geoms_mask[i_g] else (0, 0)
                for i_g, geom in enumerate(rigid_solver.geoms)
            )
            self.meshes_trees = get_meshes_trees(
                rigid_solver,
                rigid_solver.dyn_info.verts.init_pos,
                rigid_solver.dyn_info.faces.verts_idx,
                faces_range,
            )
        else:
            self.meshes_trees = PackedInstances(unused=True)
        self.mpr = mpr.MPR(rigid_solver)
        self.gjk = gjk.GJK(rigid_solver)
        self.support_field = support_field.SupportField(rigid_solver)

        self._init_collision_fields()

        # Make sure that the initial state is clean
        self.clear()

        rigid_solver.changelog.register_arrays(self.data)
        rigid_solver.changelog.register_refresh(self.reset)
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
            _ContactsCache(_CONTACT_POINT_KEYS, TrackedCache(*contact_points_arrays)),
            _ContactsCache(contact_forces_keys, TrackedCache(*contact_forces_arrays)),
        )
        # Environments whose contact points were computed by an explicit 'detect_collision' since their last geometry or
        # model write, clear, or step. Kept apart from ChangeLog freshness, which tracks step-committed state alone.
        self._is_all_detected = False
        self._is_all_contacts_valid = False
        self._detected_envs_mask: torch.Tensor | None = None
        self._detected_contacts_cache: dict[tuple, dict[str, Any]] = {}
        self._detected_tracker = rigid_solver.changelog.track(StateChange.GEOMETRY, StateChange.MODEL, n_contacts)
        self._detected_tracker.pull()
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
        self._geoms_is_convex = np.array([geom.is_convex for geom in self._solver.geoms], dtype=bool)
        self._links_n_geoms = np.bincount(self._geoms_link_idx, minlength=self._solver.n_links_)

        self._nonconvex_geoms_mask = np.zeros((self._solver.n_geoms,), dtype=bool)
        if len(self._valid_geom_pairs):
            pairs_type = self._geoms_type[self._valid_geom_pairs]
            pairs_convex = self._geoms_is_convex[self._valid_geom_pairs]
            self._nonconvex_pair_mask = ~(pairs_convex[:, 0] & pairs_convex[:, 1]) & (
                pairs_type != gs.GEOM_TYPE.TERRAIN
            ).all(axis=1)
            if self._nonconvex_pair_mask.any():
                self._nonconvex_geoms_mask[self._valid_geom_pairs[self._nonconvex_pair_mask]] = True
        else:
            self._nonconvex_pair_mask = np.zeros((0,), dtype=bool)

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

        self._nonconvex_data = self._prepare_nonconvex_data() if has_nonconvex_nonterrain else None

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

        nonconvex_data = self._nonconvex_data

        # Initialize [info], which stores every data that must be considered mutable from Quadrants's perspective,
        # i.e. unknown at compile time, but IMMUTABLE from Genesis scene's perspective after build.
        self.collider_info = ColliderInfo(
            sizes=dict(
                geoms=self._solver.n_geoms,
                links=self._solver.n_links,
                nonconvex_verts=len(nonconvex_data.verts_pnormal) if nonconvex_data is not None else 0,
                nonconvex_faces=len(nonconvex_data.edges_pnormal) if nonconvex_data is not None else 0,
                large_faces=len(nonconvex_data.large_faces_idx) if nonconvex_data is not None else 0,
                vert_chunks=len(nonconvex_data.vert_chunks_center) if nonconvex_data is not None else 0,
                valid_geom_pairs=self._n_valid_geom_pairs,
                valid_link_pairs=n_valid_link_pairs,
                terrain_rows=terrain_hf_shape[0],
                terrain_cols=terrain_hf_shape[1],
            ),
            unused=dict(nonconvex=not self.collider_config.has_nonconvex_nonterrain),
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
        if nonconvex_data is not None:
            mesh_pn = self.collider_info.mesh_pseudonormals
            mesh_pn.geoms_vert_pnormal_start.from_numpy(nonconvex_data.geoms_vert_pn_start)
            mesh_pn.geoms_face_pnormal_start.from_numpy(nonconvex_data.geoms_face_pn_start)
            mesh_pn.geoms_refine_mode.from_numpy(nonconvex_data.geoms_refine_mode)
            mesh_pn.geoms_large_face_start.from_numpy(nonconvex_data.geoms_large_face_start)
            mesh_pn.geoms_large_face_end.from_numpy(nonconvex_data.geoms_large_face_end)
            mesh_pn.geoms_vert_chunk_start.from_numpy(nonconvex_data.geoms_vert_chunk_start)
            mesh_pn.geoms_vert_chunk_end.from_numpy(nonconvex_data.geoms_vert_chunk_end)
            if len(nonconvex_data.verts_pnormal) > 0:
                mesh_pn.verts_pnormal.from_numpy(nonconvex_data.verts_pnormal)
                mesh_pn.curved_verts_pos.from_numpy(nonconvex_data.curved_verts_pos)
                mesh_pn.curved_verts_pnormal.from_numpy(nonconvex_data.curved_verts_pnormal)
            if len(nonconvex_data.vert_chunks_center) > 0:
                mesh_pn.vert_chunks_center.from_numpy(nonconvex_data.vert_chunks_center)
                mesh_pn.vert_chunks_radius.from_numpy(nonconvex_data.vert_chunks_radius)
            if len(nonconvex_data.edges_pnormal) > 0:
                mesh_pn.edges_pnormal.from_numpy(nonconvex_data.edges_pnormal)
            if len(nonconvex_data.large_faces_idx) > 0:
                mesh_pn.large_faces_idx.from_numpy(nonconvex_data.large_faces_idx)
            self.collider_info.valid_pairs_nonconvex_flags.from_numpy(nonconvex_data.valid_pairs_flags)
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
                nonconvex=not self.collider_config.has_nonconvex_nonterrain,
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
                    aabb_min_a, aabb_max_a = bvh_a.bvh.lower[0], bvh_a.bvh.upper[0]
                    aabb_min_b, aabb_max_b = bvh_b.bvh.lower[0], bvh_b.bvh.upper[0]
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
                            aabb_min_dst, aabb_max_dst = bvh_dst.bvh.lower[0], bvh_dst.bvh.upper[0]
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
                                aabb_min_src, aabb_max_src = bvh_src.bvh.lower[0], bvh_src.bvh.upper[0]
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

    def _prepare_nonconvex_data(self):
        """Precompute pseudonormals, large-face indices, refine modes, and pair flags for non-convex collision."""
        # Faces whose centroid-to-furthest-vertex radius exceeds 5% of the geom's AABB diagonal span enough distance
        # that interiors or edges can penetrate between vertices, so curved pairs also test them with Frank-Wolfe.
        large_face_diag_ratio = 0.05
        # Exact LBVH refinement also activates on curved meshes when their SDF cells exceed 8% of the paired geom's
        # AABB diagonal, preventing voxel-scale normal tilt on coarse grids.
        coarse_sdf_diag_ratio = 0.08

        geoms = self._solver.geoms
        n_geoms = len(geoms)
        geoms_vert_pn_start = np.zeros((n_geoms,), dtype=gs.np_int)
        geoms_face_pn_start = np.zeros((n_geoms,), dtype=gs.np_int)
        geoms_refine_mode = np.full((n_geoms,), MESH_REFINE_MODE.NONE, dtype=gs.np_int)
        geoms_large_face_start = np.zeros((n_geoms,), dtype=gs.np_int)
        geoms_large_face_end = np.zeros((n_geoms,), dtype=gs.np_int)
        geoms_n_verts = np.zeros((n_geoms,), dtype=np.int64)
        geoms_vmin = np.zeros((n_geoms, 3), dtype=np.float64)
        geoms_vmax = np.zeros((n_geoms, 3), dtype=np.float64)
        geoms_diag = np.zeros((n_geoms,), dtype=np.float64)
        geoms_h_max = np.zeros((n_geoms,), dtype=np.float64)

        verts_chunks = []
        verts_geom_idx_chunks = []
        faces_chunks = []
        faces_geom_idx_chunks = []
        faces_global_idx_chunks = []
        v_offset = 0
        f_offset = 0
        for i_g, geom in enumerate(geoms):
            if not self._nonconvex_geoms_mask[i_g]:
                continue
            geoms_vert_pn_start[i_g] = v_offset
            geoms_face_pn_start[i_g] = f_offset
            if geom.type == gs.GEOM_TYPE.MESH:
                geoms_h_max[i_g] = max(geom.desc.sdf.cell_size)
            verts_g = geom.init_verts.astype(np.float64, copy=False)
            faces_g = geom.init_faces.astype(np.int64, copy=False)
            if len(verts_g) > 0:
                geoms_vmin[i_g] = verts_g.min(axis=0)
                geoms_vmax[i_g] = verts_g.max(axis=0)
                geoms_diag[i_g] = np.linalg.norm(geoms_vmax[i_g] - geoms_vmin[i_g])
            if len(faces_g) > 0:
                geoms_n_verts[i_g] = len(verts_g)
                verts_chunks.append(verts_g)
                verts_geom_idx_chunks.append(np.full(len(verts_g), i_g, dtype=np.int64))
                faces_chunks.append(faces_g + v_offset)
                faces_geom_idx_chunks.append(np.full(len(faces_g), i_g, dtype=np.int64))
                faces_global_idx_chunks.append(np.arange(geom.face_start, geom.face_end, dtype=gs.np_int))
                v_offset += len(verts_g)
                f_offset += len(faces_g)

        verts = np.concatenate(verts_chunks, axis=0)
        verts_geom_idx = np.concatenate(verts_geom_idx_chunks)
        faces = np.concatenate(faces_chunks, axis=0)
        faces_geom_idx = np.concatenate(faces_geom_idx_chunks)
        faces_global_idx = np.concatenate(faces_global_idx_chunks)
        n_verts = len(verts)
        n_faces = len(faces)

        tri = verts[faces]
        edges = np.roll(tri, -1, axis=1) - tri
        cross = np.cross(edges[:, 0], -edges[:, 2])
        cross_norm = np.linalg.norm(cross, axis=-1, keepdims=True)
        face_normals = np.divide(cross, cross_norm, out=np.zeros_like(cross), where=cross_norm > 1e-12)

        edge_norm = np.linalg.norm(edges, axis=-1, keepdims=True)
        unit_edges = np.divide(edges, edge_norm, out=np.zeros_like(edges), where=edge_norm > 1e-12)
        cos_ang = np.sum(unit_edges * (-np.roll(unit_edges, 1, axis=1)), axis=-1)
        ang = np.arccos(np.clip(cos_ang, -1.0, 1.0))

        verts_pnormal = np.zeros((n_verts, 3), dtype=np.float64)
        np.add.at(verts_pnormal, faces.reshape(-1), (ang[..., None] * face_normals[:, None, :]).reshape(-1, 3))
        vp_norm = np.linalg.norm(verts_pnormal, axis=-1, keepdims=True)
        verts_pnormal = np.divide(verts_pnormal, vp_norm, out=np.zeros_like(verts_pnormal), where=vp_norm > 1e-12)

        # Shared-edge pseudonormals (sum of incident unit face normals, normalized)
        faces_next = np.roll(faces, -1, axis=1)
        edge_lo = np.minimum(faces, faces_next).reshape(-1)
        edge_hi = np.maximum(faces, faces_next).reshape(-1)
        _, inv = np.unique(edge_lo * np.int64(n_verts) + edge_hi, return_inverse=True)
        inv_faces = inv.reshape(n_faces, 3)
        edges_sum = np.zeros((int(inv.max()) + 1, 3), dtype=np.float64)
        np.add.at(edges_sum, inv, np.repeat(face_normals, 3, axis=0))
        ep_norm = np.linalg.norm(edges_sum, axis=-1, keepdims=True)
        edges_unit = np.divide(edges_sum, ep_norm, out=np.zeros_like(edges_sum), where=ep_norm > 1e-12)
        edges_pnormal = edges_unit[inv_faces]

        ep_norm_faces = ep_norm[inv_faces, 0]
        is_curved_edge_mask = (ep_norm_faces > mu.CURVED_EDGE_NORM_LO) & (ep_norm_faces < mu.CURVED_EDGE_NORM_HI)
        is_sharp_edge_mask = ep_norm_faces <= mu.CURVED_EDGE_NORM_LO
        geoms_curved_edges = np.bincount(faces_geom_idx, weights=is_curved_edge_mask.sum(axis=1), minlength=n_geoms)
        geoms_sharp_edges = np.bincount(faces_geom_idx, weights=is_sharp_edge_mask.sum(axis=1), minlength=n_geoms)
        geoms_n_faces = np.bincount(faces_geom_idx, minlength=n_geoms)
        # Watertight meshes whose non-coplanar edges are predominantly sharp creases (boxes, brackets, polygonal tubes)
        # suffer B-spline corner rounding at those creases and always receive exact LBVH refinement and edge tracing.
        is_watertight_mesh_mask = np.array(
            [
                self._nonconvex_geoms_mask[i_g]
                and geom.type == gs.GEOM_TYPE.MESH
                and geoms_n_faces[i_g] > 0
                and geom.trimesh.is_watertight
                for i_g, geom in enumerate(geoms)
            ],
            dtype=bool,
        )
        geoms_refine_mode[is_watertight_mesh_mask] = np.where(
            geoms_sharp_edges[is_watertight_mesh_mask] > geoms_curved_edges[is_watertight_mesh_mask],
            MESH_REFINE_MODE.FLAT,
            MESH_REFINE_MODE.CURVED,
        )

        # Vectorized large-face selection across all participating geoms
        tri_center = tri.mean(axis=1, keepdims=True)
        tri_radius = np.linalg.norm(tri - tri_center, axis=-1).max(axis=1)
        faces_diag = geoms_diag[faces_geom_idx]
        is_large_face_mask = (faces_diag > 0.0) & (tri_radius > large_face_diag_ratio * faces_diag)
        large_faces_idx = faces_global_idx[is_large_face_mask]
        large_counts = np.bincount(faces_geom_idx[is_large_face_mask], minlength=n_geoms).astype(gs.np_int)
        np.cumsum(large_counts, out=geoms_large_face_end)
        geoms_large_face_start[1:] = geoms_large_face_end[:-1]

        # Morton-sort vertices within each geom and pack into 32-vertex spatial chunks with bounding spheres so the
        # curved vertex scan gets coalesced warp access, coherent SDF tile hits, and chunk-level sphere culling.
        chunk_size = 32
        vert_span = np.maximum(geoms_vmax[verts_geom_idx] - geoms_vmin[verts_geom_idx], gs.EPS)
        morton_xyz = np.clip((verts - geoms_vmin[verts_geom_idx]) / vert_span * 1023.0, 0.0, 1023.0).astype(np.uint32)
        morton_xyz = (morton_xyz | (morton_xyz << 16)) & np.uint32(0x030000FF)
        morton_xyz = (morton_xyz | (morton_xyz << 8)) & np.uint32(0x0300F00F)
        morton_xyz = (morton_xyz | (morton_xyz << 4)) & np.uint32(0x030C30C3)
        morton_xyz = (morton_xyz | (morton_xyz << 2)) & np.uint32(0x09249249)
        morton_codes = (morton_xyz[:, 0] << 2) | (morton_xyz[:, 1] << 1) | morton_xyz[:, 2]
        morton_order = np.lexsort((morton_codes, verts_geom_idx))
        curved_verts_pos = verts[morton_order]
        curved_verts_pnormal = verts_pnormal[morton_order]

        chunk_counts = ((geoms_n_verts + chunk_size - 1) // chunk_size).astype(gs.np_int)
        geoms_vert_chunk_end = np.cumsum(chunk_counts, dtype=gs.np_int)
        geoms_vert_chunk_start = np.zeros((n_geoms,), dtype=gs.np_int)
        geoms_vert_chunk_start[1:] = geoms_vert_chunk_end[:-1]
        n_chunks = int(geoms_vert_chunk_end[-1]) if n_geoms > 0 else 0
        local_vert_idx = np.arange(n_verts, dtype=np.int64) - geoms_vert_pn_start[verts_geom_idx]
        vert_chunk_idx = geoms_vert_chunk_start[verts_geom_idx] + (local_vert_idx // chunk_size)
        chunks_min = np.full((n_chunks, 3), np.inf, dtype=np.float64)
        chunks_max = np.full((n_chunks, 3), -np.inf, dtype=np.float64)
        np.minimum.at(chunks_min, vert_chunk_idx, curved_verts_pos)
        np.maximum.at(chunks_max, vert_chunk_idx, curved_verts_pos)
        vert_chunks_center = 0.5 * (chunks_min + chunks_max)
        vert_dist = np.linalg.norm(curved_verts_pos - vert_chunks_center[vert_chunk_idx], axis=-1)
        vert_chunks_radius = np.zeros((n_chunks,), dtype=np.float64)
        np.maximum.at(vert_chunks_radius, vert_chunk_idx, vert_dist)

        # Precompute per-valid-geom-pair canonical order and refinement flags once at build time.
        # Place the bounded side at i_ga: PLANE has infinite extent so it always goes to i_gb. For non-PLANE pairs
        # the smaller-AABB side goes to i_ga (its verts are dense relative to the contact patch, while the larger
        # side's scan wastes cycles on verts far from any contact). The ascending geom-type order is the tiebreaker so
        # smooth primitives (SPHERE/ELLIPSOID/CAPSULE/CYLINDER) stay at i_ga, where contacts project onto their
        # analytic surface.
        smooth_types = (
            gs.GEOM_TYPE.SPHERE,
            gs.GEOM_TYPE.ELLIPSOID,
            gs.GEOM_TYPE.CAPSULE,
            gs.GEOM_TYPE.CYLINDER,
        )
        valid_pairs_flags = np.zeros((self._n_valid_geom_pairs,), dtype=gs.np_int)
        if self._nonconvex_pair_mask.any():
            pairs_sorted = np.sort(self._valid_geom_pairs[self._nonconvex_pair_mask], axis=1)
            g0, g1 = pairs_sorted[:, 0], pairs_sorted[:, 1]
            type_0, type_1 = self._geoms_type[g0], self._geoms_type[g1]
            diag_0, diag_1 = geoms_diag[g0], geoms_diag[g1]
            is_diag_equal_mask = np.isclose(diag_0, diag_1, atol=gs.EPS)
            is_swap_mask = (type_0 == gs.GEOM_TYPE.PLANE) | (
                (type_1 != gs.GEOM_TYPE.PLANE)
                & (((diag_0 > diag_1) & ~is_diag_equal_mask) | (is_diag_equal_mask & (type_0 > type_1)))
            )
            ga = np.where(is_swap_mask, g1, g0)
            gb = np.where(is_swap_mask, g0, g1)
            type_a, type_b = self._geoms_type[ga], self._geoms_type[gb]
            mode_a, mode_b = geoms_refine_mode[ga], geoms_refine_mode[gb]

            is_flat_plane_mask = (type_b == gs.GEOM_TYPE.PLANE) & (mode_a == MESH_REFINE_MODE.FLAT)
            is_smooth_pair_mask = np.isin(type_a, smooth_types) | np.isin(type_b, smooth_types)
            is_refine_b_mask = (type_b == gs.GEOM_TYPE.MESH) & (
                (mode_b == MESH_REFINE_MODE.FLAT)
                | (
                    (mode_b == MESH_REFINE_MODE.CURVED)
                    & ((type_a == gs.GEOM_TYPE.BOX) | (geoms_h_max[gb] > coarse_sdf_diag_ratio * geoms_diag[ga]))
                )
            )
            is_refine_a_mask = (
                (type_a == gs.GEOM_TYPE.MESH)
                & (type_b != gs.GEOM_TYPE.PLANE)
                & (
                    (mode_a == MESH_REFINE_MODE.FLAT)
                    | (
                        (mode_a == MESH_REFINE_MODE.CURVED)
                        & ((type_b == gs.GEOM_TYPE.BOX) | (geoms_h_max[ga] > coarse_sdf_diag_ratio * geoms_diag[gb]))
                    )
                )
            )
            is_refined_mask = is_smooth_pair_mask | is_flat_plane_mask | is_refine_a_mask | is_refine_b_mask

            flags = np.full(len(g0), NONCONVEX_PAIR_FLAG.IS_NONCONVEX, dtype=gs.np_int)
            flags |= np.where(is_swap_mask, NONCONVEX_PAIR_FLAG.SWAP, 0)
            flags |= np.where(is_refined_mask, NONCONVEX_PAIR_FLAG.IS_REFINED, 0)
            flags |= np.where(is_refine_a_mask, NONCONVEX_PAIR_FLAG.REFINE_A, 0)
            flags |= np.where(is_refine_b_mask, NONCONVEX_PAIR_FLAG.REFINE_B, 0)
            valid_pairs_flags[self._nonconvex_pair_mask] = flags

        return _NonconvexData(
            verts_pnormal=verts_pnormal.astype(gs.np_float),
            edges_pnormal=edges_pnormal.astype(gs.np_float),
            geoms_vert_pn_start=geoms_vert_pn_start,
            geoms_face_pn_start=geoms_face_pn_start,
            geoms_refine_mode=geoms_refine_mode,
            geoms_large_face_start=geoms_large_face_start,
            geoms_large_face_end=geoms_large_face_end,
            large_faces_idx=large_faces_idx,
            curved_verts_pos=curved_verts_pos.T.astype(gs.np_float, order="C"),
            curved_verts_pnormal=curved_verts_pnormal.T.astype(gs.np_float, order="C"),
            vert_chunks_center=vert_chunks_center.astype(gs.np_float),
            vert_chunks_radius=vert_chunks_radius.astype(gs.np_float),
            geoms_vert_chunk_start=geoms_vert_chunk_start,
            geoms_vert_chunk_end=geoms_vert_chunk_end,
            valid_pairs_flags=valid_pairs_flags,
        )

    def _init_geom_pair_idx(self, geom_pair_idx):
        if self._n_valid_geom_pairs == 0:
            self.collider_info.geom_pair_idx.fill(-1)
            return
        self.collider_info.geom_pair_idx.from_numpy(geom_pair_idx)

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
        'ChangeLog.register_refresh').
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

    def detection(self, envs_idx=None, *, is_step: bool = True) -> None:
        # The step launches the same graph (see RigidSolver.substep).
        envs_mask = None
        was_all = True
        is_all_covered = False
        if not is_step:
            prev_all_valid = self._is_all_contacts_valid
            record = self._detected_tracker.pull()
            if record is not None:
                self._detected_contacts_cache.clear()
                self._is_all_contacts_valid = False
                if record.envs is None:
                    self._is_all_detected = False
                    self._detected_envs_mask = None
                elif self._is_all_detected:
                    self._is_all_detected = False
                    self._detected_envs_mask = ~record.envs
                elif self._detected_envs_mask is not None:
                    self._detected_envs_mask = self._detected_envs_mask & ~record.envs
            if self._is_all_detected and not is_recording_launches():
                return
            was_all = envs_idx is None or is_recording_launches() or self._solver.n_envs_ == 1
            if was_all:
                is_all_covered = True
            else:
                is_all_covered = (
                    (
                        prev_all_valid
                        and (
                            record is None
                            or (
                                record.selections is not None
                                and all(sel.envs_idx is envs_idx for sel in record.selections)
                            )
                        )
                    )
                    or self._solver.changelog.is_fresh(self.collider_state.n_contacts)
                    or self._solver.changelog.envs_stale(self.collider_state.n_contacts, excluded_selection=envs_idx)
                    is envs_idx
                )
                if isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool:
                    envs_mask = envs_idx.to(device=gs.device)
                else:
                    envs_mask = torch.zeros((self._solver.n_envs_,), dtype=torch.bool, device=gs.device)
                    assign_indexed_tensor(envs_mask, (self._solver.sim.sanitize_envs_idx(envs_idx),), True)
            if self._detected_envs_mask is not None and not is_recording_launches():
                envs_mask = ~self._detected_envs_mask if was_all else envs_mask & ~self._detected_envs_mask
        common_args = (
            self._solver.dyn_state,
            self.collider_state,
            self.mpr.mpr_state,
            self.gjk.gjk_state,
            self.gjk.gjk_state.diff_contact_input,
            self.mpr.contact_0_mpr_state,
            self.gjk.contact_0_gjk_state,
            self.mpr.multicontact_mpr_state,
            self.gjk.multicontact_gjk_state,
            self._solver.dyn_info,
            self._solver.rigid_info,
            self.collider_info,
            self.mpr.mpr_info,
            self.gjk.gjk_info,
            self.support_field.support_field_info,
            self.sdf.sdf_info,
            self.meshes_trees,
            self._solver.rigid_config,
            self.collider_config,
            self.gjk.gjk_config,
            self._n_valid_geom_pairs > 0,
            self._is_split_narrowphase,
            self._is_coop_prune,
            self._solver._errno,
        )
        if envs_mask is None:
            kernel_detection(*common_args)
        else:
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            kernel_masked_detection(envs_mask, *common_args)
        if not is_step:
            if was_all:
                self._is_all_detected = True
                self._is_all_contacts_valid = True
                self._detected_envs_mask = None
            else:
                self._is_all_contacts_valid = self._is_all_contacts_valid or is_all_covered
                if self._detected_envs_mask is None:
                    self._detected_envs_mask = envs_mask
                else:
                    self._detected_envs_mask = self._detected_envs_mask | envs_mask
            self._detected_contacts_cache.clear()
            self._detected_tracker.pull()

    def get_contacts(
        self,
        as_tensor: bool = True,
        to_torch: bool = True,
        keep_batch_dim: bool = False,
        is_padded: bool = False,
        envs_idx=None,
        force_update: bool = False,
        *,
        copy: bool | None = True,
    ):
        """Return the contacts the latest step or detection found, None while they are stale in an environment read.

        The environments 'envs_idx' alone are read, all of them for None, in the order given along the batch dimension.
        The contacts of the other environments may be stale. When 'force_update' is True, collision detection runs on
        the selected environments first, leaving unselected environments and their solved forces intact. The forces
        alone are None after a change of the velocities or a detection, until the next step.
        """
        is_partial = envs_idx is not None
        envs_selection = envs_idx
        envs_idx = self._solver.sim.sanitize_envs_idx(envs_idx)
        if force_update and len(envs_idx) > 0:
            self._solver._detect_collision(envs_selection)
        if (record := self._detected_tracker.pull()) is not None:
            self._detected_contacts_cache.clear()
            self._is_all_contacts_valid = False
            if record.envs is None:
                self._is_all_detected = False
                self._detected_envs_mask = None
            elif self._is_all_detected:
                self._is_all_detected = False
                self._detected_envs_mask = ~record.envs
            elif self._detected_envs_mask is not None:
                self._detected_envs_mask = self._detected_envs_mask & ~record.envs
        layout = (as_tensor, to_torch, keep_batch_dim, is_padded)
        # Full reads cache per layout (except copy=True with is_padded, where gathering directly into fresh padded
        # buffers avoids caching and cloning full-capacity tensors). Partial reads gather only 'envs_idx' directly.
        use_cache = not is_partial and not (bool(copy) and is_padded)
        n_contacts_sel = None
        width = None
        needs_metal_sync = False
        contacts_results = []
        for keys, cache in self._contacts_caches:
            if keys is _CONTACT_POINT_KEYS and (force_update or self._is_all_contacts_valid):
                results = self._detected_contacts_cache if not is_partial and self._is_all_contacts_valid else {}
            elif force_update and len(envs_idx) > 0:
                results = None
            else:
                results = cache.get(envs_idx if is_partial else None)
                if results is None and keys is _CONTACT_POINT_KEYS and self._detected_envs_mask is not None:
                    envs_stale = self._solver.changelog.envs_stale(self.collider_state.n_contacts)
                    if not is_partial:
                        envs_remaining = ~self._detected_envs_mask
                        if envs_stale is not None:
                            envs_remaining = envs_remaining & envs_stale
                        if not envs_remaining.any():
                            results = self._detected_contacts_cache
                    else:
                        envs_remaining = torch.zeros((self._solver.n_envs_,), dtype=torch.bool, device=gs.device)
                        assign_indexed_tensor(envs_remaining, (envs_idx,), True)
                        envs_remaining &= ~self._detected_envs_mask
                        if envs_stale is not None:
                            envs_remaining &= envs_stale
                        if not envs_remaining.any():
                            results = {}
            if results is None:
                contacts_results.append(None)
            elif not use_cache or layout not in results:
                if width is None:
                    if is_padded:
                        width = self.collider_state.contact_sort_idx.shape[0]
                    elif len(envs_idx) == 0:
                        width = 0
                    else:
                        with no_read_guard():
                            n_contacts_all = qd_to_torch(self.collider_state.n_contacts, copy=None)
                        n_contacts_sel = n_contacts_all[envs_idx] if is_partial else n_contacts_all
                        width = int(n_contacts_sel.max().item())
                if n_contacts_sel is None and (
                    (is_padded and keys is _CONTACT_POINT_KEYS)
                    or (self._solver.n_envs > 0 and not as_tensor and not is_padded)
                ):
                    with no_read_guard():
                        n_contacts_all = qd_to_torch(self.collider_state.n_contacts, copy=None)
                    n_contacts_sel = n_contacts_all[envs_idx] if is_partial else n_contacts_all
                fields_data, launched = self._get_contacts_fields(
                    keys, is_partial, envs_idx, n_contacts_sel, width, *layout
                )
                needs_metal_sync = needs_metal_sync or launched
                if use_cache:
                    results[layout] = fields_data
                contacts_results.append(fields_data)
            else:
                contacts_results.append(results[layout])
        if needs_metal_sync and gs.backend == gs.metal:
            qd.sync()
        contact_points, contact_forces = contacts_results
        if contact_points is None:
            return None
        if contact_forces is None:
            contact_forces = dict.fromkeys(self._contacts_caches[1].keys)
        contact_data = contact_points | contact_forces
        if use_cache:
            if copy:
                copy_value = torch.clone if to_torch else np.copy
                for key, value in contact_data.items():
                    if isinstance(value, tuple):
                        contact_data[key] = tuple(map(copy_value, value))
                    elif value is not None:
                        contact_data[key] = copy_value(value)
            elif not to_torch:
                # Reads asking for no copy share the cached arrays, which numpy alone can protect from writes.
                for value in contact_data.values():
                    if value is not None:
                        for array in value if isinstance(value, tuple) else (value,):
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
            with untracked_launches():
                kernel_get_links_net_contact_force(tensor, self.collider_state, self._solver.rigid_config)
            if gs.backend == gs.metal:
                qd.sync()
            results["force"] = tensor
        return results["force"]

    def _get_contacts_fields(
        self,
        keys: tuple[str, ...],
        is_partial: bool,
        envs_idx: torch.Tensor,
        n_contacts_sel: torch.Tensor | None,
        width: int,
        as_tensor: bool,
        to_torch: bool,
        keep_batch_dim: bool,
        is_padded: bool,
    ) -> tuple[dict[str, Any], bool]:
        n_envs = self._solver.n_envs
        n_envs_sel = len(envs_idx)
        launched = n_envs_sel > 0 and width > 0

        if keys is _CONTACT_POINT_KEYS:
            iout = torch.full((4, n_envs_sel, width), -1, dtype=gs.tc_int, device=gs.device)
            penetration = torch.zeros((n_envs_sel, width), dtype=gs.tc_float, device=gs.device)
            vout = torch.zeros((2, n_envs_sel, width, 3), dtype=gs.tc_float, device=gs.device)
            if launched:
                if gs.backend == gs.metal:
                    torch.mps.synchronize()
                with untracked_launches():
                    kernel_collider_get_contact_points(
                        envs_idx, iout, penetration, vout, self.collider_state, self._solver.rigid_config
                    )
            fields = (*iout.unbind(0), penetration, *vout.unbind(0))
        else:
            vout = torch.zeros((len(keys), n_envs_sel, width, 3), dtype=gs.tc_float, device=gs.device)
            if launched:
                if gs.backend == gs.metal:
                    torch.mps.synchronize()
                with untracked_launches():
                    kernel_collider_get_contact_forces(envs_idx, vout, self.collider_state, self._solver.rigid_config)
            fields = vout.unbind(0)

        if launched and not to_torch and gs.backend == gs.metal:
            qd.sync()
            launched = False
        n_contacts_list = n_contacts_sel.tolist() if n_envs > 0 and not as_tensor and not is_padded else None
        contact_data = {}
        for key, data in zip(keys, fields):
            if n_envs == 0 and not keep_batch_dim:
                data = data[0]
            if not to_torch:
                data = tensor_to_array(data)
            if n_envs > 0 and not as_tensor:
                if is_padded:
                    data = tuple(data[i : i + 1] if keep_batch_dim else data[i] for i in range(n_envs_sel))
                elif keep_batch_dim:
                    data = tuple(data[i : i + 1, :c] for i, c in enumerate(n_contacts_list))
                else:
                    data = tuple(data[i, :c] for i, c in enumerate(n_contacts_list))
            contact_data[key] = data

        if is_padded and keys is _CONTACT_POINT_KEYS:
            n_contacts_out = n_contacts_sel if is_partial else n_contacts_sel.clone()
            contact_data["n_contacts"] = n_contacts_out if to_torch else tensor_to_array(n_contacts_out)

        return contact_data, launched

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
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    diff_contact_input: DiffContactInput,
    contact_0_mpr_state: MPRState,
    contact_0_gjk_state: GJKState,
    multicontact_mpr_state: MPRState,
    multicontact_gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    meshes_trees: PackedInstances,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    gjk_config: qd.template(),
    has_valid_geom_pairs: qd.template(),
    split_narrowphase: qd.template(),
    coop_prune: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    """Run the broad phase, the narrow phase and the contact pruning on the geom boxes of the forward kinematics.

    has_valid_geom_pairs is False when no geom pair can collide, in which case nothing runs. split_narrowphase runs the
    convex narrow phase as a contact 0 pass followed by a multi-contact pass, on their own scratch states. coop_prune
    clamps, prunes and sorts the contacts of each env cooperatively.
    """
    if qd.static(has_valid_geom_pairs):
        func_broad_phase(
            envs_mask,
            dyn_state,
            collider_state,
            dyn_info,
            rigid_info,
            collider_info,
            rigid_config,
            collider_config,
            is_masked,
            errno,
        )
        if qd.static(split_narrowphase):
            func_narrowphase_contact_0(
                envs_mask,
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
                is_masked,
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
                envs_mask=envs_mask,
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
                is_masked=is_masked,
                errno=errno,
            )
        if qd.static(collider_config.has_convex_specialization):
            func_narrowphase_convex_specializations(
                envs_mask,
                dyn_state,
                collider_state,
                dyn_info,
                rigid_info,
                collider_info,
                rigid_config,
                collider_config,
                is_masked,
                errno,
            )
        if qd.static(collider_config.has_terrain):
            func_narrowphase_any_vs_terrain(
                envs_mask,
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
                is_masked,
                errno,
            )
        if qd.static(collider_config.has_nonconvex_nonterrain):
            func_narrowphase_nonconvex_vs_nonterrain(
                envs_mask,
                dyn_state,
                collider_state,
                dyn_info,
                rigid_info,
                collider_info,
                sdf_info,
                meshes_trees,
                rigid_config,
                collider_config,
                is_masked,
                errno,
            )
        if qd.static(coop_prune):
            func_clamp_prune_contacts_coop(
                envs_mask,
                dyn_state,
                collider_state,
                dyn_info,
                rigid_info,
                collider_info,
                rigid_config,
                collider_config,
                is_masked,
                errno,
            )
        else:
            func_clamp_prune_contacts(
                envs_mask,
                dyn_state,
                collider_state,
                rigid_info,
                collider_info,
                rigid_config,
                collider_config,
                is_masked,
                errno,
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
    kernel_manual_narrowphase_plane_bw(
        dyn_state,
        collider_state,
        collider_state.diff_contact_input,
        dyn_info,
        rigid_info,
        rigid_config,
    )
    kernel_narrowphase_diff_nonplane.grad(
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
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    meshes_trees: PackedInstances,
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
        envs_mask=None,
        dyn_state=dyn_state,
        collider_state=collider_state,
        mpr_state=mpr_state,
        gjk_state=gjk_state,
        diff_contact_input=diff_contact_input,
        contact_0_mpr_state=contact_0_mpr_state,
        contact_0_gjk_state=contact_0_gjk_state,
        multicontact_mpr_state=multicontact_mpr_state,
        multicontact_gjk_state=multicontact_gjk_state,
        dyn_info=dyn_info,
        rigid_info=rigid_info,
        collider_info=collider_info,
        mpr_info=mpr_info,
        gjk_info=gjk_info,
        support_field_info=support_field_info,
        sdf_info=sdf_info,
        meshes_trees=meshes_trees,
        rigid_config=rigid_config,
        collider_config=collider_config,
        gjk_config=gjk_config,
        has_valid_geom_pairs=has_valid_geom_pairs,
        split_narrowphase=split_narrowphase,
        coop_prune=coop_prune,
        is_masked=False,
        errno=errno,
    )


@qd.kernel(graph=True, fastcache=True)
def kernel_masked_detection(
    envs_mask: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    diff_contact_input: DiffContactInput,
    contact_0_mpr_state: MPRState,
    contact_0_gjk_state: GJKState,
    multicontact_mpr_state: MPRState,
    multicontact_gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    meshes_trees: PackedInstances,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    gjk_config: qd.template(),
    has_valid_geom_pairs: qd.template(),
    split_narrowphase: qd.template(),
    coop_prune: qd.template(),
    errno: qd.Tensor,
):
    """Detect the collisions of the environments selected by a boolean mask, captured as one graph."""
    func_detection(
        envs_mask=envs_mask,
        dyn_state=dyn_state,
        collider_state=collider_state,
        mpr_state=mpr_state,
        gjk_state=gjk_state,
        diff_contact_input=diff_contact_input,
        contact_0_mpr_state=contact_0_mpr_state,
        contact_0_gjk_state=contact_0_gjk_state,
        multicontact_mpr_state=multicontact_mpr_state,
        multicontact_gjk_state=multicontact_gjk_state,
        dyn_info=dyn_info,
        rigid_info=rigid_info,
        collider_info=collider_info,
        mpr_info=mpr_info,
        gjk_info=gjk_info,
        support_field_info=support_field_info,
        sdf_info=sdf_info,
        meshes_trees=meshes_trees,
        rigid_config=rigid_config,
        collider_config=collider_config,
        gjk_config=gjk_config,
        has_valid_geom_pairs=has_valid_geom_pairs,
        split_narrowphase=split_narrowphase,
        coop_prune=coop_prune,
        is_masked=True,
        errno=errno,
    )
