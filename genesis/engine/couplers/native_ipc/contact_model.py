"""Primary contact models of the native IPC coupler: log-barrier, lagged friction and adhesion of contact stencils."""

from collections.abc import Iterator

import numpy as np

import quadrants as qd

import genesis as gs
from genesis.engine.ipc.adhesion import (
    func_adhesion_beta_rate,
    func_adhesion_normal_energy,
    func_adhesion_normal_gradient_hessian,
    func_adhesion_tangential_energy,
    func_adhesion_tangential_gradient_hessian,
    func_is_sticky_side,
)
from genesis.engine.ipc.barrier import (
    func_barrier,
    func_barrier_gradient_hessian,
    func_mollified_barrier,
    func_mollified_barrier_gradient_hessian,
    func_point_halfplane_barrier_gradient_hessian,
)
from genesis.engine.ipc.friction import (
    func_edge_edge_friction_frame,
    func_friction_energy,
    func_friction_gradient_hessian,
    func_point_edge_friction_frame,
    func_point_halfplane_friction_frame,
    func_point_point_friction_frame,
    func_point_triangle_friction_frame,
)
from genesis.engine.numerics.newton import NEWTON_ERROR_CODE
from genesis.options.contact import ContactPair
from genesis.utils.data import ConfigItem, Data, DataItem, DataKind, Size, field, iter_data, iter_state_arrays
from genesis.utils.misc import qd_destroy_data, qd_isfinite, qd_to_numpy

from .contact_system import (
    CONTACT_ELEMENTS,
    ContactInfo,
    ContactState,
    LaggedPairs,
    func_flagged_distance_sq,
    func_kappa_scale,
    func_pair_parameters,
    func_stencil_positions,
)

ADHESION_SLOTS = Size("adhesion_slots")

# Internal defaults hidden from the options: the substeps a pair keeps its adhesion intensity out of contact, and the
# initial capacity of the table of intensities
ADHESION_TTL = 64
INIT_ADHESION_SLOTS_PER_ENV = 256


@qd.func
def func_pair_barrier(
    x: qd.types.matrix(4, 3),
    mollifier_threshold: float,
    d_hat: float,
    thickness: float,
    kappa: float,
    contact_info: ContactInfo,
    is_edge_edge: bool,
    is_assembly: qd.template(),
):
    """Compute the barrier energy (and gradient/PSD Hessian when `is_assembly`) of a PT or EE stencil."""
    flag, distance_sq, distance_sq_gradient = func_flagged_distance_sq(x, contact_info, is_edge_edge)
    is_active = distance_sq > thickness * thickness and distance_sq < (d_hat + thickness) * (d_hat + thickness)
    energy = gs.qd_float(0.0)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
    gap = gs.qd_float(0.0)
    if is_active:
        is_mollified = False
        cross_norm_sq = gs.qd_float(0.0)
        if is_edge_edge:
            cross_norm_sq = (x[1, :] - x[0, :]).cross(x[3, :] - x[2, :]).norm_sqr()
            is_mollified = cross_norm_sq < mollifier_threshold
        if is_mollified:
            energy = func_mollified_barrier(distance_sq, cross_norm_sq, mollifier_threshold, d_hat, thickness, kappa)
            if qd.static(is_assembly):
                gradient, hessian = func_mollified_barrier_gradient_hessian(
                    flag,
                    x[0, :],
                    x[1, :],
                    x[2, :],
                    x[3, :],
                    distance_sq,
                    distance_sq_gradient,
                    mollifier_threshold,
                    d_hat,
                    thickness,
                    kappa,
                    contact_info.projection_rank_tolerance[None],
                    contact_info.projection_eigen_tolerance[None],
                    contact_info.projection_max_sweeps[None],
                )
        else:
            energy, _, _ = func_barrier(distance_sq, d_hat, thickness, kappa)
            if qd.static(is_assembly):
                gradient, hessian = func_barrier_gradient_hessian(
                    distance_sq, distance_sq_gradient, d_hat, thickness, kappa, contact_info.hessian_clamp_ratio[None]
                )
        gap = (qd.sqrt(distance_sq) - thickness) / d_hat
    return flag, is_active, gap, energy, gradient, hessian


@qd.func
def func_flagged_friction_frame(flag: int, x_lagged: qd.types.matrix(4, 3), is_edge_edge: bool):
    """Compute the tangent basis and 4 vertex weights of a lagged friction stencil."""
    x1, x2, x3, x4 = x_lagged[0, :], x_lagged[1, :], x_lagged[2, :], x_lagged[3, :]
    n_active = qd.math.popcnt(flag)
    basis = qd.Matrix.zero(gs.qd_float, 3, 2)
    weights = qd.Vector.zero(gs.qd_float, 4)
    if n_active == 4:
        if is_edge_edge:
            basis, weights = func_edge_edge_friction_frame(x1, x2, x3, x4)
        else:
            basis, weights = func_point_triangle_friction_frame(x1, x2, x3, x4)
    else:
        i_v_point, i_v_lo, i_v_hi = 0, 1, 1
        if is_edge_edge:
            i_va = 0 if flag & 0x1 else 1
            i_vb = 2 if flag & 0x4 else 3
            is_point_on_a = (flag & 0x3) != 0x3
            i_v_point = i_va if is_point_on_a else i_vb
            i_v_lo = 2 if is_point_on_a else 0
            i_v_hi = i_v_lo + 1
            if n_active == 2:
                i_v_point = i_va
                i_v_lo = i_vb
        else:
            i_v_lo = 1 if flag & 0x2 else (2 if flag & 0x4 else 3)
            i_v_hi = 3 if flag & 0x8 else (2 if flag & 0x4 else 1)
        point = qd.select(i_v_point == 0, x1, qd.select(i_v_point == 1, x2, qd.select(i_v_point == 2, x3, x4)))
        v_lo = qd.select(i_v_lo == 0, x1, qd.select(i_v_lo == 1, x2, qd.select(i_v_lo == 2, x3, x4)))
        v_hi = qd.select(i_v_hi == 0, x1, qd.select(i_v_hi == 1, x2, qd.select(i_v_hi == 2, x3, x4)))
        if n_active == 3:
            basis_pe, weights_pe = func_point_edge_friction_frame(point, v_lo, v_hi)
            basis = basis_pe
            for k in qd.static(range(4)):
                weights[k] = qd.select(
                    k == i_v_point,
                    weights_pe[0],
                    qd.select(k == i_v_lo, weights_pe[1], qd.select(k == i_v_hi, weights_pe[2], 0.0)),
                )
        else:
            basis_pp, weights_pp = func_point_point_friction_frame(point, v_lo)
            basis = basis_pp
            for k in qd.static(range(4)):
                weights[k] = qd.select(k == i_v_point, weights_pp[0], qd.select(k == i_v_lo, weights_pp[1], 0.0))
    return basis, weights


@qd.data_oriented
class IPCContactModel:
    """Log-barrier and lagged friction of point-triangle (PT), edge-edge (EE), and point-halfplane contact stencils."""

    has_adhesion = False
    has_sticky_normals = False

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield the fixed-size Data structs owned by the model, none."""
        yield from ()

    def destroy(self) -> None:
        """Free the dynamically grown buffers of the model, none."""

    @qd.func
    def func_pair_terms(
        self,
        i_b: int,
        i_a_prim: int,
        i_b_prim: int,
        flag_lagged: int,
        normal_force: float,
        beta: float,
        contact_state: ContactState,
        contact_info: ContactInfo,
        is_assembly: qd.template(),
        is_edge_edge: bool,
        is_friction: bool,
    ):
        """Compute barrier or friction energy, gradient, and PSD Hessian of a single PT or EE pair.

        The friction of a lagged PT pair of nonzero adhesion intensity `beta` includes its adhesion, in a model with
        adhesion.
        """
        verts_idx, d_hat, thickness, area_weight, resistance, friction_mu = func_pair_parameters(
            i_a_prim, i_b_prim, contact_info, is_edge_edge
        )
        kappa_scale = func_kappa_scale(i_b, verts_idx, contact_state)
        x = func_stencil_positions(i_b, verts_idx, contact_state.vertices.pos)
        flag, is_active, gap = gs.qd_int(0), False, gs.qd_float(0.0)
        energy = gs.qd_float(0.0)
        gradient = qd.Vector.zero(gs.qd_float, 12)
        hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
        dt = contact_info.substep_dt[None]
        scale = dt * dt * area_weight
        if is_friction:
            x_lagged = func_stencil_positions(i_b, verts_idx, contact_state.vertices.pos_lagged)
            basis, weights = func_flagged_friction_frame(flag_lagged, x_lagged, is_edge_edge)
            eps_vh = contact_info.friction_eps_v[None] * contact_info.substep_dt[None]
            force = kappa_scale * normal_force
            energy = func_friction_energy(basis, weights, x - x_lagged, force, friction_mu, eps_vh)
            if qd.static(is_assembly):
                gradient, hessian = func_friction_gradient_hessian(
                    basis, weights, x - x_lagged, force, friction_mu, eps_vh
                )
            energy, gradient, hessian = scale * energy, scale * gradient, scale * hessian
            # The contact area of an adhesive pair is folded into its adhesion coefficients, unlike its friction
            if qd.static(self.has_adhesion):
                if not is_edge_edge and beta > 0.0:
                    energy_adhesion, gradient_adhesion, hessian_adhesion = self.func_adhesion_terms(
                        beta, verts_idx, x, x_lagged, basis, weights, d_hat, thickness, contact_info, is_assembly
                    )
                    energy = energy + energy_adhesion
                    gradient = gradient + gradient_adhesion
                    hessian = hessian + hessian_adhesion
        else:
            mollifier_threshold = gs.qd_float(0.0)
            if is_edge_edge:
                mollifier_threshold = (
                    contact_info.mollifier_ratio[None]
                    * contact_info.edges.rest_length_sq[i_a_prim]
                    * contact_info.edges.rest_length_sq[i_b_prim]
                )
            flag, is_active, gap, energy, gradient, hessian = func_pair_barrier(
                x,
                mollifier_threshold,
                d_hat,
                thickness,
                resistance * kappa_scale,
                contact_info,
                is_edge_edge,
                is_assembly,
            )
            energy, gradient, hessian = scale * energy, scale * gradient, scale * hessian
        return verts_idx, flag, is_active, gap, energy, gradient, hessian

    @qd.func
    def func_halfplanes_terms(
        self,
        i_v: int,
        i_b: int,
        contact_state: ContactState,
        contact_info: ContactInfo,
        is_assembly: qd.template(),
    ):
        """Compute barrier and friction terms of a vertex against all fixed scene halfplanes."""
        x = contact_state.vertices.pos[i_v, i_b]
        x_lagged = contact_state.vertices.pos_lagged[i_v, i_b]
        thickness = contact_info.vertices.thickness[i_v]
        d_hat = contact_info.vertices.d_hat[i_v]
        kappa_scale = contact_state.vertices_kappa.scale[i_v, i_b]
        i_e_v = contact_info.vertices.element_idx[i_v]
        eps_vh = contact_info.friction_eps_v[None] * contact_info.substep_dt[None]
        energy = gs.qd_float(0.0)
        gradient = qd.Vector.zero(gs.qd_float, 3)
        hessian = qd.Matrix.zero(gs.qd_float, 3, 3)
        for i_h in range(contact_state.halfplanes.pos.shape[0]):
            i_e_h = contact_info.halfplanes_element_idx[i_h]
            kappa = kappa_scale * contact_info.element_pairs.resistance[i_e_v, i_e_h]
            friction_mu = contact_info.element_pairs.friction_mu[i_e_v, i_e_h]
            normal = contact_state.halfplanes.normal[i_h, i_b]
            distance = normal.dot(x - contact_state.halfplanes.pos[i_h, i_b])
            if distance > thickness and distance < thickness + d_hat:
                barrier, _, _ = func_barrier(distance * distance, d_hat, thickness, kappa)
                energy = energy + barrier
                if qd.static(is_assembly):
                    gradient_pair, hessian_pair = func_point_halfplane_barrier_gradient_hessian(
                        distance, normal, d_hat, thickness, kappa
                    )
                    gradient = gradient + gradient_pair
                    hessian = hessian + hessian_pair
                    gap = (distance - thickness) / d_hat
                    qd.atomic_min(contact_state.vertices_kappa.frame_min_gap[i_v, i_b], gap)
                    qd.atomic_min(contact_state.vertices_kappa.iter_min_gap[i_v, i_b], gap)
            friction_force = contact_state.halfplanes.friction_force[i_v, i_h, i_b]
            if friction_force > 0.0:
                basis, weights = func_point_halfplane_friction_frame(normal)
                displacements = qd.Matrix.rows([x - x_lagged])
                force = kappa_scale * friction_force
                energy = energy + func_friction_energy(basis, weights, displacements, force, friction_mu, eps_vh)
                if qd.static(is_assembly):
                    gradient_pair, hessian_pair = func_friction_gradient_hessian(
                        basis, weights, displacements, force, friction_mu, eps_vh
                    )
                    gradient = gradient + gradient_pair
                    hessian = hessian + hessian_pair
        dt = contact_info.substep_dt[None]
        scale = dt * dt * contact_info.vertices.area_weight[i_v] * d_hat
        return scale * energy, scale * gradient, scale * hessian


# ------------------------------------------------------------------------------------
# ----------------------------- releasable cohesive contact --------------------------
# ------------------------------------------------------------------------------------


class AdhesionElementPairsInfo(Data, kind=DataKind.CONSTANT, shape=(CONTACT_ELEMENTS, CONTACT_ELEMENTS)):
    """Adhesion parameters of every ordered pair of contact elements, the point element first (see Adhesion)."""

    is_enabled: qd.Tensor = field(bool)
    c_n: qd.Tensor = field(float)
    c_t: qd.Tensor = field(float)
    retention: qd.Tensor = field(float)
    relaxation: qd.Tensor = field(float)
    growth: qd.Tensor = field(float)
    compression_saturation: qd.Tensor = field(float)
    beta0: qd.Tensor = field(float)
    rest_gap_ratio: qd.Tensor = field(float)
    sticky_mask: qd.Tensor = field(int)


class AdhesionInfo(Data, kind=DataKind.CONSTANT):
    """Adhesion parameters of the element pairs and scalar constants of the adhesion intensity table."""

    ttl: qd.Tensor = field(int, shape=())
    sticky_alignment_min: qd.Tensor = field(float, shape=())
    n_vertices: qd.Tensor = field(int, shape=())
    n_triangles: qd.Tensor = field(int, shape=())
    element_pairs: AdhesionElementPairsInfo


class AdhesionSlots(Data, kind=DataKind.SCRATCH, shape=(ADHESION_SLOTS,)):
    """Open-addressing table of the adhesion intensity of the PT pairs, keyed by environment, point and triangle.

    A slot holds the key `(i_b * n_vertices + i_v) * n_triangles + i_t` of its pair, EMPTY_KEY when free and
    TOMBSTONE_KEY once its pair expired, the probe of a key walking from its hash over the following slots until it
    meets the key or a free slot. The time to live of a pair counts down the substeps it may stay out of contact.
    """

    key: qd.Tensor = field(qd.i64, ndarray=True)
    beta: qd.Tensor = field(float, ndarray=True)
    ttl: qd.Tensor = field(int, ndarray=True)


class AdhesionStatus(Data, kind=DataKind.SCRATCH, shape=()):
    """Counts of the slots of the adhesion table and whether the last claim of slots overflowed it.

    `n_used` counts the slots holding a pair or an expired one, `n_live` those holding a pair.
    """

    n_used: qd.Tensor = field(int)
    n_live: qd.Tensor = field(int)
    is_overflow: qd.Tensor = field(bool)


@qd.func
def func_adhesion_key(i_b: int, i_v: int, i_t: int, adhesion_info: AdhesionInfo):
    """Return the key of the PT pair of a point and a triangle in an environment."""
    return (qd.cast(i_b, qd.i64) * adhesion_info.n_vertices[None] + i_v) * adhesion_info.n_triangles[None] + i_t


@qd.func
def func_adhesion_key_env(key: qd.i64, adhesion_info: AdhesionInfo) -> int:
    """Return the environment of the PT pair of a key (see func_adhesion_key)."""
    # The stride of an environment is widened before the product, which overflows 32 bits on large surfaces
    stride = qd.cast(adhesion_info.n_vertices[None], qd.i64) * adhesion_info.n_triangles[None]
    return qd.cast(key // stride, gs.qd_int)


@qd.func
def func_find_adhesion_slot(key: qd.i64, adhesion_slots: AdhesionSlots) -> int:
    """Return the slot of a key in the adhesion table, or -1 when absent."""
    EMPTY_KEY = qd.static(-1)
    capacity = adhesion_slots.key.shape[0]
    # A multiplicative hash spreads consecutive keys over the table, whose capacity is a power of two
    i_slot = qd.cast((key * 1540483477) >> 7, gs.qd_int) & (capacity - 1)
    i_found = -1
    for _ in range(capacity):
        slot_key = adhesion_slots.key[i_slot]
        if slot_key == key:
            i_found = i_slot
            break
        if slot_key == EMPTY_KEY:
            break
        i_slot = (i_slot + 1) & (capacity - 1)
    return i_found


@qd.func
def func_claim_adhesion_slot(key: qd.i64, adhesion_slots: AdhesionSlots, adhesion_status: AdhesionStatus) -> int:
    """Return the slot of a key in the adhesion table, claiming one when absent, or -1 when the table is full.

    A key absent from the table takes the first expired slot of its probe, or else the free slot ending it. A claim
    of a free slot filling more than half of the table flags it as overflowing, so that the host grows or compacts it
    before the probes lengthen. The caller fills a claimed slot.
    """
    EMPTY_KEY = qd.static(-1)
    TOMBSTONE_KEY = qd.static(-2)
    capacity = adhesion_slots.key.shape[0]
    i_found = -1
    is_full = False
    # The probe runs to the key or to the free slot ending it before claiming an expired slot, so that a key never
    # holds two slots. A claim losing its slot to another key probes again.
    for _attempt in range(capacity):
        i_slot = qd.cast((key * 1540483477) >> 7, gs.qd_int) & (capacity - 1)
        i_tombstone = -1
        i_empty = -1
        for _probe in range(capacity):
            slot_key = adhesion_slots.key[i_slot]
            if slot_key == key or slot_key == EMPTY_KEY:
                i_found = qd.select(slot_key == key, i_slot, -1)
                i_empty = qd.select(slot_key == key, -1, i_slot)
                break
            if slot_key == TOMBSTONE_KEY and i_tombstone < 0:
                i_tombstone = i_slot
            i_slot = (i_slot + 1) & (capacity - 1)
        if i_found < 0:
            i_claim = qd.select(i_tombstone >= 0, i_tombstone, i_empty)
            is_full = i_claim < 0
            if not is_full:
                key_free = qd.cast(qd.select(i_tombstone >= 0, TOMBSTONE_KEY, EMPTY_KEY), qd.i64)
                if qd.atomic_cas(adhesion_slots.key[i_claim], key_free, key) == key_free:
                    i_found = i_claim
                    qd.atomic_add(adhesion_status.n_live[()], 1)
                    # Quadrants evaluates both operands of 'and', so the count of used slots sits in its own branch
                    if i_tombstone < 0:
                        if qd.atomic_add(adhesion_status.n_used[()], 1) >= capacity // 2:
                            adhesion_status.is_overflow[()] = True
        if i_found >= 0 or is_full:
            break
    if i_found < 0:
        adhesion_status.is_overflow[()] = True
    return i_found


# FIXME: quadrants#1039 - the fastcache key misses the fields a data_oriented handler reads through its methods,
# so the kernels of the adhesion intensity table go without fastcache until the issue is fixed.
@qd.kernel
def kernel_init_adhesion_slots(adhesion_slots: AdhesionSlots, adhesion_status: AdhesionStatus):
    """Free every slot of an adhesion table."""
    EMPTY_KEY = qd.static(-1)
    for i_slot in range(adhesion_slots.key.shape[0]):
        adhesion_slots.key[i_slot] = EMPTY_KEY
    for _ in range(1):
        adhesion_status.n_used[()] = 0
        adhesion_status.n_live[()] = 0
        adhesion_status.is_overflow[()] = False


@qd.kernel
def kernel_rehash_adhesion_slots(
    keys_from: qd.types.ndarray(),
    betas_from: qd.types.ndarray(),
    ttls_from: qd.types.ndarray(),
    adhesion_slots: AdhesionSlots,
    adhesion_status: AdhesionStatus,
):
    """Insert the pairs held by the slots of an adhesion table into an empty one, which then holds them alone."""
    EMPTY_KEY = qd.static(-1)
    for i_slot in range(adhesion_slots.key.shape[0]):
        adhesion_slots.key[i_slot] = EMPTY_KEY
    for _ in range(1):
        adhesion_status.n_used[()] = 0
        adhesion_status.n_live[()] = 0
        adhesion_status.is_overflow[()] = False
    for i_slot_from in range(keys_from.shape[0]):
        key = keys_from[i_slot_from]
        if key >= 0:
            i_slot = func_claim_adhesion_slot(key, adhesion_slots, adhesion_status)
            adhesion_slots.beta[i_slot] = betas_from[i_slot_from]
            adhesion_slots.ttl[i_slot] = ttls_from[i_slot_from]


@qd.kernel
def kernel_clear_adhesion_envs(
    envs_mask: qd.types.ndarray(),
    adhesion_slots: AdhesionSlots,
    adhesion_status: AdhesionStatus,
    adhesion_info: AdhesionInfo,
):
    """Expire the adhesion intensities of the pairs of the selected environments.

    A table left without any pair, as after the reset of every environment, frees its expired slots too.
    """
    EMPTY_KEY = qd.static(-1)
    TOMBSTONE_KEY = qd.static(-2)
    for i_slot in range(adhesion_slots.key.shape[0]):
        key = adhesion_slots.key[i_slot]
        if key >= 0:
            i_b = func_adhesion_key_env(key, adhesion_info)
            if envs_mask[i_b]:
                adhesion_slots.key[i_slot] = TOMBSTONE_KEY
                qd.atomic_sub(adhesion_status.n_live[()], 1)
    for i_slot in range(adhesion_slots.key.shape[0]):
        if adhesion_status.n_live[()] == 0:
            adhesion_slots.key[i_slot] = EMPTY_KEY
    for _ in range(1):
        if adhesion_status.n_live[()] == 0:
            adhesion_status.n_used[()] = 0


@qd.data_oriented
class RCCAdhesiveContactModel(IPCContactModel):
    """Log-barrier and lagged friction of contact stencils, with releasable cohesive contact (RCC) adhesion.

    The PT pairs frozen when a substep opens carry an adhesion intensity, read from a table of the intensities of the
    pairs of the previous substeps, the intensity of the elements entering contact otherwise, and forced to zero where
    the sticky faces of the pair are not engaged. It adds the normal and tangential adhesion springs of the pair to its
    friction, then evolves with the state of the pair at the end of the substep.
    """

    has_adhesion = True

    def __init__(
        self, n_envs: int, n_vertices: int, n_triangles: int, element_pairs: tuple[tuple[ContactPair, ...], ...]
    ) -> None:
        self.adhesion_info = AdhesionInfo(
            sizes={CONTACT_ELEMENTS: len(element_pairs)},
            values={
                "ttl": ADHESION_TTL,
                "sticky_alignment_min": 0.1,
                "n_vertices": n_vertices,
                "n_triangles": n_triangles,
            },
        )
        adhesions = [[pair.adhesion for pair in row] for row in element_pairs]
        # A pair without adhesion is never read, its parameters filled with zeros and its faces all sticky
        params = np.zeros((len(element_pairs), len(element_pairs), 8), dtype=gs.np_float)
        sticky_masks = np.full((len(element_pairs), len(element_pairs)), 0xF, dtype=gs.np_int)
        for i, row in enumerate(adhesions):
            for j, adhesion in enumerate(row):
                if adhesion is not None:
                    params[i, j] = (
                        adhesion.Cn,
                        adhesion.Ct,
                        adhesion.W,
                        adhesion.eta,
                        adhesion.bonding_rate,
                        adhesion.p0,
                        adhesion.beta0,
                        adhesion.rest_gap_ratio,
                    )
                    sticky_masks[i, j] = adhesion.sticky_mask
        element_pairs_info = self.adhesion_info.element_pairs
        for k, array in enumerate(
            (
                element_pairs_info.c_n,
                element_pairs_info.c_t,
                element_pairs_info.retention,
                element_pairs_info.relaxation,
                element_pairs_info.growth,
                element_pairs_info.compression_saturation,
                element_pairs_info.beta0,
                element_pairs_info.rest_gap_ratio,
            )
        ):
            array.from_numpy(params[..., k])
        element_pairs_info.is_enabled.from_numpy(
            np.array([[adhesion is not None for adhesion in row] for row in adhesions])
        )
        element_pairs_info.sticky_mask.from_numpy(sticky_masks)
        self.has_sticky_normals = bool((sticky_masks != 0xF).any())
        self.adhesion_status = AdhesionStatus()
        self.adhesion_slots: AdhesionSlots | None = None
        # FIXME: quadrants#1074 - keep retired Data structs alive with freed arrays until destroy()
        self._retired: list[Data] = []
        self._alloc_slots(INIT_ADHESION_SLOTS_PER_ENV * n_envs)

    def _alloc_slots(self, capacity: int) -> None:
        adhesion_slots = AdhesionSlots(sizes={ADHESION_SLOTS: 1 << (capacity - 1).bit_length()})
        if self.adhesion_slots is None:
            kernel_init_adhesion_slots(adhesion_slots, self.adhesion_status)
        else:
            slots = self.adhesion_slots
            kernel_rehash_adhesion_slots(slots.key, slots.beta, slots.ttl, adhesion_slots, self.adhesion_status)
            for _, array in iter_state_arrays(slots):
                qd_destroy_data(array)
            self._retired.append(slots)
        self.adhesion_slots = adhesion_slots

    def grow(self) -> bool:
        """Resize the adhesion table if the last claim of slots overflowed it, and tell whether it did.

        The capacity follows the pairs the table holds, four slots per pair at least, so that a table filled by expired
        pairs drops them at equal capacity.
        """
        is_overflow = bool(qd_to_numpy(self.adhesion_status.is_overflow))
        if is_overflow:
            n_live = int(qd_to_numpy(self.adhesion_status.n_live))
            self._alloc_slots(max(self.adhesion_slots.key.shape[0], 4 * n_live))
        return is_overflow

    def clear_envs(self, envs_mask) -> None:
        """Forget the adhesion intensities of the pairs of the selected environments."""
        kernel_clear_adhesion_envs(envs_mask, self.adhesion_slots, self.adhesion_status, self.adhesion_info)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the model (freed by Simulator.destroy)."""
        yield from iter_data(self, "adhesion_info")
        yield from iter_data(self, "adhesion_status")

    def destroy(self) -> None:
        """Free the adhesion table and clear retired struct references."""
        for _, array in iter_state_arrays(self.adhesion_slots):
            qd_destroy_data(array)
        self._retired.clear()

    @qd.func
    def func_lagged_beta(
        self,
        i_b: int,
        i_t: int,
        verts_idx: qd.types.vector(4, qd.i32),
        x_lagged: qd.types.matrix(4, 3),
        contact_state: ContactState,
        contact_info: ContactInfo,
    ) -> float:
        """Return the adhesion intensity of a PT pair over the substep, zero where its sticky faces are not engaged.

        The intensity is the one the pair ended the previous substep with, or that of the elements entering contact
        for a pair absent from the table. The sticky faces are those of the lagged positions and normals.
        """
        i_v = verts_idx[0]
        i_v_t = verts_idx[1]
        i_e_p = contact_info.vertices.element_idx[i_v]
        i_e_t = contact_info.vertices.element_idx[i_v_t]
        normal_p = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(self.has_sticky_normals):
            normal_p = contact_state.vertices_normal.normal[i_v, i_b]
        is_sticky = func_is_sticky_side(
            self.adhesion_info.element_pairs.sticky_mask[i_e_p, i_e_t],
            x_lagged[0, :],
            x_lagged[1, :],
            x_lagged[2, :],
            x_lagged[3, :],
            normal_p,
            self.adhesion_info.sticky_alignment_min[None],
        )
        beta = gs.qd_float(0.0)
        if self.adhesion_info.element_pairs.is_enabled[i_e_p, i_e_t] and is_sticky:
            i_slot = func_find_adhesion_slot(func_adhesion_key(i_b, i_v, i_t, self.adhesion_info), self.adhesion_slots)
            beta = self.adhesion_info.element_pairs.beta0[i_e_p, i_e_t]
            if i_slot >= 0:
                beta = self.adhesion_slots.beta[i_slot]
        return beta

    @qd.func
    def func_adhesion_terms(
        self,
        beta: float,
        verts_idx: qd.types.vector(4, qd.i32),
        x: qd.types.matrix(4, 3),
        x_lagged: qd.types.matrix(4, 3),
        basis: qd.types.matrix(3, 2),
        weights: qd.types.vector(4),
        d_hat: float,
        thickness: float,
        contact_info: ContactInfo,
        is_assembly: qd.template(),
    ):
        """Compute the normal and tangential adhesion energy, gradient and Hessian of a lagged PT pair.

        The normal spring acts along the distance of the closest features of the stencil, the tangential one on the
        slip of the lagged friction frame given by `basis` and `weights`.
        """
        i_v = verts_idx[0]
        i_v_t = verts_idx[1]
        i_e_p = contact_info.vertices.element_idx[i_v]
        i_e_t = contact_info.vertices.element_idx[i_v_t]
        c_n = self.adhesion_info.element_pairs.c_n[i_e_p, i_e_t]
        c_t = self.adhesion_info.element_pairs.c_t[i_e_p, i_e_t]
        rest_gap = thickness + self.adhesion_info.element_pairs.rest_gap_ratio[i_e_p, i_e_t] * d_hat
        dt = contact_info.substep_dt[None]
        _flag, distance_sq, distance_sq_gradient = func_flagged_distance_sq(x, contact_info, is_edge_edge=False)
        displacements = x - x_lagged
        energy = func_adhesion_normal_energy(distance_sq, beta, rest_gap, d_hat, c_n, dt)
        energy = energy + func_adhesion_tangential_energy(basis, weights, displacements, beta, d_hat, c_t, dt)
        gradient = qd.Vector.zero(gs.qd_float, 12)
        hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
        if qd.static(is_assembly):
            gradient_n, hessian_n = func_adhesion_normal_gradient_hessian(
                distance_sq, distance_sq_gradient, beta, rest_gap, d_hat, c_n, dt
            )
            gradient_t, hessian_t = func_adhesion_tangential_gradient_hessian(
                basis, weights, displacements, beta, d_hat, c_t, dt
            )
            gradient = gradient_n + gradient_t
            hessian = hessian_n + hessian_t
        return energy, gradient, hessian

    @qd.func(requires_top_level=True)
    def func_evolve(
        self, lagged_pairs: LaggedPairs, contact_state: ContactState, contact_info: ContactInfo, errno: qd.Tensor
    ):
        """Evolve the adhesion intensity of the adhesive lagged PT pairs with their state at the end of the substep.

        Every adhesive pair claims its slot of the table first. When a claim overflows the table, the evolution stops
        there, the host growing the table and running the evolution again, whose claims then find their slots. The
        time to live of every pair counts down, that of the pairs in contact resets, and the pairs whose time expired
        leave the table. A pair whose sticky faces are not engaged at the end of the substep falls to zero intensity.
        """
        TOMBSTONE_KEY = qd.static(-2)
        for _ in range(1):
            self.adhesion_status.is_overflow[()] = False
        for i_pair in range(qd.min(lagged_pairs.n_pairs[0], lagged_pairs.pt_idx.shape[0])):
            pair = lagged_pairs.pt_idx[i_pair]
            i_b, i_v, i_t = pair[0], pair[1], pair[2]
            tri = contact_info.triangles.verts_idx[i_t]
            i_v_t = tri[0]
            i_e_p = contact_info.vertices.element_idx[i_v]
            i_e_t = contact_info.vertices.element_idx[i_v_t]
            if errno[i_b] == 0 and self.adhesion_info.element_pairs.is_enabled[i_e_p, i_e_t]:
                key = func_adhesion_key(i_b, i_v, i_t, self.adhesion_info)
                func_claim_adhesion_slot(key, self.adhesion_slots, self.adhesion_status)
        for i_slot in range(self.adhesion_slots.key.shape[0]):
            key = self.adhesion_slots.key[i_slot]
            if not self.adhesion_status.is_overflow[()] and key >= 0:
                # The pairs of an environment whose solve failed keep their state until the environment resets
                i_b = func_adhesion_key_env(key, self.adhesion_info)
                if errno[i_b] == 0:
                    self.adhesion_slots.ttl[i_slot] = self.adhesion_slots.ttl[i_slot] - 1
        for i_pair in range(qd.min(lagged_pairs.n_pairs[0], lagged_pairs.pt_idx.shape[0])):
            pair = lagged_pairs.pt_idx[i_pair]
            i_b, i_v, i_t = pair[0], pair[1], pair[2]
            tri = contact_info.triangles.verts_idx[i_t]
            i_v_t = tri[0]
            i_e_p = contact_info.vertices.element_idx[i_v]
            i_e_t = contact_info.vertices.element_idx[i_v_t]
            if (
                not self.adhesion_status.is_overflow[()]
                and errno[i_b] == 0
                and self.adhesion_info.element_pairs.is_enabled[i_e_p, i_e_t]
            ):
                verts_idx, d_hat, thickness, _, resistance, _ = func_pair_parameters(
                    i_v, i_t, contact_info, is_edge_edge=False
                )
                x = func_stencil_positions(i_b, verts_idx, contact_state.vertices.pos)
                normal_p = qd.Vector.zero(gs.qd_float, 3)
                if qd.static(self.has_sticky_normals):
                    normal_p = contact_state.vertices_normal.normal[i_v, i_b]
                is_sticky = func_is_sticky_side(
                    self.adhesion_info.element_pairs.sticky_mask[i_e_p, i_e_t],
                    x[0, :],
                    x[1, :],
                    x[2, :],
                    x[3, :],
                    normal_p,
                    self.adhesion_info.sticky_alignment_min[None],
                )
                beta_next = gs.qd_float(0.0)
                is_finite = True
                if is_sticky:
                    beta = lagged_pairs.pt_beta[i_pair]
                    x_lagged = func_stencil_positions(i_b, verts_idx, contact_state.vertices.pos_lagged)
                    basis, weights = func_flagged_friction_frame(
                        lagged_pairs.pt_flag[i_pair], x_lagged, is_edge_edge=False
                    )
                    slip = basis.transpose() @ ((x - x_lagged).transpose() @ weights)
                    _flag, distance_sq, _ = func_flagged_distance_sq(x, contact_info, is_edge_edge=False)
                    kappa = resistance * func_kappa_scale(i_b, verts_idx, contact_state)
                    distance_mid = thickness + 0.5 * d_hat
                    # The derivative of the barrier at the distance of the pair and at the middle of the contact band,
                    # zero outside of the band where the barrier vanishes
                    barrier_d_energy = gs.qd_float(0.0)
                    barrier_d_energy_mid = gs.qd_float(0.0)
                    for i_point in range(2):
                        distance_sq_point = qd.select(i_point == 0, distance_sq, distance_mid * distance_mid)
                        d_energy = gs.qd_float(0.0)
                        if distance_sq_point > thickness * thickness and distance_sq_point < (d_hat + thickness) ** 2:
                            _, d_energy, _ = func_barrier(distance_sq_point, d_hat, thickness, kappa)
                        if i_point == 0:
                            barrier_d_energy = d_energy
                        else:
                            barrier_d_energy_mid = d_energy
                    rate = func_adhesion_beta_rate(
                        qd.sqrt(distance_sq),
                        slip.norm_sqr(),
                        beta,
                        thickness + self.adhesion_info.element_pairs.rest_gap_ratio[i_e_p, i_e_t] * d_hat,
                        distance_mid,
                        barrier_d_energy,
                        barrier_d_energy_mid,
                        d_hat,
                        self.adhesion_info.element_pairs.c_n[i_e_p, i_e_t],
                        self.adhesion_info.element_pairs.c_t[i_e_p, i_e_t],
                        self.adhesion_info.element_pairs.retention[i_e_p, i_e_t],
                        self.adhesion_info.element_pairs.relaxation[i_e_p, i_e_t],
                        self.adhesion_info.element_pairs.growth[i_e_p, i_e_t],
                        self.adhesion_info.element_pairs.compression_saturation[i_e_p, i_e_t],
                    )
                    # A non-finite rate makes the trial intensity non-finite, which the clamp would hide
                    beta_trial = beta + contact_info.substep_dt[None] * rate
                    is_finite = qd_isfinite(beta_trial)
                    if is_finite:
                        beta_next = qd.math.clamp(beta_trial, 0.0, 1.0)
                    else:
                        qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.NON_FINITE_ADHESION_INTENSITY))
                if is_finite:
                    i_slot = func_find_adhesion_slot(
                        func_adhesion_key(i_b, i_v, i_t, self.adhesion_info), self.adhesion_slots
                    )
                    self.adhesion_slots.beta[i_slot] = beta_next
                    self.adhesion_slots.ttl[i_slot] = self.adhesion_info.ttl[None]
        for i_slot in range(self.adhesion_slots.key.shape[0]):
            if (
                not self.adhesion_status.is_overflow[()]
                and self.adhesion_slots.key[i_slot] >= 0
                and self.adhesion_slots.ttl[i_slot] <= 0
            ):
                self.adhesion_slots.key[i_slot] = TOMBSTONE_KEY
                qd.atomic_sub(self.adhesion_status.n_live[()], 1)
