"""Releasable cohesive contact (RCC) adhesion of an Incremental Potential Contact (IPC) pair.

An adhesive pair carries an intensity beta in [0, 1], from disengaged to fully engaged, frozen during the Newton solve of
a time step. It adds to the total potential a normal spring of rest length d* (the rest gap, inside the contact band of
the barrier) and a tangential spring on the slip u = T^T sum_k w_k dx_k of the lagged friction frame (see friction.py):
    E = dt^2 beta^2 (C_n / (2 d_hat) (d - d*)^2 + C_t / d_hat |u|^2),
C_n and C_t being the normal and tangential adhesion coefficients of the pair, in newtons, and d_hat the activation
distance of the barrier. After the solve, beta evolves explicitly, growing under compression and decaying when the
opening and the slip exceed a retention threshold (see func_adhesion_beta_rate). A single-sided adhesive only sticks
on the faces its pair mask allows (see func_is_sticky_side).
"""

import quadrants as qd

import genesis as gs


@qd.func
def func_adhesion_normal_energy(
    distance_sq: float, beta: float, rest_gap: float, d_hat: float, c_n: float, dt: float
) -> float:
    """Compute the normal adhesion energy dt^2 C_n / (2 d_hat) beta^2 (d - d*)^2 of a pair at squared distance D = d^2.

    'rest_gap' is the rest gap d* of the pair, 'd_hat' the activation distance of the barrier, 'c_n' the normal
    adhesion coefficient and 'dt' the time step.
    """
    stretch = qd.sqrt(distance_sq) - rest_gap
    return dt * dt * c_n / (2.0 * d_hat) * beta * beta * stretch * stretch


@qd.func
def func_adhesion_normal_gradient_hessian(
    distance_sq: float, distance_sq_gradient, beta: float, rest_gap: float, d_hat: float, c_n: float, dt: float
):
    """Compute the gradient and the positive semi-definite Hessian of the normal adhesion energy over the stencil.

    The arguments are those of func_adhesion_normal_energy, 'distance_sq_gradient' being the gradient of the squared
    distance over the stencil, of any size. The Hessian is the exact second derivative along the unsquared distance,
    the rank-one outer product of the gradient of the squared distance, the curvature of the distance itself being
    left out. Returns the gradient vector and the Hessian matrix.
    """
    stiffness = dt * dt * c_n / (2.0 * d_hat) * beta * beta
    gradient = (stiffness * (1.0 - rest_gap / qd.sqrt(distance_sq))) * distance_sq_gradient
    hessian = (stiffness / (2.0 * distance_sq)) * distance_sq_gradient.outer_product(distance_sq_gradient)
    return gradient, hessian


@qd.func
def func_adhesion_tangential_energy(
    basis: qd.types.matrix(3, 2), weights, displacements, beta: float, d_hat: float, c_t: float, dt: float
) -> float:
    """Compute the tangential adhesion energy dt^2 C_t / d_hat beta^2 |u|^2 of a stencil over the time step.

    'basis' and 'weights' come from the lagged friction frame of the stencil (see friction.py), 'displacements' holds
    the displacements of its vertices from their lagged positions as rows, 'd_hat' is the activation distance of the
    barrier, 'c_t' the tangential adhesion coefficient and 'dt' the time step.
    """
    slip = basis.transpose() @ (displacements.transpose() @ weights)
    return dt * dt * c_t / d_hat * beta * beta * slip.norm_sqr()


@qd.func
def func_adhesion_tangential_gradient_hessian(
    basis: qd.types.matrix(3, 2), weights, displacements, beta: float, d_hat: float, c_t: float, dt: float
):
    """Compute the gradient and the Hessian of the tangential adhesion energy of a stencil.

    The arguments are those of func_adhesion_tangential_energy. The slip is linear in the vertex positions, through the
    Jacobian J = [w_0 T^T ... w_{n-1} T^T], so the gradient is 2 k J^T u and the Hessian 2 k J^T J, positive
    semi-definite, k being the stiffness dt^2 C_t / d_hat beta^2. Returns the gradient vector and the Hessian matrix
    over the stencil.
    """
    N_VERTS = qd.static(weights.n)
    stiffness = dt * dt * c_t / d_hat * beta * beta
    jacobian = qd.Matrix.zero(gs.qd_float, 2, 3 * N_VERTS)
    for i_v in qd.static(range(N_VERTS)):
        jacobian[:, 3 * i_v : 3 * i_v + 3] = weights[i_v] * basis.transpose()
    slip = basis.transpose() @ (displacements.transpose() @ weights)
    gradient = (2.0 * stiffness) * (jacobian.transpose() @ slip)
    hessian = (2.0 * stiffness) * (jacobian.transpose() @ jacobian)
    return gradient, hessian


@qd.func
def func_adhesion_beta_rate(
    distance: float,
    slip_sq: float,
    beta: float,
    rest_gap: float,
    distance_mid: float,
    barrier_d_energy: float,
    barrier_d_energy_mid: float,
    d_hat: float,
    c_n: float,
    c_t: float,
    retention: float,
    relaxation: float,
    growth: float,
    compression_saturation: float,
) -> float:
    """Compute the rate of change of the adhesion intensity of a pair after the solve of a time step.

    With the opening a_n = 4 ((d - d*) / d_hat)^2 and the slip a_t = 4 (C_t / C_n) |u|^2 / d_hat^2, the rate is
        (10 / eta) [W - beta (a_n + a_t)]_-                                  if p < 0,
        (100 gamma / p_b) [p - beta p_0]_+ + (10 / eta) [W - beta a_t]_-     if p >= 0,
    where [z]_+ = max(z, 0), [z]_- = min(z, 0) and p = -2 d d_hat b'(d^2) - (C_n / d_hat) beta^2 (d - d*) is the
    compression of the pair, the push of the barrier b against the pull of the normal adhesion. The compression of the
    barrier alone p_b = -2 d_b d_hat b'(d_b^2) at the middle d_b of the contact band normalizes the growth, which is zero
    when p_b is zero.

    'distance' is the distance d of the pair and 'slip_sq' the squared norm of its slip u over the time step (see
    func_adhesion_tangential_energy), 'beta' its adhesion intensity at the start of the step and 'rest_gap' its rest gap
    d*. 'distance_mid' is the middle d_b of the contact band, the contact thickness of the pair plus d_hat / 2.
    'barrier_d_energy' and 'barrier_d_energy_mid' are the derivatives of the barrier of the pair with respect to the
    squared distance at d and d_b (see func_barrier). 'retention' W is the opening and slip that an engaged pair
    sustains without decaying, 'relaxation' eta the time scale of the decay, 'growth' gamma the rate of engagement
    under compression and 'compression_saturation' p_0 the compression per unit intensity below which it stops.
    """
    stretch = distance - rest_gap
    opening = 4.0 * (stretch / d_hat) * (stretch / d_hat)
    sliding = 4.0 * (c_t / c_n) * slip_sq / (d_hat * d_hat)
    compression = -2.0 * distance * d_hat * barrier_d_energy - (c_n / d_hat) * beta * beta * stretch
    compression_mid = -2.0 * distance_mid * d_hat * barrier_d_energy_mid
    rate = gs.qd_float(0.0)
    if compression < 0.0:
        rate = (10.0 / relaxation) * qd.min(retention - beta * (opening + sliding), 0.0)
    else:
        rate = (10.0 / relaxation) * qd.min(retention - beta * sliding, 0.0)
        if compression_mid > 0.0:
            rate = rate + (100.0 * growth / compression_mid) * qd.max(compression - beta * compression_saturation, 0.0)
    return rate


@qd.func
def func_is_sticky_side(
    mask: int,
    p: qd.types.vector(3),
    t1: qd.types.vector(3),
    t2: qd.types.vector(3),
    t3: qd.types.vector(3),
    normal_p: qd.types.vector(3),
    alignment_min: float,
) -> bool:
    """Tell whether the sticky mask of a point-triangle pair allows adhesion on the faces the pair engages.

    A face is positive when the counter-clockwise order of its vertices points toward it. The engaged face of the
    triangle is the side of its plane the point lies on, and the engaged face of the point is the one of its unit vertex
    normal 'normal_p' facing the triangle. Bit k of the 4-bit 'mask' allows case k of the engaged faces (point, triangle)
    in the order (+, +), (+, -), (-, +), (-, -), all four bits allowing every case without looking at the geometry. A
    point on the plane of the triangle, or a triangle of zero area, engages no face and gets no adhesion. When the
    normal of the point is zero or makes with the plane of the triangle an angle whose sine is at most 'alignment_min',
    its engaged face is indeterminate, and the mask must allow both faces of the point.
    """
    ALL_SIDES_MASK = qd.static(0xF)
    is_sticky = True
    if (mask & ALL_SIDES_MASK) != ALL_SIDES_MASK:
        # Only signs enter the case index, so the normal of the triangle stays unnormalized
        normal = (t2 - t1).cross(t3 - t1)
        height = (p - t1).dot(normal)
        is_sticky = False
        if qd.abs(height) > 0.0:
            alignment = normal_p.dot(normal)
            i_side_t = qd.select(height < 0.0, 1, 0)
            # The engaged face of a point seen edge-on flips with rounding, so the verdict must hold for both of them
            if qd.abs(alignment) <= alignment_min * normal.norm():
                is_sticky = ((mask >> i_side_t) & (mask >> (2 + i_side_t)) & 1) == 1
            else:
                i_side_p = qd.select(height * alignment > 0.0, 1, 0)
                is_sticky = ((mask >> (2 * i_side_p + i_side_t)) & 1) == 1
    return is_sticky


@qd.func
def func_vertex_normal(normal_sum: qd.types.vector(3), normal_norm_sum: float, norm_ratio_min: float):
    """Compute the unit normal of a vertex from the sum of the unnormalized normals of its adjacent faces.

    'normal_norm_sum' is the sum of the norms of these face normals. Weighting each face normal by its norm weights it
    by the area of its face. The normal is zero when the norm of the sum is at most 'norm_ratio_min' times the sum of
    the norms, the faces of a crease or a spike cancelling out to a direction made of rounding errors.
    """
    normal = qd.Vector.zero(gs.qd_float, 3)
    norm = normal_sum.norm()
    if norm > norm_ratio_min * normal_norm_sum:
        normal = normal_sum / norm
    return normal
