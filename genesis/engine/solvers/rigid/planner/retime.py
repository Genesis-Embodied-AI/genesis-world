import torch

import genesis as gs

# Peak worst-case L1 workspace deviation budget of the parabolic corner blends, in meters
_BLEND_DEV_MAX = 1.5e-2


def retime_trajectory(qpos_knots, vel_limit, acc_limit, dofs_reach, num_waypoints, scene_dt, seg_arc=None):
    """Time-parametrize and resample a batched knot polyline with constant-speed profiling and corner blends.

    Follows the certified piecewise-linear knot polyline with uniform-acceleration segments respecting per-degree of
    freedom (DOF) velocity and acceleration limits, cruising at constant rigid-body earth-mover (mass-weighted
    kinetic-energy) speed when segment transport distances are supplied, and smoothing interior direction changes with
    non-overlapping parabolic blends bounded in workspace deviation.

    Parameters
    ----------
    qpos_knots : torch.Tensor
        Certified knot positions of shape [B, W, n_qs].
    vel_limit : torch.Tensor
        Per-DOF maximum absolute velocity of shape [n_qs] or [B, n_qs] (infinite entries are unbounded).
    acc_limit : torch.Tensor
        Per-DOF maximum absolute acceleration of shape [n_qs] or [B, n_qs] (infinite entries are unbounded).
    dofs_reach : torch.Tensor
        Per-DOF workspace reach bounds of shape [n_qs], weighting joint deviation into meters.
    num_waypoints : int | None
        Requested output waypoint count, or None to sample at scene_dt spacing.
    scene_dt : float
        Output spacing in seconds when num_waypoints is None.
    seg_arc : torch.Tensor | None, optional
        Per-segment rigid-body earth-mover transport distances in meters of shape [B, W - 1]. If None, falls back to
        velocity-normalized L2 joint arc length. Defaults to None.

    Returns
    -------
    qpos : torch.Tensor
        Waypoint positions of shape [B, N, n_qs].
    dofs_vel : torch.Tensor
        Waypoint velocities of shape [B, N, n_qs].
    dofs_acc : torch.Tensor
        Waypoint accelerations of shape [B, N, n_qs].
    dt : torch.Tensor
        Per-environment waypoint spacing in seconds of shape [B].
    """
    B, W, n_qs = qpos_knots.shape
    if vel_limit.ndim == 2:
        vel_limit = vel_limit[:, None, :]
    if acc_limit.ndim == 2:
        acc_limit = acc_limit[:, None, :]
    steps = qpos_knots.diff(dim=1)
    is_step_nonzero = steps.abs().amax(dim=-1) > gs.EPS

    if seg_arc is not None:
        is_moving = is_step_nonzero & (seg_arc > gs.EPS)
        arc = torch.where(is_moving, seg_arc, torch.zeros_like(seg_arc))
    else:
        steps_norm = torch.where(vel_limit.isfinite(), steps / vel_limit, torch.zeros_like(steps))
        arc = steps_norm.norm(dim=-1)
        is_moving = is_step_nonzero & (arc > gs.EPS)

    arc_safe = arc.clamp(min=gs.EPS)
    direction = torch.where(is_moving[..., None], steps / arc_safe[..., None], torch.zeros_like(steps))

    vel_ratio = torch.where(vel_limit.isfinite(), direction.abs() / vel_limit, torch.zeros_like(direction))
    v_cap = torch.where(is_moving, 1.0 / vel_ratio.amax(dim=-1).clamp(min=gs.EPS), torch.full_like(arc, torch.inf))
    acc_ratio = torch.where(acc_limit.isfinite(), direction.abs() / acc_limit, torch.zeros_like(direction))
    a_step = 1.0 / acc_ratio.amax(dim=-1).clamp(min=gs.EPS)

    ddir = (direction[:, 1:] - direction[:, :-1]).abs()
    is_both_moving = is_moving[:, :-1] & is_moving[:, 1:]
    r_acc_raw = torch.where(acc_limit.isfinite(), ddir / acc_limit, torch.zeros_like(ddir)).amax(dim=-1)
    has_bend = is_both_moving & (r_acc_raw > gs.EPS)

    # Split acceleration budget 50/50 between linear ramps and parabolic corner blends wherever a bend is active so
    # the summed acceleration |a_lin + a_blend| respects acc_limit.
    r_acc = 2.0 * r_acc_raw
    seg_blended = torch.zeros_like(is_moving)
    seg_blended[:, :-1] = seg_blended[:, :-1] | has_bend
    seg_blended[:, 1:] = seg_blended[:, 1:] | has_bend
    a_lin = torch.where(seg_blended, 0.5 * a_step, a_step)

    r_dev = (ddir * dofs_reach).sum(dim=-1)
    arc_min = torch.minimum(arc[:, :-1], arc[:, 1:])
    v_curv = (arc_min / r_acc.clamp(min=gs.EPS)).sqrt()
    v_dev = (8.0 * _BLEND_DEV_MAX / (r_acc * r_dev).clamp(min=gs.EPS)).sqrt()
    v_corner = torch.minimum(v_curv, v_dev)

    # Compute one flat cruise speed per environment equal to the harmonic average of velocity- and corner-feasible
    # speeds over moving segments so curved sections do not produce a mid-trajectory velocity surge.
    v_feas = torch.full((B, W), torch.inf, dtype=gs.tc_float, device=gs.device)
    v_feas[:, 1:] = torch.minimum(v_feas[:, 1:], v_cap)
    v_feas[:, :-1] = torch.minimum(v_feas[:, :-1], v_cap)
    v_feas[:, 1:-1] = torch.where(is_both_moving, torch.minimum(v_feas[:, 1:-1], v_corner), v_feas[:, 1:-1])
    v_seg_feas = torch.minimum(v_feas[:, :-1], v_feas[:, 1:])
    dt_feas = torch.where(is_moving, arc / v_seg_feas.clamp(min=gs.EPS), torch.zeros_like(arc))
    v_cruise = arc.sum(dim=-1, keepdim=True) / dt_feas.sum(dim=-1, keepdim=True).clamp(min=gs.EPS)

    v_node = torch.minimum(v_feas, v_cruise)
    # Guarantee v_node * r_acc <= arc_min / v_cruise <= min(dt_prev, dt_next) at every bent knot
    v_curv_tight = arc_min / (v_cruise * r_acc).clamp(min=gs.EPS)
    v_node[:, 1:-1] = torch.where(has_bend, torch.minimum(v_node[:, 1:-1], v_curv_tight), v_node[:, 1:-1])
    v_node[:, 0] = 0.0
    v_node[:, -1] = 0.0

    # Forward-backward pass enforcing v_next^2 <= v^2 + 2 a s along every segment from rest to rest
    accel_sq = 2.0 * a_lin * arc
    v_sq = v_node.square()
    for i_seg in range(W - 1):
        v_sq[:, i_seg + 1] = torch.minimum(v_sq[:, i_seg + 1], v_sq[:, i_seg] + accel_sq[:, i_seg])
    for i_seg in range(W - 2, -1, -1):
        v_sq[:, i_seg] = torch.minimum(v_sq[:, i_seg], v_sq[:, i_seg + 1] + accel_sq[:, i_seg])
    v_node = v_sq.sqrt()

    v_pair = (v_node[:, :-1] + v_node[:, 1:]).clamp(min=gs.EPS)
    dt_step = torch.where(is_moving, 2.0 * arc / v_pair, torch.zeros_like(arc))
    t_knots = torch.zeros(B, W, dtype=gs.tc_float, device=gs.device)
    t_knots[:, 1:] = dt_step.cumsum(dim=1)
    duration = t_knots[:, -1]

    # Spread each corner blend across the widest non-overlapping window within _BLEND_DEV_MAX to minimize corner accel.
    t_seg = torch.minimum(dt_step[:, :-1], dt_step[:, 1:])
    t_dev = 8.0 * _BLEND_DEV_MAX / (v_node[:, 1:-1] * r_dev).clamp(min=gs.EPS)
    t_blend = torch.zeros(B, W, dtype=gs.tc_float, device=gs.device)
    t_blend[:, 1:-1] = torch.where(has_bend, torch.minimum(t_seg, t_dev), torch.zeros_like(t_seg))
    dv_node = torch.zeros(B, W, n_qs, dtype=gs.tc_float, device=gs.device)
    dv_node[:, 1:-1] = (direction[:, 1:] - direction[:, :-1]) * v_node[:, 1:-1, None]

    if num_waypoints is None:
        n_out = max(int(torch.ceil(duration.max() / scene_dt).item()) + 1, 2)
        dt_out = torch.full_like(duration, scene_dt)
    else:
        n_out = num_waypoints
        dt_out = duration / (n_out - 1)

    t_out = torch.arange(n_out, dtype=gs.tc_float, device=gs.device)[None, :] * dt_out[:, None]
    t_out = t_out.clamp(max=duration[:, None])
    i_seg = (torch.searchsorted(t_knots, t_out, right=True) - 1).clamp(min=0, max=W - 2)
    tau = t_out - t_knots.gather(1, i_seg)
    v_seg = v_node.gather(1, i_seg)
    arc_seg = arc.gather(1, i_seg)
    a_seg = (v_node.gather(1, i_seg + 1).square() - v_seg.square()) / (2.0 * arc_seg.clamp(min=gs.EPS))
    u = (((v_seg + 0.5 * a_seg * tau) * tau) / arc_seg.clamp(min=gs.EPS)).clamp(0.0, 1.0)[..., None]

    idx = i_seg[..., None].expand(B, n_out, n_qs)
    qpos = qpos_knots.gather(1, idx) * (1.0 - u) + qpos_knots.gather(1, idx + 1) * u
    dir_seg = direction.gather(1, idx)
    dofs_vel = dir_seg * (v_seg + a_seg * tau)[..., None]
    dofs_acc = dir_seg * a_seg[..., None]

    for is_approaching, i_knot in ((True, i_seg + 1), (False, i_seg)):
        t_b = t_blend.gather(1, i_knot)
        t_b_safe = t_b.clamp(min=gs.EPS)
        dv = dv_node.gather(1, i_knot[..., None].expand(B, n_out, n_qs))
        if is_approaching:
            tau_b = (0.5 * t_b - (t_knots.gather(1, i_seg + 1) - t_out)).clamp(min=0.0)
            is_blend = (tau_b > 0.0) & (t_out < duration[:, None])
            bump = tau_b.square() / (2.0 * t_b_safe)
            bump_vel = tau_b / t_b_safe
        else:
            tau_b = 0.5 * t_b + tau
            is_blend = (tau < 0.5 * t_b) & (t_out < duration[:, None])
            bump = tau_b.square() / (2.0 * t_b_safe) - tau_b + 0.5 * t_b
            bump_vel = tau_b / t_b_safe - 1.0
        qpos = qpos + torch.where(is_blend[..., None], dv * bump[..., None], torch.zeros_like(dv))
        dofs_vel = dofs_vel + torch.where(is_blend[..., None], dv * bump_vel[..., None], torch.zeros_like(dv))
        dofs_acc = dofs_acc + torch.where(is_blend[..., None], dv / t_b_safe[..., None], torch.zeros_like(dv))

    is_held = (t_out >= duration[:, None])[..., None]
    dofs_vel = torch.where(is_held, torch.zeros_like(dofs_vel), dofs_vel)
    dofs_acc = torch.where(is_held, torch.zeros_like(dofs_acc), dofs_acc)
    return qpos, dofs_vel, dofs_acc, dt_out
