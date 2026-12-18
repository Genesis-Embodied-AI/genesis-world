import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Points, Shape
from genesis.engine.state_change import StateChange, TrackableMixin
from genesis.options.sensors.tactile import TactileProbeSensorOptionsMixin
from genesis.typing import IndexType, NumericType
from genesis.utils.data import (
    ENVS,
    ArrayItem,
    ConfigItem,
    Data,
    DataItem,
    DataKind,
    ScalarItem,
    Size,
    field,
    iter_data,
)
from genesis.utils.misc import BuildableMixin, indices_to_mask, qd_from_torch, qd_to_torch, tensor_to_array

from .base_sensor import SENSORS, _select_layout_elems

if TYPE_CHECKING:
    from genesis.options.sensors.options import SensorOptions


PROBES = Size("probes")


class ProbesInfo(Data, kind=DataKind.CONSTANT):
    """Per-probe geometry, sensor ownership, and per-environment measured-branch gain of a probe sensor array."""

    probes_sensor_idx: qd.Tensor = field(int, shape=(PROBES,))
    sensors_probe_start: qd.Tensor = field(int, shape=(SENSORS,))
    sensors_n_probes: qd.Tensor = field(int, shape=(SENSORS,))
    positions: qd.Tensor = field((float, 3), shape=(PROBES,))
    radii: qd.Tensor = field(float, shape=(PROBES,))
    radii_noise: qd.Tensor = field(float, shape=(PROBES,))
    normals: qd.Tensor = field((float, 3), shape=(PROBES,))
    gains: qd.Tensor = field(float, shape=(PROBES, ENVS), kind=DataKind.INFO)


@qd.func
def func_noised_probe_radius(
    i_p: int, i_b: int, probe_radius: float, probe_radius_noise: float, rng_seed: int, rng_step: int, eps: float
) -> float:
    """Sample a positive noised probe radius deterministically from the counter-based PRNG."""
    radius = probe_radius
    if probe_radius_noise > eps:
        u = gu.qd_hash01(rng_seed, rng_step, i_b, (i_p << 3) | 0)
        radius = qd.max(gs.qd_float(0.0), probe_radius + (u * gs.qd_float(2.0) - gs.qd_float(1.0)) * probe_radius_noise)
    return radius


class ProbeSensorArrayMixin:
    """Array mixin for sensors that register multiple probes in a fused layout."""

    _has_probe_normals: ClassVar[bool] = False
    _has_probe_gains: ClassVar[bool] = False

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        n_envs_ = self.n_envs_
        probe_layout = self._intermediate_layouts[0]
        total_n_probes = probe_layout.total_count
        probe_starts = [sl.start for sl in probe_layout.sensor_slices]
        probe_positions_list: list[torch.Tensor] = []
        probe_radii_list: list[torch.Tensor] = []
        probe_radii_noise_list: list[torch.Tensor] = []

        self.has_any_probe_radius_noise = False

        for sensor, n_p in zip(self._sensors, probe_layout.sensor_counts):
            opts = sensor.options
            probe_positions_list.append(sensor._probe_local_pos)

            if isinstance(opts.probe_radius, float):
                radii = torch.full((n_p,), opts.probe_radius, dtype=gs.tc_float, device=gs.device)
            else:
                radii = torch.tensor(opts.probe_radius, dtype=gs.tc_float, device=gs.device).reshape(n_p)
            probe_radii_list.append(radii)
            probe_radii_noise_list.append(
                torch.full((n_p,), opts.probe_radius_noise, dtype=gs.tc_float, device=gs.device)
            )
            if opts.probe_radius_noise > 0.0:
                self.has_any_probe_radius_noise = True

        self.total_n_probes = total_n_probes
        self._sensor_probe_start_list = probe_starts
        self.probes_info = ProbesInfo(
            sizes={"probes": total_n_probes, "sensors": self.n_sensors, "envs": n_envs_},
            unused={ProbesInfo.normals: not self._has_probe_normals, ProbesInfo.gains: not self._has_probe_gains},
        )
        probes_sensor_idx = probe_layout.elem_sensor_idx.to(dtype=gs.tc_int)
        positions = torch.cat(probe_positions_list, dim=0)
        radii = torch.cat(probe_radii_list, dim=0)
        radii_noise = torch.cat(probe_radii_noise_list, dim=0)
        qd_from_torch(self.probes_info.probes_sensor_idx, probes_sensor_idx)
        self.probes_info.sensors_probe_start.from_numpy(np.array(probe_starts, dtype=gs.np_int))
        self.probes_info.sensors_n_probes.from_numpy(np.array(probe_layout.sensor_counts, dtype=gs.np_int))
        qd_from_torch(self.probes_info.positions, positions)
        qd_from_torch(self.probes_info.radii, radii)
        qd_from_torch(self.probes_info.radii_noise, radii_noise)

        self.probe_sensor_idx = qd_to_torch(self.probes_info.probes_sensor_idx, copy=None)
        self.probe_positions = qd_to_torch(self.probes_info.positions, copy=None)
        self.probe_radii = qd_to_torch(self.probes_info.radii, copy=None)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "probes_info")

    def _resolve_probes_sel(self, resolved_sensors: tuple[int, ...]) -> tuple[slice | list[int], int]:
        sel, total = _select_layout_elems(self._intermediate_layouts[0], resolved_sensors)
        return slice(0, 0) if sel is None else sel, total

    def _update_probes_markers(
        self,
        markers: tuple[Shape, ...],
        envs_idx: torch.Tensor | None,
        is_contact: torch.Tensor | None,
        invalidated_by: dict[TrackableMixin, tuple[StateChange, ...]],
    ) -> tuple[Points, ...]:
        """Return the batched probe markers of every debug sensor of this array in ``envs_idx``."""
        debug_idx = self._debug_sensors_idx
        if not markers:
            self._debug_radii_bounds: list[torch.Tensor | None] = [None] * self.n_sensors
            self._debug_radii_is_drawn: list[list[bool]] = [[] for _ in range(self.n_sensors)]
            self._debug_probes_sel, total_debug_probes = self._resolve_probes_sel(tuple(debug_idx))
            self._debug_total_probes = total_debug_probes
            self._debug_probe_local_pos = self.probe_positions[self._debug_probes_sel]
            # Map each debug sensor's probes to a local slice within [0, total_debug_probes) and deduplicate styles.
            style_to_marker: dict[tuple[float, tuple[float, float, float, float]], int] = {}
            styles: list[tuple[float, tuple[float, float, float, float]]] = []
            self._debug_sensor_specs: list[tuple[int, slice, list[int], list[list[int]]]] = []
            unique_links: list[int] = []
            link_to_u: dict[int, int] = {}
            attached_probe_local_idx: list[int] = []
            attached_probe_u_link: list[int] = []
            offset = 0
            for i_s in debug_idx:
                sensor = self._sensors[i_s]
                options = sensor.options
                n_probes = sensor._n_probes
                probe_start = self._sensor_probe_start_list[i_s]
                probes_radii = self.probe_radii[probe_start : probe_start + n_probes]
                local_slice = slice(offset, offset + n_probes)
                if sensor.link is not None:
                    link_idx = sensor.link_idx
                    if link_idx not in link_to_u:
                        link_to_u[link_idx] = len(unique_links)
                        unique_links.append(link_idx)
                    u_idx = link_to_u[link_idx]
                    attached_probe_local_idx.extend(range(offset, offset + n_probes))
                    attached_probe_u_link.extend([u_idx] * n_probes)
                offset += n_probes

                # A small opaque center sphere at each probe, those of a tactile sensor in contact taking its contact
                # color.
                groups_rgb = (options.debug_probe_color,)
                if isinstance(options, TactileProbeSensorOptionsMixin):
                    groups_rgb += (options.debug_contact_color,)
                center_markers: list[int] = []
                for rgb in groups_rgb:
                    key = (options.debug_probe_center_radius, (*rgb, 1.0))
                    m_idx = style_to_marker.setdefault(key, len(styles))
                    if m_idx == len(styles):
                        styles.append(key)
                    center_markers.append(m_idx)
                outer_markers: list[list[int]] = []
                if options.debug_probe_sphere_opacity > 0.0:
                    # A translucent outer sphere at each probe, of its sensing radius, or of a sample of its noised
                    # radius at each refresh rounded to the nearest multiple of the noise, so that four multiples
                    # around the nominal radius cover every sample, one marker per radius.
                    radii, noise = probes_radii, options.probe_radius_noise
                    if noise > 0.0:
                        multiples = torch.floor((radii - noise).clamp(min=0.0) / noise)
                        radii = (multiples[:, None] + torch.arange(4, dtype=gs.tc_float, device=gs.device)) * noise
                    radii = torch.unique(radii)
                    self._debug_radii_bounds[i_s] = 0.5 * (radii[1:] + radii[:-1])
                    self._debug_radii_is_drawn[i_s] = (radii > 0.0).tolist()
                    drawn_radii = radii[radii > 0.0].tolist()
                    for rgb in groups_rgb:
                        group_outer: list[int] = []
                        for r in drawn_radii:
                            key = (r, (*rgb, options.debug_probe_sphere_opacity))
                            m_idx = style_to_marker.setdefault(key, len(styles))
                            if m_idx == len(styles):
                                styles.append(key)
                            group_outer.append(m_idx)
                        outer_markers.append(group_outer)
                self._debug_sensor_specs.append((i_s, local_slice, center_markers, outer_markers))

            self._debug_unique_links = (
                torch.tensor(unique_links, dtype=gs.tc_int, device=gs.device) if unique_links else None
            )
            self._debug_attached_probe_local_idx = attached_probe_local_idx
            self._debug_attached_probe_u_link = (
                torch.tensor(attached_probe_u_link, dtype=torch.int64, device=gs.device)
                if attached_probe_u_link
                else None
            )
            # Every marker draws a sphere at each debug probe, showing those of its style alone
            pos = torch.zeros((self.n_envs_, total_debug_probes, 3), dtype=gs.tc_float, device=gs.device)
            styles_is_active = torch.zeros((len(styles), *pos.shape[:-1]), dtype=gs.tc_bool, device=gs.device)
            markers = tuple(
                Points(pos, radius, color, is_active=is_active, invalidated_by=invalidated_by)
                for (radius, color), is_active in zip(styles, styles_is_active)
            )

        envs_shape = () if envs_idx is None else (len(envs_idx),)
        total_debug_probes = self._debug_total_probes
        if self._debug_unique_links is None:
            # Every debug sensor sits in the world frame at its local probe positions.
            probes_pos = self._debug_probe_local_pos.expand((*envs_shape, total_debug_probes, 3))
        else:
            u_pos = self.solver.get_links_pos(self._debug_unique_links, envs_idx, relative=False)
            u_quat = self.solver.get_links_quat(self._debug_unique_links, envs_idx, relative=False)
            attached_pos = u_pos[..., self._debug_attached_probe_u_link, :]
            attached_quat = u_quat[..., self._debug_attached_probe_u_link, :]
            if len(self._debug_attached_probe_local_idx) == total_debug_probes:
                probes_pos = gu.transform_by_trans_quat(self._debug_probe_local_pos, attached_pos, attached_quat)
            else:
                probes_pos = self._debug_probe_local_pos.expand((*envs_shape, total_debug_probes, 3)).clone()
                probes_pos[..., self._debug_attached_probe_local_idx, :] = gu.transform_by_trans_quat(
                    self._debug_probe_local_pos[self._debug_attached_probe_local_idx], attached_pos, attached_quat
                )

        if is_contact is None:
            groups_active = torch.ones((1, *probes_pos.shape[:-1]), dtype=torch.bool, device=gs.device)
        else:
            is_contact_bool = is_contact.to(dtype=torch.bool)
            if is_contact_bool.ndim > probes_pos.ndim - 1:
                is_contact_bool = is_contact_bool[..., 0, :]
            groups_active = torch.stack((torch.logical_not(is_contact_bool), is_contact_bool))

        markers_active = torch.zeros((len(markers), *probes_pos.shape[:-1]), dtype=torch.bool, device=gs.device)
        for i_s, local_slice, center_markers, outer_markers in self._debug_sensor_specs:
            sensor_groups = groups_active[..., local_slice]
            for i_g, m_idx in enumerate(center_markers):
                markers_active[m_idx, ..., local_slice] |= sensor_groups[i_g]
            radii_bounds = self._debug_radii_bounds[i_s]
            if radii_bounds is not None:
                probe_start = self._sensor_probe_start_list[i_s]
                n_probes = self._sensors[i_s]._n_probes
                radii = self.probe_radii[probe_start : probe_start + n_probes]
                noise = self._sensors[i_s].options.probe_radius_noise
                if noise > 0.0:
                    # The samples are drawn from the generator of numpy, group after group over the probes of each
                    # environment in turn, so that a seeded scene draws the same radii.
                    jitter = np.zeros((*envs_shape, n_probes))
                    for group_active in tensor_to_array(sensor_groups):
                        jitter[group_active] = np.random.uniform(-1.0, 1.0, size=int(group_active.sum()))
                    jitter = torch.as_tensor(jitter, dtype=gs.tc_float, device=gs.device)
                    radii = torch.round((radii + jitter * noise).clamp(min=0.0) / noise) * noise
                radii_idx = torch.bucketize(radii, radii_bounds)
                for i_g, drawn_m_indices in enumerate(outer_markers):
                    group_active = sensor_groups[i_g]
                    drawn_iter = iter(drawn_m_indices)
                    for i_r, is_drawn in enumerate(self._debug_radii_is_drawn[i_s]):
                        if is_drawn:
                            m_idx = next(drawn_iter)
                            markers_active[m_idx, ..., local_slice] |= group_active & (radii_idx == i_r)

        # The markers share the positions of the probes
        env_sel = slice(None) if envs_idx is None else envs_idx
        pos = markers[0].pos
        pos[env_sel] = probes_pos
        for marker, marker_is_active in zip(markers, markers_active):
            is_active = marker.is_active
            is_active[env_sel] = marker_is_active.to(dtype=gs.tc_bool)
        return markers


class ProbesWithNormalSensorArrayMixin(ProbeSensorArrayMixin):
    """Array mixin for probe sensors whose probes carry a per-probe outward normal in link-local frame."""

    _has_probe_normals: ClassVar[bool] = True

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        normals = torch.cat([sensor._probe_local_normal for sensor in self._sensors], dim=0)
        qd_from_torch(self.probes_info.normals, normals)
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()


class TactileProbeSensorArrayMixin(ProbeSensorArrayMixin):
    """Array mixin for the tactile probe sensors, holding the gain and the dead taxels of each probe."""

    _has_probe_gains: ClassVar[bool] = True

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        n_envs_ = self.n_envs_
        init_gains_list: list[torch.Tensor] = []
        gain_low_list: list[torch.Tensor] = []
        gain_high_list: list[torch.Tensor] = []
        has_gain_resample_list: list[torch.Tensor] = []
        dead_prob_list: list[torch.Tensor] = []
        dead_low_list: list[torch.Tensor] = []
        dead_high_list: list[torch.Tensor] = []

        self.has_any_probe_gain = False
        self.has_any_gain_resample = False
        self.has_any_dead_taxel = False

        for sensor, n_p in zip(self._sensors, self._intermediate_layouts[0].sensor_counts):
            opts = sensor.options
            if isinstance(opts.probe_gain, (int, float)):
                init_gain = torch.full((n_envs_, n_p), float(opts.probe_gain), dtype=gs.tc_float, device=gs.device)
                if abs(float(opts.probe_gain) - 1.0) > gs.EPS:
                    self.has_any_probe_gain = True
            else:
                gain_np = np.asarray(opts.probe_gain, dtype=gs.np_float).reshape(n_p)
                if np.any(np.abs(gain_np - 1.0) > gs.EPS):
                    self.has_any_probe_gain = True
                init_gain = (
                    torch.as_tensor(gain_np, dtype=gs.tc_float, device=gs.device)
                    .unsqueeze(0)
                    .expand(n_envs_, n_p)
                    .contiguous()
                )
            init_gains_list.append(init_gain)

            resample_range = opts.probe_gain_resample_range
            if resample_range is None:
                low, high, has_resample = 0.0, 0.0, False
            else:
                low, high, has_resample = float(resample_range[0]), float(resample_range[1]), True
                self.has_any_gain_resample = True
                # Resampled gain is generally != 1, so the measured branch cannot be assumed equal to GT.
                self.has_any_probe_gain = True
            gain_low_list.append(torch.full((n_p,), low, dtype=gs.tc_float, device=gs.device))
            gain_high_list.append(torch.full((n_p,), high, dtype=gs.tc_float, device=gs.device))
            has_gain_resample_list.append(torch.full((n_p,), has_resample, dtype=torch.bool, device=gs.device))

            dead_prob = float(opts.dead_taxel_probability)
            s_low, s_high = map(float, opts.dead_taxel_value_range)
            dead_prob_list.append(torch.full((n_p,), dead_prob, dtype=gs.tc_float, device=gs.device))
            dead_low_list.append(torch.full((n_p,), s_low, dtype=gs.tc_float, device=gs.device))
            dead_high_list.append(torch.full((n_p,), s_high, dtype=gs.tc_float, device=gs.device))
            if dead_prob > 0.0:
                self.has_any_dead_taxel = True

        init_gains = torch.cat(init_gains_list, dim=1).T.contiguous()
        qd_from_torch(self.probes_info.gains, init_gains)
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()
        if self.has_any_gain_resample:
            self.probe_gain_resample_low = torch.cat(gain_low_list, dim=0)
            self.probe_gain_resample_high = torch.cat(gain_high_list, dim=0)
            # Mask tensors live on the torch side only, as conditions for torch.where, which requires torch.bool;
            # gs.tc_bool maps to torch.int32 on Apple Metal for quadrants interop.
            self.probe_has_gain_resample = torch.cat(has_gain_resample_list, dim=0)
        if self.has_any_dead_taxel:
            self.dead_taxel_probability = torch.cat(dead_prob_list, dim=0)
            self.dead_taxel_value_low = torch.cat(dead_low_list, dim=0)
            self.dead_taxel_value_high = torch.cat(dead_high_list, dim=0)
            self.dead_taxel_mask = torch.zeros((n_envs_, self.total_n_probes), dtype=torch.bool, device=gs.device)
            self.dead_taxel_values = torch.zeros((n_envs_, self.total_n_probes), dtype=gs.tc_float, device=gs.device)

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield ScalarItem("has_any_probe_gain", DataKind.INFO, self, "has_any_probe_gain")
        if self.has_any_dead_taxel:
            yield ArrayItem("dead_taxel_mask", DataKind.INFO, self.dead_taxel_mask, envs_axis=0)
            yield ArrayItem("dead_taxel_values", DataKind.INFO, self.dead_taxel_values, envs_axis=0)

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        envs_mask = indices_to_mask(envs_idx)
        # Resample per-(env, probe) gain for probes whose sensor configured a resample range
        if self.has_any_gain_resample and self.total_n_probes > 0:
            sub = qd_to_torch(self.probes_info.gains, envs_idx, keepdim=False, transpose=True)
            new_gain = (
                torch.rand_like(sub) * (self.probe_gain_resample_high - self.probe_gain_resample_low)
                + self.probe_gain_resample_low
            )
            self._write_qd_field(
                torch.where(self.probe_has_gain_resample, new_gain, sub), self.probes_info.gains, None, envs_idx
            )
            if gs.use_zerocopy and gs.backend == gs.metal:
                torch.mps.synchronize()
            self.changelog.add(StateChange.MODEL, envs_idx=envs_idx)
        # Resample dead mask + values per env for affected probes.
        if self.has_any_dead_taxel and self.dead_taxel_mask.numel() > 0:
            sub_mask = self.dead_taxel_mask[envs_mask]
            rolls = torch.rand(sub_mask.shape, device=gs.device, dtype=gs.tc_float)
            self.dead_taxel_mask[envs_mask] = rolls < self.dead_taxel_probability
            uniforms = torch.rand(sub_mask.shape, device=gs.device, dtype=gs.tc_float)
            self.dead_taxel_values[envs_mask] = (
                uniforms * (self.dead_taxel_value_high - self.dead_taxel_value_low) + self.dead_taxel_value_low
            )
            self.changelog.add(StateChange.MODEL, envs_idx=envs_idx)

    def set_probe_gain(self, value, sensors_idx: IndexType | None = None, envs_idx: IndexType | None = None) -> None:
        """Set the per-probe measured-branch contact-depth gain for the selected sensors in the given envs."""
        self._check_envs_idx(envs_idx)
        resolved = self._resolve_sensors_idx(sensors_idx)
        probe_sel, total_sel = self._resolve_probes_sel(resolved)
        if not resolved:
            return
        t = torch.as_tensor(value, dtype=gs.tc_float, device=gs.device)
        if not (t.isfinite() & (t > 0.0)).all():
            gs.raise_exception(f"Probe gain must be finite and positive; got probe_gain={tensor_to_array(t)}.")
        if not isinstance(value, NumericType):
            if t.ndim == 0:
                value = t
            elif t.numel() == total_sel:
                value = t.reshape(-1)
            elif t.ndim >= 2 and math.prod(t.shape[1:]) == total_sel:
                # One value per probe for each selected environment, the probes of a grid in its row-major order
                value = t.reshape((t.shape[0], total_sel))
            else:
                gs.raise_exception(f"set_probe_gain expected {total_sel} values, got {t.numel()}.")
        self._set_field(value, self.probes_info.gains, envs_idx=envs_idx, col_idx=probe_sel)
        # Conservatively mark gain in use (a user-set gain may be non-unit); never reset to False.
        self.has_any_probe_gain = True

    def _apply_hardware_imperfections(self, measured_slot_0) -> None:
        super()._apply_hardware_imperfections(measured_slot_0)
        if not self.has_any_dead_taxel:
            return
        # Every probe-indexed leaf has shape (B, total_n_probes, *elem_shape); broadcast dead mask over trailing axes.
        for leaf in self._unwrap(measured_slot_0):
            if leaf is None:
                continue
            mask = self.dead_taxel_mask
            vals = self.dead_taxel_values.to(dtype=leaf.dtype)
            while mask.ndim < leaf.ndim:
                mask = mask.unsqueeze(-1)
                vals = vals.unsqueeze(-1)
            torch.where(mask, vals, leaf, out=leaf)


class ProbeSensorMixin(BuildableMixin):
    """Handle mixin for sensors with multiple probes."""

    def __init__(self, options: "SensorOptions"):
        raw_pos = torch.tensor(options.probe_local_pos, dtype=gs.tc_float, device=gs.device)
        self._probe_layout_shape = raw_pos.shape[:-1]
        self._n_probes = math.prod(self._probe_layout_shape)
        self._probe_local_pos = raw_pos.reshape(self._n_probes, 3).contiguous()
        super().__init__(options)

    @property
    def probe_local_pos(self) -> torch.Tensor:
        return self._probe_local_pos

    @property
    def n_probes(self) -> int:
        return self._n_probes


class ProbesWithNormalSensorMixin(ProbeSensorMixin):
    """Handle mixin for probe sensors whose probes carry a per-probe outward normal in link-local frame."""

    def __init__(self, options: "SensorOptions"):
        super().__init__(options)
        raw_normal = torch.tensor(self._options.probe_local_normal, dtype=gs.tc_float, device=gs.device)
        if raw_normal.ndim == 1:
            self._probe_local_normal = raw_normal.expand(self._n_probes, 3).contiguous()
        else:
            self._probe_local_normal = raw_normal.reshape(self._n_probes, 3).contiguous()

    @property
    def probe_local_normal(self) -> torch.Tensor:
        return self._probe_local_normal


class TactileProbeSensorMixin(ProbeSensorMixin):
    """Handle mixin for the tactile probe sensors, exposing the gain of their probes."""

    @gs.assert_built
    def set_probe_gain(self, value, envs_idx: IndexType | None = None) -> None:
        """Set the per-probe measured-branch contact-depth gain for the given envs."""
        self._array.set_probe_gain(value, self._idx_local, envs_idx)
