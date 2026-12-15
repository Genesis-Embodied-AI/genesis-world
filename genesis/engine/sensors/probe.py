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
from genesis.typing import IndexType
from genesis.utils.data import ENVS, ArrayItem, ConfigItem, Data, DataItem, DataKind, Size, field, iter_data
from genesis.utils.misc import (
    BuildableMixin,
    assign_indexed_tensor,
    indices_to_mask,
    qd_to_torch,
    tensor_to_array,
)

from .base_sensor import SENSORS

if TYPE_CHECKING:
    from genesis.engine.states.solvers import SolverCheckpoint
    from genesis.options.sensors.options import SensorOptions


PROBES = Size("probes")


class ProbesInfo(Data, kind=DataKind.CONSTANT):
    """Geometry, ownership, and per-environment gain tables of the probes of a probe sensor array."""

    sensor_idx: qd.Tensor = field(int, shape=(PROBES,))
    sensor_probe_start: qd.Tensor = field(int, shape=(SENSORS,))
    n_probes: qd.Tensor = field(int, shape=(SENSORS,))
    positions: qd.Tensor = field((float, 3), shape=(PROBES,))
    radii: qd.Tensor = field(float, shape=(PROBES,))
    radii_noise: qd.Tensor = field(float, shape=(PROBES,))
    gains: qd.Tensor = field(float, shape=(PROBES, ENVS), kind=DataKind.INFO)


class ProbesWithNormalInfo(ProbesInfo):
    """Probe geometry tables extended with a per-probe outward normal in link-local frame."""

    normals: qd.Tensor = field((float, 3), shape=(PROBES,))


@qd.func
def func_noised_probe_radius(probe_radius: float, probe_radius_noise: float, eps: float) -> float:
    radius = probe_radius
    if probe_radius_noise > eps:
        radius = qd.max(
            gs.qd_float(0.0),
            probe_radius + (qd.random(gs.qd_float) * gs.qd_float(2.0) - gs.qd_float(1.0)) * probe_radius_noise,
        )
    return radius


class ProbeSensorArrayMixin:
    """Array mixin for sensors that register multiple probes in a fused layout."""

    # Number of channel groups per probe in the cache layout. Used by the per-cache-col probe-index builder.
    _taxel_channel_groups: ClassVar[int] = 1
    _probes_info_cls: ClassVar[type[ProbesInfo]] = ProbesInfo

    def build(self, n_envs: int) -> None:
        super().build(n_envs)

        n_envs_ = self.n_envs_
        probe_starts: list[int] = []
        n_probes_per_sensor: list[int] = []
        probe_sensor_idx: list[int] = []
        probe_positions_list: list[torch.Tensor] = []
        probe_radii_list: list[torch.Tensor] = []
        probe_radii_noise_list: list[torch.Tensor] = []
        init_gains_list: list[torch.Tensor] = []
        gain_low_list: list[torch.Tensor] = []
        gain_high_list: list[torch.Tensor] = []
        has_gain_resample_list: list[torch.Tensor] = []
        dead_prob_list: list[torch.Tensor] = []
        dead_low_list: list[torch.Tensor] = []
        dead_high_list: list[torch.Tensor] = []

        total_n_probes = 0
        self.has_any_probe_radius_noise = False
        self.has_any_probe_gain = False
        self.any_gain_resample = False
        self.any_dead_taxel = False

        for i_s, sensor in enumerate(self._sensors):
            opts = sensor.options
            n_p = sensor._n_probes
            probe_starts.append(total_n_probes)
            n_probes_per_sensor.append(n_p)
            probe_sensor_idx.extend([i_s] * n_p)
            probe_positions_list.append(sensor._probe_local_pos)
            total_n_probes += n_p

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

            # Tactile-specific options (probe_gain, dead_taxel_*) live on ``TactileProbeSensorOptionsMixin``; generic
            # probe sensors (e.g. SurfaceDistanceProbe) don't carry them and register defaults (gain 1, no dead).
            is_tactile = isinstance(opts, TactileProbeSensorOptionsMixin)
            gain_value = opts.probe_gain if is_tactile else 1.0
            if isinstance(gain_value, (int, float)):
                init_gain = torch.full((n_envs_, n_p), float(gain_value), dtype=gs.tc_float, device=gs.device)
                if abs(float(gain_value) - 1.0) > gs.EPS:
                    self.has_any_probe_gain = True
            else:
                init_gain = (
                    torch.tensor(gain_value, dtype=gs.tc_float, device=gs.device)
                    .reshape(n_p)
                    .unsqueeze(0)
                    .expand(n_envs_, n_p)
                    .contiguous()
                )
                if bool(((init_gain - 1.0).abs() > gs.EPS).any().item()):
                    self.has_any_probe_gain = True
            init_gains_list.append(init_gain)

            resample_range = opts.probe_gain_resample_range if is_tactile else None
            if resample_range is None:
                low, high, has_resample = 0.0, 0.0, False
            else:
                low, high, has_resample = float(resample_range[0]), float(resample_range[1]), True
                self.any_gain_resample = True
                # Resampled gain is generally != 1, so the measured branch cannot be assumed equal to GT.
                self.has_any_probe_gain = True
            gain_low_list.append(torch.full((n_p,), low, dtype=gs.tc_float, device=gs.device))
            gain_high_list.append(torch.full((n_p,), high, dtype=gs.tc_float, device=gs.device))
            has_gain_resample_list.append(torch.full((n_p,), has_resample, dtype=torch.bool, device=gs.device))

            dead_prob = float(opts.dead_taxel_probability) if is_tactile else 0.0
            dead_range = opts.dead_taxel_value_range if is_tactile else (0.0, 0.0)
            s_low, s_high = float(dead_range[0]), float(dead_range[1])
            dead_prob_list.append(torch.full((n_p,), dead_prob, dtype=gs.tc_float, device=gs.device))
            dead_low_list.append(torch.full((n_p,), s_low, dtype=gs.tc_float, device=gs.device))
            dead_high_list.append(torch.full((n_p,), s_high, dtype=gs.tc_float, device=gs.device))
            if dead_prob > 0.0:
                self.any_dead_taxel = True

        self.total_n_probes = total_n_probes
        self._sensor_probe_start_list = probe_starts
        self.probes_info = self._probes_info_cls(
            sizes={"probes": total_n_probes, "sensors": self.n_sensors, "envs": n_envs_},
        )
        self.probes_info.sensor_idx.from_numpy(np.array(probe_sensor_idx, dtype=gs.np_int))
        self.probes_info.sensor_probe_start.from_numpy(np.array(probe_starts, dtype=gs.np_int))
        self.probes_info.n_probes.from_numpy(np.array(n_probes_per_sensor, dtype=gs.np_int))
        self.probes_info.positions.from_numpy(
            tensor_to_array(torch.cat(probe_positions_list, dim=0), dtype=gs.np_float)
        )
        self.probes_info.radii.from_numpy(tensor_to_array(torch.cat(probe_radii_list, dim=0), dtype=gs.np_float))
        self.probes_info.radii_noise.from_numpy(
            tensor_to_array(torch.cat(probe_radii_noise_list, dim=0), dtype=gs.np_float)
        )
        self.sensor_probe_start = qd_to_torch(self.probes_info.sensor_probe_start, copy=False)
        self.n_probes_per_sensor = qd_to_torch(self.probes_info.n_probes, copy=False)
        self.sensor_cache_start = qd_to_torch(self.sensors_cache_info.cache_start, copy=False)
        self.probe_sensor_idx = qd_to_torch(self.probes_info.sensor_idx, copy=False)
        self.probe_positions = qd_to_torch(self.probes_info.positions, copy=False)
        self.probe_radii = qd_to_torch(self.probes_info.radii, copy=False)
        self.probe_radii_noise = qd_to_torch(self.probes_info.radii_noise, copy=False)
        self.probe_gains = qd_to_torch(self.probes_info.gains, transpose=True, copy=False)
        self.probe_gains.copy_(torch.cat(init_gains_list, dim=1))
        if gs.backend == gs.metal:
            torch.mps.synchronize()
        self.probe_gain_resample_low = torch.cat(gain_low_list, dim=0)
        self.probe_gain_resample_high = torch.cat(gain_high_list, dim=0)
        # Mask tensors live on the torch side only, as conditions for torch.where, which requires torch.bool;
        # gs.tc_bool maps to torch.int32 on Apple Metal for quadrants interop.
        self.probe_has_gain_resample = torch.cat(has_gain_resample_list, dim=0)
        self.dead_taxel_probability = torch.cat(dead_prob_list, dim=0)
        self.dead_taxel_value_low = torch.cat(dead_low_list, dim=0)
        self.dead_taxel_value_high = torch.cat(dead_high_list, dim=0)
        self.dead_taxel_mask = torch.zeros((n_envs_, total_n_probes), dtype=torch.bool, device=gs.device)
        self.dead_taxel_values = torch.zeros((n_envs_, total_n_probes), dtype=gs.tc_float, device=gs.device)
        self.dead_dirty = True
        self.dead_mask_per_col = torch.empty((0, 0), dtype=torch.bool, device=gs.device)
        self.dead_values_per_col = torch.empty((0, 0), dtype=gs.tc_float, device=gs.device)

        # Each sensor's cache columns are ordered (group, probe, component); map each cache column to its probe index.
        per_sensor_cols: list[torch.Tensor] = []
        k = self._taxel_channel_groups
        for i_s, cache_size in enumerate(self.cache_sizes):
            n_p = n_probes_per_sensor[i_s]
            if n_p == 0:
                continue
            components_per_group = cache_size // (k * n_p)
            cols = torch.arange(n_p, dtype=torch.long, device=gs.device)
            cols = cols.repeat_interleave(components_per_group).repeat(k)
            per_sensor_cols.append(cols + probe_starts[i_s])
        self.cache_col_probe_idx = (
            torch.cat(per_sensor_cols) if per_sensor_cols else torch.empty((0,), dtype=torch.long, device=gs.device)
        )

        # Per-sensor debug marker radii discretization state
        self._debug_radii_bounds: list[torch.Tensor | None] = [None] * self.n_sensors
        self._debug_radii_is_drawn: list[list[bool]] = [[] for _ in range(self.n_sensors)]

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        yield from iter_data(self, "probes_info")
        yield ArrayItem("dead_taxel_mask", DataKind.STATE, self.dead_taxel_mask, envs_axis=0)
        yield ArrayItem("dead_taxel_values", DataKind.STATE, self.dead_taxel_values, envs_axis=0)

    def load_checkpoint(
        self,
        checkpoint: "SolverCheckpoint",
        *,
        boundary_only: bool = False,
        envs_idx: IndexType | None = None,
    ) -> list[DataItem]:
        items = super().load_checkpoint(checkpoint, boundary_only=boundary_only, envs_idx=envs_idx)
        self.dead_dirty = True
        if DataKind.INFO in checkpoint.kinds:
            self.has_any_probe_gain = self.any_gain_resample or not bool((self.probe_gains == 1.0).all().item())
        return items

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        envs_mask = indices_to_mask(slice(None) if envs_idx is None else envs_idx)
        # Resample per-(env, probe) gain for probes whose sensor configured a resample range.
        if self.any_gain_resample and self.probe_gains.numel() > 0:
            mask = self.probe_has_gain_resample.unsqueeze(0)  # (1, total_n_probes)
            gain_low = self.probe_gain_resample_low.unsqueeze(0)
            gain_high = self.probe_gain_resample_high.unsqueeze(0)
            sub = self.probe_gains[envs_mask]
            new_gain = torch.rand_like(sub) * (gain_high - gain_low) + gain_low
            self.probe_gains[envs_mask] = torch.where(mask, new_gain, sub)
            if gs.backend == gs.metal:
                torch.mps.synchronize()
        # Resample dead mask + values per env for affected probes.
        if self.any_dead_taxel and self.dead_taxel_mask.numel() > 0:
            prob = self.dead_taxel_probability.unsqueeze(0)  # (1, total_n_probes)
            n_envs = self.dead_taxel_mask[envs_mask].shape[0]
            rolls = torch.rand((n_envs, self.total_n_probes), device=gs.device, dtype=gs.tc_float)
            self.dead_taxel_mask[envs_mask] = rolls < prob
            low = self.dead_taxel_value_low.unsqueeze(0)
            high = self.dead_taxel_value_high.unsqueeze(0)
            uniforms = torch.rand((n_envs, self.total_n_probes), device=gs.device, dtype=gs.tc_float)
            self.dead_taxel_values[envs_mask] = uniforms * (high - low) + low
            # The per-cache-column broadcast is now stale; rebuilt on the next `_apply_hardware_imperfections`.
            self.dead_dirty = True

    def set_probe_gain(self, i_s: int, value, envs_idx: IndexType | None = None) -> None:
        """Set the per-probe measured-branch contact-depth gain for sensor ``i_s`` in the given envs."""
        n_probes = self._sensors[i_s]._n_probes
        probe_start = self._sensor_probe_start_list[i_s]
        probe_slice = slice(probe_start, probe_start + n_probes)
        if not isinstance(value, (int, float)):
            t = torch.as_tensor(value, dtype=gs.tc_float, device=gs.device).reshape(-1)
            if t.numel() != n_probes:
                gs.raise_exception(f"set_probe_gain expected {n_probes} values, got {t.numel()}.")
            value = t
        self._set_field(i_s, value, self.probe_gains, probe_slice, envs_idx)
        # Conservatively mark gain in use (a user-set gain may be non-unit); never reset to False.
        self.has_any_probe_gain = True

    @property
    def _has_extra_hardware_imperfections(self) -> bool:
        return self.any_dead_taxel

    def _apply_hardware_imperfections(self, measured_slot_0: torch.Tensor) -> None:
        super()._apply_hardware_imperfections(measured_slot_0)
        if not self.any_dead_taxel:
            return
        # The per-(env, probe) dead state only changes on reset; broadcast it to per-(env, cache_col) layout once
        # (when dirty) instead of gathering every step.
        if self.dead_dirty or self.dead_mask_per_col.shape != measured_slot_0.shape:
            idx = self.cache_col_probe_idx  # (total_cache_size,)
            self.dead_mask_per_col = self.dead_taxel_mask[:, idx]
            self.dead_values_per_col = self.dead_taxel_values[:, idx].to(dtype=measured_slot_0.dtype)
            self.dead_dirty = False
        torch.where(self.dead_mask_per_col, self.dead_values_per_col, measured_slot_0, out=measured_slot_0)

    def _update_probes_markers(
        self,
        i_s: int,
        markers: tuple[Shape, ...],
        envs_idx: torch.Tensor | None,
        is_contact: torch.Tensor | None,
        invalidated_by: dict[TrackableMixin, tuple[StateChange, ...]],
    ) -> tuple[Points, ...]:
        """Return the markers of the probes of sensor ``i_s``, written in the given environments."""
        sensor = self._sensors[i_s]
        options = sensor.options
        probe_start = self._sensor_probe_start_list[i_s]
        n_probes = sensor._n_probes
        probes_radii = self.probe_radii[probe_start : probe_start + n_probes]
        if not markers:
            # A small opaque center sphere at each probe, those of a tactile sensor in contact taking its contact color
            groups_rgb = (options.debug_probe_color,)
            if isinstance(options, TactileProbeSensorOptionsMixin):
                groups_rgb += (options.debug_contact_color,)
            styles = [(options.debug_probe_center_radius, (*rgb, 1.0)) for rgb in groups_rgb]
            if options.debug_probe_sphere_opacity > 0.0:
                # A translucent outer sphere at each probe, of its sensing radius, or of a sample of its noised radius
                # at each refresh rounded to the nearest multiple of the noise, so that four multiples around the
                # nominal radius cover every sample, one marker per radius.
                radii, noise = probes_radii, options.probe_radius_noise
                if noise > 0.0:
                    multiples = torch.floor((radii - noise).clamp(min=0.0) / noise)
                    radii = (multiples[:, None] + torch.arange(4, dtype=gs.tc_float, device=gs.device)) * noise
                radii = torch.unique(radii)
                self._debug_radii_bounds[i_s] = 0.5 * (radii[1:] + radii[:-1])
                self._debug_radii_is_drawn[i_s] = (radii > 0.0).tolist()
                styles += [
                    (radius, (*rgb, options.debug_probe_sphere_opacity))
                    for rgb in groups_rgb
                    for radius in radii[radii > 0.0].tolist()
                ]
            # Every marker draws a sphere at each probe, showing those of its group alone
            pos = torch.zeros((self.n_envs_, n_probes, 3), dtype=gs.tc_float, device=gs.device)
            styles_is_active = torch.zeros((len(styles), *pos.shape[:-1]), dtype=gs.tc_bool, device=gs.device)
            markers = tuple(
                Points(pos, radius, color, is_active=is_active, invalidated_by=invalidated_by)
                for (radius, color), is_active in zip(styles, styles_is_active)
            )

        link = sensor.link
        if link is None:
            # A sensor attached to no entity sits in the world frame, its probes at their local position, with the
            # environments a link pose would hold.
            envs_shape = (len(envs_idx),) if envs_idx is not None else ((self.n_envs,) if self.n_envs > 0 else ())
            probes_pos = sensor._probe_local_pos.expand((*envs_shape, *sensor._probe_local_pos.shape))
        else:
            link_pos = link.get_pos(envs_idx, relative=False)[..., None, :]
            link_quat = link.get_quat(envs_idx, relative=False)[..., None, :]
            probes_pos = gu.transform_by_trans_quat(sensor._probe_local_pos, link_pos, link_quat)
        if is_contact is None:
            groups_active = torch.ones((1, *probes_pos.shape[:-1]), dtype=gs.tc_bool, device=gs.device)
        else:
            is_contact = is_contact.reshape((*probes_pos.shape[:-2], -1, n_probes))[..., -1, :]
            groups_active = torch.stack((torch.logical_not(is_contact), is_contact))
        markers_is_active = list(groups_active)
        radii_bounds = self._debug_radii_bounds[i_s]
        if radii_bounds is not None:
            radii, noise = probes_radii, options.probe_radius_noise
            if noise > 0.0:
                # The samples are drawn from the generator of numpy, group after group over the probes of each
                # environment in turn, so that a seeded scene draws the same radii.
                jitter = np.zeros(probes_pos.shape[:-1])
                for group_active in tensor_to_array(groups_active):
                    jitter[group_active] = np.random.uniform(-1.0, 1.0, size=int(group_active.sum()))
                jitter = torch.as_tensor(jitter, dtype=gs.tc_float, device=gs.device)
                radii = torch.round((radii + jitter * noise).clamp(min=0.0) / noise) * noise
            radii_idx = torch.bucketize(radii, radii_bounds)
            for group_active in groups_active:
                for i_r, is_drawn in enumerate(self._debug_radii_is_drawn[i_s]):
                    if is_drawn:
                        markers_is_active.append(group_active & (radii_idx == i_r))
        # The markers share the positions of the probes
        pos = markers[0].pos
        pos[envs_idx] = probes_pos
        for marker, marker_is_active in zip(markers, markers_is_active):
            is_active = marker.is_active
            is_active[envs_idx] = marker_is_active
        return markers


class ProbesWithNormalSensorArrayMixin(ProbeSensorArrayMixin):
    """Array mixin for probe sensors whose probes carry a per-probe outward normal in link-local frame."""

    _probes_info_cls: ClassVar[type[ProbesInfo]] = ProbesWithNormalInfo

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        normals = torch.cat([sensor._probe_local_normal for sensor in self._sensors], dim=0)
        self.probes_info.normals.from_numpy(tensor_to_array(normals, dtype=gs.np_float))
        self.probe_local_normal = qd_to_torch(self.probes_info.normals, copy=False)


class ProbeSensorMixin(BuildableMixin):
    """Handle mixin for sensors with multiple probes."""

    def __init__(self, options: "SensorOptions"):
        raw_pos = torch.tensor(options.probe_local_pos, dtype=gs.tc_float, device=gs.device)
        self._probe_layout_shape = raw_pos.shape[:-1]
        self._n_probes = int(np.prod(self._probe_layout_shape))
        self._probe_local_pos = raw_pos.reshape(self._n_probes, 3).contiguous()
        super().__init__(options)

    @property
    def probe_local_pos(self) -> torch.Tensor:
        return self._probe_local_pos

    @property
    def n_probes(self) -> int:
        return self._n_probes

    @gs.assert_built
    def set_probe_gain(self, value, envs_idx: IndexType | None = None) -> None:
        """Set the per-probe measured-branch contact-depth gain for the given envs."""
        self._array.set_probe_gain(self._idx, value, envs_idx)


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
