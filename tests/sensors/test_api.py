import importlib
import math
import sys
import textwrap
from typing import NamedTuple

import numpy as np
import pytest
import torch

import genesis as gs
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
def test_lazy_sensor_discovery(show_viewer, tmp_path):
    from genesis.engine.sensors.camera import RasterizerCameraSensor
    from genesis.engine.sensors.contact_force import ContactSensor
    from genesis.engine.sensors.depth_camera import DepthCameraSensor
    from genesis.engine.sensors.imu import IMUSensor
    from genesis.engine.sensors.sensor_manager import SensorManager

    # Verify built-in registrations resolve to the exact sensor classes
    assert SensorManager.SENSOR_TYPES_MAP[gs.sensors.Contact] is ContactSensor
    assert SensorManager.SENSOR_TYPES_MAP[gs.sensors.IMU] is IMUSensor
    assert SensorManager.SENSOR_TYPES_MAP[gs.sensors.RasterizerCameraOptions] is RasterizerCameraSensor
    # DepthCamera inherits from Raycaster without re-parameterizing, registered only by sensor side
    assert SensorManager.SENSOR_TYPES_MAP[gs.sensors.DepthCamera] is DepthCameraSensor

    # Create a fake plugin package in a temp directory
    pkg_dir = tmp_path / "fake_sensor_plugin"
    pkg_dir.mkdir()

    (pkg_dir / "__init__.py").write_text("")

    (pkg_dir / "options.py").write_text(
        textwrap.dedent(
            """\
        from typing import Annotated

        from pydantic import ConfigDict, Field

        from genesis.options.sensors.options import SensorOptions

        class FakeAsset:
            def __reduce_ex__(self, protocol):
                raise TypeError("cannot pickle 'FakeAsset' object")

        class FakeSensorOptions(SensorOptions["FakeSensor"]):
            model_config = ConfigDict(arbitrary_types_allowed=True)

            assets: Annotated[tuple[FakeAsset, ...], Field(strict=False)] = ()

        class MissingSensorOptions(SensorOptions["MissingSensor"]):
            pass
        """
        )
    )

    (pkg_dir / "sensor.py").write_text(
        textwrap.dedent(
            """\
        import genesis as gs
        from genesis.engine.sensors.base_sensor import FieldSpec, Sensor, SensorArray

        from .options import FakeSensorOptions


        class FakeSensorArray(SensorArray[FakeSensorOptions]):
            def _get_field_specs(self, sensor):
                return FieldSpec((1,))

            def _update_cache(self):
                pass


        class FakeSensor(Sensor[FakeSensorOptions, FakeSensorArray]):
            pass
        """
        )
    )

    # Sibling modules failing to import, which discovery skips: one lacking a dependency, one broken
    (pkg_dir / "optional.py").write_text("import fake_sensor_plugin_missing_dependency\n")
    (pkg_dir / "broken.py").write_text("raise AttributeError('broken plugin module')\n")

    sys.path.insert(0, str(tmp_path))
    try:
        # Import ONLY the options module (not the sensor module)
        options_mod = importlib.import_module("fake_sensor_plugin.options")
        FakeSensorOptions = options_mod.FakeSensorOptions

        # Verify it's not yet registered
        assert FakeSensorOptions not in SensorManager.SENSOR_TYPES_MAP

        # Trigger lazy discovery via resolve
        sensor_cls = SensorManager._resolve_sensor_cls(FakeSensorOptions)
        assert sensor_cls.__name__ == "FakeSensor"

        # Now it should be registered
        assert SensorManager.SENSOR_TYPES_MAP[FakeSensorOptions] is sensor_cls

        # A sensor class defined nowhere is reported along with the sibling modules lacking a dependency
        with pytest.raises(gs.GenesisException, match="fake_sensor_plugin.optional"):
            SensorManager._resolve_sensor_cls(options_mod.MissingSensorOptions)

        # Verify it works end-to-end with a scene, the options holding a native object that cannot be copied
        scene = gs.Scene(show_viewer=show_viewer)
        scene.add_entity(gs.morphs.Plane())
        sensor = scene.add_sensor(FakeSensorOptions(assets=(options_mod.FakeAsset(),)))
        scene.build()
        scene.step()
        data = sensor.read()
        assert data.shape[-1] == 1
    finally:
        sys.path.remove(str(tmp_path))
        for mod_name in list(sys.modules):
            if mod_name.startswith("fake_sensor_plugin"):
                del sys.modules[mod_name]
        SensorManager.SENSOR_TYPES_MAP.pop(FakeSensorOptions, None)


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_mixed_dtype_structured_fields(sensor_types_registry, show_viewer, n_envs):
    # A custom sensor can declare heterogeneous field dtypes (uint8 RGB + float depth) via FieldSpec on a NamedTuple.
    # Hardware imperfections apply to float fields while leaving non-float fields untouched; delay and structured
    # `scene.read_sensors()` preserve each field's dtype, shape, and per-sensor slice.
    from genesis.engine.sensors.base_sensor import FieldSpec, SimpleSensor, SimpleSensorArray
    from genesis.options.sensors.options import SimpleSensorOptions

    class RGBDReturnType(NamedTuple):
        rgb: torch.Tensor
        depth: torch.Tensor

    class FakeRGBDOptions(SimpleSensorOptions["FakeRGBDSensor"]):
        res: tuple[int, int] = (2, 3)

    class FakeRGBDSensorArray(SimpleSensorArray[FakeRGBDOptions, RGBDReturnType]):
        def _get_field_specs(self, sensor):
            h, w = sensor.options.res
            return RGBDReturnType(
                rgb=FieldSpec((h, w, 3), dtype=torch.uint8),
                depth=FieldSpec((h, w), dtype=gs.tc_float),
            )

        def build(self, n_envs):
            super().build(n_envs)
            self.step_counter = 0

        def reset(self, envs_idx=None):
            super().reset(envs_idx)
            self.step_counter = 0

        def _update_raw_data(self, raw_data: RGBDReturnType):
            self.step_counter += 1
            for i_s in range(self.n_sensors):
                raw_data.rgb[:, i_s].fill_(self.step_counter + 10 * i_s)
                raw_data.depth[:, i_s].fill_(float(self.step_counter) * 0.5 + float(i_s))

    class FakeRGBDSensor(SimpleSensor[FakeRGBDOptions, FakeRGBDSensorArray]):
        pass

    DT = 1e-2
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -2.0, 1.5),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    s_plain = scene.add_sensor(
        FakeRGBDOptions(
            bias=1.0,
        )
    )
    s_delayed = scene.add_sensor(
        FakeRGBDOptions(
            delay=2 * DT,
            bias=4.0,
        )
    )
    scene.build(n_envs=n_envs)
    scene.reset()

    for _ in range(3):
        scene.step()

    plain = s_plain.read()
    plain_gt = s_plain.read_ground_truth()
    delayed = s_delayed.read()
    assert plain.rgb.dtype == torch.uint8
    # Bias applies to float depth only, leaving uint8 rgb untouched; sensor 0 and sensor 1 produce distinct values.
    assert_equal(plain.rgb, 3)
    assert_equal(plain_gt.depth, 1.5)
    assert_equal(plain.depth, 2.5)
    # Delayed sensor (index 1) reads step 1 (3 - 2): rgb = 1 + 10 = 11, depth = 1 * 0.5 + 1.0 + 4.0 = 5.5.
    assert_equal(delayed.rgb, 11)
    assert_equal(delayed.depth, 5.5)

    bulk = scene.read_sensors()[gs.sensors.types.FakeRGBDOptions]
    assert bulk.rgb.dtype == torch.uint8
    assert_equal(bulk.rgb[..., 0, :, :, :], plain.rgb)
    assert_equal(bulk.rgb[..., 1, :, :, :], delayed.rgb)
    assert_equal(bulk.depth[..., 0, :, :], plain.depth)
    assert_equal(bulk.depth[..., 1, :, :], delayed.depth)


@pytest.mark.required
def test_pipeline_contract(sensor_types_registry, tol):
    # Two synthetic sensor families share a single scene/build:
    #   * `FakePipelineSensor` is a vector sensor whose components each take a different
    #     (physics_imp, measured_only_imp, transform_alpha, hardware_imp) path, so GT-cleanliness, physics
    #     propagation through transform recurrence, the `is_measured` gate on `_apply_transform`, and HW non-
    #     compounding are all verified in one batched pass.
    #   * `FakeSimpleSensor` instances cover the return-space ring allocation paths: no-ring (delay=0,
    #     history=0), history-only ring, delay+history ring, sub-step delay, and jitter declared at build or
    #     enabled afterwards. Every instance shares the same per-class step counter, so they all see the same
    #     raw value at each step and the expected outputs are simple shifts / windows of that sequence.
    from genesis.engine.sensors.base_sensor import FieldSpec, SimpleSensor, SimpleSensorArray
    from genesis.options.sensors.options import SimpleSensorOptions

    class FakeOptions(SimpleSensorOptions["FakePipelineSensor"]):
        physics_imp: tuple[float, ...] = (0.0,)
        measured_only_imp: tuple[float, ...] = (0.0,)
        transform_alpha: tuple[float, ...] = (0.0,)
        hardware_imp: tuple[float, ...] = (0.0,)

    class FakePipelineSensorArray(SimpleSensorArray[FakeOptions]):
        def _get_field_specs(self, sensor):
            return FieldSpec((len(sensor.options.physics_imp),), elem_ndim=0)

        def build(self, n_envs):
            super().build(n_envs)
            opts = self._sensors[0].options
            self.step_counter = 0
            self.physics_imp = torch.tensor([opts.physics_imp], device=gs.device, dtype=gs.tc_float)
            self.measured_only_imp = torch.tensor([opts.measured_only_imp], device=gs.device, dtype=gs.tc_float)
            self.transform_alpha = torch.tensor([opts.transform_alpha], device=gs.device, dtype=gs.tc_float)
            self.hardware_imp = torch.tensor([opts.hardware_imp], device=gs.device, dtype=gs.tc_float)

        def reset(self, envs_idx=None):
            super().reset(envs_idx)
            self.step_counter = 0

        def _update_raw_data(self, raw_data):
            # Same scalar raw value across all components and envs; per-component divergence is introduced by the
            # downstream hook vectors. 1-indexed step.
            self.step_counter += 1
            raw_data.fill_(float(self.step_counter))

        def _apply_physics_imperfections(self, slot_0, timeline):
            slot_0.add_(self.physics_imp)

        def _apply_transform(self, data, timeline, *, is_measured):
            # Measured-only pre-acquisition contribution: exercises the `is_measured` gate.
            if is_measured:
                data.add_(self.measured_only_imp)
            # Stateful linear recurrence per component, branch-symmetric. `timeline.at(1)` is the previous step's
            # post-transform value on this branch (clean of hardware noise - the load-bearing invariant under test).
            data.add_(timeline.at(1) * self.transform_alpha)

        def _apply_hardware_imperfections(self, working_buf):
            working_buf.add_(self.hardware_imp)

    class FakePipelineSensor(SimpleSensor[FakeOptions, FakePipelineSensorArray]):
        pass

    # Each row is one (physics_imp, measured_only_imp, transform_alpha, hardware_imp) tuple. Components are
    # independent.
    paths = [
        (0.0, 0.0, 0.0, 0.0),  # identity pipeline
        (0.0, 0.0, 0.0, 100.0),  # hardware only: GT must stay clean, measured = raw + H
        (0.0, 0.0, 1.0, 0.0),  # stateful transform on both branches
        (0.0, 0.0, 1.0, 100.0),  # stateful transform + large H: HW must NOT compound through recurrence
        (5.0, 0.0, 0.0, 0.0),  # physics imperfection measured-only, no transform
        (0.0, 5.0, 0.0, 0.0),  # measured-only pre-acquisition (transform with is_measured)
        (5.0, 0.0, 1.0, 0.0),  # physics imperfection compounds through transform recurrence
        (5.0, 5.0, 1.0, 100.0),  # all four together
    ]
    P = np.array([row[0] for row in paths], dtype=gs.np_float)
    M = np.array([row[1] for row in paths], dtype=gs.np_float)
    A = np.array([row[2] for row in paths], dtype=gs.np_float)
    H = np.array([row[3] for row in paths], dtype=gs.np_float)

    # Companion simple sensor for the ring-allocation paths. No knobs, no overrides beyond raw write - the read
    # just echoes the shared per-class step counter.
    class FakeSimpleOptions(SimpleSensorOptions["FakeSimpleSensor"]):
        n_values: int = 1

    class FakeSimpleSensorArray(SimpleSensorArray[FakeSimpleOptions]):
        def _get_field_specs(self, sensor):
            return FieldSpec((sensor.options.n_values,))

        def build(self, n_envs):
            super().build(n_envs)
            self.step_counter = 0

        def reset(self, envs_idx=None):
            super().reset(envs_idx)
            self.step_counter = 0

        def _update_raw_data(self, raw_data):
            self.step_counter += 1
            raw_data.fill_(float(self.step_counter))

    class FakeSimpleSensor(SimpleSensor[FakeSimpleOptions, FakeSimpleSensorArray]):
        pass

    DT = 1e-2
    DELAY_STEPS = 2
    DEEP_DELAY_STEPS = 3
    HISTORY_LEN = 3
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())  # minimum scene; the sensors do not depend on any physics.
    sensor = scene.add_sensor(
        FakeOptions(
            physics_imp=tuple(P.tolist()),
            measured_only_imp=tuple(M.tolist()),
            transform_alpha=tuple(A.tolist()),
            hardware_imp=tuple(H.tolist()),
        )
    )
    # A sensor of three values shifts the values of the others in the storage of the array, so that each sensor must
    # read its own jitter rather than the one at its index among the values.
    s_baseline = scene.add_sensor(
        FakeSimpleOptions(
            n_values=3,
        )
    )
    s_history = scene.add_sensor(
        FakeSimpleOptions(
            history_length=HISTORY_LEN,
        )
    )
    s_delay = scene.add_sensor(
        FakeSimpleOptions(
            delay=DELAY_STEPS * DT,
        )
    )
    s_both = scene.add_sensor(
        FakeSimpleOptions(
            history_length=HISTORY_LEN,
            delay=DELAY_STEPS * DT,
        )
    )
    s_jitter = scene.add_sensor(
        FakeSimpleOptions(
            delay=DELAY_STEPS * DT,
            jitter=DT,
        )
    )
    s_late_jitter = scene.add_sensor(
        FakeSimpleOptions(
            delay=DEEP_DELAY_STEPS * DT,
        )
    )
    s_substep_delay = scene.add_sensor(
        FakeSimpleOptions(
            delay=DT / 4,
        )
    )
    scene.build()
    scene.reset()  # zero the build-warmup counter increment so step 1 sees raw = 1.
    # `set_jitter` enables jitter on a sensor built without it, so the ring reservation keys off the delay.
    # `s_late_jitter` holds the class's deepest delay, so its sampling is what wraps if the extra slot is missing.
    s_late_jitter.set_jitter(DT)
    with pytest.raises(Exception, match="read delay"):
        s_baseline.set_jitter(DT)

    # A jittered read past its delay lands one slot late with probability 1/2. Over this many reads, a seed under which
    # no read is late, which the check of the jitter below rejects, has a probability below 1e-8.
    n_steps = 32
    gt_observed = np.zeros((n_steps, len(paths)), dtype=gs.np_float)
    measured_observed = np.zeros((n_steps, len(paths)), dtype=gs.np_float)
    baseline_observed = np.zeros((n_steps, 3), dtype=gs.np_float)
    history_observed = np.zeros((n_steps, HISTORY_LEN), dtype=gs.np_float)
    delay_observed = np.zeros(n_steps, dtype=gs.np_float)
    both_observed = np.zeros((n_steps, HISTORY_LEN), dtype=gs.np_float)
    jitter_observed = np.zeros(n_steps, dtype=gs.np_float)
    late_jitter_observed = np.zeros(n_steps, dtype=gs.np_float)
    substep_delay_observed = np.zeros(n_steps, dtype=gs.np_float)
    for i in range(n_steps):
        scene.step()
        gt_observed[i] = tensor_to_array(sensor.read_ground_truth()).reshape(-1)
        measured_observed[i] = tensor_to_array(sensor.read()).reshape(-1)
        baseline_observed[i] = tensor_to_array(s_baseline.read())
        history_observed[i] = tensor_to_array(s_history.read()).reshape(-1)
        delay_observed[i] = s_delay.read().item()
        both_observed[i] = tensor_to_array(s_both.read()).reshape(-1)
        jitter_observed[i] = s_jitter.read().item()
        late_jitter_observed[i] = s_late_jitter.read().item()
        substep_delay_observed[i] = s_substep_delay.read().item()

    # Analytical expectation for the vector sensor, per component. Let raw[k] = k, and (P, M, A, H) be the per-
    # component vectors.
    # GT ring:    gt[k]  = k + A * gt[k-1]                       (raw -> transform with is_measured=False)
    # Meas ring:  m[k]   = (k + P + M) + A * m[k-1]              (raw -> physics_imp -> transform is_measured=True)
    # Measured:   meas[k] = m[k] + H                             (working buffer adds H; no compounding into m)
    gt_expected = np.zeros_like(gt_observed)
    measured_expected = np.zeros_like(measured_observed)
    gt_prev = np.zeros(len(paths), dtype=gs.np_float)
    m_prev = np.zeros(len(paths), dtype=gs.np_float)
    for k in range(1, n_steps + 1):
        gt_k = k + A * gt_prev
        m_k = (k + P + M) + A * m_prev
        gt_expected[k - 1] = gt_k
        measured_expected[k - 1] = m_k + H
        gt_prev, m_prev = gt_k, m_k

    assert_allclose(gt_observed, gt_expected, tol=tol)
    assert_allclose(measured_observed, measured_expected, tol=tol)

    # Ring-allocation paths. raw[k] = k for every FakeSimpleSensor instance (shared step counter); delayed reads
    # before slot D has been filled return zero (ring initialized to zero on reset). History reads source slots
    # `at(0..H-1)` of the return-space ring directly - i.e. the last H post-`_post_process` snapshots - without
    # additional delay shift. A sensor that configures both `delay > 0` and `history_length > 0` therefore sees
    # undelayed history alongside a delayed non-history read; this matches the implementation and is what the
    # combined test asserts.
    raw = np.arange(1, n_steps + 1, dtype=gs.np_float)
    expected_baseline = raw
    expected_delay = np.where(raw - DELAY_STEPS >= 1, raw - DELAY_STEPS, 0.0)
    expected_history = np.zeros((n_steps, HISTORY_LEN), dtype=gs.np_float)
    for k in range(1, n_steps + 1):
        for h in range(HISTORY_LEN):
            past_step = k - h
            expected_history[k - 1, h] = past_step if past_step >= 1 else 0.0

    assert_allclose(baseline_observed, expected_baseline[:, None], tol=tol)
    # A delay under half a step rounds to zero slots, so the read is undelayed.
    assert_allclose(substep_delay_observed, expected_baseline, tol=tol)
    assert_allclose(delay_observed, expected_delay, tol=tol)
    assert_allclose(history_observed, expected_history, tol=tol)
    # The combined delay + history sensor returns the same history as the history-only sensor (delay is bypassed
    # by the ring-gather history path); verify they match.
    assert_allclose(both_observed, expected_history, tol=tol)
    # `jitter == dt` shifts a read by zero or one extra slot, so every sample is bracketed by the delayed sequence and
    # the raw value one step older.
    for observed, delay_steps in ((jitter_observed, DELAY_STEPS), (late_jitter_observed, DEEP_DELAY_STEPS)):
        hi = np.where(raw - delay_steps >= 1, raw - delay_steps, 0.0)
        lo = np.where(raw - delay_steps - 1 >= 1, raw - delay_steps - 1, 0.0)
        assert ((observed >= lo) & (observed <= hi)).all()
        assert (observed < hi).any()


@pytest.mark.required
def test_pipeline_contract_uint8_delay(sensor_types_registry, tol):
    # ZOH delay sampling must work on non-float return dtypes. A sensor whose `_post_process` casts a float
    # intermediate to a `uint8` return stores `uint8` snapshots in the per-class return-space ring; delay
    # sampling reads those slots verbatim (the dtype-safe ZOH default). Verifies the slot is correctly typed
    # and the delayed values match the cast of `raw[k - delay]`.
    from genesis.engine.sensors.base_sensor import FieldSpec, SimpleSensor, SimpleSensorArray
    from genesis.options.sensors.options import SimpleSensorOptions

    class FakeQuantizedOptions(SimpleSensorOptions["FakeQuantizedSensor"]):
        pass

    class FakeQuantizedSensorArray(SimpleSensorArray[FakeQuantizedOptions]):
        def _get_field_specs(self, sensor):
            return FieldSpec((1,), dtype=torch.uint8)

        def _get_intermediate_specs(self, sensor):
            return FieldSpec((1,), dtype=gs.tc_float)

        def build(self, n_envs):
            super().build(n_envs)
            self.step_counter = 0

        def reset(self, envs_idx=None):
            super().reset(envs_idx)
            self.step_counter = 0

        def _update_raw_data(self, raw_data):
            self.step_counter += 1
            raw_data.fill_(float(self.step_counter))

        def _post_process(self, tensor, timeline, *, is_measured):
            return tensor.clamp(0, 255).to(torch.uint8)

    class FakeQuantizedSensor(SimpleSensor[FakeQuantizedOptions, FakeQuantizedSensorArray]):
        pass

    DT = 1e-2
    DELAY_STEPS = 2
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())
    sensor = scene.add_sensor(
        FakeQuantizedOptions(
            delay=DELAY_STEPS * DT,
        )
    )
    scene.build()
    scene.reset()

    n_steps = 8
    observed = np.zeros(n_steps, dtype=np.uint8)
    for i in range(n_steps):
        scene.step()
        observed[i] = sensor.read().item()

    raw = np.arange(1, n_steps + 1, dtype=np.float32)
    expected = np.where(raw - DELAY_STEPS >= 1, raw - DELAY_STEPS, 0.0).astype(np.uint8)
    assert observed.dtype == np.uint8
    assert_equal(observed, expected)


@pytest.mark.slow  # ~200s
@pytest.mark.required
def test_registered_sensors_compatibility():
    from genesis.engine.sensors.sensor_manager import SensorManager

    scene = gs.Scene(show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.0, 0.0, 0.1),
        )
    )
    sphere = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.1,
            pos=(0.2, 0.0, 0.1),
        ),
        name="sphere",
    )

    sensors = []

    for option_cls in SensorManager.SENSOR_TYPES_MAP.keys():
        sensor_kwargs = {}
        if issubclass(option_cls, gs.sensors.BaseCameraOptions):
            continue  # skip camera options
        anchor = (
            box
            if issubclass(option_cls, (gs.sensors.RigidSensorOptionsMixin, gs.sensors.RigidEntitySensorOptionsMixin))
            else None
        )
        if issubclass(option_cls, gs.sensors.Raycaster):
            sensor_kwargs.update(
                pattern=gs.sensors.raycaster.DepthCameraPattern(),
            )
        if issubclass(
            option_cls,
            (gs.sensors.SurfaceDistanceProbe, gs.sensors.ProximityTaxel, gs.sensors.ElastomerTaxel),
        ):
            sensor_kwargs.update(
                track_link_idx=gs.indices.Entity.named("sphere"),
            )
        if issubclass(option_cls, gs.sensors.TemperatureGrid):
            sensor_kwargs.update(
                default_properties=gs.sensors.TemperatureProperties(),
            )

        sensor = scene.add_sensor(anchor, option_cls(**sensor_kwargs))
        sensors.append(sensor)

    scene.build(n_envs=2)

    scene.step()
    for sensor in sensors:
        sensor.read()


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_sensor_history_length_contact_and_imu(show_viewer, tol, n_envs):
    # history_length stacks recent frames from the ring snapshot buffers.
    GRAVITY = -10.0
    DT = 1e-2
    HISTORY_LEN = 4

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, GRAVITY),
        ),
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.2),
        ),
    )

    contact_h = box.add_sensor(
        gs.sensors.Contact(
            history_length=HISTORY_LEN,
        )
    )
    imu_h = box.add_sensor(
        gs.sensors.IMU(
            history_length=HISTORY_LEN,
        )
    )
    box_far = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(2.0, 0.0, 0.2),
        ),
    )
    box_far.add_sensor(gs.sensors.IMU())
    imu_ref = box.add_sensor(gs.sensors.IMU())

    scene.build(n_envs=n_envs)

    def _expected_shape_with_history(shape: tuple[int, ...]):
        return (HISTORY_LEN, *shape) if n_envs == 0 else (n_envs, HISTORY_LEN, *shape)

    prev_c = None
    prev_i = None
    for _ in range(HISTORY_LEN * 2):
        scene.step()
        cg = contact_h.read_ground_truth()
        assert cg.shape == _expected_shape_with_history((1,))
        ig = imu_h.read_ground_truth()
        assert ig.lin_acc.shape == _expected_shape_with_history((3,))
        assert ig.ang_vel.shape == _expected_shape_with_history((3,))
        assert ig.mag.shape == _expected_shape_with_history((3,))

        assert_equal(contact_h.read(), cg)

        batch_shape = () if n_envs == 0 else (slice(None),)
        cur_slice = (*batch_shape, 0)
        prev_slice = (*batch_shape, 1)
        assert_allclose(ig.lin_acc[cur_slice], imu_ref.read_ground_truth().lin_acc, tol=tol)
        assert_allclose(ig.ang_vel[cur_slice], imu_ref.read_ground_truth().ang_vel, tol=tol)
        assert_allclose(ig.mag[cur_slice], imu_ref.read_ground_truth().mag, tol=tol)

        if prev_c is not None:
            assert_equal(cg[prev_slice], prev_c[cur_slice])
        if prev_i is not None:
            assert_allclose(ig.lin_acc[prev_slice], prev_i.lin_acc[cur_slice], tol=gs.EPS)
            assert_allclose(ig.ang_vel[prev_slice], prev_i.ang_vel[cur_slice], tol=gs.EPS)
            assert_allclose(ig.mag[prev_slice], prev_i.mag[cur_slice], tol=gs.EPS)
        prev_c = cg
        prev_i = ig

    # The IMUs of the box are not contiguous in their array, so the entity read selects both sensors and environments
    # with index tensors, keeping the history axis ahead of the sensor axis.
    if n_envs > 0:
        box_imus = box.read_sensors(envs_idx=[1, 0])[gs.sensors.types.IMU]
        assert_equal(box_imus.lin_acc[:, :, 0], imu_h.read().lin_acc[[1, 0]])


@pytest.mark.required
def test_shared_context(show_viewer):
    # Raycaster and DepthCamera are distinct sensor types that both cast against the scene geometry; they must share
    # one RaycastContext (a single BVH set) instead of each building its own, and adding an unrelated sensor type
    # (IMU) must not register any extra shared context.
    from genesis.engine.sensors.raycaster import RaycastContext

    scene = gs.Scene(show_viewer=show_viewer)
    scene.add_entity(gs.morphs.Plane())
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.4, 0.4, 0.4),
            pos=(0.0, 0.0, 1.0),
        )
    )

    raycaster = scene.add_sensor(
        gs.sensors.Raycaster(
            pattern=gs.sensors.raycaster.GridPattern(resolution=0.2, size=(0.4, 0.4), direction=(0.0, 0.0, -1.0)),
            pos_offset=(0.0, 0.0, 2.0),
        )
    )
    depth_camera = scene.add_sensor(
        gs.sensors.DepthCamera(
            pattern=gs.sensors.raycaster.DepthCameraPattern(res=(4, 4)),
            pos_offset=(0.0, 0.0, 2.0),
        )
    )
    box.add_sensor(gs.sensors.IMU())
    scene.build()

    contexts = list(raycaster._manager._shared_contexts.values())
    # Exactly one shared context instance, of type RaycastContext.
    assert len(contexts) == 1
    assert isinstance(contexts[0], RaycastContext)
    # Both raycast-casting sensor types resolve to that single instance, so they cast against the very same BVH list
    # instead of one built per sensor type.
    assert raycaster._array._raycast_context is contexts[0]
    assert depth_camera._array._raycast_context is contexts[0]

    # Functional smoke: both casters return finite hit distances after a step.
    scene.step()
    assert torch.isfinite(raycaster.read().distances).all()
    assert torch.isfinite(depth_camera.read_image()).all()


@pytest.mark.required
def test_ineffective_options():
    for name in ("resolution", "noise", "random_walk"):
        with pytest.raises(gs.GenesisException, match=name):
            gs.sensors.ContactDepthProbe(**{name: -1.0})
        with pytest.raises(gs.GenesisException, match=name):
            gs.sensors.IMU(**{f"acc_{name}": -1.0})
    with pytest.raises(gs.GenesisException, match="probe_gain_resample_range"):
        gs.sensors.ContactDepthProbe(probe_gain=2.0, probe_gain_resample_range=(0.5, 1.5))
    with pytest.raises(gs.GenesisException, match="contact_depth_query"):
        gs.sensors.ProximityTaxel(contact_depth_query="raycast")
    with pytest.raises(gs.GenesisException, match="probe_radius_noise"):
        gs.sensors.ElastomerTaxel(track_link_idx=gs.indices.Entity.named("box"), probe_radius_noise=0.01)


@pytest.mark.required
def test_imperfection_setter_input_forms(show_viewer, tol):
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.6, -0.6, 0.4),
            camera_lookat=(0.0, 0.0, 0.05),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.049),
        ),
    )
    imu = box.add_sensor(gs.sensors.IMU())
    probe = box.add_sensor(
        gs.sensors.ContactDepthProbe(
            probe_local_pos=((0.0, 0.0, -0.05),),
            probe_radius=0.01,
            bias=-0.01,
        )
    )
    # A grid of probes, one row of two
    probes_grid = box.add_sensor(
        gs.sensors.ContactDepthProbe(
            probe_local_pos=(((0.02, 0.0, -0.05), (-0.02, 0.0, -0.05)),),
            probe_radius=0.01,
            probe_gain=(1.0, 2.0),
        )
    )
    scene.build(n_envs=2)

    scene.step()
    assert_allclose(probe.read() - probe.read_ground_truth(), -0.01, tol=tol)
    assert (probes_grid.read_ground_truth() > 0.0).all()
    assert_allclose(probes_grid.read(), torch.tensor((1.0, 2.0)) * probes_grid.read_ground_truth().cpu(), tol=tol)

    # One value per element, in a list holding tensors on the device
    imu.set_bias([torch.tensor(0.1 * (i + 1), dtype=gs.tc_float, device=gs.device) for i in range(9)])
    scene.step()
    for i, (measured, ground_truth) in enumerate(zip(imu.read(), imu.read_ground_truth())):
        assert_allclose(measured - ground_truth, (0.3 * i + 0.1, 0.3 * i + 0.2, 0.3 * i + 0.3), tol=tol)

    # A scalar of any type sets every element of a sensor with several fields
    for bias in (0.1, np.float32(0.2), torch.tensor(0.3, dtype=gs.tc_float, device=gs.device)):
        imu.set_bias(bias)
        scene.step()
        for measured, ground_truth in zip(imu.read(), imu.read_ground_truth()):
            assert_allclose(measured - ground_truth, bias, tol=tol)
    # A rejected value leaves the previous one in place
    with pytest.raises(gs.GenesisException, match="imperfection values"):
        imu.set_bias((1.0,) * 10)
    for setter in (imu.set_bias, imu.set_acc_cross_axis_coupling, imu.set_jitter):
        for value in (float("nan"), torch.tensor(float("nan"))):
            with pytest.raises(gs.GenesisException, match="must be finite"):
                setter(value)
    scene.step()
    assert_allclose(imu.read().lin_acc - imu.read_ground_truth().lin_acc, 0.3, tol=tol)
    # A jitter longer than the step is refused, even as a tensor on the device
    with pytest.raises(gs.GenesisException, match="simulation step"):
        imu.set_jitter(torch.tensor(2.0 * scene.dt, device=gs.device))

    # One value per environment for a sensor holding a single element
    probe.set_bias((0.01, 0.02))
    scene.step()
    assert_allclose(probe.read() - probe.read_ground_truth(), ((0.01,), (0.02,)), tol=tol)
    probe.set_bias(0.0)

    # A selection of environments leaves the others as they were. Every reading of the selected one is quantized to a
    # multiple of the resolution, and a noise or a random walk makes only its readings leave the ground truth.
    depth = probe.read_ground_truth()
    probe.set_resolution(1.0, envs_idx=1)
    scene.step()
    assert_allclose(probe.read()[0], probe.read_ground_truth()[0], tol=tol)
    assert (depth > 0.0).all()
    assert_equal(probe.read()[1], 0.0)
    probe.set_resolution(0.0)
    for setter in (probe.set_noise, probe.set_random_walk):
        with pytest.raises(gs.GenesisException, match="at least 0.0"):
            setter(-1.0)
        setter(1.0, envs_idx=1)
        scene.step()
        error = probe.read() - probe.read_ground_truth()
        assert_allclose(error[0], 0.0, tol=tol)
        assert (error[1].abs() > 1e-4).all()
        setter(0.0)
        scene.reset()
        scene.step()
    with pytest.raises(gs.GenesisException, match="at least 0.0"):
        probe.set_resolution(-1.0)

    # The gain scales the measured depth of each probe: a scalar of any type, or a grid per environment
    probes_grid.set_probe_gain(np.float32(2.0))
    scene.step()
    depth = probes_grid.read_ground_truth()
    assert (depth > 0.0).all()
    assert_allclose(probes_grid.read(), 2.0 * depth, tol=tol)
    gains = torch.tensor(((1.0, 2.0), (3.0, 4.0)), dtype=gs.tc_float, device=gs.device)[:, None, :]
    probes_grid.set_probe_gain(gains)
    scene.step()
    assert_allclose(probes_grid.read(), gains * probes_grid.read_ground_truth(), tol=tol)
    # A rejected gain leaves the previous one in place
    with pytest.raises(gs.GenesisException, match="probe_gain"):
        probes_grid.set_probe_gain(0.0)
    scene.step()
    assert_allclose(probes_grid.read(), gains * probes_grid.read_ground_truth(), tol=tol)
    with pytest.raises(gs.GenesisException, match="expected 2 values"):
        probes_grid.set_probe_gain(())


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 3])
def test_read_sensors_bulk_api(show_viewer, n_envs):
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.5, 1.0),
            camera_lookat=(0.25, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    box_a = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.049),
        ),
    )
    box_b = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.5, 0.0, 0.049),
        ),
    )

    # Diverse sensor set covering multiple dtypes (float for IMU/ContactForce, bool for Contact, uint8 for the static
    # camera). IMUs are intentionally interleaved across box_a and box_b to verify that sensor.idx and array storage
    # preserve insertion order without sorting by entity_idx.
    imu_a1 = box_a.add_sensor(gs.sensors.IMU())
    imu_b = box_b.add_sensor(
        gs.sensors.IMU(
            acc_bias=(0.1, 0.2, 0.3),
        )
    )
    imu_a2 = box_a.add_sensor(gs.sensors.IMU())
    force_a = box_a.add_sensor(gs.sensors.ContactForce())
    force_b = box_b.add_sensor(gs.sensors.ContactForce())
    contact_a = box_a.add_sensor(gs.sensors.Contact())
    contact_b = box_b.add_sensor(gs.sensors.Contact())
    static_cam = scene.add_sensor(
        gs.sensors.RasterizerCameraOptions(
            res=(32, 32),
        ),
    )
    # Packed layouts: joint torques flatten every DOF of every sensor into one axis, and taxels pack their probes. Each
    # type mixes sensors with and without history, so its reads carry a history axis that every sensor fills. The
    # taxels of box_a are not contiguous, so its read selects them by index along with the history axis. The biases
    # set the measured readings apart from the ground truth.
    HISTORY_LEN = 3
    torque_a = box_a.add_sensor(
        gs.sensors.JointTorque(
            dofs_idx_local=gs.indices.Dof.at([0, 1]),
            history_length=HISTORY_LEN,
        )
    )
    torque_b = box_b.add_sensor(
        gs.sensors.JointTorque(
            bias=0.5,
        )
    )
    taxel_a = box_a.add_sensor(
        gs.sensors.KinematicTaxel(
            probe_local_pos=((0.02, 0.02, -0.05), (-0.02, 0.0, -0.05)),
            probe_radius=0.01,
            history_length=HISTORY_LEN,
        )
    )
    taxel_b = box_b.add_sensor(
        gs.sensors.KinematicTaxel(
            probe_local_pos=((0.0, 0.0, -0.05),),
            probe_radius=0.01,
        )
    )
    taxel_a2 = box_a.add_sensor(
        gs.sensors.KinematicTaxel(
            probe_local_pos=((0.0, -0.02, -0.05),),
            probe_radius=0.01,
            bias=0.25,
        )
    )

    all_sensors = [imu_a1, imu_b, imu_a2, force_a, force_b, contact_a, contact_b, static_cam]
    all_sensors += [torque_a, torque_b, taxel_a, taxel_b, taxel_a2]
    scene.build(n_envs=n_envs)
    # sensor.idx and idx_local stay in insertion order after build (not sorted by entity)
    assert [s.idx for s in all_sensors] == list(range(len(all_sensors)))
    assert [imu.idx_local for imu in (imu_a1, imu_b, imu_a2)] == [0, 1, 2]
    assert scene.sensors == all_sensors
    # Forces differing per environment and per DOF make every environment and every sensor read distinct values
    force = 0.1 * torch.arange(1, 7, dtype=gs.tc_float, device=gs.device)
    if n_envs > 0:
        force = force * torch.arange(1, n_envs + 1, dtype=gs.tc_float, device=gs.device)[:, None]
    past_readings = []
    for i_step in range(HISTORY_LEN + 1):
        box_a.control_dofs_force((i_step + 1) * force)
        box_b.control_dofs_force(-(i_step + 1) * force)
        scene.step()
        past_readings.append((torque_a.read(), taxel_a.read()))

    assert box_a.sensors == [imu_a1, imu_a2, force_a, contact_a, torque_a, taxel_a, taxel_a2]
    assert box_b.sensors == [imu_b, force_b, contact_b, torque_b, taxel_b]

    # Scene-wide read returns every sensor class; per-entity reads exclude classes absent on that entity.
    scene_data = scene.read_sensors()
    a_data = box_a.read_sensors()
    b_data = box_b.read_sensors()
    assert set(scene_data.keys()) == {
        gs.sensors.types.IMU,
        gs.sensors.types.ContactForce,
        gs.sensors.types.Contact,
        gs.sensors.types.RasterizerCameraOptions,
        gs.sensors.types.JointTorque,
        gs.sensors.types.KinematicTaxel,
    }
    entity_types = {
        gs.sensors.types.IMU,
        gs.sensors.types.ContactForce,
        gs.sensors.types.Contact,
        gs.sensors.types.JointTorque,
        gs.sensors.types.KinematicTaxel,
    }
    assert set(a_data.keys()) == entity_types
    assert set(b_data.keys()) == entity_types

    # Storage stays in insertion order: IMU columns are [imu_a1, imu_b, imu_a2], so box_a gathers [0, 2] and box_b
    # slices [1:2]. ContactForce and Contact are contiguous per entity.
    for scene_field, a_field, b_field in zip(
        scene_data[gs.sensors.types.IMU], a_data[gs.sensors.types.IMU], b_data[gs.sensors.types.IMU]
    ):
        assert_equal(a_field, scene_field[..., [0, 2], :])
        assert_equal(b_field, scene_field[..., 1:2, :])
    assert_equal(a_data[gs.sensors.types.ContactForce], scene_data[gs.sensors.types.ContactForce][..., 0:1, :])
    assert_equal(b_data[gs.sensors.types.ContactForce], scene_data[gs.sensors.types.ContactForce][..., 1:2, :])
    assert_equal(a_data[gs.sensors.types.Contact], scene_data[gs.sensors.types.Contact][..., 0:1, :])
    assert_equal(b_data[gs.sensors.types.Contact], scene_data[gs.sensors.types.Contact][..., 1:2, :])

    # Individual sensor reads must agree with bulk reads, indexed by public `idx_local`.
    for imu in (imu_a1, imu_b, imu_a2):
        reading = imu.read()
        assert_equal(scene_data[gs.sensors.types.IMU].lin_acc[..., imu.idx_local, :], reading.lin_acc)
        assert_equal(scene_data[gs.sensors.types.IMU].ang_vel[..., imu.idx_local, :], reading.ang_vel)
        assert_equal(scene_data[gs.sensors.types.IMU].mag[..., imu.idx_local, :], reading.mag)
    for force in (force_a, force_b):
        assert_equal(scene_data[gs.sensors.types.ContactForce][..., force.idx_local, :], force.read())
    assert_equal(scene_data[gs.sensors.types.Contact][..., 0, :], contact_a.read())
    assert_equal(scene_data[gs.sensors.types.Contact][..., 1, :], contact_b.read())
    assert_equal(scene_data[gs.sensors.types.RasterizerCameraOptions].rgb[..., 0, :, :, :], static_cam.read().rgb)

    # Ground-truth bulk read matches individual ground-truth reads
    gt_scene_data = scene.read_sensors(is_ground_truth=True)
    assert_equal(gt_scene_data[gs.sensors.types.IMU].lin_acc[..., 0, :], imu_a1.read_ground_truth().lin_acc)
    assert_equal(
        box_a.read_sensors(is_ground_truth=True)[gs.sensors.types.Contact][..., 0, :], contact_a.read_ground_truth()
    )

    # `read_sensors` always returns fresh tensors independent of internal sensor storage. Verified on both IMU
    # (identity `_post_process`, intermediate-space ring) and Contact (overridden `_post_process`, return-space ring).
    for type_tag, leaf_fn in (
        (gs.sensors.types.IMU, lambda x: x.lin_acc),
        (gs.sensors.types.Contact, lambda x: x),
    ):
        scene_a = leaf_fn(scene.read_sensors()[type_tag])
        scene_b = leaf_fn(scene.read_sensors()[type_tag])
        entity_a = leaf_fn(box_a.read_sensors()[type_tag])
        assert scene_a.untyped_storage().data_ptr() != scene_b.untyped_storage().data_ptr()
        assert scene_a.untyped_storage().data_ptr() != entity_a.untyped_storage().data_ptr()

    # History slot k holds the reading of k steps ago, on packed layouts too
    torque_history, taxel_history = torque_a.read(), taxel_a.read()
    for k in range(HISTORY_LEN):
        past_torque, past_taxel = past_readings[-1 - k]
        assert_equal(torque_history[..., k, :], past_torque[..., 0, :])
        assert_equal(taxel_history.force[..., k, :, :], past_taxel.force[..., 0, :, :])
    assert (torque_history[..., 0, :] != torque_history[..., 1, :]).all()

    types_sensors = {
        gs.sensors.types.IMU: ((imu_a1, imu_b, imu_a2), None),
        gs.sensors.types.ContactForce: ((force_a, force_b), None),
        gs.sensors.types.Contact: ((contact_a, contact_b), None),
        gs.sensors.types.RasterizerCameraOptions: ((static_cam,), None),
        gs.sensors.types.JointTorque: ((torque_a, torque_b), 0),
        gs.sensors.types.KinematicTaxel: ((taxel_a, taxel_b, taxel_a2), 1),
    }
    envs_selections = [(None, slice(None))]
    if n_envs > 0:
        envs_selections += [
            (1, [1]),
            (-1, [2]),
            ([2, 0], [2, 0]),
            (slice(1, 3), [1, 2]),
            (torch.tensor([2, 0], device=gs.device), [2, 0]),
            (torch.tensor([True, False, True], device=gs.device), [0, 2]),
        ]
    n_batch_dims = int(n_envs > 0)

    # A sensor read with envs_idx returns the rows of the full read that envs_idx selects.
    for sensor in all_sensors:
        for read in (sensor.read, sensor.read_ground_truth):
            full_fields = read()
            full_fields = full_fields if isinstance(full_fields, tuple) else (full_fields,)
            for envs_idx, envs_rows in envs_selections:
                fields = read(envs_idx)
                fields = fields if isinstance(fields, tuple) else (fields,)
                for field, full_field in zip(fields, full_fields):
                    assert_equal(field, full_field[envs_rows] if n_envs > 0 else full_field)

    # The bulk read of the scene, or of an entity for its own sensors, holds one aggregate per sensor type. Along the
    # sensor axis of an aggregate, the sensors follow their idx_local, each taking one slot. In a packed type a sensor
    # takes one slot per element instead, its elements being its dimensions before the last `elem_ndim`. A sensor
    # without history sits at slot 0 of the history axis of its type.
    for is_ground_truth in (False, True):
        for envs_idx, _ in envs_selections:
            for owner in (scene, box_a, box_b):
                aggregates = owner.read_sensors(envs_idx=envs_idx, is_ground_truth=is_ground_truth)
                for type_tag, (sensors, elem_ndim) in types_sensors.items():
                    sensors = [sensor for sensor in sensors if owner is scene or sensor.entity is owner]
                    assert (type_tag in aggregates) == bool(sensors)
                    if not sensors:
                        continue
                    type_has_history = any(sensor.options.history_length > 0 for sensor in sensors)
                    type_fields = aggregates[type_tag]
                    type_fields = type_fields if isinstance(type_fields, tuple) else (type_fields,)
                    slot = 0
                    for sensor in sensors:
                        fields = sensor.read_ground_truth(envs_idx) if is_ground_truth else sensor.read(envs_idx)
                        fields = fields if isinstance(fields, tuple) else (fields,)
                        is_history_slot_0 = type_has_history and sensor.options.history_length == 0
                        sensor_axis = n_batch_dims + (type_has_history and not is_history_slot_0)
                        for type_field, field in zip(type_fields, fields):
                            if is_history_slot_0:
                                type_field = type_field.select(n_batch_dims, 0)
                            sensor_shape = field.shape[sensor_axis:]
                            if elem_ndim is None:
                                n_slots = 1
                                sensor_slots = type_field.select(sensor_axis, slot)
                            else:
                                n_slots = math.prod(sensor_shape[: len(sensor_shape) - elem_ndim])
                                sensor_slots = type_field.narrow(sensor_axis, slot, n_slots).reshape(field.shape)
                            assert_equal(sensor_slots, field)
                        slot += n_slots

    # Invalid envs_idx raises
    if n_envs > 0:
        with pytest.raises(gs.GenesisException, match="out of range"):
            imu_a1.read(envs_idx=n_envs)
        with pytest.raises(gs.GenesisException, match="out of range"):
            imu_a1.set_noise(0.1, envs_idx=n_envs)
    else:
        with pytest.raises(gs.GenesisException, match="non-parallelized"):
            imu_a1.read(envs_idx=0)
        with pytest.raises(gs.GenesisException, match="non-parallelized"):
            imu_a1.set_noise(0.1, envs_idx=0)


@pytest.mark.required
def test_sensor_options_reuse(show_viewer, tol):
    # The same options, reused across scenes whose identical entities are added in a different order
    contact_options = gs.sensors.Contact()
    force_options = gs.sensors.ContactForce()
    imu_options = gs.sensors.IMU(
        pos_offset=(0.05, 0.0, 0.0),
    )

    readings_by_order = []
    for is_box1_first in (True, False):
        scene = gs.Scene(
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(1.5, -1.5, 1.0),
                camera_lookat=(0.0, 0.3, 0.0),
            ),
            show_viewer=show_viewer,
        )
        scene.add_entity(
            gs.morphs.Plane(),
        )
        boxes = [
            scene.add_entity(
                gs.morphs.Box(
                    size=(0.2, 0.2, 0.2),
                ),
            )
            for _ in range(2)
        ]
        box1, box2 = boxes if is_box1_first else boxes[::-1]
        sensors = (
            box1.add_sensor(contact_options),
            box1.add_sensor(force_options),
            box1.base_link.add_sensor(imu_options),
            scene.add_sensor(box2, imu_options),
        )
        scene.build(n_envs=2)
        box1.set_mass(1.0)
        box1.set_pos((0.0, 0.0, 0.15))
        box2.set_pos((0.0, 0.6, 0.5))
        for _ in range(20):
            scene.step()
        readings_by_order.append([sensor.read() for sensor in sensors])

    readings_box1_first, readings_box2_first = readings_by_order
    assert readings_box1_first[0].all()
    for reading_box1_first, reading_box2_first in zip(readings_box1_first, readings_box2_first):
        assert_allclose(reading_box1_first, reading_box2_first, tol=tol)
