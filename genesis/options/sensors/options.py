from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple

import numpy as np

from pydantic import BeforeValidator, Field, StrictBool, StrictInt, field_validator

import genesis as gs
from genesis.typing import (
    FArrayType,
    Grid3DFloatType,
    LaxVec3FType,
    NonNegativeFloat,
    NonNegativeInt,
    OptionalIArrayType,
    PositiveFArrayType,
    PositiveFGridType,
    PositiveFloat,
    PositiveVec3IType,
    RotationMatrixType,
    StrEnumType,
    UnitInterval,
    UnitIntervalVec3Type,
    UnitIntervalVec4Type,
    UnitVec3FArrayType,
    UnitVec3FGridType,
    UnitVec3FType,
    Vec2FType,
    Vec3FArrayType,
    Vec3FGridType,
    Vec3FType,
    Vec4FType,
    is_sequence,
)
from genesis.utils.warnings import warn_once

from .. import indices
from ..options import Options
from .raycaster import DepthCameraPattern, RaycastPattern

if TYPE_CHECKING:
    from genesis.engine.sensors.base_sensor import Sensor
    from genesis.engine.sensors.contact_force import ContactForceSensor, ContactSensor
    from genesis.engine.sensors.imu import IMUSensor
    from genesis.engine.sensors.raycaster import RaycasterSensor
    from genesis.engine.sensors.surface_distance_probe import SurfaceDistanceProbeSensor
    from genesis.engine.sensors.temperature import TemperatureGridSensor

    NonNegativeUnboundedFloat = float
    LaxNonNegativeUnboundedVec3FType = Vec3FType | float
else:
    NonNegativeUnboundedFloat = Annotated[float, Field(ge=0, strict=False)]
    LaxNonNegativeUnboundedVec3FType = Annotated[
        tuple[NonNegativeUnboundedFloat, NonNegativeUnboundedFloat, NonNegativeUnboundedFloat],
        BeforeValidator(lambda v: v if is_sequence(v) else (v,) * 3),
        Field(strict=False),
    ]
CrossCouplingAxisType = RotationMatrixType | UnitIntervalVec3Type | float


def _coerce_link_idx(item: Any) -> Any:
    # A raw index keeps the meaning that the name of its option gives it, the index of a link in the solver the sensor
    # reads. The key -1 of the properties of a temperature grid has a warning of its own (see 'TemperatureGrid').
    if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
        if item == -1:
            return -1
        msg = (
            "Raw link indices in sensor options are deprecated, since they depend on the order entities are added in. "
            "Select links with gs.indices.Link.named(...), or all the links of some entities with "
            "gs.indices.Entity.named(...), instead."
        )
        warn_once(_coerce_link_idx, msg)
        return indices._SolverLink(idx=int(item))
    # A selector of entities stands for all their links
    if isinstance(item, indices._Selection) and not isinstance(item, indices._SolverLink):
        return indices.Link._coerce(item)
    return item


def _coerce_dofs_idx(value: Any) -> Any:
    # Raw indices keep the meaning that the name of their option gives them, local DOF indices of the entity, and a
    # selector of entities or joints stands for all their DOFs
    if value is None:
        return value
    if isinstance(value, indices._Selection):
        return indices.Dof._coerce(value)
    msg = (
        "Raw DOF indices in sensor options are deprecated. Select DOFs with gs.indices.Dof or gs.indices.Joint instead."
    )
    warn_once(_coerce_dofs_idx, msg)
    return indices.Dof.at(value)


LinkIdxType = Annotated[indices.Link | indices._SolverLink, BeforeValidator(_coerce_link_idx)]
LinksIdxType = Annotated[
    tuple[LinkIdxType, ...],
    BeforeValidator(lambda value: value if is_sequence(value) else (value,)),
    Field(strict=False),
]


def _check_len_match(value, expected_len: int, name: str, ref_name: str):
    if isinstance(value, Sequence) and len(value) != expected_len:
        gs.raise_exception(
            f"{name} must have the same length as {ref_name} when {name} is array-like. "
            f"Got {len(value)} {name} and {expected_len} {ref_name}."
        )


class SensorOptions[SensorT: "Sensor"](Options):
    """
    Base class for all sensor options.

    Each sensor type has its own options class that inherits from this class. The sensor handle class registers
    itself via ``Sensor.__init_subclass__`` when parameterized with this options class and its array, e.g.
    ``class MySensor(Sensor[MyOptions, MySensorArray]): ...``

    Parameters
    ----------
    history_length : NonNegativeInt
        The length of the history to store. Defaults to 0 (no history).
    delay : float, optional
        The read delay time in seconds. Data read will be outdated by this amount. Defaults to 0.0 (no delay).
    jitter : float, optional
        The jitter in seconds modeled as a random additive delay sampled uniformly in ``[0, jitter)`` each step.
        Jitter cannot be greater than delay.
    draw_debug : bool
        Whether the readings of the sensor are drawn as markers, which the interactive viewer and the debug cameras
        draw. Defaults to False.
    """

    history_length: NonNegativeInt = 0
    delay: NonNegativeFloat = 0.0
    jitter: NonNegativeFloat = 0.0
    draw_debug: StrictBool = False
    # Deprecated (see 'Scene.add_sensor'), -1 or None for a static sensor
    entity_idx: StrictInt = Field(default=-1, ge=-1, exclude=True, repr=False)

    @field_validator("entity_idx", mode="before")
    @classmethod
    def _normalize_entity_idx(cls, value):
        return -1 if value is None else value

    def model_post_init(self, context: Any) -> None:
        if self.jitter > self.delay:
            gs.raise_exception(f"{type(self).__name__}: Jitter must be less than or equal to read delay.")


class KinematicSensorOptionsMixin[SensorT: "Sensor"](SensorOptions[SensorT]):
    """
    Base options class for sensors attached to a KinematicEntity (or any subclass, including RigidEntity).

    Use this base for sensors whose output is purely kinematic and does not depend on physics-derived quantities like
    contact forces or inertial dynamics.

    The offsets of the sensor are taken in the frame of the link it is attached to (see ``Scene.add_sensor``), so the
    same options attach the same sensor to the same link of any identical entity.

    Parameters
    ----------
    pos_offset : array-like[float, float, float], optional
        The positional offset of the sensor from the link.
    euler_offset : array-like[float, float, float], optional
        The rotational offset of the sensor from the link in degrees.
    """

    link_idx_local: NonNegativeInt = Field(default=0, exclude=True, repr=False)
    pos_offset: Vec3FType = (0.0, 0.0, 0.0)
    euler_offset: Vec3FType = (0.0, 0.0, 0.0)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.model_fields_set.intersection(("entity_idx", "link_idx_local")):
            msg = (
                "'entity_idx' and 'link_idx_local' are deprecated. Add the sensor with 'entity.add_sensor(...)' or "
                "'link.add_sensor(...)' instead."
            )
            warn_once(type(self), msg)


class RigidSensorOptionsMixin[SensorT: "Sensor"](KinematicSensorOptionsMixin[SensorT]):
    """
    Options for sensors that require a RigidEntity specifically (e.g. contact, contact force, IMU, tactile).

    Any sensor whose output depends on physics quantities (contact pairs, friction, inertial dynamics) belongs
    here.
    """


class RigidEntitySensorOptionsMixin[SensorT: "Sensor"](RigidSensorOptionsMixin[SensorT]):
    """
    Options for a sensor that measures nothing without a RigidEntity.

    The attachment is mandatory: the sensor is attached to a RigidEntity or one of its links, static sensors are not
    allowed. Such are the joint-space sensors, bound to a whole entity, and the sensors measuring a quantity of their
    link (contacts, contact force, temperature).

    The link offset parameters are inherited from RigidSensorOptionsMixin but ignored by joint-space sensors.
    """


class ContactFilterOptionsMixin[SensorT: "Sensor"](RigidSensorOptionsMixin[SensorT]):
    """
    Shared options for the contact sensors whose reading can be scoped to ignore contacts with chosen counterpart
    links -- Contact, ContactForce, and the contact-driven tactile probes (ContactProbe, ContactDepthProbe,
    KinematicTaxel).

    Parameters
    ----------
    filter_link_idx : gs.indices.Entity | gs.indices.Link | sequence of them, optional
        The links whose contacts with the sensor link are ignored, the sensor behaving as if they were not touching.
        Use it to scope a reading to a chosen set of contacts (e.g. force on a foot from the ground, excluding
        self-contact). An entity selector stands for all the links of its entities. Default is empty, so every contact
        with the sensor link counts.
    """

    filter_link_idx: LinksIdxType = ()


class SimpleSensorOptions[SensorT: "Sensor"](SensorOptions[SensorT]):
    """
    Options carrying SimpleSensor's imperfection parameters.

    Interpreted by ``_apply_hardware_imperfections`` as perturbations introduced by the embedded sampler when it
    snapshots the sensor into shared memory. Inherited by every ``SimpleSensor``-derived options class but the IMU,
    which derives them from those of its instruments; Camera (deriving from ``Sensor`` directly) stays on plain
    ``SensorOptions``.

    Parameters
    ----------
    resolution : float | array-like[float, ...], optional
        The measurement resolution of the sensor (smallest increment of change in the sensor reading).
        Default is 0.0, which means no quantization is applied.
    bias : float | array-like[float, ...], optional
        The constant additive bias of the sensor.
    noise : float | array-like[float, ...], optional
        The standard deviation of the additive white noise.
    random_walk : float | array-like[float, ...], optional
        The standard deviation of the random walk, which acts as accumulated bias drift.
    """

    resolution: FArrayType | float = 0.0
    bias: FArrayType | float = 0.0
    noise: FArrayType | float = 0.0
    random_walk: FArrayType | float = 0.0


class ProbeSensorOptionsMixin[SensorT: "Sensor"](SensorOptions[SensorT]):
    """
    Base options class for sensors that use local probe points.

    Parameters
    ----------
    probe_local_pos : array-like[array-like[float, float, float]] or shape ``(M, N, 3)`` grid
        Probe positions in link-local frame. Either a flat ``(N, 3)`` set or a 2D grid ``(M, N, 3)``; the
        ``read()`` output is reshaped back to match this layout.
    probe_radius : float | array-like[float] or shape ``(M, N)`` grid
        Probe sensing radius in meters. A scalar is shared by every probe; an array (or grid) must match the
        layout of ``probe_local_pos``.
    probe_radius_noise : float
        Additive radius noise in meters used by kernels whose measured branch depends on effective probe radius.
    debug_probe_color : array-like[float, float, float]
        RGB color for debug probe spheres (no alpha; the center sphere is drawn opaque and the outer sphere uses
        ``debug_probe_sphere_opacity``).
    debug_probe_center_radius : float
        Radius in meters of the small opaque marker sphere drawn at each probe position.
    debug_probe_sphere_opacity : float
        Alpha (0..1) of the outer translucent sphere drawn at each probe's sensing radius. Set to ``0.0`` to skip.
    """

    probe_local_pos: Vec3FArrayType | Vec3FGridType = ((0.0, 0.0, 0.0),)
    probe_radius: PositiveFloat | PositiveFArrayType | PositiveFGridType = 0.01
    probe_radius_noise: NonNegativeFloat = 0.0
    debug_probe_color: UnitIntervalVec3Type = (0.2, 0.4, 1.0)
    debug_probe_center_radius: PositiveFloat = 0.0008
    debug_probe_sphere_opacity: UnitInterval = 0.3

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        n_probes = int(np.prod(np.asarray(self.probe_local_pos).shape[:-1]))
        if isinstance(self.probe_radius, Sequence):
            if np.asarray(self.probe_radius).size != n_probes:
                gs.raise_exception(
                    f"probe_radius shape {np.asarray(self.probe_radius).shape} must contain "
                    f"{n_probes} entries to match probe_local_pos."
                )


class ProbesWithNormalSensorOptionsMixin[SensorT: "Sensor"](ProbeSensorOptionsMixin[SensorT]):
    """
    Probe options for sensors that also define one normal per probe, or one shared normal.
    """

    probe_local_normal: UnitVec3FType | UnitVec3FArrayType | UnitVec3FGridType = (0.0, 0.0, 1.0)

    @property
    def _is_probe_local_normal_required(self) -> bool:
        """Override in subclasses where ``probe_local_normal`` is only consumed by an opt-in mode (e.g. raycast
        contact-depth queries).

        When ``False``, the per-probe shape validation in ``model_post_init`` is skipped -- sensors that never read
        the normal don't surface confusing length errors for the default value.
        """
        return True

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if not self._is_probe_local_normal_required:
            return
        n_probes = int(np.prod(np.asarray(self.probe_local_pos).shape[:-1]))
        normals = np.asarray(self.probe_local_normal)
        if normals.ndim > 1 and normals.size // 3 != n_probes:
            gs.raise_exception(
                "probe_local_normal must be one normal or contain one normal per probe. "
                f"Got normal shape {normals.shape} for {n_probes} probes."
            )


class JointTorque(RigidEntitySensorOptionsMixin["JointTorqueSensor"], SimpleSensorOptions["JointTorqueSensor"]):
    """
    Actuator output effort sensor for rigid entities (torque for revolute DOFs, force for prismatic DOFs).

    Models the generalized effort at each joint's gearbox output shaft:

        actuator_force = tau_control - armature * qacc + tau_frictionloss + tau_damping

    where ``qacc`` is the constraint-solved joint acceleration, ``armature`` the per-DOF armature inertia,
    ``tau_frictionloss`` the Coulomb friction constraint effort (negative when opposing motion), and
    ``tau_damping = -damping * vel`` the viscous passive effort. Gravity, Coriolis and contact loads are thus
    captured implicitly.

    Parameters
    ----------
    dofs_idx_local : gs.indices.Dof | gs.indices.Joint, optional
        The DOFs of the entity to measure, a joint selector standing for all the DOFs of its joints. Defaults to every
        DOF of the entity.
    """

    dofs_idx_local: Annotated[indices.Dof | None, BeforeValidator(_coerce_dofs_idx)] = None


class Contact(
    RigidEntitySensorOptionsMixin["ContactSensor"],
    ContactFilterOptionsMixin["ContactSensor"],
    SimpleSensorOptions["ContactSensor"],
):
    """
    Sensor that returns bool based on whether associated RigidLink is in contact.

    Parameters
    ----------
    threshold : float, optional
        The bool-conversion threshold applied at read time to the underlying float contact magnitude
        (kernel produces float). A bin reads ``True`` iff its magnitude exceeds this value. Default
        ``0.0`` so any positive magnitude registers as contact.
    debug_sphere_radius : float, optional
        The radius of the debug sphere. Defaults to 0.05.
    debug_color : array-like[float, float, float, float], optional
        The rgba color of the debug sphere. Defaults to (1.0, 0.0, 1.0, 0.5).
    """

    threshold: NonNegativeFloat = 0.0
    debug_sphere_radius: PositiveFloat = 0.05
    debug_color: UnitIntervalVec4Type = (1.0, 0.0, 1.0, 0.5)


class ContactForce(
    RigidEntitySensorOptionsMixin["ContactForceSensor"],
    ContactFilterOptionsMixin["ContactForceSensor"],
    SimpleSensorOptions["ContactForceSensor"],
):
    """
    Sensor that returns the total contact force being applied to the associated RigidLink in its local frame.

    Parameters
    ----------
    min_force : float | array-like[float, float, float], optional
        The minimum detectable absolute force per each axis. Values below this will be treated as 0. Default is 0.
    max_force : float | array-like[float, float, float], optional
        The maximum output absolute force per each axis. Values above this will be clipped. Default is infinity.
    debug_color : array-like[float, float, float, float], optional
        The rgba color of the debug arrow. Defaults to (1.0, 0.0, 1.0, 0.5).
    debug_scale : float, optional
        The scale factor for the debug force arrow. Defaults to 0.01.
    """

    resolution: LaxVec3FType = 0.0

    min_force: LaxNonNegativeUnboundedVec3FType = 0.0
    max_force: LaxNonNegativeUnboundedVec3FType = np.inf

    debug_color: UnitIntervalVec4Type = (1.0, 0.0, 1.0, 0.5)
    debug_scale: PositiveFloat = 0.01

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if np.any(np.array(self.max_force) <= np.array(self.min_force)):
            gs.raise_exception(f"min_force should be less than max_force, got: {self.min_force} and {self.max_force}")


class TemperatureProperties(NamedTuple):
    """
    Material properties for temperature sensor.

    Parameters
    ----------
    base_temperature: float
        The base temperature of the material in Celsius.
    conductivity: float
        The conductivity of the material in W/(m*K)
    density: float
        The density of the material in kilograms per cubic meter.
    specific_heat: float
        The specific heat of the material in J/(kg*C).
    emissivity: float
        The emissivity of the material, between 0 and 1.
    """

    base_temperature: float = 21.0
    conductivity: float = 50.0
    density: float = 1000.0
    specific_heat: float = 1.0
    emissivity: float = 0.9


class TemperatureGrid(
    RigidEntitySensorOptionsMixin["TemperatureGridSensor"], SimpleSensorOptions["TemperatureGridSensor"]
):
    """
    Sensor that returns the temperature in Celsius of the associated RigidLink in its local frame.

    Temperature is computed based on object contacts and their material properties provided to these options.

    Parameters
    ----------
    properties_dict: dict[gs.indices.Entity | gs.indices.Link, TemperatureProperties]
        The temperature-related material properties of the links each key selects, an entity selector standing for all
        the links of its entities. A link selected by several keys raises as the scene builds. This parameter is shared
        across all Temperature sensors (dicts will be merged).
    default_properties: TemperatureProperties | None
        The properties of the links that no key of ``properties_dict`` selects. If omitted, those links are ignored in
        contacts. This parameter is shared across all Temperature sensors.
    ambient_temperature: float
        The ambient temperature in Celsius. Default is 21 degrees C.
        This parameter is shared across all Temperature sensors (the last one set will be used).
    convection_coefficient: float
        Convection coefficient h in W/(m^2*K) for surface cooling. Default 1.0.
        This parameter is shared across all Temperature sensors (the last one set will be used).
    simulate_all_link_temperatures: bool
        If True, the temperatures of all links with temperature properties will be simulated.
        When False, other links are treated as adiabatic (no heat transfer, always at base temperature).
        This parameter is shared across all Temperature sensors (setting True for one sets it for all).
    grid_size: tuple[int, int, int]
        The size of the grid in the x, y, and z directions which determines the sensor resolution by spatially
        discretizing the bounding box of the rigid entity link.
    heat_generation: Grid3DFloatType | None
        The heat generation rate in Watts per square meter for each cell in the grid.
    sensor_time_constant: float
        The time constant of the sensor in seconds.
    contact_depth_weight: float
        The weight of the contact depth in the temperature calculation.
    debug_temperature_range: tuple[float, float], optional
        The range of temperatures to visualize in the debug mode. Defaults to (0.0, 100.0).
    """

    properties_dict: dict[
        Annotated[indices.Entity | indices.Link | indices._SolverLink | Literal[-1], BeforeValidator(_coerce_link_idx)],
        TemperatureProperties,
    ] = Field(default_factory=dict)
    default_properties: TemperatureProperties | None = None
    ambient_temperature: float | None = None
    convection_coefficient: float | None = None
    simulate_all_link_temperatures: bool = False

    grid_size: PositiveVec3IType = (1, 1, 1)
    heat_generation: Grid3DFloatType | None = None
    sensor_time_constant: NonNegativeFloat = 0.0
    contact_depth_weight: NonNegativeFloat = 1.0
    debug_temperature_range: Vec2FType = (0.0, 100.0)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if -1 in self.properties_dict:
            warn_once(type(self), "The key -1 of 'properties_dict' is deprecated. Set 'default_properties' instead.")


class IMU(RigidSensorOptionsMixin["IMUSensor"], SensorOptions["IMUSensor"]):
    """
    IMU sensor returns the linear acceleration (accelerometer) and angular velocity (gyroscope)
    of the associated entity link.

    Parameters
    ----------
    acc_resolution : float, optional
        The measurement resolution of the accelerometer (smallest increment of change in the sensor reading).
        Default is 0.0, which means no quantization is applied.
    acc_cross_axis_coupling : float | array-like[float, float, float] | array-like with shape (3,3)
        Accelerometer axes alignment as a 3x3 rotation matrix, where diagonal elements represent alignment (0.0 to 1.0)
        for each axis, and off-diagonal elements account for cross-axis misalignment effects.
        - If a scalar is provided (float), all off-diagonal elements are set to the scalar value.
        - If a 3-element vector is provided (array-like[float, float, float]), off-diagonal elements are set.
        - If a full 3x3 matrix is provided, it is used directly.
    acc_bias : array-like[float, float, float]
        The constant additive bias for each axis of the accelerometer.
    acc_noise : array-like[float, float, float]
        The standard deviation of the white noise for each axis of the accelerometer.
    acc_random_walk : array-like[float, float, float]
        The standard deviation of the random walk, which acts as accumulated bias drift.
    gyro_resolution : float, optional
        The measurement resolution of the gyroscope (smallest increment of change in the sensor reading).
        Default is 0.0, which means no quantization is applied.
    gyro_cross_axis_coupling : float | array-like[float, float, float] | array-like with shape (3,3)
        Gyroscope axes alignment as a 3x3 rotation matrix, similar to `acc_cross_axis_coupling`.
    gyro_bias : array-like[float, float, float]
        The constant additive bias for each axis of the gyroscope.
    gyro_noise : array-like[float, float, float]
        The standard deviation of the white noise for each axis of the gyroscope.
    gyro_random_walk : array-like[float, float, float]
        The standard deviation of the bias drift for each axis of the gyroscope.
    mag_resolution : float, optional
        The measurement resolution of the magnetometer (smallest increment of change in the sensor reading).
        Default is 0.0, which means no quantization is applied.
    mag_cross_axis_coupling : float | array-like[float, float, float] | array-like with shape (3,3)
        Magnetometer axes alignment as a 3x3 rotation matrix, similar to `acc_cross_axis_coupling`.
    mag_bias : array-like[float, float, float]
        The constant additive bias for each axis of the magnetometer.
    mag_noise : array-like[float, float, float]
        The standard deviation of the white noise for each axis of the gyroscope.
    mag_random_walk : array-like[float, float, float]
        The standard deviation of the bias drift for each axis of the magnetometer.
    debug_acc_color : array-like[float, float, float, float], optional
        The rgba color of the debug acceleration arrow. Defaults to (1.0, 0.0, 0.0, 0.6).
    debug_acc_scale: float, optional
        The scale factor for the debug acceleration arrow. Defaults to 0.01.
    debug_gyro_color : array-like[float, float, float, float], optional
        The rgba color of the debug gyroscope circular arrow. Defaults to (0.0, 1.0, 0.0, 0.6).
    debug_gyro_scale: float, optional
        The scale factor for the ring radius of the debug gyroscope circular arrow. Defaults to 0.01.
    debug_mag_color : array-like[float, float, float, float], optional
        The rgba color of the debug magnetometer arrow. Defaults to (0.0, 0.0, 1.0, 0.6).
    debug_mag_scale: float, optional
        The scale factor for the debug magnetometer arrow. Defaults to 0.01.
    """

    # Accelerometer
    acc_resolution: LaxVec3FType = 0.0
    acc_cross_axis_coupling: CrossCouplingAxisType = 0.0
    acc_noise: LaxVec3FType = 0.0
    acc_bias: LaxVec3FType = 0.0
    acc_random_walk: LaxVec3FType = 0.0

    # Gyroscope
    gyro_resolution: LaxVec3FType = 0.0
    gyro_cross_axis_coupling: CrossCouplingAxisType = 0.0
    gyro_noise: LaxVec3FType = 0.0
    gyro_bias: LaxVec3FType = 0.0
    gyro_random_walk: LaxVec3FType = 0.0

    # Magnetometer
    mag_resolution: LaxVec3FType = 0.0
    mag_cross_axis_coupling: CrossCouplingAxisType = 0.0
    mag_noise: LaxVec3FType = 0.0
    mag_bias: LaxVec3FType = 0.0
    mag_random_walk: LaxVec3FType = 0.0
    magnetic_field: LaxVec3FType = (0.0, 0.0, 0.5)

    debug_acc_color: UnitIntervalVec4Type = (1.0, 0.0, 0.0, 0.6)
    debug_acc_scale: PositiveFloat = 0.01
    debug_gyro_color: UnitIntervalVec4Type = (0.0, 1.0, 0.0, 0.6)
    debug_gyro_scale: PositiveFloat = 0.01
    debug_mag_color: UnitIntervalVec4Type = (0.0, 0.0, 1.0, 0.6)
    debug_mag_scale: PositiveFloat = 0.5

    # The imperfections of the measurement are those of its instruments, laid in the order of the triplets
    @property
    def resolution(self) -> tuple[float, ...]:
        return self.acc_resolution + self.gyro_resolution + self.mag_resolution

    @property
    def bias(self) -> tuple[float, ...]:
        return self.acc_bias + self.gyro_bias + self.mag_bias

    @property
    def noise(self) -> tuple[float, ...]:
        return self.acc_noise + self.gyro_noise + self.mag_noise

    @property
    def random_walk(self) -> tuple[float, ...]:
        return self.acc_random_walk + self.gyro_random_walk + self.mag_random_walk


class SurfaceDistanceProbe(
    RigidSensorOptionsMixin["SurfaceDistanceProbeSensor"],
    SimpleSensorOptions["SurfaceDistanceProbeSensor"],
    ProbeSensorOptionsMixin["SurfaceDistanceProbeSensor"],
):
    """
    Surface distance probe that reports nearest distances from probe positions to tracked mesh surfaces.

    The read() output will provide the distances, and the nearest points can be accessed with `sensor.nearest_points`.

    Attached to a rigid entity link. Takes a list of local probe positions and the links to track; for each probe,
    outputs the distance and nearest point (world frame) to the closest mesh surface among the tracked links. If no
    mesh is within max_range, reports max_range and the probe position as nearest point.

    Parameters
    ----------
    probe_local_pos : array-like[array-like[float, float, float]]
        Probe positions in link-local frame. One (x, y, z) per probe.
    probe_radius : float | array-like[float]
        Maximum sensing range in meters. When no mesh is within this distance, distance is clamped to the probe
        radius and nearest points is the probe position. Default: 0.5. Also controls the outer debug sphere.
    track_link_idx : gs.indices.Entity | gs.indices.Link | sequence of them
        The links whose mesh geoms are used for distance queries, an entity selector standing for all the links of its
        entities.
    """

    probe_radius: PositiveFArrayType | PositiveFloat = 0.5
    track_link_idx: LinksIdxType = ()


class Raycaster(KinematicSensorOptionsMixin["RaycasterSensor"], SimpleSensorOptions["RaycasterSensor"]):
    """
    Raycaster sensor that performs ray casting to get distance measurements and point clouds.

    Parameters
    ----------
    pattern: RaycastPatternOptions
        The raycasting pattern for the sensor.
    min_range : float, optional
        The minimum sensing range in meters. Defaults to 0.0.
    max_range : float, optional
        The maximum sensing range in meters. Defaults to 20.0.
    no_hit_value : float, optional
        The value to return for no hit. Defaults to max_range if not specified.
    return_world_frame : bool, optional
        Whether to return points in the world frame. Defaults to False, where each point is the hit relative to its ray
        start, along the axes of the sensor frame (the link frame aligned by ``ray_alignment``, then rotated by
        ``euler_offset``).
    return_points : bool, optional
        Whether to return the per-ray hit points. Defaults to True. When False, ``read().points`` is None and only
        the hit distances are measured, cutting the sensor's memory footprint and per-step cost to about a quarter.
        Pick False for distance-only sensing (e.g. depth images); keep True when the point cloud is needed.
    ray_alignment : gs.ray_alignment, optional
        The frame that sets the orientation of the ray pattern. Defaults to 'gs.ray_alignment.base', which tracks the
        full orientation of the sensor link. 'gs.ray_alignment.yaw' keeps the pattern level for terrain height maps,
        and 'gs.ray_alignment.world' fixes it in the world frame. See 'gs.ray_alignment' for details.
    exclude_link_idx : gs.indices.Entity | gs.indices.Link | sequence of them, optional
        The rigid links whose collision and visual geometry the rays pass through, typically the links of the robot
        carrying the sensor for a terrain scan. An entity selector stands for all the links of its entities, and a link
        selector that names no entity selects among the links of the rigid entity carrying the sensor. Defaults to none.
        Excluding a link whose geometry the rays can hit slows the ray casts of every sensor of the same type.
    debug_sphere_radius: float, optional
        The radius of each debug sphere drawn in the scene. Defaults to 0.02.
    debug_ray_start_color: array-like[float, float, float, float], optional
        The color of each debug ray start sphere drawn in the scene. Defaults to (0.5, 0.5, 1.0, 1.0).
    debug_ray_hit_color: array-like[float, float, float, float], optional
        The color of each debug ray hit point sphere drawn in the scene. Defaults to (1.0, 0.5, 0.5, 1.0).
    """

    pattern: RaycastPattern
    min_range: NonNegativeFloat = 0.0
    max_range: PositiveFloat = 20.0
    no_hit_value: float | None = None
    return_world_frame: StrictBool = False
    return_points: StrictBool = True
    ray_alignment: StrEnumType[gs.ray_alignment] = gs.ray_alignment.base
    exclude_link_idx: LinksIdxType = ()

    debug_sphere_radius: PositiveFloat = 0.02
    debug_ray_start_color: Vec4FType = (0.5, 0.5, 1.0, 1.0)
    debug_ray_hit_color: Vec4FType = (1.0, 0.5, 0.5, 1.0)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if self.no_hit_value is None:
            self.no_hit_value = self.max_range
        if self.max_range <= self.min_range:
            gs.raise_exception(
                f"[{type(self).__name__}] max_range {self.max_range} should be greater than min_range {self.min_range}."
            )


class DepthCamera(Raycaster):
    """
    Depth camera that uses ray casting to obtain depth images.

    Parameters
    ----------
    pattern: DepthCameraPattern
        The raycasting pattern configuration for the sensor.
    """

    pattern: DepthCameraPattern
