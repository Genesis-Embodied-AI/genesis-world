import numpy as np

import quadrants as qd

import genesis as gs
from genesis.repr_base import RBC


def _normalize_direction(direction):
    direction = np.array(direction)
    if direction.shape != (3,):
        gs.raise_exception("direction must have shape (3,)")
    direction_norm = np.linalg.norm(direction)
    if not (np.isfinite(direction_norm) and direction_norm >= gs.EPS):
        gs.raise_exception("direction must be finite and non-zero")
    return direction / direction_norm


@qd.data_oriented
class ForceField(RBC):
    """
    Base class for all force fields. This class should not be used directly.

    A force field is active once created, and `deactivate` and `activate` switch it off and back on at any time.

    Note
    ----
    It's called `ForceField`, but it's actually an acceleration field, as force doesn't have a notion of spatial density.
    """

    def __init__(self):
        self._is_active = qd.field(gs.qd_bool, shape=())
        self._is_active[None] = True

    def activate(self):
        """
        Activate the force field.
        """
        self._is_active[None] = True

    def deactivate(self):
        """
        Deactivate the force field.
        """
        self._is_active[None] = False

    @qd.func
    def func_get_acc(self, i_p: int, pos: qd.types.vector(3), vel: qd.types.vector(3), t: float):
        acc = qd.Vector.zero(gs.qd_float, 3)
        if self._is_active[None]:
            acc = self._func_get_acc(pos, vel, t, i_p)
        return acc

    @property
    def active(self):
        """
        Whether the force field is active.
        """
        return self._is_active[None]


class Constant(ForceField):
    """
    Constant force field with a static acceleration everywhere.

    Parameters:
    -----------
    direction: array_like, shape=(3,)
        The direction of the force (acceleration). Will be normalized.
    strength: float
        The strength of the force (acceleration).
    """

    def __init__(self, direction=(1, 0, 0), strength=1.0):
        super().__init__()

        self._direction = _normalize_direction(direction)
        self._strength = strength
        self._acc_qd = qd.Vector(self._direction * self._strength, dt=gs.qd_float)

    @qd.func
    def _func_get_acc(self, pos, vel, t, i_p):
        return self._acc_qd

    @property
    def direction(self):
        return self._direction

    @property
    def strength(self):
        return self._strength


class Wind(ForceField):
    """
    Wind force field with a static acceleration in a cylindrical region.

    Parameters:
    -----------
    direction: array_like, shape=(3,)
        The direction of the wind. Will be normalized.
    strength: float
        The strength of the wind.
    radius: float
        The radius of the cylinder.
    center: array_like, shape=(3,)
        The center of the cylinder.
    """

    def __init__(self, direction=(1, 0, 0), strength=1.0, radius=1, center=(0, 0, 0)):
        super().__init__()

        center = np.array(center)
        if center.shape != (3,):
            raise ValueError("center must have shape (3,)")

        self._center = center
        self._direction = _normalize_direction(direction)
        self._strength = strength
        self._radius = radius

        self._direction_qd = qd.Vector(self._direction, dt=gs.qd_float)
        self._center_qd = qd.Vector(self._center, dt=gs.qd_float)
        self._acc_qd = qd.Vector(self._direction * self._strength, dt=gs.qd_float)

    @qd.func
    def _func_get_acc(self, pos, vel, t, i_p):
        # distance to the center of the cylinder pointing in the direction of the wind
        dist = (pos - self._center_qd).cross(self._direction_qd).norm()
        acc = self._acc_qd
        if dist > self._radius:
            acc = qd.Vector.zero(gs.qd_float, 3)
        return acc

    @property
    def direction(self):
        return self._direction

    @property
    def strength(self):
        return self._strength

    @property
    def radius(self):
        return self._radius

    @property
    def center(self):
        return self._center


class Point(ForceField):
    """
    Point force field gives a constant force towards (positive strength) or away from (negative strength) the point.

    Parameters:
    -----------
    strength: float
        The strength of the wind.
    position: array_like, shape=(3,)
        The position of the point.
    flow: float
        The flow of the force field.
    falloff_pow: float
        The power of the falloff.
    """

    def __init__(self, strength=1.0, position=(0, 0, 0), falloff_pow=0.0, flow=1.0):
        super().__init__()

        position = np.array(position)
        if position.shape != (3,):
            raise ValueError("position must have shape (3,)")

        self._strength = strength
        self._position = position
        self._falloff_pow = falloff_pow
        self._flow = flow

        self._position_qd = qd.Vector(self._position, dt=gs.qd_float)
        self._EPS = qd.field(gs.qd_float, shape=())
        self._EPS[None] = gs.EPS

    @qd.func
    def _func_get_acc(self, pos, vel, t, i_p):
        relative_pos = pos - self._position_qd
        radius = relative_pos.norm(self._EPS[None])
        direction = relative_pos / radius
        falloff = 1 / (radius + 1.0) ** self._falloff_pow
        acc = self._strength * direction

        # flow
        acc += (acc - vel) * self._flow

        acc *= falloff

        return acc

    @property
    def strength(self):
        return self._strength

    @property
    def position(self):
        return self._position


class Drag(ForceField):
    """
    Drag force field gives a force opposite to the velocity.

    Parameters:
    -----------
    linear: float
        The linear drag coefficient.
    quadratic: float
        The quadratic drag coefficient.
    """

    def __init__(self, linear=0.0, quadratic=0.0):
        super().__init__()

        self._linear = linear
        self._quadratic = quadratic

    @qd.func
    def _func_get_acc(self, pos, vel, t, i_p):
        return -self._linear * vel - self._quadratic * vel.norm() * vel

    @property
    def linear(self):
        return self._linear

    @property
    def quadratic(self):
        return self._quadratic


class Noise(ForceField):
    """
    Noise force field samples random noise at each point.
    """

    def __init__(self, strength=1.0):
        super().__init__()

        self._strength = strength

    @qd.func
    def _func_get_acc(self, pos, vel, t, i_p):
        noise = (
            qd.Vector(
                [
                    qd.random(gs.qd_float),
                    qd.random(gs.qd_float),
                    qd.random(gs.qd_float),
                ],
                dt=gs.qd_float,
            )
            * 2
            - 1
        )
        return noise * self._strength

    @property
    def strength(self):
        return self._strength


class Vortex(ForceField):
    """
    Vortex force field revolving around the axis going through `center` along `direction`.

    Parameters:
    -----------
    direction: array_like, shape=(3,)
        The direction of the vortex axis. Will be normalized.
    strength_perpendicular: float
        The strength of the vortex flow in the perpendicular direction. Positive for counterclockwise, negative for clockwise.
    strength_radial: float
        The strength of the vortex flow in the radial direction. Positive for inward, negative for outward.
    center: array_like, shape=(3,)
        The center of the vortex.
    falloff_pow: float
        The power of the falloff.
    falloff_min: float
        The minimum distance (in meters) for the falloff. Under this distance, the force is effective with full strength.
    falloff_max: float
        The maximum distance (in meters) for the falloff. Above this distance, the force is ineffective.
    """

    def __init__(
        self,
        direction=(0.0, 0.0, 1.0),
        center=(0.0, 0.0, 0.0),
        strength_perpendicular=20.0,
        strength_radial=0.0,
        falloff_pow=2.0,
        falloff_min=0.01,
        falloff_max=np.inf,
        damping=0.0,
    ):
        super().__init__()

        center = np.array(center)
        if center.shape != (3,):
            raise ValueError("center must have shape (3,)")

        self._center = center
        self._direction = _normalize_direction(direction)
        self._damping = damping

        self._strength_perpendicular = strength_perpendicular
        self._strength_radial = strength_radial

        self._falloff_pow = falloff_pow
        self._falloff_min = falloff_min
        self._falloff_max = falloff_max

        self._direction_qd = qd.Vector(self._direction, dt=gs.qd_float)
        self._center_qd = qd.Vector(self._center, dt=gs.qd_float)

    @qd.func
    def _func_get_acc(self, pos, vel, t, i_p):
        relative_pos = pos - self._center_qd
        radial_pos = relative_pos - relative_pos.dot(self._direction_qd) * self._direction_qd
        radius = radial_pos.norm()
        flow_perpendicular = self._direction_qd.cross(radial_pos)
        flow_radial = -radial_pos

        falloff = gs.qd_float(0.0)
        if radius < self._falloff_min:
            falloff = 1.0
        elif radius < self._falloff_max:
            falloff = 1 / (radius - self._falloff_min + 1.0) ** self._falloff_pow
        else:
            falloff = 0.0

        acc = falloff * (self._strength_perpendicular * flow_perpendicular + self._strength_radial * flow_radial)

        acc -= self._damping * vel

        return acc

    @property
    def direction(self):
        return self._direction

    @property
    def center(self):
        return self._center

    @property
    def strength_perpendicular(self):
        return self._strength_perpendicular

    @property
    def strength_radial(self):
        return self._strength_radial

    @property
    def falloff_pow(self):
        return self._falloff_pow

    @property
    def falloff_min(self):
        return self._falloff_min

    @property
    def falloff_max(self):
        return self._falloff_max


class Turbulence(ForceField):
    """
    Turbulence force field generated using Perlin noise.

    Parameters:
    -----------
    strength: float
        The strength of the turbulence.
    frequency: float
        The spatial frequency of repeated patterns used for Perlin noise.
    flow: float
        The flow of the turbulence.
    seed: int | None
        The seed for the Perlin noise.
    """

    def __init__(self, strength=1.0, frequency=3, flow=0.0, seed=None):
        super().__init__()

        self._strength = strength
        self._frequency = frequency
        self._flow = flow

        self._perlin_x = PerlinNoiseField(frequency=self._frequency, seed=seed, seed_offset=0)
        self._perlin_y = PerlinNoiseField(frequency=self._frequency, seed=seed, seed_offset=1)
        self._perlin_z = PerlinNoiseField(frequency=self._frequency, seed=seed, seed_offset=2)

    @qd.func
    def _func_get_acc(self, pos, vel, t, i_p):
        acc = qd.Vector(
            [
                self._perlin_x._noise(pos[0], pos[1], pos[2]),
                self._perlin_y._noise(pos[0], pos[1], pos[2]),
                self._perlin_z._noise(pos[0], pos[1], pos[2]),
            ],
            dt=gs.qd_float,
        )
        acc *= self._strength

        # flow
        acc += (acc - vel) * self._flow
        return acc

    @property
    def strength(self):
        return self._strength

    @property
    def frequency(self):
        return self._frequency


class Custom(ForceField):
    """
    Custom force field with a user-defined force(acceleration) function `f(pos, vel, t, i_p)`.

    Parameters:
    -----------
    func: A callable Quadrants func (a python function wrapped by `@qd.func`)
        The acceleration function. Must have the signature
        `f(pos: qd.types.vector(3), vel: qd.types.vector(3), t: float, i_p: int) -> qd.types.vector(3)`, its arguments
        being those of `ForceFields.func_add_acc`.
    """

    def __init__(self, func):
        super().__init__()

        self._func_get_acc = func


@qd.data_oriented
class ForceFields:
    """The force fields acting on the entities of a solver, which its kernels take as a template."""

    def __init__(self, fields: tuple[ForceField, ...] = ()) -> None:
        self.fields: tuple[ForceField, ...] = tuple(fields)

    @qd.func
    def func_add_acc(
        self, i_p: int, acc: qd.types.vector(3), pos: qd.types.vector(3), vel: qd.types.vector(3), t: float
    ):
        """
        Return an acceleration plus those of the force fields at a point, added one field after the other.

        `i_p` is the index of the point among the particles of the solver, -1 for a point of no particle, `pos` and
        `vel` its position and its velocity at time `t`.
        """
        for i_ff in qd.static(range(len(self.fields))):
            acc += self.fields[i_ff].func_get_acc(i_p, pos, vel, t)
        return acc


@qd.data_oriented
class PerlinNoiseField:
    """
    Perlin noise field for generating 3D noise.
    Each PerlinNoiseField object has will create a different noise field.
    """

    def __init__(self, wrap_size=256, frequency=10, seed=None, seed_offset=0):
        self._wrap_size = wrap_size
        self._permutation = np.arange(self._wrap_size, dtype=np.int32)
        self._frequency = frequency
        if seed is not None:
            state = np.random.get_state()
            np.random.seed(seed + seed_offset)
            np.random.shuffle(self._permutation)
            np.random.set_state(state)

        self._permutation_qd = qd.field(qd.i32, shape=(self._wrap_size * 2,))
        self._permutation_qd.from_numpy(np.concatenate([self._permutation, self._permutation]))

    @qd.func
    def _fade(self, t):
        """Fade function for smoothing the interpolation."""
        return t**3 * (t * (t * 6 - 15) + 10)

    @qd.func
    def _lerp(self, t, a, b):
        """Linear interpolation between a and b."""
        return a + t * (b - a)

    @qd.func
    def _grad(self, hash, x, y, z):
        """Calculate dot product between gradient vector and distance vector."""
        h = hash & 15  # Convert low 4 bits of hash code
        u = x
        if h >= 8:
            u = y

        v = y
        if h >= 4:
            v = z
            if h == 12 or h == 14:
                v = x

        return (u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v)

    @qd.func
    def _noise(self, x, y, z):
        x *= self._frequency
        y *= self._frequency
        z *= self._frequency

        # Find unit cube that contains the point
        X = gs.qd_int(qd.floor(x)) & (self._wrap_size - 1)
        Y = gs.qd_int(qd.floor(y)) & (self._wrap_size - 1)
        Z = gs.qd_int(qd.floor(z)) & (self._wrap_size - 1)

        # Find relative x, y, z of point in the cube
        x -= qd.floor(x)
        y -= qd.floor(y)
        z -= qd.floor(z)

        # Compute fade curves for each coordinate
        u = self._fade(x)
        v = self._fade(y)
        w = self._fade(z)

        # Hash coordinates of the 8 cube corners
        A = self._permutation_qd[X] + Y
        AA = self._permutation_qd[A] + Z
        AB = self._permutation_qd[A + 1] + Z
        B = self._permutation_qd[X + 1] + Y
        BA = self._permutation_qd[B] + Z
        BB = self._permutation_qd[B + 1] + Z

        # Add blended results from the 8 corners of the cube
        return self._lerp(
            w,
            self._lerp(
                v,
                self._lerp(
                    u,
                    self._grad(self._permutation_qd[AA], x, y, z),
                    self._grad(self._permutation_qd[BA], x - 1, y, z),
                ),
                self._lerp(
                    u,
                    self._grad(self._permutation_qd[AB], x, y - 1, z),
                    self._grad(self._permutation_qd[BB], x - 1, y - 1, z),
                ),
            ),
            self._lerp(
                v,
                self._lerp(
                    u,
                    self._grad(self._permutation_qd[AA + 1], x, y, z - 1),
                    self._grad(self._permutation_qd[BA + 1], x - 1, y, z - 1),
                ),
                self._lerp(
                    u,
                    self._grad(self._permutation_qd[AB + 1], x, y - 1, z - 1),
                    self._grad(self._permutation_qd[BB + 1], x - 1, y - 1, z - 1),
                ),
            ),
        )
