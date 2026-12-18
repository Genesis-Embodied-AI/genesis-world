from typing import Annotated, Any, NamedTuple

from pydantic import ConfigDict, Field, PrivateAttr

import genesis as gs
from genesis.typing import IArrayType, NonNegativeFloat, NonNegativeInt, PositiveFloat, UnitInterval, ValidFloat

from .options import Options


class ContactElement(Options):
    """
    A contact element of a contact tabular, the handle binding an entity to the rows of the tabular.

    Elements are created by ``ContactTabular.create`` and assigned to an entity through the ``contact_element`` of its
    material. An entity without one uses the default element of the tabular.

    Parameters
    ----------
    id : int
        The index of the element in its tabular, 0 for the default element.
    name : str
        The name of the element, which errors and descriptions report.
    """

    model_config = ConfigDict(frozen=True)

    id: NonNegativeInt
    name: str


class Adhesion(Options):
    """
    Releasable adhesion of a pair of contact elements, the adhesive tape model.

    Each point-triangle contact pair of the elements carries an intensity between 0 (disengaged) and 1 (fully engaged),
    which grows while the surfaces are pressed together and decays when they are pulled apart or slide beyond what the
    bond retains. While engaged, the pair resists opening with a spring of stiffness proportional to ``Cn`` and sliding
    with one proportional to ``Ct``. The intensity persists from step to step, and a pair out of contact for a while
    forgets it.

    Parameters
    ----------
    Cn : float
        Normal adhesion coefficient in newtons, the strength of the bond against opening, the contact area included,
        which also scales the opening and sliding the bond retains. Larger values hold heavier loads and peel at a
        higher force, at the cost of stiffer solves.
    Ct : float, optional
        Tangential adhesion coefficient in newtons, the strength of the bond against sliding. Larger values keep the
        surfaces from sliding while bonded, at the cost of stiffer solves. Defaults to 0.
    W : float, optional
        Retention: the opening and sliding, relative to the contact distance, that a fully engaged bond withstands
        without decaying. Larger values make the bond tougher, smaller ones make it release at the first pull.
        Defaults to 0.
    eta : float, optional
        Relaxation of the decay. Larger values make a bond pulled past its retention release slowly, smaller ones make
        it snap. Defaults to 1.
    bonding_rate : float, optional
        Rate of engagement while the surfaces are pressed together. Larger values bond within fewer steps, 0 never
        bonds pairs that start disengaged. Defaults to 0.
    p0 : float, optional
        Compression per unit intensity below which engagement stops, so that a weakly pressed pair saturates below full
        engagement. 0 lets any compression engage the pair fully. Defaults to 0.
    beta0 : float, optional
        Intensity of a pair entering contact, between 0 and 1. 1 bonds surfaces at first touch, as a pre-applied tape,
        while 0 requires pressing them together first. Defaults to 0.
    rest_gap_ratio : float, optional
        Position of the rest distance of the bond inside the contact distance, between 0 (the contact thickness) and 1
        (the contact thickness plus the activation distance), excluded. Values near 0 hold the surfaces closer at the
        cost of a stiffer fight against the contact barrier. Defaults to 0.5.
    sticky : tuple[int, int, int, int], optional
        Which faces of the two elements stick, a truth table of 0 or 1 over the engaged faces (first element, second
        element) in the order (+, +), (+, -), (-, +), (-, -), the first element being the first one passed to
        ``ContactTabular.insert``. A positive face is the one the counter-clockwise order of the triangles of a surface
        points toward. Only cloth surfaces carry an orientation, so a rigid point sticks only where both of its faces
        would. Defaults to (1, 1, 1, 1), sticking on every face.
    """

    model_config = ConfigDict(frozen=True)

    Cn: PositiveFloat
    Ct: NonNegativeFloat = 0.0
    W: NonNegativeFloat = 0.0
    eta: PositiveFloat = 1.0
    bonding_rate: NonNegativeFloat = 0.0
    p0: NonNegativeFloat = 0.0
    beta0: UnitInterval = 0.0
    rest_gap_ratio: Annotated[ValidFloat, Field(gt=0.0, lt=1.0)] = 0.5
    sticky: IArrayType = (1, 1, 1, 1)

    def model_post_init(self, context: Any) -> None:
        if len(self.sticky) != 4 or any(value not in (0, 1) for value in self.sticky):
            gs.raise_exception(
                f"'Adhesion.sticky' must hold 4 values among 0 and 1 over the engaged faces (+, +), (+, -), (-, +), "
                f"(-, -). Got {self.sticky}."
            )

    @property
    def sticky_mask(self) -> int:
        """The sticky truth table as a 4-bit mask, bit k standing for case k."""
        return sum(value << k for k, value in enumerate(self.sticky))


class ContactPair(NamedTuple):
    """The resolved contact parameters of an ordered pair of contact elements."""

    friction_rate: float
    """The friction coefficient of the pair."""
    resistance: float
    """The barrier stiffness of the pair, in Pa."""
    adhesion: Adhesion | None
    """The adhesion of the pair, its sticky table ordered as the pair, or None without adhesion."""


def _validate_pair_parameters(friction_rate: float, resistance: float) -> None:
    if not friction_rate >= 0.0:
        gs.raise_exception(f"'friction_rate' must be non-negative. Got {friction_rate}.")
    if not resistance > 0.0:
        gs.raise_exception(f"'resistance' must be positive. Got {resistance}.")


class _Inherit:
    """The sentinel of a pair row taking the adhesion of the default row."""

    def __repr__(self) -> str:
        return "INHERIT"


INHERIT = _Inherit()


class _PairRow(NamedTuple):
    friction_rate: float
    resistance: float
    # In the order (lower element id, higher element id), the default row's adhesion if INHERIT
    adhesion: Adhesion | None | _Inherit


class ContactTabular(Options):
    """
    The contact parameters of every pair of contact elements: friction, barrier stiffness and adhesion.

    A tabular starts with the default element and the default row, which applies to every pair without a row of its
    own. ``create`` adds an element, ``insert`` the row of a pair, and ``default_model`` sets the default row. A row
    leaving its adhesion to the default inherits the adhesion of the default row at the time the scene is built. Given
    to ``NativeIPCCouplerOptions.contact_tabular``, the tabular is the only source of the contact parameters of the
    coupled entities, the friction and contact resistance of their materials being ignored.
    """

    _elements_name: list[str] = PrivateAttr(default_factory=lambda: ["default"])
    _rows: dict[tuple[int, int], _PairRow] = PrivateAttr(
        default_factory=lambda: {(0, 0): _PairRow(friction_rate=0.05, resistance=1e4, adhesion=None)}
    )

    @property
    def elements(self) -> tuple[ContactElement, ...]:
        """The elements of the tabular, ordered by id, the default element first."""
        return tuple(ContactElement(id=i, name=name) for i, name in enumerate(self._elements_name))

    @property
    def default_element(self) -> ContactElement:
        """The default element, which entities without a contact element of their own use."""
        return ContactElement(id=0, name=self._elements_name[0])

    @property
    def has_adhesion(self) -> bool:
        """Whether any pair of elements, the default row included, resolves to an adhesion."""
        default_adhesion = self._rows[(0, 0)].adhesion
        return any(
            isinstance(row.adhesion, Adhesion) or (row.adhesion is INHERIT and default_adhesion is not None)
            for row in self._rows.values()
        )

    def create(self, name: str = "") -> ContactElement:
        """
        Add a contact element to the tabular.

        Parameters
        ----------
        name : str, optional
            The name of the element. Defaults to "".

        Returns
        -------
        element : ContactElement
            The handle of the element, to set as ``contact_element`` of the materials of the entities it covers.
        """
        self._elements_name.append(name)
        return ContactElement(id=len(self._elements_name) - 1, name=name)

    def insert(
        self,
        a: ContactElement,
        b: ContactElement,
        *,
        friction_rate: float,
        resistance: float,
        adhesion: Adhesion | None | _Inherit = INHERIT,
    ) -> None:
        """
        Set the row of a pair of contact elements, replacing any previous one.

        Parameters
        ----------
        a : ContactElement
            The first element of the pair, whose faces come first in the cases of ``Adhesion.sticky``.
        b : ContactElement
            The second element of the pair, ``a`` itself for the contacts of an element with itself.
        friction_rate : float
            The friction coefficient of the pair.
        resistance : float
            The barrier stiffness of the pair, in Pa. Larger values keep the surfaces closer to their contact
            thickness at the cost of stiffer solves.
        adhesion : Adhesion | None, optional
            The adhesion of the pair, None for none. Defaults to the adhesion of the default row.
        """
        for element in (a, b):
            self._validate_element(element)
        _validate_pair_parameters(friction_rate, resistance)
        key = (min(a.id, b.id), max(a.id, b.id))
        if key == (0, 0):
            gs.raise_exception("The default row is set by 'ContactTabular.default_model', not 'insert'.")
        if isinstance(adhesion, Adhesion):
            if a.id == b.id and adhesion.sticky[1] != adhesion.sticky[2]:
                # Both faces of a contact of an element with itself take either role, so both mixed cases must agree
                gs.raise_exception(
                    f"'Adhesion.sticky' of the pair of the element '{a.name or a.id}' with itself must have equal "
                    f"second and third values, the two elements being interchangeable. Got {adhesion.sticky}."
                )
            if a.id > b.id:
                # Rows store their pair as (lower id, higher id), and swapping the roles of the two elements exchanges
                # the two mixed cases (+, -) and (-, +)
                sticky = adhesion.sticky
                adhesion = adhesion.model_copy(update={"sticky": (sticky[0], sticky[2], sticky[1], sticky[3])})
        elif adhesion is not None and adhesion is not INHERIT:
            gs.raise_exception(f"'adhesion' must be an 'Adhesion' or None. Got {type(adhesion).__name__}.")
        self._rows[key] = _PairRow(friction_rate=friction_rate, resistance=resistance, adhesion=adhesion)

    def default_model(self, friction_rate: float, resistance: float, *, adhesion: Adhesion | None = None) -> None:
        """
        Set the default row, which applies to every pair without a row of its own.

        Parameters
        ----------
        friction_rate : float
            The friction coefficient of the pairs.
        resistance : float
            The barrier stiffness of the pairs, in Pa.
        adhesion : Adhesion | None, optional
            The adhesion of the pairs, and of the rows inheriting it, None for none. Its sticky table must stick on
            every face, the default row having no element to orient the faces by. Defaults to None.
        """
        _validate_pair_parameters(friction_rate, resistance)
        if isinstance(adhesion, Adhesion):
            if adhesion.sticky_mask != 0xF:
                gs.raise_exception(
                    f"'Adhesion.sticky' of the default row must stick on every face, the default row having no element "
                    f"to orient the faces by. Got {adhesion.sticky}."
                )
        elif adhesion is not None:
            gs.raise_exception(f"'adhesion' must be an 'Adhesion' or None. Got {type(adhesion).__name__}.")
        self._rows[(0, 0)] = _PairRow(friction_rate=friction_rate, resistance=resistance, adhesion=adhesion)

    def at(self, a: ContactElement, b: ContactElement) -> ContactPair:
        """
        Resolve the contact parameters of a pair of contact elements.

        Parameters
        ----------
        a : ContactElement
            The first element of the pair.
        b : ContactElement
            The second element of the pair.

        Returns
        -------
        pair : ContactPair
            The parameters of the row of the pair, or of the default row without one, the adhesion inherited from the
            default row where the row leaves it, its sticky table ordered as (a, b).
        """
        for element in (a, b):
            self._validate_element(element)
        row = self._rows.get((min(a.id, b.id), max(a.id, b.id)), self._rows[(0, 0)])
        adhesion = self._rows[(0, 0)].adhesion if row.adhesion is INHERIT else row.adhesion
        if adhesion is not None and a.id > b.id:
            sticky = adhesion.sticky
            adhesion = adhesion.model_copy(update={"sticky": (sticky[0], sticky[2], sticky[1], sticky[3])})
        return ContactPair(friction_rate=row.friction_rate, resistance=row.resistance, adhesion=adhesion)

    def _validate_element(self, element: ContactElement) -> None:
        if not isinstance(element, ContactElement):
            gs.raise_exception(f"Expected a 'ContactElement'. Got {type(element).__name__}.")
        if element.id >= len(self._elements_name) or self._elements_name[element.id] != element.name:
            gs.raise_exception(f"The contact element '{element.name or element.id}' belongs to another tabular.")
