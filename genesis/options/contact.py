from enum import Enum, auto
from typing import Annotated, Any, NamedTuple

from pydantic import ConfigDict, Field

import genesis as gs
from genesis.typing import (
    IArrayType,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    StrictBool,
    UnitInterval,
    ValidFloat,
)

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


class _ADHESION(Enum):
    INHERIT = auto()


# The adhesion a row leaves to the default row, an enum member so that copies of it stay the same value
INHERIT = _ADHESION.INHERIT


class ContactRow(Options):
    """
    The row of a pair of contact elements in a contact tabular.

    Parameters
    ----------
    a_id : int
        The id of the first element of the pair, at most ``b_id``.
    b_id : int
        The id of the second element of the pair.
    friction_rate : float
        The friction coefficient of the pair.
    resistance : float
        The barrier stiffness of the pair, in Pa.
    adhesion : Adhesion | None, optional
        The adhesion of the pair, its sticky table ordered as (``a_id``, ``b_id``), None for none. Defaults to None.
    inherits_adhesion : bool, optional
        Whether the pair takes the adhesion of the default row, its own ``adhesion`` being None. Defaults to False.
    """

    model_config = ConfigDict(frozen=True)

    a_id: NonNegativeInt
    b_id: NonNegativeInt
    friction_rate: NonNegativeFloat
    resistance: PositiveFloat
    adhesion: Adhesion | None = None
    inherits_adhesion: StrictBool = False


class ContactTabular(Options):
    """
    The contact parameters of every pair of contact elements: friction, barrier stiffness and adhesion.

    A tabular starts with the default element and the default row, which applies to every pair without a row of its
    own. ``create`` adds an element, ``insert`` the row of a pair, and ``default_model`` sets the default row. A row
    leaving its adhesion to the default inherits the adhesion of the default row at the time the scene is built. Given
    to ``NativeIPCCouplerOptions.contact_tabular``, the tabular is the only source of the contact parameters of the
    coupled entities, the friction and contact resistance of their materials being ignored.

    An element is identified by its id and its name, so the handles of a tabular stay valid on its copies and on the
    tabular of a scene loaded from a file.

    Parameters
    ----------
    elements_name : tuple[str, ...], optional
        The names of the elements, ordered by id, the default element first. Defaults to ("default",).
    rows : tuple[ContactRow, ...], optional
        The rows of the pairs of elements, one per pair at most, the default row of the pair (0, 0) included. Defaults
        to the default row alone, of friction 0.05 and resistance 1e4 Pa without adhesion.
    """

    elements_name: Annotated[tuple[str, ...], Field(min_length=1, strict=False)] = ("default",)
    rows: tuple[ContactRow, ...] = (ContactRow(a_id=0, b_id=0, friction_rate=0.05, resistance=1e4),)

    def model_post_init(self, context: Any) -> None:
        keys = [(row.a_id, row.b_id) for row in self.rows]
        if len(set(keys)) != len(keys) or (0, 0) not in keys:
            gs.raise_exception(
                f"'ContactTabular.rows' must hold the default row (0, 0) and one row per pair. Got {keys}."
            )
        for row in self.rows:
            if not row.a_id <= row.b_id < len(self.elements_name):
                gs.raise_exception(
                    f"The rows of 'ContactTabular.rows' must order their pair of ids among the {len(self.elements_name)} "
                    f"elements. Got ({row.a_id}, {row.b_id})."
                )
            if row.inherits_adhesion and (row.adhesion is not None or row.b_id == 0):
                gs.raise_exception(
                    f"The row ({row.a_id}, {row.b_id}) inherits the adhesion of the default row, so it must leave its "
                    "own adhesion to None and cannot be the default row."
                )
            if row.adhesion is not None and row.b_id == 0 and row.adhesion.sticky_mask != 0xF:
                gs.raise_exception(
                    f"'Adhesion.sticky' of the default row must stick on every face, the default row having no element "
                    f"to orient the faces by. Got {row.adhesion.sticky}."
                )
            if row.adhesion is not None and row.a_id == row.b_id and row.adhesion.sticky[1] != row.adhesion.sticky[2]:
                # Both faces of a contact of an element with itself take either role, so both mixed cases must agree
                gs.raise_exception(
                    f"'Adhesion.sticky' of the pair of the element '{self.elements_name[row.a_id] or row.a_id}' with "
                    f"itself must have equal second and third values, the two elements being interchangeable. Got "
                    f"{row.adhesion.sticky}."
                )

    def __setattr__(self, name: str, value) -> None:
        # The elements and the rows hold invariants across one another, so an assigned value is published only once a
        # tabular built from it and the other field passes every check
        if name == "elements_name":
            value = ContactTabular(elements_name=value, rows=self.rows).elements_name
        elif name == "rows":
            value = ContactTabular(elements_name=self.elements_name, rows=value).rows
        super().__setattr__(name, value)

    @property
    def elements(self) -> tuple[ContactElement, ...]:
        """The elements of the tabular, ordered by id, the default element first."""
        return tuple(ContactElement(id=i, name=name) for i, name in enumerate(self.elements_name))

    @property
    def default_element(self) -> ContactElement:
        """The default element, which entities without a contact element of their own use."""
        return ContactElement(id=0, name=self.elements_name[0])

    @property
    def has_adhesion(self) -> bool:
        """Whether any pair of elements, the default row included, resolves to an adhesion."""
        # A row inheriting an adhesion requires the default row to hold it, which this covers
        return any(row.adhesion is not None for row in self.rows)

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
        element = ContactElement(id=len(self.elements_name), name=name)
        self.elements_name = (*self.elements_name, element.name)
        return element

    def insert(
        self,
        a: ContactElement,
        b: ContactElement,
        *,
        friction_rate: float,
        resistance: float,
        adhesion: Adhesion | None | _ADHESION = INHERIT,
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
        if a.id == 0 and b.id == 0:
            gs.raise_exception("The default row is set by 'ContactTabular.default_model', not 'insert'.")
        if adhesion is not INHERIT and adhesion is not None and not isinstance(adhesion, Adhesion):
            gs.raise_exception(f"'adhesion' must be an 'Adhesion' or None. Got {type(adhesion).__name__}.")
        if isinstance(adhesion, Adhesion) and a.id > b.id:
            # Rows store their pair as (lower id, higher id), and swapping the roles of the two elements exchanges the
            # two mixed cases (+, -) and (-, +)
            sticky = adhesion.sticky
            adhesion = adhesion.model_copy(update={"sticky": (sticky[0], sticky[2], sticky[1], sticky[3])})
        row = ContactRow(
            a_id=min(a.id, b.id),
            b_id=max(a.id, b.id),
            friction_rate=friction_rate,
            resistance=resistance,
            adhesion=None if adhesion is INHERIT else adhesion,
            inherits_adhesion=adhesion is INHERIT,
        )
        self._set_row(row)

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
        if adhesion is not None and not isinstance(adhesion, Adhesion):
            gs.raise_exception(f"'adhesion' must be an 'Adhesion' or None. Got {type(adhesion).__name__}.")
        self._set_row(ContactRow(a_id=0, b_id=0, friction_rate=friction_rate, resistance=resistance, adhesion=adhesion))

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
        return self._resolve({(row.a_id, row.b_id): row for row in self.rows}, a.id, b.id)

    def resolve(self) -> tuple[tuple[ContactPair, ...], ...]:
        """
        Resolve the contact parameters of every ordered pair of contact elements at once.

        Returns
        -------
        pairs : tuple[tuple[ContactPair, ...], ...]
            The parameters of the pair of the elements of ids i and j at index [i][j], as ``at`` resolves them.
        """
        rows = {(row.a_id, row.b_id): row for row in self.rows}
        n_elements = len(self.elements_name)
        return tuple(tuple(self._resolve(rows, i, j) for j in range(n_elements)) for i in range(n_elements))

    @staticmethod
    def _resolve(rows: dict[tuple[int, int], ContactRow], i: int, j: int) -> ContactPair:
        row = rows.get((min(i, j), max(i, j)), rows[(0, 0)])
        adhesion = rows[(0, 0)].adhesion if row.inherits_adhesion else row.adhesion
        if adhesion is not None and i > j:
            sticky = adhesion.sticky
            adhesion = adhesion.model_copy(update={"sticky": (sticky[0], sticky[2], sticky[1], sticky[3])})
        return ContactPair(friction_rate=row.friction_rate, resistance=row.resistance, adhesion=adhesion)

    def _set_row(self, row: ContactRow) -> None:
        self.rows = (
            *(row_other for row_other in self.rows if (row_other.a_id, row_other.b_id) != (row.a_id, row.b_id)),
            row,
        )

    def _validate_element(self, element: ContactElement) -> None:
        if not isinstance(element, ContactElement):
            gs.raise_exception(f"Expected a 'ContactElement'. Got {type(element).__name__}.")
        if element.id >= len(self.elements_name) or self.elements_name[element.id] != element.name:
            gs.raise_exception(f"The contact element '{element.name or element.id}' belongs to another tabular.")
