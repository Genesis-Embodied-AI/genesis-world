"""The options set on the contacts between pairs of materials, and their resolution into a lookup table."""

import dataclasses
from collections.abc import Sequence

import numpy as np

import genesis as gs
from genesis.engine.materials.base import IgnorePairEquality, Material
from genesis.engine.materials.rigid import Rigid
from genesis.options.contacts import RigidContact


@dataclasses.dataclass(frozen=True)
class MaterialPairDescription:
    """Describe the options of the contacts between two materials, each given as a material or as a material class."""

    material_a: Rigid | type[Material]
    material_b: Rigid | type[Material]
    options: RigidContact

    def __post_init__(self):
        for side in (self.material_a, self.material_b):
            if isinstance(side, type):
                if not (issubclass(side, Material) and (issubclass(side, Rigid) or issubclass(Rigid, side))):
                    gs.raise_exception(f"No rigid material is of class '{side.__name__}'.")
            elif not isinstance(side, Rigid):
                gs.raise_exception(f"A material pair takes rigid materials or material classes, got {side!r}.")
        if not isinstance(self.options, RigidContact):
            gs.raise_exception(f"A pair of rigid materials takes 'gs.options.RigidContact', got {self.options!r}.")
        if (
            self.options.friction is None
            and self.options.friction_torsional is None
            and self.options.friction_rolling is None
        ):
            gs.raise_exception("gs.options.RigidContact sets no field. Give at least one coefficient.")

    @property
    def sides_key(self) -> frozenset:
        """What identifies the two materials, whatever their order."""
        return frozenset(
            side if isinstance(side, type) else side._pair_key for side in (self.material_a, self.material_b)
        )


def _get_side_rank(side: Material | type[Material], material: Material) -> int | None:
    """Rank how closely a side of a pair matches a material: 0 for the material itself, then the distance to the class,
    None without a match."""
    if isinstance(side, type):
        return 1 + type(material).__mro__.index(side) if isinstance(material, side) else None
    return 0 if side._pair_key == material._pair_key else None


def format_material(material: Material) -> str:
    """Format a material on one line, with the fields participating in pair equality alone."""
    model_fields = type(material).model_fields
    fields = ", ".join(
        f"{name}={getattr(material, name)!r}"
        for name in sorted(material.model_fields_set)
        if IgnorePairEquality not in model_fields[name].metadata
    )
    return f"{type(material).__name__}({fields})"


def resolve_material_pairs(
    pairs: Sequence[MaterialPairDescription],
    materials: Sequence[Material],
    materials_unset_fields: Sequence[tuple[str, ...]],
    fields: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve the options that every two items in contact take from the pairs of materials.

    Each field is resolved on its own, from the pairs setting it. A pair of two materials prevails over a pair of a
    material and a class, which prevails over a pair of two classes, and the nearest class prevails among pairs of the
    same kind. A pair of two classes is a default, which applies only where both items leave the field unset. Two pairs
    that match as closely raise an exception.

    Parameters
    ----------
    pairs : sequence of MaterialPairDescription
        The pairs of materials.
    materials : sequence of Material
        The material of each item.
    materials_unset_fields : sequence of tuple of str
        The fields that each item leaves unset.
    fields : sequence of str
        The fields of the pair options to resolve.

    Returns
    -------
    items_group_idx : np.ndarray
        The group of each item. The items of a group take the same options against any other item.
    groups_value : np.ndarray
        The value of each field for every two groups, -1 where no pair sets it.
    """
    has_defaults = any(isinstance(p.material_a, type) and isinstance(p.material_b, type) for p in pairs)

    # The items matching the same sides as closely share a group, so the table grows with the pairs alone
    groups: dict[tuple, tuple[int, Material]] = {}
    materials_ranks: dict[Material, tuple[tuple[int | None, int | None], ...]] = {}
    items_group_idx = []
    for material, unset_fields in zip(materials, materials_unset_fields):
        if material not in materials_ranks:
            materials_ranks[material] = tuple(
                (_get_side_rank(pair.material_a, material), _get_side_rank(pair.material_b, material)) for pair in pairs
            )
        key = (materials_ranks[material], frozenset(unset_fields) if has_defaults else frozenset())
        items_group_idx.append(groups.setdefault(key, (len(groups), material))[0])

    n_groups = max(1, len(groups))
    groups_value = np.full((n_groups, n_groups, len(fields)), -1.0, dtype=gs.np_float)
    for (ranks_1, unset_fields_1), (i_1, material_1) in groups.items():
        for (ranks_2, unset_fields_2), (i_2, material_2) in groups.items():
            if i_2 < i_1:
                continue
            for i_f, field in enumerate(fields):
                candidates = []
                for pair, (rank_1a, rank_1b), (rank_2a, rank_2b) in zip(pairs, ranks_1, ranks_2):
                    value = getattr(pair.options, field)
                    n_classes = isinstance(pair.material_a, type) + isinstance(pair.material_b, type)
                    if value is None or (n_classes == 2 and not (field in unset_fields_1 and field in unset_fields_2)):
                        continue
                    # Either item may stand for either side
                    ranks = [r for r in ((rank_1a, rank_2b), (rank_1b, rank_2a)) if None not in r]
                    if ranks:
                        candidates.append((n_classes, ranks, value))
                if not candidates:
                    continue
                n_classes_min = min(n_classes for n_classes, *_ in candidates)
                candidates = [(ranks, value) for n_classes, ranks, value in candidates if n_classes == n_classes_min]
                values = [
                    value
                    for ranks, value in candidates
                    if all(
                        any(r_1 <= o_1 and r_2 <= o_2 for r_1, r_2 in ranks for o_1, o_2 in ranks_other)
                        for ranks_other, _ in candidates
                    )
                ]
                if len(values) != 1:
                    gs.raise_exception(
                        f"Several material pairs set '{field}' for the contacts between {format_material(material_1)} and "
                        f"{format_material(material_2)}, none closer than the others. Set the pair of these two "
                        "materials."
                    )
                groups_value[i_1, i_2, i_f] = groups_value[i_2, i_1, i_f] = values[0]
    return np.array(items_group_idx, dtype=gs.np_int), groups_value
