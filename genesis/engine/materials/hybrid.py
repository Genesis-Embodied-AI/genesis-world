from genesis.utils.misc import DeprecationError


class Hybrid:
    def __init__(self, *args, **kwargs):
        raise DeprecationError(
            "The hybrid entity ('gs.materials.Hybrid', 'gs.entities.Hybrid') has been removed. Please add the rigid "
            "entity, then an MPM entity whose morph is 'genesis.utils.morph_generator.link_shell' of its links, and "
            "attach its particles to these links with 'MPMEntity.attach'. For a hybrid entity made from a mesh, add the "
            "mesh as the MPM entity and attach its particles to a rigid entity of your own, the inner skeleton."
        )
