from genesis.utils.misc import DeprecationError


class Hybrid:
    def __init__(self, *args, **kwargs):
        raise DeprecationError(
            "The hybrid entity ('gs.materials.Hybrid', 'gs.entities.Hybrid') has been removed. Please add the rigid "
            "entity, then an MPM entity whose morph is 'genesis.utils.morph_generator.link_shell' of its links, and "
            "attach its particles to these links with 'MPMEntity.attach'. For a hybrid entity made from a mesh, add a "
            "rigid entity of your own as the inner skeleton, with 'needs_coup=False' in its material since the "
            "particles overlap it, which also stops the skeleton from touching the particles of every other entity. "
            "Then add the mesh as the MPM entity, and attach its particles to the skeleton."
        )
