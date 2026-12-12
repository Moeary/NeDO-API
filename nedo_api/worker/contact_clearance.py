"""Set a locally larger skin contact distance in NeDO's substep solver."""

from nedo.collision import BodyContactQuery


class BodyClearanceQuery(BodyContactQuery):
    """Offset contact planes for tagged cloth vertices on both solver paths."""

    def __init__(self, faces, search_limit, local_margin):
        super().__init__(faces)
        self.search_limit = search_limit
        self.local_margin = local_margin

    def _offset_planes(self, contact):
        if self.local_margin is not None:
            # Only the planes used by the energy change. The BVH and signed
            # distances are still evaluated on the original animated mesh.
            contact.collision_points.addcmul_(contact.collision_normals, self.local_margin)

    def query(self, *args, max_dist=1e8, **kwargs):
        contact = super().query(*args, max_dist=min(max_dist, self.search_limit), **kwargs)
        self._offset_planes(contact)
        return contact

    def query_into(self, candidate, body_next, body_current, target, *, max_dist=1e8, **kwargs):
        super().query_into(
            candidate, body_next, body_current, target,
            max_dist=min(max_dist, self.search_limit), **kwargs,
        )
        self._offset_planes(target)
