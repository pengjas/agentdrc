"""KLayout-backed tools the agents use to inspect and edit GDS layouts (ASAP7)."""

from .query_drc_report import query_drc_report
from .query_with_pts import query_with_pts
from .vision_query_with_pts import vision_query_with_pts
from .move_cell import move_cell
from .change_shape import change_shape
from .add_shape import add_shape
from .layer_config import layer_relation, layers


def get_tools(vision: bool = False) -> list:
    """The agent tool set. With ``vision=True``, ``query_with_pts`` also returns rendered images."""
    query = vision_query_with_pts if vision else query_with_pts
    return [query, change_shape, add_shape, move_cell, query_drc_report]


__all__ = [
    "get_tools",
    "query_drc_report",
    "query_with_pts",
    "vision_query_with_pts",
    "move_cell",
    "change_shape",
    "add_shape",
    "layer_relation",
    "layers",
]
