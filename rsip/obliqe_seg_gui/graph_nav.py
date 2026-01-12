from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np


try:  # pragma: no cover - optional dependency
    from evo.skeleton_graph.volume_tree import VolumeTree  # type: ignore
    from evo.skeleton_graph.volume_tree_node import VolumeTreeNode  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    VolumeTree = None
    VolumeTreeNode = None


@dataclass
class TreeNode:
    node_id: str
    point: np.ndarray  # (z, y, x)
    parent_id: Optional[str]
    children: List[str] = field(default_factory=list)
    radius: float = 5.0


class GraphNavigator:
    def __init__(self, nodes: Dict[str, TreeNode], root_id: str):
        self.nodes = nodes
        self.root_id = root_id
        self.current_id: str = root_id
        self.visited: set[str] = {root_id}

    @property
    def current(self) -> TreeNode:
        return self.nodes[self.current_id]

    def set_current(self, node_id: str) -> None:
        self.current_id = node_id

    def ancestors_of(self, node_id: str) -> List[str]:
        path: List[str] = []
        nid = node_id
        while nid is not None:
            path.append(nid)
            nid = self.nodes[nid].parent_id
        return path

    def jump_to(self, node_id: str) -> None:
        """
        Jump to an arbitrary node. Marks only its ancestors as visited.
        """
        self.current_id = node_id
        ancestors = set(self.ancestors_of(node_id))
        self.visited = ancestors

    def next(self) -> TreeNode:
        """
        DFS-style forward traversal honoring the natural order of children.
        """
        cur_id = self.current_id
        cur = self.current
        # prefer first unvisited child
        for child_id in cur.children:
            if child_id not in self.visited:
                self.current_id = child_id
                self.visited.add(child_id)
                return self.nodes[child_id]
        # otherwise walk up looking for an unvisited sibling
        probe_id = cur_id
        while probe_id is not None:
            parent_id = self.nodes[probe_id].parent_id
            if parent_id is None:
                break
            parent = self.nodes[parent_id]
            try:
                idx = parent.children.index(probe_id)
            except ValueError:
                idx = -1
            for sibling in parent.children[idx + 1 :]:
                if sibling not in self.visited:
                    self.current_id = sibling
                    self.visited.add(sibling)
                    return self.nodes[sibling]
            probe_id = parent_id
        return cur

    def prev(self) -> TreeNode:
        """
        Move to the parent of the current node. Unmarks the current visited flag.
        """
        cur = self.current
        if cur.parent_id is None:
            return cur
        # unvisit current when walking back
        if cur.node_id in self.visited:
            self.visited.remove(cur.node_id)
        self.current_id = cur.parent_id
        return self.nodes[self.current_id]


def _node_from_volume_tree_node(node: VolumeTreeNode, parent: Optional[str]) -> TreeNode:
    node_id = getattr(node, 'idx', None)
    if node_id is None:
        node_id = getattr(node, 'id', None)
    if node_id is None:
        node_id = getattr(node, 'node_id', None)
    node_id = str(node_id)

    coord = getattr(node, 'coord', None)
    if coord is None:
        coord = getattr(node, 'coordinate', None)
    if coord is None:
        coord = getattr(node, 'point', None)
    if coord is None:
        coord = getattr(node, 'center', None)
    if coord is None:
        coord = getattr(node, 'zyx_vox', None)
    if coord is None:
        raise ValueError('VolumeTreeNode missing coordinate information.')
    coord_arr = np.asarray(coord, dtype=float)
    children = []
    child_attr = getattr(node, 'children', None)
    if child_attr is None:
        child_attr = getattr(node, 'child', None)
    if child_attr is None:
        child_attr = getattr(node, 'childrens', None)
    if child_attr is None:
        child_attr = []
    if child_attr is not None:
        for c in child_attr:
            if VolumeTreeNode is not None and isinstance(c, VolumeTreeNode):
                child_id = getattr(c, 'idx', getattr(c, 'id', None))
                children.append(str(child_id))
            else:
                children.append(str(getattr(c, 'id', getattr(c, 'node_id', c))))
    radius = getattr(node, 'radius', getattr(node, 'r', 5.0))
    return TreeNode(
        node_id=node_id,
        point=coord_arr,
        parent_id=parent,
        children=children,
        radius=float(radius) if radius is not None else 5.0,
    )


def _load_from_volume_tree(path: Path) -> Optional[GraphNavigator]:
    if VolumeTree is None:
        return None
    loader_options = [attr for attr in ('from_file', 'from_graph', 'load', 'read') if hasattr(VolumeTree, attr)]
    tree = None
    for attr in loader_options:
        try:
            tree = getattr(VolumeTree, attr)(str(path))
            break
        except Exception:
            continue
    if tree is None:
        try:
            tree = pickle.load(open(path, 'rb'))
        except Exception:
            return None

    nodes: Dict[str, TreeNode] = {}
    root_node = getattr(tree, 'root', None)
    if root_node is None:
        root_id = getattr(tree, 'root_id', None)
        node_map = getattr(tree, 'nodes', None)
        if node_map and root_id is not None:
            for node in node_map.values():
                parent = getattr(node, 'parent', None)
                parent_id = getattr(parent, 'idx', getattr(parent, 'id', getattr(parent, 'node_id', None)))
                nodes[str(getattr(node, 'idx', getattr(node, 'id', getattr(node, 'node_id', None))))] = _node_from_volume_tree_node(
                    node, str(parent_id) if parent_id is not None else None
                )
            return GraphNavigator(nodes, root_id=str(root_id))
        return None

    def walk(node: VolumeTreeNode, parent_id: Optional[str]) -> None:
        as_node = _node_from_volume_tree_node(node, parent_id)
        nodes[as_node.node_id] = as_node
        child_attr = getattr(node, 'children', None)
        if child_attr is None:
            child_attr = getattr(node, 'child', None)
        if child_attr is None:
            child_attr = getattr(node, 'childrens', None)
        if child_attr is None:
            child_attr = []
        for child in child_attr:
            walk(child, as_node.node_id)

    walk(root_node, None)
    root_id = _node_from_volume_tree_node(root_node, None).node_id
    return GraphNavigator(nodes, root_id=root_id)


def _load_json(path: Path) -> GraphNavigator:
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and 'nodes' in data:
        nodes_spec = data['nodes']
        root_id = str(data.get('root', next(iter(nodes_spec))))
    else:
        nodes_spec = data
        root_id = str(nodes_spec[0]['id'])

    nodes: Dict[str, TreeNode] = {}
    for entry in nodes_spec:
        node_id = str(entry['id'])
        parent_id = entry.get('parent')
        children = [str(c) for c in entry.get('children', [])]
        point = np.asarray(entry.get('coordinate') or entry.get('point'), dtype=float)
        radius = float(entry.get('radius', 5.0))
        nodes[node_id] = TreeNode(
            node_id=node_id,
            point=point,
            parent_id=str(parent_id) if parent_id else None,
            children=children,
            radius=radius,
        )
    return GraphNavigator(nodes, root_id=root_id)


def load_graph(path: Path) -> GraphNavigator:
    """
    Load a skeleton graph from a .graph, .json, or pickle file.
    """
    path = Path(path)
    if path.suffix.lower() == '.json':
        return _load_json(path)
    if path.suffix.lower() in {'.pkl', '.pickle'}:
        obj = pickle.load(open(path, 'rb'))
        if isinstance(obj, GraphNavigator):
            return obj
        if isinstance(obj, dict) and 'nodes' in obj:
            nodes = {
                k: TreeNode(
                    node_id=str(k),
                    point=np.asarray(v['point']),
                    parent_id=v.get('parent'),
                    children=v.get('children', []),
                    radius=float(v.get('radius', 5.0)),
                )
                for k, v in obj['nodes'].items()
            }
            return GraphNavigator(nodes, root_id=str(obj.get('root', next(iter(nodes)))))
    tree_nav = _load_from_volume_tree(path)
    if tree_nav is not None:
        return tree_nav
    # last resort: try json again
    try:
        return _load_json(path)
    except Exception as exc:
        raise RuntimeError(f'Could not parse graph file: {path}') from exc
