#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Element Graph analysis module.

Builds an undirected graph from entity pairs extracted by relation extraction,
and provides topological metrics (diameter, connectivity) used by
Complexity-Aware Verification (Algorithm 1) to route sentences to Direct or
Element-based verification.
"""

from typing import Dict, List, Optional, Set, Tuple

import networkx as nx


class ElementGraph:
    """Undirected graph built from entity pairs for topological routing."""

    def __init__(self, pairs: List[List[str]]):
        self._graph = nx.Graph()
        for pair in pairs:
            if len(pair) == 2 and pair[0].strip() and pair[1].strip():
                self._graph.add_edge(pair[0].strip(), pair[1].strip())

    # ------------------------------------------------------------------
    # Topological properties
    # ------------------------------------------------------------------

    @property
    def num_nodes(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self._graph.number_of_edges()

    @property
    def is_connected(self) -> bool:
        if self.num_nodes <= 1:
            return True
        return nx.is_connected(self._graph)

    @property
    def diameter(self) -> int:
        """Graph diameter; 0 for empty / single-node graphs.

        For disconnected graphs the maximum component diameter is returned.
        """
        if self.num_nodes <= 1:
            return 0
        if self.is_connected:
            return nx.diameter(self._graph)
        max_diam = 0
        for component in nx.connected_components(self._graph):
            subgraph = self._graph.subgraph(component)
            if subgraph.number_of_nodes() > 1:
                max_diam = max(max_diam, nx.diameter(subgraph))
        return max_diam

    def classify(self, delta: int = 2) -> str:
        """Return ``'simple'`` if diameter <= *delta* AND connected, else ``'complex'``."""
        if self.num_nodes == 0:
            return "simple"
        if self.diameter <= delta and self.is_connected:
            return "simple"
        return "complex"

    # ------------------------------------------------------------------
    # Neighbor / sub-graph queries
    # ------------------------------------------------------------------

    def get_neighbors(self, entity: str) -> List[str]:
        if entity in self._graph:
            return list(self._graph.neighbors(entity))
        return []

    def get_neighbor_pairs_for_entities(self, entities: List[str]) -> List[List[str]]:
        """Collect edges incident to *entities* (used as graph-neighbor context for Re-Verify)."""
        neighbor_pairs: List[List[str]] = []
        seen_edges: Set[Tuple[str, str]] = set()
        for entity in entities:
            for neighbor in self.get_neighbors(entity):
                edge = tuple(sorted((entity, neighbor)))
                if edge not in seen_edges:
                    seen_edges.add(edge)
                    neighbor_pairs.append([edge[0], edge[1]])
        return neighbor_pairs

    def get_connected_components(self) -> List[List[str]]:
        return [list(c) for c in nx.connected_components(self._graph)]

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def to_info_dict(self) -> Dict:
        """Summary dict suitable for JSON serialization."""
        return {
            "diameter": self.diameter,
            "is_connected": self.is_connected,
            "complexity": self.classify(),
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
        }


if __name__ == "__main__":
    sample_pairs = [
        ["Albert Einstein", "1879"],
        ["Albert Einstein", "Ulm"],
        ["Ulm", "Germany"],
    ]
    graph = ElementGraph(sample_pairs)
    print(f"nodes={graph.num_nodes}, edges={graph.num_edges}")
    print(f"diameter={graph.diameter}, connected={graph.is_connected}")
    print(f"classify={graph.classify(delta=2)}")
    print(f"neighbors of 'Albert Einstein': {graph.get_neighbors('Albert Einstein')}")
    print(f"info: {graph.to_info_dict()}")

    disconnected_pairs = [
        ["A", "B"],
        ["C", "D"],
        ["D", "E"],
        ["E", "F"],
    ]
    graph2 = ElementGraph(disconnected_pairs)
    print(f"\nDisconnected graph: {graph2.to_info_dict()}")
    print(f"classify(delta=2)={graph2.classify(delta=2)}")
