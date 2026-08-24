import json

import pytest

from sceneweave import Constituent, SceneHypergraph


def populated_graph() -> SceneHypergraph:
    graph = SceneHypergraph()
    scene = graph.add_node(kind="scene", label="room", parent_id=0)
    first = graph.add_node(
        kind="object",
        label="blue_region",
        parent_id=scene.id,
        position=(1, 2, 3),
        assets={"pointcloud": "assets/a.ply"},
        metadata={"confidence": 1.0},
        feature=[0.1, 0.2],
    )
    second = graph.add_node(kind="object", label="red_region", parent_id=scene.id)
    relation = graph.add_hyperedge(
        kind="relation",
        label="near",
        constituents=[
            Constituent("node", first.id, "neighbor"),
            Constituent("node", second.id, "neighbor"),
        ],
    )
    graph.add_hyperedge(
        kind="unit",
        label="scene_unit",
        constituents=[
            Constituent("node", scene.id, "context"),
            Constituent("hyperedge", relation.id, "relation"),
        ],
    )
    return graph


def test_graph_round_trip_and_stats(tmp_path):
    graph = populated_graph()

    path = graph.save(tmp_path / "nested" / "graph.json")
    restored = SceneHypergraph.load(path)

    assert restored.to_dict() == graph.to_dict()
    assert restored.stats() == {
        "nodes": 4,
        "edges": 3,
        "hyperedges": 2,
        "node_kinds": {"world": 1, "scene": 1, "object": 2},
        "hyperedge_kinds": {"relation": 1, "kit": 0, "unit": 1},
    }
    assert [node.label for node in restored.children(1)] == [
        "blue_region",
        "red_region",
    ]


def test_graph_json_is_compact_and_explicit():
    payload = populated_graph().to_dict()

    assert payload["schema"] == "scene-hypergraph"
    assert payload["schema_version"] == "1.0"
    assert payload["edges"][0] == {"source": 0, "target": 1, "kind": "contains"}
    assert "_history" not in json.dumps(payload)


@pytest.mark.parametrize(
    ("kind", "parent_id"),
    [("object", 0), ("scene", 999), ("world", 0)],
)
def test_invalid_hierarchy_is_rejected(kind, parent_id):
    graph = SceneHypergraph()
    with pytest.raises(ValueError):
        graph.add_node(kind=kind, label="invalid", parent_id=parent_id)


def test_invalid_node_and_hyperedge_payloads_are_rejected():
    graph = SceneHypergraph()
    scene = graph.add_node(kind="scene", label="scene", parent_id=0)
    with pytest.raises(ValueError, match="empty"):
        graph.add_node(kind="object", label=" ", parent_id=scene.id)
    with pytest.raises(ValueError, match="three"):
        graph.add_node(kind="object", label="bad", parent_id=scene.id, position=(1, 2))
    with pytest.raises(ValueError, match="JSON-safe"):
        graph.add_node(
            kind="object",
            label="bad_metadata",
            parent_id=scene.id,
            metadata={"bad": object()},
        )
    with pytest.raises(ValueError, match="at least two"):
        graph.add_hyperedge(
            kind="relation",
            label="bad",
            constituents=[Constituent("node", scene.id, "only")],
        )
    with pytest.raises(ValueError, match="Unknown node"):
        graph.add_hyperedge(
            kind="relation",
            label="bad",
            constituents=[
                Constituent("node", scene.id, "one"),
                Constituent("node", 999, "two"),
            ],
        )


def test_corrupt_serialized_graph_is_rejected():
    payload = populated_graph().to_dict()
    payload["schema_version"] = "2.0"
    with pytest.raises(ValueError, match="Unsupported"):
        SceneHypergraph.from_dict(payload)

    payload = populated_graph().to_dict()
    payload["edges"] = [{"source": 0, "target": 3, "kind": "contains"}]
    with pytest.raises(ValueError, match="do not match"):
        SceneHypergraph.from_dict(payload)

    payload = populated_graph().to_dict()
    payload["nodes"].append(payload["nodes"][-1])
    with pytest.raises(ValueError, match="Duplicate node"):
        SceneHypergraph.from_dict(payload)

    payload = populated_graph().to_dict()
    payload["nodes"][0]["kind"] = "planet"
    with pytest.raises(ValueError, match="node kind"):
        SceneHypergraph.from_dict(payload)

    payload = populated_graph().to_dict()
    payload["hyperedges"][0]["kind"] = "activity"
    with pytest.raises(ValueError, match="hyperedge kind"):
        SceneHypergraph.from_dict(payload)

    payload = populated_graph().to_dict()
    payload["hyperedges"][0]["constituents"][0]["kind"] = "edge"
    with pytest.raises(ValueError, match="constituent kind"):
        SceneHypergraph.from_dict(payload)


def test_loading_non_object_json_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="root"):
        SceneHypergraph.load(path)
