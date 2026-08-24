import json

import numpy as np
from PIL import Image

from sceneweave import ScenePipeline, ScenePipelineConfig, SemanticConfig
from sceneweave.pipeline.demo_analysis import DemoFrameAnalyzer
from sceneweave.semantics import (
    ObjectSemantics,
    OpenAICompatibleSemanticProvider,
    SceneSemanticEnricher,
    SceneSemantics,
    SemanticHyperedgePlanner,
)


def quadrant_image(size: int = 48) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    half = size // 2
    image[:half, :half] = (220, 30, 30)
    image[:half, half:] = (30, 180, 40)
    image[half:, :half] = (30, 60, 220)
    image[half:, half:] = (225, 225, 225)
    return image


class AggregationProvider:
    name = "aggregation-test"

    def __init__(self):
        self.identification_calls = 0

    def identify_objects(self, frame):
        del frame
        responses = [
            ["couch", "lamp", "ghost"],
            ["sofa", "lamp"],
            ["couch", "chair", "lamp"],
        ]
        response = responses[self.identification_calls]
        self.identification_calls += 1
        return response

    def canonicalize_classes(self, classes):
        return {item: "sofa" if item == "couch" else item for item in classes}

    def describe_scene(self, frames):
        return {
            "label": "living room",
            "description": f"Observed in {len(frames)} frames.",
        }

    def describe_region(self, crop, candidate_classes, context):
        assert crop.size
        assert candidate_classes == ["sofa", "lamp"]
        labels = ["sofa", "lamp", "desk", "monitor"]
        return {
            "semantic_class": labels[context["region_id"]],
            "function": "test role",
            "description": "Grounded test description.",
            "confidence": 0.8,
        }

    def propose_hyperedges(self, objects, frames):
        raise AssertionError("not used in enrichment test")

    def validate_unit(self, unit, objects):
        raise AssertionError("not used in enrichment test")


class FunctionalProvider:
    name = "scripted"

    def identify_objects(self, frame):
        del frame
        return ["chair", "desk", "monitor", "keyboard"]

    def canonicalize_classes(self, classes):
        return {item: item for item in classes}

    def describe_scene(self, frames):
        return {
            "label": "workspace",
            "description": f"Workspace from {len(frames)} frame(s).",
        }

    def describe_region(self, crop, candidate_classes, context):
        del crop, candidate_classes
        labels = ["chair", "desk", "monitor", "keyboard"]
        functions = ["seating", "work_surface", "display", "text_input"]
        index = context["region_id"]
        return {
            "semantic_class": labels[index],
            "function": functions[index],
            "description": f"Grounded {labels[index]} region.",
            "confidence": 0.9,
        }

    def propose_hyperedges(self, objects, frames):
        del objects, frames
        return {
            "relations": [
                {
                    "key": "chair_desk",
                    "relation_type": "co_functional_with",
                    "region_ids": [0, 1],
                    "description": "Chair and desk support seated work.",
                    "confidence": 0.9,
                },
                {
                    "key": "desk_monitor",
                    "relation_type": "enables",
                    "region_ids": [1, 2],
                    "description": "Desk supports use of the monitor.",
                    "confidence": 0.7,
                },
                {
                    "key": "keyboard_monitor",
                    "relation_type": "acts_on",
                    "region_ids": [3, 2],
                    "description": "Keyboard input acts on the computer display workflow.",
                    "confidence": 0.8,
                },
                {
                    "key": "hallucinated",
                    "relation_type": "enables",
                    "region_ids": [0, 999],
                    "description": "Invalid relation.",
                    "confidence": 1.0,
                },
            ],
            "kits": [
                {
                    "key": "furniture",
                    "label": "workspace_furniture",
                    "member_region_ids": [0, 1],
                    "description": "Furniture used for seated work.",
                }
            ],
            "basic_units": [
                {
                    "key": "seated_work",
                    "label": "seated_work",
                    "member_region_ids": [0, 1],
                    "description": "A seated work area.",
                    "roles": [
                        {"region_id": 0, "role": "seat"},
                        {"region_id": 1, "role": "surface"},
                    ],
                    "relation_keys": ["chair_desk"],
                    "kit_keys": ["furniture"],
                    "child_unit_keys": [],
                },
                {
                    "key": "computer_interaction",
                    "label": "computer_interaction",
                    "member_region_ids": [2, 3],
                    "description": "Display and text input unit.",
                    "roles": [
                        {"region_id": 2, "role": "display"},
                        {"region_id": 3, "role": "input"},
                    ],
                    "relation_keys": ["keyboard_monitor"],
                    "kit_keys": [],
                    "child_unit_keys": [],
                },
            ],
            "high_level_units": [
                {
                    "key": "workstation",
                    "label": "workstation",
                    "member_region_ids": [],
                    "description": "A workstation.",
                    "roles": [],
                    "relation_keys": [],
                    "kit_keys": [],
                    "child_unit_keys": ["seated_work", "computer_interaction"],
                }
            ],
        }

    def validate_unit(self, unit, objects):
        del objects
        count = len(unit["member_region_ids"]) + len(unit["child_unit_keys"])
        return {
            "is_valid": count >= 2,
            "rejection_reason": "" if count >= 2 else "too small",
        }


class EmptyHyperedgeProvider(FunctionalProvider):
    def propose_hyperedges(self, objects, frames):
        del objects, frames
        return {
            "relations": [],
            "kits": [],
            "basic_units": [],
            "high_level_units": [],
        }


def make_semantics() -> SceneSemantics:
    labels = ["chair", "desk", "monitor", "keyboard"]
    return SceneSemantics(
        label="workspace",
        description="A workspace.",
        identified_classes=(),
        objects=tuple(
            ObjectSemantics(
                region_id=index,
                semantic_class=label,
                function="test",
                description=label,
                position=(float(index), 1.0, 0.0),
                confidence=1.0,
                evidence_frame_indices=(0,),
                source="scripted",
            )
            for index, label in enumerate(labels)
        ),
        provider="scripted",
    )


def test_multiframe_class_aggregation_and_region_enrichment():
    frames = [quadrant_image() for _ in range(3)]
    config = ScenePipelineConfig.demo(
        segments=4,
        sample_stride=4,
        semantics=SemanticConfig(provider="demo", min_class_frame_count=2),
    )
    analysis = DemoFrameAnalyzer().analyze(frames[0], config)
    provider = AggregationProvider()

    result = SceneSemanticEnricher().enrich(frames, analysis, 0, config, provider)

    assert provider.identification_calls == 3
    assert result.label == "living_room"
    assert [item.label for item in result.identified_classes] == ["sofa", "lamp"]
    assert [item.frame_count for item in result.identified_classes] == [3, 3]
    assert result.objects[0].semantic_class == "sofa"
    assert result.objects[0].evidence_frame_indices == (0, 1, 2)
    assert result.objects[2].evidence_frame_indices == (0,)


def test_hyperedge_planner_filters_hallucinated_ids_and_keeps_hierarchy():
    provider = FunctionalProvider()
    plan = SemanticHyperedgePlanner().plan(
        make_semantics(),
        [quadrant_image()],
        ScenePipelineConfig.demo(),
        provider,
    )

    assert {item.relation_type for item in plan.relations} == {
        "co_functional_with",
        "enables",
        "acts_on",
    }
    assert len(plan.kits) == 1
    assert [item.key for item in plan.basic_units] == [
        "seated_work",
        "computer_interaction",
    ]
    assert plan.high_level_units[0].child_unit_keys == (
        "seated_work",
        "computer_interaction",
    )
    assert any("invalid relation" in warning for warning in plan.warnings)


def test_model_mode_keeps_an_empty_hyperedge_plan_empty():
    plan = SemanticHyperedgePlanner().plan(
        make_semantics(),
        [quadrant_image()],
        ScenePipelineConfig(mode="model"),
        EmptyHyperedgeProvider(),
    )

    assert plan.basic_units == ()
    assert plan.high_level_units == ()
    assert plan.warnings == ()


def test_pipeline_writes_scripted_semantics_and_nested_units(tmp_path):
    image_path = tmp_path / "scene.png"
    Image.fromarray(quadrant_image()).save(image_path)
    output = tmp_path / "run"

    result = ScenePipeline(semantic_provider=FunctionalProvider()).run(
        image_path,
        output,
        ScenePipelineConfig.demo(segments=4, sample_stride=4, seed=3),
    )

    labels = {edge.label for edge in result.graph.hyperedges.values()}
    assert {"co_functional_with", "enables", "acts_on"}.issubset(labels)
    assert result.summary["semantics"]["provider"] == "scripted"
    assert result.summary["hyperedges"]["functional_relations"] == 3
    assert result.summary["hyperedges"]["basic_units"] == 2
    assert result.summary["hyperedges"]["high_level_units"] == 1
    workstation = next(
        edge for edge in result.graph.hyperedges.values() if edge.label == "workstation"
    )
    assert workstation.metadata["level"] == "high"
    assert {item.kind for item in workstation.constituents} == {"hyperedge"}
    assert all(
        node.metadata["semantic_source"] == "scripted"
        for node in result.graph.nodes.values()
        if node.kind == "object"
    )


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def test_openai_compatible_provider_uses_structured_multimodal_requests(
    monkeypatch,
):
    results = {
        "identify_objects": {"classes": ["chair", "desk"]},
        "canonicalize_classes": {
            "aliases": [
                {"source": "couch", "canonical": "sofa"},
                {"source": "desk", "canonical": "desk"},
            ]
        },
        "describe_scene": {"label": "office", "description": "An office."},
        "describe_region": {
            "semantic_class": "chair",
            "function": "seating",
            "description": "A chair.",
            "confidence": 0.9,
        },
        "propose_semantic_hyperedges": {
            "relations": [],
            "kits": [],
            "basic_units": [],
            "high_level_units": [],
        },
        "validate_functional_unit": {"is_valid": True, "rejection_reason": ""},
    }
    requests = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data)
        task = body["response_format"]["json_schema"]["name"]
        requests.append((request, timeout, body))
        response = {"choices": [{"message": {"content": json.dumps(results[task])}}]}
        return FakeHTTPResponse(response)

    monkeypatch.setattr("sceneweave.semantics.openai_client.urlopen", fake_urlopen)
    monkeypatch.setenv("TEST_SCENEWEAVE_KEY", "test-secret")
    provider = OpenAICompatibleSemanticProvider(
        base_url="http://localhost:1234/v1",
        model="vision-model",
        api_key_env="TEST_SCENEWEAVE_KEY",
        timeout_seconds=12,
        strict_schema=True,
    )
    image = quadrant_image()

    assert provider.identify_objects(image) == ["chair", "desk"]
    assert provider.canonicalize_classes(["couch", "desk"])["couch"] == "sofa"
    assert provider.describe_scene([image])["label"] == "office"
    assert provider.describe_region(image, ["chair"], {})["function"] == "seating"
    assert provider.propose_hyperedges([], [image])["relations"] == []
    assert provider.validate_unit({}, [])["is_valid"] is True

    assert len(requests) == 6
    first_request, timeout, first_body = requests[0]
    assert first_request.full_url == "http://localhost:1234/v1/chat/completions"
    assert first_request.headers["Authorization"] == "Bearer test-secret"
    assert timeout == 12
    assert first_body["model"] == "vision-model"
    user_content = first_body["messages"][1]["content"]
    assert user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert first_body["response_format"]["json_schema"]["strict"] is True
