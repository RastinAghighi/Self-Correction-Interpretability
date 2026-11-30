"""Runtime profile validation: incompatible settings are rejected at load time."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from selfcorr.config.registry import Registry
from selfcorr.config.schema import ProfileConfig
from selfcorr.errors import ConfigError


def test_three_profiles_exist(registry):
    assert set(registry.profiles) == {"test", "pilot", "full"}


def test_test_profile_is_cpu_offline_and_synthetic_only(registry):
    test = registry.profiles["test"]
    assert (test.device, test.allow_research_weights, test.allow_network) == ("cpu", False, False)
    assert test.artifact_namespace == "test"
    assert registry.models[test.subject_model].role == "test"
    assert test.annotation_backend == "mock" and test.annotator_model is None


def test_scientific_profiles_never_allow_synthetic_or_mock(registry):
    for name in ("pilot", "full"):
        prof = registry.profiles[name]
        assert not prof.allow_synthetic_data and not prof.allow_mock_backends, name
        assert prof.artifact_namespace == "scientific" and prof.require_authorization, name
        assert registry.models[prof.subject_model].role == "subject"
        assert registry.models[prof.annotator_model].role == "annotator"
    assert registry.profiles["pilot"].resource_limits.max_questions_per_dataset == 200
    assert registry.profiles["full"].resource_limits.max_questions_per_dataset is None


def _variant(registry, name: str, **changes) -> dict:
    data = registry.profiles[name].model_dump(mode="json")
    for key, value in changes.items():
        if key.startswith("limits__"):
            data["resource_limits"][key.removeprefix("limits__")] = value
        else:
            data[key] = value
    return data


@pytest.mark.parametrize(
    "name, changes, message",
    [
        ("test", {"allow_research_weights": True}, "must not allow research model weights"),
        ("test", {"allow_network": True}, "must not allow network access"),
        ("test", {"device": "cuda"}, "must run on cpu"),
        ("test", {"artifact_namespace": "scientific"}, "'test' artifact namespace"),
        ("test", {"limits__max_questions_per_dataset": 5000}, "cap questions per dataset"),
        ("test", {"limits__max_gpu_hours": 1.0}, "must not budget GPU time"),
        ("pilot", {"allow_synthetic_data": True}, "must not allow synthetic data"),
        ("pilot", {"allow_mock_backends": True}, "must not allow synthetic data or mock backends"),
        ("pilot", {"annotation_backend": "mock"}, "must not use mock annotation"),
        ("pilot", {"generation_backend": "scripted_fixture"}, "scripted generation"),
        ("pilot", {"require_authorization": False}, "explicit --authorize"),
        ("pilot", {"artifact_namespace": "test"}, "'scientific' artifact namespace"),
        ("pilot", {"limits__max_questions_per_dataset": None}, "pilot profile must cap"),
        ("full", {"checkpointing": False, "resume_supported": False}, "requires checkpointing"),
        ("full", {"require_persistent_storage": False}, "persistent storage"),
        ("full", {"id": "pilot"}, "must equal its mode"),
    ],
)
def test_incompatible_profile_settings_are_rejected(registry, name, changes, message):
    with pytest.raises(ValidationError, match=message):
        ProfileConfig.model_validate(_variant(registry, name, **changes))


def test_test_profile_cannot_reference_research_weights(config_copy, mutate_yaml):
    mutate_yaml(config_copy / "profiles" / "test.yaml", lambda d: d.update(subject_model="deepseek_r1_distill_llama_8b"))
    with pytest.raises(ConfigError, match="must not reference research model 'deepseek_r1_distill_llama_8b'"):
        Registry.load(config_copy)


def test_pilot_profile_cannot_silently_use_a_test_model(config_copy, mutate_yaml):
    mutate_yaml(config_copy / "profiles" / "pilot.yaml", lambda d: d.update(subject_model="tiny_llama_4l"))
    with pytest.raises(ConfigError, match="subject_model 'tiny_llama_4l' has role 'test'"):
        Registry.load(config_copy)


def test_generation_cap_must_fit_the_position_limit(config_copy, mutate_yaml):
    mutate_yaml(config_copy / "profiles" / "full.yaml", lambda d: d["resource_limits"].update(max_new_tokens=200000))
    with pytest.raises(ConfigError, match="position limit 131072"):
        Registry.load(config_copy)


def test_research_models_are_pinned_and_architecture_verified(registry):
    subject = registry.models["deepseek_r1_distill_llama_8b"]
    assert subject.revision == subject.tokenizer_revision == "6a6f4aa4197940add57724a7707d069478df56b1"
    assert subject.num_layers == 32 and subject.architecture.hidden_size == 4096
    assert subject.architecture_verified and subject.chat_template.verified
    assert subject.chat_template.generation_suffix.endswith("<think>\n")
    assert (subject.generation_defaults.temperature, subject.generation_defaults.top_p) == (0.6, 0.95)
    assert registry.models["tiny_llama_32l"].num_layers == 32
    assert registry.models["tiny_llama_4l"].architecture.hidden_size == 64
