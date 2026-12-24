"""Configuration loading: valid configs load; malformed, incomplete or inconsistent configs fail loudly."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from selfcorr.config.loader import find_config_dir, load_yaml, parse_config
from selfcorr.config.registry import Registry
from selfcorr.config.schema import ModelConfig
from selfcorr.errors import ConfigError

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "configs"


def test_real_configuration_loads_and_has_stable_digest(registry):
    assert len(registry.datasets) == 14
    assert re.fullmatch(r"[0-9a-f]{64}", registry.config_digest)
    assert Registry.load(registry.config_dir).config_digest == registry.config_digest
    # Every loaded file is accounted for in the digest map, with POSIX-style relative paths.
    assert all("\\" not in rel and not rel.startswith("/") for rel in registry.file_digests)
    # M2: the locked protected list moved out of the retired slot-era targets file; slot files are not loaded.
    assert "pool/protected_evaluation.yaml" in registry.file_digests
    assert not any(rel.startswith(("experiments/", "historical/")) for rel in registry.file_digests)


def test_duplicate_yaml_keys_are_rejected():
    with pytest.raises(ConfigError, match="duplicate key 'revision'"):
        load_yaml(FIXTURES / "duplicate_key.yaml")


def test_malformed_yaml_is_rejected():
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_yaml(FIXTURES / "malformed.yaml")


def test_non_mapping_and_empty_files_are_rejected(tmp_path):
    (tmp_path / "list.yaml").write_text("- a\n- b\n", encoding="utf-8")
    (tmp_path / "empty.yaml").write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="top level must be a mapping"):
        load_yaml(tmp_path / "list.yaml")
    with pytest.raises(ConfigError, match="empty"):
        load_yaml(tmp_path / "empty.yaml")


def test_missing_required_field_is_reported(config_copy, mutate_yaml):
    path = config_copy / "datasets" / "deepmath_103k.yaml"
    mutate_yaml(path, lambda d: d["source"].pop("revision"))
    with pytest.raises(ConfigError) as excinfo:
        Registry.load(config_copy)
    message = str(excinfo.value)
    assert "deepmath_103k.yaml" in message and "revision" in message and "Field required" in message


def test_misspelled_field_is_rejected(config_copy, mutate_yaml):
    mutate_yaml(config_copy / "profiles" / "test.yaml", lambda d: d.update(allow_netwrok=False))
    with pytest.raises(ConfigError, match="allow_netwrok"):
        Registry.load(config_copy)


def test_mutable_revision_is_rejected(config_copy, mutate_yaml):
    mutate_yaml(config_copy / "datasets" / "gsm8k.yaml", lambda d: d["source"].update(revision="main"))
    with pytest.raises(ConfigError, match="revision"):
        Registry.load(config_copy)


def test_wrong_type_is_rejected(tmp_path):
    path = tmp_path / "bad_model.yaml"
    source = (Path(__file__).resolve().parents[2] / "configs" / "models" / "tiny_llama_4l.yaml").read_text(encoding="utf-8")
    path.write_text(source.replace("num_hidden_layers: 4", "num_hidden_layers: four"), encoding="utf-8")
    with pytest.raises(ConfigError, match="num_hidden_layers"):
        parse_config(path, ModelConfig)


def test_file_name_must_match_id(config_copy):
    (config_copy / "models" / "tiny_llama_4l.yaml").rename(config_copy / "models" / "tiny.yaml")
    with pytest.raises(ConfigError, match="must match the file name"):
        Registry.load(config_copy)


def test_unknown_adapter_is_rejected(config_copy, mutate_yaml):
    mutate_yaml(config_copy / "datasets" / "lemma.yaml", lambda d: d.update(adapter="hf_does_not_exist"))
    with pytest.raises(ConfigError, match="unknown adapter 'hf_does_not_exist'"):
        Registry.load(config_copy)


def test_alias_collision_across_datasets_is_rejected(config_copy, mutate_yaml):
    mutate_yaml(config_copy / "datasets" / "numinamath_1_5.yaml", lambda d: d["aliases"].append("deepmath"))
    with pytest.raises(ConfigError, match="'deepmath' is used by both"):
        Registry.load(config_copy)


def test_yml_extension_is_not_silently_ignored(config_copy):
    (config_copy / "datasets" / "extra.yml").write_text("schema_version: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"\.yaml extension"):
        Registry.load(config_copy)


def test_retired_experiment_directory_is_rejected(config_copy, monkeypatch):
    # M2: a restored configs/experiments/ (the retired slot architecture) is refused, never silently ignored, and the
    # historical target-set selector cannot be applied to the active registry.
    (config_copy / "experiments").mkdir()
    (config_copy / "experiments" / "my_notes.yaml").write_text("a: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="slot architecture was retired"):
        Registry.load(config_copy)
    (config_copy / "experiments" / "my_notes.yaml").unlink()
    (config_copy / "experiments").rmdir()
    monkeypatch.setenv("SELFCORR_COLLECTION_TARGETS", "reduced")
    with pytest.raises(ConfigError, match="historical slot-era target set"):
        Registry.load(config_copy)


def test_config_dir_from_environment(config_copy, monkeypatch):
    monkeypatch.setenv("SELFCORR_CONFIG_DIR", str(config_copy))
    assert find_config_dir() == config_copy.resolve()


def test_non_config_directory_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="not a selfcorr configuration directory"):
        find_config_dir(tmp_path)


def test_config_digest_tracks_content(config_copy, registry):
    path = config_copy / "datasets" / "gsm8k.yaml"
    path.write_text(path.read_text(encoding="utf-8") + "\n# reviewed\n", encoding="utf-8")
    changed = Registry.load(config_copy)
    assert changed.config_digest != registry.config_digest
    assert changed.file_digests["datasets/gsm8k.yaml"] != registry.file_digests["datasets/gsm8k.yaml"]
