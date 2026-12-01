"""Tests for config loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from text2sql.config import PipelineConfig, load_config

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


class TestLoadConfig:
    def test_all_repo_configs_load(self):
        yaml_files = sorted(CONFIGS_DIR.glob("*.yaml"))
        assert len(yaml_files) >= 3
        for path in yaml_files:
            cfg = load_config(path)
            assert isinstance(cfg, PipelineConfig)
            assert cfg.run_name
            assert cfg.model_name

    def test_smoke_config_values(self):
        cfg = load_config(CONFIGS_DIR / "smoke.yaml")
        assert cfg.run_name == "smoke"
        assert cfg.model_name == "Qwen/Qwen2.5-0.5B-Instruct"
        assert cfg.load_in_4bit is True
        assert (cfg.n_train, cfg.n_val, cfg.n_test) == (200, 20, 20)
        assert cfg.max_steps == 20

    def test_defaults_applied(self):
        cfg = load_config(CONFIGS_DIR / "smoke.yaml")
        assert cfg.seed == 42
        assert cfg.report_to == "none"
        assert cfg.dataset_name == "b-mc2/sql-create-context"

    def test_unknown_key_raises(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("run_name: x\nmodel_name: y\nnot_a_real_key: 1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="not_a_real_key"):
            load_config(path)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "missing.yaml")

    def test_non_mapping_raises(self, tmp_path):
        path = tmp_path / "list.yaml"
        path.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(ValueError, match="mapping"):
            load_config(path)

    def test_paths_derived_from_run_name(self):
        cfg = PipelineConfig(run_name="demo", model_name="m")
        assert cfg.outputs_dir.name == "demo"
        assert cfg.adapter_path == cfg.outputs_dir / "adapter"
        assert cfg.reports_dir.name == "demo"
        assert cfg.test_file.name == "test.jsonl"
