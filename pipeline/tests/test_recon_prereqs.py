"""Unittest suite for recon-tool prerequisites (ticket 07).

Run with:
    python -m unittest discover -s pipeline/tests -p test_recon_prereqs.py -v
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from lib import plate_classify as pc  # noqa: E402


def _load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load_script("ticket07_run_colmap", PIPELINE / "bin" / "run_colmap.py")
pch = _load_script("ticket07_patch_clamp_holes", PIPELINE / "bin" / "patch_clamp_holes.py")


class _StopAfterFeature(Exception):
    pass


class RunColmapThreadCapTests(unittest.TestCase):
    def _run_feature_main(self, feature_cfg, slurm_value, feature_generic="FeatureExtraction"):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tree = td / "D01"
            tree.mkdir()
            cfg = {
                "project": {"root": str(td), "data_root": str(td)},
                "environment": {"colmap_executable": "colmap"},
                "colmap": {"feature_extractor": feature_cfg},
                "masks": {"enabled": False},
            }
            cfg_path = td / "pipeline_config.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            args = SimpleNamespace(
                tree=str(tree), config=str(cfg_path), keep_existing=False,
                rebuild_from_matching=False, mask_path=None,
                export_sparse=False, scale_aruco=False,
            )
            prefixes = {
                "feature_generic": feature_generic,
                "feature_sift": "SiftExtraction",
                "matching_generic": "FeatureMatching",
                "matching_sift": "SiftMatching",
            }
            captured = []

            def fake_run_command(cmd, **kwargs):
                captured.append(list(cmd))
                raise _StopAfterFeature()

            env = dict(os.environ)
            env.pop("SLURM_CPUS_PER_TASK", None)
            if slurm_value is not None:
                env["SLURM_CPUS_PER_TASK"] = slurm_value
            with mock.patch.object(rc, "parse_args", return_value=args), \
                    mock.patch.object(rc, "colmap_option_prefixes", return_value=prefixes), \
                    mock.patch.object(rc, "run_command", side_effect=fake_run_command), \
                    mock.patch.dict(os.environ, env, clear=True):
                try:
                    rc.main()
                except _StopAfterFeature:
                    pass
            if not captured:
                self.fail("feature_extractor command was not emitted")
            return captured[0]

    @staticmethod
    def _flag_value(cmd, flag):
        for i, item in enumerate(cmd[:-1]):
            if item == flag:
                return cmd[i + 1]
        return None

    def test_config_num_threads_overrides_env(self):
        cmd = self._run_feature_main({"num_threads": 12}, "4")
        self.assertEqual(
            self._flag_value(cmd, "--FeatureExtraction.num_threads"), "12"
        )

    def test_slurm_cpus_per_task_fallback(self):
        cmd = self._run_feature_main({}, "6")
        self.assertEqual(
            self._flag_value(cmd, "--FeatureExtraction.num_threads"), "6"
        )

    def test_default_threads_is_8(self):
        cmd = self._run_feature_main({}, None)
        self.assertEqual(
            self._flag_value(cmd, "--FeatureExtraction.num_threads"), "8"
        )

    def test_legacy_prefix_uses_same_option_name(self):
        cmd = self._run_feature_main({"num_threads": 5}, None, "SiftExtraction")
        self.assertEqual(
            self._flag_value(cmd, "--SiftExtraction.num_threads"), "5"
        )

    def test_invalid_num_threads_raises(self):
        for bad in (0, -2, "abc", "2.5", ""):
            with self.subTest(value=bad):
                with self.assertRaises((ValueError, rc.PipelineError)):
                    self._run_feature_main({"num_threads": bad}, None)

    def test_shipped_config_sets_feature_num_threads_8(self):
        cfg = yaml.safe_load(
            (ROOT / "pipeline" / "config" / "pipeline_config.yaml").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            cfg["colmap"]["feature_extractor"]["num_threads"], 8
        )


class PatchClampHolesLimitsTests(unittest.TestCase):
    def test_limit_types_include_magenta_bump_keys(self):
        for key in (
            "magenta_max_seed_elong_bump",
            "magenta_elong_bump_min_height_mm",
        ):
            self.assertIn(key, pch.LIMIT_TYPES)
            self.assertIs(pch.LIMIT_TYPES[key], float)

    def test_cli_flags_parse(self):
        args = pch.parse_args([
            "--in-dir", "in", "--out-dir", "out", "--mm-per-unit", "1.0",
            "--magenta-max-seed-elong-bump", "5.0",
            "--magenta-elong-bump-min-height-mm", "1.2",
        ])
        self.assertEqual(args.limit_magenta_max_seed_elong_bump, 5.0)
        self.assertEqual(args.limit_magenta_elong_bump_min_height_mm, 1.2)

    def test_shipped_config_has_both_magenta_bump_keys(self):
        doc = yaml.safe_load(
            (ROOT / "pipeline" / "config" / "pipeline_config.yaml").read_text(
                encoding="utf-8"
            )
        )
        section = doc["patch_clamp_holes"]
        self.assertIn("magenta_max_seed_elong_bump", section)
        self.assertIn("magenta_elong_bump_min_height_mm", section)


class PlateClassifyTests(unittest.TestCase):
    def _assert_plate(self, result):
        self.assertTrue(result["is_plate_guess"])
        self.assertEqual(result["role_guess"], "PLATE")
        self.assertTrue(result["plate_reason"])

    def _assert_sherd(self, result):
        self.assertFalse(result["is_plate_guess"])
        self.assertEqual(result["role_guess"], "SHERD")
        self.assertEqual(result["plate_reason"], "")

    def test_d05_grey_plate(self):
        result = pc.classify_component([196.1, 195.0, 189.9], [45.01, 210.97, 156.29], False)
        self._assert_plate(result)
        via_alias = pc.is_plate_guess([196.1, 195.0, 189.9], [45.01, 210.97, 156.29], False)
        self.assertEqual(result, via_alias)

    def test_grey_plate_unsorted_extent_order(self):
        result = pc.classify_component([196.1, 195.0, 189.9], [210.97, 45.01, 156.29], False)
        self._assert_plate(result)

    def test_grey_plate_other_ordering(self):
        result = pc.is_plate_guess([190.0, 188.0, 185.0], [150.0, 200.0, 50.0], False)
        self._assert_plate(result)

    def test_watertight_grey_sherd_is_sherd(self):
        result = pc.classify_component([180.0, 178.0, 172.0], [25.0, 190.0, 140.0], True)
        self._assert_sherd(result)

    def test_small_open_bottom_grey_sherd_is_sherd(self):
        result = pc.classify_component([180.0, 178.0, 172.0], [18.0, 95.0, 70.0], False)
        self._assert_sherd(result)

    def test_warm_coloured_sherd_is_sherd(self):
        result = pc.classify_component([60.0, 90.0, 150.0], [45.0, 210.0, 156.0], False)
        self._assert_sherd(result)

    def test_blue_plate_plate_sized(self):
        result = pc.classify_component([190.0, 80.0, 40.0], [45.0, 210.0, 156.0], True)
        self._assert_plate(result)

    def test_blue_plate_open_bottom_small(self):
        result = pc.is_plate_guess([190.0, 80.0, 40.0], [10.0, 60.0, 40.0], False)
        self._assert_plate(result)

    def test_blue_hsv_case(self):
        result = pc.classify_component([80.0, 60.0, 62.0], [45.0, 210.0, 156.0], True)
        self._assert_plate(result)

    def test_watertight_small_blue_sherd_is_sherd(self):
        result = pc.classify_component([190.0, 80.0, 40.0], [10.0, 60.0, 40.0], True)
        self._assert_sherd(result)


if __name__ == "__main__":
    unittest.main()
