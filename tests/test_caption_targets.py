import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from library import caption_targets as targets
from tests.test_merged_nlp_captions import nlp_caption
from tools.preview_dataset_captions import load_caption_runtime, subset_defaults


@pytest.fixture(scope="module")
def runtime():
    return load_caption_runtime()


def item(runtime, **overrides):
    values = dict(subset_defaults(runtime), use_merged_captions=True, image_dir="images",
        merged_caption_mode_weights="tags=1,short=1,tags+short=2",
        merged_caption_target_proportions="tags_only=.2,nlp_only=.3,mixed=.5")
    values.update(overrides)
    return SimpleNamespace(**values)


def info(caption, repeats=1):
    return SimpleNamespace(caption=caption, num_repeats=repeats)


def mixed():
    return nlp_caption(("tags", "solo"), ("short", "A portrait."))


def test_family_targets_normalize_for_item_availability_and_preserve_rng(runtime, tmp_path):
    subset = item(runtime)
    # One quarter of exposure can only produce tags; the requested .3 is
    # feasible, but simply using tags=.3 would exceed it after normalization.
    subset.merged_caption_target_proportions = "tags_only=.3,nlp_only=.3,mixed=.4"
    infos = [info(nlp_caption(("tags", "solo"))), info(mixed(), 3)]
    rng = random.getstate()
    report, stats = targets.calibrate_subset(subset, infos, tmp_path, runtime)
    assert random.getstate() == rng
    assert report["status"] == "ready" and report["floors"]["tags_only"] == .25
    assert report["achieved"] == pytest.approx(dict(tags_only=.3, nlp_only=.3, mixed=.4), abs=1e-5)
    assert stats["images"] == 2 and stats["exposures"] == 4
    assert Path(stats["report_path"]).is_file()
    counts = Counter()
    for seed in range(5000):
        random.seed(seed)
        # Explicit 1:3 exposure ratio, matching the calibration's repeats.
        caption = infos[seed % 4 != 0].caption
        sections = runtime.parse_merged_caption_sections(caption)
        chosen = runtime.choose_merged_caption_modes(sections, report["recipe"])
        counts[targets.family("+".join(chosen))] += 1
    assert {key: counts[key]/5000 for key in targets.FAMILIES} == pytest.approx(report["targets"], abs=.025)


def test_exact_modes_and_within_family_preferences(runtime, tmp_path):
    subset = item(runtime, merged_caption_target_proportions="tags=.1,short=.4,tags+short=.5")
    report, _ = targets.calibrate_subset(subset, [info(mixed())], tmp_path, runtime)
    assert report["achieved"] == pytest.approx(dict(tags=.1, short=.4, **{"tags+short": .5}), abs=1e-6)
    subset = item(runtime, merged_caption_mode_weights="tags=1,short=2,json_names=6,tags+short=1")
    caption = nlp_caption(("tags", "solo"), ("short", "A portrait."), ("json_names", "background: A room."))
    report, _ = targets.calibrate_subset(subset, [info(caption)], tmp_path, runtime)
    assert report["weights"]["json_names"]/report["weights"]["short"] == pytest.approx(3)


def test_restart_reuses_records_and_fit_without_rewriting(runtime, tmp_path, monkeypatch):
    subset = item(runtime)
    infos = [info(mixed())]
    first, stats = targets.calibrate_subset(subset, infos, tmp_path, runtime)
    path = Path(stats["path"])
    before = path.read_bytes(), path.stat().st_mtime_ns
    report_stat = Path(stats["report_path"]).stat().st_mtime_ns
    monkeypatch.setattr(targets, "availability", lambda *args: pytest.fail("Should reuse availability"))
    monkeypatch.setattr(targets, "fit", lambda *args: pytest.fail("Should reuse fit"))
    second, stats = targets.calibrate_subset(subset, infos, tmp_path, runtime)
    assert first == second and stats["fit_reused"] and stats["reused"] == 1 and stats["built"] == 0
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert Path(stats["report_path"]).stat().st_mtime_ns == report_stat


def test_interrupted_scan_commits_and_resumes(runtime, tmp_path, monkeypatch):
    subset = item(runtime)
    infos = [info(mixed()), info(nlp_caption(("tags", "hat"), ("short", "Another portrait.")))]
    original = targets.availability
    calls = []

    def interrupt(*args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(*args)

    monkeypatch.setattr(targets, "availability", interrupt)
    with pytest.raises(KeyboardInterrupt):
        targets.calibrate_subset(subset, infos, tmp_path, runtime)
    path, = (tmp_path/".cache"/"caption_targets").glob("*.sqlite")
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM availability").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM fits").fetchone()[0] == 0
    monkeypatch.setattr(targets, "availability", original)
    _, stats = targets.calibrate_subset(subset, infos, tmp_path, runtime)
    assert stats["reused"] == stats["built"] == 1


def test_cancelled_fit_and_missing_report_resume_from_database(runtime, tmp_path, monkeypatch):
    subset = item(runtime)
    original = targets.fit
    monkeypatch.setattr(targets, "fit", lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        targets.calibrate_subset(subset, [info(mixed())], tmp_path, runtime)
    monkeypatch.setattr(targets, "fit", original)
    _, stats = targets.calibrate_subset(subset, [info(mixed())], tmp_path, runtime)
    assert stats["reused"] == 1 and stats["built"] == 0
    Path(stats["report_path"]).unlink()
    monkeypatch.setattr(targets, "fit", lambda *args: pytest.fail("Completed fit should be persisted"))
    _, stats = targets.calibrate_subset(subset, [info(mixed())], tmp_path, runtime)
    assert stats["fit_reused"] and Path(stats["report_path"]).is_file()


def test_changed_inputs_reuse_only_compatible_work(runtime, tmp_path):
    subset = item(runtime)
    _, first = targets.calibrate_subset(subset, [info(mixed())], tmp_path, runtime)
    subset.merged_caption_target_proportions = "tags_only=.4,nlp_only=.3,mixed=.3"
    _, changed = targets.calibrate_subset(subset, [info(mixed())], tmp_path, runtime)
    assert first["path"] == changed["path"] and changed["reused"] == 1 and not changed["fit_reused"]
    _, changed = targets.calibrate_subset(subset, [info(nlp_caption(("tags", "hat"), ("short", "A new portrait.")))], tmp_path, runtime)
    assert changed["built"] == 1
    subset.merged_caption_field_preset = "visual"
    _, changed = targets.calibrate_subset(subset, [info(mixed())], tmp_path, runtime)
    assert changed["path"] != first["path"] and changed["built"] == 1
    subset.merged_caption_field_preset = ""
    _, changed = targets.calibrate_subset(subset, [info(mixed(), 5)], tmp_path, runtime)
    assert changed["reused"] == 1 and not changed["fit_reused"]


def test_parallel_training_processes_share_one_fit(runtime, tmp_path):
    subset = item(runtime)
    _, first = targets.calibrate_subset(subset, [info(mixed())], tmp_path, runtime)
    path = Path(first["path"])
    path.unlink()  # Test-owned database: force concurrent fresh preparation.
    code = """
import json, sys, faulthandler
faulthandler.dump_traceback_later(15)
from pathlib import Path
from types import SimpleNamespace
from library.caption_targets import calibrate_subset
from tools.preview_dataset_captions import load_caption_runtime
spec = json.loads(sys.argv[1])
runtime = load_caption_runtime()
Path(spec['ready']).write_text('ready')
report, stats = calibrate_subset(SimpleNamespace(**spec['subset']),
    [SimpleNamespace(caption=spec['caption'], num_repeats=1)], Path(spec['base']), runtime)
Path(spec['output']).write_text(json.dumps(stats))
"""
    workers = []
    logs = []
    ready = [tmp_path/f"ready-{index}" for index in range(2)]
    outputs = [tmp_path/f"output-{index}.json" for index in range(2)]
    try:
        with targets.cache_lock(path):
            for signal, output in zip(ready, outputs):
                spec = dict(subset=vars(subset), caption=mixed(), base=str(tmp_path), ready=str(signal), output=str(output))
                log = (tmp_path/f'worker-{len(logs)}.log').open('w', encoding='utf-8')
                logs.append(log)
                workers.append(subprocess.Popen([sys.executable, "-c", code, json.dumps(spec)],
                    stdout=subprocess.DEVNULL, stderr=log))
            deadline = time.monotonic()+20
            while not all(signal.is_file() for signal in ready):
                assert time.monotonic() < deadline and all(worker.poll() is None for worker in workers)
                time.sleep(.05)
        assert all(worker.wait(timeout=30) == 0 for worker in workers)
        stats = [json.loads(output.read_text()) for output in outputs]
        assert sorted(result["built"] for result in stats) == [0, 1]
        assert sorted(result["fit_reused"] for result in stats) == [False, True]
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=10)
        for log in logs:
            log.close()


def test_infeasible_target_is_saved_and_never_silently_applied(runtime, tmp_path, monkeypatch):
    subset = item(runtime)
    with pytest.raises(ValueError, match="impossible"):
        targets.calibrate_subset(subset, [info(nlp_caption(("tags", "solo")))], tmp_path, runtime)
    report_path, = (tmp_path/".cache"/"caption_targets").glob("*.report.json")
    assert json.loads(report_path.read_text())["floors"]["tags_only"] == 1
    monkeypatch.setattr(targets, "fit", lambda *args: pytest.fail("Should reuse infeasibility report"))
    with pytest.raises(ValueError, match="impossible"):
        targets.calibrate_subset(subset, [info(nlp_caption(("tags", "solo")))], tmp_path, runtime)


def test_zero_targets_remove_modes_and_no_candidate_is_an_error(runtime, tmp_path):
    subset = item(runtime, merged_caption_target_proportions="tags_only=1")
    report, _ = targets.calibrate_subset(subset, [info(mixed())], tmp_path, runtime)
    assert report["recipe"] == "tags=1"
    with pytest.raises(ValueError, match="fallback"):
        targets.calibrate_subset(item(runtime), [info(nlp_caption(("json_names", "background: A room.")))], tmp_path, runtime)


@pytest.mark.parametrize("text", ["tags_only=.5", "tags_only=nan,nlp_only=nan", "tags_only=.5,tags_only=.5",
    "tags=.5,mixed=.5", "tags=.1,short=.9", "tags_only=-1,nlp_only=2"])
def test_invalid_targets(text):
    with pytest.raises(ValueError):
        targets.parse_targets(text, ["tags", "short", "tags+short"])


def test_actual_training_loader_applies_only_enabled_subset_and_reuses_on_restart(tmp_path):
    from library import config_util
    from library.train_util import add_dataset_arguments
    from tests.test_downloaded_latent_tar_dataset import FakeTokenizer, write_latent_tar_pair
    one, _ = write_latent_tar_pair(tmp_path, "one", "one.npz", 1., caption=mixed())
    two, _ = write_latent_tar_pair(tmp_path, "two", "two.npz", 1., caption=mixed())
    parser = argparse.ArgumentParser()
    add_dataset_arguments(parser, True, True, True)
    config_util.add_config_arguments(parser)
    args = parser.parse_args(["--dataset_config", str(tmp_path/"dataset.toml")])
    config = dict(datasets=[dict(resolution=[64,64], batch_size=1, subsets=[
        dict(image_dir=str(one), use_merged_captions=True, merged_caption_mode_weights="tags=1,short=1,tags+short=1",
             merged_caption_target_proportions="tags_only=.1,nlp_only=.3,mixed=.6", merged_caption_target_cache_dir="persistent"),
        dict(image_dir=str(two), use_merged_captions=True, merged_caption_mode_weights="tags=1")])])
    generator = config_util.BlueprintGenerator(config_util.ConfigSanitizer(True, True, False, True))
    for restart in (False, True):
        plan = generator.generate(config, args, tokenizer=FakeTokenizer(), max_token_length=None).dataset_group
        group = config_util.generate_dataset_group_by_blueprint(plan)
        dataset = group.datasets[0]
        enabled, disabled = dataset.subsets
        assert enabled.merged_caption_mode_weights != "tags=1,short=1,tags+short=1"
        assert disabled.merged_caption_mode_weights == "tags=1"
        assert dataset._caption_target_results[0]["fit_reused"] == restart
        assert Path(dataset._caption_target_results[0]["path"]).parent == tmp_path/"persistent"
        assert group[0]["captions"]


def test_default_off_and_all_subset_types_forward_settings():
    from library import config_util
    from library.train_util import DreamBoothSubset, FineTuningSubset, ControlNetSubset
    for params, cls, extra in ((config_util.DreamBoothSubsetParams, DreamBoothSubset, {}),
        (config_util.FineTuningSubsetParams, FineTuningSubset, dict(metadata_file="data.json")),
        (config_util.ControlNetSubsetParams, ControlNetSubset, dict(conditioning_data_dir="conditions"))):
        assert params().merged_caption_target_proportions == ""
        subset = cls(**asdict(params(image_dir="images", merged_caption_target_proportions="tags_only=1", **extra)))
        assert subset.merged_caption_target_proportions == "tags_only=1"


@pytest.mark.parametrize("kind", ["finetuning", "controlnet"])
def test_actual_other_training_loaders_use_fitted_weights(tmp_path, kind):
    from PIL import Image
    from library import config_util
    from library.train_util import add_dataset_arguments
    from tests.test_downloaded_latent_tar_dataset import FakeTokenizer
    images = tmp_path/"images"
    images.mkdir()
    Image.new("RGB", (64,64)).save(images/"one.png")
    (images/"one_merged_captions.txt").write_text(mixed(), encoding="utf-8")
    subset = dict(image_dir=str(images), use_merged_captions=True,
        merged_caption_mode_weights="tags=1,short=1,tags+short=1",
        merged_caption_target_proportions="tags_only=.1,nlp_only=.3,mixed=.6")
    if kind == "finetuning":
        metadata = tmp_path/"metadata.json"
        metadata.write_text(json.dumps({str(images/"one.png"): dict(caption=mixed())}))
        subset["metadata_file"] = str(metadata)
    else:
        conditions = tmp_path/"conditions"
        conditions.mkdir()
        Image.new("RGB", (64,64)).save(conditions/"one.png")
        subset["conditioning_data_dir"] = str(conditions)
    parser = argparse.ArgumentParser()
    add_dataset_arguments(parser, True, True, True)
    config_util.add_config_arguments(parser)
    args = parser.parse_args(["--dataset_config", str(tmp_path/"dataset.toml")])
    plan = config_util.BlueprintGenerator(config_util.ConfigSanitizer(True, True, True, True)).generate(
        dict(datasets=[dict(resolution=[64,64], subsets=[subset])]), args,
        tokenizer=FakeTokenizer(), max_token_length=None).dataset_group
    group = config_util.generate_dataset_group_by_blueprint(plan)
    dataset = group.datasets[0]
    owner = getattr(dataset, "dreambooth_dataset_delegate", dataset)
    report = json.loads(Path(dataset._caption_target_results[0]["report_path"]).read_text())
    assert owner.subsets[0].merged_caption_mode_weights == report["recipe"]
    assert group[0]["captions"]


def test_calibration_uses_filtered_retained_items_only(tmp_path):
    from library import config_util
    from library.train_util import add_dataset_arguments
    from tests.test_downloaded_latent_tar_dataset import FakeTokenizer, write_latent_tar_pair
    write_latent_tar_pair(tmp_path, "keep", "keep.npz", 1., caption=mixed())
    write_latent_tar_pair(tmp_path, "remove", "remove.npz", 1., caption="remove_this")
    parser = argparse.ArgumentParser()
    add_dataset_arguments(parser, True, True, True)
    plan = config_util.BlueprintGenerator(config_util.ConfigSanitizer(True, True, False, True)).generate(dict(
        datasets=[dict(resolution=[64,64], subsets=[dict(image_dir=str(tmp_path),
            use_merged_captions=True, merged_caption_mode_weights="tags=1,short=1,tags+short=1",
            merged_caption_target_proportions="tags_only=.1,nlp_only=.3,mixed=.6",
            remove_filter=[dict(contains=["remove_this"], rate=1.)])])]), parser.parse_args([]),
        tokenizer=FakeTokenizer(), max_token_length=None).dataset_group
    # Place auto-generated artifacts in the test's persistent config directory.
    plan._caption_target_base = tmp_path
    dataset = config_util.generate_dataset_group_by_blueprint(plan).datasets[0]
    assert dataset._caption_target_results[0]["images"] == 1
