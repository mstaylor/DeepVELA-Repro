"""hpc/vista/3d-unet-scaling/shard.py splits the KiTS19 inference cases across ranks and merges their accuracy logs."""

import importlib.util
import json
import pickle
from pathlib import Path

import pytest

SHARD = Path(__file__).resolve().parents[1] / "hpc/vista/3d-unet-scaling/shard.py"
spec = importlib.util.spec_from_file_location("scaling_shard", SHARD)
shard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shard)


def preprocessed(tmp_path, shapes):
    source = tmp_path / "pre"
    (source / "nifti").mkdir(parents=True)
    cases = list(shapes)
    for case in cases:
        (source / f"{case}.pkl").write_bytes(b"x")
        (source / "nifti" / case).mkdir()
    content = {"file_list": cases, "cases": {c: {"image_shape": shapes[c], "case": c} for c in cases}}
    (source / "preprocessed_files.pkl").write_bytes(pickle.dumps(content))
    return source


def test_largest_cases_go_first_onto_the_least_loaded_rank():
    sizes = {"a": 10, "b": 7, "c": 6, "d": 5, "e": 4}
    assert shard.balanced_shards(sizes, ["a", "b", "c", "d", "e"], 2) == [["a", "d"], ["b", "c", "e"]]


def test_every_case_lands_on_exactly_one_rank_in_file_list_order():
    order = [f"case_{i:05d}" for i in range(43)]
    sizes = {case: (i * 37) % 101 + 1 for i, case in enumerate(order)}
    shards = shard.balanced_shards(sizes, order, 16)
    assert sorted(c for s in shards for c in s) == sorted(order)
    assert all(s == sorted(s, key=order.index) for s in shards)


def test_one_rank_gets_every_case():
    assert shard.balanced_shards({"a": 1, "b": 2}, ["a", "b"], 1) == [["a", "b"]]


def test_more_ranks_than_cases_is_refused():
    with pytest.raises(ValueError):
        shard.balanced_shards({"a": 1}, ["a"], 2)


def test_case_size_is_the_preprocessed_voxel_count():
    assert shard.case_sizes({"cases": {"a": {"image_shape": (2, 3, 4)}}}) == {"a": 24}


def test_rank_view_holds_only_its_cases_and_links_the_source(tmp_path):
    source = preprocessed(tmp_path, {"a": (4, 4, 4), "b": (2, 2, 2), "c": (3, 3, 3)})
    target = tmp_path / "rank1"
    shard.write_rank_view(source, target, ["c", "b"])
    content = pickle.loads((target / "preprocessed_files.pkl").read_bytes())
    assert content["file_list"] == ["c", "b"]
    assert set(content["cases"]) == {"b", "c"}
    assert (target / "c.pkl").resolve() == (source / "c.pkl").resolve()
    assert (target / "nifti" / "b").resolve() == (source / "nifti" / "b").resolve()


def test_merged_log_maps_each_rank_index_to_the_full_file_list():
    full = ["a", "b", "c", "d"]
    rank_logs = [(["b", "d"], [{"seq_id": 0, "qsl_idx": 1, "data": "dd"}, {"seq_id": 1, "qsl_idx": 0, "data": "bb"}]),
                 (["a", "c"], [{"seq_id": 0, "qsl_idx": 0, "data": "aa"}, {"seq_id": 1, "qsl_idx": 1, "data": "cc"}])]
    merged = shard.merge_logs(rank_logs, full)
    assert {full[e["qsl_idx"]]: e["data"] for e in merged} == {"a": "aa", "b": "bb", "c": "cc", "d": "dd"}
    assert [e["seq_id"] for e in merged] == [0, 1, 2, 3]


def test_a_case_missing_from_the_merged_logs_is_refused():
    with pytest.raises(ValueError):
        shard.merge_logs([(["a"], [{"seq_id": 0, "qsl_idx": 0, "data": "aa"}])], ["a", "b"])


def test_a_case_logged_by_two_ranks_is_refused():
    rank_logs = [(["a"], [{"seq_id": 0, "qsl_idx": 0, "data": "aa"}]),
                 (["a", "b"], [{"seq_id": 0, "qsl_idx": 0, "data": "aa"}, {"seq_id": 1, "qsl_idx": 1, "data": "bb"}])]
    with pytest.raises(ValueError):
        shard.merge_logs(rank_logs, ["a", "b"])


def test_cli_split_then_merge_round_trips(tmp_path):
    source = preprocessed(tmp_path, {"a": (4, 4, 4), "b": (2, 2, 2), "c": (3, 3, 3)})
    runs = tmp_path / "run"
    for rank in range(2):
        shard.main(["split", "--source", str(source), "--ranks", "2", "--rank", str(rank),
                    "--target", str(runs / f"rank{rank}" / "data")])
        files = pickle.loads((runs / f"rank{rank}" / "data" / "preprocessed_files.pkl").read_bytes())["file_list"]
        (runs / f"rank{rank}" / "mlperf_log_accuracy.json").write_text(json.dumps(
            [{"seq_id": i, "qsl_idx": i, "data": case} for i, case in enumerate(files)]))
    out = runs / "merged.json"
    shard.main(["merge", "--source", str(source), "--ranks", "2", "--run-dir", str(runs), "--out", str(out)])
    merged = json.loads(out.read_text())
    assert {["a", "b", "c"][e["qsl_idx"]]: e["data"] for e in merged} == {"a": "a", "b": "b", "c": "c"}
    assert json.loads((runs / "shards.json").read_text())["shards"] == [["a"], ["b", "c"]]
