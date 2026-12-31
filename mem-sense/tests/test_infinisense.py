"""Exercise the public presets, native CLI and paper diagnostics entirely offline."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image

from multimodal_memory.adapters.dashscope import DashScopeEmbedder
from multimodal_memory.adapters.visual_refinement import BoundedVisualReranker
from multimodal_memory.evaluation import cli
from multimodal_memory.evaluation.artifacts import digest
from multimodal_memory.evaluation.datasets import memeye
from multimodal_memory.referents import DECOMPOSER_PROMPT
from multimodal_memory.runtime.config import Settings, load_settings
from tools import audit_runs, gallery_direct, memeye_fixed, memlens_judges
from tools.infinisense import diagnose, intervene

PROJECT = Path(__file__).parents[1]
AUDIT = PROJECT / "tools/infinisense"


def test_standalone_software_checksums_and_examples() -> None:
    files = {}
    for line in (AUDIT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        files[name] = expected
        assert sha256((AUDIT / name).read_bytes()).hexdigest() == expected
    assert set(files) == {"README.md", "diagnose.py", "intervene.py", "reproduce.py", "outcomes.json"}
    first, second, third = diagnose.run(diagnose.EXAMPLES)
    assert first["choice_miss"] and first["uniform"] == 0.4
    assert second["requires_more"] and third["lost_clues"] == 1
    summary = diagnose.summarize(diagnose.EXAMPLES)
    assert summary["questions"] == 3 and summary["retrieval"]["all"]["base_incomplete"]["draws"] == 1
    stages, trials = intervene.enroll([intervene.EXAMPLE])
    assert stages["eligible"] == 1
    jobs = [job for job, *_ in intervene.jobs(trials, draws=2, every=True)]
    assert len({job["job"] for job in jobs}) == 8
    assert {job["append"] for job in jobs} == {"b", "c", "e", None}
    grades = [dict(job=job["job"], raw=0.75 if job["append"] == "b" else 0) for job in jobs]
    assert intervene.score(trials, grades, 2, True)["target_minus"]["alternative"]["delta"] == 100
    with pytest.raises(ValueError, match="Missing, stale"):
        intervene.score(trials, grades[1:], 2, True)


class Reader:
    """Emulate the hosted services without sharing a private field with the reader."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def close(self) -> None:
        pass

    def complete(self, messages: list, model: str, *, operation: str = "reader") -> tuple[dict, dict]:
        text = json.dumps(messages)
        if operation == "judge":
            assert "PRIVATE answer" in text and model == "gpt-5.5"
            return {"score": 0.75 if "crossing" in text else 0}, {}
        assert "PRIVATE" not in text
        if operation == "key":
            return {"key": "DERIVED street"}, {}
        if operation == "referent":
            if messages[0]["content"] == DECOMPOSER_PROMPT:
                return {"referents": [{"text": "last view", "kind": "order"}]}, {}
            return {"matches": [{"n": 1, "id": "last"}]}, {}
        if operation == "zoom":
            return {"regions": [{"id": "last", "box": [200, 200, 500, 500]}]}, {}
        assert operation == "reader" and "DERIVED" not in text
        assert ("enlarged region" in text) == self.settings.zoom_enabled
        return {"text": "crossing" if self.settings.referent_enabled else "light", "citations": ["turn"]}, {}


def make_history(root: Path, dataset: str) -> None:
    """The last photo is retrieved but is outside a deliberately small two-image base."""
    (root / "data/dialog").mkdir(parents=True)
    (root / "data/image").mkdir()
    images = ["start", "middle", "last"]
    for name, color in zip(images, ["blue", "red", "green"], strict=True):
        Image.new("RGB", (160, 100), color).save(root / f"data/image/{name}.png")
    raw = {
        "multi_session_dialogues": [{"session_id": "day", "date": "2026-01-01", "dialogues": [{
            "round": "turn", "user": "street", "assistant": "ok",
            "input_image": [f"../image/{name}.png" for name in images], "image_id": images,
            "image_caption": ["PRIVATE annotation"],
        }]}],
        "human-annotated QAs": [{
            "question_id": str(i), "answer": "PRIVATE answer", "question": "After the start and middle, what is in the street?",
            "point": [[cell[:2]], [cell[3:]]] if dataset == "memeye" else "CD", "clue": ["turn"],
        } for i, cell in enumerate(audit_runs.CELLS if dataset == "memeye" else ["CD"])],
    }
    name = "one_Open" if dataset == "memeye" else "one"
    (root / f"data/dialog/{name}.json").write_text(json.dumps(raw))


def run_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str) -> tuple:
    """Use the real local index, native dataset adapters, evidence policies and journals."""
    monkeypatch.setattr(memeye, "TASKS", ("one",))
    monkeypatch.setattr(cli, "OpenAIClient", Reader)
    monkeypatch.setattr(cli, "configure_logging", lambda *_: None)
    monkeypatch.setattr(DashScopeEmbedder, "embed", lambda self, items: [[1.0, 1.0]] * len(items))
    monkeypatch.setattr(BoundedVisualReranker, "rerank", lambda self, query, hits: list(hits))
    data = tmp_path / "source"
    make_history(data, dataset)
    base, full = tmp_path / "base", tmp_path / "full"
    split = "open" if dataset == "memeye" else "all"
    for output, suffix in ((base, "-base"), (full, "")):
        path = PROJECT / f"config.infinisense{suffix}.example.toml"
        # Use a small deterministic index and two regular image slots.
        settings = load_settings(path).model_copy(update={
            "root": tmp_path / "cache", "workers": 1, "dimension": 2, "mode": "lexical",
            "max_images": 2, "supplement_image_slots": 0, "per_observation": 10,
        })
        monkeypatch.setattr(cli, "load_settings", lambda _, cfg=settings: cfg)
        for operation in (["build", "evaluate"] if output == base else ["evaluate"]):
            monkeypatch.setattr(sys, "argv", [
                "multimodal-memory", operation, "--dataset", dataset, "--split", split,
                "--data", str(data), "--config", str(path), "--output", str(output),
            ])
            cli.main()
        assert json.loads((output / "run_status.json").read_bytes())["status"] == "completed"
    return settings, data, base, full


def test_memeye_cli_to_paired_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, data, base, full = run_pair(tmp_path, monkeypatch, "memeye")
    report = audit_runs.audit(data, [full], bases=(base,))
    assert report["memeye"]["macro_pct"] == 100
    assert report["memeye"]["base"]["macro_pct"] == 0
    assert report["memeye"]["judge"] == "gpt-5.5"
    assert report["paired_credit"]["changes"]["completed"]["credit"] == 12
    assert report["runs"][0]["delivery_gap"] == report["runs"][0]["repaired_gap"] == 12
    assert report["coverage_pct"]["fixed_count_complete"] == 0
    assert report["coverage_pct"]["rank_fixed"] == report["coverage_pct"]["rank_pooled"] == 100
    assert report["coverage_pct"]["uniform_at_count"] == 100
    assert report["allocation"][0]["oracle"]["needed"] == report["allocation"][0]["rank"]["budget"] == 12
    assert report["gap_repairs_across_runs"] == {"1": 12}
    assert all(v not in json.dumps(report) for v in ("PRIVATE", "DERIVED", "one_Open", "crossing"))
    moved = tmp_path / "new"
    data.rename(moved)
    assert audit_runs.audit(moved, [full], str(data), bases=(base,)) == report
    with pytest.raises(ValueError, match="fingerprint"):
        audit_runs.audit(moved, [full])
    with pytest.raises(ValueError, match="distinct"):
        audit_runs.audit(moved, [full, full])
    with pytest.raises(ValueError, match="absolute"):
        audit_runs.audit(moved, [full], "old")
    with pytest.raises(ValueError, match="matched calibrated"):
        audit_runs.audit(moved, [base], str(data), bases=(full,))


def test_gallery_replays_frozen_inputs_before_any_service_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, data, base, full = run_pair(tmp_path, monkeypatch, "mem-gallery")
    archive = tmp_path / "direct"
    assert audit_runs.audit(data, [full])["runs"][0]["audited"] == 1
    calls = []

    def reply(client: Reader, payload: dict) -> dict:
        assert "PRIVATE" not in json.dumps(payload) and "DERIVED" not in json.dumps(payload)
        assert "Yes." in json.dumps(payload) and "response_format" not in payload
        calls.append(payload)
        return {"text": "yes", "finish": "stop"}

    monkeypatch.setattr(gallery_direct, "OpenAIClient", Reader)
    monkeypatch.setattr(gallery_direct, "infer", reply)
    args = (cfg, data, base, full, archive)
    assert gallery_direct.run(*args)["pending"] == 2
    assert not calls and not archive.exists()
    report = gallery_direct.run(*args, execute=True, workers=1)
    assert report["matches"] == dict(base=0, full=0, wins=0, losses=0)
    assert len(calls) == 2 and "enlarged region" not in json.dumps(calls[0])
    assert "enlarged region" in json.dumps(calls[1])
    assert gallery_direct.run(*args, execute=True) == report
    assert len(calls) == 2
    with pytest.raises(ValueError, match="Reader configuration"):
        gallery_direct.run(cfg.model_copy(update={"base_url": "https://example.invalid"}), *args[1:], execute=True)
    output = next((archive / "answers").glob("*.json"))
    output.write_text(json.dumps({"key": "stale"}))
    with pytest.raises(ValueError, match="checkpoint"):
        gallery_direct.run(*args, execute=True)
    journal = full / "predictions.jsonl"
    row = json.loads(journal.read_bytes())
    row["trace"]["zoom"]["views"][0]["box"] = [0, 0, 1, 1]
    journal.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Wrong region"):
        gallery_direct.run(*args, execute=True)
    assert len(calls) == 2


def test_audit_rejects_damaged_runs_and_counts_missing_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, data, base, full = run_pair(tmp_path, monkeypatch, "memeye")
    journal = full / "scores.jsonl"
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    rows[0].update(status="service_error", score=None, trace={})
    rows[1].update(score=None)
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = audit_runs.audit(data, [full], bases=(base,))
    assert report["memeye"]["macro_pct"] is None
    assert report["runs"][0]["missing_trace"] == 1 and report["runs"][0]["unscored"] == 2
    assert report["paired_credit"]["draws"] == 10
    rows[2]["trace"]["referent"]["matches"] = ["unknown"]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Invalid match"):
        audit_runs.audit(data, [full])
    fingerprint = full / "run_config.json"
    config = json.loads(fingerprint.read_bytes())
    config["partition"] = "test"
    fingerprint.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="fingerprint"):
        audit_runs.read_run(full)
    del config["fingerprint"]
    fingerprint.write_text(json.dumps(dict(config, fingerprint=digest(config))))
    with pytest.raises(ValueError, match="unpartitioned"):
        audit_runs.read_run(full)


def test_gallery_exact_match_preserves_order_decimals_and_empty_replies(tmp_path: Path) -> None:
    assert gallery_direct.normalize("The A_1, and 1.50!") == "a_1 1.50"
    assert gallery_direct.normalize("A_1, A_2") != gallery_direct.normalize("A_2, A_1")
    answers = tmp_path / "answers"
    answers.mkdir()
    for key, text in (("1", "the red."), ("2", "blue"), ("3", "")):
        (answers / f"{key}.json").write_text(json.dumps(dict(key=key, ok=True, finish="stop", text=text)))
    result = gallery_direct.score({"a": ["1", "2"], "b": ["3", "3"]}, {"a": "red", "b": ""}, tmp_path)
    assert result["matches"] == dict(base=1, full=0, wins=0, losses=1)
    assert result["em_pct"] == dict(base=50, full=0)
    assert result["paired_em_points"]["delta"] == -50
    assert result["paired_em_points"]["ci"] == [-100, 0]


def test_memlens_counts_only_marked_turns_in_answer_sessions(tmp_path: Path) -> None:
    for name, color in [("a", "red"), ("b", "blue"), ("c", "yellow")]:
        Image.new("RGB", (64, 64), color).save(tmp_path / f"{name}.png")

    def turn(image: str, marked: bool) -> dict:
        return dict(role="user", content="photo", images=[{"file": f"{image}.png"}], has_answer=marked)

    item = dict(
        question="What?", answer="secret", question_type="information_extraction",
        haystack_dates=["2026", "2026"], haystack_session_ids=["s1", "s2"],
        haystack_sessions=[[turn("a", True), turn("b", False)], [turn("c", True)]],
        answer_session_ids=["s1"],
    )
    path = tmp_path / "dataset_32k.json"
    path.write_text(json.dumps([dict(item, question_id=str(i)) for i in range(2)]))
    public, cases, rows = {}, {}, []
    run = tmp_path / "run"
    run.mkdir()
    cfg = Settings(root=tmp_path)
    for sample, marked in audit_runs.samples(tmp_path, "memlens", "32k"):
        assert marked == {"s1/0"}
        public[sample.id], hashes = audit_runs.source_digests(sample, tmp_path, None)
        cases.update(hashes)
        case, = sample.cases
        trace = dict(scope=case.query.scope.model_dump(), strategy_version=cfg.strategy_version,
                     hits=[{"observation_id": "s1/0"}], image_ids=["a"])
        row = dict(id=case.id, sample_id=sample.id, status="ok", trace=trace, score=1)
        if sample.id == "1":
            row.update(status="service_error", score=None, trace={})
        rows.append(row)
    config = dict(dataset="memlens", split="32k", protocol="visual-hybrid-v1", partition=None,
                  settings=cfg.model_dump(mode="json"), public_sha256=digest(public),
                  cases_sha256=digest(cases), target_questions=2)
    (run / "run_config.json").write_text(json.dumps(dict(config, fingerprint=digest(config))))
    (run / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = audit_runs.audit(tmp_path, [run])
    assert report["memlens"]["accuracy_pct_missing_as_zero"] == [50]
    assert report["coverage_pct"]["observed"] == 100
    assert report["questions_with_coverage"] == 1
    item["haystack_sessions"][0][0]["has_answer"] = "true"
    path.write_text(json.dumps([dict(item, question_id="1")]))
    with pytest.raises(ValueError, match="answer marker"):
        list(audit_runs.samples(tmp_path, "memlens", "32k"))


def test_paired_credit_weights_orders_evenly_when_a_repeat_is_missing() -> None:
    common = dict(base=["a"], candidates=["b", "c"], required=["b"], retrieved=["b"],
                  question="q", credit=[0.5, 1], selected=["b"])
    records = [dict(common, order="1", run=str(i)) for i in range(3)]
    records.append(dict(common, order="2", run="0", selected=["c"], credit=[0.5, 0]))
    report = diagnose.summarize(records)
    assert report["changes"]["completed"]["draws"] == 3
    assert report["rates_pct"]["observed"] == 50
    assert report["credit"] == pytest.approx(0, abs=1e-15)
    with pytest.raises(ValueError, match="Invalid delivery record"):
        diagnose.summarize(records + records[:1])


def test_standalone_paper_replay_without_installed_packages(tmp_path: Path) -> None:
    """Check the published numbers from outside the checkout with site packages disabled."""
    report, summary, panel = (tmp_path / name for name in ("report.json", "results.md", "panel.json"))
    for script, arguments in (
        ("reproduce.py", ["--output", report, "--summary", summary]),
        ("intervene.py", ["--paper", AUDIT / "outcomes.json", "--output", panel]),
    ):
        subprocess.run([sys.executable, "-I", "-S", AUDIT / script, *arguments], cwd=tmp_path, check=True)
    assert summary.read_text(encoding="utf-8") == (PROJECT / "results/infinisense.md").read_text(encoding="utf-8")
    r, recovered = json.loads(report.read_bytes()), json.loads(panel.read_bytes())
    assert r["delivery_path"]["base_complete_incomplete"] == {"all": [234, 61], "partial": [4, 72]}
    assert r["delivery_path"]["base_misses"]["all"]["per_run"] == [16, 18, 22]
    assert round(r["fixed"]["arms"]["base"]["locator_minus"]["delta"], 2) == -0.54
    assert recovered["stages"]["eligible"] == 56 and recovered["alternatives"] == 144
    assert recovered["shared"]["target_minus"]["nearest"]["delta"] == pytest.approx(
        r["alternatives"]["shared"]["matched_nearest"]["delta"]
    )


def test_fixed_count_replay_holds_text_and_image_count_and_resumes_grading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, data, base, full = run_pair(tmp_path, monkeypatch, "memeye")
    args = (cfg, data, base, full, tmp_path / "fixed")
    original = json.loads((base / "predictions.jsonl").read_bytes().splitlines()[0])["trace"]["image_ids"]
    calls, contexts = [], set()

    class FixedReader(Reader):
        def complete(self, messages: list, model: str, *, operation: str = "reader") -> tuple[dict, dict]:
            calls.append(operation)
            if operation == "judge":
                return super().complete(messages, model, operation=operation)
            assert operation == "reader"
            text = json.dumps(messages)
            assert all(key not in text for key in ("PRIVATE", "DERIVED", "enlarged region"))
            parts = messages[1]["content"]
            images = [p["image_url"]["detail"] for p in parts if p["type"] == "image_url"]
            assert images == ["high", "high"]
            ids = [p["text"].split()[3] for p in parts if p.get("text", "").startswith("History image ID:")]
            assert ids in (original, [original[0], "last"])
            contexts.add((parts[0]["text"], parts[-1]["text"]))
            return {"text": "crossing" if ids[-1] == "last" else "light"}, {}

    monkeypatch.setattr(memeye_fixed, "OpenAIClient", FixedReader)
    plan = memeye_fixed.run(*args)
    assert plan["pending"] == 24 and plan["changed"] == 12 and plan["history_images_per_arm"] == 24
    assert not calls and not args[-1].exists()
    result = memeye_fixed.run(*args, execute=True, workers=1)
    assert result["j_pct"] == [0, 100] and result["locator_minus_base"]["wins"] == 12
    assert result["coverage_points"] == 0 and result["failed"] == [0, 0]
    assert calls == ["reader", "judge"] * 24 and len(contexts) == 1
    # Simulate interruption between a successful read and publication of its grade.
    next((args[-1] / "score").glob("*.json")).unlink()
    calls.clear()
    assert memeye_fixed.run(*args)["pending"] == 1
    assert memeye_fixed.run(*args, execute=True) == result
    assert memeye_fixed.run(*args, execute=True) == result
    assert calls == ["judge"]
    with pytest.raises(ValueError, match="Changed requests"):
        memeye_fixed.run(cfg.model_copy(update={"judge_model": "different"}), *args[1:], execute=True)
    assert calls == ["judge"]


def test_audit_frozen_scoring_is_bound_to_source_and_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, data, base, full = run_pair(tmp_path, monkeypatch, "memeye")
    calls = []

    class Judge(Reader):
        def complete(self, messages: list, model: str, *, operation: str = "reader") -> tuple[dict, dict]:
            assert operation == "judge" and model == self.settings.judge_model
            calls.append(model)
            return {"score": 0.25}, {}

    monkeypatch.setattr(cli, "OpenAIClient", Judge)

    def rejudge(run: Path, name: str) -> Path:
        cfg, _ = audit_runs.read_run(run)
        monkeypatch.setattr(cli, "load_settings", lambda _: Settings.model_validate(cfg["settings"]))
        output = tmp_path / f"{run.name}-{name}"
        monkeypatch.setattr(sys, "argv", [
            "multimodal-memory", "rescore", "--dataset", "memeye", "--split", "open", "--data", str(data),
            "--output", str(run), "--rescore-output", str(output), "--judge-model", name,
        ])
        cli.main()
        return output

    original = {p: p.read_bytes() for run in (base, full) for p in run.iterdir() if p.is_file()}
    first, second = rejudge(full, "other"), rejudge(base, "other")
    result = audit_runs.audit(data, [full], bases=(base,), rescores=(first,), base_rescores=(second,))
    assert result["memeye"]["judge"] == "other"
    assert result["memeye"]["macro_pct"] == result["memeye"]["base"]["macro_pct"] == 50
    assert result["paired_credit"]["credit"] == 0
    assert calls == ["other"] * 24 and all(p.read_bytes() == raw for p, raw in original.items())
    with pytest.raises(ValueError, match="different judges"):
        audit_runs.audit(data, [full], bases=(base,), rescores=(first,), base_rescores=(rejudge(base, "third"),))
    with pytest.raises(ValueError, match="different frozen inputs"):
        audit_runs.audit(data, [full], rescores=(second,))
    journal = first / "scores.jsonl"
    journal.write_bytes(b"".join(journal.read_bytes().splitlines(keepends=True)[:-1]))
    with pytest.raises(ValueError, match="Incomplete scoring"):
        audit_runs.audit(data, [full], rescores=(first,))


def test_memlens_public_panel_shares_predictions_and_counts_missing_as_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    raw = [{
        "question_id": str(i), "question": "What?", "answer": "reference",
        "question_type": "information_extraction", "haystack_session_ids": ["one"],
        "haystack_dates": ["2026"], "haystack_sessions": [[{"role": "user", "content": "private history"}]],
        "answer_session_ids": [],
    } for i in range(3)]
    (data / "dataset_32k.json").write_text(json.dumps(raw))
    public, cases = {}, {}
    for sample, _ in audit_runs.samples(data, "memlens", "32k"):
        public[sample.id], hashes = audit_runs.source_digests(sample, data, None)
        cases.update(hashes)
    base, full, output = tmp_path / "base", tmp_path / "full", tmp_path / "judge"
    for folder, suffix in ((base, "-base"), (full, "")):
        folder.mkdir()
        cfg = load_settings(PROJECT / f"config.infinisense{suffix}.example.toml")
        run = dict(dataset="memlens", split="32k", protocol="visual-hybrid-v1", target_questions=3,
                   settings=cfg.model_dump(mode="json"), partition=None, scoring_sha256="rubric",
                   public_sha256=digest(public), cases_sha256=digest(cases))
        (folder / "run_config.json").write_text(json.dumps(dict(run, fingerprint=digest(run))))
        answers = ("same", folder.name, "" if folder == full else "other")
        (folder / "predictions.jsonl").write_text("".join(
            json.dumps(dict(id=str(i), sample_id=str(i), prediction=text, status="ok" if text else "service_error"))
            + "\n" for i, text in enumerate(answers)
        ))
    calls = []

    class MockClient:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["base_url"] == cfg.base_url

        def close(self) -> None:
            pass

    def grade(client: MockClient, controller: object, payload: dict) -> dict:
        prompt = payload["messages"][0]["content"]
        assert prompt.endswith("[Scoring Rationale]:") and "<Standard Answer>: reference" in prompt
        assert "private history" not in prompt
        calls.append(payload["model"])
        return dict(score=1, parser="json", status="stop", model=payload["model"])

    monkeypatch.setattr(memlens_judges, "OpenAI", MockClient)
    monkeypatch.setattr(memlens_judges, "grade", grade)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    args = (cfg, data, base, full, output)
    preview = memlens_judges.run(*args, "gpt-5.5")
    assert preview["pending"] == 4 and preview["zero_without_call"] == [0, 1]
    assert not calls and not output.exists()
    result = memlens_judges.run(*args, "gpt-5.5", execute=True)
    assert result["correct"] == {"base": 3, "full": 2}
    assert result["accuracy_pct"]["full"] == pytest.approx(200 / 3)
    assert memlens_judges.run(*args, "gpt-5.5", execute=True) == result
    with pytest.raises(ValueError, match="Changed requests"):
        memlens_judges.run(*args, "qwen4-max", execute=True)
    assert calls == ["gpt-5.5"] * 4
    assert memlens_judges.decision('{"answer_score":0} [Score]: 1') == (0, "json")
    assert memlens_judges.decision("Deserves 1 point.") == (1, "prose")
    assert memlens_judges.decision("[Score]: 1") == (1, "score")
    assert memlens_judges.decision("unparsed") == (0, "default")
