"""A recovered journal stays appendable without losing completed predictions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multimodal_memory.evaluation.artifacts import append_json, load_records
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample, JudgeScore
from multimodal_memory.models import AnswerResult, MemoryQuery, MemoryScope


def test_complete_unterminated_record_preserves_bytes_and_next_append(tmp_path: Path) -> None:
    path = tmp_path / 'predictions.jsonl'
    original = b'{ "id" : "first", "prediction" : "original" }'
    path.write_bytes(original)
    assert load_records(path)['first']['prediction'] == 'original'
    assert path.read_bytes() == original + b'\n'
    append_json(path, {'id': 'next', 'prediction': 'second'})
    assert list(load_records(path)) == ['first', 'next']
    assert path.read_bytes().startswith(original + b'\n')


@pytest.mark.parametrize('tail', [b'{"id":', b'{"id":"cut","prediction":"\xe4\xb8', b'\n'])
@pytest.mark.parametrize('prefix', [b'', b'{ "id" : "first" }\r\n'])
def test_torn_last_record_can_resume_and_append(tmp_path: Path, prefix: bytes, tail: bytes) -> None:
    path = tmp_path / 'predictions.jsonl'
    path.write_bytes(prefix + tail)
    assert set(load_records(path)) == ({'first'} if prefix else set())
    assert path.read_bytes() == prefix
    append_json(path, {'id': 'next'})
    assert set(load_records(path)) == ({'first', 'next'} if prefix else {'next'})


@pytest.mark.parametrize('bad', [b'{broken}\n', b'{"id":"\xe4\xb8"}\n', b'\n'])
def test_middle_corruption_never_modifies_file(tmp_path: Path, bad: bytes) -> None:
    path = tmp_path / 'predictions.jsonl'
    original = b'{"id":"first"}\n' + bad + b'{"id":"last"}\n'
    path.write_bytes(original)
    with pytest.raises(ValueError, match='Corrupted checkpoint record'):
        load_records(path)
    assert path.read_bytes() == original


@pytest.mark.parametrize('ending', [b'\n', b'\r\n'])
@pytest.mark.parametrize('prefix', [b'', b'{"id":"first"}\n'])
@pytest.mark.parametrize('bad', [b'{broken}', b'{"id":', b'{"id":"\xff"}'])
def test_terminated_corrupt_last_record_is_not_a_torn_write(
    tmp_path: Path, ending: bytes, prefix: bytes, bad: bytes,
) -> None:
    """A newline-terminated damaged record must survive for investigation."""
    path = tmp_path / 'predictions.jsonl'
    original = prefix + bad + ending
    path.write_bytes(original)
    with pytest.raises(ValueError, match='Corrupted checkpoint record'):
        load_records(path)
    assert path.read_bytes() == original


@pytest.mark.parametrize('filename', ['predictions.jsonl', 'scores.jsonl'])
def test_runner_rejects_terminated_corruption_before_query_or_score(
    tmp_path: Path, filename: str,
) -> None:
    from multimodal_memory.evaluation import runner

    path = tmp_path / filename
    original = b'{"id":"saved","score":1}\n{"id":"damaged",broken}\n'
    path.write_bytes(original)
    # Rejection must precede even accessing service/scorer attributes.
    with pytest.raises(ValueError, match='Corrupted checkpoint record'):
        runner.evaluate_samples('memlens', [], SimpleNamespace(), SimpleNamespace(), tmp_path, 2)
    assert path.read_bytes() == original


@pytest.mark.parametrize('tail', [b' \t\n', b'\r\n', b' \t\r\n'])
def test_one_trailing_whitespace_line_remains_recoverable(tmp_path: Path, tail: bytes) -> None:
    path = tmp_path / 'predictions.jsonl'
    prefix = b'{"id":"saved"}\n'
    path.write_bytes(prefix + tail)
    assert load_records(path) == {'saved': {'id': 'saved'}}
    assert path.read_bytes() == prefix


def test_complete_unicode_lines_duplicates_and_crlf_are_unchanged(tmp_path: Path) -> None:
    path = tmp_path / 'predictions.jsonl'
    original = ('{"id":"a","prediction":"old"}\r\n'
                '{"id":"a","prediction":"中文\u2028inside"}\r\n').encode()
    path.write_bytes(original)
    assert load_records(path)['a']['prediction'] == '中文\u2028inside'
    assert path.read_bytes() == original


def test_missing_and_empty_files(tmp_path: Path) -> None:
    path = tmp_path / 'missing.jsonl'
    assert load_records(path) == {} and not path.exists()
    path.write_bytes(b'')
    assert load_records(path) == {} and path.read_bytes() == b''


def test_every_byte_cut_remains_appendable(tmp_path: Path) -> None:
    """Include complete JSON before LF and partial multi-byte code points."""
    records = [{'id': 'a', 'prediction': 'first 中文'},
               {'id': 'b', 'prediction': 'emoji 🐾\u2028line'},
               {'id': 'a', 'prediction': 'latest'}]
    raw = b''.join((json.dumps(row, ensure_ascii=False) + '\n').encode() for row in records)
    path = tmp_path / 'predictions.jsonl'
    for cut in range(len(raw) + 1):
        path.write_bytes(raw[:cut])
        expected = {}
        for line in raw[:cut].splitlines():
            try:
                row = json.loads(line.decode('utf-8'))
            except (json.JSONDecodeError, UnicodeDecodeError):
                break
            expected[row['id']] = row
        assert load_records(path) == expected
        preserved = path.read_bytes()
        append_json(path, {'id': 'next', 'prediction': 'next'})
        assert load_records(path) == {**expected, 'next': {'id': 'next', 'prediction': 'next'}}
        assert path.read_bytes().startswith(preserved)


def test_jsonl_does_not_accept_a_different_encoding(tmp_path: Path) -> None:
    path = tmp_path / 'predictions.jsonl'
    path.write_bytes(json.dumps({'id': 'wrong-encoding'}).encode('utf-16'))
    assert load_records(path) == {} and path.read_bytes() == b''


def test_runner_reuses_unterminated_prediction_before_appending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from multimodal_memory.evaluation import runner

    monkeypatch.setattr(runner, 'load_records', load_records)
    query_calls: list[str] = []

    class Repository:
        def clear_views(self) -> None:
            pass

        def units(self, scope: MemoryScope) -> tuple:
            return ()

    class Service:
        settings = SimpleNamespace(workers=1)
        lexical_views: dict = {}
        repository = Repository()

        def query(self, query: MemoryQuery) -> AnswerResult:
            query_calls.append(query.text)
            return AnswerResult(text=query.text)

    class Scorer:
        def score(self, dataset: str, case: EvaluationCase, prediction: str) -> JudgeScore:
            assert prediction == case.id
            return JudgeScore(score=1, raw_score=1)

    sample = EvaluationSample(id='sample', observations=(), cases=tuple(
        EvaluationCase(id=name, answer=name, query=MemoryQuery(text=name, scope=MemoryScope(corpus_id='test', sample_id='sample')))
        for name in ('saved', 'new')
    ))
    path = tmp_path / 'predictions.jsonl'
    saved = json.dumps({'id': 'saved', 'sample_id': 'sample', 'status': 'ok', 'prediction': 'saved'}).encode()
    path.write_bytes(saved)
    metrics = runner.evaluate_samples('memlens', [sample], Service(), Scorer(), tmp_path, 2)
    assert metrics['scored_count'] == 2 and query_calls == ['new']
    assert list(load_records(path)) == ['saved', 'new']
    assert path.read_bytes().startswith(saved + b'\n')
    runner.evaluate_samples('memlens', [sample], Service(), Scorer(), tmp_path, 2)
    assert query_calls == ['new']
