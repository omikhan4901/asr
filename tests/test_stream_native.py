"""Words and final times of pipeline/stream_native.py. Run: PYTHONPATH=src python tests/test_stream_native.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from stream_native import final_times, words_of  # noqa: E402


def test_words_of():
    words = words_of([" a", "b", " c", " ", "d"], [0.1, 0.2, 0.5, 0.7, 0.8])
    assert [w["text"] for w in words] == ["ab", "c", "d"]
    assert (words[0]["start"], words[0]["end"], words[2]["end"]) == (0.1, 0.2, 0.8)


def test_final_times():
    # "x" becomes "xy" at t=2; "b" is shown at 2, replaced at 3 and back at 4; a word after a change is not final
    snaps = [(1, ["x"]), (2, ["xy", "b"]), (3, ["xy", "q", "c"]), (4, ["xy", "b", "c"]), (5, ["xy", "b", "c"])]
    assert final_times(snaps, ["xy", "b", "c"]) == [2, 4, 4]
    assert final_times([(1, [])], []) == []


test_words_of()
test_final_times()
print("[PASS] stream_native tests")
