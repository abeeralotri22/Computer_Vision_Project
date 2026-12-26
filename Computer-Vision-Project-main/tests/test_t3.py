import pytest

from ar_wordsearch.reader import rotate_index
from ar_wordsearch.search import find, solve


def matrix(*rows):
    return [[[(ch, 0.95), ("#", 0.5)] for ch in row] for row in rows]


@pytest.mark.parametrize("word", ["ABC", "CBA", "ADG", "GDA", "AEI", "IEA", "CEG", "GEC"])
def test_eight_directions(word):
    assert find(matrix("ABC", "DEF", "GHI"), word).found


def test_tolerant_only_uncertain_cells():
    m = matrix("EDOE")
    assert not solve(m, ["EDGE"])[0].found         
    m[0][2] = [("O", 0.82), ("G", 0.80)]
    result = solve(m, ["EDGE"])[0]
    assert result.found and result.doubtful


@pytest.mark.parametrize("turns", range(4))
def test_rotation_roundtrip(turns):
    assert rotate_index(*rotate_index(1, 2, 5, turns), 5, -turns) == (1, 2)
