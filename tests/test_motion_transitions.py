import numpy as np
import pytest

from greenware.motion.transitions import join, match


def test_stable_ranking_respects_allowed_and_group_weights():
    library = {"target": [[1], [0], [1], [3]], "reach": [[0,0], [0,0], [0,0], [4,4]]}
    query = {"target": [0], "reach": [4, 4]}
    result = match(library, query, weights={"target": 0}, allowed=[True, False, True, True], count=3)
    assert [m.row for m in result] == [3, 0, 2]
    assert result[0].cost == 0.
    assert result[2].terms["reach"] > 1.
    allowed = [True, True, False, True]
    winner = match(library, query, allowed=allowed)[0]
    library["target"][2] = [1.e9]
    assert match(library, query, allowed=allowed)[0] == winner


def test_query_validation():
    for key in [{"allowed": [False, False]}, {"allowed": [1,0]}, {"count": 0}, {"count": 3},
                {"weights": {"x": -1.}}, {"weights": {"x": 0.}}, {"weights": {"y": 1.}}]:
        with pytest.raises(ValueError):
            match({"x":[[1],[2]]}, {"x":[1]}, **key)
    with pytest.raises(ValueError):
        match({"x":[[1],[np.nan]]}, {"x":[1]})
    with pytest.raises(ValueError):
        match({"x":[[1],[2]]}, {"x":[1,2]})


def test_distinct_groups_keep_best_allowed_row_and_original_costs():
    library = {"reach": [[0], [3], [1], [-1], [1], [-1], [4]]}
    query = {"reach": [0]}
    allowed = [False, True, True, True, True, True, True]
    groups = ["c", "a", "a", "a", "b", "c", "d"]
    all_rows = match(library, query, allowed=allowed, count=6)
    assert [m.row for m in all_rows] == [2, 3, 4, 5, 1, 6]
    kept = match(library, query, allowed=allowed, groups=groups, count=3)
    assert kept == [all_rows[i] for i in [0, 2, 3]]
    ids = np.array([2, 0, 0, 0, 1, 2, 3], dtype=np.uint64)
    assert match(library, query, allowed=allowed, groups=ids, count=3) == kept
    assert match(library, query, allowed=allowed, groups=groups) == all_rows[:1]


def test_distinct_groups_do_not_coerce_source_ids():
    library, query = {"x": [[1], [1], [1]]}, {"x": [0]}
    assert match(library, query, count=3, groups=[1, "1", -1]) == match(library, query, count=3)
    with pytest.raises(ValueError, match="distinct eligible groups"):
        match(library, query, count=2, groups=[1, 1, 2], allowed=[True, True, False])


@pytest.mark.parametrize("groups", [
    4, "ab", [], [1], [1, 2, 3], [[1], [2]], [None, "b"], [True, 0],
    np.array([True, False]), [1., 2.], [np.nan, 2], ["", "b"], ["  ", "b"],
])
def test_distinct_group_validation(groups):
    with pytest.raises(ValueError, match="group"):
        match({"x": [[1], [2]]}, {"x": [1]}, groups=groups)


@pytest.mark.parametrize("method", ["inertial", "dead"])
def test_join_is_compact_and_starts_on_previous_sample(method):
    a = np.array([[-1., .5], [0., .5]])
    b = np.column_stack((np.arange(20.), np.zeros(20)))
    result = join(a, b, frames=8, method=method)
    np.testing.assert_array_equal(result[0], a[-1])
    np.testing.assert_array_equal(result[8:], b[8:])
    assert .45 < result[1, 1] < .5
    assert len(result) == len(b)
    if method == "inertial":
        np.testing.assert_allclose(result[:, 0], b[:, 0])
    else:
        assert .9 < result[1, 0] < 1.


@pytest.mark.parametrize("method", ["inertial", "dead"])
def test_rotation_join_with_opposite_signs(method):
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    a = rotation.from_euler("y", [[-.1], [0.]]).as_quat()
    b = rotation.from_euler("y", np.arange(18)[:, None]*.1+.25).as_quat()
    b[1::2] *= -1
    for dimensions in [1,3]:
        src = a if dimensions == 1 else np.stack([a]*dimensions, axis=1)
        dest = b if dimensions == 1 else np.stack([b]*dimensions, axis=1)
        result = join(src, dest, frames=12, method=method, rotations=True)
        np.testing.assert_allclose(result[0], src[-1])
        np.testing.assert_allclose(np.linalg.norm(result, axis=-1), 1.)
        assert ((result[1:]*result[:-1]).sum(-1) >= 0).all()
        np.testing.assert_allclose(np.abs(result[12:]), np.abs(dest[12:]))
        curve = result if dimensions==1 else result[:, 0]
        assert 0.08 < rotation.from_quat(curve).as_rotvec()[1, 1] < .12


@pytest.mark.parametrize("kwargs", [{"frames":1}, {"frames":3.}, {"frames":6}, {"frames":3,"method":"offset"},
                                     {"frames":2,"half_life":0}, {"frames":2,"rotations":True}])
def test_join_validation(kwargs):
    with pytest.raises(ValueError):
        join(np.ones((2,3)), np.ones((6,3)), **kwargs)
