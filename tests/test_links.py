"""A path through a link is refused. A folder that another program is making at that moment is not a link."""
import ntpath
import os
from pathlib import Path
import sys

import pytest

import greenware
from greenware.bundle.storage import relative_file
from greenware.errors import GreenwareError
from greenware.links import follows_link
from test_save import finished


def test_a_link_is_found_and_a_plain_path_is_not(tmp_path):
    root = tmp_path.resolve()
    (root / "real").mkdir()
    assert not follows_link(root / "real") and not follows_link(root / "real/later/still")
    try:
        os.symlink(root / "real", root / "alias", target_is_directory=True)
    except OSError:
        pytest.skip("this system does not let the test make a link")
    assert follows_link(root / "alias") and follows_link(root / "alias/later")
    with pytest.raises(GreenwareError, match="follows a filesystem link"):
        relative_file(root, "alias/later")


@pytest.mark.parametrize("spelled, plain, linked", [
    ("\\\\?\\C:\\work\\collection", "C:\\work\\collection", False),
    ("\\\\?\\UNC\\server\\share\\collection", "\\\\server\\share\\collection", False),
    ("\\\\?\\C:\\elsewhere", "C:\\work\\collection", True),
    ("\\\\?\\UNC\\server\\other", "\\\\server\\share\\collection", True),
])
def test_only_the_spelling_is_ignored(monkeypatch, spelled, plain, linked):
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: Path(spelled))
    assert follows_link(Path(plain)) is linked


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows spells the folder in two ways")
@pytest.mark.parametrize("look", [1, 2, 3, 4])
def test_a_first_save_survives_another_program_making_the_folder(workspace, monkeypatch, look):
    args = finished()
    parent = Path("shelf").absolute()
    real, looks = ntpath._getfinalpathname, []

    def watched(path):
        try:
            return real(path)
        finally:
            if "shelf" in str(path):
                looks.append(path)
                if len(looks) == look:
                    parent.mkdir()

    monkeypatch.setattr(ntpath, "_getfinalpathname", watched)
    saved = greenware.save(collection="shelf/collection", **args)
    assert len(looks) >= look and len(list(parent.rglob("review.json"))) == 1
    assert saved.revision
