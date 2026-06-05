import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
import generate

def _parse(argv):
    sys.argv = ["generate.py", *argv]
    return generate.parse_args()

def test_ref_accepts_up_to_three():
    args = _parse(["-p", "x", "--ref", "a.png", "b.png", "c.png"])
    assert [str(p) for p in args.ref] == ["a.png", "b.png", "c.png"]

def test_ref_rejects_four():
    with pytest.raises(SystemExit):
        _parse(["-p", "x", "--ref", "a.png", "b.png", "c.png", "d.png"])

def test_image_strength_parsed():
    args = _parse(["-p", "x", "--image-strength", "0.7"])
    assert args.image_strength == 0.7
