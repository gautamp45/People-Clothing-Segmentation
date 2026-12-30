from segment.data import read_split


def test_split_sizes_and_no_overlap() -> None:
    train, val, test = (set(read_split(name)) for name in ("train", "val", "test"))
    assert (len(train), len(val), len(test)) == (800, 100, 100)
    assert not (train & val or train & test or val & test)
    assert len(train | val | test) == 1000
