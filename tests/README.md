# Tests

The tests check that each step of the pipeline runs without error on a small real
dataset (`data/granite`, 20 x 20 pixels), and that its outputs have the expected
columns, shapes and files. They do **not** check that pairs, phase labels or
orientations are correct: the granite data are not a ground truth.
TO DO: replace with forward-modelled data.

```
pip install -e ".[test]"
pytest tests
```

Each step reads the files written by the previous one, in a temporary copy of the data
(see `conftest.py`), so an error in one step also stops the tests of the next ones.
Grain mapping and strain (fp4, fp5) are not covered.

Tests marked `xfail` run into a known bug, given in their `reason`. They are strict: once the
bug is fixed they are reported as failed, and the mark has to be removed.
