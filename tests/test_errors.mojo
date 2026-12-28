"""Tests `DecError`: its text, and the errors that convert to it."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from molina.errors import LinalgError

from mojodec import DecError


def _from_molina() raises DecError:
    raise LinalgError(.singular, "molina's words")


def _from_file() raises DecError:
    with open("no/such/file", "r") as f:
        _ = f.read()


def test_text() raises:
    """An error prints its message, without the kind."""
    assert_equal(String(DecError(.shape, t"{2} by {3}")), "2 by 3")


def test_from_molina() raises:
    """An error of molina's keeps its kind and message."""
    assert_true(DecError(LinalgError(.shape, "m")).kind == .shape)
    assert_true(DecError(LinalgError(.index, "m")).kind == .index)
    assert_true(DecError(LinalgError(.value, "m")).kind == .value)
    assert_true(DecError(LinalgError(.structure, "m")).kind == .value)
    assert_true(DecError(LinalgError(.singular, "m")).kind == .singular)
    assert_true(DecError(LinalgError(.not_definite, "m")).kind == .not_definite)
    assert_true(
        DecError(LinalgError(.not_symmetric, "m")).kind == .not_symmetric
    )
    assert_true(
        DecError(LinalgError(.not_converged, "m")).kind == .not_converged
    )
    assert_true(DecError(LinalgError(.external, "m")).kind == .external)
    assert_true(DecError(LinalgError(.internal, "m")).kind == .internal)
    with assert_raises(
        check=lambda (e: DecError): e.kind == .singular
        and e.message == "molina's words"
    ):
        _from_molina()


def test_from_file() raises:
    """A file that cannot be opened is of kind `file`."""
    with assert_raises(check=lambda (e: DecError): e.kind == .file):
        _from_file()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
