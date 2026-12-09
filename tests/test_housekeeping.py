"""Housekeeping: package exports and the charge registry's contract."""

from __future__ import annotations

import pytest

import autografs
from autografs import exceptions, rods, validation


class TestPackageExports:
    NEW_EXPORTS = {
        "MissingLibraryError": exceptions,
        "StackingError": exceptions,
        "TopologyExtractionError": exceptions,
        "ValidationError": exceptions,
        "BuildAssessment": validation,
        "Check": validation,
        "SlotAssessment": validation,
        "ValidationReport": validation,
        "RodFragment": rods,
        "RodRepeat": rods,
    }

    @pytest.mark.parametrize("name", sorted(NEW_EXPORTS))
    def test_exported_and_identical_to_submodule(self, name):
        assert name in autografs.__all__
        assert getattr(autografs, name) is getattr(self.NEW_EXPORTS[name], name)

    def test_every_all_entry_resolves(self):
        for name in autografs.__all__:
            assert hasattr(autografs, name), name

    def test_all_has_no_duplicates(self):
        assert len(autografs.__all__) == len(set(autografs.__all__))

    def test_every_exception_class_is_exported(self):
        exported = {
            name
            for name, obj in vars(exceptions).items()
            if isinstance(obj, type) and issubclass(obj, exceptions.AutografsError)
        }
        assert exported <= set(autografs.__all__)


class TestChargeRegistry:
    def test_eqeq_registered_by_default(self):
        from autografs.charges import CHARGE_METHODS, eqeq_charges

        assert CHARGE_METHODS["eqeq"] is eqeq_charges

    def test_registered_methods_are_callable(self):
        from autografs.charges import CHARGE_METHODS

        assert CHARGE_METHODS
        assert all(callable(method) for method in CHARGE_METHODS.values())

    def test_decorator_returns_the_function_unchanged(self):
        from autografs.charges import CHARGE_METHODS, register_charge_method

        def scheme(framework):
            return []

        name = "test-housekeeping-identity"
        try:
            assert register_charge_method(name)(scheme) is scheme
            assert CHARGE_METHODS[name] is scheme
        finally:
            CHARGE_METHODS.pop(name, None)
