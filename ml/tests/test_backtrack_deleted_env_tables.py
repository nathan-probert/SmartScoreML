"""Guards for the deleted dev backtrack tables (deleted_env_tables.py).

The guard is NAME-based: it raises on a resolved table name regardless of
whether that table still exists in Supabase (the empty shells were DROPped by
the owner Oct 2026), so none of these tests need a live connection.
"""

import sys

import pytest

sys.path.insert(0, "ml")

from deleted_env_tables import DELETED_BACKTRACK_TABLES, guard_backtrack_table


def test_dev_tables_named_in_error():
    for table in DELETED_BACKTRACK_TABLES:
        with pytest.raises(RuntimeError, match=table.replace("-", "\\-")):
            guard_backtrack_table(table)


def test_error_points_to_prod():
    for table in DELETED_BACKTRACK_TABLES:
        with pytest.raises(RuntimeError, match="ENV=prod"):
            guard_backtrack_table(table)


def test_deleted_registry_only_lists_verified_tables():
    assert DELETED_BACKTRACK_TABLES == {
        "Player-Snapshots-backtrack-dev",
        "Team-Stats-backtrack-dev",
        "Goalie-Snapshots-backtrack-dev",
    }


def test_prod_tables_pass_through():
    for prod in (
        "Player-Snapshots-backtrack-prod",
        "Team-Stats-backtrack-prod",
        "Goalie-Snapshots-backtrack-prod",
    ):
        assert guard_backtrack_table(prod) == prod


def test_guard_is_name_based_not_existence_based():
    """The guard must keep failing even after the shell disappears.

    The empty shells were DROPped by the owner Oct 2026 (PostgREST cannot
    DDL), so a PostgREST 404 is one possible failure mode - but the guard's
    promise is that the NAME itself is fatal before any request is made,
    whether or not the table still exists. Assert the raise is unconditional
    and carries the explicit prod pointer, with no Supabase client involved.
    """
    for table in sorted(DELETED_BACKTRACK_TABLES):
        with pytest.raises(RuntimeError) as excinfo:
            guard_backtrack_table(table)
        assert "ENV=prod" in str(excinfo.value)
