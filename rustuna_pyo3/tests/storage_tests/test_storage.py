from __future__ import annotations

import tempfile
from typing import TYPE_CHECKING

import pytest
from optuna.storages import InMemoryStorage, JournalStorage, RDBStorage
from optuna.storages.journal import JournalFileBackend
from pytest import FixtureRequest

import rustuna
from rustuna.converter._storage import ToRustunaStorage

if TYPE_CHECKING:
    from collections.abc import Generator

    from rustuna.storages import StorageProtocol


@pytest.fixture(
    params=[
        "inmemory",
        "sqlite3",
        "journal-file",
        "optuna-inmemory",
        "optuna-rdb-sqlite3",
        "optuna-journal-file",
    ]
)
def storage(request: FixtureRequest) -> Generator[StorageProtocol, None, None]:
    if request.param == "inmemory":
        yield rustuna.storages.InMemoryStorage()
        return
    if request.param == "optuna-inmemory":
        yield ToRustunaStorage(InMemoryStorage())
        return
    if request.param == "optuna-rdb-sqlite3":
        yield ToRustunaStorage(RDBStorage("sqlite://"))
        return

    with tempfile.TemporaryDirectory() as workdir:
        if request.param == "sqlite3":
            file_path = f"{workdir}/test.db"
            yield rustuna.storages.SQLite3Storage(file_path, create_database=True)
        elif request.param == "optuna-journal-file":
            file_path = f"{workdir}/test.journal"
            yield ToRustunaStorage(JournalStorage(JournalFileBackend(file_path)))
        else:
            file_path = f"{workdir}/test.journal"
            yield rustuna.storages.JournalFileStorage(file_path)


def test_get_study_attr_methods(storage: StorageProtocol) -> None:
    study = storage.create_new_study(
        "example study", [rustuna.study.StudyDirection.MINIMIZE]
    )
    storage.set_study_user_attrs(
        study.id,
        {
            "study_user_attr": "study_user_attr",
        },
    )
    storage.set_study_system_attrs(
        study.id,
        {
            "study_system_attr": "study_system_attr",
        },
    )
    assert storage.get_study_user_attr(study.id, "study_user_attr") == "study_user_attr"
    assert (
        storage.get_study_system_attr(study.id, "study_system_attr")
        == "study_system_attr"
    )
    storage.set_study_user_attrs(
        study.id,
        {
            "study_user_attr": "updated",
        },
    )
    assert storage.get_study_user_attr(study.id, "study_user_attr") == "updated"


def test_study_get_user_attr_method(storage: StorageProtocol) -> None:
    study = rustuna.create_study(storage=storage)
    study.set_user_attr("key", 1)
    assert study.get_user_attr("key") == 1
    assert study.get_user_attr("not_found") is None
    assert study.get_user_attr("not_found", default=1) == 1


def test_persisted_trial_user_attrs_get(storage: StorageProtocol) -> None:
    study = rustuna.create_study(storage=storage)
    trial = study.ask()
    trial.set_user_attr("key", 1)
    study.tell(trial.number, 0.0)
    persisted = study.get_trials()[0]
    assert persisted.user_attrs.get("key") == 1
    assert persisted.user_attrs.get("not_found") is None
    assert persisted.user_attrs.get("not_found", 1) == 1


def test_get_trials_with_states_filter(storage: StorageProtocol) -> None:
    study = rustuna.create_study(storage=storage)

    completed = study.ask()
    running = study.ask()
    failed = study.ask()

    study.tell(completed.number, 1.0)
    study.tell(failed.number, state=rustuna.trial.TrialState.FAIL)

    completed_trials = storage.get_trials(
        study._study_id, states=[rustuna.trial.TrialState.COMPLETE]
    )
    assert len(completed_trials) == 1
    assert completed_trials[0].number == completed.number

    running_trials = storage.get_trials(
        study._study_id, states=[rustuna.trial.TrialState.RUNNING]
    )
    assert len(running_trials) == 1
    assert running_trials[0].number == running.number

    finished_trials = storage.get_trials(
        study._study_id,
        states=[rustuna.trial.TrialState.COMPLETE, rustuna.trial.TrialState.FAIL],
    )
    assert {trial.number for trial in finished_trials} == {
        completed.number,
        failed.number,
    }


def test_get_n_trials_with_states_filter(storage: StorageProtocol) -> None:
    study = rustuna.create_study(storage=storage)

    completed = study.ask()
    running = study.ask()
    failed = study.ask()

    study.tell(completed.number, 1.0)
    study.tell(failed.number, state=rustuna.trial.TrialState.FAIL)

    assert storage.get_n_trials(study._study_id) == 3
    assert (
        storage.get_n_trials(
            study._study_id,
            states=[rustuna.trial.TrialState.COMPLETE],
        )
        == 1
    )
    assert (
        storage.get_n_trials(
            study._study_id,
            states=[rustuna.trial.TrialState.RUNNING],
        )
        == 1
    )
    assert (
        storage.get_n_trials(
            study._study_id,
            states=[rustuna.trial.TrialState.COMPLETE, rustuna.trial.TrialState.FAIL],
        )
        == 2
    )
    assert storage.get_n_trials(study._study_id, states=[]) == 0


@pytest.mark.parametrize("storage_name", ["inmemory", "sqlite3", "journal-file"])
@pytest.mark.parametrize("apply_discard", [False, True])
def test_may_omit_trials_follows_apply_discard(
    storage_name: str, apply_discard: bool
) -> None:
    with tempfile.TemporaryDirectory() as workdir:
        storage: StorageProtocol
        if storage_name == "inmemory":
            storage = rustuna.storages.InMemoryStorage(apply_discard=apply_discard)
        elif storage_name == "sqlite3":
            storage = rustuna.storages.SQLite3Storage(
                f"{workdir}/test.db", apply_discard=apply_discard
            )
        else:
            storage = rustuna.storages.JournalFileStorage(
                f"{workdir}/test.journal", apply_discard=apply_discard
            )

        assert storage.may_omit_trials() is apply_discard

        study = storage.create_new_study(
            "example study", [rustuna.study.StudyDirection.MINIMIZE]
        )
        trial_id = storage.create_new_trial(study.id)._trial_id
        storage.discard_trials([trial_id])
        assert storage.may_omit_trials() is apply_discard


def _create_discardable_storage(storage_name: str, workdir: str) -> StorageProtocol:
    if storage_name == "inmemory":
        return rustuna.storages.InMemoryStorage(apply_discard=True)
    if storage_name == "sqlite3":
        return rustuna.storages.SQLite3Storage(f"{workdir}/test.db", apply_discard=True)
    return rustuna.storages.JournalFileStorage(
        f"{workdir}/test.journal", apply_discard=True
    )


def _run_trials(study: rustuna.Study, n_trials: int) -> None:
    for i in range(n_trials):
        trial = study.ask()
        trial.suggest_float("x", 0, 1)
        trial.suggest_categorical("c", ["a", "b"])
        trial.set_user_attr("foo", {"index": i})
        study.tell(trial.number, float(i))


@pytest.mark.parametrize("storage_name", ["inmemory", "sqlite3", "journal-file"])
@pytest.mark.parametrize("via_study", [False, True])
def test_trials_stay_readable_after_discard(storage_name: str, via_study: bool) -> None:
    with tempfile.TemporaryDirectory() as workdir:
        storage = _create_discardable_storage(storage_name, workdir)
        study = rustuna.create_study(storage=storage)
        _run_trials(study, 3)

        if via_study:
            trials = study.get_trials()
        else:
            trials = storage.get_trials(study._study_id)
        user_attrs_view = trials[0].user_attrs
        storage.discard_trials([t._trial_id for t in trials[:2]])

        # The storage no longer serves the discarded trials...
        assert [t.number for t in study.get_trials()] == [2]
        with pytest.raises(rustuna.exceptions.TrialDiscarded):
            storage.get_trial(trials[0]._trial_id)

        # ...but the trials fetched before the discard keep their contents.
        assert user_attrs_view["foo"] == {"index": 0}
        for i, trial in enumerate(trials):
            assert trial.number == i
            assert trial.state == rustuna.trial.TrialState.COMPLETE
            assert trial.value == float(i)
            assert trial.user_attrs["foo"] == {"index": i}
            assert dict(trial.system_attrs) == {}
            assert set(trial.params) == {"x", "c"}
            assert trial.params["c"] in ("a", "b")
            assert set(trial.distributions) == {"x", "c"}
            assert trial.datetime_complete is not None
            assert "number=" in repr(trial)


@pytest.mark.parametrize("storage_name", ["sqlite3", "journal-file"])
def test_trials_stay_readable_after_discard_by_another_storage(
    storage_name: str,
) -> None:
    with tempfile.TemporaryDirectory() as workdir:
        storage = _create_discardable_storage(storage_name, workdir)
        study = rustuna.create_study(storage=storage, study_name="shared")
        _run_trials(study, 3)
        trials = study.get_trials()

        # Stands in for another worker discarding old trials.
        other = _create_discardable_storage(storage_name, workdir)
        other_study = rustuna.load_study(storage=other, study_name="shared")
        other.discard_trials([t._trial_id for t in other_study.get_trials()[:2]])

        # Reading again picks up the discard made through the other storage.
        assert [t.number for t in study.get_trials()] == [2]
        for i, trial in enumerate(trials):
            assert trial.user_attrs["foo"] == {"index": i}
            assert set(trial.params) == {"x", "c"}


@pytest.mark.parametrize("storage_name", ["inmemory", "sqlite3", "journal-file"])
def test_fetched_trial_is_a_snapshot(storage_name: str) -> None:
    with tempfile.TemporaryDirectory() as workdir:
        storage = _create_discardable_storage(storage_name, workdir)
        study = rustuna.create_study(storage=storage)
        trial = study.ask()
        trial.set_user_attr("before", 1)

        (snapshot,) = study.get_trials()
        trial.suggest_float("x", 0, 1)
        trial.set_user_attr("after", 2)
        study.tell(trial.number, 1.0)

        # Like Optuna's FrozenTrial, a fetched trial does not follow later updates.
        assert snapshot.state == rustuna.trial.TrialState.RUNNING
        assert dict(snapshot.user_attrs) == {"before": 1}
        assert snapshot.params == {}

        (latest,) = study.get_trials()
        assert latest.state == rustuna.trial.TrialState.COMPLETE
        assert dict(latest.user_attrs) == {"before": 1, "after": 2}
        assert set(latest.params) == {"x"}
