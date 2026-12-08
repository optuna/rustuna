from __future__ import annotations

import json
import os
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from unittest import mock

import optuna
import pytest
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

import rustuna
from rustuna.storages.journal import (
    JournalFileLockProtocol,
    JournalFileOpenLock,
    JournalFileSymlinkLock,
)


def test_journal_file_storage_can_be_used_by_native_sampler() -> None:
    with tempfile.TemporaryDirectory() as workdir:
        storage = rustuna.storages.JournalFileStorage(f"{workdir}/test.journal")
        study = rustuna.create_study(storage=storage)
        trial = study.ask()
        ctx = rustuna.samplers.SamplerContext(
            study_id=study._study_id,
            trial_number=trial.number,
            trial_id=trial._trial_id,
            directions=study.directions,
            trial_queue=study.trial_queue,
        )

        value = rustuna.samplers.RandomSampler(seed=1).sample_independent(
            ctx,
            storage,
            "x",
            rustuna.distributions.FloatDistribution(0, 1),
        )

        assert 0 <= value <= 1


def test_reading_trials_after_late_user_attr_write_keeps_trials_readable() -> None:
    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/test.journal"
        storage = rustuna.storages.JournalFileStorage(file_path)
        study = rustuna.create_study(storage=storage, study_name="reproduce-journal")

        trial = study.ask()
        storage.set_trial_user_attrs(
            trial._trial_id,
            {
                "x": "1",
                "y": "2",
            },
        )
        study.tell(trial.number, values=1.0)

        with pytest.raises(rustuna.exceptions.UpdateFinishedTrialError):
            storage.set_trial_user_attrs(
                trial._trial_id,
                {
                    "x": "1",
                    "y": "2",
                },
            )

        trials = study.trials
        assert len(trials) == 1
        assert trials[0].number == trial.number


def test_create_new_trial_from_template_optuna_compatibility() -> None:
    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/rustuna.journal"
        rustuna_storage = rustuna.storages.JournalFileStorage(file_path)
        rustuna_study = rustuna.create_study(
            storage=rustuna_storage, study_name="example"
        )
        rustuna_study.add_trial(
            rustuna.trial.PersistedTrial(
                trial_id=0,
                study_id=0,
                number=0,
                state=rustuna.trial.TrialState.WAITING,
            )
        )

        optuna_storage = JournalStorage(JournalFileBackend(file_path))
        studies = optuna_storage.get_all_studies()
        assert len(studies) == 1
        trials = optuna_storage.get_all_trials(studies[0]._study_id, deepcopy=False)
        assert len(trials) == 1
        assert trials[0].state == optuna.trial.TrialState.WAITING


def test_template_trial_params_are_optuna_compatible() -> None:
    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/rustuna.journal"
        rustuna_storage = rustuna.storages.JournalFileStorage(file_path)
        rustuna_study = rustuna.create_study(
            storage=rustuna_storage, study_name="example"
        )
        rustuna_study.add_trial(
            rustuna.trial.create_trial(
                params={"x": 1.5, "n": 3},
                distributions={
                    "x": rustuna.distributions.FloatDistribution(0.0, 10.0),
                    "n": rustuna.distributions.IntDistribution(0, 10),
                },
                value=1.0,
            )
        )

        optuna_storage = JournalStorage(JournalFileBackend(file_path))
        study_id = optuna_storage.get_all_studies()[0]._study_id
        trials = optuna_storage.get_all_trials(study_id, deepcopy=False)
        assert len(trials) == 1
        assert trials[0].params == {"x": 1.5, "n": 3}
        assert isinstance(trials[0].params["n"], int)


def test_journal_file_storage_can_apply_discard() -> None:
    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/discarded.journal"
        storage = rustuna.storages.JournalFileStorage(file_path)
        study = rustuna.create_study(storage=storage, study_name="example")

        first = study.ask()
        second = study.ask()
        first_persisted = study.tell(first.number, 1.0)
        second_persisted = study.tell(second.number, 2.0)

        storage.discard_trials([first_persisted._trial_id])

        retained_trials = storage.get_trials(study._study_id)
        assert [trial._trial_id for trial in retained_trials] == [
            first_persisted._trial_id,
            second_persisted._trial_id,
        ]

        analysis_storage = rustuna.storages.JournalFileStorage(
            file_path,
            apply_discard=True,
        )
        omitted_trials = analysis_storage.get_trials(study._study_id)
        assert [trial._trial_id for trial in omitted_trials] == [
            second_persisted._trial_id,
        ]
        with pytest.raises(rustuna.exceptions.TrialDiscarded, match="Trial discarded"):
            analysis_storage.get_trial(first_persisted._trial_id)


def test_rustuna_journal_attrs_are_optuna_replayable() -> None:
    with tempfile.TemporaryDirectory() as workdir:
        file_path = os.path.join(workdir, "attrs.journal")
        rustuna_storage = rustuna.storages.JournalFileStorage(file_path)
        rustuna_study = rustuna.create_study(
            storage=rustuna_storage, study_name="journal-attrs"
        )
        rustuna_study.set_user_attr("study_user", "study value")
        rustuna_storage.set_study_system_attrs(
            rustuna_study._study_id, {"study_system": "study value"}
        )

        trial = rustuna_study.ask()
        trial.set_user_attr("trial_user", "trial value")
        rustuna_storage.set_trial_system_attrs(
            trial._trial_id, {"trial_system": "trial value"}
        )
        rustuna_study.tell(trial.number, 1.0)

        with open(file_path) as f:
            logs = [json.loads(line) for line in f]

        # Attributes are written in Optuna's schema.
        study_user_log = next(log for log in logs if log["op_code"] == 2)
        trial_user_log = next(log for log in logs if log["op_code"] == 8)
        assert study_user_log["user_attr"] == {"study_user": "study value"}
        assert "user_attr_str" not in study_user_log
        assert trial_user_log["user_attr"] == {"trial_user": "trial value"}
        assert "user_attr_str" not in trial_user_log

        study_system_log = next(log for log in logs if log["op_code"] == 3)
        trial_system_log = next(log for log in logs if log["op_code"] == 9)
        assert study_system_log["system_attr"] == {"study_system": "study value"}
        assert "system_attr_str" not in study_system_log
        assert trial_system_log["system_attr"] == {"trial_system": "trial value"}
        assert "system_attr_str" not in trial_system_log

        optuna_storage = JournalStorage(JournalFileBackend(file_path))
        optuna_study = optuna.load_study(
            storage=optuna_storage, study_name="journal-attrs"
        )
        assert optuna_study.user_attrs == {"study_user": "study value"}
        assert optuna_storage.get_study_system_attrs(optuna_study._study_id) == {
            "study_system": "study value"
        }
        assert optuna_study.trials[0].user_attrs == {"trial_user": "trial value"}
        assert optuna_study.trials[0].system_attrs == {"trial_system": "trial value"}


def test_optuna_journal_user_attrs_are_readable() -> None:
    with tempfile.TemporaryDirectory() as workdir:
        file_path = os.path.join(workdir, "attrs.journal")
        optuna_study = optuna.create_study(
            storage=JournalStorage(JournalFileBackend(file_path)),
            study_name="optuna-attrs",
        )
        optuna_study.set_user_attr("tags", ["a", "b"])
        optuna_study.set_user_attr("name", "foo")
        optuna_study.add_trial(
            optuna.trial.create_trial(
                value=1.0, user_attrs={"count": 3, "label": "foo"}
            )
        )
        optuna_trial = optuna_study.ask()
        optuna_trial.set_user_attr("stats", {"n_calls": 5})
        optuna_study.tell(optuna_trial, 2.0)

        rustuna_study = rustuna.load_study(
            storage=rustuna.storages.JournalFileStorage(file_path),
            study_name="optuna-attrs",
        )
        trials = rustuna_study.get_trials()
        assert rustuna_study.user_attrs == {"tags": ["a", "b"], "name": "foo"}
        assert trials[0].user_attrs == {"count": 3, "label": "foo"}
        assert trials[1].user_attrs == {"stats": {"n_calls": 5}}


def _create_stale_lock(
    lock_class: type[JournalFileSymlinkLock] | type[JournalFileOpenLock], file_path: str
) -> None:
    if lock_class is JournalFileSymlinkLock:
        os.symlink(file_path, f"{file_path}.lock")
    else:
        open(f"{file_path}.lock", "w").close()


@pytest.mark.parametrize("lock_class", [JournalFileSymlinkLock, JournalFileOpenLock])
def test_journal_file_storage_releases_a_stale_lock(
    lock_class: type[JournalFileSymlinkLock] | type[JournalFileOpenLock],
) -> None:
    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/test.journal"
        with pytest.warns(UserWarning, match="grace_period"):
            lock_obj = lock_class(file_path, grace_period=0.1)
        storage = rustuna.storages.JournalFileStorage(file_path, lock_obj=lock_obj)
        _create_stale_lock(lock_class, file_path)

        rustuna.create_study(study_name="test", storage=storage)

        assert not os.path.lexists(f"{file_path}.lock")


@pytest.mark.parametrize("lock_class", [JournalFileSymlinkLock, JournalFileOpenLock])
def test_journal_file_lock_acquire_and_release(
    lock_class: type[JournalFileSymlinkLock] | type[JournalFileOpenLock],
) -> None:
    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/test.journal"
        lock_obj = lock_class(file_path)

        assert lock_obj.acquire()
        assert os.path.lexists(f"{file_path}.lock")
        lock_obj.release()
        assert not os.path.lexists(f"{file_path}.lock")


@pytest.mark.parametrize("lock_class", [JournalFileSymlinkLock, JournalFileOpenLock])
@pytest.mark.parametrize("grace_period", [0, -1, float("nan"), float("inf")])
def test_journal_file_lock_rejects_invalid_grace_period(
    lock_class: type[JournalFileSymlinkLock] | type[JournalFileOpenLock],
    grace_period: float,
) -> None:
    with pytest.raises(ValueError, match="grace_period"):
        lock_class("test.journal", grace_period=grace_period)


def test_journal_file_storage_accepts_a_user_defined_lock() -> None:
    class CountingLock:
        def __init__(self) -> None:
            self.n_acquired = 0
            self.n_released = 0

        def acquire(self) -> bool:
            self.n_acquired += 1
            return True

        def release(self) -> None:
            self.n_released += 1

    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/test.journal"
        lock_obj = CountingLock()
        storage = rustuna.storages.JournalFileStorage(file_path, lock_obj=lock_obj)

        study = rustuna.create_study(study_name="test", storage=storage)
        study.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=3)

        assert lock_obj.n_acquired > 0
        assert lock_obj.n_acquired == lock_obj.n_released
        assert not os.path.lexists(f"{file_path}.lock")


def test_journal_file_storage_reports_an_error_of_a_user_defined_lock() -> None:
    class BrokenLock:
        def acquire(self) -> bool:
            raise OSError("cannot lock")

        def release(self) -> None:
            pass

    with tempfile.TemporaryDirectory() as workdir:
        storage = rustuna.storages.JournalFileStorage(
            f"{workdir}/test.journal", lock_obj=BrokenLock()
        )
        with pytest.raises(Exception, match="cannot lock"):
            rustuna.create_study(study_name="test", storage=storage)


# The tests below are ported from Optuna's tests/storages_tests/journal_tests/test_journal.py.
# Rustuna does not expose `append_logs` to Python, so each record is a trial creation, which
# appends one log to the journal file.
LOCK_TYPE_WITH_GRACE_PERIOD = [
    ("open_lock", 30),
    ("open_lock", None),
    ("symlink_lock", 30),
    ("symlink_lock", None),
    # Optuna's lock objects satisfy JournalFileLockProtocol, so they can be used as they are.
    ("optuna_open_lock", 30),
    ("optuna_open_lock", None),
    ("optuna_symlink_lock", 30),
    ("optuna_symlink_lock", None),
]


def _create_lock(
    lock_type: str, file_path: str, grace_period: int | None
) -> JournalFileLockProtocol:
    if lock_type == "open_lock":
        return JournalFileOpenLock(file_path, grace_period)
    elif lock_type == "symlink_lock":
        return JournalFileSymlinkLock(file_path, grace_period)
    elif lock_type == "optuna_open_lock":
        return optuna.storages.journal.JournalFileOpenLock(file_path, grace_period)
    elif lock_type == "optuna_symlink_lock":
        return optuna.storages.journal.JournalFileSymlinkLock(file_path, grace_period)
    else:
        raise RuntimeError(f"Unknown lock type: {lock_type}")


def _create_new_trial(
    file_path: str, lock_type: str, grace_period: int | None, study_id: int
) -> int:
    # A storage is created for each record so that only the file lock provides exclusion.
    lock_obj = _create_lock(lock_type, file_path, grace_period)
    storage = rustuna.storages.JournalFileStorage(file_path, lock_obj=lock_obj)
    return storage.create_new_trial(study_id).number


def _assert_trials_are_appended(
    file_path: str, study_id: int, numbers: list[int]
) -> None:
    num_records = len(numbers)
    assert sorted(numbers) == list(range(num_records))
    storage = rustuna.storages.JournalFileStorage(file_path)
    assert storage.get_n_trials(study_id) == num_records
    with open(file_path) as f:
        # One log for the study creation and one for each trial.
        assert len([json.loads(line) for line in f]) == num_records + 1
    assert not os.path.lexists(f"{file_path}.lock")


@pytest.mark.parametrize("lock_type,grace_period", LOCK_TYPE_WITH_GRACE_PERIOD)
def test_concurrent_append_logs_for_multi_processes(
    lock_type: str, grace_period: int | None
) -> None:
    num_executors = 10
    num_records = 200

    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/test.journal"
        lock_obj = _create_lock(lock_type, file_path, grace_period)
        storage = rustuna.storages.JournalFileStorage(file_path, lock_obj=lock_obj)
        study_id = storage.create_new_study(
            "test", [rustuna.study.StudyDirection.MINIMIZE]
        ).id

        with ProcessPoolExecutor(num_executors) as pool:
            numbers = list(
                pool.map(
                    _create_new_trial,
                    [file_path] * num_records,
                    [lock_type] * num_records,
                    [grace_period] * num_records,
                    [study_id] * num_records,
                    timeout=20,
                )
            )

        _assert_trials_are_appended(file_path, study_id, numbers)


@pytest.mark.parametrize("lock_type,grace_period", LOCK_TYPE_WITH_GRACE_PERIOD)
def test_concurrent_append_logs_for_multi_threads(
    lock_type: str, grace_period: int | None
) -> None:
    num_executors = 10
    num_records = 200

    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/test.journal"
        lock_obj = _create_lock(lock_type, file_path, grace_period)
        storage = rustuna.storages.JournalFileStorage(file_path, lock_obj=lock_obj)
        study_id = storage.create_new_study(
            "test", [rustuna.study.StudyDirection.MINIMIZE]
        ).id

        with ThreadPoolExecutor(num_executors) as pool:
            numbers = list(
                pool.map(
                    _create_new_trial,
                    [file_path] * num_records,
                    [lock_type] * num_records,
                    [grace_period] * num_records,
                    [study_id] * num_records,
                    timeout=20,
                )
            )

        _assert_trials_are_appended(file_path, study_id, numbers)


def test_concurrent_append_logs_for_multi_threads_with_a_user_defined_lock() -> None:
    class ThreadLock:
        def __init__(self) -> None:
            self._lock = threading.Lock()

        def acquire(self) -> bool:
            return self._lock.acquire()

        def release(self) -> None:
            self._lock.release()

    num_executors = 10
    num_records = 200

    def create_new_trial(study_id: int) -> int:
        storage = rustuna.storages.JournalFileStorage(file_path, lock_obj=lock_obj)
        return storage.create_new_trial(study_id).number

    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/test.journal"
        lock_obj = ThreadLock()
        storage = rustuna.storages.JournalFileStorage(file_path, lock_obj=lock_obj)
        study_id = storage.create_new_study(
            "test", [rustuna.study.StudyDirection.MINIMIZE]
        ).id

        with ThreadPoolExecutor(num_executors) as pool:
            numbers = list(
                pool.map(create_new_trial, [study_id] * num_records, timeout=20)
            )

        _assert_trials_are_appended(file_path, study_id, numbers)


@pytest.mark.parametrize(
    "lock_class",
    [
        optuna.storages.journal.JournalFileSymlinkLock,
        optuna.storages.journal.JournalFileOpenLock,
    ],
)
def test_journal_file_storage_accepts_optuna_lock(
    lock_class: type[optuna.storages.journal.JournalFileSymlinkLock]
    | type[optuna.storages.journal.JournalFileOpenLock],
) -> None:
    with tempfile.TemporaryDirectory() as workdir:
        file_path = f"{workdir}/test.journal"
        lock_obj = lock_class(file_path)
        storage = rustuna.storages.JournalFileStorage(file_path, lock_obj=lock_obj)

        with mock.patch.object(lock_obj, "acquire", wraps=lock_obj.acquire) as acquire:
            study = rustuna.create_study(study_name="test", storage=storage)
            study.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=3)
        assert acquire.call_count > 0
        assert not os.path.lexists(f"{file_path}.lock")

        # The same lock object can be shared with Optuna's journal storage.
        optuna_storage = JournalStorage(
            JournalFileBackend(file_path, lock_obj=lock_obj)
        )
        optuna_study = optuna.load_study(study_name="test", storage=optuna_storage)
        optuna_study.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=2)

        assert len(study.get_trials()) == 5
        assert not os.path.lexists(f"{file_path}.lock")
