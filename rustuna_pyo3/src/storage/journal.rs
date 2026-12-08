use std::sync::{Arc, RwLock};
use std::time::Duration;

use pyo3::exceptions::{PyRuntimeError, PyUserWarning, PyValueError};
use pyo3::prelude::*;

use rustuna_core::attr::AttrFormat;
use rustuna_core::storage::Storage;
use rustuna_core::{Error, ErrorKind};
use rustuna_storage::journal::file::{JournalFileBackend, JournalFileLock, JournalFileOpenLock};
use rustuna_storage::journal::storage::{JournalStorage, JournalStorageOptions};

use crate::distribution::PyDistribution;
use crate::storage::binding::StorageBinding;
use crate::study::{PyDirection, PyPersistedStudy};
use crate::trial::{PyPersistedTrial, PyTrialState};

/// Validates `grace_period` in the same way as Optuna's journal file locks.
fn parse_grace_period(py: Python<'_>, grace_period: Option<f64>) -> PyResult<Option<Duration>> {
    let Some(secs) = grace_period else {
        return Ok(None);
    };
    // `!(secs > 0.0)` also rejects NaN.
    let duration = if secs > 0.0 {
        Duration::try_from_secs_f64(secs).ok()
    } else {
        None
    };
    let Some(duration) = duration else {
        return Err(PyValueError::new_err(
            "The value of `grace_period` should be a positive number.",
        ));
    };
    if secs < 3.0 {
        PyErr::warn(
            py,
            &py.get_type::<PyUserWarning>(),
            c"The value of `grace_period` might be too small.",
            1,
        )?;
    }
    Ok(Some(duration))
}

fn lock_error(err: Error) -> PyErr {
    PyRuntimeError::new_err(format!("{err:?}"))
}

#[cfg(unix)]
type SymlinkLockInner = rustuna_storage::journal::file::JournalFileSymlinkLock;
// The symlink lock is only available on Unix. The class still exists on other platforms so that
// imports work, but it cannot be constructed there.
#[cfg(not(unix))]
type SymlinkLockInner = JournalFileOpenLock;

#[pyclass(name = "JournalFileSymlinkLock", frozen)]
#[pyo3(module = "rustuna")]
pub struct PyJournalFileSymlinkLock {
    inner: SymlinkLockInner,
}

#[pymethods]
impl PyJournalFileSymlinkLock {
    #[new]
    #[pyo3(signature = (filepath, grace_period = Some(30.0)))]
    fn py_new(py: Python<'_>, filepath: &str, grace_period: Option<f64>) -> PyResult<Self> {
        let grace_period = parse_grace_period(py, grace_period)?;
        #[cfg(unix)]
        {
            Ok(PyJournalFileSymlinkLock {
                inner: SymlinkLockInner::with_grace_period(filepath, grace_period),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = (filepath, grace_period);
            Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "JournalFileSymlinkLock is not supported on this platform. \
                 Use JournalFileOpenLock instead.",
            ))
        }
    }

    fn acquire(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.inner.acquire()).map_err(lock_error)?;
        Ok(true)
    }

    fn release(&self) -> PyResult<()> {
        self.inner.release().map_err(lock_error)
    }
}

#[pyclass(name = "JournalFileOpenLock", frozen)]
#[pyo3(module = "rustuna")]
pub struct PyJournalFileOpenLock {
    inner: JournalFileOpenLock,
}

#[pymethods]
impl PyJournalFileOpenLock {
    #[new]
    #[pyo3(signature = (filepath, grace_period = Some(30.0)))]
    fn py_new(py: Python<'_>, filepath: &str, grace_period: Option<f64>) -> PyResult<Self> {
        let grace_period = parse_grace_period(py, grace_period)?;
        Ok(PyJournalFileOpenLock {
            inner: JournalFileOpenLock::with_grace_period(filepath, grace_period),
        })
    }

    fn acquire(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.inner.acquire()).map_err(lock_error)?;
        Ok(true)
    }

    fn release(&self) -> PyResult<()> {
        self.inner.release().map_err(lock_error)
    }
}

/// Adapts a Python object implementing `JournalFileLockProtocol` to [`JournalFileLock`].
struct PyObjectJournalFileLock {
    obj: Py<PyAny>,
}

impl PyObjectJournalFileLock {
    fn call(&self, method: &str) -> rustuna_core::Result<()> {
        Python::attach(|py| {
            self.obj.call_method0(py, method).map(|_| ()).map_err(|e| {
                Error::with_reason(
                    ErrorKind::StorageError,
                    format!("lock_obj.{method}() failed: {e}"),
                )
            })
        })
    }
}

impl JournalFileLock for PyObjectJournalFileLock {
    fn acquire(&self) -> rustuna_core::Result<()> {
        self.call("acquire")
    }

    fn release(&self) -> rustuna_core::Result<()> {
        self.call("release")
    }
}

fn extract_lock(lock_obj: &Bound<'_, PyAny>) -> Box<dyn JournalFileLock> {
    // The built-in locks are used directly so that they never need the Python interpreter.
    if let Ok(lock) = lock_obj.cast::<PyJournalFileSymlinkLock>() {
        return Box::new(lock.get().inner.clone());
    }
    if let Ok(lock) = lock_obj.cast::<PyJournalFileOpenLock>() {
        return Box::new(lock.get().inner.clone());
    }
    Box::new(PyObjectJournalFileLock {
        obj: lock_obj.clone().unbind(),
    })
}

#[derive(Clone)]
#[pyclass(name = "JournalFileStorage", from_py_object)]
#[pyo3(module = "rustuna")]
pub struct PyJournalFileStorage {
    pub(crate) binding: StorageBinding,
}

impl PyJournalFileStorage {
    pub fn storage(&self) -> Arc<RwLock<dyn Storage>> {
        self.binding.storage.clone()
    }
}

#[pymethods]
impl PyJournalFileStorage {
    #[new]
    #[pyo3(signature = (file_path, *, lock_obj = None, apply_discard = false))]
    fn py_new(
        file_path: &str,
        lock_obj: Option<&Bound<'_, PyAny>>,
        apply_discard: bool,
    ) -> PyResult<Self> {
        let lock = lock_obj.map(extract_lock);
        let backend = JournalFileBackend::new(file_path, lock).map_err(|e| {
            PyRuntimeError::new_err(format!("Failed to create journal file: {e:?}"))
        })?;
        let storage = JournalStorage::new_with_options(
            Box::new(backend),
            JournalStorageOptions {
                apply_discard,
                attr_format: AttrFormat::Json,
            },
        )
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to create journal storage: {e:?}")))?;
        let binding = StorageBinding::new(Arc::new(RwLock::new(storage)));
        Ok(PyJournalFileStorage { binding })
    }

    fn create_new_study(
        &self,
        py: Python<'_>,
        study_name: String,
        directions: Vec<PyDirection>,
    ) -> PyResult<PyPersistedStudy> {
        self.binding.create_new_study(py, study_name, directions)
    }

    fn delete_study(&self, py: Python<'_>, study_id: u32) -> PyResult<()> {
        self.binding.delete_study(py, study_id)
    }

    #[pyo3(signature = (study_id, template_trial=None))]
    fn create_new_trial(
        &self,
        py: Python<'_>,
        study_id: u32,
        template_trial: Option<&Bound<'_, PyPersistedTrial>>,
    ) -> PyResult<PyPersistedTrial> {
        self.binding.create_new_trial(py, study_id, template_trial)
    }

    fn set_trial_param(
        &self,
        py: Python<'_>,
        trial_id: u32,
        name: String,
        distribution: PyDistribution,
        value: f64,
    ) -> PyResult<()> {
        self.binding
            .set_trial_param(py, trial_id, name, distribution, value)
    }

    fn set_category_labels(
        &self,
        py: Python<'_>,
        study_id: u32,
        param_name: String,
        choices: Vec<Py<PyAny>>,
    ) -> PyResult<()> {
        self.binding
            .set_category_labels(py, study_id, param_name, choices)
    }

    fn get_category_labels(
        &self,
        py: Python<'_>,
        study_id: u32,
        param_name: String,
        cardinality: usize,
    ) -> PyResult<Py<PyAny>> {
        self.binding
            .get_category_labels(py, study_id, param_name, cardinality)
    }

    #[pyo3(signature = (trial_id, state, values=None))]
    fn set_trial_state_values(
        &self,
        py: Python<'_>,
        trial_id: u32,
        state: PyTrialState,
        values: Option<Vec<f64>>,
    ) -> PyResult<()> {
        self.binding
            .set_trial_state_values(py, trial_id, state, values)
    }

    fn get_studies(&self, py: Python<'_>) -> PyResult<Vec<PyPersistedStudy>> {
        self.binding.get_studies(py)
    }

    fn get_study(&self, py: Python<'_>, study_id: u32) -> PyResult<PyPersistedStudy> {
        self.binding.get_study(py, study_id)
    }

    #[pyo3(signature = (study_id, *, states = None))]
    fn get_trials(
        &self,
        py: Python<'_>,
        study_id: u32,
        states: Option<Vec<PyTrialState>>,
    ) -> PyResult<Vec<PyPersistedTrial>> {
        self.binding.get_trials(py, study_id, states)
    }

    #[pyo3(signature = (study_id, *, states = None))]
    fn get_n_trials(
        &self,
        py: Python<'_>,
        study_id: u32,
        states: Option<Vec<PyTrialState>>,
    ) -> PyResult<u32> {
        self.binding.get_n_trials(py, study_id, states)
    }

    fn get_trial(&self, py: Python<'_>, trial_id: u32) -> PyResult<PyPersistedTrial> {
        self.binding.get_trial(py, trial_id)
    }

    fn get_cached_trial(&self, py: Python<'_>, trial_id: u32) -> PyResult<PyPersistedTrial> {
        self.binding.get_cached_trial(py, trial_id)
    }

    fn get_trial_number_from_id(&self, py: Python<'_>, trial_id: u32) -> PyResult<u32> {
        self.binding.get_trial_number_from_id(py, trial_id)
    }

    fn get_study_user_attr(
        &self,
        py: Python<'_>,
        study_id: u32,
        key: String,
    ) -> PyResult<Py<PyAny>> {
        self.binding.get_study_user_attr(py, study_id, key)
    }

    fn get_study_system_attr(
        &self,
        py: Python<'_>,
        study_id: u32,
        key: String,
    ) -> PyResult<Py<PyAny>> {
        self.binding.get_study_system_attr(py, study_id, key)
    }

    fn get_trial_id_from_study_id_trial_number(
        &self,
        py: Python<'_>,
        study_id: u32,
        trial_number: u32,
    ) -> PyResult<u32> {
        self.binding
            .get_trial_id_from_study_id_trial_number(py, study_id, trial_number)
    }

    fn set_study_system_attrs(
        &self,
        py: Python<'_>,
        study_id: u32,
        attrs: Py<PyAny>,
    ) -> PyResult<()> {
        self.binding.set_study_system_attrs(py, study_id, attrs)
    }

    fn set_study_user_attrs(
        &self,
        py: Python<'_>,
        study_id: u32,
        attrs: Py<PyAny>,
    ) -> PyResult<()> {
        self.binding.set_study_user_attrs(py, study_id, attrs)
    }

    fn set_trial_system_attrs(
        &self,
        py: Python<'_>,
        trial_id: u32,
        attrs: Py<PyAny>,
    ) -> PyResult<()> {
        self.binding.set_trial_system_attrs(py, trial_id, attrs)
    }

    fn set_trial_user_attrs(
        &self,
        py: Python<'_>,
        trial_id: u32,
        attrs: Py<PyAny>,
    ) -> PyResult<()> {
        self.binding.set_trial_user_attrs(py, trial_id, attrs)
    }

    fn set_trial_intermediate_value(
        &self,
        py: Python<'_>,
        trial_id: u32,
        step: u32,
        intermediate_value: f64,
    ) -> PyResult<()> {
        self.binding
            .set_trial_intermediate_value(py, trial_id, step, intermediate_value)
    }

    fn discard_trials(&self, py: Python<'_>, trial_ids: Vec<u32>) -> PyResult<()> {
        self.binding.discard_trials(py, trial_ids)
    }

    fn may_omit_trials(&self, py: Python<'_>) -> PyResult<bool> {
        self.binding.may_omit_trials(py)
    }
}
