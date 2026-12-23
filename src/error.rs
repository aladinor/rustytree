//! Error type for the rustytree Rust core.
//!
//! `RustytreeError` aggregates the failure modes the (in-progress) hierarchy
//! walk and chunk-read code paths can hit, and converts cleanly to a `PyErr`
//! at the FFI boundary so Python sees a meaningful exception type.
//!
//! The `From<RustytreeError> for PyErr` impl maps:
//!   - I/O failures   -> `OSError`
//!   - missing keys, and groups missing from consolidated metadata -> `KeyError`
//!   - bad input, a `group=` that names an array, and a chunk grid refused
//!     before zarrs builds it -> `ValueError`
//!   - icechunk session bytes that do not decode -> `ValueError` naming the
//!     icechunk versions, with icechunk's own error as its `__cause__`
//!   - Zarr v2 metadata found in the store -> `NotImplementedError`
//!   - everything else (catch-all upstream errors) -> `RuntimeError`
//!
//! Concrete `From<UpstreamError>` impls (zarrs, icechunk, `object_store`) land
//! alongside the modules that introduce those dependencies.

use pyo3::exceptions::{
    PyKeyError, PyNotImplementedError, PyOSError, PyRuntimeError, PyValueError,
};
use pyo3::prelude::*;
use thiserror::Error;

/// Result alias used throughout the Rust crate.
pub(crate) type Result<T> = std::result::Result<T, RustytreeError>;

/// Top-level error type for rustytree's Rust core.
#[derive(Debug, Error)]
pub(crate) enum RustytreeError {
    /// Underlying I/O failure (filesystem, socket, etc.).
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// A key (e.g. group path or chunk coordinate) was not found in the store.
    #[error("not found: {0}")]
    NotFound(String),

    /// The group (its absolute path) an open starts at is not in the
    /// consolidated metadata of the store's root group, which the open
    /// trusts (#199): the store may hold it, the map is older. Its own
    /// variant, so that no caller can take it for a group missing from the
    /// store (`store::name_s3_not_found` names the store's key for those).
    #[error(
        "group {0} is not in the consolidated metadata of /; pass consolidated=False to read \
         the store"
    )]
    NotInConsolidated(String),

    /// The node (its absolute path) to open as a group is an array (#191):
    /// what `group=` names, or the store's root. A `ValueError`, as
    /// zarr-python's `ContainsArrayError` is.
    #[error("group '{0}' is an array, not a group")]
    GroupIsArray(String),

    /// Caller-supplied input was rejected (malformed URL, invalid kwargs, etc.).
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// An array whose chunk grid is refused before zarrs builds it (#219):
    /// zarrs would list more chunks than it may, for the array or with the
    /// others of its open (#226), or chunk offsets past `u64::MAX`
    /// ([`crate::walk::GridRefusal`]). `path` is the array's absolute path in
    /// the store.
    #[error("array {path}: {refusal}")]
    ChunkGrid {
        path: String,
        refusal: crate::walk::GridRefusal,
    },

    /// The bytes of an icechunk `Session` do not decode
    /// (`Session::from_bytes`): typically because the Python icechunk that
    /// wrote them and the crate linked here are of different versions and the
    /// format changed between them, or the bytes were damaged in transit.
    ///
    /// Python sees the message of [`unreadable_session`], which says so.
    /// That is wrong for any other `SessionError`, so there is no `#[from]`:
    /// a stray `?` on another session call must not land here.
    #[error("icechunk session: {0}")]
    IcechunkSession(#[source] icechunk::session::SessionError),

    /// The walk opened a group or array whose metadata is Zarr v2
    /// (`.zgroup` / `.zarray`). rustytree supports Zarr v3 only; the
    /// wording matches the Python keyword guard `_check_zarr_v3_only`.
    #[error(
        "rustytree currently supports Zarr v3 only; found Zarr v2 {kind} metadata at \
         {path}. Use `engine='zarr'` for Zarr v2 stores."
    )]
    ZarrV2 {
        /// `"group"` or `"array"`.
        kind: &'static str,
        /// Absolute path of the offending node in the store.
        path: String,
    },

    /// Transitional catch-all for upstream errors that don't yet have a typed
    /// variant. Replace each call site with a typed variant (`Zarrs`,
    /// `Icechunk`, `ObjectStore`, ...) as the corresponding crates are added,
    /// then remove this variant.
    #[error("{0}")]
    Other(String),
}

impl From<RustytreeError> for PyErr {
    fn from(err: RustytreeError) -> Self {
        let msg = err.to_string();
        match err {
            RustytreeError::Io(_) => PyOSError::new_err(msg),
            RustytreeError::NotFound(_) | RustytreeError::NotInConsolidated(_) => {
                PyKeyError::new_err(msg)
            }
            RustytreeError::IcechunkSession(_) => unreadable_session(msg),
            // `InvalidInput` (caller-supplied kwargs),
            // `GroupIsArray` (a `group=` that names an array, #191) and
            // `ChunkGrid` (a refused chunk grid in the store's metadata,
            // #219) all surface as `ValueError` — identical body intentional;
            // grouped to silence clippy::match_same_arms while keeping
            // the variants explicit at the call site.
            RustytreeError::InvalidInput(_)
            | RustytreeError::GroupIsArray(_)
            | RustytreeError::ChunkGrid { .. } => PyValueError::new_err(msg),
            RustytreeError::ZarrV2 { .. } => PyNotImplementedError::new_err(msg),
            RustytreeError::Other(_) => PyRuntimeError::new_err(msg),
        }
    }
}

/// The `ValueError` for session bytes that do not decode (#259), with
/// `original`, the message of icechunk's error, as its `__cause__`.
///
/// Built here, not in Python, because unpickling an array handle (on a Dask
/// worker, say) calls the extension directly, with no rustytree Python code
/// around it to explain the error.
fn unreadable_session(original: String) -> PyErr {
    Python::attach(|py| {
        let message = unreadable_session_message(installed_icechunk(py).as_deref(), &original);
        let err = PyValueError::new_err(message);
        err.set_cause(py, Some(PyValueError::new_err(original)));
        err
    })
}

/// The version of the Python icechunk installed in this environment, from its
/// package metadata, so icechunk is not imported. `None` when there is none:
/// it is optional, on a worker too. Any other failure to read it is `None` as
/// well, since it must not replace the error being explained.
fn installed_icechunk(py: Python<'_>) -> Option<String> {
    py.import("importlib.metadata")
        .and_then(|metadata| metadata.call_method1("version", ("icechunk",)))
        .and_then(|version| version.extract())
        .ok()
}

/// The text of [`unreadable_session`]. It ends with the first line of
/// `original` (the rest is icechunk's span trace), because an exception that
/// Dask sends from a worker can lose its `__cause__`.
fn unreadable_session_message(installed: Option<&str>, original: &str) -> String {
    let installed = installed.unwrap_or("not found");
    let original = original.lines().next().unwrap_or_default();
    format!(
        "rustytree could not read this icechunk session. The likely cause is an icechunk \
         version mismatch: rustytree was built with the icechunk crate {crate_version}, and the \
         Python icechunk installed here is {installed}. The session must come from a Python \
         icechunk that writes the session format of that crate: install the same minor version \
         where the session is created (for a pickled array, where it was pickled) and create it \
         again. If the versions already match, the bytes are damaged or are not an icechunk \
         session. Original error: {original}",
        crate_version = crate::ICECHUNK_VERSION,
    )
}

// Cross-FFI behaviour (the `From<RustytreeError> for PyErr` impl mapping each
// variant to the right Python exception type) is verified by pytest in
// `tests/`. Standalone Rust unit tests would need libpython linked at runtime,
// which conflicts with the cdylib's `extension-module` feature.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_io_error() {
        let err = RustytreeError::Io(std::io::Error::other("boom"));
        assert_eq!(err.to_string(), "I/O error: boom");
    }

    #[test]
    fn display_not_found() {
        let err = RustytreeError::NotFound("/data/missing".into());
        assert_eq!(err.to_string(), "not found: /data/missing");
    }

    #[test]
    fn display_group_is_array() {
        let err = RustytreeError::GroupIsArray("/a/v".into());
        assert_eq!(err.to_string(), "group '/a/v' is an array, not a group");
    }

    #[test]
    fn display_invalid_input() {
        let err = RustytreeError::InvalidInput("bad url".into());
        assert_eq!(err.to_string(), "invalid input: bad url");
    }

    #[test]
    fn display_zarr_v2() {
        let err = RustytreeError::ZarrV2 {
            kind: "group",
            path: "/sub".into(),
        };
        assert_eq!(
            err.to_string(),
            "rustytree currently supports Zarr v3 only; found Zarr v2 group metadata at /sub. \
             Use `engine='zarr'` for Zarr v2 stores."
        );
    }

    #[test]
    fn display_other() {
        let err = RustytreeError::Other("upstream failure".into());
        assert_eq!(err.to_string(), "upstream failure");
    }

    #[test]
    fn display_icechunk_session_wraps_underlying() {
        let err = RustytreeError::IcechunkSession(
            icechunk::session::Session::from_bytes(b"garbage")
                .expect_err("from_bytes(\"garbage\") should fail"),
        );
        let msg = err.to_string();
        assert!(
            msg.starts_with("icechunk session: "),
            "expected typed prefix, got: {msg}"
        );
    }

    #[test]
    fn unreadable_session_message_names_both_versions_and_the_first_line() {
        let msg = unreadable_session_message(Some("2.1.2"), "bad marker\n\ncontext:\n  spans\n");
        assert!(
            msg.contains(&format!("icechunk crate {},", crate::ICECHUNK_VERSION)),
            "{msg}"
        );
        assert!(msg.contains("installed here is 2.1.2."), "{msg}");
        assert!(msg.ends_with("Original error: bad marker"), "{msg}");
    }

    #[test]
    fn unreadable_session_message_without_python_icechunk() {
        let msg = unreadable_session_message(None, "");
        assert!(msg.contains("installed here is not found."), "{msg}");
    }
}
