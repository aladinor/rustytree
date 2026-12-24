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
    /// Holds the text of icechunk's error, not the error, which can quote a
    /// credential: only [`RustytreeError::undecodable_session`] builds it, and
    /// it redacts the text. Python sees the message of [`unreadable_session`].
    #[error("icechunk session: {0}")]
    IcechunkSession(String),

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

impl RustytreeError {
    /// The error for session bytes that `Session::from_bytes` refused with
    /// `err`. Keeps the text of `err` with the value it quotes redacted
    /// ([`redact_rejected_value`]), and without its span trace, so no
    /// unredacted copy outlives this call: not in `Display`, `Debug` or the
    /// Python exception and its `__cause__`.
    pub(crate) fn undecodable_session(err: &icechunk::session::SessionError) -> Self {
        Self::IcechunkSession(redact_rejected_value(&err.kind.to_string()))
    }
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
        let message = unreadable_session_message(&versions_here(py), &original);
        let err = PyValueError::new_err(message);
        err.set_cause(py, Some(PyValueError::new_err(original)));
        err
    })
}

/// The versions that decide which session bytes can be read here, for an
/// error message. Python icechunk is `not found` where it is not installed.
pub(crate) fn versions_here(py: Python<'_>) -> String {
    format!(
        "rustytree {}, its icechunk crate {}, Python icechunk {}",
        env!("CARGO_PKG_VERSION"),
        crate::ICECHUNK_VERSION,
        installed_icechunk(py).as_deref().unwrap_or("not found"),
    )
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

/// The text of [`unreadable_session`]: one text for an open and for a pickled
/// array reopened elsewhere, so each sentence has to be true of both. On a
/// reopen the Python icechunk here did not write the bytes, and the rustytree
/// that pickled the array could read them. It ends with `original`, because
/// an exception that Dask sends from a worker can lose its `__cause__`.
fn unreadable_session_message(versions: &str, original: &str) -> String {
    format!(
        "rustytree could not read this icechunk session. The likely cause is a version mismatch. \
         Versions here: {versions}. To open a session, create it with a Python icechunk of the \
         same minor version as the crate. To use a pickled array (on a Dask worker, say), have \
         the same rustytree version where it is pickled and where it is reopened. If the two \
         icechunk versions here match, the session was written by another icechunk version \
         elsewhere, or the bytes are damaged or are not an icechunk session. Original error: \
         {original}"
    )
}

/// The values a decode error may quote from session bytes: the serde tags
/// of the credentials and of the storage of an icechunk session, and no other
/// string ([`redact_rejected_value`]). A tag names a type, so none of these
/// can tell a reader a secret, and a secret is shown only if it is, to the
/// letter, one of these names from icechunk's public source.
///
/// Exact names only, never a pattern: a rule on the shape of a value lets a
/// password of that shape through (#262). Extend it by hand when the icechunk
/// crate is bumped (`docs/contributing.md`): a test fails for a tag that a
/// type it probes expects and that is not here, or that is here and that no
/// type expects any more. Sorted, for the reader.
const KNOWN_TAGS: &[&str] = &[
    // Typetag names: the `Storage` impls (tag `type`), and icechunk-python's
    // credentials fetcher, which `src/py_credentials.rs` registers and
    // `_is_python_credentials_fetcher_error` (backend.py) looks for.
    "LatencyStorage",
    "MeteringStorage",
    "ObjectStorage",
    "PythonCredentialsFetcher",
    "RedirectStorage",
    "S3Storage",
    // `AzureStaticCredentials` and `AzureRefreshableCredential`,
    // `GcsStaticCredentials`, `S3Credentials` (as `GcsCredentials` and
    // `AzureCredentials`), `Credentials`, and the `ObjectStoreBackend` impls
    // (tag `object_store_provider_type`), of icechunk 2.5.0, but for the two
    // names marked.
    "access_key",
    "anonymous",
    "application_credentials",
    "azure",
    "azure_object_store_provider",
    "bearer_token",
    "from_env",
    "gcs",
    "gcs_object_store_provider",
    "gcs_requester_pays", // `Credentials` of icechunk 2.6.0 (#258)
    "http_access",
    "http_object_store_provider",
    "in_memory_object_store_provider",
    "local_file_system_access",
    "local_file_system_object_store_provider",
    "refreshable",
    "s3",
    "s3_object_store_provider",
    "s3_requester_pays", // `Credentials` of icechunk 2.6.0 (#258)
    "s_a_s_token",
    "service_account",
    "service_account_key",
    "static",
];

/// How the messages that serde itself builds lead to the value they quote
/// from the input, and the quote around it: the default methods of
/// `serde::de::Error` (`unknown_variant`, `unknown_field`, `invalid_type`,
/// `invalid_value`) with the `Display` of `serde::de::Unexpected`
/// (`serde_core` 1.0, `src/de/mod.rs`). rmp-serde (`decode::Error::Syntax`) and
/// typetag (`de.rs`, `unknown_variant`) pass them on as they are, and
/// erased-serde, under typetag, builds them again with the same methods. After the
/// value these messages always go on with `, expected ...` or
/// `, there are no ...`, text of the code.
const SERDE_VALUE_LEADS: &[(&str, &str)] = &[
    ("unknown variant ", "`"),
    ("unknown field ", "`"),
    ("invalid type: boolean ", "`"),
    ("invalid type: integer ", "`"),
    ("invalid type: floating point ", "`"),
    ("invalid type: character ", "`"),
    ("invalid type: string ", "\""),
    ("invalid value: boolean ", "`"),
    ("invalid value: integer ", "`"),
    ("invalid value: floating point ", "`"),
    ("invalid value: character ", "`"),
    ("invalid value: string ", "\""),
];

/// `text`, a decode error, without what it quotes from the session bytes.
///
/// Session bytes hold credentials by position, so when the layout differs
/// between versions a quoted value can be a secret (#259). Whatever follows
/// the first quote is taken for the value and replaced by `<redacted>`, to
/// the end of the text: an error of another crate can end with the value
/// (url: `relative URL without a base: "X"`; typetag: `non-unique tag of T:
/// "X"`), and the value can hold any text, serde's own words too (#262).
///
/// Only a message that serde itself builds ([`SERDE_VALUE_LEADS`]) keeps
/// what follows the value, which is text of the code (``unknown variant `X`,
/// expected one of `a`, `b` ``). The value can hold quotes, commas and that
/// very text, so quotes are not paired: it runs from the first quote to the
/// last one before the final `, expected` or `, there are no`. And only
/// there is the value shown, when all of it is one of [`KNOWN_TAGS`].
fn redact_rejected_value(text: &str) -> String {
    let Some(open) = text.find(['`', '"']) else {
        return text.to_owned();
    };
    let (before, quoted) = text.split_at(open);
    let (quote, rest) = quoted.split_at(1);
    let to_the_end = || format!("{before}{quote}<redacted>{quote}");

    let built_by_serde = SERDE_VALUE_LEADS
        .iter()
        .any(|(lead, its_quote)| before.ends_with(lead) && quote == *its_quote);
    let value_end = [", expected ", ", there are no "]
        .into_iter()
        .filter_map(|marker| rest.rfind(marker))
        .max();
    let (Some(value_end), true) = (value_end, built_by_serde) else {
        return to_the_end();
    };
    let (head, tail) = rest.split_at(value_end);
    // serde closes the quote right before the marker, but for a 128-bit
    // integer (``integer `1` as i128``).
    let Some((value, after)) = head.rsplit_once(quote) else {
        return to_the_end();
    };
    if !matches!(after, "" | " as i128" | " as u128") {
        return to_the_end();
    }
    if KNOWN_TAGS.contains(&value) {
        return text.to_owned();
    }
    format!("{before}{quote}<redacted>{quote}{after}{tail}")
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
        let err = RustytreeError::undecodable_session(
            &icechunk::session::Session::from_bytes(b"garbage")
                .expect_err("from_bytes(\"garbage\") should fail"),
        );
        let msg = err.to_string();
        assert!(
            msg.starts_with("icechunk session: "),
            "expected typed prefix, got: {msg}"
        );
    }

    #[test]
    fn unreadable_session_message_holds_the_versions_and_ends_with_the_original() {
        let msg = unreadable_session_message("a 1, b 2", "bad marker");
        assert!(msg.contains("Versions here: a 1, b 2."), "{msg}");
        assert!(msg.ends_with("Original error: bad marker"), "{msg}");
    }

    #[test]
    fn redact_keeps_known_tags_and_text_without_a_value() {
        for text in [
            "unknown variant `PythonCredentialsFetcher`, there are no variants",
            "invalid type: string \"S3Storage\", expected a sequence",
            "invalid type: unit value, expected a string",
            "wrong msgpack marker FixArray(2)",
        ] {
            assert_eq!(redact_rejected_value(text), text);
        }
        for tag in KNOWN_TAGS {
            let text = format!("unknown variant `{tag}`, expected `a` or `b`");
            assert_eq!(redact_rejected_value(&text), text);
        }
    }

    #[test]
    fn redact_drops_every_value_that_is_not_a_known_tag() {
        let long = "a".repeat(33);
        for value in [
            "AKIAFAKEACCESSKEY000",
            "ABCDEFGHIJKLMNOPQRST",
            "Secret1",
            "secret/key",
            "Secret/key",
            "",
            &long,
            // Secrets with the shape of a tag (#262).
            "minioadmin",
            "a3f1c29e8b7d4e6f9012ab34cd56ef78",
            "Hunter",
            "correcthorsebatterystaple",
            "tid_abc",
            "a",
            // A known tag is known to the letter.
            "Static",
            "static ",
            " static",
            "static\n",
            "static_",
            "stati",
            "s3_requester_pays2",
            "pythoncredentialsfetcher",
            "PythonCredentialsFetcherX",
            // Values that hold what surrounds a value.
            "ab`cd/EF",
            "ok`, expected `SECRET",
            "ok`, there are no SECRET",
            "static`, expected `SECRET",
            "SECRET`, expected `static",
            "static` or `SECRET",
            "a\"b",
            "line\nSECRET",
        ] {
            assert_eq!(
                redact_rejected_value(&format!("unknown variant `{value}`, expected `a` or `b`")),
                "unknown variant `<redacted>`, expected `a` or `b`",
                "{value:?}"
            );
            assert_eq!(
                redact_rejected_value(&format!("unknown field `{value}`, there are no fields")),
                "unknown field `<redacted>`, there are no fields",
                "{value:?}"
            );
            assert_eq!(
                redact_rejected_value(&format!("invalid value: string {value:?}, expected x")),
                "invalid value: string \"<redacted>\", expected x",
                "{value:?}"
            );
        }
    }

    #[test]
    fn known_tags_are_fixed_identifiers() {
        for tag in KNOWN_TAGS {
            assert!(
                !tag.is_empty()
                    && tag.len() <= 40
                    && tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
                "{tag:?} is not a plain identifier"
            );
        }
    }

    /// The tags that `T`, read from msgpack `bytes` holding a tag it does not
    /// know, says it expects.
    fn expected_tags<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Vec<String> {
        let text = match rmp_serde::from_slice::<T>(bytes) {
            Ok(_) => panic!("the tag should be unknown"),
            Err(err) => err.to_string(),
        };
        let (rejected, expected) = text
            .split_once(", expected ")
            .unwrap_or_else(|| panic!("no expected tags in: {text}"));
        assert_eq!(rejected, "unknown variant `no_such_tag`");
        expected
            .split('`')
            .skip(1)
            .step_by(2)
            .map(str::to_owned)
            .collect()
    }

    /// A positional enum (rmp-serde writes the tag first), with `no_such_tag`.
    fn expected_variants<T: serde::de::DeserializeOwned>() -> Vec<String> {
        expected_tags::<T>(&rmp_serde::to_vec(&("no_such_tag", 0)).expect("msgpack"))
    }

    /// A typetag trait object, a map whose `tag` key holds `no_such_tag`.
    fn expected_impls<T: serde::de::DeserializeOwned>(tag: &str) -> Vec<String> {
        let map = std::collections::BTreeMap::from([(tag, "no_such_tag")]);
        expected_tags::<T>(&rmp_serde::to_vec(&map).expect("msgpack"))
    }

    /// Fails when a bump of the icechunk crate brings a tag that
    /// [`KNOWN_TAGS`] lacks, or drops one it holds: the list is the tags of
    /// the linked crate and the newer ones named below, and no others. It
    /// sees the types probed here only: probe a new tagged type of the
    /// credentials or the storage here too.
    #[test]
    fn known_tags_are_those_the_linked_icechunk_expects_and_the_newer_ones() {
        use icechunk::config::{
            AzureCredentials, AzureStaticCredentials, Credentials, GcsCredentials,
            GcsStaticCredentials, S3Credentials,
        };
        use icechunk::storage::{
            AzureCredentialsFetcher, AzureRefreshableCredential, GcsCredentialsFetcher,
            ObjectStoreBackend, S3CredentialsFetcher, Storage,
        };

        let mut expected = [
            expected_variants::<Credentials>(),
            expected_variants::<S3Credentials>(),
            expected_variants::<GcsCredentials>(),
            expected_variants::<AzureCredentials>(),
            expected_variants::<GcsStaticCredentials>(),
            expected_variants::<AzureStaticCredentials>(),
            expected_variants::<AzureRefreshableCredential>(),
            expected_impls::<Box<dyn Storage>>("type"),
            expected_impls::<Box<dyn ObjectStoreBackend>>("object_store_provider_type"),
            expected_impls::<Box<dyn S3CredentialsFetcher>>("s3_credentials_fetcher_type"),
            expected_impls::<Box<dyn GcsCredentialsFetcher>>("gcs_credentials_fetcher_type"),
            expected_impls::<Box<dyn AzureCredentialsFetcher>>("az_credentials_fetcher_type"),
        ]
        .concat();
        // Of icechunk 2.6.0. Once the crate linked here knows them, this
        // fails: take them out of here, and the note off the list.
        let newer = ["s3_requester_pays", "gcs_requester_pays"];
        for tag in newer {
            assert!(!expected.iter().any(|known| known == tag), "{tag}");
        }
        expected.extend(newer.map(str::to_owned));
        // Equal to the list as it is written: in order, and no name twice.
        expected.sort();
        expected.dedup();
        assert_eq!(expected, KNOWN_TAGS);
    }

    /// Messages that serde does not build: nothing after the first quote is
    /// text of the code for sure, so nothing after it is kept.
    #[test]
    fn redact_to_the_end_of_a_message_that_serde_did_not_build() {
        for value in [
            "SECRET1",
            "static",
            "SECRET1, expected SECRET2",
            "SECRET1, there are no SECRET2",
            "static, expected SECRET2",
            "static\", expected SECRET2",
            "static`, expected `SECRET2",
            "unknown variant `static`, expected SECRET2",
        ] {
            // The url crate, for the `url` of a `RedirectStorage`.
            assert_eq!(
                redact_rejected_value(&format!("relative URL without a base: {value:?}")),
                "relative URL without a base: \"<redacted>\"",
                "{value:?}"
            );
            // typetag, for a tag that two types share.
            assert_eq!(
                redact_rejected_value(&format!("non-unique tag of dyn Storage: {value:?}")),
                "non-unique tag of dyn Storage: \"<redacted>\"",
                "{value:?}"
            );
            assert_eq!(
                redact_rejected_value(&format!("bad `{value}`, expected `a` or `b`")),
                "bad `<redacted>`",
                "{value:?}"
            );
            // serde's lead with the quote of another lead.
            assert_eq!(
                redact_rejected_value(&format!("unknown variant \"{value}\", expected x")),
                "unknown variant \"<redacted>\"",
                "{value:?}"
            );
        }
        // serde's lead with nothing of serde's after the value.
        assert_eq!(
            redact_rejected_value("unknown variant `static`"),
            "unknown variant `<redacted>`"
        );
        assert_eq!(redact_rejected_value("bad `SECRET1"), "bad `<redacted>`");
        // serde's lead, but not right before the quote.
        assert_eq!(
            redact_rejected_value("unknown variant of dyn T: `static`, expected SECRET2"),
            "unknown variant of dyn T: `<redacted>`"
        );
        // Text of the code is not kept either, where it is not serde's.
        assert_eq!(
            redact_rejected_value("missing field `snapshot_id`"),
            "missing field `<redacted>`"
        );
        assert_eq!(
            redact_rejected_value(r#"path must be cannonic, cannot include "." or "..""#),
            "path must be cannonic, cannot include \"<redacted>\""
        );
        assert_eq!(
            redact_rejected_value("invalid length 0, expected one of `a`, `b`"),
            "invalid length 0, expected one of `<redacted>`"
        );
    }

    #[test]
    fn redact_keeps_what_serde_says_after_a_value_that_is_not_a_tag() {
        for (text, redacted) in [
            (
                "invalid type: boolean `true`, expected a string",
                "invalid type: boolean `<redacted>`, expected a string",
            ),
            (
                "invalid value: integer `99`, expected variant index 0 <= i < 4",
                "invalid value: integer `<redacted>`, expected variant index 0 <= i < 4",
            ),
            (
                "invalid type: integer `1` as i128, expected u8",
                "invalid type: integer `<redacted>` as i128, expected u8",
            ),
            (
                "invalid type: integer `1` as u128, expected u8",
                "invalid type: integer `<redacted>` as u128, expected u8",
            ),
            (
                "invalid type: character ```, expected u8",
                "invalid type: character `<redacted>`, expected u8",
            ),
            (
                "unknown variant `st\u{e1}tic\u{2713}`, expected `a` or `b`",
                "unknown variant `<redacted>`, expected `a` or `b`",
            ),
            (
                "invalid type: floating point `1.5`, expected u8",
                "invalid type: floating point `<redacted>`, expected u8",
            ),
            (
                "invalid type: character `x`, expected u8",
                "invalid type: character `<redacted>`, expected u8",
            ),
            // Anything else between the value and serde's text: to the end.
            (
                "unknown variant `static` SECRET, expected `a`",
                "unknown variant `<redacted>`",
            ),
        ] {
            assert_eq!(redact_rejected_value(text), redacted);
        }
    }
}
