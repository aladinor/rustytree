//! Opt-in logging of the requests made by rustytree's own copy of Icechunk.
//!
//! rustytree links its own `icechunk` crate, whose `tracing` events (repository
//! file, snapshot and manifest fetches, ...) go nowhere unless a subscriber is
//! installed in this cdylib. The Icechunk Python package installs one in *its*
//! cdylib when `ICECHUNK_LOG` is set, but that subscriber cannot see our copy's
//! events. [`init_from_env`] installs the equivalent here, once, at module
//! import:
//!
//! - `RUSTYTREE_LOG` is read first; when it is unset (or empty), `ICECHUNK_LOG`
//!   is used, so one variable shows the requests of both packages.
//! - The value is a comma-separated list of `target=level` entries and bare
//!   levels (`icechunk=debug`, `trace`, `debug,icechunk=trace,h2=info`), parsed
//!   by `tracing_subscriber::filter::Targets`. Empty entries are skipped, as
//!   `EnvFilter` skips them. `EnvFilter`'s span and field directives are not
//!   supported (its feature would add a package to `Cargo.lock`), and an entry
//!   containing `[`, `]`, `{` or `}` is rejected rather than misread.
//! - Dependency crates whose events can carry a credential are capped (see
//!   [`CREDENTIAL_CAPS`]) unless the value names them, so a bare `trace` never
//!   prints a session token, secret key or bearer token.
//! - Output goes to stderr. With neither variable set nothing is installed,
//!   exactly as before this module existed: Icechunk's events are dropped by
//!   `tracing`'s no-op default dispatcher.
//! - A value that does not parse prints one line to stderr and leaves logging
//!   off. Nothing here can fail the import or panic: the subscriber is
//!   installed with `try_init` (an already-installed global subscriber wins),
//!   and failed writes to stderr are dropped, as in `runtime::timing`.

use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::sync::Once;

use tracing_subscriber::filter::{LevelFilter, Targets};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The variables consulted, in order of precedence.
const VARIABLES: [&str; 2] = ["RUSTYTREE_LOG", "ICECHUNK_LOG"];

/// Dependency targets whose events can print a credential above the given
/// level, with the most verbose level at which, in the versions pinned in
/// `Cargo.lock`, none of their events can.
///
/// - `aws_sigv4` (1.4.3) logs the canonical request unredacted at TRACE
///   (`http_request/sign.rs`), `x-amz-security-token` included. It has no
///   event below TRACE, so it is turned off.
/// - `aws_smithy_runtime` (1.11.3) logs every request and response with
///   `Debug` at TRACE (`client/orchestrator.rs`, `client/orchestrator/http.rs`).
///   Headers such as `authorization` and `x-amz-security-token` are redacted,
///   but in-memory bodies are not (the STS `AssumeRoleWithWebIdentity` body
///   holds the web identity token), `x-amz-sso_bearer_token` is not on the
///   redaction list, and `LOG_SENSITIVE_BODIES=true` prints STS credential
///   responses. Its DEBUG events print no request or response.
///
/// A cap applies only when the user's value would enable the target above
/// it, and is skipped when the value names the target itself; a value naming
/// one of its modules overrides the cap for that module, because `Targets`
/// uses the most specific match.
const CREDENTIAL_CAPS: [(&str, LevelFilter); 2] = [
    ("aws_sigv4", LevelFilter::OFF),
    ("aws_smithy_runtime", LevelFilter::DEBUG),
];

/// Install the stderr subscriber if `RUSTYTREE_LOG` or `ICECHUNK_LOG` is set.
///
/// Called from the `#[pymodule]` initialiser, so the variables are read once
/// per process at `import rustytree._rustytree`, before any entry point
/// (`open_datatree` or an unpickled array handle on a dask worker) can make a
/// request. Later calls do nothing.
pub(crate) fn init_from_env() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let Some((name, value)) = directive_from_env(std::env::var_os) else {
            return;
        };
        match parse_directives(&value) {
            Ok(targets) => install(targets),
            Err(reason) => {
                // A failed write (stderr closed or a broken pipe) is dropped:
                // a diagnostic line must never fail the import.
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "[rustytree] could not parse {name} ({reason}); logging stays off"
                );
            }
        }
    });
}

/// Return the first variable of [`VARIABLES`] whose value has a non-empty
/// entry, with that value; an empty value (or one of only commas and
/// whitespace) counts as unset. `get` is `std::env::var_os` outside tests.
fn directive_from_env(
    get: impl Fn(&'static str) -> Option<OsString>,
) -> Option<(&'static str, OsString)> {
    VARIABLES.into_iter().find_map(|name| {
        get(name)
            .filter(|value| entries(&value.to_string_lossy()).next().is_some())
            .map(|value| (name, value))
    })
}

/// The non-empty, trimmed comma-separated entries of a directive string.
fn entries(text: &str) -> impl Iterator<Item = &str> {
    text.split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
}

/// Parse a directive string into a `Targets` filter.
///
/// # Errors
/// Returns a short reason when the value is not UTF-8, has a span or field
/// directive (an entry containing `[`, `]`, `{` or `}`), or is otherwise not
/// a comma-separated list of `target=level` entries and bare levels.
fn parse_directives(value: &OsStr) -> Result<Targets, String> {
    let text = value.to_str().ok_or("the value is not valid UTF-8")?;
    let kept: Vec<&str> = entries(text).collect();
    if kept
        .iter()
        .any(|entry| entry.contains(['[', ']', '{', '}']))
    {
        return Err("span and field directives are not supported".to_string());
    }
    if kept.is_empty() {
        return Ok(Targets::new());
    }
    kept.join(",")
        .parse::<Targets>()
        .map_err(|err| err.to_string())
}

/// Add a cap from [`CREDENTIAL_CAPS`] for each target that `targets` would
/// enable above its cap and does not name itself.
fn cap_credential_targets(targets: Targets) -> Targets {
    CREDENTIAL_CAPS
        .into_iter()
        .fold(targets, |targets, (target, cap)| {
            let named = targets.iter().any(|(name, _)| name == target);
            if named || !enables_above(&targets, target, cap) {
                targets
            } else {
                targets.with_target(target, cap)
            }
        })
}

/// Whether `targets` enables `target` at any level more verbose than `cap`.
fn enables_above(targets: &Targets, target: &str, cap: LevelFilter) -> bool {
    [
        LevelFilter::ERROR,
        LevelFilter::WARN,
        LevelFilter::INFO,
        LevelFilter::DEBUG,
        LevelFilter::TRACE,
    ]
    .into_iter()
    .filter(|level| *level > cap)
    .filter_map(LevelFilter::into_level)
    .any(|level| targets.would_enable(target, &level))
}

/// Install a global `fmt` subscriber that writes to stderr, filtered by
/// `targets` with the [`CREDENTIAL_CAPS`] applied.
///
/// `log_internal_errors(false)` keeps the formatter from reporting a failed
/// write with `eprintln!`, which would panic on a broken stderr. `try_init`
/// returns an error only when a global subscriber already exists for this
/// cdylib's copy of `tracing`; that subscriber is kept and the error ignored.
fn install(targets: Targets) {
    let layer = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .log_internal_errors(false);
    let _ = tracing_subscriber::registry()
        .with(cap_credential_targets(targets))
        .with(layer)
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
        let pairs: Vec<(String, OsString)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), OsString::from(v)))
            .collect();
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        }
    }

    #[test]
    fn neither_variable_set_installs_nothing() {
        assert_eq!(directive_from_env(env(&[])), None);
    }

    #[test]
    fn rustytree_log_takes_precedence() {
        let got = directive_from_env(env(&[
            ("RUSTYTREE_LOG", "icechunk=debug"),
            ("ICECHUNK_LOG", "trace"),
        ]));
        assert_eq!(
            got,
            Some(("RUSTYTREE_LOG", OsString::from("icechunk=debug")))
        );
    }

    #[test]
    fn icechunk_log_is_the_fallback() {
        let got = directive_from_env(env(&[("ICECHUNK_LOG", "icechunk=info")]));
        assert_eq!(got, Some(("ICECHUNK_LOG", OsString::from("icechunk=info"))));
    }

    #[test]
    fn empty_value_counts_as_unset() {
        assert_eq!(directive_from_env(env(&[("RUSTYTREE_LOG", " ")])), None);
        assert_eq!(directive_from_env(env(&[("RUSTYTREE_LOG", " , ,")])), None);
        let got = directive_from_env(env(&[("RUSTYTREE_LOG", ""), ("ICECHUNK_LOG", "trace")]));
        assert_eq!(got, Some(("ICECHUNK_LOG", OsString::from("trace"))));
    }

    #[test]
    fn icechunk_documented_examples_parse() {
        for value in [
            "icechunk=info",
            "trace",
            "icechunk=trace",
            "debug,icechunk=trace,rustls=info,h2=info,hyper=info",
        ] {
            let parsed = parse_directives(OsStr::new(value));
            assert!(parsed.is_ok(), "{value}: {parsed:?}");
        }
        let targets = parse_directives(OsStr::new("icechunk=debug")).expect("parses");
        assert_eq!(
            targets.default_level(),
            None,
            "only the icechunk target is enabled"
        );
        let debug = LevelFilter::DEBUG.into_level().expect("a level");
        let error = LevelFilter::ERROR.into_level().expect("a level");
        assert!(targets.would_enable("icechunk::session", &debug));
        assert!(!targets.would_enable("hyper", &error));
        let bare = parse_directives(OsStr::new("trace")).expect("parses");
        assert_eq!(bare.default_level(), Some(LevelFilter::TRACE));
    }

    #[test]
    fn invalid_level_is_an_error() {
        let parsed = parse_directives(OsStr::new("icechunk=loud"));
        assert!(parsed.is_err(), "{parsed:?}");
    }

    #[test]
    fn span_and_field_directives_are_rejected() {
        for value in [
            "icechunk[fetch_snapshot]=debug",
            "icechunk[{snapshot_id}]=debug",
            "[{snapshot_id}]=debug",
            "info,icechunk[open]=debug",
        ] {
            let parsed = parse_directives(OsStr::new(value));
            assert_eq!(
                parsed.err().as_deref(),
                Some("span and field directives are not supported"),
                "{value}"
            );
        }
    }

    #[test]
    fn empty_entries_are_skipped() {
        let info = LevelFilter::INFO.into_level().expect("a level");
        let error = LevelFilter::ERROR.into_level().expect("a level");
        for value in [
            "icechunk_storage=info,",
            "icechunk_storage=info,,",
            ",icechunk_storage=info",
        ] {
            let targets = parse_directives(OsStr::new(value)).expect("parses");
            assert!(targets.would_enable("icechunk_storage", &info), "{value}");
            // An empty entry must not become a bare ERROR default.
            assert!(!targets.would_enable("icechunk_arrow", &error), "{value}");
        }
    }

    fn capped(value: &str) -> Targets {
        cap_credential_targets(parse_directives(OsStr::new(value)).expect("parses"))
    }

    #[test]
    fn bare_level_caps_credential_targets() {
        let trace = LevelFilter::TRACE.into_level().expect("a level");
        let debug = LevelFilter::DEBUG.into_level().expect("a level");
        let error = LevelFilter::ERROR.into_level().expect("a level");
        for value in ["trace", "aws=trace", "debug,icechunk=trace"] {
            let targets = capped(value);
            assert!(
                !targets.would_enable("aws_sigv4::http_request::sign", &error),
                "{value}"
            );
            assert!(
                !targets.would_enable("aws_smithy_runtime::client::orchestrator", &trace),
                "{value}"
            );
        }
        let targets = capped("trace");
        assert!(targets.would_enable("icechunk::asset_manager", &trace));
        assert!(targets.would_enable("aws_smithy_runtime::client::orchestrator", &debug));
    }

    #[test]
    fn naming_a_credential_target_lifts_its_cap() {
        let trace = LevelFilter::TRACE.into_level().expect("a level");
        let targets = capped("trace,aws_sigv4=trace");
        assert!(targets.would_enable("aws_sigv4::http_request::sign", &trace));
        // The other cap still applies.
        assert!(!targets.would_enable("aws_smithy_runtime::client::orchestrator", &trace));
        // Naming a module lifts the cap for that module only.
        let targets = capped("trace,aws_sigv4::http_request::sign=trace");
        assert!(targets.would_enable("aws_sigv4::http_request::sign", &trace));
        assert!(!targets.would_enable("aws_sigv4::event_stream", &trace));
    }

    #[test]
    fn caps_never_enable_a_target() {
        // `icechunk=debug` leaves every dependency crate off; a cap must not
        // turn one on.
        let error = LevelFilter::ERROR.into_level().expect("a level");
        let targets = capped("icechunk=debug");
        assert!(!targets.would_enable("aws_sigv4", &error));
        assert!(!targets.would_enable("aws_smithy_runtime", &error));
        assert_eq!(targets.iter().count(), 1, "no directive was added");
    }
}
