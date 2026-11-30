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
//!   by `tracing_subscriber::filter::Targets`. `EnvFilter`'s span and field
//!   directives are not supported: its feature would add a package to
//!   `Cargo.lock`.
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

use tracing_subscriber::filter::Targets;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The variables consulted, in order of precedence.
const VARIABLES: [&str; 2] = ["RUSTYTREE_LOG", "ICECHUNK_LOG"];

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

/// Return the first variable of [`VARIABLES`] that is set to a non-empty
/// value, with that value. `get` is `std::env::var_os` outside tests.
fn directive_from_env(
    get: impl Fn(&'static str) -> Option<OsString>,
) -> Option<(&'static str, OsString)> {
    VARIABLES.into_iter().find_map(|name| {
        get(name)
            .filter(|value| !value.to_string_lossy().trim().is_empty())
            .map(|value| (name, value))
    })
}

/// Parse a directive string into a `Targets` filter.
///
/// # Errors
/// Returns a short reason when the value is not UTF-8 or is not a
/// comma-separated list of `target=level` entries and bare levels.
fn parse_directives(value: &OsStr) -> Result<Targets, String> {
    let text = value.to_str().ok_or("the value is not valid UTF-8")?;
    text.trim()
        .parse::<Targets>()
        .map_err(|err| err.to_string())
}

/// Install a global `fmt` subscriber that writes to stderr, filtered by
/// `targets`.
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
        .with(targets)
        .with(layer)
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::filter::LevelFilter;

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
}
