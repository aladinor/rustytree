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
//! - A bare level applies only to [`BARE_LEVEL_TARGETS`] (`icechunk`, which by
//!   prefix covers the `icechunk_*` crates, and `rustytree`); it is never a
//!   default for other crates, so `trace` means `icechunk=trace,rustytree=trace`.
//!   Any other crate (the AWS SDK, the HTTP stack, ...) is logged only when the
//!   value names it, because those crates can print credentials: a session
//!   token in a signed request, a container authorization token in a WARN
//!   line, or the values of custom S3 headers recorded by Icechunk's
//!   `icechunk_s3::mk_client` span, which their events carry.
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

/// The targets a bare level applies to. `Targets` matches by prefix, so
/// `icechunk` also covers `icechunk_s3`, `icechunk_storage` and the other
/// `icechunk_*` crates.
const BARE_LEVEL_TARGETS: [&str; 2] = ["icechunk", "rustytree"];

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
            Ok(parsed) => install(restrict_bare_level(&parsed)),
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

/// Build the filter that is installed from the parsed value.
///
/// Every `target=level` entry is kept as written. The bare level, if any,
/// becomes `target=level` for each of [`BARE_LEVEL_TARGETS`] that the value
/// does not name itself, and no default level remains, so no other crate is
/// enabled unless named. A more specific entry (`icechunk::session=info`)
/// still wins over an expanded one (`icechunk=trace`), because `Targets`
/// uses the most specific match.
fn restrict_bare_level(parsed: &Targets) -> Targets {
    let named: Vec<(&str, LevelFilter)> = parsed.iter().collect();
    let expanded: Vec<(&str, LevelFilter)> = parsed
        .default_level()
        .map(|level| {
            BARE_LEVEL_TARGETS
                .into_iter()
                .filter(|target| !named.iter().any(|(name, _)| name == target))
                .map(|target| (target, level))
                .collect()
        })
        .unwrap_or_default();
    Targets::new().with_targets(named.into_iter().chain(expanded))
}

/// Install a global `fmt` subscriber that writes to stderr, filtered by
/// `targets` (built by [`restrict_bare_level`]).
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

    fn built(value: &str) -> Targets {
        restrict_bare_level(&parse_directives(OsStr::new(value)).expect("parses"))
    }

    fn enables(targets: &Targets, target: &str, filter: LevelFilter) -> bool {
        let level = filter.into_level().expect("a level");
        targets.would_enable(target, &level)
    }

    #[test]
    fn bare_level_expands_to_the_allowlist_only() {
        let targets = built("trace");
        assert_eq!(targets.default_level(), None, "no default level remains");
        for target in ["icechunk::asset_manager", "icechunk_s3", "rustytree"] {
            assert!(enables(&targets, target, LevelFilter::TRACE), "{target}");
        }
        for target in [
            "aws_config::ecs",
            "aws_sigv4::http_request::sign",
            "aws_smithy_runtime",
            "hyper_util",
        ] {
            assert!(!enables(&targets, target, LevelFilter::ERROR), "{target}");
        }
    }

    #[test]
    fn a_named_crate_is_kept() {
        let targets = built("aws_config=debug");
        assert!(enables(&targets, "aws_config::ecs", LevelFilter::DEBUG));
        assert!(!enables(&targets, "aws_config::ecs", LevelFilter::TRACE));
        assert!(!enables(&targets, "icechunk", LevelFilter::ERROR));
    }

    #[test]
    fn a_bare_level_plus_a_named_crate() {
        let targets = built("debug,aws_sigv4=trace");
        assert!(enables(&targets, "icechunk::session", LevelFilter::DEBUG));
        assert!(!enables(&targets, "icechunk::session", LevelFilter::TRACE));
        assert!(enables(
            &targets,
            "aws_sigv4::http_request::sign",
            LevelFilter::TRACE
        ));
        assert!(!enables(&targets, "aws_config", LevelFilter::ERROR));
    }

    #[test]
    fn icechunk_documented_example_behaves() {
        let targets = built("debug,icechunk=trace,rustls=info,h2=info,hyper=info");
        // The named `icechunk=trace` wins over the expanded `icechunk=debug`.
        assert!(enables(
            &targets,
            "icechunk::asset_manager",
            LevelFilter::TRACE
        ));
        assert!(enables(&targets, "rustytree", LevelFilter::DEBUG));
        assert!(!enables(&targets, "rustytree", LevelFilter::TRACE));
        assert!(enables(&targets, "h2::proto", LevelFilter::INFO));
        assert!(!enables(&targets, "h2::proto", LevelFilter::DEBUG));
        assert!(!enables(&targets, "aws_config", LevelFilter::ERROR));
    }

    #[test]
    fn off_enables_nothing() {
        let targets = built("off");
        for target in ["icechunk", "rustytree", "aws_config"] {
            assert!(!enables(&targets, target, LevelFilter::ERROR), "{target}");
        }
    }

    #[test]
    fn a_more_specific_entry_wins_over_the_expanded_one() {
        let targets = built("trace,icechunk::asset_manager=info");
        assert!(enables(
            &targets,
            "icechunk::asset_manager",
            LevelFilter::INFO
        ));
        assert!(!enables(
            &targets,
            "icechunk::asset_manager",
            LevelFilter::DEBUG
        ));
        assert!(enables(&targets, "icechunk::session", LevelFilter::TRACE));
    }

    #[test]
    fn named_targets_only_without_a_bare_level() {
        let targets = built("icechunk=debug");
        assert_eq!(targets.iter().count(), 1, "nothing was added");
        assert!(!enables(&targets, "rustytree", LevelFilter::ERROR));
    }
}
