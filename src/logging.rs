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
//! - The value is parsed strictly by [`parse_directives`]: comma-separated
//!   entries, each empty (skipped), a level word, or `target=level` with a
//!   Rust path as the target. Anything else makes the whole value invalid.
//! - A target applies to an event target only on a path boundary (itself or
//!   its `::` sub-paths), except `icechunk`, which covers the Icechunk family
//!   (`icechunk` and every `icechunk_*` crate). `rustytree` is an alias for
//!   the library's real target, `_rustytree`. Among the entries matching an
//!   event, the longest target decides its level.
//! - A bare level applies only to the Icechunk family and `_rustytree`; any
//!   other crate (the AWS SDK, the HTTP stack, ...) is logged only when the
//!   value names it, because those crates can print credentials: the values
//!   of custom S3 headers recorded by Icechunk's `icechunk_s3::mk_client`
//!   span, which their events carry, and, with older AWS SDK versions
//!   (`aws-sigv4` 1.4, `aws-config` 1.8.16), a session token in a signed
//!   request or a container authorization token in a WARN line (the
//!   `aws-sigv4` 1.6 and `aws-config` 1.13 that the pinned icechunk links
//!   print only the length of those two).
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

use tracing_subscriber::filter::{LevelFilter, filter_fn};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The variables consulted, in order of precedence.
const VARIABLES: [&str; 2] = ["RUSTYTREE_LOG", "ICECHUNK_LOG"];

/// The target that stands for the Icechunk family.
const ICECHUNK: &str = "icechunk";

/// rustytree's own target: the library is built as `_rustytree`.
const RUSTYTREE: &str = "_rustytree";

/// The name users write for [`RUSTYTREE`].
const RUSTYTREE_ALIAS: &str = "rustytree";

/// The level words, matched case-insensitively.
const LEVELS: [(&str, LevelFilter); 6] = [
    ("off", LevelFilter::OFF),
    ("error", LevelFilter::ERROR),
    ("warn", LevelFilter::WARN),
    ("info", LevelFilter::INFO),
    ("debug", LevelFilter::DEBUG),
    ("trace", LevelFilter::TRACE),
];

/// One `target=level` rule of the installed filter.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Rule {
    target: String,
    level: LevelFilter,
}

impl Rule {
    /// Whether this rule applies to an event or span with `target`.
    ///
    /// `icechunk` applies to the Icechunk family: targets whose first path
    /// segment is `icechunk` or starts with `icechunk_`. Every other rule
    /// applies to its own target and its `::` sub-paths only, so `aws` does
    /// not apply to `aws_sigv4`.
    fn matches(&self, target: &str) -> bool {
        if self.target == ICECHUNK {
            let first = target.split("::").next().unwrap_or(target);
            return first == ICECHUNK || first.starts_with("icechunk_");
        }
        target
            .strip_prefix(self.target.as_str())
            .is_some_and(|rest| rest.is_empty() || rest.starts_with("::"))
    }
}

/// The filter built from a parsed value: a set of rules with distinct
/// targets.
#[derive(Debug, Default, PartialEq, Eq)]
struct PathFilter {
    rules: Vec<Rule>,
}

impl PathFilter {
    /// The level for `target`: that of the matching rule with the longest
    /// target, or `OFF` when no rule matches. The rules that match one target
    /// are path prefixes of it (or the Icechunk family rule, the shortest), so
    /// the longest is the most specific.
    fn level_for(&self, target: &str) -> LevelFilter {
        self.rules
            .iter()
            .filter(|rule| rule.matches(target))
            .max_by_key(|rule| rule.target.len())
            .map_or(LevelFilter::OFF, |rule| rule.level)
    }

    /// Whether an event or span at `level` with `target` is printed.
    fn enabled(&self, target: &str, level: LevelFilter) -> bool {
        level <= self.level_for(target)
    }

    /// The most verbose level any rule enables.
    fn max_level(&self) -> LevelFilter {
        self.rules
            .iter()
            .map(|rule| rule.level)
            .max()
            .unwrap_or(LevelFilter::OFF)
    }
}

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
            Ok(filter) => install(filter),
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

/// Parse a directive string into a [`PathFilter`].
///
/// The grammar, after splitting on commas and trimming each entry:
///
/// - an empty entry is skipped;
/// - a level word (`off`, `error`, `warn`, `info`, `debug`, `trace`, any
///   case) is the bare level, at most one per value; it becomes a rule for
///   [`ICECHUNK`] and [`RUSTYTREE`] unless the value names that target;
/// - `target=level` names a target, at most once per value; `target` is one
///   or more identifiers (`[A-Za-z_][A-Za-z0-9_]*`) joined by `::`, with
///   `rustytree` as the first segment read as `_rustytree`.
///
/// # Errors
/// Returns a short reason for anything else: a value that is not UTF-8, a
/// span or field directive (`[`, `]`, `{` or `}`), an empty target, a target
/// that is not a path (inner whitespace included), a word that is not a
/// level (a misspelled level, a bare target, a number), more than one `=` in
/// an entry, two bare levels, or a target named twice.
fn parse_directives(value: &OsStr) -> Result<PathFilter, String> {
    let text = value.to_str().ok_or("the value is not valid UTF-8")?;
    let mut bare: Option<LevelFilter> = None;
    let mut rules: Vec<Rule> = Vec::new();
    for entry in entries(text) {
        if entry.contains(['[', ']', '{', '}']) {
            return Err("span and field directives are not supported".to_string());
        }
        let Some((target, level)) = entry.split_once('=') else {
            if bare.replace(parse_level(entry)?).is_some() {
                return Err("more than one bare level".to_string());
            }
            continue;
        };
        if target.is_empty() {
            return Err("an entry has an empty target".to_string());
        }
        if !is_path(target) {
            return Err(format!("`{}` is not a target path", echo(target)));
        }
        let level = parse_level(level)?;
        let target = resolve_alias(target);
        if rules.iter().any(|rule| rule.target == target) {
            return Err(format!("`{}` is named more than once", echo(&target)));
        }
        rules.push(Rule { target, level });
    }
    if let Some(level) = bare {
        for target in [ICECHUNK, RUSTYTREE] {
            if !rules.iter().any(|rule| rule.target == target) {
                rules.push(Rule {
                    target: target.to_string(),
                    level,
                });
            }
        }
    }
    Ok(PathFilter { rules })
}

/// Parse a level word, ignoring case.
///
/// # Errors
/// Returns a short reason when `word` is not one of the level words.
fn parse_level(word: &str) -> Result<LevelFilter, String> {
    LEVELS
        .into_iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(word))
        .map(|(_, level)| level)
        .ok_or_else(|| {
            format!(
                "`{}` is not a level (off, error, warn, info, debug or trace)",
                echo(word)
            )
        })
}

/// The longest echo of the user's value in an error line, in characters.
const MAX_ECHO: usize = 64;

/// Quote part of the user's value for the one-line error.
///
/// Control characters, newlines and quotes are escaped (`escape_debug`) and
/// the result is cut to [`MAX_ECHO`] characters, so the error stays one
/// short line whatever the value holds.
fn echo(text: &str) -> String {
    let mut escaped: String = text.escape_debug().collect();
    if let Some((cut, _)) = escaped.char_indices().nth(MAX_ECHO) {
        escaped.truncate(cut);
        escaped.push_str("...");
    }
    escaped
}

/// Whether `target` is one or more identifiers joined by `::`.
fn is_path(target: &str) -> bool {
    target.split("::").all(|segment| {
        let mut chars = segment.chars();
        chars
            .next()
            .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

/// Read `rustytree` as the first path segment as [`RUSTYTREE`].
fn resolve_alias(target: &str) -> String {
    match target.strip_prefix(RUSTYTREE_ALIAS) {
        Some(rest) if rest.is_empty() || rest.starts_with("::") => format!("{RUSTYTREE}{rest}"),
        _ => target.to_string(),
    }
}

/// Install a global `fmt` subscriber that writes to stderr, filtered by
/// `filter`.
///
/// The filter is a `filter_fn` layer: it decides from each callsite's static
/// target and level, so `tracing` caches the answer per callsite.
/// `log_internal_errors(false)` keeps the formatter from reporting a failed
/// write with `eprintln!`, which would panic on a broken stderr. `try_init`
/// returns an error only when a global subscriber already exists for this
/// cdylib's copy of `tracing`; that subscriber is kept and the error ignored.
fn install(filter: PathFilter) {
    let max_level = filter.max_level();
    let filter = filter_fn(move |metadata| {
        filter.enabled(
            metadata.target(),
            LevelFilter::from_level(*metadata.level()),
        )
    })
    .with_max_level_hint(max_level);
    let layer = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .log_internal_errors(false);
    let _ = tracing_subscriber::registry()
        .with(filter)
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

    fn parse(value: &str) -> Result<PathFilter, String> {
        parse_directives(OsStr::new(value))
    }

    fn built(value: &str) -> PathFilter {
        parse(value).expect("parses")
    }

    fn rules(value: &str) -> Vec<(String, LevelFilter)> {
        let mut rules: Vec<_> = built(value)
            .rules
            .into_iter()
            .map(|rule| (rule.target, rule.level))
            .collect();
        rules.sort_by(|a, b| a.0.cmp(&b.0));
        rules
    }

    fn rule(target: &str, level: LevelFilter) -> (String, LevelFilter) {
        (target.to_string(), level)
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
    fn valid_forms_parse() {
        use LevelFilter as L;
        assert_eq!(
            rules("trace"),
            [rule("_rustytree", L::TRACE), rule("icechunk", L::TRACE)]
        );
        assert_eq!(rules(" trace "), rules("trace"));
        assert_eq!(rules("TRACE"), rules("trace"));
        assert_eq!(rules("Debug"), rules("debug"));
        assert_eq!(
            rules("off"),
            [rule("_rustytree", L::OFF), rule("icechunk", L::OFF)]
        );
        assert_eq!(rules("icechunk=debug"), [rule("icechunk", L::DEBUG)]);
        assert_eq!(rules("icechunk=DEBUG"), rules("icechunk=debug"));
        assert_eq!(
            rules("icechunk::asset_manager=info"),
            [rule("icechunk::asset_manager", L::INFO)]
        );
        assert_eq!(rules("aws_sigv4=trace"), [rule("aws_sigv4", L::TRACE)]);
        assert_eq!(rules("a=trace"), [rule("a", L::TRACE)]);
        // Empty entries are skipped.
        assert_eq!(rules("icechunk=debug,"), rules("icechunk=debug"));
        assert_eq!(rules(",,icechunk=debug, ,"), rules("icechunk=debug"));
        assert_eq!(built(","), PathFilter::default());
    }

    #[test]
    fn a_bare_level_fills_in_only_targets_the_value_does_not_name() {
        use LevelFilter as L;
        assert_eq!(
            rules("debug,icechunk=trace,rustls=info,h2=info,hyper=info"),
            [
                rule("_rustytree", L::DEBUG),
                rule("h2", L::INFO),
                rule("hyper", L::INFO),
                rule("icechunk", L::TRACE),
                rule("rustls", L::INFO),
            ]
        );
        assert_eq!(
            rules("trace,rustytree=info"),
            [rule("_rustytree", L::INFO), rule("icechunk", L::TRACE)]
        );
    }

    #[test]
    fn the_rustytree_alias_reads_as_the_real_target() {
        use LevelFilter as L;
        assert_eq!(rules("rustytree=debug"), [rule("_rustytree", L::DEBUG)]);
        assert_eq!(
            rules("rustytree::walk=trace"),
            [rule("_rustytree::walk", L::TRACE)]
        );
        assert_eq!(rules("_rustytree=debug"), rules("rustytree=debug"));
        // Only a whole first segment is an alias.
        assert_eq!(rules("rustytreex=debug"), [rule("rustytreex", L::DEBUG)]);
    }

    #[test]
    fn invalid_forms_are_rejected() {
        for (value, reason) in [
            ("=trace", "an entry has an empty target"),
            ("=", "an entry has an empty target"),
            ("icechunk=debug,=trace", "an entry has an empty target"),
            ("a==b", "`=b` is not a level"),
            ("icechunk=debug=trace", "`debug=trace` is not a level"),
            ("debgu", "`debgu` is not a level"),
            ("verbose", "`verbose` is not a level"),
            ("icechunk", "`icechunk` is not a level"),
            ("icechunk=", "`` is not a level"),
            ("icechunk=loud", "`loud` is not a level"),
            ("1", "`1` is not a level"),
            ("icechunk=5", "`5` is not a level"),
            ("trace,trace", "more than one bare level"),
            ("debug,trace", "more than one bare level"),
            ("icechunk =debug", "`icechunk ` is not a target path"),
            ("icechunk= debug", "` debug` is not a level"),
            ("ice chunk=debug", "`ice chunk` is not a target path"),
            ("1icechunk=debug", "`1icechunk` is not a target path"),
            ("icechunk:::x=debug", "`icechunk:::x` is not a target path"),
            ("icechunk::=debug", "`icechunk::` is not a target path"),
            ("aws-sigv4=trace", "`aws-sigv4` is not a target path"),
            (
                "icechunk=debug,icechunk=trace",
                "`icechunk` is named more than once",
            ),
            (
                "rustytree=debug,_rustytree=info",
                "`_rustytree` is named more than once",
            ),
            (
                "icechunk[fetch_snapshot]=debug",
                "span and field directives are not supported",
            ),
            (
                "icechunk[{snapshot_id}]=debug",
                "span and field directives are not supported",
            ),
            (
                "info,icechunk[open]=debug",
                "span and field directives are not supported",
            ),
        ] {
            let err = parse(value).expect_err(value);
            assert!(err.starts_with(reason), "{value}: {err}");
        }
    }

    #[test]
    fn the_error_echo_is_escaped_and_short() {
        let err = parse("de\nbug").expect_err("a newline is not a level");
        assert!(err.starts_with("`de\\nbug` is not a level"), "{err}");
        let err = parse("icechunk=\u{1b}[31mdebug").expect_err("control bytes");
        assert!(!err.contains('\u{1b}'), "{err}");
        let long = "x".repeat(10_000);
        let err = parse(&long).expect_err("not a level");
        assert!(
            err.contains(&format!("`{}...`", "x".repeat(MAX_ECHO))),
            "{err}"
        );
        assert!(err.len() < 200, "{}", err.len());
        for err in [
            parse("de\nbug"),
            parse(&format!("{long}-=debug")),
            parse("a b=debug"),
        ]
        .map(|r| r.expect_err("invalid"))
        {
            assert!(!err.contains(['\n', '\r']), "{err}");
        }
    }

    #[test]
    fn a_target_matches_only_on_a_path_boundary() {
        use LevelFilter as L;
        let filter = built("aws=trace");
        for target in ["aws_sigv4::http_request::sign", "aws_config::ecs", "awsx"] {
            assert!(!filter.enabled(target, L::ERROR), "{target}");
        }
        assert!(filter.enabled("aws", L::TRACE));
        assert!(filter.enabled("aws::client", L::TRACE));
        let filter = built("aws_smithy_runtime=debug");
        assert!(filter.enabled("aws_smithy_runtime::client::orchestrator", L::DEBUG));
        assert!(!filter.enabled("aws_smithy_runtime::client::orchestrator", L::TRACE));
        assert!(!filter.enabled("aws_smithy_runtime_api::client", L::ERROR));
        let filter = built("aws_sigv4=trace");
        assert!(filter.enabled("aws_sigv4::http_request::sign", L::TRACE));
        assert!(!filter.enabled("aws_smithy_runtime", L::ERROR));
    }

    #[test]
    fn icechunk_covers_its_family_only() {
        use LevelFilter as L;
        for value in ["icechunk=debug", "debug"] {
            let filter = built(value);
            for target in [
                "icechunk",
                "icechunk::asset_manager",
                "icechunk_s3",
                "icechunk_storage::readback",
            ] {
                assert!(filter.enabled(target, L::DEBUG), "{value}: {target}");
                assert!(!filter.enabled(target, L::TRACE), "{value}: {target}");
            }
            for target in ["icechunkx", "aws_config::ecs", "hyper_util"] {
                assert!(!filter.enabled(target, L::ERROR), "{value}: {target}");
            }
        }
    }

    #[test]
    fn the_rustytree_alias_matches_its_events() {
        use LevelFilter as L;
        for value in ["trace", "rustytree=trace", "_rustytree=trace"] {
            let filter = built(value);
            assert!(filter.enabled("_rustytree", L::TRACE), "{value}");
            assert!(filter.enabled("_rustytree::walk", L::TRACE), "{value}");
            assert!(!filter.enabled("rustytree", L::ERROR), "{value}");
        }
        let filter = built("rustytree::walk=debug");
        assert!(filter.enabled("_rustytree::walk", L::DEBUG));
        assert!(!filter.enabled("_rustytree::store", L::ERROR));
    }

    #[test]
    fn the_longest_matching_target_decides() {
        use LevelFilter as L;
        let filter = built("trace,icechunk::asset_manager=info");
        assert!(filter.enabled("icechunk::asset_manager", L::INFO));
        assert!(!filter.enabled("icechunk::asset_manager", L::DEBUG));
        assert!(filter.enabled("icechunk::session", L::TRACE));
        // A crate of the family named on its own wins over the family entry.
        let filter = built("icechunk=debug,icechunk_s3=trace");
        assert!(filter.enabled("icechunk_s3::client", L::TRACE));
        assert!(!filter.enabled("icechunk_storage", L::TRACE));
        let filter = built("aws_sigv4=trace,aws_sigv4::http_request::sign=info");
        assert!(!filter.enabled("aws_sigv4::http_request::sign", L::DEBUG));
        assert!(filter.enabled("aws_sigv4::event_stream", L::TRACE));
    }

    #[test]
    fn off_on_a_sub_path() {
        use LevelFilter as L;
        let filter = built("trace,icechunk_s3=off,icechunk::asset_manager=off");
        assert!(!filter.enabled("icechunk_s3", L::ERROR));
        assert!(!filter.enabled("icechunk_s3::client", L::ERROR));
        assert!(!filter.enabled("icechunk::asset_manager", L::ERROR));
        assert!(filter.enabled("icechunk::session", L::TRACE));
        assert!(filter.enabled("icechunk_storage", L::TRACE));
        let filter = built("off");
        for target in ["icechunk", "_rustytree", "aws_config"] {
            assert!(!filter.enabled(target, L::ERROR), "{target}");
        }
    }

    #[test]
    fn max_level_is_the_most_verbose_rule() {
        assert_eq!(
            built("info,aws_config=debug").max_level(),
            LevelFilter::DEBUG
        );
        assert_eq!(built("off").max_level(), LevelFilter::OFF);
        assert_eq!(built(",").max_level(), LevelFilter::OFF);
    }
}
