//! Conservative glob prefix predicate for the discovery walk.
//!
//! Compiled from the user's `group=` glob pattern. Used by
//! `walk_recursive` to prune subtrees that *cannot* match the
//! pattern — saving `node_location::child_nodes` (a listing and the
//! metadata reads of its children) per pruned group on vanilla Zarr v3,
//! and `Array::new_with_metadata` + Phase C eager-fetch per skipped
//! descendant on icechunk.
//!
//! The Python `_filter_by_glob` post-filter
//! (`pathlib.PurePosixPath.match`) is the source of truth for which
//! paths land in the result. This Rust predicate is purely an
//! optimisation: a false positive (we walk a path Python would
//! reject) is wasted work; a false negative (we skip a path Python
//! would accept) loses data. Bias toward false positives; when
//! unsure, walk it.
//!
//! Supported wildcard: `*` (zero or more non-slash chars). Patterns
//! using `?` or `[` fall back to "no prune" — the Python filter
//! still applies them correctly.
//!
//! After the walk, [`GlobPredicate::selects`] decides which of the
//! walked groups the Python filter will keep (the matches and their
//! ancestors), so the eager phase reads nothing in a group the result
//! drops. It follows `PurePosixPath.match`: `.` segments are dropped, a
//! pattern anchored at exactly `//` (a separate POSIX anchor) matches no
//! group path, and `*`, `?` and `[...]` match as in `fnmatch`. It is
//! checked against Python 3.14; Python 3.12 matches some relative
//! patterns differently (`**`, and a first segment that is a class able
//! to match the anchor `/`). A disagreement with Python changes only
//! which coordinates are read during the walk instead of by xarray at
//! open, never the result. Group names that are non-ASCII or contain
//! `*`, `?`, `[`, `]` or `^` are walked like any other on icechunk and
//! on local directory stores (issue #123). On an `s3://` plain store
//! they are, from reading `object_store`'s key encoding, likely still
//! omitted or reported missing; that is untested.

use std::collections::BTreeSet;

/// Conservative prefix predicate.
#[derive(Clone)]
pub(crate) struct GlobPredicate {
    /// Per-segment patterns when the pattern is absolute and uses
    /// only `*` wildcards. `None` means "can't safely prune anything"
    /// (relative pattern, or contains `?` / `[`).
    segments: Option<Vec<String>>,
    /// Every segment of the pattern but empty and `.` ones, for the exact
    /// match in [`Self::selects`].
    parts: Vec<String>,
    /// Whether the pattern is absolute (starts with `/`).
    anchored: bool,
    /// Whether the pattern starts with exactly two slashes. POSIX keeps
    /// `//` as an anchor of its own, so such a pattern matches no group
    /// path (all start with a single `/`).
    double_slash_anchor: bool,
}

impl GlobPredicate {
    /// Parse a glob pattern into a prefix predicate.
    pub(crate) fn parse(pattern: &str) -> Self {
        // Filter empty segments produced by `//` runs and `.` segments.
        // `PurePosixPath` coalesces `//` into a single separator
        // (`Path("/foo/bar")` matches `Path("/foo//bar")`) and drops `.`
        // (`Path("/a/b")` matches `"/a/./b"`), so we have to too —
        // otherwise the segment becomes a literal that nothing can match,
        // producing a false negative (data loss in the prune).
        let parts: Vec<String> = pattern
            .split('/')
            .filter(|s| !s.is_empty() && *s != ".")
            .map(String::from)
            .collect();
        let anchored = pattern.starts_with('/');
        let double_slash_anchor = pattern.starts_with("//") && !pattern.starts_with("///");
        // Relative patterns match any suffix per `PurePosixPath.match`,
        // so we can't prune anything based on prefix. Bail on `?` / `[`
        // too: the prune implements `*` only, and the Python filter
        // handles them correctly anyway.
        let segments =
            (anchored && !pattern.contains('?') && !pattern.contains('[')).then(|| parts.clone());
        Self {
            segments,
            parts,
            anchored,
            double_slash_anchor,
        }
    }

    /// Whether `path` matches the pattern the way
    /// `PurePosixPath(path).match(pattern)` does: an absolute pattern
    /// matches the whole path, a relative one the path's last segments,
    /// and each pattern segment matches one path segment (`*`, `?` and
    /// `[...]` as in `fnmatch`, case-sensitive). A pattern anchored at
    /// exactly `//` matches nothing.
    ///
    /// As in Python, the path's anchor `/` is one of its parts, so a
    /// relative pattern one segment longer than the path can still match
    /// when its first segment matches the text `/` (`[!b]/a` matches
    /// `/a`: `*` and `?` never match a `/`, but a class can).
    fn matches(&self, path: &str) -> bool {
        if self.double_slash_anchor {
            return false;
        }
        let path_segs: Vec<&str> = std::iter::once("/")
            .chain(path.split('/').filter(|s| !s.is_empty()))
            .collect();
        let fits = if self.anchored {
            path_segs.len() == self.parts.len() + 1
        } else {
            !self.parts.is_empty() && self.parts.len() <= path_segs.len()
        };
        fits && path_segs
            .iter()
            .rev()
            .zip(self.parts.iter().rev())
            .all(|(seg, pat)| {
                let seg: Vec<char> = seg.chars().collect();
                let pat: Vec<char> = pat.chars().collect();
                fnmatch(&pat, &seg)
            })
    }

    /// The paths among `paths` that the Python `_filter_by_glob` keeps:
    /// every path the pattern matches, and every ancestor of one.
    pub(crate) fn selects<'a>(&self, paths: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
        let mut keep = BTreeSet::new();
        for path in paths.into_iter().filter(|p| self.matches(p)) {
            let mut current = path.trim_end_matches('/');
            keep.insert(if current.is_empty() { "/" } else { current }.to_string());
            while let Some((parent, _)) = current.rsplit_once('/') {
                keep.insert(if parent.is_empty() { "/" } else { parent }.to_string());
                current = parent;
            }
        }
        keep
    }

    /// Can the walk discover a match at or below `path`?
    ///
    /// `path` is an absolute path like `/foo/bar`. Returns `true`
    /// unless we can prove no descendant of `path` could match the
    /// pattern. Conservative: when the predicate can't reason about
    /// the pattern (relative or unsupported wildcard), always returns
    /// `true` so the walk proceeds.
    pub(crate) fn could_descendant_match(&self, path: &str) -> bool {
        let Some(segs) = &self.segments else {
            return true;
        };
        let path_segs: Vec<&str> = path
            .trim_start_matches('/')
            .split('/')
            .filter(|s| !s.is_empty())
            .collect();
        // Absolute patterns require exact segment-count equality.
        // A path deeper than the pattern can't have a descendant
        // match (descending only adds more segments).
        if path_segs.len() > segs.len() {
            return false;
        }
        // Each path segment must match the corresponding pattern
        // segment. Mismatch on any prefix segment proves no
        // descendant can match.
        for (path_seg, pat_seg) in path_segs.iter().zip(segs.iter()) {
            if !star_match(pat_seg, path_seg) {
                return false;
            }
        }
        true
    }
}

/// Match one path segment against one pattern segment as
/// `fnmatch.fnmatchcase` does: `*` matches any run of characters, `?` one
/// character, and `[...]` one character of a class (`!` negates, `a-z` is
/// a range); a `[` with no closing `]` is a literal `[`. As in
/// `PurePosixPath.match`, `*` and `?` never match a `/` (only the path
/// anchor holds one), while a class can.
///
/// The standard iterative wildcard match: every other token matches
/// exactly one character, so on a mismatch it is enough to go back to the
/// last `*` and let it take one more character. That is
/// `O(len(pat) * len(name))`, whatever the number of `*`.
fn fnmatch(pat: &[char], name: &[char]) -> bool {
    let (mut p, mut n) = (0, 0);
    // Pattern position after the last `*`, and the name position it was
    // last resumed from.
    let mut star: Option<(usize, usize)> = None;
    while n < name.len() {
        if let Some(&token) = pat.get(p) {
            if token == '*' {
                p += 1;
                star = Some((p, n));
                continue;
            }
            // How many pattern characters a token matching `name[n]` spans.
            let step = match token {
                '?' => (name[n] != '/').then_some(1),
                '[' => match char_class(&pat[p + 1..]) {
                    Some((class, negated, after)) => (class_contains(class, name[n]) != negated)
                        .then_some(pat.len() - after.len() - p),
                    None => (name[n] == '[').then_some(1),
                },
                c => (name[n] == c).then_some(1),
            };
            if let Some(step) = step {
                p += step;
                n += 1;
                continue;
            }
        }
        match star {
            Some((after_star, resumed)) if name[resumed] != '/' => {
                p = after_star;
                n = resumed + 1;
                star = Some((after_star, n));
            }
            _ => return false,
        }
    }
    pat[p..].iter().all(|&c| c == '*')
}

/// Split the class that follows a `[`: its members, whether it is negated,
/// and the pattern after the closing `]`. `None` when no `]` closes it. A
/// `]` right after the `[` (or `[!`) is a member, as in `fnmatch`.
fn char_class(pat: &[char]) -> Option<(&[char], bool, &[char])> {
    let negated = pat.first() == Some(&'!');
    let start = usize::from(negated);
    let first_close = start + usize::from(pat.get(start) == Some(&']'));
    let close = first_close + pat[first_close..].iter().position(|&c| c == ']')?;
    Some((&pat[start..close], negated, &pat[close + 1..]))
}

/// Whether `c` is a member of a class body: single characters and
/// `lo-hi` ranges (a `-` first or last is a literal `-`).
fn class_contains(class: &[char], c: char) -> bool {
    let mut i = 0;
    while i < class.len() {
        if i + 2 < class.len() && class[i + 1] == '-' {
            if (class[i]..=class[i + 2]).contains(&c) {
                return true;
            }
            i += 3;
        } else {
            if class[i] == c {
                return true;
            }
            i += 1;
        }
    }
    false
}

/// Match a single name against a single pattern segment that may
/// contain zero or more `*` wildcards. Each `*` matches zero or more
/// non-slash characters.
fn star_match(pattern: &str, name: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    // No `*`: exact compare.
    if parts.len() == 1 {
        return parts[0] == name;
    }
    // The first piece must prefix-match the name.
    if !name.starts_with(parts[0]) {
        return false;
    }
    // The last piece must suffix-match.
    let last = parts[parts.len() - 1];
    if !name.ends_with(last) {
        return false;
    }
    // The prefix and suffix together must not exceed the name length.
    if parts[0].len() + last.len() > name.len() {
        return false;
    }
    // Middle pieces must appear in order between the prefix and the
    // suffix. Walk a cursor through the name; each piece must be
    // findable forward of the cursor.
    let mut cursor = parts[0].len();
    let stop = name.len() - last.len();
    for piece in &parts[1..parts.len() - 1] {
        if cursor > stop {
            return false;
        }
        match name[cursor..stop].find(piece) {
            Some(idx) => cursor += idx + piece.len(),
            None => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{GlobPredicate, star_match};

    #[test]
    fn star_match_literal() {
        assert!(star_match("sweep_0", "sweep_0"));
        assert!(!star_match("sweep_0", "sweep_1"));
    }

    #[test]
    fn star_match_wildcard() {
        assert!(star_match("*", "anything"));
        assert!(star_match("*", ""));
        assert!(star_match("VCP-*", "VCP-12"));
        assert!(!star_match("VCP-*", "VOL-12"));
        assert!(star_match("*sweep*", "my_sweep_0"));
    }

    #[test]
    fn star_match_empty_pattern() {
        assert!(star_match("", ""));
        assert!(!star_match("", "foo"));
    }

    #[test]
    fn predicate_skips_relative_pattern() {
        let p = GlobPredicate::parse("*/sweep_0");
        assert!(p.could_descendant_match("/anything"));
    }

    #[test]
    fn predicate_skips_unsupported_wildcards() {
        for pat in ["/[vV]olume/*", "/?CP-12/*"] {
            let p = GlobPredicate::parse(pat);
            assert!(p.could_descendant_match("/whatever"));
        }
    }

    #[test]
    fn predicate_descendant_match() {
        let p = GlobPredicate::parse("/*/sweep_0");
        assert!(p.could_descendant_match("/"));
        assert!(p.could_descendant_match("/VCP-12"));
        assert!(p.could_descendant_match("/VCP-12/sweep_0"));
        // Too deep; can't have a match below.
        assert!(!p.could_descendant_match("/VCP-12/sweep_0/extra"));
    }

    #[test]
    fn predicate_exact_depth_match() {
        // At the pattern's exact depth, `could_descendant_match`
        // doubles as a precise match check.
        let p = GlobPredicate::parse("/*/sweep_0");
        assert!(p.could_descendant_match("/VCP-12/sweep_0"));
        assert!(!p.could_descendant_match("/VCP-12/sweep_1"));
    }

    #[test]
    fn predicate_handles_trailing_slash() {
        // `PurePosixPath` strips trailing slash; we should too.
        let p = GlobPredicate::parse("/*/sweep_0/");
        assert!(p.could_descendant_match("/VCP-12/sweep_0"));
    }

    #[test]
    fn predicate_root_descendant_check() {
        let p = GlobPredicate::parse("/foo/bar");
        assert!(p.could_descendant_match("/"));
        assert!(p.could_descendant_match("/foo"));
        assert!(!p.could_descendant_match("/baz"));
    }

    /// `selects` against `PurePosixPath(path).match(pattern)` (the
    /// expected values were taken from Python 3.14).
    #[test]
    fn selects_follows_pure_posix_path_match() {
        for (path, pattern, matched) in [
            ("/", "*", false),
            ("/", "/", true),
            ("/a", "*", true),
            ("/a", "/*", true),
            ("/a/b", "*", true),
            ("/a/b", "b", true),
            ("/a/b", "a/*", true),
            ("/a/b", "/*", false),
            ("/a/b", "/*/*", true),
            ("/a/b", "/a/**", true),
            ("/a/b", "**", true),
            ("/a/b", "/**", false),
            ("/ab", "/a?", true),
            ("/ab", "/a[bc]", true),
            ("/ab", "/a[!b]", false),
            ("/a[b", "/a[b", true),
            ("/a-", "/a[-]", true),
            ("/ab", "/a[a-c]", true),
            ("/a.b", "/*.b", true),
            ("/.x", "/*", true),
            ("/A", "/a", false),
            ("/a/b", "a//b", true),
            ("/a/b", "/a/b/", true),
            ("/ab", "/a[]b]", true),
            ("/a]", "/a[]]", true),
            ("/a!", "/a[!]", false),
            // `.` segments are dropped, as `PurePosixPath` drops them.
            ("/a/b", "/a/./b", true),
            ("/a", "./a", true),
            ("/a/b", "a/./b", true),
            ("/a/b", "a/b/.", true),
            ("/a", ".//a", true),
            // Exactly two leading slashes are a POSIX anchor of their own,
            // which no group path has; three or more collapse to one.
            ("/a", "//a", false),
            ("/a", "//*", false),
            ("/a/b", "//a/b", false),
            ("/a", "///a", true),
            ("/a/b", "////a/b", true),
            // The anchor `/` is a part of the path: a class matches it,
            // `*` and `?` do not.
            ("/", "[!b]", true),
            ("/", "?", false),
            ("/a", "[!b]/a", true),
            ("/a", "[!b]*/a", true),
            ("/a", "[--b]/a", true),
            ("/a", "[!b][!b]/a", false),
            ("/a", "[!b]/[!b]/a", false),
            ("/a", "?/a", false),
            ("/a", "**/a", false),
        ] {
            let selected = GlobPredicate::parse(pattern).selects([path]);
            assert_eq!(selected.contains(path), matched, "{path:?} {pattern:?}");
        }
    }

    /// `selects` keeps every ancestor of a match, as `_filter_by_glob`
    /// does, and nothing else.
    #[test]
    fn selects_keeps_matches_and_their_ancestors() {
        let paths = ["/", "/A", "/A/sweep_0", "/A/sweep_1", "/B", "/B/sweep_00"];
        let selected = GlobPredicate::parse("*/sweep_0").selects(paths);
        assert_eq!(
            selected.into_iter().collect::<Vec<_>>(),
            ["/", "/A", "/A/sweep_0"]
        );
        let none = GlobPredicate::parse("/C/*").selects(paths);
        assert_eq!(none, BTreeSet::new());
    }

    /// `selects` against a table of `PurePosixPath(path).match(pattern)`
    /// results generated by Python 3.14 (`glob_match_cases.tsv`: path,
    /// pattern and 0 or 1 per line, tab-separated). Patterns mix literals,
    /// `*`, `?`, `**`, classes (`[!...]`, ranges, a `]` first, unterminated
    /// `[`), `.` segments and one to three leading slashes.
    #[test]
    fn selects_matches_python_on_generated_cases() {
        let cases = include_str!("glob_match_cases.tsv");
        let mut checked = 0;
        for line in cases.lines() {
            let mut fields = line.split('\t');
            let (Some(path), Some(pattern), Some(expected)) =
                (fields.next(), fields.next(), fields.next())
            else {
                panic!("malformed line {line:?}");
            };
            let selected = GlobPredicate::parse(pattern).selects([path]);
            assert_eq!(
                selected.contains(path),
                expected == "1",
                "{path:?} {pattern:?}"
            );
            checked += 1;
        }
        assert!(checked > 300, "{checked}");
    }

    /// The match is linear in the number of `*`: a pattern of many stars
    /// against a long name that it does not match (the worst case of a
    /// backtracking matcher) finishes at once.
    #[test]
    fn many_stars_against_a_long_name_finish_quickly() {
        let name = format!("/{}", "a".repeat(200));
        let pattern = format!("/{}b", "*a".repeat(60));
        let start = std::time::Instant::now();
        let selected = GlobPredicate::parse(&pattern).selects([name.as_str()]);
        assert_eq!(selected, BTreeSet::new());
        let star_heavy = format!("/{}", "*".repeat(500));
        assert_eq!(
            GlobPredicate::parse(&star_heavy)
                .selects([name.as_str()])
                .len(),
            2
        );
        assert!(start.elapsed() < std::time::Duration::from_secs(1));
    }

    #[test]
    fn predicate_drops_dot_segments() {
        // `PurePosixPath("/a/b").match("/a/./b")` is `True`: the prune
        // must not take `.` as a literal segment (that lost `/a/b`).
        let p = GlobPredicate::parse("/a/./b");
        assert!(p.could_descendant_match("/"));
        assert!(p.could_descendant_match("/a"));
        assert!(p.could_descendant_match("/a/b"));
        assert!(!p.could_descendant_match("/a/c"));
        let p = GlobPredicate::parse("/a/b/.");
        assert!(p.could_descendant_match("/a/b"));
        // Relative patterns are not pruned at all.
        for pattern in ["./a", "a/./b"] {
            assert!(GlobPredicate::parse(pattern).could_descendant_match("/x/y"));
        }
    }

    #[test]
    fn predicate_collapses_double_slash() {
        // `PurePosixPath("/foo/bar").match("/foo//bar")` is `True`
        // because PurePosixPath coalesces `//`. We must collapse the
        // pattern's empty segments too — otherwise the empty literal
        // segment would never match and we'd produce a Rust false
        // negative (silent data loss). See `parse`'s filter.
        let p = GlobPredicate::parse("/foo//bar");
        assert!(p.could_descendant_match("/foo/bar"));
        assert!(p.could_descendant_match("/foo"));
    }
}
