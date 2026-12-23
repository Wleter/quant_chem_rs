//! Passes the git commit the program is built from to the compiler as `QC_GIT_COMMIT`.

use std::process::Command;

fn main() {
    // The reflog of HEAD changes with every commit and checkout, and the sources decide whether
    // the commit is marked as modified.
    if let Some(head_log) = git(&["rev-parse", "--path-format=absolute", "--git-path", "logs/HEAD"]) {
        println!("cargo:rerun-if-changed={head_log}");
    }
    for source in ["crates", "Cargo.toml", "Cargo.lock"] {
        println!("cargo:rerun-if-changed=../../{source}");
    }

    // Outside a git checkout the commit stays unknown.
    if let Some(commit) = git(&["rev-parse", "HEAD"]) {
        let status = ["--no-optional-locks", "status", "--porcelain", "--"];
        let sources = [":/crates", ":/Cargo.toml", ":/Cargo.lock"];
        let modified = git(&[status.as_slice(), &sources].concat()).is_none_or(|changes| !changes.is_empty());
        let suffix = if modified { "-modified" } else { "" };
        println!("cargo:rustc-env=QC_GIT_COMMIT={commit}{suffix}");
    }
}

/// Returns what `git` prints without surrounding whitespace, or `None` if it fails.
fn git(arguments: &[&str]) -> Option<String> {
    let output = Command::new("git").args(arguments).output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    output.status.success().then(|| text.trim().to_owned())
}
