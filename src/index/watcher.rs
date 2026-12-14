//! Filesystem watcher for `zims/` directory changes using `notify`.

use std::path::{Path, PathBuf};

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use tokio::sync::mpsc;

use crate::error::{Result, ZimtoniteError};

/// Filesystem change observed in the `zims/` directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZimWatchEvent {
    /// A `.zim` file was created.
    Added(PathBuf),
    /// An existing `.zim` file was modified.
    Modified(PathBuf),
    /// A `.zim` file was removed.
    Removed(PathBuf),
}

/// Active directory watcher monitoring `zims/` for `.zim` additions/removals.
pub struct ZimDirWatcher {
    _watcher: RecommendedWatcher,
}

impl ZimDirWatcher {
    /// Starts watching `zims_dir` non-recursively and emits [`ZimWatchEvent`] items.
    pub fn start(zims_dir: &Path) -> Result<(Self, mpsc::UnboundedReceiver<ZimWatchEvent>)> {
        std::fs::create_dir_all(zims_dir)?;
        let (tx, rx) = mpsc::unbounded_channel();

        let mut watcher =
            notify::recommended_watcher(move |res: std::result::Result<Event, notify::Error>| {
                let Ok(event) = res else {
                    return;
                };
                for path in event.paths {
                    if !is_zim_path(&path) {
                        continue;
                    }
                    let mapped = match event.kind {
                        EventKind::Create(_) => Some(ZimWatchEvent::Added(path)),
                        EventKind::Modify(_) => Some(ZimWatchEvent::Modified(path)),
                        EventKind::Remove(_) => Some(ZimWatchEvent::Removed(path)),
                        _ => None,
                    };
                    if let Some(ev) = mapped {
                        let _ = tx.send(ev);
                    }
                }
            })
            .map_err(|err| {
                ZimtoniteError::Index(format!("failed to create zims watcher: {err}"))
            })?;

        watcher
            .watch(zims_dir, RecursiveMode::NonRecursive)
            .map_err(|err| {
                ZimtoniteError::Index(format!(
                    "failed to watch zims dir {}: {err}",
                    zims_dir.display()
                ))
            })?;

        Ok((Self { _watcher: watcher }, rx))
    }
}

/// Scans `zims_dir` and returns sorted paths to all `.zim` archive files.
pub fn scan_zims_dir(zims_dir: &Path) -> Result<Vec<PathBuf>> {
    if !zims_dir.exists() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(zims_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && is_zim_path(&path) {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn is_zim_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zim"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn scans_only_zim_files_sorted() {
        let dir = TempDir::new().expect("temp dir");
        std::fs::write(dir.path().join("b.zim"), b"zim").expect("write b");
        std::fs::write(dir.path().join("a.ZIM"), b"zim").expect("write a");
        std::fs::write(dir.path().join("notes.txt"), b"txt").expect("write txt");

        let found = scan_zims_dir(dir.path()).expect("scan");
        let names: Vec<_> = found
            .iter()
            .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
            .collect();
        assert_eq!(names, vec!["a.ZIM", "b.zim"]);
    }

    #[tokio::test]
    async fn watcher_detects_new_zim_file() {
        let dir = TempDir::new().expect("temp dir");
        let (_watcher, mut rx) = ZimDirWatcher::start(dir.path()).expect("start watcher");
        let target = dir.path().join("sample.zim");
        std::fs::write(&target, b"ZIM").expect("create zim");

        let event = tokio::time::timeout(std::time::Duration::from_secs(3), rx.recv())
            .await
            .expect("watcher timeout")
            .expect("channel open");
        match event {
            ZimWatchEvent::Added(p) | ZimWatchEvent::Modified(p) => assert_eq!(p, target),
            ZimWatchEvent::Removed(_) => panic!("unexpected remove event"),
        }
    }
}
