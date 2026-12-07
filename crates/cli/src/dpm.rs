//! Best-effort RAII guard that locks AMD GPU `power_dpm_force_performance_level` to `high`
//! for the duration of a `rivoli` run and restores the previous level on drop.
//!
//! Sysfs writes require root or a udev rule granting group write (e.g. `chmod g+w` / group
//! `video`/`render`). When permission is denied, the guard logs once at `debug` level and
//! becomes a no-op — never failing startup.

use std::fs;
use std::path::{Path, PathBuf};

/// Restores every modified `power_dpm_force_performance_level` file when dropped.
pub(crate) struct GpuPerfGuard {
    saved: Vec<(PathBuf, String)>,
}

impl GpuPerfGuard {
    /// Lock every writable AMD DRM card's DPM performance level to `high`.
    pub(crate) fn lock_high() -> Self {
        let mut saved = Vec::new();
        for card in 0..8usize {
            let path = PathBuf::from(format!(
                "/sys/class/drm/card{card}/device/power_dpm_force_performance_level"
            ));
            if let Some(prev) = try_lock_card(&path) {
                saved.push((path, prev));
            }
        }
        if !saved.is_empty() {
            tracing::info!(
                "GPU DPM locked to `high` on {} card(s); will restore on exit",
                saved.len()
            );
        }
        Self { saved }
    }
}

fn try_lock_card(path: &Path) -> Option<String> {
    let prev = fs::read_to_string(path).ok()?.trim().to_string();
    if prev == "high" {
        return None;
    }
    match fs::write(path, "high\n") {
        Ok(()) => Some(prev),
        Err(e) => {
            tracing::debug!("skipping DPM lock on {}: {e}", path.display());
            None
        }
    }
}

impl Drop for GpuPerfGuard {
    fn drop(&mut self) {
        for (path, prev) in &self.saved {
            if let Err(e) = fs::write(path, format!("{prev}\n")) {
                tracing::warn!(
                    "failed to restore DPM on {} to `{prev}`: {e}",
                    path.display()
                );
            }
        }
    }
}
