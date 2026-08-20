//! Release-safe crash diagnostics: a low-overhead panic hook plus a fixed-size
//! simulation "flight recorder" that captures crash evidence without enabling
//! the noisy foreground debug modes.
//!
//! Controlled at runtime via environment variables:
//! - `METRUM_CRASH_DIAGNOSTICS=1` — enables the panic hook and flight recorder
//!   (`./run.sh --release` sets this automatically).
//! - `METRUM_CRASH_LOG_DIR=<path>` — directory for panic dumps (defaults to `logs/`).
//!
//! The flight recorder keeps the most recent [`MAX_EVENTS`] command, phase, and
//! frame summaries. On a panic the active panic hook writes the panic message,
//! its source location, and the full flight-recorder buffer to a timestamped
//! `crash_<millis>.log` file, then delegates to the previous hook so normal
//! stderr output (including the standard `RUST_BACKTRACE` backtrace) is
//! preserved.

use std::fmt;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Once;
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum number of flight-recorder events retained before the oldest is dropped.
const MAX_EVENTS: usize = 1024;

/// Global flag indicating whether crash diagnostics are currently active.
///
/// Set by [`init`] from `METRUM_CRASH_DIAGNOSTICS` and read by
/// [`is_crash_diagnostics_enabled`].
pub static CRASH_DIAGNOSTICS_ENABLED: AtomicBool = AtomicBool::new(false);

/// Returns `true` when crash diagnostics have been enabled via [`init`].
#[inline(always)]
pub fn is_crash_diagnostics_enabled() -> bool {
    CRASH_DIAGNOSTICS_ENABLED.load(Ordering::Relaxed)
}

/// A point-in-time summary of simulation state recorded alongside crash events.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CrashSimSnapshot {
    pub(crate) day_index: u32,
    pub(crate) minute_of_day: u16,
    pub(crate) speed_multiplier: f32,
    pub(crate) agent_count: usize,
    pub(crate) pathfind_count: u32,
    pub(crate) building_count: usize,
    pub(crate) household_count: usize,
    pub(crate) road_node_count: usize,
    pub(crate) road_edge_count: usize,
    pub(crate) road_generation: u64,
    pub(crate) pending_demand_spawns: usize,
    pub(crate) last_agent_tick_us: u64,
    pub(crate) last_tick_duration_ms: f64,
    pub(crate) terrain_dirty: bool,
    pub(crate) water_dirty: bool,
    pub(crate) network_dirty: bool,
}

/// A player command whose execution is captured by the flight recorder.
#[derive(Debug, Clone, Copy)]
pub(crate) enum CrashCommand {
    /// Undo the latest authoring operation.
    Undo,
    /// Bulldoze a resolved building or road target.
    Bulldoze,
    /// Place a new road segment.
    AddRoad {
        /// Number of world-space polyline points.
        point_count: usize,
        /// Forward lane count.
        fwd_lanes: i32,
        /// Backward lane count.
        bkw_lanes: i32,
        /// Whether authored endpoints may snap to nearby existing road nodes.
        snap_to_existing_roads: bool,
    },
    /// Update the simulation speed multiplier.
    SetSpeed {
        /// New speed multiplier.
        speed: f32,
    },
    /// Update the camera world-space AABB used for agent frustum culling.
    SetCameraAabb {
        x_min: f32,
        x_max: f32,
        z_min: f32,
        z_max: f32,
    },
}

/// A single flight-recorder entry.
#[derive(Debug)]
enum CrashEvent {
    /// A player command began executing.
    Command {
        command: CrashCommand,
        snapshot: CrashSimSnapshot,
    },
    /// The simulation entered a named phase.
    Phase {
        phase: &'static str,
        snapshot: CrashSimSnapshot,
    },
    /// A simulation frame completed.
    Frame {
        summary: CrashSimSnapshot,
        active_ms: f64,
        command_ms: f64,
        lock_wait_ms: f64,
        lock_held_ms: f64,
        snapshot_ms: f64,
        snapshot_write_ms: f64,
        elapsed_minutes: u16,
        pending_spawns_executed: usize,
        hourly_ticks: usize,
        daily_ticks: usize,
        commands_processed: usize,
    },
}

impl fmt::Display for CrashSimSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "day={} minute={} speed={} agents={} pathfinds={} buildings={} households={} \
             road_nodes={} road_edges={} road_gen={} pending_spawns={} agent_tick_us={} \
             last_tick_ms={} terrain_dirty={} water_dirty={} network_dirty={}",
            self.day_index,
            self.minute_of_day,
            self.speed_multiplier,
            self.agent_count,
            self.pathfind_count,
            self.building_count,
            self.household_count,
            self.road_node_count,
            self.road_edge_count,
            self.road_generation,
            self.pending_demand_spawns,
            self.last_agent_tick_us,
            self.last_tick_duration_ms,
            self.terrain_dirty,
            self.water_dirty,
            self.network_dirty,
        )
    }
}

impl fmt::Display for CrashCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CrashCommand::Undo => write!(f, "Undo"),
            CrashCommand::Bulldoze => write!(f, "Bulldoze"),
            CrashCommand::AddRoad {
                point_count,
                fwd_lanes,
                bkw_lanes,
                snap_to_existing_roads,
            } => write!(
                f,
                "AddRoad {{ point_count={point_count}, fwd_lanes={fwd_lanes}, \
                 bkw_lanes={bkw_lanes}, snap_to_existing_roads={snap_to_existing_roads} }}"
            ),
            CrashCommand::SetSpeed { speed } => write!(f, "SetSpeed {{ speed={speed} }}"),
            CrashCommand::SetCameraAabb {
                x_min,
                x_max,
                z_min,
                z_max,
            } => write!(
                f,
                "SetCameraAabb {{ x_min={x_min}, x_max={x_max}, z_min={z_min}, z_max={z_max} }}"
            ),
        }
    }
}

impl fmt::Display for CrashEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CrashEvent::Command { command, snapshot } => write!(f, "[command] {command} | {snapshot}"),
            CrashEvent::Phase { phase, snapshot } => write!(f, "[phase] {phase} | {snapshot}"),
            CrashEvent::Frame {
                summary,
                active_ms,
                command_ms,
                lock_wait_ms,
                lock_held_ms,
                snapshot_ms,
                snapshot_write_ms,
                elapsed_minutes,
                pending_spawns_executed,
                hourly_ticks,
                daily_ticks,
                commands_processed,
            } => write!(
                f,
                "[frame] active_ms={active_ms} command_ms={command_ms} lock_wait_ms={lock_wait_ms} \
                 lock_held_ms={lock_held_ms} snapshot_ms={snapshot_ms} \
                 snapshot_write_ms={snapshot_write_ms} elapsed_minutes={elapsed_minutes} \
                 pending_spawns={pending_spawns_executed} hourly_ticks={hourly_ticks} \
                 daily_ticks={daily_ticks} commands={commands_processed} | {summary}"
            ),
        }
    }
}

/// Fixed-size, append-only flight recorder shared between the sim thread and the
/// panic hook. Recovered from poisoning so a panic while recording still dumps.
static RECORDER: Mutex<Vec<CrashEvent>> = Mutex::new(Vec::new());

/// Ensures the panic hook is installed exactly once, even if [`init`] is called
/// multiple times.
static HOOK_INSTALLED: Once = Once::new();

/// Reads `METRUM_CRASH_DIAGNOSTICS` and, when enabled, installs a panic hook that
/// writes a crash dump to `METRUM_CRASH_LOG_DIR`. Safe to call multiple times.
pub(crate) fn init() {
    let enabled = std::env::var("METRUM_CRASH_DIAGNOSTICS")
        .map(|value| !value.is_empty() && value != "0")
        .unwrap_or(false);
    CRASH_DIAGNOSTICS_ENABLED.store(enabled, Ordering::Relaxed);

    if enabled {
        HOOK_INSTALLED.call_once(|| {
            let previous = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |panic_info| {
                write_crash_dump(&panic_message(panic_info));
                previous(panic_info);
            }));
        });
    }
}

/// Records a player command together with the simulation state at the time.
pub(crate) fn record_crash_command(command: CrashCommand, snapshot: CrashSimSnapshot) {
    if is_crash_diagnostics_enabled() {
        push_event(CrashEvent::Command { command, snapshot });
    }
}

/// Records entry into a named simulation phase.
pub(crate) fn record_crash_phase(phase: &'static str, snapshot: CrashSimSnapshot) {
    if is_crash_diagnostics_enabled() {
        push_event(CrashEvent::Phase { phase, snapshot });
    }
}

/// Records a completed simulation frame with its per-phase timing breakdown.
pub(crate) fn record_crash_frame(
    summary: CrashSimSnapshot,
    active_ms: f64,
    command_ms: f64,
    lock_wait_ms: f64,
    lock_held_ms: f64,
    snapshot_ms: f64,
    snapshot_write_ms: f64,
    elapsed_minutes: u16,
    pending_spawns_executed: usize,
    hourly_ticks: usize,
    daily_ticks: usize,
    commands_processed: usize,
) {
    if is_crash_diagnostics_enabled() {
        push_event(CrashEvent::Frame {
            summary,
            active_ms,
            command_ms,
            lock_wait_ms,
            lock_held_ms,
            snapshot_ms,
            snapshot_write_ms,
            elapsed_minutes,
            pending_spawns_executed,
            hourly_ticks,
            daily_ticks,
            commands_processed,
        });
    }
}

/// Immediately writes the current flight recorder to disk. Called by the sim
/// thread when a `run_sim_phase` closure panics, before the panic resumes.
pub(crate) fn flush_crash_diagnostics(phase: &str) {
    if is_crash_diagnostics_enabled() {
        write_crash_dump(&format!("simulation phase panicked: {phase}"));
    }
}

fn push_event(event: CrashEvent) {
    let mut recorder = RECORDER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if recorder.len() >= MAX_EVENTS {
        recorder.remove(0);
    }
    recorder.push(event);
}

/// Extracts a human-readable message and source location from a panic payload.
fn panic_message(info: &std::panic::PanicHookInfo<'_>) -> String {
    let payload = info.payload();
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .map(str::to_owned)
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "(non-string panic payload)".to_owned());

    match info.location() {
        Some(location) => format!("panicked at '{message}', {location}"),
        None => format!("panicked: {message}"),
    }
}

/// Returns the directory crash dumps are written to.
fn crash_log_dir() -> PathBuf {
    std::env::var_os("METRUM_CRASH_LOG_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("logs"))
}

/// Writes a crash dump (reason + flight recorder) to a timestamped log file.
fn write_crash_dump(reason: &str) {
    let dir = crash_log_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }

    let timestamp_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0);

    let mut body = String::new();
    body.push_str("=== Metrum Rise crash dump ===\n");
    body.push_str(&format!("reason: {reason}\n"));
    body.push_str(&format!("timestamp_ms: {timestamp_ms}\n"));
    body.push_str("note: set RUST_BACKTRACE=1 to see the symbolicated backtrace on stderr\n\n");

    {
        let recorder = RECORDER
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        body.push_str(&format!("flight recorder ({} events):\n", recorder.len()));
        for event in recorder.iter() {
            body.push_str(&format!("{event}\n"));
        }
    }

    let path = dir.join(format!("crash_{timestamp_ms}.log"));
    if let Err(error) = std::fs::write(&path, body) {
        eprintln!(
            "[crash-diagnostics] failed to write crash dump to {}: {error}",
            path.display()
        );
    }
}
