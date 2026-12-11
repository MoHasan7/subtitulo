//! Hardware detection and "be gentle with the laptop" helpers:
//! process priority, and the rest pauses that keep the CPU cool.

use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct Hardware {
    pub logical_cores: usize,
    pub ram_gb: f32,
}

pub fn detect() -> Hardware {
    let logical_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    Hardware { logical_cores, ram_gb: total_ram_gb() }
}

#[cfg(windows)]
fn total_ram_gb() -> f32 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut m) != 0 {
            return m.ullTotalPhys as f32 / 1_073_741_824.0;
        }
    }
    8.0
}

#[cfg(not(windows))]
fn total_ram_gb() -> f32 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<f32>().ok())
        })
        .map(|kb| kb / 1_048_576.0)
        .unwrap_or(8.0)
}

/// Run the whole app (and the ffmpeg / llama-server children it starts) below normal
/// priority, so Windows keeps everything else smooth while we work in the background.
static LOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[allow(dead_code)]
pub fn low_priority() -> bool {
    LOW.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_low_priority(on: bool) {
    LOW.store(on, std::sync::atomic::Ordering::Relaxed);
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetPriorityClass, BELOW_NORMAL_PRIORITY_CLASS, NORMAL_PRIORITY_CLASS};
        SetPriorityClass(GetCurrentProcess(), if on { BELOW_NORMAL_PRIORITY_CLASS } else { NORMAL_PRIORITY_CLASS });
    }
    #[cfg(not(windows))]
    let _ = on;
}

/// Windows process-creation flags for child processes: no console window, low priority.
#[cfg(windows)]
pub fn child_flags() -> u32 {
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    CREATE_NO_WINDOW | if low_priority() { BELOW_NORMAL_PRIORITY_CLASS } else { 0 }
}

/// A child process that inherits our "be gentle" settings (no console window, low priority).
pub fn command(exe: &std::path::Path) -> std::process::Command {
    #[allow(unused_mut)]
    let mut c = std::process::Command::new(exe);
    // keep any temp files the child writes off drive C:
    let tmp = crate::config::tmp_dir();
    c.env("TEMP", &tmp).env("TMP", &tmp).env("TMPDIR", &tmp);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(child_flags());
    }
    c
}

/// Duty-cycle limiter: after a burst of work, sleep a share of the time it took.
/// rest_pct = 50 means "rest half as long as you worked" (≈ 67% average load).
pub struct Breather {
    rest_pct: u32,
    since: Instant,
}

impl Breather {
    pub fn new(rest_pct: u32) -> Self {
        Self { rest_pct, since: Instant::now() }
    }
    /// Call between work units. Sleeps in small steps so Stop stays responsive.
    pub fn breathe(&mut self, stop: impl Fn() -> bool) {
        if self.rest_pct > 0 {
            let worked = self.since.elapsed();
            let rest = worked.mul_f32(self.rest_pct as f32 / 100.0).min(Duration::from_secs(20));
            let until = Instant::now() + rest;
            while Instant::now() < until && !stop() {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        self.since = Instant::now();
    }
}

// ───────────────────────── "Is now a good time?" ─────────────────────────

#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// Whole-PC CPU use in % over ~0.7 s.
    pub cpu_busy: Option<f32>,
    pub ram_free_gb: Option<f32>,
    /// Some(true) = running on battery.
    pub on_battery: Option<bool>,
    pub battery_pct: Option<u8>,
    /// Free space on the drive that holds the data folder.
    pub disk_free_gb: Option<f32>,
}

/// Takes ~0.7 s (CPU is sampled twice). Call from a background thread.
pub fn snapshot(data_dir: &std::path::Path) -> Snapshot {
    let (on_battery, battery_pct) = battery();
    Snapshot { cpu_busy: cpu_busy(), ram_free_gb: ram_free_gb(), on_battery, battery_pct, disk_free_gb: disk_free_gb(data_dir) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Good,
    Caution,
    Wait,
}

/// Advice before starting a heavy job, plus a time estimate if the length is known.
pub fn advise(s: &Snapshot, need_ram_gb: f32, need_disk_gb: f32) -> (Verdict, Vec<String>) {
    let mut v = Verdict::Good;
    let mut why = Vec::new();
    let mut worst = |lvl: Verdict, msg: String, v: &mut Verdict| {
        if lvl == Verdict::Wait || (*v == Verdict::Good && lvl == Verdict::Caution) {
            *v = lvl;
        }
        why.push(msg);
    };
    if let Some(d) = s.disk_free_gb {
        if d < need_disk_gb {
            worst(Verdict::Wait, format!("Only {d:.1} GB free on the data drive (need about {need_disk_gb:.1} GB). Free some space or move the data folder in Settings."), &mut v);
        }
    }
    if let Some(r) = s.ram_free_gb {
        if r < need_ram_gb {
            worst(Verdict::Wait, format!("Only {r:.1} GB RAM free (need about {need_ram_gb:.1} GB). Close the browser or other big apps first."), &mut v);
        } else if r < need_ram_gb + 1.0 {
            worst(Verdict::Caution, format!("RAM is tight ({r:.1} GB free). It will work, but avoid opening heavy apps meanwhile."), &mut v);
        }
    }
    if let Some(c) = s.cpu_busy {
        if c > 60.0 {
            worst(Verdict::Wait, format!("The CPU is already {c:.0}% busy with other programs. Better wait until they finish, or it will run slow and hot."), &mut v);
        } else if c > 30.0 {
            worst(Verdict::Caution, format!("Other programs are using {c:.0}% CPU. Eco mode is fine, just slower."), &mut v);
        }
    }
    if s.on_battery == Some(true) {
        let pct = s.battery_pct.unwrap_or(100);
        if pct < 30 {
            worst(Verdict::Wait, format!("On battery at {pct}%. Plug in the charger first."), &mut v);
        } else {
            worst(Verdict::Caution, format!("On battery ({pct}%). Plugging in is better for long episodes; it will auto-pause below 25%."), &mut v);
        }
    }
    if why.is_empty() {
        why.push("Good time to start: the PC is idle and there's enough RAM and disk space.".into());
    }
    (v, why)
}

#[cfg(windows)]
fn cpu_busy() -> Option<f32> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetSystemTimes;
    fn read() -> Option<(u64, u64)> {
        let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut i, mut k, mut u) = (z, z, z);
        let ok = unsafe { GetSystemTimes(&mut i, &mut k, &mut u) };
        if ok == 0 {
            return None;
        }
        let f = |t: FILETIME| ((t.dwHighDateTime as u64) << 32) | t.dwLowDateTime as u64;
        // kernel time includes idle time
        Some((f(i), f(k) + f(u)))
    }
    let (i1, t1) = read()?;
    std::thread::sleep(Duration::from_millis(700));
    let (i2, t2) = read()?;
    let total = t2.saturating_sub(t1) as f32;
    (total > 0.0).then(|| (1.0 - i2.saturating_sub(i1) as f32 / total) * 100.0)
}

#[cfg(not(windows))]
fn cpu_busy() -> Option<f32> {
    fn read() -> Option<(u64, u64)> {
        let s = std::fs::read_to_string("/proc/stat").ok()?;
        let v: Vec<u64> = s.lines().next()?.split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
        let idle = v.get(3)? + v.get(4).unwrap_or(&0);
        Some((idle, v.iter().sum()))
    }
    let (i1, t1) = read()?;
    std::thread::sleep(Duration::from_millis(700));
    let (i2, t2) = read()?;
    let total = t2.saturating_sub(t1) as f32;
    (total > 0.0).then(|| (1.0 - i2.saturating_sub(i1) as f32 / total) * 100.0)
}

#[cfg(windows)]
fn ram_free_gb() -> Option<f32> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        (GlobalMemoryStatusEx(&mut m) != 0).then(|| m.ullAvailPhys as f32 / 1_073_741_824.0)
    }
}

#[cfg(not(windows))]
fn ram_free_gb() -> Option<f32> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: f32 = s.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1_048_576.0)
}

#[cfg(windows)]
fn battery() -> (Option<bool>, Option<u8>) {
    use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    unsafe {
        let mut p: SYSTEM_POWER_STATUS = std::mem::zeroed();
        if GetSystemPowerStatus(&mut p) == 0 || p.BatteryFlag == 128 || p.BatteryFlag == 255 {
            return (None, None); // no battery / unknown
        }
        let on_batt = match p.ACLineStatus {
            0 => Some(true),
            1 => Some(false),
            _ => None,
        };
        (on_batt, (p.BatteryLifePercent <= 100).then_some(p.BatteryLifePercent))
    }
}

#[cfg(not(windows))]
fn battery() -> (Option<bool>, Option<u8>) {
    (None, None)
}

#[cfg(windows)]
pub fn disk_free_gb(dir: &std::path::Path) -> Option<f32> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut avail: u64 = 0;
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then(|| avail as f32 / 1_073_741_824.0)
}

#[cfg(unix)]
pub fn disk_free_gb(dir: &std::path::Path) -> Option<f32> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(c.as_ptr(), &mut st) == 0).then(|| st.f_bavail as f32 * st.f_frsize as f32 / 1_073_741_824.0)
    }
}
