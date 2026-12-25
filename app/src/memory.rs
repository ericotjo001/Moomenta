//! Memory budget: never more than `fraction` (≤ 0.5) of the memory that is available
//! to us right now (free memory + what we already hold). Re-measured while running,
//! so if other programs need RAM the agent shrinks its buffers.
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

pub struct Mem {
    sys: System,
    pid: Pid,
    pub fraction: f64,
}

#[derive(Clone, Copy, Default)]
pub struct Budget {
    pub total: u64,
    pub avail: u64,
    pub rss: u64,
    pub budget: u64,
}

impl Mem {
    pub fn new(fraction: f64) -> Self {
        Mem { sys: System::new().expect("system info"), pid: Pid::from_u32(std::process::id()), fraction: fraction.clamp(0.05, 0.5) }
    }

    pub fn measure(&mut self) -> Budget {
        self.sys.refresh_memory();
        self.sys.refresh_processes_specifics(ProcessesToUpdate::Some(&[self.pid]), true, ProcessRefreshKind::nothing().with_memory());
        let total = self.sys.total_memory();
        let avail = self.sys.available_memory();
        let rss = self.sys.process(self.pid).map(|p| p.memory()).unwrap_or(0);
        let budget = (((avail + rss) as f64) * self.fraction) as u64;
        Budget { total, avail, rss, budget: budget.min(total / 2) }
    }
}

pub fn human(b: u64) -> String {
    let b = b as f64;
    if b >= 1e9 { format!("{:.2} GB", b / 1e9) } else if b >= 1e6 { format!("{:.1} MB", b / 1e6) } else { format!("{:.0} KB", b / 1e3) }
}
