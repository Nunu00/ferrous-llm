use std::time::Duration;

// Hardware ceilings calibrated for desktop PC: GTX 1050 Ti (sm_61) + Dual-Channel DDR4-2667 + PCIe Gen3 x16 + Sabrent NVMe
pub const HW_VRAM_BW_GBS: f64 = 112.13;
pub const HW_RAM_BW_GBS: f64 = 30.0;
pub const HW_PCIE_H2D_GBS: f64 = 12.2;
pub const HW_NVME_QD8_GBS: f64 = 2.08;

#[repr(C)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut core::ffi::c_void;
    fn K32GetProcessMemoryInfo(
        process: *mut core::ffi::c_void,
        ppsmem_counters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
}

pub fn get_process_ram_bytes() -> (usize, usize) {
    unsafe {
        let mut pmc = std::mem::zeroed::<ProcessMemoryCounters>();
        pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            (pmc.working_set_size, pmc.peak_working_set_size)
        } else {
            (0, 0)
        }
    }
}

pub fn get_system_ram_bytes() -> (u64, u64) {
    unsafe {
        let mut st = std::mem::zeroed::<MemoryStatusEx>();
        st.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut st) != 0 {
            (st.ull_avail_phys, st.ull_total_phys)
        } else {
            (4 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024)
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct RunStats {
    pub prompt_tokens: usize,
    pub prompt_time_s: f64,
    pub decode_tokens: usize,
    pub decode_time_s: f64,
    pub first5_tokens: usize,
    pub first5_time_s: f64,
    pub steady_tokens: usize,
    pub steady_time_s: f64,
    pub ttft_ms: f64,

    // Detailed stage breakdown during decode (seconds)
    pub t_gpu_trunk_s: f64,
    pub t_gpu_experts_s: f64,
    pub t_cpu_experts_s: f64,
    pub t_nvme_io_s: f64,
    pub t_pcie_sync_s: f64,
    pub t_spec_draft_s: f64,
    pub t_vram_promote_s: f64,

    // Tiered cache counters (during decode)
    pub tier0_vram_hits: u64,
    pub tier1_ram_hits: u64,
    pub tier2_nvme_misses: u64,
    pub vram_promotions: u64,

    // Bytes read per tier during decode
    pub vram_bytes_read: u64,
    pub ram_bytes_read: u64,
    pub nvme_bytes_read: u64,
    pub pcie_bytes_xfer: u64,

    // Speculative decoding counters
    pub spec_steps: u64,
    pub spec_drafted: u64,
    pub spec_accepted: u64,

    // Peak memory
    pub peak_vram_bytes: usize,
    pub peak_ram_bytes: usize,
}

impl RunStats {
    pub fn prompt_tps(&self) -> f64 {
        if self.prompt_time_s > 0.0 {
            self.prompt_tokens as f64 / self.prompt_time_s
        } else {
            0.0
        }
    }

    pub fn decode_tps(&self) -> f64 {
        if self.decode_time_s > 0.0 {
            self.decode_tokens as f64 / self.decode_time_s
        } else {
            0.0
        }
    }

    pub fn first5_tps(&self) -> f64 {
        if self.first5_time_s > 0.0 {
            self.first5_tokens as f64 / self.first5_time_s
        } else {
            self.decode_tps()
        }
    }

    pub fn steady_tps(&self) -> f64 {
        if self.steady_time_s > 0.0 {
            self.steady_tokens as f64 / self.steady_time_s
        } else {
            self.decode_tps()
        }
    }

    pub fn total_expert_lookups(&self) -> u64 {
        self.tier0_vram_hits + self.tier1_ram_hits + self.tier2_nvme_misses
    }

    pub fn vram_hit_rate(&self) -> f64 {
        let tot = self.total_expert_lookups();
        if tot == 0 { 0.0 } else { 100.0 * self.tier0_vram_hits as f64 / tot as f64 }
    }

    pub fn ram_hit_rate(&self) -> f64 {
        let tot = self.total_expert_lookups();
        if tot == 0 { 0.0 } else { 100.0 * self.tier1_ram_hits as f64 / tot as f64 }
    }

    pub fn nvme_miss_rate(&self) -> f64 {
        let tot = self.total_expert_lookups();
        if tot == 0 { 0.0 } else { 100.0 * self.tier2_nvme_misses as f64 / tot as f64 }
    }

    /// Achieved effective aggregate bandwidth (GB/s) across all tiers during decode
    pub fn achieved_vram_gbs(&self) -> f64 {
        if self.decode_time_s > 0.0 {
            (self.vram_bytes_read as f64 / 1e9) / self.decode_time_s
        } else {
            0.0
        }
    }

    /// Theoretical roofline time (s) for the exact bytes transferred across VRAM + RAM + NVMe
    pub fn roofline_decode_time_s(&self) -> f64 {
        let t_v = (self.vram_bytes_read as f64 / 1e9) / HW_VRAM_BW_GBS;
        let t_r = (self.ram_bytes_read as f64 / 1e9) / HW_RAM_BW_GBS;
        let t_n = (self.nvme_bytes_read as f64 / 1e9) / HW_NVME_QD8_GBS;
        t_v + t_r + t_n
    }

    pub fn roofline_tps(&self) -> f64 {
        let rt = self.roofline_decode_time_s();
        if rt > 0.0 && self.decode_tokens > 0 {
            self.decode_tokens as f64 / rt
        } else {
            0.0
        }
    }

    pub fn bw_utilization_pct(&self) -> f64 {
        let rt = self.roofline_decode_time_s();
        if self.decode_time_s > 0.0 && rt > 0.0 {
            (100.0 * rt / self.decode_time_s).min(100.0)
        } else {
            0.0
        }
    }

    pub fn print_summary(&self, detailed: bool) {
        let (_, peak_ram) = get_process_ram_bytes();
        let peak_ram_mb = peak_ram.max(self.peak_ram_bytes) as f64 / (1024.0 * 1024.0);
        let peak_vram_mb = self.peak_vram_bytes as f64 / (1024.0 * 1024.0);

        eprintln!("\n==================== FERROUS-LLM TELEMETRY ====================");
        eprintln!(
            "Prompt Eval : {:4} tok in {:7.2} ms  => {:7.2} T/s (TTFT: {:.2} ms)",
            self.prompt_tokens,
            self.prompt_time_s * 1000.0,
            self.prompt_tps(),
            self.ttft_ms
        );
        eprintln!(
            "Decode      : {:4} tok in {:7.2} ms  => {:7.2} T/s (cold 1-5: {:6.2} T/s | steady 6+: {:6.2} T/s)",
            self.decode_tokens,
            self.decode_time_s * 1000.0,
            self.decode_tps(),
            self.first5_tps(),
            self.steady_tps(),
        );
        eprintln!(
            "Peak Memory : VRAM {:7.1} MiB | Process RAM {:7.1} MiB",
            peak_vram_mb, peak_ram_mb
        );
        let total_bytes_per_tok = if self.decode_tokens > 0 {
            (self.vram_bytes_read + self.ram_bytes_read + self.nvme_bytes_read) as f64
                / self.decode_tokens as f64
                / 1e6
        } else {
            0.0
        };
        eprintln!(
            "Bandwidth   : {:.1} MB/tok | Achieved VRAM {:.1} GB/s | Roofline {:.1} T/s | Util {:.1}%",
            total_bytes_per_tok,
            self.achieved_vram_gbs(),
            self.roofline_tps(),
            self.bw_utilization_pct()
        );
        if self.total_expert_lookups() > 0 {
            eprintln!(
                "MoE Cache   : Tier0 VRAM {:5.1}% ({}) | Tier1 RAM {:5.1}% ({}) | Tier2 NVMe {:5.1}% ({}) | Promos {}",
                self.vram_hit_rate(),
                self.tier0_vram_hits,
                self.ram_hit_rate(),
                self.tier1_ram_hits,
                self.nvme_miss_rate(),
                self.tier2_nvme_misses,
                self.vram_promotions
            );
        }
        if self.spec_steps > 0 {
            let acc_rate = if self.spec_drafted > 0 {
                100.0 * self.spec_accepted as f64 / self.spec_drafted as f64
            } else {
                0.0
            };
            let tok_per_step = (self.spec_accepted + self.spec_steps) as f64 / self.spec_steps as f64;
            eprintln!(
                "Speculative : {} steps | drafted {} | accepted {} ({:.1}%) | {:.2} tok/verify-step",
                self.spec_steps, self.spec_drafted, self.spec_accepted, acc_rate, tok_per_step
            );
        }
        if detailed && self.decode_time_s > 0.0 {
            let dt = self.decode_time_s;
            eprintln!("--- Bottleneck Breakdown (Decode) ---");
            eprintln!("  GPU Trunk + Attn : {:7.2} ms ({:5.1}%)", self.t_gpu_trunk_s * 1000.0, 100.0 * self.t_gpu_trunk_s / dt);
            eprintln!("  GPU Hot Experts  : {:7.2} ms ({:5.1}%)", self.t_gpu_experts_s * 1000.0, 100.0 * self.t_gpu_experts_s / dt);
            eprintln!("  CPU RAM Experts  : {:7.2} ms ({:5.1}%)", self.t_cpu_experts_s * 1000.0, 100.0 * self.t_cpu_experts_s / dt);
            eprintln!("  NVMe Direct I/O  : {:7.2} ms ({:5.1}%)", self.t_nvme_io_s * 1000.0, 100.0 * self.t_nvme_io_s / dt);
            eprintln!("  PCIe / Sync      : {:7.2} ms ({:5.1}%)", self.t_pcie_sync_s * 1000.0, 100.0 * self.t_pcie_sync_s / dt);
            eprintln!("  VRAM Promotions  : {:7.2} ms ({:5.1}%)", self.t_vram_promote_s * 1000.0, 100.0 * self.t_vram_promote_s / dt);
            eprintln!("  Spec Draft       : {:7.2} ms ({:5.1}%)", self.t_spec_draft_s * 1000.0, 100.0 * self.t_spec_draft_s / dt);
            eprintln!(
                "  Data Volume      : VRAM {:.2} GB | RAM {:.2} GB | NVMe {:.2} GB | PCIe {:.2} MB",
                self.vram_bytes_read as f64 / 1e9,
                self.ram_bytes_read as f64 / 1e9,
                self.nvme_bytes_read as f64 / 1e9,
                self.pcie_bytes_xfer as f64 / 1e6
            );
        }
        eprintln!("===============================================================");
    }
}

#[inline]
pub fn dur_s(d: Duration) -> f64 {
    d.as_secs_f64()
}
