use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::cuda::{CuDevicePtr, CuGraphExec, CudaContext, GpuBuf, MappedPinnedBuf, PinnedBuf};
use crate::dflash2::DFlash2Drafter;
use crate::gguf::{GgufFile, GgufSplitMeta, TensorInfo};
use crate::gpu_ops::{GpuKernels, MoeDownArgs16, MoeGateUpArgs16, MoeIndirectCtrl};
use crate::model::{GpuWeight, LoadOptions};
use crate::profiler::{RunStats, dur_s, get_process_ram_bytes, get_system_ram_bytes};
use crate::quant::{
    CpuPool, CpuQ8Block, GgmlType, dequantize_row, quantize_f32_to_cpu_q8,
    vec_dot_quant_2row_b1_dispatched, vec_dot_quant_multi_dispatched,
};
use crate::sampler::Sampler;
use crate::spec::{SpecMode, propose_ngram};
use crate::tiered::{
    AlignedLoadBuf, DirectNvmeReader, DirectReadRaw, DirectReadReq, ExpertDiskLoc, ExpertKey,
    RamExpertCache, VramExpertCache, VramExpertPtrs,
};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub n_layers: usize,          // 40 trunk layers (blk.0..39)
    pub n_layers_all: usize,      // 41 (includes blk.40 MTP)
    pub has_mtp: bool,            // nextn_predict_layers >= 1
    pub dim: usize,               // 2048
    pub hc_mult: usize,           // 4
    pub hc_low_rank: usize,       // 256
    pub vocab_size: usize,        // 248320
    pub n_heads: usize,           // 16
    pub n_kv_heads: usize,        // 2
    pub head_dim: usize,          // 256
    pub rope_dim: usize,          // 64
    pub rope_base: f32,           // 10_000_000.0
    pub rms_eps: f32,             // 1e-6
    pub ssm_conv_kernel: usize,   // 4
    pub ssm_d_state: usize,       // 128
    pub ssm_n_group: usize,       // 16 (H_k)
    pub ssm_dt_rank: usize,       // 32 (H_v)
    pub ssm_d_inner: usize,       // 4096
    pub is_recurrent: Vec<bool>,  // [n_layers_all]
    pub n_experts: usize,         // 256
    pub n_experts_used: usize,    // 8
    pub expert_ffn_dim: usize,    // 512
    pub shexp_ffn_dim: usize,     // 512
    // PLE Engram metadata
    pub ple_layer: Option<usize>, // Some(1)
    pub ple_ngram_size: usize,    // 3
    pub ple_heads_per_ngram: usize, // 8
    pub ple_n_heads: usize,       // 16
    pub ple_head_dim: usize,      // 128
    pub ple_conv_kernel: usize,   // 4
    pub ple_eos_token_id: u32,    // 248044
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
}

impl Qwen4Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let p = "qwen4exp";
        let n_layers_all = g.get_u32(&format!("{p}.block_count")).ok_or("missing block_count")? as usize;
        let nextn = g.get_u32(&format!("{p}.nextn_predict_layers")).unwrap_or(0) as usize;
        let n_layers = n_layers_all.saturating_sub(nextn);
        let dim = g.get_u32(&format!("{p}.embedding_length")).ok_or("missing embedding_length")? as usize;
        let hc_mult = g.get_u32(&format!("{p}.hyper_connection.count")).unwrap_or(4) as usize;
        let hc_low_rank = g.get_u32(&format!("{p}.hyper_connection.low_rank")).unwrap_or(256) as usize;
        let n_heads = g.get_u32(&format!("{p}.attention.head_count")).ok_or("missing head_count")? as usize;
        let n_kv_heads = g.get_u32(&format!("{p}.attention.head_count_kv")).unwrap_or(2) as usize;
        let head_dim = g.get_u32(&format!("{p}.attention.key_length")).unwrap_or(256) as usize;
        let rope_dim = g.get_u32(&format!("{p}.rope.dimension_count")).unwrap_or(64) as usize;
        let rope_base = g.get_f32(&format!("{p}.rope.freq_base")).unwrap_or(10_000_000.0);
        let rms_eps = g.get_f32(&format!("{p}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);

        let ssm_conv_kernel = g.get_u32(&format!("{p}.ssm.conv_kernel")).unwrap_or(4) as usize;
        let ssm_d_state = g.get_u32(&format!("{p}.ssm.state_size")).unwrap_or(128) as usize;
        let ssm_n_group = g.get_u32(&format!("{p}.ssm.group_count")).unwrap_or(16) as usize;
        let ssm_dt_rank = g.get_u32(&format!("{p}.ssm.time_step_rank")).unwrap_or(32) as usize;
        let ssm_d_inner = g.get_u32(&format!("{p}.ssm.inner_size")).unwrap_or(4096) as usize;

        let is_recurrent = if let Some(arr) = g.get_bool_arr(&format!("{p}.attention.recurrent_layers")) {
            arr
        } else {
            let interval = g.get_u32(&format!("{p}.full_attention_interval")).unwrap_or(4) as usize;
            (0..n_layers_all).map(|i| i < n_layers && ((i + 1) % interval != 0)).collect()
        };

        let n_experts = g.get_u32(&format!("{p}.expert_count")).unwrap_or(256) as usize;
        let n_experts_used = g.get_u32(&format!("{p}.expert_used_count")).unwrap_or(8) as usize;
        let expert_ffn_dim = g.get_u32(&format!("{p}.expert_feed_forward_length")).unwrap_or(512) as usize;
        let shexp_ffn_dim = g.get_u32(&format!("{p}.expert_shared_feed_forward_length")).unwrap_or(512) as usize;

        let vocab_size = g.tensor("token_embd.weight")?.dims[1] as usize;

        let ple_layers = g.get_u32_arr(&format!("{p}.ple.layers")).unwrap_or_default();
        let ple_layer = ple_layers.first().map(|&x| x as usize);
        let ple_ngram_size = g.get_u32(&format!("{p}.ple.ngram_size")).unwrap_or(3) as usize;
        let ple_heads_per_ngram = g.get_u32(&format!("{p}.ple.heads_per_ngram")).unwrap_or(8) as usize;
        let ple_n_heads = if ple_layer.is_some() {
            (ple_ngram_size.saturating_sub(1)) * ple_heads_per_ngram
        } else {
            0
        };
        let ple_head_dim = g.get_u32(&format!("{p}.embedding_length_per_layer_input")).unwrap_or(128) as usize;
        let ple_conv_kernel = g.get_u32(&format!("{p}.ple.conv_kernel")).unwrap_or(4) as usize;
        let ple_eos_token_id = g.get_u32(&format!("{p}.ple.eos_token_id")).unwrap_or(248044);
        let ple_multipliers = g.get_u64_arr(&format!("{p}.ple.layer_multipliers")).unwrap_or_default();
        let ple_head_offsets = g.get_u32_arr(&format!("{p}.ple.head_offsets")).unwrap_or_default();
        let ple_head_vocab_sizes = g.get_u32_arr(&format!("{p}.ple.head_vocab_sizes")).unwrap_or_default();

        Ok(Self {
            n_layers,
            n_layers_all,
            has_mtp: nextn >= 1 && g.has_tensor(&format!("blk.{n_layers}.nextn.eh_proj.weight")),
            dim,
            hc_mult,
            hc_low_rank,
            vocab_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_base,
            rms_eps,
            ssm_conv_kernel,
            ssm_d_state,
            ssm_n_group,
            ssm_dt_rank,
            ssm_d_inner,
            is_recurrent,
            n_experts,
            n_experts_used,
            expert_ffn_dim,
            shexp_ffn_dim,
            ple_layer,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        })
    }

    /// Exact Qwen4 PLE n-gram hash rows for a token with predecessor history (matches llama.cpp line 1461-1487)
    pub fn compute_ple_rows(&self, tok: u32, prev_tokens: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.ple_n_heads);
        if self.ple_n_heads == 0 {
            return out;
        }
        let eos = self.ple_eos_token_id as u64;
        let mut ctx = vec![eos; self.ple_ngram_size];
        ctx[0] = tok as u64;
        let mut cut = false;
        for s in 1..self.ple_ngram_size {
            if !cut && s <= prev_tokens.len() {
                let t = prev_tokens[prev_tokens.len() - s];
                if t == self.ple_eos_token_id {
                    cut = true;
                } else {
                    ctx[s] = t as u64;
                }
            } else {
                cut = true;
            }
        }
        for n in 2..=self.ple_ngram_size {
            let mut mixed = ctx[0].wrapping_mul(self.ple_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.ple_multipliers[j]);
            }
            let base = (n - 2) * self.ple_heads_per_ngram;
            for g in 0..self.ple_heads_per_ngram {
                let hi = base + g;
                let vocab = self.ple_head_vocab_sizes[hi] as u64;
                let off = self.ple_head_offsets[hi] as u64;
                out.push(((mixed % vocab) + off) as u32);
            }
        }
        out
    }
}

struct HcWeights {
    norm: GpuBuf,        // [8192] F32
    down_inject: GpuWeight, // [8192, 260] (or [8192, 256] for head) Q8_0
    up: GpuWeight,       // [256, 8192] Q8_0
}

enum MixerWeights {
    Gdn {
        gdn_idx: usize,
        qkv_gate: GpuWeight,   // [2048, 12288] Q8_0
        beta_alpha: GpuWeight, // [2048, 64] Q8_0
        conv1d: GpuBuf,        // [4, 8192] F32
        ssm_dt: GpuBuf,        // [32] F32
        ssm_a: GpuBuf,         // [32] F32
        ssm_norm: GpuBuf,      // [128] F32
        ssm_out: GpuWeight,    // [4096, 2048] Q8_0
    },
    FullAttn {
        attn_idx: usize,
        wq: GpuWeight,    // [2048, 8192] Q8_0 ([q|gate] interleaved per head)
        wk: GpuWeight,    // [2048, 512] Q8_0
        wv: GpuWeight,    // [2048, 512] Q8_0
        wo: GpuWeight,    // [4096, 2048] Q8_0
        q_norm: GpuBuf,   // [256] F32
        k_norm: GpuBuf,   // [256] F32
    },
}

struct PleWeights {
    key: GpuWeight,      // [2048, 8192] BF16
    value: GpuWeight,    // [2048, 2048] BF16
    norm_key: GpuBuf,    // [8192] F32
    norm_query: GpuBuf,  // [8192] F32
    norm_conv: GpuBuf,   // [8192] F32
    conv1d_f32: GpuBuf,  // [4, 8192] F32 (converted from F16 at load)
    state: GpuBuf,       // [9, 8192] F32
    pending: GpuBuf,     // [9 + max_batch, 8192] F32
}

struct Qwen4Layer {
    hc_attn: HcWeights,
    mixer: MixerWeights,
    hc_ffn: HcWeights,
    router: GpuWeight,           // [2048, 256] F32
    shexp_gate_inp: GpuBuf,      // [2048] F32
    shexp_gate: GpuWeight,       // [2048, 512] Q8_0
    shexp_up: GpuWeight,         // [2048, 512] Q8_0
    shexp_down: GpuWeight,       // [512, 2048] Q8_0
    moe_gate_ty: GgmlType,
    moe_up_ty: GgmlType,
    moe_down_ty: GgmlType,
    moe_expert_locs: Vec<ExpertDiskLoc>,
}

struct Qwen4MtpBlock {
    eh_proj: GpuWeight,       // [4096, 2048] Q8_0
    enorm: GpuBuf,            // [2048] F32
    hnorm: GpuBuf,            // [8192] F32
    hc_head: HcWeights,       // [8192] / [8192,256] / [256,8192]
    layer: Qwen4Layer,        // FullAttn (attn_idx = 0 in mtp kv) + MoE (Q8_0) + SharedExp
    k_cache: GpuBuf,          // [max_seq, 2, 256] F16
    v_cache: GpuBuf,          // [max_seq, 2, 256] F16
    kv_pos: usize,
    ram_cache: RamExpertCache,
    nvme_reader: DirectNvmeReader,
}

struct GdnStateSlot {
    s_state: GpuBuf,   // [32, 128, 128] F32 = 2 MiB
    conv: GpuBuf,      // [3, 8192] F32
    conv_pend: GpuBuf, // [3 + max_batch, 8192] F32
    pend_k: GpuBuf,    // [max_batch, 16, 128] F32
    pend_v: GpuBuf,    // [max_batch, 32, 128] F32
    pend_gb: GpuBuf,   // [max_batch, 2, 32] F32
}

/// SSD-Direct Engram Reader (Split 2: 21.76 GB `per_layer_token_embd.weight [128, 160003584] Q8_0`)
/// Uses 0 MiB VRAM and <=16 MiB RAM (32K hot n-gram cache); overlaps Wave 0 (QD=16 4KB Direct I/O)
/// behind Layer 0 for BOTH B=1 AND batched B=2..8 speculative verify steps!
struct PleStore {
    reader: DirectNvmeReader,
    table_off: u64,
    row_bytes: usize,     // 136 bytes for [128] Q8_0
    ty: GgmlType,
    cache: HashMap<u32, [f32; 128]>,
    // Pending async wave state (overlapped behind Layer 0 for any B >= 1!)
    pending_unique: Vec<u32>,
    pending_targets: Vec<(usize, usize, usize)>, // (bi, head_idx, unique_idx)
    pending_n_heads: usize,
    pending_wave0_cnt: usize,
    pending_bufs: Vec<Vec<u8>>,
    pending_in_flight: bool,
}

impl PleStore {
    fn open(split2_path: &Path) -> Result<Self, String> {
        let meta = GgufSplitMeta::open(split2_path)?;
        let info = meta
            .tensors
            .get("per_layer_token_embd.weight")
            .ok_or_else(|| format!("Split 2 {:?} missing per_layer_token_embd.weight", split2_path))?;
        let ne0 = info.dims[0] as usize;
        if ne0 != 128 {
            return Err(format!("Unexpected PLE head_dim={ne0} (expected 128)"));
        }
        let row_bytes = info.ggml_type.row_bytes(ne0);
        // 8192B bounce buffers handle any 136B row crossing a 4096B NVMe sector boundary without realloc!
        let reader = DirectNvmeReader::open(split2_path, 8192)?;
        Ok(Self {
            reader,
            table_off: info.file_offset,
            row_bytes,
            ty: info.ggml_type,
            cache: HashMap::with_capacity(8192),
            pending_unique: Vec::with_capacity(128),
            pending_targets: Vec::with_capacity(128),
            pending_n_heads: 16,
            pending_wave0_cnt: 0,
            pending_bufs: (0..32).map(|_| vec![0u8; row_bytes]).collect(),
            pending_in_flight: false,
        })
    }

    /// Start async QD=32 Direct I/O Wave 0 for ANY batch size B >= 1 before Layer 0!
    /// Deduplicates identical n-gram row IDs across the batch and fills cached entries immediately.
    fn begin_batch_async(&mut self, all_rows: &[Vec<u32>], out_emb: &mut [f32]) -> Result<(), String> {
        debug_assert!(!self.pending_in_flight);
        self.pending_unique.clear();
        self.pending_targets.clear();
        let n_heads = all_rows.first().map_or(0, |v| v.len());
        self.pending_n_heads = n_heads;
        self.pending_wave0_cnt = 0;

        for (bi, rows) in all_rows.iter().enumerate() {
            for (h, &rid) in rows.iter().enumerate() {
                if let Some(cached) = self.cache.get(&rid) {
                    let base = (bi * n_heads + h) * 128;
                    out_emb[base..base + 128].copy_from_slice(cached);
                } else {
                    let uidx = if let Some(pos) = self.pending_unique.iter().position(|&x| x == rid) {
                        pos
                    } else {
                        let pos = self.pending_unique.len();
                        self.pending_unique.push(rid);
                        pos
                    };
                    self.pending_targets.push((bi, h, uidx));
                }
            }
        }
        if self.pending_unique.is_empty() {
            return Ok(());
        }
        let wave0 = self.pending_unique.len().min(32);
        let row_bytes = self.row_bytes;
        let table_off = self.table_off;
        let mut reqs: Vec<DirectReadReq<'_>> = Vec::with_capacity(wave0);
        for i in 0..wave0 {
            let rid = self.pending_unique[i];
            let off = table_off + (rid as u64) * (row_bytes as u64);
            let buf_ptr = self.pending_bufs[i].as_mut_ptr();
            let dst = unsafe { std::slice::from_raw_parts_mut(buf_ptr, row_bytes) };
            reqs.push(DirectReadReq { file_offset: off, dst });
        }
        self.reader.submit_wave(&reqs)?;
        self.pending_wave0_cnt = wave0;
        self.pending_in_flight = true;
        Ok(())
    }

    /// Complete Wave 0 (already finished behind Layer 0!) and stream any remaining misses for B > 1!
    fn finish_batch_async(&mut self, out_emb: &mut [f32], stats: &mut RunStats, is_decode: bool) -> Result<(), String> {
        if !self.pending_in_flight {
            return Ok(());
        }
        let n_heads = self.pending_n_heads;
        let row_bytes = self.row_bytes;
        let table_off = self.table_off;
        let wave0 = self.pending_wave0_cnt;
        let mut decoded_unique: Vec<[f32; 128]> = vec![[0.0f32; 128]; self.pending_unique.len()];

        // 1. Finish Wave 0 (overlapped behind Layer 0!)
        {
            let mut reqs: Vec<DirectReadReq<'_>> = Vec::with_capacity(wave0);
            for i in 0..wave0 {
                let rid = self.pending_unique[i];
                let off = table_off + (rid as u64) * (row_bytes as u64);
                let buf_ptr = self.pending_bufs[i].as_mut_ptr();
                let dst = unsafe { std::slice::from_raw_parts_mut(buf_ptr, row_bytes) };
                reqs.push(DirectReadReq { file_offset: off, dst });
            }
            let io_bytes = self.reader.finish_wave(&mut reqs)?;
            self.pending_in_flight = false;
            if is_decode {
                stats.nvme_bytes_read += io_bytes;
            }
            for i in 0..wave0 {
                dequantize_row(self.ty, &self.pending_bufs[i], &mut decoded_unique[i]);
            }
        }

        // 2. Stream any remaining unique misses (when B > 1 had >32 unique uncached n-grams)
        let mut idx = wave0;
        while idx < self.pending_unique.len() {
            let end = (idx + 32).min(self.pending_unique.len());
            let cnt = end - idx;
            let mut reqs: Vec<DirectReadReq<'_>> = Vec::with_capacity(cnt);
            for i in 0..cnt {
                let rid = self.pending_unique[idx + i];
                let off = table_off + (rid as u64) * (row_bytes as u64);
                let buf_ptr = self.pending_bufs[i].as_mut_ptr();
                let dst = unsafe { std::slice::from_raw_parts_mut(buf_ptr, row_bytes) };
                reqs.push(DirectReadReq { file_offset: off, dst });
            }
            let io_bytes = self.reader.read_batch(&mut reqs)?;
            if is_decode {
                stats.nvme_bytes_read += io_bytes;
            }
            for i in 0..cnt {
                dequantize_row(self.ty, &self.pending_bufs[i], &mut decoded_unique[idx + i]);
            }
            idx = end;
        }

        // 3. Populate cache (cap 32,768 rows = 16 MiB) and scatter to all (bi, h) slots
        if self.cache.len() + self.pending_unique.len() > 32_768 {
            self.cache.clear();
        }
        for (u, &rid) in self.pending_unique.iter().enumerate() {
            self.cache.insert(rid, decoded_unique[u]);
        }
        for &(bi, h, uidx) in &self.pending_targets {
            let base = (bi * n_heads + h) * 128;
            out_emb[base..base + 128].copy_from_slice(&decoded_unique[uidx]);
        }
        self.pending_unique.clear();
        self.pending_targets.clear();
        self.pending_wave0_cnt = 0;
        Ok(())
    }
}

struct Qwen4Scratch {
    max_batch: usize,
    res_hc: GpuBuf,       // [B, 8192]
    h_nextn: GpuBuf,      // [B, 8192] (target residual saved before final head)
    pending_h: GpuBuf,    // [8192]    (cross-step MTP carryover h_p)
    mtp_res_hc: GpuBuf,   // [B, 8192] (MTP block residual)
    mtp_eh_q8: GpuBuf,    // [B * 4, 4096/32 * 40B]
    hc_xn: GpuBuf,        // [B, 8192]
    hc_xn_q8: GpuBuf,     // [B, 256 * 40B]
    hc_lo_inj: GpuBuf,    // [B, 260]
    hc_lo_q8: GpuBuf,     // [B, 8 * 40B]
    hc_inject: GpuBuf,    // [B, 4]
    hc_gate: GpuBuf,      // [B, 8192]
    cur: GpuBuf,          // [B, 2048]
    cur_q8: GpuBuf,       // [B, 64 * 40B]
    blk_out: GpuBuf,      // [B, 2048]
    qkvz: GpuBuf,         // [B, 12288] (shared with QSA q_full [B, 8192] + k/v)
    ba: GpuBuf,           // [B, 64]
    conv_out: GpuBuf,     // [B, 8192] (shared with QSA q [B, 4096] + gate [B, 4096])
    gdn_out: GpuBuf,      // [B, 4096]
    gdn_q8: GpuBuf,       // [B, 128 * 40B]
    attn_k: GpuBuf,       // [B, 512]
    attn_v: GpuBuf,       // [B, 512]
    ple_emb: GpuBuf,      // [B, 2048]
    ple_key_out: GpuBuf,  // [B, 8192]
    ple_val_out: GpuBuf,  // [B, 2048]
    ple_gated: GpuBuf,    // [B, 8192]
    ple_normed: GpuBuf,   // [B, 8192]
    shexp_g: GpuBuf,      // [B, 512]
    shexp_u: GpuBuf,      // [B, 512]
    shexp_q8: GpuBuf,     // [B, 16 * 40B]
    shexp_out: GpuBuf,    // [B, 2048]
    router: GpuBuf,       // [B, 256]
    shadow_router: GpuBuf, // [B, 256] (predicted Layer l+1 router logits for B=1..8!)
    moe_gate_b: GpuBuf,   // [16, 512]
    moe_up_b: GpuBuf,     // [16, 512]
    moe_mid_q8: GpuBuf,   // [16, 16 * 40B]
    moe_delta: GpuBuf,    // [B, 2048]
    logits: GpuBuf,       // [B, 248320]
    argmax_out: GpuBuf,   // [B] i32
    argmax_prob: GpuBuf,  // [B] f32
    d_pos: GpuBuf,        // [1] i32 (dynamic pos for CUDA Graph replay!)
    p0_sink: GpuBuf,      // [64] f32
    // Pinned & GPU-mapped host buffers (zero-trap spin sync + zero-copy MoE delta + indirect GPU MoE!)
    h_emb: PinnedBuf,           // [B, 2048]
    h_ple_emb: PinnedBuf,       // [B, 2048]
    h_router: PinnedBuf,        // [B, 256]
    h_shadow_router: PinnedBuf, // [B, 256]
    h_cur: PinnedBuf,           // [B, 2048]
    h_moe_delta: MappedPinnedBuf,      // [B, 2048] zero-copy PCIe mapped!
    h_moe_delta_flag: MappedPinnedBuf, // [1] u32
    h_sync_flag: MappedPinnedBuf,      // [1] u32
    h_sync_target: MappedPinnedBuf,    // [1] u32
    h_moe_ctrl: [MappedPinnedBuf; 2],  // ping-pong MoeIndirectCtrl for graphed GPU MoE!
    h_logits: PinnedBuf,        // [B, 248320]
    h_argmax: PinnedBuf,        // [B] i32
    h_argmax_prob: PinnedBuf,   // [B] f32
    h_pos: PinnedBuf,           // [1] i32
}

impl Qwen4Scratch {
    fn alloc(ctx: &CudaContext, cfg: &Qwen4Config, max_batch: usize) -> Result<Self, String> {
        let b = max_batch;
        let q8 = 40usize; // sizeof(block_q8_1)
        let h_moe_delta_flag = MappedPinnedBuf::alloc(ctx, 64)?;
        let h_sync_flag = MappedPinnedBuf::alloc(ctx, 64)?;
        let h_sync_target = MappedPinnedBuf::alloc(ctx, 64)?;
        unsafe {
            std::ptr::write_volatile(h_moe_delta_flag.ptr as *mut u32, 0);
            std::ptr::write_volatile(h_sync_flag.ptr as *mut u32, 0);
            std::ptr::write_volatile(h_sync_target.ptr as *mut u32, 0);
        }
        let ctrl_sz = std::mem::size_of::<MoeIndirectCtrl>().max(64);
        Ok(Self {
            max_batch: b,
            res_hc: GpuBuf::alloc(ctx, b * cfg.hc_mult * cfg.dim * 4)?,
            h_nextn: GpuBuf::alloc(ctx, b * cfg.hc_mult * cfg.dim * 4)?,
            pending_h: GpuBuf::alloc(ctx, cfg.hc_mult * cfg.dim * 4)?,
            mtp_res_hc: GpuBuf::alloc(ctx, b * cfg.hc_mult * cfg.dim * 4)?,
            mtp_eh_q8: GpuBuf::alloc(ctx, b * cfg.hc_mult * ((2 * cfg.dim) / 32) * q8)?,
            hc_xn: GpuBuf::alloc(ctx, b * cfg.hc_mult * cfg.dim * 4)?,
            hc_xn_q8: GpuBuf::alloc(ctx, b * ((cfg.hc_mult * cfg.dim) / 32) * q8)?,
            hc_lo_inj: GpuBuf::alloc(ctx, b * (cfg.hc_low_rank + cfg.hc_mult) * 4)?,
            hc_lo_q8: GpuBuf::alloc(ctx, b * (cfg.hc_low_rank / 32) * q8)?,
            hc_inject: GpuBuf::alloc(ctx, b * cfg.hc_mult * 4)?,
            hc_gate: GpuBuf::alloc(ctx, b * cfg.hc_mult * cfg.dim * 4)?,
            cur: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            cur_q8: GpuBuf::alloc(ctx, b * (cfg.dim / 32) * q8)?,
            blk_out: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            qkvz: GpuBuf::alloc(ctx, b * 12288 * 4)?,
            ba: GpuBuf::alloc(ctx, b * 2 * cfg.ssm_dt_rank * 4)?,
            conv_out: GpuBuf::alloc(ctx, b * 8192 * 4)?,
            gdn_out: GpuBuf::alloc(ctx, b * cfg.ssm_d_inner * 4)?,
            gdn_q8: GpuBuf::alloc(ctx, b * (cfg.ssm_d_inner / 32) * q8)?,
            attn_k: GpuBuf::alloc(ctx, b * cfg.n_kv_heads * cfg.head_dim * 4)?,
            attn_v: GpuBuf::alloc(ctx, b * cfg.n_kv_heads * cfg.head_dim * 4)?,
            ple_emb: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            ple_key_out: GpuBuf::alloc(ctx, b * cfg.hc_mult * cfg.dim * 4)?,
            ple_val_out: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            ple_gated: GpuBuf::alloc(ctx, b * cfg.hc_mult * cfg.dim * 4)?,
            ple_normed: GpuBuf::alloc(ctx, b * cfg.hc_mult * cfg.dim * 4)?,
            shexp_g: GpuBuf::alloc(ctx, b * cfg.shexp_ffn_dim * 4)?,
            shexp_u: GpuBuf::alloc(ctx, b * cfg.shexp_ffn_dim * 4)?,
            shexp_q8: GpuBuf::alloc(ctx, b * (cfg.shexp_ffn_dim / 32) * q8)?,
            shexp_out: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            router: GpuBuf::alloc(ctx, b * cfg.n_experts * 4)?,
            shadow_router: GpuBuf::alloc(ctx, b * cfg.n_experts * 4)?,
            moe_gate_b: GpuBuf::alloc(ctx, 16 * cfg.expert_ffn_dim * 4)?,
            moe_up_b: GpuBuf::alloc(ctx, 16 * cfg.expert_ffn_dim * 4)?,
            moe_mid_q8: GpuBuf::alloc(ctx, 16 * (cfg.expert_ffn_dim / 32) * q8)?,
            moe_delta: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            logits: GpuBuf::alloc(ctx, b * cfg.vocab_size * 4)?,
            argmax_out: GpuBuf::alloc(ctx, b * 4)?,
            argmax_prob: GpuBuf::alloc(ctx, b * 4)?,
            d_pos: GpuBuf::alloc(ctx, 16)?,
            p0_sink: GpuBuf::alloc(ctx, 256)?,
            h_emb: PinnedBuf::alloc(ctx, b * cfg.dim * 4)?,
            h_ple_emb: PinnedBuf::alloc(ctx, b * cfg.dim * 4)?,
            h_router: PinnedBuf::alloc(ctx, b * cfg.n_experts * 4)?,
            h_shadow_router: PinnedBuf::alloc(ctx, b * cfg.n_experts * 4)?,
            h_cur: PinnedBuf::alloc(ctx, b * cfg.dim * 4)?,
            h_moe_delta: MappedPinnedBuf::alloc(ctx, b * cfg.dim * 4)?,
            h_moe_delta_flag,
            h_sync_flag,
            h_sync_target,
            h_moe_ctrl: [
                MappedPinnedBuf::alloc(ctx, ctrl_sz)?,
                MappedPinnedBuf::alloc(ctx, ctrl_sz)?,
            ],
            h_logits: PinnedBuf::alloc(ctx, b * cfg.vocab_size * 4)?,
            h_argmax: PinnedBuf::alloc(ctx, b * 4)?,
            h_argmax_prob: PinnedBuf::alloc(ctx, b * 4)?,
            h_pos: PinnedBuf::alloc(ctx, 64)?,
        })
    }

    fn free_with(&mut self, ctx: &CudaContext) {
        for g in [
            &mut self.res_hc, &mut self.h_nextn, &mut self.pending_h, &mut self.mtp_res_hc,
            &mut self.mtp_eh_q8, &mut self.hc_xn, &mut self.hc_xn_q8, &mut self.hc_lo_inj,
            &mut self.hc_lo_q8, &mut self.hc_inject, &mut self.hc_gate, &mut self.cur,
            &mut self.cur_q8, &mut self.blk_out, &mut self.qkvz, &mut self.ba,
            &mut self.conv_out, &mut self.gdn_out, &mut self.gdn_q8, &mut self.attn_k,
            &mut self.attn_v, &mut self.ple_emb, &mut self.ple_key_out, &mut self.ple_val_out,
            &mut self.ple_gated, &mut self.ple_normed, &mut self.shexp_g, &mut self.shexp_u,
            &mut self.shexp_q8, &mut self.shexp_out, &mut self.router, &mut self.shadow_router,
            &mut self.moe_gate_b, &mut self.moe_up_b, &mut self.moe_mid_q8, &mut self.moe_delta,
            &mut self.logits, &mut self.argmax_out, &mut self.argmax_prob, &mut self.d_pos, &mut self.p0_sink,
        ] {
            g.free_with(ctx);
        }
        for p in [
            &mut self.h_emb, &mut self.h_ple_emb, &mut self.h_router, &mut self.h_shadow_router,
            &mut self.h_cur, &mut self.h_logits, &mut self.h_argmax,
            &mut self.h_argmax_prob, &mut self.h_pos,
        ] {
            p.free_with(ctx);
        }
        self.h_moe_delta.free_with(ctx);
        self.h_moe_delta_flag.free_with(ctx);
        self.h_sync_flag.free_with(ctx);
        self.h_sync_target.free_with(ctx);
        self.h_moe_ctrl[0].free_with(ctx);
        self.h_moe_ctrl[1].free_with(ctx);
    }
}

pub struct Qwen4Model {
    pub gguf: GgufFile,
    pub cfg: Qwen4Config,
    pub tokenizer: Tokenizer,
    pub cuda: Arc<CudaContext>,
    pub kernels: Arc<GpuKernels>,
    pub cpu_pool: Arc<CpuPool>,

    tok_emb_info: TensorInfo,
    tok_emb_reader: DirectNvmeReader,
    tok_emb_cache: HashMap<u32, Vec<f32>>,
    tok_emb_raw_buf: Vec<u8>,

    ple_weights: Option<PleWeights>,
    ple_store: Option<PleStore>,

    layers: Vec<Qwen4Layer>,
    output_hc: HcWeights,
    lm_head: GpuWeight,

    gdn_states: Vec<GdnStateSlot>,
    attn_k_caches: Vec<GpuBuf>,
    attn_v_caches: Vec<GpuBuf>,
    pub kv_pos: usize,
    pub max_seq: usize,
    tok_history: Vec<u32>,

    mtp: Option<Qwen4MtpBlock>,
    dflash: Option<DFlash2Drafter>,

    vram_exp_cache: VramExpertCache,
    ram_exp_cache: RamExpertCache,
    nvme_reader: DirectNvmeReader,
    pending_demote: Option<(usize, ExpertKey, ExpertDiskLoc)>,
    pending_prefetch: Option<(usize, Vec<(ExpertKey, usize, [u16; 3])>)>,
    shadow_prefetch_en: bool,
    trunk_vram_bytes_per_tok: u64,
    p0_iters_per_ms: f64,

    scratch: Qwen4Scratch,
    cpu_q8_x: Vec<Vec<CpuQ8Block>>,
    cpu_q8_mid: Vec<Vec<CpuQ8Block>>,
    cpu_gate: Vec<f32>,
    // CUDA Graphs + Zero-Trap Spin Sync: collapses ~1,300 WDDM calls/tok -> 41+40+40+1 cuGraphLaunch!
    sync_seq: u32,
    moe_ctrl_slot: usize,
    trunk_graphs: HashMap<(usize, usize, bool), CuGraphExec>, // (layer, b_cnt, commit)
    head_graphs: HashMap<(usize, bool), CuGraphExec>,         // (b_cnt, greedy_gpu_only)
    moe_indirect_graphs: HashMap<(GgmlType, GgmlType, usize, usize, usize), CuGraphExec>, // (g_ty, d_ty, b_cnt, max_jobs, slot)
    commit_graphs: HashMap<usize, CuGraphExec>,               // (n_keep)
    mtp_pre_graphs: HashMap<(usize, bool), CuGraphExec>,      // (b_cnt, use_mtp_res_as_h_in)
    mtp_post_graphs: HashMap<(usize, bool), CuGraphExec>,     // (b_cnt, compute_logits)
    mtp_kv_only_graphs: HashMap<usize, CuGraphExec>,          // (b_cnt) — 0.08ms async KV-only catchup (0 MoE/0 NVMe!)
}

fn auto_find_ple_split2(part1_path: &Path, explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let fname = part1_path.file_name()?.to_string_lossy();
    let split2_name = if fname.contains("-00001-of-00002") {
        fname.replace("-00001-of-00002", "-00002-of-00002")
    } else {
        return None;
    };
    let mut candidates = Vec::new();
    if let Some(parent) = part1_path.parent() {
        candidates.push(parent.join(&split2_name));
    }
    candidates.push(PathBuf::from(r"F:\llm_models").join(&split2_name));
    candidates.push(PathBuf::from(r"D:\llm_models").join(&split2_name));
    candidates.into_iter().find(|p| p.exists())
}

fn load_weight_direct(
    ctx: &CudaContext,
    reader: &mut DirectNvmeReader,
    stage: &mut AlignedLoadBuf,
    g: &GgufFile,
    name: &str,
) -> Result<GpuWeight, String> {
    let info = g.tensor(name)?;
    let cols = info.dims[0] as usize;
    let rows = if info.dims.len() >= 2 { info.dims[1] as usize } else { 1 };
    let buf = reader.stream_file_to_gpu(ctx, info.file_offset, info.nbytes, stage)?;
    Ok(GpuWeight { buf, ty: info.ggml_type, rows, cols })
}

fn load_f32_direct(
    ctx: &CudaContext,
    reader: &mut DirectNvmeReader,
    stage: &mut AlignedLoadBuf,
    g: &GgufFile,
    name: &str,
) -> Result<GpuBuf, String> {
    let info = g.tensor(name)?;
    if info.ggml_type == GgmlType::F32 {
        reader.stream_file_to_gpu(ctx, info.file_offset, info.nbytes, stage)
    } else {
        let mut raw = vec![0u8; info.nbytes];
        let mut req = [DirectReadReq { file_offset: info.file_offset, dst: &mut raw }];
        reader.read_batch(&mut req)?;
        let n: usize = info.dims.iter().map(|&d| d as usize).product();
        let mut f32_buf = vec![0.0f32; n];
        dequantize_row(info.ggml_type, &raw, &mut f32_buf);
        GpuBuf::from_f32(ctx, &f32_buf)
    }
}

fn load_hc_direct(
    ctx: &CudaContext,
    reader: &mut DirectNvmeReader,
    stage: &mut AlignedLoadBuf,
    g: &GgufFile,
    norm_name: &str,
    down_name: &str,
    up_name: &str,
) -> Result<HcWeights, String> {
    Ok(HcWeights {
        norm: load_f32_direct(ctx, reader, stage, g, norm_name)?,
        down_inject: load_weight_direct(ctx, reader, stage, g, down_name)?,
        up: load_weight_direct(ctx, reader, stage, g, up_name)?,
    })
}

fn build_expert_locs(g: &GgufFile, il: usize, n_exp: usize) -> Result<(GgmlType, GgmlType, GgmlType, Vec<ExpertDiskLoc>), String> {
    let g_info = g.tensor(&format!("blk.{il}.ffn_gate_exps.weight"))?;
    let u_info = g.tensor(&format!("blk.{il}.ffn_up_exps.weight"))?;
    let d_info = g.tensor(&format!("blk.{il}.ffn_down_exps.weight"))?;
    let g_eb = g_info.nbytes / n_exp;
    let u_eb = u_info.nbytes / n_exp;
    let d_eb = d_info.nbytes / n_exp;
    let mut locs = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        locs.push(ExpertDiskLoc {
            gate_off: g_info.file_offset + (e * g_eb) as u64,
            up_off: u_info.file_offset + (e * u_eb) as u64,
            down_off: d_info.file_offset + (e * d_eb) as u64,
            gate_bytes: g_eb,
            up_bytes: u_eb,
            down_bytes: d_eb,
        });
    }
    Ok((g_info.ggml_type, u_info.ggml_type, d_info.ggml_type, locs))
}

impl Qwen4Model {
    pub fn load<P: AsRef<Path>>(
        path: P,
        ple_override: Option<&str>,
        dflash_path: Option<&str>,
        load_mtp: bool,
        cuda: Arc<CudaContext>,
        kernels: Arc<GpuKernels>,
        opts: &LoadOptions,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(&path)?;
        let cfg = Qwen4Config::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let (free_vram, total_vram) = cuda.mem_info()?;
        let vram_budget = if opts.vram_budget_mb > 0 {
            opts.vram_budget_mb * 1024 * 1024
        } else {
            free_vram.saturating_sub(220 * 1024 * 1024)
        };
        let (avail_ram, total_ram) = get_system_ram_bytes();
        let ram_budget = if opts.ram_cache_mb > 0 {
            let req = opts.ram_cache_mb * 1024 * 1024;
            let hard_cap = (avail_ram as usize)
                .saturating_sub(1024 * 1024 * 1024)
                .max(256 * 1024 * 1024);
            req.min(hard_cap)
        } else {
            // Safe zero-OOM / zero-swap budget: leave >= 1.5 GiB free on <=20 GiB laptops, >= 2.0 GiB on >=24 GiB PCs.
            // Scales automatically on 32 GB / 64 GB / 128 GB desktops (RamExpertCache caps naturally to model experts).
            let safe_headroom: u64 = if total_ram >= 24 * 1024 * 1024 * 1024 {
                2048 * 1024 * 1024
            } else {
                1536 * 1024 * 1024
            };
            avail_ram.saturating_sub(safe_headroom).max(512 * 1024 * 1024) as usize
        };
        let cpu_threads = if opts.cpu_threads > 0 {
            opts.cpu_threads
        } else {
            let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(6);
            (logical / 2).clamp(2, 16)
        };
        let cpu_pool = Arc::new(CpuPool::new(cpu_threads));
        let max_seq = opts.max_ctx.min(2048); // <=2048 keeps QSA exact full-attention without indexer overhead!
        let max_batch = opts.max_batch.clamp(8, 16);

        eprintln!(
            "[load] {} | arch=Qwen4Moe (qwen4exp) | L={} (+{} MTP) D={} HC={} H={}/{} HD={} RoPE={} V={} | MoE={}x{} effn={} | ctx={}",
            path.as_ref().file_name().unwrap_or_default().to_string_lossy(),
            cfg.n_layers,
            if cfg.has_mtp { 1 } else { 0 },
            cfg.dim,
            cfg.hc_mult,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.rope_dim,
            cfg.vocab_size,
            cfg.n_experts,
            cfg.n_experts_used,
            cfg.expert_ffn_dim,
            max_seq,
        );
        eprintln!(
            "[mem]  GPU {} ({}/{} MiB free, budget {} MiB) | RAM ({:.1}/{:.1} GiB avail, cache {} MiB) | CPU {}T",
            cuda.device_name,
            free_vram / (1024 * 1024),
            total_vram / (1024 * 1024),
            vram_budget / (1024 * 1024),
            avail_ram as f64 / (1024.0 * 1024.0 * 1024.0),
            total_ram as f64 / (1024.0 * 1024.0 * 1024.0),
            ram_budget / (1024 * 1024),
            cpu_threads,
        );

        let mut load_reader = DirectNvmeReader::open(path.as_ref(), 4096)?;
        let mut stage = AlignedLoadBuf::new(16 * 1024 * 1024)?;

        let tok_emb_info = gguf.tensor("token_embd.weight")?.clone();
        let tok_row_bytes = tok_emb_info.ggml_type.row_bytes(cfg.dim);
        let tok_emb_reader = DirectNvmeReader::open(path.as_ref(), 4096)?;

        // Open Split 2 Engram if available
        let ple_store = if cfg.ple_layer.is_some() {
            if let Some(s2) = auto_find_ple_split2(path.as_ref(), ple_override) {
                eprintln!("[ple]  SSD-Direct Engram Split 2: {} (0 MiB VRAM, 0 MiB RAM!)", s2.display());
                Some(PleStore::open(&s2)?)
            } else {
                eprintln!("[ple]  WARNING: Split 2 Engram file (*-00002-of-00002.gguf) not found — PLE embeddings will be zero!");
                None
            }
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut gdn_states = Vec::new();
        let mut attn_k_caches = Vec::new();
        let mut attn_v_caches = Vec::new();
        let mut ple_weights = None;
        let mut trunk_vram_bytes: u64 = 0;

        let mut max_g_bytes = 0usize;
        let mut max_u_bytes = 0usize;
        let mut max_d_bytes = 0usize;

        for il in 0..cfg.n_layers {
            if cfg.ple_layer == Some(il) {
                let pk = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ple_key.weight"))?;
                let pv = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ple_value.weight"))?;
                let nk = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ple_norm_key.weight"))?;
                let nq = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ple_norm_query.weight"))?;
                let nc = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ple_norm_conv.weight"))?;
                let cw = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ple_conv1d.weight"))?;
                trunk_vram_bytes += (pk.buf.bytes + pv.buf.bytes + nk.bytes + nq.bytes + nc.bytes + cw.bytes) as u64;
                let hc_dim = cfg.hc_mult * cfg.dim;
                let hist = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size; // 9
                let state = GpuBuf::alloc(&cuda, hist * hc_dim * 4)?;
                let pending = GpuBuf::alloc(&cuda, (hist + max_batch) * hc_dim * 4)?;
                cuda.memset_zero(state.ptr, state.bytes)?;
                ple_weights = Some(PleWeights {
                    key: pk, value: pv, norm_key: nk, norm_query: nq, norm_conv: nc, conv1d_f32: cw, state, pending,
                });
            }

            let hc_attn = load_hc_direct(
                &cuda, &mut load_reader, &mut stage, &gguf,
                &format!("blk.{il}.hc_attn_norm.weight"),
                &format!("blk.{il}.hc_attn_down_inject.weight"),
                &format!("blk.{il}.hc_attn_up.weight"),
            )?;
            let hc_ffn = load_hc_direct(
                &cuda, &mut load_reader, &mut stage, &gguf,
                &format!("blk.{il}.hc_ffn_norm.weight"),
                &format!("blk.{il}.hc_ffn_down_inject.weight"),
                &format!("blk.{il}.hc_ffn_up.weight"),
            )?;
            trunk_vram_bytes += (hc_attn.norm.bytes + hc_attn.down_inject.buf.bytes + hc_attn.up.buf.bytes
                + hc_ffn.norm.bytes + hc_ffn.down_inject.buf.bytes + hc_ffn.up.buf.bytes) as u64;

            let mixer = if cfg.is_recurrent[il] {
                let gdn_idx = gdn_states.len();
                let qkv_gate = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_qkv_gate.weight"))?;
                let beta_alpha = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_beta_alpha.weight"))?;
                let conv1d = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_conv1d.weight"))?;
                let ssm_dt = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_dt.bias"))?;
                let ssm_a = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_a"))?;
                let ssm_norm = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_norm.weight"))?;
                let ssm_out = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_out.weight"))?;
                trunk_vram_bytes += (qkv_gate.buf.bytes + beta_alpha.buf.bytes + conv1d.bytes + ssm_out.buf.bytes) as u64;

                let s_state = GpuBuf::alloc(&cuda, cfg.ssm_dt_rank * cfg.ssm_d_state * cfg.ssm_d_state * 4)?;
                let conv = GpuBuf::alloc(&cuda, (cfg.ssm_conv_kernel - 1) * 8192 * 4)?;
                let conv_pend = GpuBuf::alloc(&cuda, (cfg.ssm_conv_kernel - 1 + max_batch) * 8192 * 4)?;
                let pend_k = GpuBuf::alloc(&cuda, max_batch * cfg.ssm_n_group * cfg.ssm_d_state * 4)?;
                let pend_v = GpuBuf::alloc(&cuda, max_batch * cfg.ssm_dt_rank * cfg.ssm_d_state * 4)?;
                let pend_gb = GpuBuf::alloc(&cuda, max_batch * 2 * cfg.ssm_dt_rank * 4)?;
                cuda.memset_zero(s_state.ptr, s_state.bytes)?;
                cuda.memset_zero(conv.ptr, conv.bytes)?;
                gdn_states.push(GdnStateSlot { s_state, conv, conv_pend, pend_k, pend_v, pend_gb });

                MixerWeights::Gdn { gdn_idx, qkv_gate, beta_alpha, conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out }
            } else {
                let attn_idx = attn_k_caches.len();
                let wq = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_q.weight"))?;
                let wk = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_k.weight"))?;
                let wv = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_v.weight"))?;
                let wo = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_output.weight"))?;
                let q_norm = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_q_norm.weight"))?;
                let k_norm = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_k_norm.weight"))?;
                trunk_vram_bytes += (wq.buf.bytes + wk.buf.bytes + wv.buf.bytes + wo.buf.bytes) as u64;

                let kv_bytes = max_seq * cfg.n_kv_heads * cfg.head_dim * 2;
                let kc = GpuBuf::alloc(&cuda, kv_bytes)?;
                let vc = GpuBuf::alloc(&cuda, kv_bytes)?;
                cuda.memset_zero(kc.ptr, kc.bytes)?;
                cuda.memset_zero(vc.ptr, vc.bytes)?;
                attn_k_caches.push(kc);
                attn_v_caches.push(vc);

                MixerWeights::FullAttn { attn_idx, wq, wk, wv, wo, q_norm, k_norm }
            };

            let router = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_gate_inp.weight"))?;
            let shexp_gate_inp = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
            let shexp_gate = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_gate_shexp.weight"))?;
            let shexp_up = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_up_shexp.weight"))?;
            let shexp_down = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_down_shexp.weight"))?;
            trunk_vram_bytes += (router.buf.bytes + shexp_gate.buf.bytes + shexp_up.buf.bytes + shexp_down.buf.bytes) as u64;

            let (g_ty, u_ty, d_ty, locs) = build_expert_locs(&gguf, il, cfg.n_experts)?;
            max_g_bytes = max_g_bytes.max(locs[0].gate_bytes);
            max_u_bytes = max_u_bytes.max(locs[0].up_bytes);
            max_d_bytes = max_d_bytes.max(locs[0].down_bytes);

            layers.push(Qwen4Layer {
                hc_attn,
                mixer,
                hc_ffn,
                router,
                shexp_gate_inp,
                shexp_gate,
                shexp_up,
                shexp_down,
                moe_gate_ty: g_ty,
                moe_up_ty: u_ty,
                moe_down_ty: d_ty,
                moe_expert_locs: locs,
            });
        }

        let output_hc = load_hc_direct(
            &cuda, &mut load_reader, &mut stage, &gguf,
            "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
        )?;
        let lm_head = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, "output.weight")?;
        trunk_vram_bytes += (output_hc.norm.bytes + output_hc.down_inject.buf.bytes + output_hc.up.buf.bytes + lm_head.buf.bytes) as u64;

        let scratch = Qwen4Scratch::alloc(&cuda, &cfg, max_batch)?;
        cuda.memset_zero(scratch.pending_h.ptr, scratch.pending_h.bytes)?;

        // Optional DFlash2 parallel block-diffusion drafter (only ~157 MiB VRAM; skips blk.40 MTP to save +54 MiB VRAM!)
        let dflash = if let Some(dp) = dflash_path {
            Some(DFlash2Drafter::load(Path::new(dp), Arc::clone(&cuda), Arc::clone(&kernels), max_seq, max_batch)?)
        } else {
            None
        };

        // Load built-in MTP block (blk.40, only ~54 MiB VRAM + dedicated ~256 MiB RAM cache for Q8_0 experts!)
        // ONLY loaded when `--spec mtp` is active so `--spec none` / `--spec dflash2` reclaim +54 MiB VRAM & +243 MiB RAM!
        let mut mtp_ram_reserved = 0usize;
        let mtp = if load_mtp && dflash.is_none() && cfg.has_mtp && cuda.allocated_bytes() + 80 * 1024 * 1024 < vram_budget {
            let il = cfg.n_layers;
            let eh_proj = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.nextn.eh_proj.weight"))?;
            let enorm = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.nextn.enorm.weight"))?;
            let hnorm = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.nextn.hnorm.weight"))?;
            let hc_head = load_hc_direct(
                &cuda, &mut load_reader, &mut stage, &gguf,
                &format!("blk.{il}.nextn.hc_head_norm.weight"),
                &format!("blk.{il}.nextn.hc_head_down.weight"),
                &format!("blk.{il}.nextn.hc_head_up.weight"),
            )?;
            let hc_attn = load_hc_direct(
                &cuda, &mut load_reader, &mut stage, &gguf,
                &format!("blk.{il}.hc_attn_norm.weight"),
                &format!("blk.{il}.hc_attn_down_inject.weight"),
                &format!("blk.{il}.hc_attn_up.weight"),
            )?;
            let hc_ffn = load_hc_direct(
                &cuda, &mut load_reader, &mut stage, &gguf,
                &format!("blk.{il}.hc_ffn_norm.weight"),
                &format!("blk.{il}.hc_ffn_down_inject.weight"),
                &format!("blk.{il}.hc_ffn_up.weight"),
            )?;
            let wq = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_q.weight"))?;
            let wk = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_k.weight"))?;
            let wv = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_v.weight"))?;
            let wo = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_output.weight"))?;
            let q_norm = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_q_norm.weight"))?;
            let k_norm = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_k_norm.weight"))?;
            let router = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_gate_inp.weight"))?;
            let shexp_gate_inp = load_f32_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
            let shexp_gate = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_gate_shexp.weight"))?;
            let shexp_up = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_up_shexp.weight"))?;
            let shexp_down = load_weight_direct(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_down_shexp.weight"))?;
            let (g_ty, u_ty, d_ty, locs) = build_expert_locs(&gguf, il, cfg.n_experts)?;

            let kv_bytes = max_seq * cfg.n_kv_heads * cfg.head_dim * 2;
            let k_cache = GpuBuf::alloc(&cuda, kv_bytes)?;
            let v_cache = GpuBuf::alloc(&cuda, kv_bytes)?;
            cuda.memset_zero(k_cache.ptr, k_cache.bytes)?;
            cuda.memset_zero(v_cache.ptr, v_cache.bytes)?;

            let mtp_ram_budget = (ram_budget / 12).clamp(128 * 1024 * 1024, 320 * 1024 * 1024);
            let mtp_ram_cache = RamExpertCache::new(
                mtp_ram_budget,
                locs[0].gate_bytes,
                locs[0].up_bytes,
                locs[0].down_bytes,
                cfg.n_experts,
            )?;
            mtp_ram_reserved = mtp_ram_cache.total_bytes();
            let mtp_nvme = DirectNvmeReader::open(path.as_ref(), 0)?;
            eprintln!(
                "[mtp]  Loaded built-in blk.{} MTP head (~54 MiB VRAM + {} RAM expert slots = {:.1} MiB)",
                il,
                mtp_ram_cache.capacity_slots(),
                mtp_ram_reserved as f64 / 1048576.0,
            );
            Some(Qwen4MtpBlock {
                eh_proj,
                enorm,
                hnorm,
                hc_head,
                layer: Qwen4Layer {
                    hc_attn,
                    mixer: MixerWeights::FullAttn { attn_idx: 0, wq, wk, wv, wo, q_norm, k_norm },
                    hc_ffn,
                    router,
                    shexp_gate_inp,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                    moe_gate_ty: g_ty,
                    moe_up_ty: u_ty,
                    moe_down_ty: d_ty,
                    moe_expert_locs: locs,
                },
                k_cache,
                v_cache,
                kv_pos: 0,
                ram_cache: mtp_ram_cache,
                nvme_reader: mtp_nvme,
            })
        } else {
            None
        };

        // Remaining safe VRAM -> Tier 0 Hot-Expert Cache for blk.0..39 (tight 2.46 MiB stride!)
        // Re-check live free VRAM so desktop/browser WDDM VRAM jitter never triggers cuMemAlloc OOM.
        let used_vram = cuda.allocated_bytes();
        let live_free = cuda.mem_info().map(|(f, _)| f.saturating_sub(180 * 1024 * 1024)).unwrap_or(usize::MAX);
        let rem_vram = vram_budget.saturating_sub(used_vram).min(live_free);
        let vram_exp_cache = VramExpertCache::new(
            &cuda,
            rem_vram,
            max_g_bytes,
            max_u_bytes,
            max_d_bytes,
            cfg.n_layers,
            cfg.n_experts,
        )?;
        let total_exps = cfg.n_layers * cfg.n_experts;
        let main_ram_budget = ram_budget.saturating_sub(mtp_ram_reserved).max(512 * 1024 * 1024);
        let ram_exp_cache = RamExpertCache::new(
            main_ram_budget,
            max_g_bytes,
            max_u_bytes,
            max_d_bytes,
            total_exps,
        )?;
        let nvme_reader = DirectNvmeReader::open(path.as_ref(), 0)?;

        let residency = (vram_exp_cache.num_slots + ram_exp_cache.capacity_slots()) as f64 / total_exps as f64;
        let shadow_prefetch_en = residency < 0.55;
        eprintln!(
            "[moe]  Trunk Expert max {:.2} MiB | Tier0 VRAM slots: {} ({:.0} MiB, {:.1}% of {}) | Tier1 RAM slots: {} ({:.0} MiB, {:.1}%) | ShadowPF={}",
            (max_g_bytes + max_u_bytes + max_d_bytes) as f64 / 1048576.0,
            vram_exp_cache.num_slots,
            vram_exp_cache.pool_bytes as f64 / 1048576.0,
            100.0 * vram_exp_cache.num_slots as f64 / total_exps as f64,
            total_exps,
            ram_exp_cache.capacity_slots(),
            ram_exp_cache.total_bytes() as f64 / 1048576.0,
            100.0 * ram_exp_cache.capacity_slots() as f64 / total_exps as f64,
            shadow_prefetch_en,
        );
        eprintln!(
            "[load] Ready in {:.2}s | VRAM allocated: {:.1} MiB | Trunk: {:.1} MB/tok",
            dur_s(t0.elapsed()),
            cuda.allocated_bytes() as f64 / 1048576.0,
            trunk_vram_bytes as f64 / 1e6,
        );

        let max_mids = max_batch * cfg.n_experts_used;
        let cpu_q8_x = vec![vec![CpuQ8Block::default(); cfg.dim / 32]; max_batch];
        let cpu_q8_mid = vec![vec![CpuQ8Block::default(); cfg.expert_ffn_dim / 32]; max_mids];
        let cpu_gate = vec![0.0f32; max_mids * cfg.expert_ffn_dim];

        // Auto-calibrate P0 keepalive speed on live GPU power state (AC vs Battery) so keepalive NEVER overshoots!
        let p0_blocks = (cuda.sm_count as u32).clamp(4, 20);
        let _ = kernels.p0_keepalive(&cuda, scratch.p0_sink.ptr, 20_000, p0_blocks, cuda.compute_stream);
        let _ = cuda.sync_stream(cuda.compute_stream);
        let t_cal = Instant::now();
        let cal_iters = 60_000i32;
        let _ = kernels.p0_keepalive(&cuda, scratch.p0_sink.ptr, cal_iters, p0_blocks, cuda.compute_stream);
        let _ = cuda.sync_stream(cuda.compute_stream);
        let cal_ms = (dur_s(t_cal.elapsed()) * 1000.0).max(0.25);
        let p0_iters_per_ms = (cal_iters as f64 / cal_ms).clamp(15_000.0, 90_000.0);

        Ok(Self {
            gguf,
            cfg,
            tokenizer,
            cuda,
            kernels,
            cpu_pool,
            tok_emb_info,
            tok_emb_reader,
            tok_emb_cache: HashMap::with_capacity(2048),
            tok_emb_raw_buf: vec![0u8; tok_row_bytes],
            ple_weights,
            ple_store,
            layers,
            output_hc,
            lm_head,
            gdn_states,
            attn_k_caches,
            attn_v_caches,
            kv_pos: 0,
            max_seq,
            tok_history: Vec::with_capacity(max_seq),
            mtp,
            dflash,
            vram_exp_cache,
            ram_exp_cache,
            nvme_reader,
            pending_demote: None,
            pending_prefetch: None,
            shadow_prefetch_en,
            trunk_vram_bytes_per_tok: trunk_vram_bytes,
            p0_iters_per_ms,
            scratch,
            cpu_q8_x,
            cpu_q8_mid,
            cpu_gate,
            sync_seq: 0,
            moe_ctrl_slot: 0,
            trunk_graphs: HashMap::new(),
            head_graphs: HashMap::new(),
            moe_indirect_graphs: HashMap::new(),
            commit_graphs: HashMap::new(),
            mtp_pre_graphs: HashMap::new(),
            mtp_post_graphs: HashMap::new(),
            mtp_kv_only_graphs: HashMap::new(),
        })
    }

    pub fn reset_cache(&mut self) -> Result<(), String> {
        let _ = self.finish_pending_prefetch(&[], None, false);
        let _ = self.flush_pending_demote();
        self.kv_pos = 0;
        self.tok_history.clear();
        for g in &self.gdn_states {
            self.cuda.memset_zero(g.s_state.ptr, g.s_state.bytes)?;
            self.cuda.memset_zero(g.conv.ptr, g.conv.bytes)?;
        }
        if let Some(ref pw) = self.ple_weights {
            self.cuda.memset_zero(pw.state.ptr, pw.state.bytes)?;
        }
        self.cuda.memset_zero(self.scratch.pending_h.ptr, self.scratch.pending_h.bytes)?;
        if let Some(ref mut m) = self.mtp {
            m.kv_pos = 0;
        }
        if let Some(ref mut df) = self.dflash {
            df.reset();
        }
        Ok(())
    }

    fn fetch_tok_embeds(&mut self, tokens: &[u32]) -> Result<(), String> {
        let dim = self.cfg.dim;
        let row_bytes = self.tok_emb_raw_buf.len();
        let base_off = self.tok_emb_info.file_offset;
        let ty = self.tok_emb_info.ggml_type;
        let h_emb = self.scratch.h_emb.as_f32_mut_slice();
        for (bi, &tid) in tokens.iter().enumerate() {
            if let Some(cached) = self.tok_emb_cache.get(&tid) {
                h_emb[bi * dim..(bi + 1) * dim].copy_from_slice(cached);
            } else {
                let off = base_off + (tid as u64) * (row_bytes as u64);
                let mut req = [DirectReadReq { file_offset: off, dst: &mut self.tok_emb_raw_buf }];
                self.tok_emb_reader.read_batch(&mut req)?;
                let mut dec = vec![0.0f32; dim];
                dequantize_row(ty, &self.tok_emb_raw_buf, &mut dec);
                h_emb[bi * dim..(bi + 1) * dim].copy_from_slice(&dec);
                if self.tok_emb_cache.len() > 4096 {
                    self.tok_emb_cache.clear();
                }
                self.tok_emb_cache.insert(tid, dec);
            }
        }
        Ok(())
    }

    /// Run HC mix: res_hc [B, HC, D] -> cur [B, D], cur_q8 [B, D/32], optional inject [B, HC]
    fn launch_hc_mix(
        &self,
        res_hc_ptr: CuDevicePtr,
        hc_w: &HcWeights,
        has_inject: bool,
        out_cur_f32: CuDevicePtr,
        out_cur_q8: CuDevicePtr,
        b_cnt: i32,
    ) -> Result<(), String> {
        let stream = self.cuda.compute_stream;
        let d = self.cfg.dim as i32;
        let hc = self.cfg.hc_mult as i32;
        let hc_dim = d * hc;
        let hc_lr = self.cfg.hc_low_rank as i32;
        let down_rows = if has_inject { hc_lr + hc } else { hc_lr };

        self.kernels.q4_hc_pre_norm_q8_1(
            &self.cuda, res_hc_ptr, hc_w.norm.ptr, self.scratch.hc_xn.ptr, self.scratch.hc_xn_q8.ptr,
            d, hc, self.cfg.rms_eps, b_cnt, stream,
        )?;
        self.kernels.gemv(
            &self.cuda, hc_w.down_inject.ty, hc_w.down_inject.buf.ptr,
            self.scratch.hc_xn.ptr, self.scratch.hc_xn_q8.ptr, self.scratch.hc_lo_inj.ptr,
            0, down_rows, hc_dim, b_cnt, false, stream,
        )?;
        self.kernels.q4_hc_split_silu_q8_1(
            &self.cuda, self.scratch.hc_lo_inj.ptr, self.scratch.hc_lo_q8.ptr,
            if has_inject { self.scratch.hc_inject.ptr } else { 0 },
            hc_lr, hc, has_inject, b_cnt, stream,
        )?;
        self.kernels.gemv(
            &self.cuda, hc_w.up.ty, hc_w.up.buf.ptr,
            0, self.scratch.hc_lo_q8.ptr, self.scratch.hc_gate.ptr,
            0, hc_dim, hc_lr, b_cnt, false, stream,
        )?;
        self.kernels.q4_hc_mix_q8_1(
            &self.cuda, self.scratch.hc_xn.ptr, self.scratch.hc_gate.ptr,
            out_cur_f32, out_cur_q8, d, hc, b_cnt, stream,
        )?;
        Ok(())
    }

    fn flush_pending_demote(&mut self) -> Result<(), String> {
        let Some((ram_slot, ev_key, ev_loc)) = self.pending_demote.take() else {
            return Ok(());
        };
        self.vram_exp_cache.sync_copy_stream(&self.cuda)?;
        let (dg, du, dd) = self.vram_exp_cache.demote_slices(ev_loc.gate_bytes, ev_loc.up_bytes, ev_loc.down_bytes);
        self.ram_exp_cache.commit_demoted_slot(ram_slot, ev_key, dg, du, dd);
        Ok(())
    }

    fn finish_pending_prefetch(
        &mut self,
        hit_keys: &[ExpertKey],
        stats: Option<&mut RunStats>,
        is_decode: bool,
    ) -> Result<(), String> {
        let Some((_, entries)) = self.pending_prefetch.take() else {
            return Ok(());
        };
        let t_w = Instant::now();
        let io_bytes = self.nvme_reader.finish_direct_wave()?;
        if is_decode {
            if let Some(st) = stats {
                st.t_nvme_io_s += dur_s(t_w.elapsed());
                st.nvme_bytes_read += io_bytes;
            }
        }
        for (key, slot, skips) in entries {
            if hit_keys.contains(&key) {
                self.ram_exp_cache.commit_prefetched_slot(slot, key, skips);
            } else {
                self.ram_exp_cache.discard_prefetched_slot(slot);
            }
        }
        Ok(())
    }

    fn arm_sync_target(&mut self) -> u32 {
        self.sync_seq = self.sync_seq.wrapping_add(1);
        if self.sync_seq == 0 {
            self.sync_seq = 1;
        }
        unsafe {
            std::ptr::write_volatile(self.scratch.h_sync_target.ptr as *mut u32, self.sync_seq);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        self.sync_seq
    }

    fn spin_wait_sync(&self, target: u32) -> Result<(), String> {
        let stream = self.cuda.compute_stream;
        if self.cuda.stream_kick(stream) {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            return Ok(());
        }
        let flag_ptr = self.scratch.h_sync_flag.ptr as *const u32;
        let mut spins = 0u32;
        loop {
            if unsafe { std::ptr::read_volatile(flag_ptr) } == target {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                return Ok(());
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins == 12_000 {
                return self.cuda.sync_stream(stream);
            }
        }
    }

    fn get_or_capture_moe_indirect_graph(
        &mut self,
        g_ty: GgmlType,
        d_ty: GgmlType,
        b_cnt: usize,
        max_jobs: usize,
        slot: usize,
    ) -> Result<CuGraphExec, String> {
        let key = (g_ty, d_ty, b_cnt, max_jobs, slot);
        if let Some(&exec) = self.moe_indirect_graphs.get(&key) {
            return Ok(exec);
        }
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim as i32;
        let effn = self.cfg.expert_ffn_dim as i32;
        let ctrl_dev = self.scratch.h_moe_ctrl[slot].dev_ptr;
        self.cuda.sync_stream(stream)?;
        self.cuda.stream_begin_capture(stream)?;
        let ok1 = self.kernels.moe_indirect_gate_up(
            &self.cuda, g_ty, ctrl_dev, self.scratch.cur_q8.ptr,
            self.scratch.moe_gate_b.ptr, self.scratch.moe_up_b.ptr,
            effn, dim, max_jobs as u32, stream,
        )?;
        self.kernels.swiglu_and_q8_1_indirect(
            &self.cuda, ctrl_dev, self.scratch.moe_gate_b.ptr, self.scratch.moe_up_b.ptr,
            self.scratch.moe_mid_q8.ptr, effn, max_jobs as u32, stream,
        )?;
        let ok2 = self.kernels.moe_indirect_down_add(
            &self.cuda, d_ty, ctrl_dev, self.scratch.moe_mid_q8.ptr,
            self.scratch.blk_out.ptr, dim, effn, b_cnt as u32, stream,
        )?;
        let g = self.cuda.stream_end_capture(stream)?;
        if !ok1 || !ok2 {
            return Err(format!("Unsupported Qwen4 indirect GPU MoE types {:?}/{:?}", g_ty, d_ty));
        }
        let exec = self.cuda.graph_instantiate(g)?;
        self.moe_indirect_graphs.insert(key, exec);
        Ok(exec)
    }

    #[inline]
    fn poke_p0_if_needed(&self, last_poke: &mut Instant) -> Result<(), String> {
        if last_poke.elapsed().as_secs_f64() >= 0.004 {
            let iters = ((0.60 * self.p0_iters_per_ms) as i32).clamp(10_000, 75_000);
            let p0_blocks = (self.cuda.sm_count as u32).clamp(4, 20);
            self.kernels.p0_keepalive(&self.cuda, self.scratch.p0_sink.ptr, iters, p0_blocks, self.cuda.compute_stream)?;
            let _ = self.cuda.stream_kick(self.cuda.compute_stream);
            *last_poke = Instant::now();
        }
        Ok(())
    }

    /// Submit a non-blocking zero-copy NVMe shadow-prefetch wave for up to `pf_k` (B=1) or `pf_k*2` (B>1)
    /// predicted cold experts of Layer `l + 1`, using the GPU-graphed shadow-router logits in `h_shadow_router`.
    /// Mispredictions are discarded back to scratch with ZERO warm RAM evictions!
    fn launch_shadow_prefetch_next(
        &mut self,
        l: usize,
        b_cnt: usize,
        protected_ram_slots: &[usize],
        stats: &mut RunStats,
    ) -> Result<(), String> {
        debug_assert!(self.pending_prefetch.is_none());
        let next_l = l + 1;
        if next_l >= self.cfg.n_layers || !self.shadow_prefetch_en {
            return Ok(());
        }
        let pf_k_env: Option<usize> = std::env::var("FERROUS_QWEN4_PFK")
            .ok()
            .and_then(|s| s.parse().ok());
        // On B > 1 speculative verify steps, cold misses already saturate QD=30 NVMe; default to 0 wasted
        // shadow prefetches unless explicitly requested via FERROUS_QWEN4_PFK!
        let pf_k = match pf_k_env {
            Some(v) => v.min(6),
            None => if b_cnt > 1 { 0 } else { 2 },
        };
        if pf_k == 0 {
            return Ok(());
        }
        let rcap = self.ram_exp_cache.capacity_slots();
        if rcap <= protected_ram_slots.len() + 8 {
            return Ok(());
        }
        let n_exp = self.cfg.n_experts;
        let top_k = self.cfg.n_experts_used;
        let conf_top = ((top_k + 1) / 2).max(1);
        let demote_key = self.pending_demote.map(|(_, ek, _)| ek);

        let shadow_all = self.scratch.h_shadow_router.as_f32_slice();
        let mut best_cold: Vec<(usize, f32)> = Vec::with_capacity(conf_top * b_cnt);
        let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(n_exp);
        for bi in 0..b_cnt {
            let shadow_vals = &shadow_all[bi * n_exp..(bi + 1) * n_exp];
            ranked.clear();
            for e in 0..n_exp {
                ranked.push((e, shadow_vals[e]));
            }
            ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for &(eid, sc) in ranked.iter().take(conf_top) {
                let key = ExpertKey { layer: next_l as u16, expert: eid as u16 };
                if self.vram_exp_cache.contains(key) || self.ram_exp_cache.contains(key) || demote_key == Some(key) {
                    continue;
                }
                if let Some(prev) = best_cold.iter_mut().find(|(id, _)| *id == eid) {
                    if sc > prev.1 { prev.1 = sc; }
                } else {
                    best_cold.push((eid, sc));
                }
            }
        }
        if best_cold.is_empty() {
            return Ok(());
        }
        if best_cold.len() > pf_k {
            best_cold.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            best_cold.truncate(pf_k);
        }
        let cold_eids: Vec<usize> = best_cold.into_iter().map(|(e, _)| e).collect();

        let t_sub = Instant::now();
        let mut slots: Vec<usize> = Vec::with_capacity(cold_eids.len());
        for _ in &cold_eids {
            let slot = self.ram_exp_cache.alloc_prefetch_slot_lfu(
                protected_ram_slots,
                &self.vram_exp_cache.hit_counts,
                n_exp,
            );
            slots.push(slot);
        }
        let mut raw_reqs: Vec<DirectReadRaw> = Vec::with_capacity(cold_eids.len() * 3);
        for (&eid, &slot) in cold_eids.iter().zip(slots.iter()) {
            let loc = self.layers[next_l].moe_expert_locs[eid];
            let (gp, gc, up, uc, dp, dc) = self.ram_exp_cache.slot_direct_raw_ptrs(slot);
            raw_reqs.push(DirectReadRaw { file_offset: loc.gate_off, raw_dst: gp, raw_cap: gc, exact_len: loc.gate_bytes });
            raw_reqs.push(DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes });
            raw_reqs.push(DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes });
        }
        let (n_sub, skips) = self.nvme_reader.submit_direct_wave(&raw_reqs)?;
        debug_assert_eq!(n_sub, raw_reqs.len());
        stats.t_nvme_io_s += dur_s(t_sub.elapsed());

        let mut items: Vec<(ExpertKey, usize, [u16; 3])> = Vec::with_capacity(cold_eids.len());
        for (i, (&eid, &slot)) in cold_eids.iter().zip(slots.iter()).enumerate() {
            items.push((
                ExpertKey { layer: next_l as u16, expert: eid as u16 },
                slot,
                [skips[i * 3], skips[i * 3 + 1], skips[i * 3 + 2]],
            ));
        }
        self.pending_prefetch = Some((next_l, items));
        Ok(())
    }

    /// Execute CPU subset of MoE experts (AVX-512 VNNI Q5_K / Q6_K / Q8_0) into `h_moe_delta`
    fn run_cpu_moe_jobs(
        cpu_pool: &CpuPool,
        ram_cache: &RamExpertCache,
        locs: &[ExpertDiskLoc],
        g_ty: GgmlType,
        u_ty: GgmlType,
        d_ty: GgmlType,
        dim: usize,
        effn: usize,
        b_cnt: usize,
        h_cur: &[f32],
        cpu_q8_x: &mut [Vec<CpuQ8Block>],
        cpu_q8_mid: &mut [Vec<CpuQ8Block>],
        cpu_gate: &mut [f32],
        h_delta: &mut [f32],
        subset: &[(usize, usize, Vec<(usize, f32)>)],
        zero_delta: bool,
    ) {
        if subset.is_empty() {
            return;
        }
        for bi in 0..b_cnt {
            quantize_f32_to_cpu_q8(&h_cur[bi * dim..(bi + 1) * dim], &mut cpu_q8_x[bi]);
        }
        let g_rb = g_ty.row_bytes(dim);
        let u_rb = u_ty.row_bytes(dim);
        let d_rb = d_ty.row_bytes(effn);
        let has_vnni = cpu_pool.has_vnni;

        struct Job<'a> {
            g: &'a [u8],
            u: &'a [u8],
            d: &'a [u8],
            routes: &'a [(usize, f32)],
            mid_base: usize,
        }
        let mut jobs: Vec<Job<'_>> = Vec::with_capacity(subset.len());
        let mut total_mids = 0usize;
        for (eid, slot, routes) in subset {
            let loc = locs[*eid];
            let (g, u, d) = ram_cache.slot_slices_sized(*slot, loc.gate_bytes, loc.up_bytes, loc.down_bytes);
            jobs.push(Job { g, u, d, routes: routes.as_slice(), mid_base: total_mids });
            total_mids += routes.len();
        }
        if total_mids > cpu_q8_mid.len() {
            return; // unreachable since max_mids = max_batch * n_experts_used
        }

        // Barrier 1: Gate + Up + SiLU
        let total_gu_rows = jobs.len() * effn;
        let gate_ptr = cpu_gate.as_mut_ptr() as usize;
        let q8x_ref: &[Vec<CpuQ8Block>] = cpu_q8_x;
        cpu_pool.parallel_for(|tid, nt| {
            let chunk = (total_gu_rows + nt - 1) / nt;
            let idx0 = tid * chunk;
            let idx1 = (idx0 + chunk).min(total_gu_rows);
            if idx0 >= idx1 { return; }
            let gate_base = gate_ptr as *mut f32;
            let mut g_tmp = [0.0f32; 16];
            let mut u_tmp = [0.0f32; 16];
            let mut xs_f32: [&[f32]; 16] = [&[]; 16];
            let mut xs_q8: [&[CpuQ8Block]; 16] = [&[]; 16];

            let mut cur = idx0;
            while cur < idx1 {
                let ji = cur / effn;
                let r_start = cur % effn;
                let r_end = (idx1 - ji * effn).min(effn);
                let job = &jobs[ji];
                let n_tok = job.routes.len();
                for (t, &(bi, _)) in job.routes.iter().enumerate() {
                    xs_f32[t] = &h_cur[bi * dim..(bi + 1) * dim];
                    xs_q8[t] = q8x_ref[bi].as_slice();
                }
                let xf = &xs_f32[..n_tok];
                let xq = &xs_q8[..n_tok];
                if n_tok == 1 && g_ty == u_ty {
                    for r in r_start..r_end {
                        let gw = &job.g[r * g_rb..(r + 1) * g_rb];
                        let uw = &job.u[r * u_rb..(r + 1) * u_rb];
                        let (gv, uv) = vec_dot_quant_2row_b1_dispatched(has_vnni, g_ty, gw, uw, xf[0], xq[0]);
                        let act = (gv / (1.0 + (-gv).exp())) * uv;
                        unsafe { *gate_base.add(job.mid_base * effn + r) = act; }
                    }
                } else {
                    for r in r_start..r_end {
                        let gw = &job.g[r * g_rb..(r + 1) * g_rb];
                        let uw = &job.u[r * u_rb..(r + 1) * u_rb];
                        vec_dot_quant_multi_dispatched(has_vnni, g_ty, gw, xf, xq, &mut g_tmp[..n_tok]);
                        vec_dot_quant_multi_dispatched(has_vnni, u_ty, uw, xf, xq, &mut u_tmp[..n_tok]);
                        for t in 0..n_tok {
                            let act = (g_tmp[t] / (1.0 + (-g_tmp[t]).exp())) * u_tmp[t];
                            unsafe { *gate_base.add((job.mid_base + t) * effn + r) = act; }
                        }
                    }
                }
                cur = ji * effn + r_end;
            }
        });

        for m in 0..total_mids {
            quantize_f32_to_cpu_q8(&cpu_gate[m * effn..(m + 1) * effn], &mut cpu_q8_mid[m]);
        }

        // Barrier 2: Down + Weighted Accumulate
        let delta_ptr = h_delta.as_mut_ptr() as usize;
        let gate_ref: &[f32] = cpu_gate;
        let q8m_ref: &[Vec<CpuQ8Block>] = cpu_q8_mid;
        cpu_pool.parallel_for(|tid, nt| {
            let chunk = (dim + nt - 1) / nt;
            let r0 = tid * chunk;
            let r1 = (r0 + chunk).min(dim);
            if r0 >= r1 { return; }
            let delta_base = delta_ptr as *mut f32;
            if zero_delta {
                for bi in 0..b_cnt {
                    for r in r0..r1 {
                        unsafe { *delta_base.add(bi * dim + r) = 0.0; }
                    }
                }
            }
            let mut d_tmp = [0.0f32; 16];
            let mut mf: [&[f32]; 16] = [&[]; 16];
            let mut mq: [&[CpuQ8Block]; 16] = [&[]; 16];
            for job in &jobs {
                let n_tok = job.routes.len();
                for t in 0..n_tok {
                    let m = job.mid_base + t;
                    mf[t] = &gate_ref[m * effn..(m + 1) * effn];
                    mq[t] = q8m_ref[m].as_slice();
                }
                if n_tok == 1 {
                    let (bi, w) = job.routes[0];
                    let mut r = r0;
                    while r + 2 <= r1 {
                        let dw0 = &job.d[r * d_rb..(r + 1) * d_rb];
                        let dw1 = &job.d[(r + 1) * d_rb..(r + 2) * d_rb];
                        let (v0, v1) = vec_dot_quant_2row_b1_dispatched(has_vnni, d_ty, dw0, dw1, mf[0], mq[0]);
                        unsafe {
                            *delta_base.add(bi * dim + r) += w * v0;
                            *delta_base.add(bi * dim + r + 1) += w * v1;
                        }
                        r += 2;
                    }
                    if r < r1 {
                        let dw = &job.d[r * d_rb..(r + 1) * d_rb];
                        vec_dot_quant_multi_dispatched(has_vnni, d_ty, dw, &mf[..1], &mq[..1], &mut d_tmp[..1]);
                        unsafe { *delta_base.add(bi * dim + r) += w * d_tmp[0]; }
                    }
                } else {
                    for r in r0..r1 {
                        let dw = &job.d[r * d_rb..(r + 1) * d_rb];
                        vec_dot_quant_multi_dispatched(has_vnni, d_ty, dw, &mf[..n_tok], &mq[..n_tok], &mut d_tmp[..n_tok]);
                        for (t, &(bi, w)) in job.routes.iter().enumerate() {
                            unsafe { *delta_base.add(bi * dim + r) += w * d_tmp[t]; }
                        }
                    }
                }
            }
        });
    }

    /// Softmax -> top-K -> normalize routing (Qwen4 standard MoE gating!)
    fn route_softmax_topk(router_vals: &[f32], n_exp: usize, top_k: usize, b_cnt: usize) -> HashMap<usize, Vec<(usize, f32)>> {
        let mut routes: HashMap<usize, Vec<(usize, f32)>> = HashMap::with_capacity(top_k * b_cnt);
        let mut probs = vec![0.0f32; n_exp];
        let mut sel = vec![(0usize, 0.0f32); n_exp];
        for bi in 0..b_cnt {
            let row = &router_vals[bi * n_exp..(bi + 1) * n_exp];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for e in 0..n_exp {
                let v = (row[e] - max_v).exp();
                probs[e] = v;
                sum += v;
            }
            let inv = 1.0 / sum;
            for e in 0..n_exp {
                sel[e] = (e, probs[e] * inv);
            }
            sel.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut wsum = 0.0f32;
            for k in 0..top_k {
                wsum += sel[k].1;
            }
            let norm = if wsum > 1e-12 { 1.0 / wsum } else { 1.0 };
            for k in 0..top_k {
                routes.entry(sel[k].0).or_default().push((bi, sel[k].1 * norm));
            }
        }
        routes
    }

    /// Execute 3-tier sparse MoE for trunk layer `l`, accumulating into `self.scratch.blk_out`
    /// (which ALREADY contains the gated shared expert output!) and returns `has_any_cpu`.
    fn execute_trunk_moe_layer(&mut self, l: usize, b_cnt: usize, is_decode: bool, use_graphs: bool, stats: &mut RunStats) -> Result<bool, String> {
        let dim = self.cfg.dim;
        let effn = self.cfg.expert_ffn_dim;
        let n_exp = self.cfg.n_experts;
        let top_k = self.cfg.n_experts_used;
        let stream = self.cuda.compute_stream;

        let expert_routes = Self::route_softmax_topk(self.scratch.h_router.as_f32_slice(), n_exp, top_k, b_cnt);

        if matches!(self.pending_demote, Some((_, ek, _)) if ek.layer as usize == l) {
            self.flush_pending_demote()?;
        }
        if let Some((pf_l, _)) = self.pending_prefetch {
            if !is_decode || pf_l != l {
                self.finish_pending_prefetch(&[], if is_decode { Some(stats) } else { None }, is_decode)?;
            }
        }

        let mut gpu_jobs: Vec<(usize, VramExpertPtrs, Vec<(usize, f32)>)> = Vec::new();
        let mut cpu_ram_hits: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
        let mut pf_hits: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
        let mut nvme_misses: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        let mut protected_ram_slots: Vec<usize> = Vec::new();

        let exp_bytes = self.layers[l].moe_expert_locs[0].total_bytes() as u64;
        let g_ty = self.layers[l].moe_gate_ty;
        let u_ty = self.layers[l].moe_up_ty;
        let d_ty = self.layers[l].moe_down_ty;

        {
            let pf_slice = self.pending_prefetch.as_ref().map(|(_, v)| v.as_slice());
            for (eid, routes) in expert_routes {
                let key = ExpertKey { layer: l as u16, expert: eid as u16 };
                // Only weight multi-token hits during decode! Inflating prefill counts locks prompt-template
                // experts into Tier-0 VRAM and starves real decode hot experts (-11% Tier0 hit rate)!
                if is_decode {
                    for _ in 0..routes.len() {
                        self.vram_exp_cache.record_hit(key);
                    }
                } else {
                    self.vram_exp_cache.record_hit(key);
                }
                if let Some(ptrs) = self.vram_exp_cache.get(key) {
                    if is_decode {
                        stats.tier0_vram_hits += 1;
                        stats.vram_bytes_read += exp_bytes;
                    }
                    gpu_jobs.push((eid, ptrs, routes));
                } else if let Some(slot) = self.ram_exp_cache.touch(key) {
                    if is_decode {
                        stats.tier1_ram_hits += 1;
                        stats.ram_bytes_read += exp_bytes;
                    }
                    protected_ram_slots.push(slot);
                    cpu_ram_hits.push((eid, slot, routes));
                } else if let Some(pf_slot) = pf_slice.and_then(|v| v.iter().find_map(|&(pk, ps, _)| (pk == key).then_some(ps))) {
                    if is_decode {
                        stats.tier2_nvme_misses += 1;
                        stats.ram_bytes_read += exp_bytes;
                    }
                    protected_ram_slots.push(pf_slot);
                    pf_hits.push((eid, pf_slot, routes));
                } else {
                    if is_decode {
                        stats.tier2_nvme_misses += 1;
                        stats.ram_bytes_read += exp_bytes;
                    }
                    nvme_misses.push((eid, routes));
                }
            }
        }

        // Launch GPU Tier-0 batched hot experts FIRST (runs concurrently with CPU + NVMe!)
        // On graphed decode with <= 16 jobs, collapses 3 WDDM kernel launches -> 1 Indirect-Control cuGraphLaunch!
        if !gpu_jobs.is_empty() {
            let mut flat: Vec<(VramExpertPtrs, usize, f32)> = Vec::with_capacity(gpu_jobs.len() * b_cnt);
            for &(_, ptrs, ref routes) in &gpu_jobs {
                for &(bi, w) in routes {
                    flat.push((ptrs, bi, w));
                }
            }
            if use_graphs && g_ty == u_ty && flat.len() <= 32 {
                let mut off = 0usize;
                while off < flat.len() {
                    let end = (off + 16).min(flat.len());
                    let chunk = &flat[off..end];
                    let slot = self.moe_ctrl_slot;
                    self.moe_ctrl_slot ^= 1;
                    let max_jobs = chunk.len().next_power_of_two().clamp(4, 16);
                    let exec = self.get_or_capture_moe_indirect_graph(g_ty, d_ty, b_cnt, max_jobs, slot)?;
                    let mut ctrl = MoeIndirectCtrl {
                        gate: [0; 16],
                        up: [0; 16],
                        down: [0; 16],
                        weight: [0.0; 16],
                        tok_bi: [0; 16],
                        n_jobs: chunk.len() as i32,
                        batch_b: b_cnt as i32,
                    };
                    for (j, &(ptrs, bi, w)) in chunk.iter().enumerate() {
                        ctrl.gate[j] = ptrs.gate;
                        ctrl.up[j] = ptrs.up;
                        ctrl.down[j] = ptrs.down;
                        ctrl.weight[j] = w;
                        ctrl.tok_bi[j] = bi as i32;
                    }
                    unsafe {
                        std::ptr::write_volatile(self.scratch.h_moe_ctrl[slot].ptr as *mut MoeIndirectCtrl, ctrl);
                    }
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    self.cuda.graph_launch(exec, stream)?;
                    off = end;
                }
            } else {
                let mut off = 0usize;
                while off < flat.len() {
                    let end = (off + 16).min(flat.len());
                    let cnt = end - off;
                    let mut gu_args = MoeGateUpArgs16 { gate: [0; 16], up: [0; 16], tok_bi: [0; 16], n_jobs: cnt as i32, _pad: 0 };
                    let mut dn_args = MoeDownArgs16 { down: [0; 16], weight: [0.0; 16], tok_bi: [0; 16], n_jobs: cnt as i32, batch_b: b_cnt as i32 };
                    for j in 0..cnt {
                        let (ptrs, bi, w) = flat[off + j];
                        gu_args.gate[j] = ptrs.gate;
                        gu_args.up[j] = ptrs.up;
                        gu_args.tok_bi[j] = bi as i32;
                        dn_args.down[j] = ptrs.down;
                        dn_args.weight[j] = w;
                        dn_args.tok_bi[j] = bi as i32;
                    }
                    self.kernels.moe_batch_gate_up(&self.cuda, g_ty, gu_args, self.scratch.cur_q8.ptr, self.scratch.moe_gate_b.ptr, self.scratch.moe_up_b.ptr, effn as i32, dim as i32, stream)?;
                    self.kernels.swiglu_and_q8_1(&self.cuda, self.scratch.moe_gate_b.ptr, self.scratch.moe_up_b.ptr, self.scratch.moe_mid_q8.ptr, effn as i32, cnt as i32, stream)?;
                    self.kernels.moe_batch_down_add(&self.cuda, d_ty, dn_args, self.scratch.moe_mid_q8.ptr, self.scratch.blk_out.ptr, dim as i32, effn as i32, stream)?;
                    off = end;
                }
            }
        }

        // Periodic 0.60 ms P0 micro-heartbeat every 4 ms (~15% duty cycle, active on BOTH prefill AND decode!):
        // Locks RTX 3050 in P0 Boost (5500 MHz GDDR6) across long B>1 / prefill MoE layers with <=0.6ms max tail!
        let est_wait_ms = (cpu_ram_hits.len() + pf_hits.len()) as f64 * (exp_bytes as f64 / (crate::profiler::HW_RAM_BW_GBS * 1e6))
            + nvme_misses.len() as f64 * (exp_bytes as f64 / 1.9e6);
        let mut last_gpu_poke = Instant::now();
        if est_wait_ms >= 1.5 && gpu_jobs.len() <= 2 {
            let iters = ((0.65 * self.p0_iters_per_ms) as i32).clamp(12_000, 80_000);
            let p0_blocks = (self.cuda.sm_count as u32).clamp(4, 20);
            self.kernels.p0_keepalive(&self.cuda, self.scratch.p0_sink.ptr, iters, p0_blocks, stream)?;
            let _ = self.cuda.stream_kick(stream);
            last_gpu_poke = Instant::now();
        }

        let has_any_cpu = !cpu_ram_hits.is_empty() || !pf_hits.is_empty() || !nvme_misses.is_empty();
        if has_any_cpu && !gpu_jobs.is_empty() {
            let _ = self.cuda.stream_kick(stream);
        }

        let mut t_cpu_s = 0.0f64;
        let mut cpu_all_jobs: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
        let has_ram = !cpu_ram_hits.is_empty();
        let has_pf = !pf_hits.is_empty();
        let can_shadow_pf = is_decode && use_graphs && self.shadow_prefetch_en && l + 1 < self.cfg.n_layers;

        if nvme_misses.is_empty() {
            if self.pending_prefetch.is_none() {
                // NVMe reader is ALREADY idle -> launch Layer l+1 shadow prefetch BEFORE running CPU RAM hits!
                if can_shadow_pf {
                    self.launch_shadow_prefetch_next(l, b_cnt, &protected_ram_slots, stats)?;
                }
                if has_ram {
                    let tc = Instant::now();
                    Self::run_cpu_moe_jobs(
                        &self.cpu_pool, &self.ram_exp_cache, &self.layers[l].moe_expert_locs,
                        g_ty, u_ty, d_ty, dim, effn, b_cnt,
                        self.scratch.h_cur.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                        &mut self.cpu_gate, self.scratch.h_moe_delta.as_f32_mut_slice(),
                        &cpu_ram_hits, true,
                    );
                    t_cpu_s += dur_s(tc.elapsed());
                    cpu_all_jobs = cpu_ram_hits;
                }
            } else {
                // Run RAM hits FIRST while Layer l's in-flight shadow prefetch finishes on NVMe DMA!
                if has_ram {
                    let tc = Instant::now();
                    Self::run_cpu_moe_jobs(
                        &self.cpu_pool, &self.ram_exp_cache, &self.layers[l].moe_expert_locs,
                        g_ty, u_ty, d_ty, dim, effn, b_cnt,
                        self.scratch.h_cur.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                        &mut self.cpu_gate, self.scratch.h_moe_delta.as_f32_mut_slice(),
                        &cpu_ram_hits, true,
                    );
                    t_cpu_s += dur_s(tc.elapsed());
                    if has_pf {
                        self.poke_p0_if_needed(&mut last_gpu_poke)?;
                    }
                }
                let hit_keys: Vec<ExpertKey> = pf_hits.iter().map(|&(eid, _, _)| ExpertKey { layer: l as u16, expert: eid as u16 }).collect();
                self.finish_pending_prefetch(&hit_keys, if is_decode { Some(stats) } else { None }, is_decode)?;
                // NVMe reader is now idle -> IMMEDIATELY launch Layer l+1 shadow prefetch BEFORE running `pf_hits`!
                if can_shadow_pf {
                    self.launch_shadow_prefetch_next(l, b_cnt, &protected_ram_slots, stats)?;
                }
                if has_pf {
                    let tc2 = Instant::now();
                    Self::run_cpu_moe_jobs(
                        &self.cpu_pool, &self.ram_exp_cache, &self.layers[l].moe_expert_locs,
                        g_ty, u_ty, d_ty, dim, effn, b_cnt,
                        self.scratch.h_cur.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                        &mut self.cpu_gate, self.scratch.h_moe_delta.as_f32_mut_slice(),
                        &pf_hits, !has_ram,
                    );
                    t_cpu_s += dur_s(tc2.elapsed());
                }
                let mut all = cpu_ram_hits;
                all.extend(pf_hits);
                cpu_all_jobs = all;
            }
        } else {
            // Complete any prior shadow prefetch first (commit hits, discard misses with 0 warm evictions!)
            if self.pending_prefetch.is_some() {
                let hit_keys: Vec<ExpertKey> = pf_hits.iter().map(|&(eid, _, _)| ExpertKey { layer: l as u16, expert: eid as u16 }).collect();
                self.finish_pending_prefetch(&hit_keys, if is_decode { Some(stats) } else { None }, is_decode)?;
            }
            if has_pf {
                cpu_ram_hits.extend(pf_hits);
            }

            // Allocate RAM slots for cold NVMe misses & submit zero-copy direct I/O wave FIRST!
            let mut allocated_slots: Vec<usize> = Vec::with_capacity(nvme_misses.len());
            let mut raw_reqs: Vec<DirectReadRaw> = Vec::with_capacity(nvme_misses.len() * 3);
            for &(eid, _) in &nvme_misses {
                let key = ExpertKey { layer: l as u16, expert: eid as u16 };
                let slot = self.ram_exp_cache.alloc_slot_lfu(key, &protected_ram_slots, &self.vram_exp_cache.hit_counts, n_exp);
                protected_ram_slots.push(slot);
                allocated_slots.push(slot);
                let loc = self.layers[l].moe_expert_locs[eid];
                let (gp, gc, up, uc, dp, dc) = self.ram_exp_cache.slot_direct_raw_ptrs(slot);
                raw_reqs.push(DirectReadRaw { file_offset: loc.gate_off, raw_dst: gp, raw_cap: gc, exact_len: loc.gate_bytes });
                raw_reqs.push(DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes });
                raw_reqs.push(DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes });
            }

            // TRUE ADAPTIVE WAVE-BY-WAVE NVMe<->CPU DOUBLE-BUFFERED PIPELINING:
            // Wave 0 adapts to `cpu_ram_hits` size (2-4 experts = QD=6..12) so Wave 0 hides completely behind RAM hits;
            // subsequent waves use 2-3 experts (QD=6..9 = 5-7.5 MB) to saturate NVMe while overlapping CPU AVX-512!
            let n_miss = allocated_slots.len();
            let wave_exps = if n_miss <= 3 { n_miss } else if n_miss <= 6 { 2 } else { 3 };
            let w0_exps = if !cpu_ram_hits.is_empty() && n_miss > wave_exps {
                ((cpu_ram_hits.len() + 2) / 5).clamp(wave_exps, 4).min(n_miss)
            } else {
                wave_exps.min(n_miss)
            };
            let mut slot_skips: Vec<[u16; 3]> = vec![[0; 3]; n_miss];
            let mut io_bytes_total = 0u64;
            let mut t_io_wait_s = 0.0f64;

            let (first_n, first_skips) = self.nvme_reader.submit_direct_wave(&raw_reqs[..w0_exps * 3])?;
            for k in 0..first_n {
                slot_skips[k / 3][k % 3] = first_skips[k];
            }

            // Overlap CPU RAM + shadow-prefetched hits while NVMe DMA Wave 0 is in flight!
            let mut delta_initialized = !cpu_ram_hits.is_empty();
            if delta_initialized {
                let tc = Instant::now();
                Self::run_cpu_moe_jobs(
                    &self.cpu_pool, &self.ram_exp_cache, &self.layers[l].moe_expert_locs,
                    g_ty, u_ty, d_ty, dim, effn, b_cnt,
                    self.scratch.h_cur.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                    &mut self.cpu_gate, self.scratch.h_moe_delta.as_f32_mut_slice(),
                    &cpu_ram_hits, true,
                );
                t_cpu_s += dur_s(tc.elapsed());
                self.poke_p0_if_needed(&mut last_gpu_poke)?;
            }

            let mut nvme_arrived_all: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_miss);
            let mut miss_iter = nvme_misses.into_iter().zip(allocated_slots.iter().copied());
            let mut cur_e0 = 0usize;
            let mut cur_e1 = w0_exps;

            loop {
                let tw = Instant::now();
                io_bytes_total += self.nvme_reader.finish_direct_wave()?;
                t_io_wait_s += dur_s(tw.elapsed());
                self.poke_p0_if_needed(&mut last_gpu_poke)?;

                for idx_e in cur_e0..cur_e1 {
                    self.ram_exp_cache.set_head_skips(allocated_slots[idx_e], slot_skips[idx_e]);
                }

                // Collect this wave's ready experts
                let mut wave_jobs: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::with_capacity(cur_e1 - cur_e0);
                for _ in cur_e0..cur_e1 {
                    if let Some(((eid, routes), slot)) = miss_iter.next() {
                        wave_jobs.push((eid, slot, routes));
                    }
                }

                // BEFORE running CPU on this wave, IMMEDIATELY submit next wave (or Layer l+1 shadow prefetch)!
                let has_next_wave = cur_e1 < n_miss;
                let next_e0 = cur_e1;
                let next_e1 = (cur_e1 + wave_exps).min(n_miss);
                if has_next_wave {
                    let (n_sub, skips) = self.nvme_reader.submit_direct_wave(&raw_reqs[next_e0 * 3..next_e1 * 3])?;
                    for k in 0..n_sub {
                        let abs_k = next_e0 * 3 + k;
                        slot_skips[abs_k / 3][abs_k % 3] = skips[k];
                    }
                } else if can_shadow_pf {
                    self.launch_shadow_prefetch_next(l, b_cnt, &protected_ram_slots, stats)?;
                }

                let tc2 = Instant::now();
                Self::run_cpu_moe_jobs(
                    &self.cpu_pool, &self.ram_exp_cache, &self.layers[l].moe_expert_locs,
                    g_ty, u_ty, d_ty, dim, effn, b_cnt,
                    self.scratch.h_cur.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                    &mut self.cpu_gate, self.scratch.h_moe_delta.as_f32_mut_slice(),
                    &wave_jobs, !delta_initialized,
                );
                delta_initialized = true;
                t_cpu_s += dur_s(tc2.elapsed());
                nvme_arrived_all.extend(wave_jobs);

                if !has_next_wave {
                    break;
                }
                self.poke_p0_if_needed(&mut last_gpu_poke)?;
                cur_e0 = next_e0;
                cur_e1 = next_e1;
            }

            if is_decode {
                stats.t_nvme_io_s += t_io_wait_s;
                stats.nvme_bytes_read += io_bytes_total;
            }

            let mut all = cpu_ram_hits;
            all.extend(nvme_arrived_all);
            cpu_all_jobs = all;
        }

        if has_any_cpu {
            if is_decode {
                stats.t_cpu_experts_s += t_cpu_s;
                stats.pcie_bytes_xfer += (b_cnt * dim * 4) as u64;
            }
            if !use_graphs {
                let d_bytes = b_cnt * dim * 4;
                self.cuda.h2d_async(self.scratch.moe_delta.ptr, self.scratch.h_moe_delta.ptr, d_bytes, stream)?;
                self.kernels.vec_add(&self.cuda, self.scratch.blk_out.ptr, self.scratch.moe_delta.ptr, (b_cnt * dim) as i32, stream)?;
            }
        }

        // Dynamic Async Hot-Expert Promotion + Pipelined Swap-Demote
        // Prioritize multi-token batch-shared hot experts first; scale promo rate with verify batch B!
        if !cpu_all_jobs.is_empty() {
            let t_prom = Instant::now();
            if b_cnt > 1 && cpu_all_jobs.len() > 1 {
                cpu_all_jobs.sort_unstable_by(|a, b| b.2.len().cmp(&a.2.len()));
            }
            let max_promos = if self.vram_exp_cache.has_empty_slots() {
                8
            } else if is_decode {
                1
            } else {
                4
            };
            let mut promoted_cnt = 0usize;
            for &(eid, slot, _) in &cpu_all_jobs {
                if promoted_cnt >= max_promos {
                    break;
                }
                if self.pending_demote.is_some() && !self.vram_exp_cache.has_empty_slots() {
                    self.flush_pending_demote()?;
                }
                let key = ExpertKey { layer: l as u16, expert: eid as u16 };
                let loc = self.layers[l].moe_expert_locs[eid];
                let (gb, ub, db) = self.ram_exp_cache.slot_slices_sized(slot, loc.gate_bytes, loc.up_bytes, loc.down_bytes);
                let (promoted, evicted) = self.vram_exp_cache.maybe_promote_or_swap(&self.cuda, key, gb, ub, db)?;
                if promoted {
                    if let Some(ev_key) = evicted {
                        let ev_loc = self.layers[ev_key.layer as usize].moe_expert_locs[ev_key.expert as usize];
                        self.ram_exp_cache.reserve_for_demote(slot, key);
                        self.pending_demote = Some((slot, ev_key, ev_loc));
                        if is_decode {
                            stats.pcie_bytes_xfer += ev_loc.total_bytes() as u64;
                        }
                    } else {
                        self.ram_exp_cache.remove(key);
                    }
                    promoted_cnt += 1;
                    if is_decode {
                        stats.vram_promotions += 1;
                        stats.pcie_bytes_xfer += loc.total_bytes() as u64;
                    }
                }
            }
            if is_decode && promoted_cnt > 0 {
                stats.t_vram_promote_s += dur_s(t_prom.elapsed());
            }
        }
        Ok(has_any_cpu)
    }

    /// Launch all GPU trunk ops for Layer `il` (optional PLE Engram GPU ops + Pre-Attn HC + GDN/QSA +
    /// Post-Attn HC + Pre-FFN HC + Router + Optional Shadow Router + D2H + EARLY Zero-Trap Signal +
    /// Gated Shared Expert overlapped behind CPU routing/NVMe/AVX-512!).
    /// 100% CUDA-Graph capturable when `d_pos_ptr != 0`!
    #[allow(clippy::too_many_arguments)]
    fn launch_trunk_layer_ops(
        &self,
        il: usize,
        b_cnt: usize,
        commit: bool,
        include_shadow: bool,
        with_host_signal: bool,
        with_prev_post_ffn: bool,
        start_pos: usize,
        d_pos_ptr: CuDevicePtr,
    ) -> Result<(), String> {
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim;
        let hc = self.cfg.hc_mult;
        let b_i32 = b_cnt as i32;

        // Fused previous layer's Post-FFN CPU Delta Add + HC Combine (kills 40 standalone WDDM graph launches/step!)
        if with_prev_post_ffn {
            self.kernels.vec_add_if_flag(
                &self.cuda,
                self.scratch.blk_out.ptr,
                self.scratch.h_moe_delta.dev_ptr,
                self.scratch.h_moe_delta_flag.dev_ptr,
                b_i32 * dim as i32,
                stream,
            )?;
            self.kernels.q4_hc_post_combine(
                &self.cuda, self.scratch.res_hc.ptr, self.scratch.blk_out.ptr,
                self.scratch.hc_inject.ptr, dim as i32, hc as i32, b_i32, stream,
            )?;
        }

        // Optional DFlash2 target-layer tap: mean over 4 HC streams (pre-layer, verified identical to post-layer!)
        if let Some(ref df) = self.dflash {
            if let Some(slot) = df.tap_slot(il) {
                self.kernels.q4_hc_stream_mean_pack(
                    &self.cuda,
                    self.scratch.res_hc.ptr,
                    df.target_feats_ptr(),
                    dim as i32,
                    hc as i32,
                    slot as i32,
                    df.cfg.target_layers.len() as i32,
                    b_i32,
                    stream,
                )?;
            }
        }

        // Optional PLE Engram GPU ops at `blk.1` (reads `h_ple_emb` already filled on host!)
        if self.cfg.ple_layer == Some(il) {
            if let Some(ref pw) = self.ple_weights {
                self.cuda.h2d_async(self.scratch.ple_emb.ptr, self.scratch.h_ple_emb.ptr, b_cnt * dim * 4, stream)?;
                let ple_q8_ptr = if matches!(pw.key.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::MXFP4)
                    && matches!(pw.value.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::MXFP4)
                {
                    0
                } else {
                    // Reuse cur_q8 before launch_hc_mix overwrites it.
                    self.kernels.quantize_q8_1(&self.cuda, self.scratch.ple_emb.ptr, self.scratch.cur_q8.ptr, dim as i32, b_i32, stream)?;
                    self.scratch.cur_q8.ptr
                };
                self.kernels.gemv(&self.cuda, pw.key.ty, pw.key.buf.ptr, self.scratch.ple_emb.ptr, ple_q8_ptr, self.scratch.ple_key_out.ptr, 0, (hc * dim) as i32, dim as i32, b_i32, false, stream)?;
                self.kernels.gemv(&self.cuda, pw.value.ty, pw.value.buf.ptr, self.scratch.ple_emb.ptr, ple_q8_ptr, self.scratch.ple_val_out.ptr, 0, dim as i32, dim as i32, b_i32, false, stream)?;
                self.kernels.q4_ple_gate_norm(
                    &self.cuda, self.scratch.ple_key_out.ptr, self.scratch.res_hc.ptr, self.scratch.ple_val_out.ptr,
                    pw.norm_key.ptr, pw.norm_query.ptr, pw.norm_conv.ptr,
                    self.scratch.ple_gated.ptr, self.scratch.ple_normed.ptr,
                    dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
                )?;
                self.kernels.q4_ple_dilated_conv_add(
                    &self.cuda, self.scratch.ple_normed.ptr, self.scratch.ple_gated.ptr, pw.conv1d_f32.ptr,
                    pw.state.ptr, pw.pending.ptr, self.scratch.res_hc.ptr,
                    (hc * dim) as i32, b_i32, commit, stream,
                )?;
            }
        }

        // 2A. Pre-Attention HC Mix
        self.launch_hc_mix(
            self.scratch.res_hc.ptr, &self.layers[il].hc_attn, true,
            self.scratch.cur.ptr, self.scratch.cur_q8.ptr, b_i32,
        )?;

        // 2B. Token Mixer (GDN or QSA Full Attention)
        match &self.layers[il].mixer {
            MixerWeights::Gdn { gdn_idx, qkv_gate, beta_alpha, conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out } => {
                let st = &self.gdn_states[*gdn_idx];
                self.kernels.gemv(&self.cuda, qkv_gate.ty, qkv_gate.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.qkvz.ptr, 0, 12288, dim as i32, b_i32, false, stream)?;
                self.kernels.gemv(&self.cuda, beta_alpha.ty, beta_alpha.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.ba.ptr, 0, (2 * self.cfg.ssm_dt_rank) as i32, dim as i32, b_i32, false, stream)?;
                self.kernels.q4_ssm_conv1d_silu(
                    &self.cuda, self.scratch.qkvz.ptr, conv1d.ptr, st.conv.ptr, st.conv_pend.ptr,
                    self.scratch.conv_out.ptr, 8192, 12288, b_i32, commit, stream,
                )?;
                self.kernels.q4_gated_delta_net_step(
                    &self.cuda, self.scratch.conv_out.ptr, self.scratch.ba.ptr, ssm_dt.ptr, ssm_a.ptr,
                    st.s_state.ptr, st.pend_k.ptr, st.pend_v.ptr, st.pend_gb.ptr, self.scratch.gdn_out.ptr,
                    self.cfg.ssm_n_group as i32, self.cfg.ssm_dt_rank as i32, b_i32, self.cfg.rms_eps, commit, stream,
                )?;
                self.kernels.q4_ssm_norm_gate_q8_1(
                    &self.cuda, self.scratch.gdn_out.ptr, ssm_norm.ptr, self.scratch.qkvz.ptr,
                    0, self.scratch.gdn_q8.ptr, self.cfg.ssm_dt_rank as i32, 12288, 8192, self.cfg.rms_eps, b_i32, stream,
                )?;
                self.kernels.gemv(&self.cuda, ssm_out.ty, ssm_out.buf.ptr, 0, self.scratch.gdn_q8.ptr, self.scratch.blk_out.ptr, 0, dim as i32, self.cfg.ssm_d_inner as i32, b_i32, false, stream)?;
            }
            MixerWeights::FullAttn { attn_idx, wq, wk, wv, wo, q_norm, k_norm } => {
                let h = self.cfg.n_heads as i32;
                let hkv = self.cfg.n_kv_heads as i32;
                let hd = self.cfg.head_dim as i32;
                let q_full_dim = h * hd * 2; // 8192
                let kv_dim = hkv * hd;       // 512
                if wq.ty == GgmlType::Q8_0 && wk.ty == GgmlType::Q8_0 && wv.ty == GgmlType::Q8_0 {
                    self.kernels.gemv_qkv_q8_0(
                        &self.cuda, wq.buf.ptr, wk.buf.ptr, wv.buf.ptr, 0, 0, 0,
                        self.scratch.cur_q8.ptr, self.scratch.qkvz.ptr, self.scratch.attn_k.ptr, self.scratch.attn_v.ptr,
                        q_full_dim, kv_dim, kv_dim, dim as i32, b_i32, stream,
                    )?;
                } else {
                    self.kernels.gemv(&self.cuda, wq.ty, wq.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.qkvz.ptr, 0, q_full_dim, dim as i32, b_i32, false, stream)?;
                    self.kernels.gemv(&self.cuda, wk.ty, wk.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.attn_k.ptr, 0, kv_dim, dim as i32, b_i32, false, stream)?;
                    self.kernels.gemv(&self.cuda, wv.ty, wv.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.attn_v.ptr, 0, kv_dim, dim as i32, b_i32, false, stream)?;
                }
                let q_ptr = self.scratch.conv_out.ptr;
                let gate_ptr = self.scratch.conv_out.ptr + (b_cnt * (h * hd) as usize * 4) as u64;
                self.kernels.q4_q_gate_deinterleave(&self.cuda, self.scratch.qkvz.ptr, q_ptr, gate_ptr, h, hd, b_i32, stream)?;
                self.kernels.qk_norm_rope_kv_update_f16(
                    &self.cuda, q_ptr, self.scratch.attn_k.ptr, self.scratch.attn_v.ptr,
                    q_norm.ptr, k_norm.ptr, self.attn_k_caches[*attn_idx].ptr, self.attn_v_caches[*attn_idx].ptr,
                    h, hkv, hd, self.cfg.rope_dim as i32, self.cfg.rms_eps,
                    start_pos as i32, d_pos_ptr, self.max_seq as i32, b_i32,
                    self.cfg.rope_base, 1.0, 0.0, 1.0, 32.0, 1.0, 0, 0, stream,
                )?;
                let scale = 1.0f32 / (hd as f32).sqrt();
                self.kernels.gqa_attention_f16(
                    &self.cuda, q_ptr, self.attn_k_caches[*attn_idx].ptr, self.attn_v_caches[*attn_idx].ptr,
                    0, gate_ptr, 0, self.scratch.gdn_q8.ptr,
                    h, hkv, hd, start_pos as i32, d_pos_ptr, 0, scale, b_i32, stream,
                )?;
                self.kernels.gemv(&self.cuda, wo.ty, wo.buf.ptr, 0, self.scratch.gdn_q8.ptr, self.scratch.blk_out.ptr, 0, dim as i32, h * hd, b_i32, false, stream)?;
            }
        }

        // 2C. Post-Attention HC Combine
        self.kernels.q4_hc_post_combine(&self.cuda, self.scratch.res_hc.ptr, self.scratch.blk_out.ptr, self.scratch.hc_inject.ptr, dim as i32, hc as i32, b_i32, stream)?;

        // 2D. Pre-FFN HC Mix
        self.launch_hc_mix(
            self.scratch.res_hc.ptr, &self.layers[il].hc_ffn, true,
            self.scratch.cur.ptr, self.scratch.cur_q8.ptr, b_i32,
        )?;

        // 2E. Router + Optional Shadow Router + D2H + EARLY Zero-Trap Host Signal BEFORE Shared Expert!
        // Wakes CPU ~40-60 us earlier per layer -> 100% overlaps ALL 40 GPU Shared Experts (128 MB/tok)
        // behind CPU routing + NVMe Direct I/O + AVX-512 VNNI experts AND kills 40 WDDM sync traps/tok!
        let layer = &self.layers[il];
        self.kernels.gemv(&self.cuda, layer.router.ty, layer.router.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.router.ptr, 0, self.cfg.n_experts as i32, dim as i32, b_i32, false, stream)?;
        self.cuda.d2h_async(self.scratch.h_router.ptr, self.scratch.router.ptr, b_cnt * self.cfg.n_experts * 4, stream)?;
        self.cuda.d2h_async(self.scratch.h_cur.ptr, self.scratch.cur.ptr, b_cnt * dim * 4, stream)?;

        if include_shadow && il + 1 < self.cfg.n_layers {
            let nr = &self.layers[il + 1].router;
            self.kernels.gemv(&self.cuda, nr.ty, nr.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.shadow_router.ptr, 0, self.cfg.n_experts as i32, dim as i32, b_i32, false, stream)?;
            self.cuda.d2h_async(self.scratch.h_shadow_router.ptr, self.scratch.shadow_router.ptr, b_cnt * self.cfg.n_experts * 4, stream)?;
        }

        if with_host_signal {
            self.kernels.signal_host_flag(
                &self.cuda,
                self.scratch.h_sync_flag.dev_ptr,
                self.scratch.h_sync_target.dev_ptr,
                stream,
            )?;
        }

        if b_cnt == 1 && layer.shexp_gate.ty == GgmlType::Q8_0 && layer.shexp_up.ty == GgmlType::Q8_0 {
            self.kernels.gemv_gate_up_dual_q8_0_b1(
                &self.cuda, layer.shexp_gate.buf.ptr, layer.shexp_up.buf.ptr,
                self.scratch.cur_q8.ptr, self.scratch.shexp_g.ptr, self.scratch.shexp_u.ptr,
                self.cfg.shexp_ffn_dim as i32, dim as i32, stream,
            )?;
        } else {
            self.kernels.gemv(&self.cuda, layer.shexp_gate.ty, layer.shexp_gate.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.shexp_g.ptr, 0, self.cfg.shexp_ffn_dim as i32, dim as i32, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, layer.shexp_up.ty, layer.shexp_up.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.shexp_u.ptr, 0, self.cfg.shexp_ffn_dim as i32, dim as i32, b_i32, false, stream)?;
        }
        self.kernels.swiglu_and_q8_1(&self.cuda, self.scratch.shexp_g.ptr, self.scratch.shexp_u.ptr, self.scratch.shexp_q8.ptr, self.cfg.shexp_ffn_dim as i32, b_i32, stream)?;
        self.kernels.gemv(&self.cuda, layer.shexp_down.ty, layer.shexp_down.buf.ptr, 0, self.scratch.shexp_q8.ptr, self.scratch.shexp_out.ptr, 0, dim as i32, self.cfg.shexp_ffn_dim as i32, b_i32, false, stream)?;
        self.kernels.vec_zero(&self.cuda, self.scratch.blk_out.ptr, (b_cnt * dim) as i32, stream)?;
        self.kernels.q4_shexp_gate_add(&self.cuda, self.scratch.cur.ptr, layer.shexp_gate_inp.ptr, self.scratch.shexp_out.ptr, self.scratch.blk_out.ptr, dim as i32, b_i32, stream)?;
        Ok(())
    }

    /// Forward `tokens` (`B = 1..max_batch`) through main trunk `blk.0..39` + output HC + LM head.
    /// When `commit == false`, GDN states, GDN conv states, and PLE dilated conv states stay UNMODIFIED
    /// (pending inputs saved for zero-copy `commit_speculative(n_keep)`!).
    /// Target hidden states `res_hc` are left in `self.scratch.h_nextn [B, 8192]` for MTP!
    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        is_decode: bool,
        greedy_gpu_only: bool,
        commit: bool,
        stats: &mut RunStats,
    ) -> Result<(Option<u32>, usize), String> {
        let b_cnt = tokens.len();
        if b_cnt == 0 || b_cnt > self.scratch.max_batch {
            return Err(format!("Qwen4 batch size {b_cnt} out of range 1..={}", self.scratch.max_batch));
        }
        let start_pos = self.kv_pos;
        if start_pos + b_cnt > self.max_seq {
            return Err(format!("Qwen4 context overflow: {} + {} > {}", start_pos, b_cnt, self.max_seq));
        }

        self.vram_exp_cache.begin_step(&self.cuda)?;
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim;
        let hc = self.cfg.hc_mult;
        let b_i32 = b_cnt as i32;
        let no_graph = std::env::var("FERROUS_QWEN4_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        // Only capture 40 new CUDA Graphs if this batch size is already cached or reusable (avoid 150ms one-shot tail capture!)
        let use_graphs = !no_graph && is_decode && b_cnt <= 8;

        // 0. Kick off SSD-Direct PLE Engram async Wave 0 BEFORE Layer 0 (overlapped behind Layer 0 for ANY B >= 1!)
        if self.ple_weights.is_some() {
            if let Some(ref mut store) = self.ple_store {
                let mut ple_batch_rows: Vec<Vec<u32>> = Vec::with_capacity(b_cnt);
                if b_cnt == 1 {
                    ple_batch_rows.push(self.cfg.compute_ple_rows(tokens[0], &self.tok_history));
                } else {
                    let mut tmp_hist = self.tok_history.clone();
                    for &t in tokens {
                        ple_batch_rows.push(self.cfg.compute_ple_rows(t, &tmp_hist));
                        tmp_hist.push(t);
                    }
                }
                store.begin_batch_async(&ple_batch_rows, self.scratch.h_ple_emb.as_f32_mut_slice())?;
            } else {
                self.scratch.h_ple_emb.as_f32_mut_slice()[..b_cnt * dim].fill(0.0);
            }
        }

        // 1. Token embeddings -> HC Init Repeat [B, 4, 2048] (+ upload d_pos for CUDA Graphs!)
        let t_tr0 = Instant::now();
        self.fetch_tok_embeds(tokens)?;
        if use_graphs {
            unsafe { *(self.scratch.h_pos.ptr as *mut i32) = start_pos as i32; }
            self.cuda.h2d_async(self.scratch.d_pos.ptr, self.scratch.h_pos.ptr, 4, stream)?;
        }
        self.cuda.h2d_async(self.scratch.cur.ptr, self.scratch.h_emb.ptr, b_cnt * dim * 4, stream)?;
        self.kernels.q4_hc_init(&self.cuda, self.scratch.cur.ptr, self.scratch.res_hc.ptr, dim as i32, hc as i32, b_i32, stream)?;
        if is_decode {
            stats.t_gpu_trunk_s += dur_s(t_tr0.elapsed());
        }

        // 2. Trunk layers blk.0..39 (CUDA-Graphed on decode -> 1 launch/layer vs ~26 launches/layer!)
        for il in 0..self.cfg.n_layers {
            // Finish SSD-Direct PLE Engram fetch on CPU right before `blk.1` trunk graph consumes `h_ple_emb`!
            if self.cfg.ple_layer == Some(il) && self.ple_weights.is_some() {
                if let Some(ref mut store) = self.ple_store {
                    let t_ple = Instant::now();
                    store.finish_batch_async(self.scratch.h_ple_emb.as_f32_mut_slice(), stats, is_decode)?;
                    if is_decode {
                        stats.t_nvme_io_s += dur_s(t_ple.elapsed());
                    }
                }
            }

            let t_tr = Instant::now();
            let include_shadow = use_graphs && self.shadow_prefetch_en && il + 1 < self.cfg.n_layers;
            if use_graphs {
                let gkey = (il, b_cnt, commit);
                if !self.trunk_graphs.contains_key(&gkey) {
                    self.cuda.sync_stream(stream)?;
                    self.cuda.stream_begin_capture(stream)?;
                    self.launch_trunk_layer_ops(il, b_cnt, commit, include_shadow, true, il > 0, 0, self.scratch.d_pos.ptr)?;
                    let g = self.cuda.stream_end_capture(stream)?;
                    let exec = self.cuda.graph_instantiate(g)?;
                    self.trunk_graphs.insert(gkey, exec);
                }
                let target = self.arm_sync_target();
                let exec = self.trunk_graphs[&gkey];
                self.cuda.graph_launch(exec, stream)?;
                self.spin_wait_sync(target)?;
            } else {
                self.launch_trunk_layer_ops(il, b_cnt, commit, false, false, false, start_pos, 0)?;
                self.cuda.sync_stream(stream)?;
            }
            if is_decode {
                stats.t_gpu_trunk_s += dur_s(t_tr.elapsed());
                let extra_sh = if include_shadow { b_cnt * self.cfg.n_experts * 4 } else { 0 };
                stats.pcie_bytes_xfer += (b_cnt * (self.cfg.n_experts + dim) * 4 + extra_sh) as u64;
            }

            // 2F. 3-Tier Sparse MoE (accumulates directly into `blk_out` on top of gated shared expert!)
            let has_any_cpu = self.execute_trunk_moe_layer(il, b_cnt, is_decode, use_graphs, stats)?;

            // 2G. Graphed decode: ONLY set zero-copy flag (post_ffn is FUSED into next layer's trunk_graph / head_graph = 0 WDDM launches!)
            if use_graphs {
                unsafe {
                    std::ptr::write_volatile(self.scratch.h_moe_delta_flag.ptr as *mut u32, if has_any_cpu { 1 } else { 0 });
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            } else {
                let t_pc = Instant::now();
                self.kernels.q4_hc_post_combine(&self.cuda, self.scratch.res_hc.ptr, self.scratch.blk_out.ptr, self.scratch.hc_inject.ptr, dim as i32, hc as i32, b_i32, stream)?;
                if is_decode {
                    stats.t_gpu_trunk_s += dur_s(t_pc.elapsed());
                }
            }
        }

        // 3. Save `res_hc` -> `h_nextn` (for MTP!) + Final Output HC Mix + LM Head (CUDA-Graphed on decode!)
        let t_head = Instant::now();
        if commit {
            self.kv_pos = start_pos + b_cnt;
            self.tok_history.extend_from_slice(tokens);
        }
        if is_decode {
            stats.vram_bytes_read += self.trunk_vram_bytes_per_tok;
            let kv_read = ((start_pos + b_cnt) * self.cfg.n_kv_heads * self.cfg.head_dim * 4 * self.attn_k_caches.len()) as u64;
            stats.vram_bytes_read += kv_read + (self.gdn_states.len() * 2 * 1024 * 1024 * 2) as u64;
        }

        if use_graphs {
            let hkey = (b_cnt, greedy_gpu_only);
            if !self.head_graphs.contains_key(&hkey) {
                self.cuda.sync_stream(stream)?;
                self.cuda.stream_begin_capture(stream)?;
                // Fused Layer 39 Post-FFN CPU Delta Add + HC Combine!
                self.kernels.vec_add_if_flag(
                    &self.cuda,
                    self.scratch.blk_out.ptr,
                    self.scratch.h_moe_delta.dev_ptr,
                    self.scratch.h_moe_delta_flag.dev_ptr,
                    b_i32 * dim as i32,
                    stream,
                )?;
                self.kernels.q4_hc_post_combine(
                    &self.cuda, self.scratch.res_hc.ptr, self.scratch.blk_out.ptr,
                    self.scratch.hc_inject.ptr, dim as i32, hc as i32, b_i32, stream,
                )?;
                self.cuda.d2d_async(self.scratch.h_nextn.ptr, self.scratch.res_hc.ptr, b_cnt * hc * dim * 4, stream)?;
                self.launch_hc_mix(self.scratch.res_hc.ptr, &self.output_hc, false, 0, self.scratch.cur_q8.ptr, b_i32)?;
                self.kernels.gemv(
                    &self.cuda, self.lm_head.ty, self.lm_head.buf.ptr,
                    0, self.scratch.cur_q8.ptr, self.scratch.logits.ptr,
                    0, self.cfg.vocab_size as i32, dim as i32, b_i32, false, stream,
                )?;
                if greedy_gpu_only {
                    self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, b_i32, stream)?;
                    self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, b_cnt * 4, stream)?;
                } else {
                    self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, b_cnt * self.cfg.vocab_size * 4, stream)?;
                }
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                self.head_graphs.insert(hkey, exec);
            }
            let exec = self.head_graphs[&hkey];
            self.cuda.graph_launch(exec, stream)?;
            self.cuda.sync_stream(stream)?;
            stats.t_gpu_trunk_s += dur_s(t_head.elapsed());
            if greedy_gpu_only {
                stats.pcie_bytes_xfer += (b_cnt * 4) as u64;
                let tok = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
                return Ok((Some(tok), b_cnt));
            } else {
                stats.pcie_bytes_xfer += (b_cnt * self.cfg.vocab_size * 4) as u64;
                return Ok((None, b_cnt));
            }
        }

        self.cuda.d2d_async(self.scratch.h_nextn.ptr, self.scratch.res_hc.ptr, b_cnt * hc * dim * 4, stream)?;

        let n_logit_rows = if !is_decode && b_cnt > 1 { 1 } else { b_cnt };
        let head_hc_in = if !is_decode && b_cnt > 1 {
            self.scratch.res_hc.ptr + ((b_cnt - 1) * hc * dim * 4) as u64
        } else {
            self.scratch.res_hc.ptr
        };
        self.launch_hc_mix(head_hc_in, &self.output_hc, false, 0, self.scratch.cur_q8.ptr, n_logit_rows as i32)?;
        self.kernels.gemv(
            &self.cuda, self.lm_head.ty, self.lm_head.buf.ptr,
            0, self.scratch.cur_q8.ptr, self.scratch.logits.ptr,
            0, self.cfg.vocab_size as i32, dim as i32, n_logit_rows as i32, false, stream,
        )?;

        if greedy_gpu_only {
            self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, n_logit_rows as i32, stream)?;
            self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, n_logit_rows * 4, stream)?;
            self.cuda.sync_stream(stream)?;
            if is_decode {
                stats.t_gpu_trunk_s += dur_s(t_head.elapsed());
                stats.pcie_bytes_xfer += (n_logit_rows * 4) as u64;
            }
            let tok = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
            return Ok((Some(tok), n_logit_rows));
        }

        let logit_bytes = n_logit_rows * self.cfg.vocab_size * 4;
        self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, logit_bytes, stream)?;
        self.cuda.sync_stream(stream)?;
        if is_decode {
            stats.t_gpu_trunk_s += dur_s(t_head.elapsed());
            stats.pcie_bytes_xfer += logit_bytes as u64;
        }
        Ok((None, n_logit_rows))
    }

    /// Zero-copy speculative rollback commit: commits ONLY `n_keep` (`1..=B`) accepted tokens
    /// into all 30 GDN states, all 30 GDN conv states, PLE dilated conv state, KV pos, and token history!
    /// CUDA-Graphed (collapses 61 ungraphed WDDM launches + host sync -> 1 async cuGraphLaunch!).
    pub fn commit_speculative(&mut self, accepted_tokens: &[u32]) -> Result<(), String> {
        let n_keep = accepted_tokens.len();
        if n_keep == 0 {
            return Ok(());
        }
        let stream = self.cuda.compute_stream;
        let no_graph = std::env::var("FERROUS_QWEN4_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        if !no_graph && n_keep <= 8 {
            if !self.commit_graphs.contains_key(&n_keep) {
                self.cuda.sync_stream(stream)?;
                self.cuda.stream_begin_capture(stream)?;
                if let Some(ref pw) = self.ple_weights {
                    let hist = (self.cfg.ple_conv_kernel - 1) * self.cfg.ple_ngram_size;
                    self.kernels.q4_conv_commit(&self.cuda, pw.state.ptr, pw.pending.ptr, n_keep as i32, hist as i32, (self.cfg.hc_mult * self.cfg.dim) as i32, stream)?;
                }
                for st in &self.gdn_states {
                    self.kernels.q4_conv_commit(&self.cuda, st.conv.ptr, st.conv_pend.ptr, n_keep as i32, (self.cfg.ssm_conv_kernel - 1) as i32, 8192, stream)?;
                    self.kernels.q4_gated_delta_net_commit(&self.cuda, st.s_state.ptr, st.pend_k.ptr, st.pend_v.ptr, st.pend_gb.ptr, self.cfg.ssm_n_group as i32, self.cfg.ssm_dt_rank as i32, n_keep as i32, stream)?;
                }
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                self.commit_graphs.insert(n_keep, exec);
            }
            let exec = self.commit_graphs[&n_keep];
            self.cuda.graph_launch(exec, stream)?;
        } else {
            if let Some(ref pw) = self.ple_weights {
                let hist = (self.cfg.ple_conv_kernel - 1) * self.cfg.ple_ngram_size;
                self.kernels.q4_conv_commit(&self.cuda, pw.state.ptr, pw.pending.ptr, n_keep as i32, hist as i32, (self.cfg.hc_mult * self.cfg.dim) as i32, stream)?;
            }
            for st in &self.gdn_states {
                self.kernels.q4_conv_commit(&self.cuda, st.conv.ptr, st.conv_pend.ptr, n_keep as i32, (self.cfg.ssm_conv_kernel - 1) as i32, 8192, stream)?;
                self.kernels.q4_gated_delta_net_commit(&self.cuda, st.s_state.ptr, st.pend_k.ptr, st.pend_v.ptr, st.pend_gb.ptr, self.cfg.ssm_n_group as i32, self.cfg.ssm_dt_rank as i32, n_keep as i32, stream)?;
            }
            self.cuda.sync_stream(stream)?;
        }
        self.kv_pos += n_keep;
        self.tok_history.extend_from_slice(accepted_tokens);
        Ok(())
    }

    /// Ultra-fast (~0.08 ms) KV-only MTP catchup ops (`eh_concat` -> `eh_proj` -> `hc_attn` -> `Wk/Wv` -> `K/V RoPE+Cache`).
    /// Used whenever `compute_logits == false` (prefill catchup, B=1 fallback, and accepted-token KV catchup):
    /// skips Wq, GQA, Wo, hc_ffn, router, shexp, and ALL 8-24 Q8_0 CPU/NVMe MoE experts with 100% mathematical equivalence!
    fn launch_mtp_kv_only_ops(
        &self,
        h_in_ptr: CuDevicePtr,
        b_cnt: usize,
        mtp_start_pos: usize,
        d_pos_ptr: CuDevicePtr,
    ) -> Result<(), String> {
        let m = self.mtp.as_ref().unwrap();
        let dim = self.cfg.dim;
        let hc = self.cfg.hc_mult;
        let b_i32 = b_cnt as i32;
        let stream = self.cuda.compute_stream;

        self.kernels.q4_mtp_eh_concat_q8_1(
            &self.cuda, self.scratch.cur.ptr, h_in_ptr, m.enorm.ptr, m.hnorm.ptr,
            self.scratch.mtp_eh_q8.ptr, dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
        )?;
        self.kernels.gemv(
            &self.cuda, m.eh_proj.ty, m.eh_proj.buf.ptr, 0, self.scratch.mtp_eh_q8.ptr,
            self.scratch.mtp_res_hc.ptr, 0, dim as i32, (2 * dim) as i32, (b_cnt * hc) as i32, false, stream,
        )?;
        self.launch_hc_mix(self.scratch.mtp_res_hc.ptr, &m.layer.hc_attn, false, 0, self.scratch.cur_q8.ptr, b_i32)?;
        let MixerWeights::FullAttn { wk, wv, k_norm, .. } = &m.layer.mixer else {
            unreachable!()
        };
        let hkv = self.cfg.n_kv_heads as i32;
        let hd = self.cfg.head_dim as i32;
        let kv_dim = hkv * hd;
        self.kernels.gemv(&self.cuda, wk.ty, wk.buf.ptr, 0, self.scratch.cur_q8.ptr, self.scratch.attn_k.ptr, 0, kv_dim, dim as i32, b_i32, false, stream)?;
        self.kernels.gemv(&self.cuda, wv.ty, wv.buf.ptr, 0, self.scratch.cur_q8.ptr, self.scratch.attn_v.ptr, 0, kv_dim, dim as i32, b_i32, false, stream)?;
        self.kernels.qk_norm_rope_kv_update_f16(
            &self.cuda, 0, self.scratch.attn_k.ptr, self.scratch.attn_v.ptr,
            0, k_norm.ptr, m.k_cache.ptr, m.v_cache.ptr,
            0, hkv, hd, self.cfg.rope_dim as i32, self.cfg.rms_eps,
            mtp_start_pos as i32, d_pos_ptr, self.max_seq as i32, b_i32,
            self.cfg.rope_base, 1.0, 0.0, 1.0, 32.0, 1.0, 0, 0, stream,
        )?;
        Ok(())
    }

    /// Launch GPU pre-MoE ops for built-in MTP `blk.40` (100% CUDA-Graph capturable when `d_pos_ptr != 0`!)
    fn launch_mtp_pre_ops(
        &self,
        h_in_ptr: CuDevicePtr,
        b_cnt: usize,
        mtp_start_pos: usize,
        d_pos_ptr: CuDevicePtr,
        with_host_signal: bool,
    ) -> Result<(), String> {
        let m = self.mtp.as_ref().unwrap();
        let dim = self.cfg.dim;
        let hc = self.cfg.hc_mult;
        let n_exp = self.cfg.n_experts;
        let b_i32 = b_cnt as i32;
        let stream = self.cuda.compute_stream;

        self.kernels.q4_mtp_eh_concat_q8_1(
            &self.cuda, self.scratch.cur.ptr, h_in_ptr, m.enorm.ptr, m.hnorm.ptr,
            self.scratch.mtp_eh_q8.ptr, dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
        )?;
        self.kernels.gemv(
            &self.cuda, m.eh_proj.ty, m.eh_proj.buf.ptr, 0, self.scratch.mtp_eh_q8.ptr,
            self.scratch.mtp_res_hc.ptr, 0, dim as i32, (2 * dim) as i32, (b_cnt * hc) as i32, false, stream,
        )?;
        self.launch_hc_mix(self.scratch.mtp_res_hc.ptr, &m.layer.hc_attn, true, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, b_i32)?;
        let MixerWeights::FullAttn { wq, wk, wv, wo, q_norm, k_norm, .. } = &m.layer.mixer else {
            unreachable!()
        };
        let h = self.cfg.n_heads as i32;
        let hkv = self.cfg.n_kv_heads as i32;
        let hd = self.cfg.head_dim as i32;
        let q_full_dim = h * hd * 2;
        let kv_dim = hkv * hd;
        if wq.ty == GgmlType::Q8_0 && wk.ty == GgmlType::Q8_0 && wv.ty == GgmlType::Q8_0 {
            self.kernels.gemv_qkv_q8_0(
                &self.cuda, wq.buf.ptr, wk.buf.ptr, wv.buf.ptr, 0, 0, 0,
                self.scratch.cur_q8.ptr, self.scratch.qkvz.ptr, self.scratch.attn_k.ptr, self.scratch.attn_v.ptr,
                q_full_dim, kv_dim, kv_dim, dim as i32, b_i32, stream,
            )?;
        } else {
            self.kernels.gemv(&self.cuda, wq.ty, wq.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.qkvz.ptr, 0, q_full_dim, dim as i32, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, wk.ty, wk.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.attn_k.ptr, 0, kv_dim, dim as i32, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, wv.ty, wv.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.attn_v.ptr, 0, kv_dim, dim as i32, b_i32, false, stream)?;
        }
        let q_ptr = self.scratch.conv_out.ptr;
        let gate_ptr = self.scratch.conv_out.ptr + (b_cnt * (h * hd) as usize * 4) as u64;
        self.kernels.q4_q_gate_deinterleave(&self.cuda, self.scratch.qkvz.ptr, q_ptr, gate_ptr, h, hd, b_i32, stream)?;
        self.kernels.qk_norm_rope_kv_update_f16(
            &self.cuda, q_ptr, self.scratch.attn_k.ptr, self.scratch.attn_v.ptr,
            q_norm.ptr, k_norm.ptr, m.k_cache.ptr, m.v_cache.ptr,
            h, hkv, hd, self.cfg.rope_dim as i32, self.cfg.rms_eps,
            mtp_start_pos as i32, d_pos_ptr, self.max_seq as i32, b_i32,
            self.cfg.rope_base, 1.0, 0.0, 1.0, 32.0, 1.0, 0, 0, stream,
        )?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        self.kernels.gqa_attention_f16(
            &self.cuda, q_ptr, m.k_cache.ptr, m.v_cache.ptr, 0, gate_ptr, 0, self.scratch.gdn_q8.ptr,
            h, hkv, hd, mtp_start_pos as i32, d_pos_ptr, 0, scale, b_i32, stream,
        )?;
        self.kernels.gemv(&self.cuda, wo.ty, wo.buf.ptr, 0, self.scratch.gdn_q8.ptr, self.scratch.blk_out.ptr, 0, dim as i32, h * hd, b_i32, false, stream)?;
        self.kernels.q4_hc_post_combine(&self.cuda, self.scratch.mtp_res_hc.ptr, self.scratch.blk_out.ptr, self.scratch.hc_inject.ptr, dim as i32, hc as i32, b_i32, stream)?;
        self.launch_hc_mix(self.scratch.mtp_res_hc.ptr, &m.layer.hc_ffn, true, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, b_i32)?;
        self.kernels.gemv(&self.cuda, m.layer.router.ty, m.layer.router.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.router.ptr, 0, n_exp as i32, dim as i32, b_i32, false, stream)?;
        self.cuda.d2h_async(self.scratch.h_router.ptr, self.scratch.router.ptr, b_cnt * n_exp * 4, stream)?;
        self.cuda.d2h_async(self.scratch.h_cur.ptr, self.scratch.cur.ptr, b_cnt * dim * 4, stream)?;
        if with_host_signal {
            self.kernels.signal_host_flag(&self.cuda, self.scratch.h_sync_flag.dev_ptr, self.scratch.h_sync_target.dev_ptr, stream)?;
        }
        if b_cnt == 1 && m.layer.shexp_gate.ty == GgmlType::Q8_0 && m.layer.shexp_up.ty == GgmlType::Q8_0 {
            self.kernels.gemv_gate_up_dual_q8_0_b1(
                &self.cuda, m.layer.shexp_gate.buf.ptr, m.layer.shexp_up.buf.ptr,
                self.scratch.cur_q8.ptr, self.scratch.shexp_g.ptr, self.scratch.shexp_u.ptr,
                self.cfg.shexp_ffn_dim as i32, dim as i32, stream,
            )?;
        } else {
            self.kernels.gemv(&self.cuda, m.layer.shexp_gate.ty, m.layer.shexp_gate.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.shexp_g.ptr, 0, self.cfg.shexp_ffn_dim as i32, dim as i32, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, m.layer.shexp_up.ty, m.layer.shexp_up.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.shexp_u.ptr, 0, self.cfg.shexp_ffn_dim as i32, dim as i32, b_i32, false, stream)?;
        }
        self.kernels.swiglu_and_q8_1(&self.cuda, self.scratch.shexp_g.ptr, self.scratch.shexp_u.ptr, self.scratch.shexp_q8.ptr, self.cfg.shexp_ffn_dim as i32, b_i32, stream)?;
        self.kernels.gemv(&self.cuda, m.layer.shexp_down.ty, m.layer.shexp_down.buf.ptr, 0, self.scratch.shexp_q8.ptr, self.scratch.shexp_out.ptr, 0, dim as i32, self.cfg.shexp_ffn_dim as i32, b_i32, false, stream)?;
        self.kernels.vec_zero(&self.cuda, self.scratch.blk_out.ptr, (b_cnt * dim) as i32, stream)?;
        self.kernels.q4_shexp_gate_add(&self.cuda, self.scratch.cur.ptr, m.layer.shexp_gate_inp.ptr, self.scratch.shexp_out.ptr, self.scratch.blk_out.ptr, dim as i32, b_i32, stream)?;
        Ok(())
    }

    /// Execute built-in MTP `blk.40` for `tokens[0..B]` paired with hidden states `h_in_ptr [B, 8192]` at `mtp_start_pos`.
    /// CUDA-Graphed on decode (early zero-trap signal overlapping shexp behind CPU+NVMe + wave-overlapped NVMe<->CPU)!
    fn forward_mtp_tokens(
        &mut self,
        tokens: &[u32],
        h_in_ptr: CuDevicePtr,
        mtp_start_pos: usize,
        compute_logits: bool,
        stats: &mut RunStats,
        is_decode: bool,
    ) -> Result<Option<(u32, f32)>, String> {
        if self.mtp.is_none() {
            return Err("MTP block not loaded".into());
        }
        let b_cnt = tokens.len();
        if b_cnt == 0 || b_cnt > self.scratch.max_batch {
            return Err(format!("MTP batch size {b_cnt} invalid"));
        }
        let dim = self.cfg.dim;
        let hc = self.cfg.hc_mult;
        let effn = self.cfg.expert_ffn_dim;
        let n_exp = self.cfg.n_experts;
        let top_k = self.cfg.n_experts_used;
        let b_i32 = b_cnt as i32;
        let stream = self.cuda.compute_stream;
        let no_graph = std::env::var("FERROUS_QWEN4_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        let use_graphs = !no_graph && is_decode && b_cnt <= 8
            && (h_in_ptr == self.scratch.res_hc.ptr || h_in_ptr == self.scratch.mtp_res_hc.ptr);

        self.fetch_tok_embeds(tokens)?;
        self.cuda.h2d_async(self.scratch.cur.ptr, self.scratch.h_emb.ptr, b_cnt * dim * 4, stream)?;

        // 0. Fast-path KV-only catchup when `compute_logits == false`! (~0.08 ms async GPU, 0 MoE / 0 CPU / 0 NVMe!)
        if !compute_logits {
            if use_graphs && h_in_ptr == self.scratch.res_hc.ptr {
                unsafe { *(self.scratch.h_pos.ptr as *mut i32).add(1) = mtp_start_pos as i32; }
                self.cuda.h2d_async(self.scratch.d_pos.ptr + 4, unsafe { self.scratch.h_pos.ptr.add(4) }, 4, stream)?;
                if !self.mtp_kv_only_graphs.contains_key(&b_cnt) {
                    self.cuda.sync_stream(stream)?;
                    self.cuda.stream_begin_capture(stream)?;
                    self.launch_mtp_kv_only_ops(h_in_ptr, b_cnt, 0, self.scratch.d_pos.ptr + 4)?;
                    let g = self.cuda.stream_end_capture(stream)?;
                    let exec = self.cuda.graph_instantiate(g)?;
                    self.mtp_kv_only_graphs.insert(b_cnt, exec);
                }
                let exec = self.mtp_kv_only_graphs[&b_cnt];
                self.cuda.graph_launch(exec, stream)?;
            } else {
                self.launch_mtp_kv_only_ops(h_in_ptr, b_cnt, mtp_start_pos, 0)?;
                if !is_decode {
                    self.cuda.sync_stream(stream)?;
                }
            }
            if let Some(ref mut m) = self.mtp {
                m.kv_pos = mtp_start_pos + b_cnt;
            }
            return Ok(None);
        }

        // 1. MTP Pre-MoE GPU pass (CUDA-Graphed + Early Zero-Trap Signal on decode!)
        if use_graphs {
            unsafe { *(self.scratch.h_pos.ptr as *mut i32).add(1) = mtp_start_pos as i32; }
            self.cuda.h2d_async(self.scratch.d_pos.ptr + 4, unsafe { self.scratch.h_pos.ptr.add(4) }, 4, stream)?;
            let gkey = (b_cnt, h_in_ptr == self.scratch.mtp_res_hc.ptr);
            if !self.mtp_pre_graphs.contains_key(&gkey) {
                self.cuda.sync_stream(stream)?;
                self.cuda.stream_begin_capture(stream)?;
                self.launch_mtp_pre_ops(h_in_ptr, b_cnt, 0, self.scratch.d_pos.ptr + 4, true)?;
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                self.mtp_pre_graphs.insert(gkey, exec);
            }
            let target = self.arm_sync_target();
            let exec = self.mtp_pre_graphs[&gkey];
            self.cuda.graph_launch(exec, stream)?;
            self.spin_wait_sync(target)?;
        } else {
            self.launch_mtp_pre_ops(h_in_ptr, b_cnt, mtp_start_pos, 0, false)?;
            self.cuda.sync_stream(stream)?;
        }

        // 2. MTP MoE (Q8_0 experts in dedicated RAM cache + Wave-by-Wave Overlapped Direct NVMe!)
        let expert_routes = Self::route_softmax_topk(self.scratch.h_router.as_f32_slice(), n_exp, top_k, b_cnt);
        let has_any_cpu = {
            let m = self.mtp.as_mut().unwrap();
            let mut ram_hits: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
            let mut misses: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            let mut prot: Vec<usize> = Vec::new();
            for (eid, routes) in expert_routes {
                let key = ExpertKey { layer: 0, expert: eid as u16 };
                if let Some(slot) = m.ram_cache.touch(key) {
                    prot.push(slot);
                    ram_hits.push((eid, slot, routes));
                } else {
                    misses.push((eid, routes));
                }
            }
            let any = !ram_hits.is_empty() || !misses.is_empty();
            if misses.is_empty() {
                if !ram_hits.is_empty() {
                    Self::run_cpu_moe_jobs(
                        &self.cpu_pool, &m.ram_cache, &m.layer.moe_expert_locs,
                        m.layer.moe_gate_ty, m.layer.moe_up_ty, m.layer.moe_down_ty,
                        dim, effn, b_cnt,
                        self.scratch.h_cur.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                        &mut self.cpu_gate, self.scratch.h_moe_delta.as_f32_mut_slice(),
                        &ram_hits, true,
                    );
                }
            } else {
                let n_miss = misses.len();
                let mut alloc_slots = Vec::with_capacity(n_miss);
                let mut raw_reqs = Vec::with_capacity(n_miss * 3);
                for &(eid, _) in &misses {
                    let key = ExpertKey { layer: 0, expert: eid as u16 };
                    let slot = m.ram_cache.alloc_slot(key, &prot);
                    prot.push(slot);
                    alloc_slots.push(slot);
                    let loc = m.layer.moe_expert_locs[eid];
                    let (gp, gc, up, uc, dp, dc) = m.ram_cache.slot_direct_raw_ptrs(slot);
                    raw_reqs.push(DirectReadRaw { file_offset: loc.gate_off, raw_dst: gp, raw_cap: gc, exact_len: loc.gate_bytes });
                    raw_reqs.push(DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes });
                    raw_reqs.push(DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes });
                }
                let wave_exps = if n_miss <= 3 { n_miss } else { 3 };
                let mut skips_all = vec![[0u16; 3]; n_miss];
                let w0 = wave_exps.min(n_miss);
                let (n0, sk0) = m.nvme_reader.submit_direct_wave(&raw_reqs[..w0 * 3])?;
                for k in 0..n0 {
                    skips_all[k / 3][k % 3] = sk0[k];
                }
                let mut delta_init = !ram_hits.is_empty();
                if delta_init {
                    Self::run_cpu_moe_jobs(
                        &self.cpu_pool, &m.ram_cache, &m.layer.moe_expert_locs,
                        m.layer.moe_gate_ty, m.layer.moe_up_ty, m.layer.moe_down_ty,
                        dim, effn, b_cnt,
                        self.scratch.h_cur.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                        &mut self.cpu_gate, self.scratch.h_moe_delta.as_f32_mut_slice(),
                        &ram_hits, true,
                    );
                }
                let mut miss_iter = misses.into_iter().zip(alloc_slots.iter().copied());
                let mut cur_e0 = 0usize;
                let mut cur_e1 = w0;
                loop {
                    let io_b = m.nvme_reader.finish_direct_wave()?;
                    if is_decode { stats.nvme_bytes_read += io_b; }
                    for idx_e in cur_e0..cur_e1 {
                        m.ram_cache.set_head_skips(alloc_slots[idx_e], skips_all[idx_e]);
                    }
                    let mut wjobs = Vec::with_capacity(cur_e1 - cur_e0);
                    for _ in cur_e0..cur_e1 {
                        if let Some(((eid, routes), sl)) = miss_iter.next() {
                            wjobs.push((eid, sl, routes));
                        }
                    }
                    let has_next = cur_e1 < n_miss;
                    let next_e0 = cur_e1;
                    let next_e1 = (cur_e1 + wave_exps).min(n_miss);
                    if has_next {
                        let (ns, sk) = m.nvme_reader.submit_direct_wave(&raw_reqs[next_e0 * 3..next_e1 * 3])?;
                        for k in 0..ns {
                            let ak = next_e0 * 3 + k;
                            skips_all[ak / 3][ak % 3] = sk[k];
                        }
                    }
                    Self::run_cpu_moe_jobs(
                        &self.cpu_pool, &m.ram_cache, &m.layer.moe_expert_locs,
                        m.layer.moe_gate_ty, m.layer.moe_up_ty, m.layer.moe_down_ty,
                        dim, effn, b_cnt,
                        self.scratch.h_cur.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                        &mut self.cpu_gate, self.scratch.h_moe_delta.as_f32_mut_slice(),
                        &wjobs, !delta_init,
                    );
                    delta_init = true;
                    if !has_next { break; }
                    cur_e0 = next_e0;
                    cur_e1 = next_e1;
                }
            }
            m.kv_pos = mtp_start_pos + b_cnt;
            any
        };

        // 3. MTP Post-MoE + Optional HC Head + LM Head (1 CUDA Graph launch on decode!)
        if use_graphs {
            unsafe {
                std::ptr::write_volatile(self.scratch.h_moe_delta_flag.ptr as *mut u32, if has_any_cpu { 1 } else { 0 });
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let pkey = (b_cnt, compute_logits);
            if !self.mtp_post_graphs.contains_key(&pkey) {
                self.cuda.sync_stream(stream)?;
                self.cuda.stream_begin_capture(stream)?;
                self.kernels.vec_add_if_flag(
                    &self.cuda,
                    self.scratch.blk_out.ptr,
                    self.scratch.h_moe_delta.dev_ptr,
                    self.scratch.h_moe_delta_flag.dev_ptr,
                    b_i32 * dim as i32,
                    stream,
                )?;
                self.kernels.q4_hc_post_combine(&self.cuda, self.scratch.mtp_res_hc.ptr, self.scratch.blk_out.ptr, self.scratch.hc_inject.ptr, dim as i32, hc as i32, b_i32, stream)?;
                if compute_logits {
                    let m = self.mtp.as_ref().unwrap();
                    let last_hc = self.scratch.mtp_res_hc.ptr + ((b_cnt - 1) * hc * dim * 4) as u64;
                    self.launch_hc_mix(last_hc, &m.hc_head, false, 0, self.scratch.cur_q8.ptr, 1)?;
                    self.kernels.gemv(&self.cuda, self.lm_head.ty, self.lm_head.buf.ptr, 0, self.scratch.cur_q8.ptr, self.scratch.logits.ptr, 0, self.cfg.vocab_size as i32, dim as i32, 1, false, stream)?;
                    self.kernels.q4_argmax_prob(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.scratch.argmax_prob.ptr, self.cfg.vocab_size as i32, 1, stream)?;
                    self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, 4, stream)?;
                    self.cuda.d2h_async(self.scratch.h_argmax_prob.ptr, self.scratch.argmax_prob.ptr, 4, stream)?;
                    self.kernels.signal_host_flag(&self.cuda, self.scratch.h_sync_flag.dev_ptr, self.scratch.h_sync_target.dev_ptr, stream)?;
                }
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                self.mtp_post_graphs.insert(pkey, exec);
            }
            let exec = self.mtp_post_graphs[&pkey];
            if compute_logits {
                let target = self.arm_sync_target();
                self.cuda.graph_launch(exec, stream)?;
                self.spin_wait_sync(target)?;
                let tok = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
                let prob = unsafe { *(self.scratch.h_argmax_prob.ptr as *const f32) };
                return Ok(Some((tok, prob)));
            } else {
                // 100% async — next step runs on same stream!
                self.cuda.graph_launch(exec, stream)?;
                return Ok(None);
            }
        }

        // Ungraphed fallback (prefill / NO_GRAPH)
        self.cuda.h2d_async(self.scratch.moe_delta.ptr, self.scratch.h_moe_delta.ptr, b_cnt * dim * 4, stream)?;
        self.kernels.vec_add(&self.cuda, self.scratch.blk_out.ptr, self.scratch.moe_delta.ptr, (b_cnt * dim) as i32, stream)?;
        self.kernels.q4_hc_post_combine(&self.cuda, self.scratch.mtp_res_hc.ptr, self.scratch.blk_out.ptr, self.scratch.hc_inject.ptr, dim as i32, hc as i32, b_i32, stream)?;

        if !compute_logits {
            self.cuda.sync_stream(stream)?;
            return Ok(None);
        }

        let m = self.mtp.as_ref().unwrap();
        let last_hc = self.scratch.mtp_res_hc.ptr + ((b_cnt - 1) * hc * dim * 4) as u64;
        self.launch_hc_mix(last_hc, &m.hc_head, false, 0, self.scratch.cur_q8.ptr, 1)?;
        self.kernels.gemv(&self.cuda, self.lm_head.ty, self.lm_head.buf.ptr, 0, self.scratch.cur_q8.ptr, self.scratch.logits.ptr, 0, self.cfg.vocab_size as i32, dim as i32, 1, false, stream)?;
        self.kernels.q4_argmax_prob(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.scratch.argmax_prob.ptr, self.cfg.vocab_size as i32, 1, stream)?;
        self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, 4, stream)?;
        self.cuda.d2h_async(self.scratch.h_argmax_prob.ptr, self.scratch.argmax_prob.ptr, 4, stream)?;
        self.cuda.sync_stream(stream)?;
        let tok = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
        let prob = unsafe { *(self.scratch.h_argmax_prob.ptr as *const f32) };
        Ok(Some((tok, prob)))
    }

    pub fn logits_row_mut(&mut self, row: usize) -> &mut [f32] {
        let v = self.cfg.vocab_size;
        &mut self.scratch.h_logits.as_f32_mut_slice()[row * v..(row + 1) * v]
    }

    pub fn argmax_row(&self, row: usize) -> u32 {
        unsafe { *(self.scratch.h_argmax.ptr as *const i32).add(row) as u32 }
    }

    /// Unified generation loop for Qwen4-35B-A3B supporting:
    /// - `SpecMode::None`: B=1 decode
    /// - `SpecMode::Ngram`: zero-VRAM multi-order N-Gram speculative verification (with zero-copy GDN rollback!)
    /// - `SpecMode::Mtp { k }`: Built-in `blk.40` MTP speculative drafting + parallel target verification!
    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler: &mut Sampler,
        spec_mode: SpecMode,
        mut on_token: impl FnMut(u32, &Tokenizer),
    ) -> Result<(Vec<u32>, RunStats), String> {
        let mut stats = RunStats::default();
        if prompt_tokens.is_empty() {
            return Err("Prompt tokenized to 0 tokens".into());
        }
        self.reset_cache()?;
        let mut history: Vec<u32> = Vec::with_capacity(prompt_tokens.len() + max_new_tokens);
        let greedy_fast = sampler.cfg.temperature <= 1e-6 && sampler.cfg.repeat_penalty <= 1.0001;
        let use_mtp = matches!(spec_mode, SpecMode::Mtp { .. }) && self.mtp.is_some();
        let use_dflash = matches!(spec_mode, SpecMode::DFlash2 { .. }) && self.dflash.is_some();

        // 1. Prompt Prefill (in chunks of max_batch, keeping MTP KV synced if enabled!)
        let t_prompt = Instant::now();
        let max_b = self.scratch.max_batch;
        let hc_dim_bytes = self.cfg.hc_mult * self.cfg.dim * 4;
        let mut first_tok: u32 = 0;
        let mut idx = 0usize;
        while idx < prompt_tokens.len() {
            let end = (idx + max_b).min(prompt_tokens.len());
            let chunk = &prompt_tokens[idx..end];
            let is_last = end == prompt_tokens.len();
            let (gpu_arg, _) = self.forward_tokens(chunk, false, greedy_fast && is_last, true, &mut stats)?;
            if use_dflash {
                if let Some(ref mut df) = self.dflash {
                    df.inject_target_features(idx, chunk.len())?;
                }
            }
            if use_mtp {
                // MTP catch-up: pair tok[k] at pos idx+k with h_prev (pending_h for k=0, h_nextn[k-1] for k>0)!
                // Build shifted h buffer in `scratch.hc_gate [chunk.len(), 8192]` (unused outside HC mix!)
                let stream = self.cuda.compute_stream;
                self.cuda.d2d_async(self.scratch.hc_gate.ptr, self.scratch.pending_h.ptr, hc_dim_bytes, stream)?;
                if chunk.len() > 1 {
                    self.cuda.d2d_async(
                        self.scratch.hc_gate.ptr + hc_dim_bytes as u64,
                        self.scratch.h_nextn.ptr,
                        (chunk.len() - 1) * hc_dim_bytes,
                        stream,
                    )?;
                }
                // Stash last h_nextn of this chunk into pending_h for next chunk / first draft!
                self.cuda.d2d_async(
                    self.scratch.pending_h.ptr,
                    self.scratch.h_nextn.ptr + ((chunk.len() - 1) * hc_dim_bytes) as u64,
                    hc_dim_bytes,
                    stream,
                )?;
                self.cuda.sync_stream(stream)?;
                // Copy shifted h into scratch.res_hc so hc_gate isn't clobbered during MTP HC mix!
                self.cuda.d2d_async(self.scratch.res_hc.ptr, self.scratch.hc_gate.ptr, chunk.len() * hc_dim_bytes, stream)?;
                self.cuda.sync_stream(stream)?;
                let _ = self.forward_mtp_tokens(chunk, self.scratch.res_hc.ptr, idx, false, &mut stats, false)?;
            }
            if is_last {
                first_tok = if let Some(t) = gpu_arg {
                    t
                } else {
                    let logits = self.logits_row_mut(0);
                    sampler.sample(logits, &history)
                };
            }
            idx = end;
        }
        let t_p = dur_s(t_prompt.elapsed());
        stats.prompt_tokens = prompt_tokens.len();
        stats.prompt_time_s = t_p;
        stats.ttft_ms = t_p * 1000.0;

        history.extend_from_slice(prompt_tokens);
        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut cur_tok = first_tok;
        generated.push(cur_tok);
        history.push(cur_tok);
        on_token(cur_tok, &self.tokenizer);
        if self.tokenizer.is_stop(cur_tok) || generated.len() >= max_new_tokens {
            stats.peak_vram_bytes = self.cuda.peak_allocated_bytes();
            stats.peak_ram_bytes = get_process_ram_bytes().1;
            return Ok((generated, stats));
        }

        // 2. Decode Loop
        let t_dec = Instant::now();
        let mut first5_done = false;
        let mut first5_elapsed = 0.0f64;

        while generated.len() < max_new_tokens && self.kv_pos + 1 < self.max_seq {
            let remaining = max_new_tokens - generated.len();
            let avail_ctx = self.max_seq.saturating_sub(self.kv_pos + 1);
            let max_k = remaining.saturating_sub(1).min(avail_ctx.saturating_sub(1)).min(self.scratch.max_batch - 1);

            let mut drafted: Vec<u32> = Vec::new();
            let mut mtp_ran_cur_tok = false;

            if max_k >= 1 {
                match spec_mode {
                    SpecMode::DFlash2 { k } if use_dflash => {
                        // Keep draft block size fixed (`k_fixed`) so DFlash2's CUDA Graph is captured ONCE (0 tail recapture!),
                        // then trim drafted tokens to `max_k` (or keep full `k_fixed` when ctx allows so verify graph is reused!).
                        let k_ctx = avail_ctx.saturating_sub(1).min(self.scratch.max_batch - 1).min(7);
                        let k_fixed = k.min(k_ctx);
                        let t_dr = Instant::now();
                        let pos0 = self.kv_pos;
                        let mask_id = self.dflash.as_ref().unwrap().cfg.mask_token_id;
                        let mut blk_toks = Vec::with_capacity(1 + k_fixed);
                        blk_toks.push(cur_tok);
                        blk_toks.resize(1 + k_fixed, mask_id);
                        self.fetch_tok_embeds(&blk_toks)?;
                        let p_min: f32 = std::env::var("FERROUS_DFLASH_PMIN")
                            .ok()
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(0.55);
                        let raw_drafts = self.dflash.as_mut().unwrap().draft_block(
                            cur_tok,
                            pos0,
                            k_fixed,
                            p_min,
                            self.scratch.h_emb.ptr,
                            self.lm_head.ty,
                            self.lm_head.buf.ptr,
                            self.scratch.logits.ptr,
                            self.cfg.vocab_size,
                        )?;
                        for dt in raw_drafts {
                            if self.tokenizer.is_stop(dt) {
                                break;
                            }
                            drafted.push(dt);
                        }
                        stats.t_spec_draft_s += dur_s(t_dr.elapsed());
                    }
                    SpecMode::Mtp { k } if use_mtp => {
                        let k_eff = k.min(max_k).min(4);
                        let t_dr = Instant::now();
                        let pos0 = self.kv_pos;
                        let stream = self.cuda.compute_stream;
                        // Step 0: (cur_tok, pending_h) at pos0 -> predicts draft_0 & outputs mtp_res_hc[0]
                        let mut tok_in = cur_tok;
                        self.cuda.d2d_async(self.scratch.res_hc.ptr, self.scratch.pending_h.ptr, hc_dim_bytes, stream)?;
                        let p_min_env: Option<f32> = std::env::var("FERROUS_MTP_PMIN").ok().and_then(|s| s.parse().ok());
                        for step in 0..k_eff {
                            let h_ptr = if step == 0 { self.scratch.res_hc.ptr } else { self.scratch.mtp_res_hc.ptr };
                            if let Some((dtok, prob)) = self.forward_mtp_tokens(&[tok_in], h_ptr, pos0 + step, true, &mut stats, true)? {
                                if step == 0 {
                                    mtp_ran_cur_tok = true;
                                }
                                let p_min = p_min_env.unwrap_or(if step == 0 { 0.45 } else { 0.50 });
                                if self.tokenizer.is_stop(dtok) || prob < p_min {
                                    break;
                                }
                                drafted.push(dtok);
                                tok_in = dtok;
                            } else {
                                break;
                            }
                        }
                        stats.t_spec_draft_s += dur_s(t_dr.elapsed());
                    }
                    SpecMode::Ngram { n, k } => {
                        drafted = propose_ngram(&history, n, k.min(max_k));
                    }
                    _ => {}
                }
            }

            if drafted.is_empty() {
                // Standard B=1 decode step
                let pos0 = self.kv_pos;
                let (gpu_arg, _) = self.forward_tokens(&[cur_tok], true, greedy_fast, true, &mut stats)?;
                if use_dflash {
                    let t_inj = Instant::now();
                    if let Some(ref mut df) = self.dflash {
                        df.inject_target_features(pos0, 1)?;
                    }
                    stats.t_spec_draft_s += dur_s(t_inj.elapsed());
                }
                let next_tok = if let Some(t) = gpu_arg {
                    t
                } else {
                    let logits = self.logits_row_mut(0);
                    sampler.sample(logits, &history)
                };
                if use_mtp {
                    let stream = self.cuda.compute_stream;
                    if !mtp_ran_cur_tok {
                        self.cuda.d2d_async(self.scratch.res_hc.ptr, self.scratch.pending_h.ptr, hc_dim_bytes, stream)?;
                        let _ = self.forward_mtp_tokens(&[cur_tok], self.scratch.res_hc.ptr, pos0, false, &mut stats, true)?;
                    }
                    self.cuda.d2d_async(self.scratch.pending_h.ptr, self.scratch.h_nextn.ptr, hc_dim_bytes, stream)?;
                }
                generated.push(next_tok);
                history.push(next_tok);
                on_token(next_tok, &self.tokenizer);
                cur_tok = next_tok;
                if !first5_done && (generated.len() - 1) >= 5 {
                    first5_done = true;
                    first5_elapsed = dur_s(t_dec.elapsed());
                    stats.first5_tokens = generated.len() - 1;
                    stats.first5_time_s = first5_elapsed;
                }
                if self.tokenizer.is_stop(cur_tok) {
                    break;
                }
            } else {
                // Speculative verification: feed [cur_tok, drafted...] with commit=false, then zero-copy commit!
                let pos0 = self.kv_pos;
                let mut verify_in = Vec::with_capacity(1 + drafted.len());
                verify_in.push(cur_tok);
                verify_in.extend_from_slice(&drafted);

                let _ = self.forward_tokens(&verify_in, true, greedy_fast, false, &mut stats)?;
                stats.spec_steps += 1;
                stats.spec_drafted += drafted.len() as u64;

                let mut accepted = 0usize;
                let mut final_tok = 0u32;
                let mut hit_stop = false;
                let mut committed_slice: Vec<u32> = Vec::with_capacity(verify_in.len());
                committed_slice.push(cur_tok);

                for (j, &dtok) in drafted.iter().enumerate() {
                    let tgt_tok = if greedy_fast {
                        self.argmax_row(j)
                    } else {
                        let logits = self.logits_row_mut(j);
                        sampler.sample(logits, &history)
                    };
                    if tgt_tok == dtok {
                        accepted += 1;
                        stats.spec_accepted += 1;
                        generated.push(tgt_tok);
                        history.push(tgt_tok);
                        committed_slice.push(dtok);
                        on_token(tgt_tok, &self.tokenizer);
                        if self.tokenizer.is_stop(tgt_tok) || generated.len() >= max_new_tokens {
                            final_tok = tgt_tok;
                            hit_stop = true;
                            break;
                        }
                    } else {
                        generated.push(tgt_tok);
                        history.push(tgt_tok);
                        on_token(tgt_tok, &self.tokenizer);
                        final_tok = tgt_tok;
                        if self.tokenizer.is_stop(tgt_tok) || generated.len() >= max_new_tokens {
                            hit_stop = true;
                        }
                        break;
                    }
                }
                if !hit_stop && accepted == drafted.len() && generated.len() < max_new_tokens {
                    let bonus = if greedy_fast {
                        self.argmax_row(drafted.len())
                    } else {
                        let logits = self.logits_row_mut(drafted.len());
                        sampler.sample(logits, &history)
                    };
                    generated.push(bonus);
                    history.push(bonus);
                    on_token(bonus, &self.tokenizer);
                    final_tok = bonus;
                    if self.tokenizer.is_stop(bonus) {
                        hit_stop = true;
                    }
                }

                // Zero-copy commit exact `1 + accepted` tokens into GDN + Conv + PLE + KV!
                self.commit_speculative(&committed_slice)?;

                if use_dflash {
                    let t_inj = Instant::now();
                    if let Some(ref mut df) = self.dflash {
                        df.inject_target_features(pos0, committed_slice.len())?;
                    }
                    stats.t_spec_draft_s += dur_s(t_inj.elapsed());
                }

                // Sync MTP KV cache + pending_h = h_nextn[accepted]
                if use_mtp {
                    let t_sync = Instant::now();
                    let stream = self.cuda.compute_stream;
                    // Stash next pending_h = h_nextn[accepted] BEFORE running MTP catchup!
                    self.cuda.d2d_async(
                        self.scratch.pending_h.ptr,
                        self.scratch.h_nextn.ptr + (accepted * hc_dim_bytes) as u64,
                        hc_dim_bytes,
                        stream,
                    )?;
                    if accepted > 0 {
                        // Catch up MTP KV for accepted draft tokens at pos0+1 .. pos0+accepted using TRUE h_nextn[0..accepted]!
                        self.cuda.d2d_async(self.scratch.res_hc.ptr, self.scratch.h_nextn.ptr, accepted * hc_dim_bytes, stream)?;
                        let _ = self.forward_mtp_tokens(&drafted[..accepted], self.scratch.res_hc.ptr, pos0 + 1, false, &mut stats, true)?;
                    } else if let Some(ref mut m) = self.mtp {
                        m.kv_pos = pos0 + 1;
                    }
                    stats.t_spec_draft_s += dur_s(t_sync.elapsed());
                }

                cur_tok = final_tok;
                if !first5_done && (generated.len() - 1) >= 5 {
                    first5_done = true;
                    first5_elapsed = dur_s(t_dec.elapsed());
                    stats.first5_tokens = generated.len() - 1;
                    stats.first5_time_s = first5_elapsed;
                }
                if hit_stop {
                    break;
                }
            }
        }

        let total_dec_s = dur_s(t_dec.elapsed());
        let dec_n = generated.len().saturating_sub(1);
        stats.decode_tokens = dec_n;
        stats.decode_time_s = total_dec_s;
        if first5_done && dec_n > stats.first5_tokens {
            stats.steady_tokens = dec_n - stats.first5_tokens;
            stats.steady_time_s = (total_dec_s - first5_elapsed).max(1e-9);
        } else {
            stats.first5_tokens = dec_n;
            stats.first5_time_s = total_dec_s;
        }
        stats.peak_vram_bytes = self.cuda.peak_allocated_bytes();
        stats.peak_ram_bytes = get_process_ram_bytes().1;
        Ok((generated, stats))
    }
}

impl Drop for Qwen4Model {
    fn drop(&mut self) {
        let _ = self.finish_pending_prefetch(&[], None, false);
        let _ = self.flush_pending_demote();
        let _ = self.cuda.sync_stream(self.cuda.compute_stream);
        let _ = self.cuda.sync_stream(self.cuda.copy_stream);
        for (_, g) in self.trunk_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.head_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.moe_indirect_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.commit_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.mtp_pre_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.mtp_post_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.mtp_kv_only_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        self.vram_exp_cache.free_with(&self.cuda);
        self.scratch.free_with(&self.cuda);
        self.output_hc.norm.free_with(&self.cuda);
        self.output_hc.down_inject.buf.free_with(&self.cuda);
        self.output_hc.up.buf.free_with(&self.cuda);
        self.lm_head.buf.free_with(&self.cuda);
        if let Some(ref mut pw) = self.ple_weights {
            pw.key.buf.free_with(&self.cuda);
            pw.value.buf.free_with(&self.cuda);
            pw.norm_key.free_with(&self.cuda);
            pw.norm_query.free_with(&self.cuda);
            pw.norm_conv.free_with(&self.cuda);
            pw.conv1d_f32.free_with(&self.cuda);
            pw.state.free_with(&self.cuda);
            pw.pending.free_with(&self.cuda);
        }
        for st in &mut self.gdn_states {
            st.s_state.free_with(&self.cuda);
            st.conv.free_with(&self.cuda);
            st.conv_pend.free_with(&self.cuda);
            st.pend_k.free_with(&self.cuda);
            st.pend_v.free_with(&self.cuda);
            st.pend_gb.free_with(&self.cuda);
        }
        for kc in &mut self.attn_k_caches { kc.free_with(&self.cuda); }
        for vc in &mut self.attn_v_caches { vc.free_with(&self.cuda); }
        let free_layer = |l: &mut Qwen4Layer, ctx: &CudaContext| {
            l.hc_attn.norm.free_with(ctx);
            l.hc_attn.down_inject.buf.free_with(ctx);
            l.hc_attn.up.buf.free_with(ctx);
            l.hc_ffn.norm.free_with(ctx);
            l.hc_ffn.down_inject.buf.free_with(ctx);
            l.hc_ffn.up.buf.free_with(ctx);
            match &mut l.mixer {
                MixerWeights::Gdn { qkv_gate, beta_alpha, conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out, .. } => {
                    qkv_gate.buf.free_with(ctx);
                    beta_alpha.buf.free_with(ctx);
                    conv1d.free_with(ctx);
                    ssm_dt.free_with(ctx);
                    ssm_a.free_with(ctx);
                    ssm_norm.free_with(ctx);
                    ssm_out.buf.free_with(ctx);
                }
                MixerWeights::FullAttn { wq, wk, wv, wo, q_norm, k_norm, .. } => {
                    wq.buf.free_with(ctx);
                    wk.buf.free_with(ctx);
                    wv.buf.free_with(ctx);
                    wo.buf.free_with(ctx);
                    q_norm.free_with(ctx);
                    k_norm.free_with(ctx);
                }
            }
            l.router.buf.free_with(ctx);
            l.shexp_gate_inp.free_with(ctx);
            l.shexp_gate.buf.free_with(ctx);
            l.shexp_up.buf.free_with(ctx);
            l.shexp_down.buf.free_with(ctx);
        };
        for l in &mut self.layers {
            free_layer(l, &self.cuda);
        }
        if let Some(ref mut m) = self.mtp {
            m.eh_proj.buf.free_with(&self.cuda);
            m.enorm.free_with(&self.cuda);
            m.hnorm.free_with(&self.cuda);
            m.hc_head.norm.free_with(&self.cuda);
            m.hc_head.down_inject.buf.free_with(&self.cuda);
            m.hc_head.up.buf.free_with(&self.cuda);
            m.k_cache.free_with(&self.cuda);
            m.v_cache.free_with(&self.cuda);
            free_layer(&mut m.layer, &self.cuda);
        }
    }
}
