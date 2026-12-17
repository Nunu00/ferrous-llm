use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::cuda::{CuDevicePtr, CuGraphExec, CuStream, CudaContext, GpuBuf, MappedPinnedBuf, PinnedBuf};
use crate::gguf::{GgufFile, GgufValue, TensorInfo};
use crate::gpu_ops::{GpuKernels, MoeDownArgs16, MoeGateUpArgs16, MoeIndirectCtrl};
use crate::profiler::{RunStats, dur_s, get_process_ram_bytes, get_system_ram_bytes};
use crate::quant::{
    CpuPool, CpuQ8Block, GgmlType, axpy_f16_fast, dequantize_row, dot_f32_f16_fast,
    f32_slice_to_f16_fast, quantize_f32_to_cpu_q8, vec_dot_quant_2row_b1_dispatched,
    vec_dot_quant_multi_dispatched,
};
use crate::tiered::{
    AlignedLoadBuf, DenseNvmeArena, DirectNvmeReader, DirectReadRaw, DirectReadReq, ExpertDiskLoc,
    ExpertKey, RamExpertCache, VramExpertCache, VramExpertPtrs,
};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Qwen2,
    Qwen3,
    Llama,
    Qwen3Moe,
    Lfm2Moe,
    GptOss,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: ModelArch,
    pub n_layers: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub expert_ffn_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub rope_orig_ctx: usize,
    pub rope_mode: i32, // 0 = NeoX split, 1 = interleaved
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub leading_dense_blocks: usize,
    pub expert_gating_func: u32, // 1 = softmax, 2 = sigmoid
    pub sliding_window: usize,
    pub shortconv_l_cache: usize,
    pub kv_heads_per_layer: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub max_ctx: usize,
    pub vram_budget_mb: usize, // 0 = auto (free VRAM - 320 MiB)
    pub ram_cache_mb: usize,   // 0 = auto (safe fraction of available system RAM)
    pub cpu_threads: usize,    // 0 = auto (6 physical cores / 12 threads tuned)
    pub max_batch: usize,      // max batch size for prefill / speculative verification (default 16)
    pub force_cpu_only: bool,
    pub preload: bool,         // pre-warm Tier 0/1 MoE caches sequentially at load (eliminates cold-start ramp!)
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            max_ctx: 2048,
            vram_budget_mb: 0,
            ram_cache_mb: 0,
            cpu_threads: 0,
            max_batch: 16,
            force_cpu_only: false,
            preload: true,
        }
    }
}

pub struct GpuWeight {
    pub buf: GpuBuf,
    pub ty: GgmlType,
    pub rows: usize, // N (out_features)
    pub cols: usize, // K (in_features)
}

pub struct DenseLayerGpu {
    pub attn_norm: GpuBuf,
    pub attn_q: Option<GpuWeight>,
    pub attn_q_bias: Option<GpuBuf>,
    pub attn_k: Option<GpuWeight>,
    pub attn_k_bias: Option<GpuBuf>,
    pub attn_v: Option<GpuWeight>,
    pub attn_v_bias: Option<GpuBuf>,
    pub attn_o: Option<GpuWeight>,
    pub attn_o_bias: Option<GpuBuf>,
    pub attn_q_norm: Option<GpuBuf>,
    pub attn_k_norm: Option<GpuBuf>,
    pub attn_sinks: Option<GpuBuf>,
    // LFM2 ShortConv weights (when this layer is a shortconv block)
    pub sc_in_proj: Option<GpuWeight>,
    pub sc_conv_w: Option<GpuBuf>,
    pub sc_out_proj: Option<GpuWeight>,
    // Post-attention / FFN norm
    pub ffn_norm: GpuBuf,
    // Dense FFN (for dense models or leading dense blocks of LFM2)
    pub ffn_gate: Option<GpuWeight>,
    pub ffn_up: Option<GpuWeight>,
    pub ffn_down: Option<GpuWeight>,
    // MoE Router (pinned in VRAM for MoE layers)
    pub moe_router: Option<GpuWeight>,
    pub moe_router_bias: Option<GpuBuf>,
    pub moe_exp_probs_b: Option<Vec<f32>>, // CPU-side bias for LFM2 sigmoid routing
    // Per-expert F32 biases (gpt-oss) stored on CPU/GPU
    pub moe_gate_bias_cpu: Option<Vec<f32>>,
    pub moe_up_bias_cpu: Option<Vec<f32>>,
    pub moe_down_bias_cpu: Option<Vec<f32>>,
    pub moe_gate_bias_gpu: Option<GpuBuf>,
    pub moe_up_bias_gpu: Option<GpuBuf>,
    pub moe_down_bias_gpu: Option<GpuBuf>,
    // MoE Expert Tensor Metadata (types & disk locations)
    pub moe_gate_ty: GgmlType,
    pub moe_up_ty: GgmlType,
    pub moe_down_ty: GgmlType,
    pub moe_expert_locs: Vec<ExpertDiskLoc>,
    pub is_sliding_window: bool,
    pub is_moe: bool,
    pub is_shortconv: bool,
    pub has_attn: bool,
}

/// For dense models that exceed 4 GB VRAM (10B-24B+ dense):
/// Layers beyond the VRAM prefix live in 4K-aligned Tier 1 RAM arenas or stream via Tier 2 Ping-Pong NVMe!
/// The boundary layer (`l == gpu_layer_count`) can optionally split Attention (+ FFN Gate/Up) onto leftover VRAM
/// so ~99% of RTX 3050 VRAM is utilized with zero wasted capacity!
pub struct DenseLayerCpuMeta {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub attn_q: TensorInfo,
    pub attn_k: TensorInfo,
    pub attn_v: TensorInfo,
    pub attn_o: TensorInfo,
    pub attn_q_bias: Option<Vec<f32>>,
    pub attn_k_bias: Option<Vec<f32>>,
    pub attn_v_bias: Option<Vec<f32>>,
    pub attn_o_bias: Option<Vec<f32>>,
    pub attn_q_norm: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,
    pub ffn_gate: TensorInfo,
    pub ffn_up: TensorInfo,
    pub ffn_down: TensorInfo,
    // Optional partial-layer GPU split on the boundary layer (Attention, and optionally FFN Gate+Up!)
    pub boundary_gpu: Option<Box<DenseLayerGpu>>,
    pub boundary_has_ffn_gu: bool,
    // 4K-aligned Direct-I/O-loaded RAM arena (None = stream via Ping-Pong NVMe Direct I/O!)
    pub ram_arena: Option<DenseNvmeArena>,
}

impl DenseLayerCpuMeta {
    #[inline]
    pub fn cpu_exact_lens(&self) -> [usize; 7] {
        if self.boundary_has_ffn_gu {
            [0, 0, 0, 0, 0, 0, self.ffn_down.nbytes]
        } else if self.boundary_gpu.is_some() {
            [0, 0, 0, 0, self.ffn_gate.nbytes, self.ffn_up.nbytes, self.ffn_down.nbytes]
        } else {
            [
                self.attn_q.nbytes,
                self.attn_k.nbytes,
                self.attn_v.nbytes,
                self.attn_o.nbytes,
                self.ffn_gate.nbytes,
                self.ffn_up.nbytes,
                self.ffn_down.nbytes,
            ]
        }
    }
}

pub enum LayerStorage {
    Gpu(DenseLayerGpu),
    CpuTiered(DenseLayerCpuMeta),
}

pub struct ScratchBuffers {
    pub max_batch: usize,
    pub x: GpuBuf,           // [B, dim]
    pub xb: GpuBuf,          // [B, dim]
    pub xb2: GpuBuf,         // [B, max(dim, q_dim)]
    pub q: GpuBuf,           // [B, n_heads * head_dim]
    pub k: GpuBuf,           // [B, n_kv_heads * head_dim]
    pub v: GpuBuf,           // [B, n_kv_heads * head_dim]
    pub attn_out: GpuBuf,    // [B, n_heads * head_dim]
    pub sc_in: GpuBuf,       // [B, 3 * dim] (for LFM2)
    pub gate: GpuBuf,        // [B, max(ffn_dim, expert_ffn_dim)]
    pub up: GpuBuf,          // [B, max(ffn_dim, expert_ffn_dim)]
    pub moe_acc: GpuBuf,     // [B, dim]
    pub moe_tmp: GpuBuf,     // [B, dim]
    pub router_out: GpuBuf,  // [B, max(n_experts, 1)]
    pub shadow_router_out: GpuBuf, // [max(n_experts, 1)] Layer l+1 shadow-router logits!
    pub x_q8: GpuBuf,        // [B, max_k / 32 * 40] (layer input Q8_1 — never clobbered by MoE experts!)
    pub mid_q8: GpuBuf,      // [B, max_ffn / 32 * 40] (expert intermediate gate Q8_1!)
    pub logits: GpuBuf,      // [B, vocab_size]
    pub argmax_out: GpuBuf,  // [4 bytes]
    pub d_pos: GpuBuf,       // [4 bytes] dynamic KV position for CUDA Graph replay
    // Pinned & GPU-mapped host staging buffers for microsecond-latency D2H/H2D & zero-trap spin sync!
    pub h_x: PinnedBuf,
    pub h_moe_delta: MappedPinnedBuf,
    pub h_moe_delta_flag: MappedPinnedBuf,
    pub h_sync_flag: MappedPinnedBuf,
    pub h_sync_target: MappedPinnedBuf,
    pub h_moe_ctrl: [MappedPinnedBuf; 2],
    pub h_router: PinnedBuf,
    pub h_shadow_router: PinnedBuf,
    pub h_logits: PinnedBuf,
    pub h_argmax: PinnedBuf,
    pub h_pos: PinnedBuf,
}

pub struct KvCache {
    pub k_layers: Vec<Option<GpuBuf>>, // GPU layers only: [max_seq, n_kv_heads, head_dim] fp16
    pub v_layers: Vec<Option<GpuBuf>>,
    pub k_cpu_layers: Vec<Option<Vec<u16>>>, // CPU/NVMe dense layers: [max_seq, n_kv_heads, head_dim] fp16
    pub v_cpu_layers: Vec<Option<Vec<u16>>>,
    pub conv_states: Vec<Option<GpuBuf>>, // [l_cache - 1, dim] f32 for LFM2 shortconv
    pub pos: usize,
    pub max_seq: usize,
}

pub struct LlmModel {
    pub gguf: GgufFile,
    pub cfg: ModelConfig,
    pub tokenizer: Tokenizer,
    pub cuda: Arc<CudaContext>,
    pub kernels: Arc<GpuKernels>,
    pub cpu_pool: Arc<CpuPool>,

    // Token embeddings: mmap fallback + optional GPU copy (or zero-cost reuse of tied lm_head!)
    pub tok_emb_info: TensorInfo,
    pub tok_emb_gpu_ptr: CuDevicePtr, // 0 if CPU-only; points to lm_head (tied) or dedicated GpuBuf
    pub _tok_emb_gpu_buf: Option<GpuBuf>,
    pub output_norm: GpuBuf,
    pub lm_head: GpuWeight,

    pub layers: Vec<LayerStorage>,
    pub gpu_layer_count: usize,
    pub moe_whole_model_fits: bool,
    pub moe_shadow_prefetch_en: bool,
    pub kv: KvCache,
    pub scratch: ScratchBuffers,

    // 3-Tier MoE Engine (active for MoE architectures)
    pub vram_exp_cache: Option<VramExpertCache>,
    pub ram_exp_cache: Option<RamExpertCache>,
    pub nvme_reader: Option<DirectNvmeReader>,
    pending_demote: Option<(usize, ExpertKey, ExpertDiskLoc)>, // (ram_slot, evicted_key, loc) for 100% async D2H!
    pending_prefetch: Option<(usize, Vec<(ExpertKey, usize, [u16; 3])>)>, // (target_layer, [(key, ram_slot, head_skips)])
    prefetch_max_k: usize, // max predicted cold experts to shadow-prefetch per layer (default 2)

    // Tier 2 Double-Buffered Zero-Copy Ping-Pong Arenas for 20B+ Dense NVMe Streaming
    dense_nvme_arenas: Option<[DenseNvmeArena; 2]>,
    dense_io_worker: Option<DenseIoWorker>,
    h_boundary_gate: Option<PinnedBuf>,

    // Pre-computed byte accounting per token for accurate bandwidth telemetry
    pub trunk_vram_bytes_per_tok: u64,
    pub active_expert_bytes: u64,

    // Reusable CPU buffers for zero-allocation MoE & Dense CPU/NVMe execution
    cpu_q8_x: Vec<Vec<CpuQ8Block>>,
    cpu_q8_mid: Vec<Vec<CpuQ8Block>>,
    cpu_gate: Vec<f32>,
    cpu_up: Vec<f32>,
    cpu_down: Vec<f32>,
    cpu_x_host: Vec<f32>,
    cpu_xb: Vec<f32>,
    cpu_q: Vec<f32>,
    cpu_k: Vec<f32>,
    cpu_v: Vec<f32>,
    cpu_attn_out: Vec<f32>,

    // CUDA Graph acceleration + zero-trap mapped host spin-wait (eliminates Windows WDDM overhead!)
    sync_seq: u32,
    moe_ctrl_slot: usize,
    p0_iters_per_ms: f64,
    first_moe_layer: usize,
    last_layer_is_moe: bool,
    can_graph_full: bool,
    decode_graph_greedy: Option<CuGraphExec>,
    decode_graph_logits: Option<CuGraphExec>,
    decode_graph_batch: HashMap<usize, CuGraphExec>, // cached graphs for speculative verify B=2..8!
    moe_trunk_graphs: HashMap<(usize, usize), CuGraphExec>, // (layer, b_cnt) graphs for MoE trunks B=1..8!
    moe_exec_graphs: HashMap<(usize, GgmlType, GgmlType, usize, usize), CuGraphExec>, // (slot, g_ty, d_ty, b_cnt, max_jobs)
    moe_head_graphs: HashMap<usize, CuGraphExec>, // (b_cnt*2 + greedy) graph for MoE final RMSNorm + LM Head!
    dense_prefix_graphs: HashMap<usize, CuGraphExec>, // b_cnt graph for Hybrid Dense GPU prefix 0..gpu_n + D2H!
    dense_head_graphs: HashMap<usize, CuGraphExec>, // (b_cnt*2 + greedy) graph for Hybrid Dense H2D + RMSNorm + LM Head!
}

fn upload_f32_tensor(ctx: &CudaContext, gguf: &GgufFile, name: &str) -> Result<GpuBuf, String> {
    let info = gguf.tensor(name)?;
    let raw = gguf.tensor_bytes(info);
    if info.ggml_type == GgmlType::F32 {
        GpuBuf::from_bytes(ctx, raw)
    } else {
        let n = info.dims.iter().map(|&d| d as usize).product();
        let mut f32_buf = vec![0.0f32; n];
        dequantize_row(info.ggml_type, raw, &mut f32_buf);
        GpuBuf::from_f32(ctx, &f32_buf)
    }
}

fn read_f32_vec(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let info = gguf.tensor(name)?;
    let raw = gguf.tensor_bytes(info);
    let n: usize = info.dims.iter().map(|&d| d as usize).product();
    let mut out = vec![0.0f32; n];
    dequantize_row(info.ggml_type, raw, &mut out);
    Ok(out)
}

fn upload_weight_tensor_direct(
    ctx: &CudaContext,
    reader: &mut DirectNvmeReader,
    stage: &mut AlignedLoadBuf,
    gguf: &GgufFile,
    name: &str,
) -> Result<GpuWeight, String> {
    let info = gguf.tensor(name)?;
    let cols = info.dims[0] as usize;
    let rows = if info.dims.len() >= 2 { info.dims[1] as usize } else { 1 };
    let buf = reader.stream_file_to_gpu(ctx, info.file_offset, info.nbytes, stage)?;
    Ok(GpuWeight {
        buf,
        ty: info.ggml_type,
        rows,
        cols,
    })
}

/// Exact CPU RoPE matching `kernels/ops.cu::rope_apply` (NeoX split-half `mode==0`, Llama interleaved `mode==1`, full YaRN).
#[inline]
pub(crate) fn cpu_apply_rope_head(vec: &mut [f32], pos: usize, cfg: &ModelConfig) {
    let hd = cfg.head_dim;
    let half_d = hd >> 1;
    let pos_f = pos as f32;
    let freq_base = cfg.rope_base;
    let freq_scale = cfg.rope_freq_scale;
    let use_yarn = cfg.yarn_ext_factor > 0.0 && freq_scale < 1.0;
    let (low, denom) = if use_yarn {
        let pi = std::f32::consts::PI;
        let lo = ((hd as f32) * ((cfg.rope_orig_ctx as f32) / (cfg.yarn_beta_fast * 2.0 * pi)).ln()
            / (2.0 * freq_base.ln()))
            .floor()
            .max(0.0);
        let hi = ((hd as f32) * ((cfg.rope_orig_ctx as f32) / (cfg.yarn_beta_slow * 2.0 * pi)).ln()
            / (2.0 * freq_base.ln()))
            .ceil()
            .min((hd - 1) as f32);
        (lo, if hi == lo { 0.001 } else { hi - lo })
    } else {
        (0.0, 1.0)
    };
    for i in 0..half_d {
        let mut inv_freq = 1.0f32 / freq_base.powf((2 * i) as f32 / (hd as f32));
        let mut mscale = 1.0f32;
        if use_yarn {
            let ramp = ((i as f32 - low) / denom).clamp(0.0, 1.0);
            let inv_interp = inv_freq * freq_scale;
            inv_freq = inv_interp * ramp + inv_freq * (1.0 - ramp);
            mscale = cfg.yarn_attn_factor;
        }
        let (mut s, mut c) = (pos_f * inv_freq).sin_cos();
        c *= mscale;
        s *= mscale;
        if cfg.rope_mode == 0 {
            let x0 = vec[i];
            let x1 = vec[i + half_d];
            vec[i] = x0 * c - x1 * s;
            vec[i + half_d] = x0 * s + x1 * c;
        } else {
            let x0 = vec[2 * i];
            let x1 = vec[2 * i + 1];
            vec[2 * i] = x0 * c - x1 * s;
            vec[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

/// Exact CPU-native FP16 KV Cache GQA Attention (2-pass softmax + F16C/FMA AVX2) matching `kernels/attention.cu`!
#[inline]
pub(crate) fn cpu_gqa_attention_head_slice(
    q_vec: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    kv_heads: usize,
    kh: usize,
    hd: usize,
    t_start: usize,
    cur_pos: usize,
    scale: f32,
    out: &mut [f32],
    scores_buf: &mut [f32],
) {
    let n_ctx = cur_pos + 1 - t_start;
    let kv_stride = kv_heads * hd;
    let kh_off = kh * hd;
    let mut max_s = f32::NEG_INFINITY;
    for (idx, t) in (t_start..=cur_pos).enumerate() {
        let base = t * kv_stride + kh_off;
        let sc = dot_f32_f16_fast(q_vec, &k_cache[base..base + hd]) * scale;
        scores_buf[idx] = sc;
        if sc > max_s {
            max_s = sc;
        }
    }
    let mut sum_p = 0.0f32;
    for idx in 0..n_ctx {
        let p = (scores_buf[idx] - max_s).exp();
        scores_buf[idx] = p;
        sum_p += p;
    }
    let inv_sum = if sum_p > 0.0 { 1.0 / sum_p } else { 0.0 };
    for v in out.iter_mut() {
        *v = 0.0;
    }
    for (idx, t) in (t_start..=cur_pos).enumerate() {
        let w = scores_buf[idx] * inv_sum;
        if w > 0.0 {
            let base = t * kv_stride + kh_off;
            axpy_f16_fast(out, &v_cache[base..base + hd], w);
        }
    }
}

#[inline]
pub(crate) fn cpu_gqa_attention_head(
    q_vec: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    kv_heads: usize,
    kh: usize,
    hd: usize,
    t_start: usize,
    cur_pos: usize,
    scale: f32,
    out: &mut [f32],
    scores_buf: &mut Vec<f32>,
) {
    let n_ctx = cur_pos + 1 - t_start;
    if scores_buf.len() < n_ctx {
        scores_buf.resize(n_ctx, 0.0);
    }
    cpu_gqa_attention_head_slice(q_vec, k_cache, v_cache, kv_heads, kh, hd, t_start, cur_pos, scale, out, &mut scores_buf[..n_ctx]);
}

impl LlmModel {
    pub fn load<P: AsRef<Path>>(
        path: P,
        cuda: Arc<CudaContext>,
        kernels: Arc<GpuKernels>,
        opts: &LoadOptions,
    ) -> Result<Self, String> {
        let t_load = Instant::now();
        let gguf = GgufFile::open(path)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let arch_str = gguf.arch();
        let arch = match arch_str {
            "qwen2" => ModelArch::Qwen2,
            "qwen3" => ModelArch::Qwen3,
            "qwen3moe" => ModelArch::Qwen3Moe,
            "lfm2moe" => ModelArch::Lfm2Moe,
            "gpt-oss" => ModelArch::GptOss,
            _ => ModelArch::Llama,
        };

        let pfx = arch_str;
        let n_layers = gguf.get_u32(&format!("{pfx}.block_count")).ok_or("missing block_count")? as usize;
        let dim = gguf.get_u32(&format!("{pfx}.embedding_length")).ok_or("missing embedding_length")? as usize;
        let ffn_dim = gguf.get_u32(&format!("{pfx}.feed_forward_length")).unwrap_or(dim as u32 * 4) as usize;
        let expert_ffn_dim = gguf.get_u32(&format!("{pfx}.expert_feed_forward_length")).unwrap_or(ffn_dim as u32) as usize;
        let n_heads = gguf.get_u32(&format!("{pfx}.attention.head_count")).ok_or("missing head_count")? as usize;

        let kv_heads_per_layer: Vec<usize> = match gguf.metadata.get(&format!("{pfx}.attention.head_count_kv")) {
            Some(GgufValue::ArrU32(arr)) => arr.iter().map(|&x| x as usize).collect(),
            Some(GgufValue::ArrI32(arr)) => arr.iter().map(|&x| x.max(0) as usize).collect(),
            Some(v) => vec![v.as_u32().unwrap_or(n_heads as u32) as usize; n_layers],
            None => vec![n_heads; n_layers],
        };
        let n_kv_heads = kv_heads_per_layer.iter().copied().max().unwrap_or(n_heads).max(1);
        let head_dim = gguf
            .get_u32(&format!("{pfx}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(dim / n_heads);
        let tok_emb_info = gguf.tensor("token_embd.weight")?.clone();
        let vocab_size = tok_emb_info.dims[1] as usize;
        let model_ctx = gguf.get_u32(&format!("{pfx}.context_length")).unwrap_or(4096) as usize;
        let max_seq_len = opts.max_ctx.min(model_ctx).max(256);
        let rms_eps = gguf
            .get_f32(&format!("{pfx}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let rope_base = gguf.get_f32(&format!("{pfx}.rope.freq_base")).unwrap_or(10000.0);
        let rope_factor = gguf.get_f32(&format!("{pfx}.rope.scaling.factor")).unwrap_or(1.0);
        let rope_freq_scale = if rope_factor > 1.0 { 1.0 / rope_factor } else { 1.0 };
        let is_yarn = gguf.get_str(&format!("{pfx}.rope.scaling.type")) == Some("yarn");
        let yarn_ext_factor = if is_yarn { 1.0 } else { 0.0 };
        let yarn_attn_factor = if is_yarn {
            0.1 * rope_factor.ln() + 1.0
        } else {
            1.0
        };
        let yarn_beta_fast = gguf.get_f32(&format!("{pfx}.rope.scaling.yarn_beta_fast")).unwrap_or(32.0);
        let yarn_beta_slow = gguf.get_f32(&format!("{pfx}.rope.scaling.yarn_beta_slow")).unwrap_or(1.0);
        let rope_orig_ctx = gguf
            .get_u32(&format!("{pfx}.rope.scaling.original_context_length"))
            .unwrap_or(4096) as usize;
        let rope_mode = match arch {
            ModelArch::Llama => 1,
            _ => 0, // NeoX split-half for Qwen2, Qwen3, Qwen3MoE, LFM2MoE, gpt-oss
        };
        let n_experts = gguf.get_u32(&format!("{pfx}.expert_count")).unwrap_or(0) as usize;
        let n_experts_used = gguf.get_u32(&format!("{pfx}.expert_used_count")).unwrap_or(0) as usize;
        let leading_dense_blocks = gguf.get_u32(&format!("{pfx}.leading_dense_block_count")).unwrap_or(0) as usize;
        let expert_gating_func = gguf.get_u32(&format!("{pfx}.expert_gating_func")).unwrap_or(1);
        let sliding_window = gguf.get_u32(&format!("{pfx}.attention.sliding_window")).unwrap_or(0) as usize;
        let shortconv_l_cache = gguf.get_u32(&format!("{pfx}.shortconv.l_cache")).unwrap_or(3) as usize;

        let cfg = ModelConfig {
            arch,
            n_layers,
            dim,
            ffn_dim,
            expert_ffn_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            rms_eps,
            rope_base,
            rope_freq_scale,
            yarn_ext_factor,
            yarn_attn_factor,
            yarn_beta_fast,
            yarn_beta_slow,
            rope_orig_ctx,
            rope_mode,
            n_experts,
            n_experts_used,
            leading_dense_blocks,
            expert_gating_func,
            sliding_window,
            shortconv_l_cache,
            kv_heads_per_layer,
        };

        let vram_start = cuda.allocated_vram.load(std::sync::atomic::Ordering::Relaxed);
        let (free_vram, total_vram) = cuda.mem_info()?;
        let vram_budget = if opts.vram_budget_mb > 0 {
            (opts.vram_budget_mb * 1024 * 1024).min(free_vram.saturating_sub(180 * 1024 * 1024))
        } else {
            // Keep 220 MiB WDDM desktop headroom -> +62 extra Tier 0 VRAM hot experts!
            free_vram.saturating_sub(220 * 1024 * 1024)
        };

        let (avail_ram, total_ram) = get_system_ram_bytes();
        let avail_ram_u = avail_ram as usize;
        let ram_budget = if opts.ram_cache_mb > 0 {
            let req = opts.ram_cache_mb * 1024 * 1024;
            // Hard laptop safety cap: never allow cache allocation to leave < 1.0 GiB free physical RAM!
            let hard_cap = avail_ram_u.saturating_sub(1024 * 1024 * 1024).max(128 * 1024 * 1024);
            req.min(hard_cap)
        } else {
            // Safe zero-OOM / zero-swap budget: leave >= 1.5 GiB free on <=20 GiB laptops, >= 2.0 GiB on >=24 GiB PCs.
            // Scales automatically on 32 GB / 64 GB / 128 GB systems (RamExpertCache caps naturally to total model experts).
            let os_reserve: usize = if total_ram >= 24 * 1024 * 1024 * 1024 {
                2048 * 1024 * 1024
            } else {
                1536 * 1024 * 1024
            };
            avail_ram_u.saturating_sub(os_reserve).max(128 * 1024 * 1024)
        };

        let n_cpu = if opts.cpu_threads > 0 {
            opts.cpu_threads
        } else {
            // Measured optimal on 6C/12T Tiger Lake-H AVX-512 VNNI: 6 physical cores beat 12 HT by +49%!
            let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(6);
            if logical >= 12 { logical / 2 } else { logical.min(6) }
        };
        let cpu_pool = Arc::new(CpuPool::new(n_cpu));

        eprintln!(
            "[load] {} | arch={:?} | L={} D={} H={}/{} HD={} V={} | MoE={}x{} | ctx={}",
            gguf.path.file_name().unwrap_or_default().to_string_lossy(),
            cfg.arch,
            cfg.n_layers,
            cfg.dim,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.vocab_size,
            cfg.n_experts,
            cfg.n_experts_used,
            cfg.max_seq_len
        );
        eprintln!(
            "[mem]  GPU {} ({:.0}/{:.0} MiB free, budget {:.0} MiB) | RAM ({:.1}/{:.1} GiB avail, cache {:.0} MiB) | CPU {}T",
            cuda.device_name,
            free_vram as f64 / 1048576.0,
            total_vram as f64 / 1048576.0,
            vram_budget as f64 / 1048576.0,
            avail_ram as f64 / 1073741824.0,
            total_ram as f64 / 1073741824.0,
            ram_budget as f64 / 1048576.0,
            n_cpu
        );

        // Open zero-bounce Direct I/O reader + 16 MiB 4K-aligned load staging buffer
        // Guarantees ZERO Windows OS page-cache / mmap RAM bloat when loading multi-GB models!
        let mut direct_loader = DirectNvmeReader::open(&gguf.path, 0)?;
        let mut load_stage = AlignedLoadBuf::new(16 * 1024 * 1024)?;

        // Upload output_norm and lm_head (falls back to tied token_embd.weight!)
        let norm_name = if gguf.has_tensor("output_norm.weight") {
            "output_norm.weight"
        } else {
            "token_embd_norm.weight"
        };
        let output_norm = upload_f32_tensor(&cuda, &gguf, norm_name)?;
        let lm_head_tied = !gguf.has_tensor("output.weight");
        let lm_head_name = if lm_head_tied {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        let lm_head = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, lm_head_name)?;
        let mut trunk_bytes: u64 = lm_head.buf.bytes as u64;

        // Allocate Scratch Buffers in VRAM first so budget accounting is exact
        let max_batch = opts.max_batch.max(1);
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let max_ffn = cfg.ffn_dim.max(cfg.expert_ffn_dim);
        let max_k = cfg.dim.max(q_dim).max(max_ffn);
        let q8_blocks = (max_k + 31) / 32;

        let scratch = ScratchBuffers {
            max_batch,
            x: GpuBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            xb: GpuBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            xb2: GpuBuf::alloc(&cuda, max_batch * cfg.dim.max(q_dim) * 4)?,
            q: GpuBuf::alloc(&cuda, max_batch * q_dim * 4)?,
            k: GpuBuf::alloc(&cuda, max_batch * kv_dim * 4)?,
            v: GpuBuf::alloc(&cuda, max_batch * kv_dim * 4)?,
            attn_out: GpuBuf::alloc(&cuda, max_batch * q_dim * 4)?,
            sc_in: GpuBuf::alloc(&cuda, max_batch * 3 * cfg.dim * 4)?,
            gate: GpuBuf::alloc(&cuda, max_batch * max_ffn * 4)?,
            up: GpuBuf::alloc(&cuda, max_batch * max_ffn * 4)?,
            moe_acc: GpuBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            moe_tmp: GpuBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            router_out: GpuBuf::alloc(&cuda, max_batch * cfg.n_experts.max(1) * 4)?,
            shadow_router_out: GpuBuf::alloc(&cuda, cfg.n_experts.max(1) * 4)?,
            x_q8: GpuBuf::alloc(&cuda, max_batch * q8_blocks * 40)?,
            mid_q8: GpuBuf::alloc(&cuda, max_batch * ((max_ffn + 31) / 32) * 40)?,
            logits: GpuBuf::alloc(&cuda, max_batch * cfg.vocab_size * 4)?,
            argmax_out: GpuBuf::alloc(&cuda, max_batch * 4 + 16)?,
            d_pos: GpuBuf::alloc(&cuda, 16)?,
            h_x: PinnedBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            h_moe_delta: MappedPinnedBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            h_moe_delta_flag: {
                let b = MappedPinnedBuf::alloc(&cuda, 64)?;
                unsafe { std::ptr::write_volatile(b.ptr as *mut u32, 0); }
                b
            },
            h_sync_flag: {
                let b = MappedPinnedBuf::alloc(&cuda, 64)?;
                unsafe { std::ptr::write_volatile(b.ptr as *mut u32, 0); }
                b
            },
            h_sync_target: {
                let b = MappedPinnedBuf::alloc(&cuda, 64)?;
                unsafe { std::ptr::write_volatile(b.ptr as *mut u32, 0); }
                b
            },
            h_moe_ctrl: [
                MappedPinnedBuf::alloc(&cuda, std::mem::size_of::<MoeIndirectCtrl>().max(64))?,
                MappedPinnedBuf::alloc(&cuda, std::mem::size_of::<MoeIndirectCtrl>().max(64))?,
            ],
            h_router: PinnedBuf::alloc(&cuda, max_batch * cfg.n_experts.max(1) * 4)?,
            h_shadow_router: PinnedBuf::alloc(&cuda, cfg.n_experts.max(1) * 4)?,
            h_logits: PinnedBuf::alloc(&cuda, max_batch * cfg.vocab_size * 4)?,
            h_argmax: PinnedBuf::alloc(&cuda, max_batch * 4 + 16)?,
            h_pos: PinnedBuf::alloc(&cuda, 16)?,
        };

        // Pass 1: Exact VRAM Layer & KV Placement Planner!
        // Computes exact per-layer VRAM (weights + GPU KV cache) BEFORE allocating KV cache,
        // so CPU/NVMe dense layers keep their FP16 KV cache in RAM — freeing 112-272 MiB VRAM for extra GPU layers!
        let mut layer_vram_needs = vec![0usize; cfg.n_layers];
        let mut total_dense_layers_vram = 0usize;
        for l in 0..cfg.n_layers {
            let has_attn = gguf.has_tensor(&format!("blk.{l}.attn_q.weight"));
            let is_shortconv = gguf.has_tensor(&format!("blk.{l}.shortconv.in_proj.weight"));
            let mut need = 64 * 1024usize; // CUDA allocations are 256B-aligned; 64 KiB cushion recovers ~3.5 MiB for boundary FFN split!
            for suffix in &[
                "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                "shortconv.in_proj.weight", "shortconv.out_proj.weight",
                "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                "ffn_gate_inp.weight",
                "attn_norm.weight", "ffn_norm.weight", "post_attention_norm.weight",
                "attn_q_norm.weight", "attn_k_norm.weight",
                "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias",
                "shortconv.conv.weight",
                "ffn_gate_exps.bias", "ffn_up_exps.bias", "ffn_down_exps.bias",
            ] {
                if let Some(ti) = gguf.tensors.get(&format!("blk.{l}.{suffix}")) {
                    need += ti.nbytes;
                }
            }
            if has_attn {
                let kh = cfg.kv_heads_per_layer[l].max(1);
                need += 2 * cfg.max_seq_len * kh * cfg.head_dim * 2;
            }
            if is_shortconv {
                need += cfg.shortconv_l_cache.saturating_sub(1).max(1) * cfg.dim * 4;
            }
            layer_vram_needs[l] = need;
            total_dense_layers_vram += need;
        }

        // Only upload untied token_embd.weight to VRAM if the ENTIRE dense model fits in VRAM!
        // On hybrid 10B-24B dense models, keeping untied tok_emb on CPU frees ~377 MiB VRAM (+2 extra GPU layers!).
        let base_vram_used = cuda.allocated_vram.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(vram_start);
        let gpu_embed_supported = matches!(
            tok_emb_info.ggml_type,
            GgmlType::Q4K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0
        );
        let (tok_emb_gpu_ptr, _tok_emb_gpu_buf) = if lm_head_tied && gpu_embed_supported {
            (lm_head.buf.ptr, None)
        } else if cfg.n_experts == 0
            && !opts.force_cpu_only
            && gpu_embed_supported
            && base_vram_used + total_dense_layers_vram + tok_emb_info.nbytes <= vram_budget
        {
            let b = direct_loader.stream_file_to_gpu(&cuda, tok_emb_info.file_offset, tok_emb_info.nbytes, &mut load_stage)?;
            let p = b.ptr;
            (p, Some(b))
        } else {
            (0, None)
        };

        let mut plan_gpu = vec![false; cfg.n_layers];
        let mut planned_vram = cuda.allocated_vram.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(vram_start);
        let mut dense_spilled = false;
        let mut first_cpu_layer: Option<usize> = None;
        for l in 0..cfg.n_layers {
            let is_moe_layer = cfg.n_experts > 0 && gguf.has_tensor(&format!("blk.{l}.ffn_gate_exps.weight"));
            let fits = !opts.force_cpu_only
                && (is_moe_layer || (!dense_spilled && planned_vram + layer_vram_needs[l] <= vram_budget));
            if fits {
                plan_gpu[l] = true;
                planned_vram += layer_vram_needs[l];
            } else if cfg.n_experts == 0 {
                if !dense_spilled {
                    first_cpu_layer = Some(l);
                }
                dense_spilled = true;
            }
        }

        // Partial Boundary-Layer GPU Split: pack Attention (+ FFN Gate & Up if they fit!) of `first_cpu_layer`
        // into leftover RTX 3050 VRAM so ~99% of VRAM is utilized on 10B-24B dense models!
        let mut boundary_split_layer: Option<usize> = None;
        let mut boundary_split_ffn_gu = false;
        if cfg.n_experts == 0 && !opts.force_cpu_only {
            if let Some(bl) = first_cpu_layer {
                if gguf.has_tensor(&format!("blk.{bl}.attn_q.weight")) {
                    let kh = cfg.kv_heads_per_layer[bl].max(1);
                    let mut attn_need = 64 * 1024 + 2 * cfg.max_seq_len * kh * cfg.head_dim * 2;
                    for suffix in &[
                        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                        "attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                        "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias",
                    ] {
                        if let Some(ti) = gguf.tensors.get(&format!("blk.{bl}.{suffix}")) {
                            attn_need += ti.nbytes;
                        }
                    }
                    if planned_vram + attn_need <= vram_budget {
                        boundary_split_layer = Some(bl);
                        planned_vram += attn_need;
                        let mut gu_need = 64 * 1024usize;
                        for suffix in &["ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight"] {
                            if let Some(ti) = gguf.tensors.get(&format!("blk.{bl}.{suffix}")) {
                                gu_need += ti.nbytes;
                            }
                        }
                        if planned_vram + gu_need <= vram_budget {
                            boundary_split_ffn_gu = true;
                        }
                    }
                }
            }
        }
        let h_boundary_gate = if boundary_split_ffn_gu {
            Some(PinnedBuf::alloc(&cuda, max_batch * cfg.ffn_dim * 4)?)
        } else {
            None
        };

        // Allocate Hybrid FP16 KV Cache (GPU + boundary-attn layers in VRAM, CPU/NVMe layers in RAM)
        let mut k_layers = Vec::with_capacity(cfg.n_layers);
        let mut v_layers = Vec::with_capacity(cfg.n_layers);
        let mut k_cpu_layers = Vec::with_capacity(cfg.n_layers);
        let mut v_cpu_layers = Vec::with_capacity(cfg.n_layers);
        let mut conv_states = Vec::with_capacity(cfg.n_layers);
        let mut cpu_kv_bytes = 0usize;
        for l in 0..cfg.n_layers {
            let has_attn = gguf.has_tensor(&format!("blk.{l}.attn_q.weight"));
            let has_sc = gguf.has_tensor(&format!("blk.{l}.shortconv.in_proj.weight"));
            let kv_on_gpu = plan_gpu[l] || boundary_split_layer == Some(l);
            if has_attn {
                let kh = cfg.kv_heads_per_layer[l].max(1);
                let kv_elems = cfg.max_seq_len * kh * cfg.head_dim;
                let kv_bytes = kv_elems * 2; // FP16
                if kv_on_gpu {
                    let kb = GpuBuf::alloc(&cuda, kv_bytes)?;
                    let vb = GpuBuf::alloc(&cuda, kv_bytes)?;
                    cuda.memset_zero_async(kb.ptr, kv_bytes, cuda.compute_stream)?;
                    cuda.memset_zero_async(vb.ptr, kv_bytes, cuda.compute_stream)?;
                    k_layers.push(Some(kb));
                    v_layers.push(Some(vb));
                    k_cpu_layers.push(None);
                    v_cpu_layers.push(None);
                } else {
                    k_layers.push(None);
                    v_layers.push(None);
                    k_cpu_layers.push(Some(vec![0u16; kv_elems]));
                    v_cpu_layers.push(Some(vec![0u16; kv_elems]));
                    cpu_kv_bytes += kv_bytes * 2;
                }
            } else {
                k_layers.push(None);
                v_layers.push(None);
                k_cpu_layers.push(None);
                v_cpu_layers.push(None);
            }
            if has_sc {
                let st_bytes = cfg.shortconv_l_cache.saturating_sub(1).max(1) * cfg.dim * 4;
                let sb = GpuBuf::alloc(&cuda, st_bytes)?;
                cuda.memset_zero_async(sb.ptr, st_bytes, cuda.compute_stream)?;
                conv_states.push(Some(sb));
            } else {
                conv_states.push(None);
            }
        }
        cuda.sync_stream(cuda.compute_stream)?;

        let kv = KvCache {
            k_layers,
            v_layers,
            k_cpu_layers,
            v_cpu_layers,
            conv_states,
            pos: 0,
            max_seq: cfg.max_seq_len,
        };

        // Pre-plan Tier 1 RAM vs Tier 2 Ping-Pong NVMe arenas for any dense CpuTiered layers!
        let align_4k_pad = |b: usize| if b == 0 { 0 } else { ((b + 8190) / 4096) * 4096 };
        let mut max_cpu_mat_bytes = [0usize; 7];
        let mut total_cpu_aligned_bytes = 0usize;
        let mut n_cpu_dense_layers = 0usize;
        for l in 0..cfg.n_layers {
            if !plan_gpu[l] {
                n_cpu_dense_layers += 1;
                let is_b = boundary_split_layer == Some(l);
                let names = [
                    format!("blk.{l}.attn_q.weight"),
                    format!("blk.{l}.attn_k.weight"),
                    format!("blk.{l}.attn_v.weight"),
                    format!("blk.{l}.attn_output.weight"),
                    format!("blk.{l}.ffn_gate.weight"),
                    format!("blk.{l}.ffn_up.weight"),
                    format!("blk.{l}.ffn_down.weight"),
                ];
                for (mi, nm) in names.iter().enumerate() {
                    let on_gpu = is_b && (mi < 4 || (boundary_split_ffn_gu && mi < 6));
                    let nb = if on_gpu { 0 } else { gguf.tensor(nm)?.nbytes };
                    max_cpu_mat_bytes[mi] = max_cpu_mat_bytes[mi].max(nb);
                    total_cpu_aligned_bytes += align_4k_pad(nb);
                }
            }
        }
        let ram_after_kv = ram_budget.saturating_sub(cpu_kv_bytes);
        let need_dense_nvme = n_cpu_dense_layers > 0 && total_cpu_aligned_bytes > ram_after_kv;
        let dense_nvme_arenas = if need_dense_nvme {
            Some([
                DenseNvmeArena::new(max_cpu_mat_bytes)?,
                DenseNvmeArena::new(max_cpu_mat_bytes)?,
            ])
        } else {
            None
        };
        let arena_pair_bytes = dense_nvme_arenas.as_ref().map_or(0, |a| a[0].total_bytes + a[1].total_bytes);
        let dense_ram_weight_budget = ram_after_kv.saturating_sub(arena_pair_bytes);

        // Load layers:
        // - For MoE models: pin 100% of shared trunk (attn/shortconv/norms/routers/leading dense) in VRAM!
        // - For Dense models: pin prefix layers in VRAM up to budget, remaining in 4K-aligned Direct-I/O RAM / Ping-Pong NVMe!
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut moe_sample_sizes: Option<(usize, usize, usize)> = None;
        let mut gpu_layer_count = 0usize;
        let mut ram_layer_count = 0usize;
        let mut nvme_layer_count = 0usize;
        let mut used_ram_for_dense = 0usize;

        for l in 0..cfg.n_layers {
            let is_moe_layer = cfg.n_experts > 0 && gguf.has_tensor(&format!("blk.{l}.ffn_gate_exps.weight"));
            let has_attn = gguf.has_tensor(&format!("blk.{l}.attn_q.weight"));
            let is_shortconv = gguf.has_tensor(&format!("blk.{l}.shortconv.in_proj.weight"));

            if plan_gpu[l] {
                let attn_norm = upload_f32_tensor(&cuda, &gguf, &format!("blk.{l}.attn_norm.weight"))?;
                let ffn_norm_name = if gguf.has_tensor(&format!("blk.{l}.ffn_norm.weight")) {
                    format!("blk.{l}.ffn_norm.weight")
                } else {
                    format!("blk.{l}.post_attention_norm.weight")
                };
                let ffn_norm = upload_f32_tensor(&cuda, &gguf, &ffn_norm_name)?;

                let (attn_q, attn_k, attn_v, attn_o) = if has_attn {
                    let q = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.attn_q.weight"))?;
                    let k = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.attn_k.weight"))?;
                    let v = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.attn_v.weight"))?;
                    let o = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.attn_output.weight"))?;
                    trunk_bytes += (q.buf.bytes + k.buf.bytes + v.buf.bytes + o.buf.bytes) as u64;
                    (Some(q), Some(k), Some(v), Some(o))
                } else {
                    (None, None, None, None)
                };

                let opt_f32 = |suffix: &str| -> Result<Option<GpuBuf>, String> {
                    let n = format!("blk.{l}.{suffix}");
                    if gguf.has_tensor(&n) {
                        Ok(Some(upload_f32_tensor(&cuda, &gguf, &n)?))
                    } else {
                        Ok(None)
                    }
                };
                let attn_q_bias = opt_f32("attn_q.bias")?;
                let attn_k_bias = opt_f32("attn_k.bias")?;
                let attn_v_bias = opt_f32("attn_v.bias")?;
                let attn_o_bias = opt_f32("attn_output.bias")?;
                let attn_q_norm = opt_f32("attn_q_norm.weight")?;
                let attn_k_norm = opt_f32("attn_k_norm.weight")?;
                let attn_sinks = opt_f32("attn_sinks.weight")?;

                let (sc_in_proj, sc_conv_w, sc_out_proj) = if is_shortconv {
                    let inp = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.shortconv.in_proj.weight"))?;
                    let cw = upload_f32_tensor(&cuda, &gguf, &format!("blk.{l}.shortconv.conv.weight"))?;
                    let outp = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.shortconv.out_proj.weight"))?;
                    trunk_bytes += (inp.buf.bytes + cw.bytes + outp.buf.bytes) as u64;
                    (Some(inp), Some(cw), Some(outp))
                } else {
                    (None, None, None)
                };

                let (ffn_gate, ffn_up, ffn_down) = if !is_moe_layer && gguf.has_tensor(&format!("blk.{l}.ffn_gate.weight")) {
                    let g = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.ffn_gate.weight"))?;
                    let u = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.ffn_up.weight"))?;
                    let d = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.ffn_down.weight"))?;
                    trunk_bytes += (g.buf.bytes + u.buf.bytes + d.buf.bytes) as u64;
                    (Some(g), Some(u), Some(d))
                } else {
                    (None, None, None)
                };

                let mut moe_router = None;
                let mut moe_router_bias = None;
                let mut moe_exp_probs_b = None;
                let mut moe_gate_bias_cpu = None;
                let mut moe_up_bias_cpu = None;
                let mut moe_down_bias_cpu = None;
                let mut moe_gate_bias_gpu = None;
                let mut moe_up_bias_gpu = None;
                let mut moe_down_bias_gpu = None;
                let mut moe_gate_ty = GgmlType::F32;
                let mut moe_up_ty = GgmlType::F32;
                let mut moe_down_ty = GgmlType::F32;
                let mut moe_expert_locs = Vec::new();

                if is_moe_layer {
                    let r = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.ffn_gate_inp.weight"))?;
                    trunk_bytes += r.buf.bytes as u64;
                    moe_router = Some(r);
                    moe_router_bias = opt_f32("ffn_gate_inp.bias")?;
                    if gguf.has_tensor(&format!("blk.{l}.exp_probs_b.bias")) {
                        moe_exp_probs_b = Some(read_f32_vec(&gguf, &format!("blk.{l}.exp_probs_b.bias"))?);
                    }
                    if gguf.has_tensor(&format!("blk.{l}.ffn_gate_exps.bias")) {
                        moe_gate_bias_cpu = Some(read_f32_vec(&gguf, &format!("blk.{l}.ffn_gate_exps.bias"))?);
                        moe_gate_bias_gpu = Some(upload_f32_tensor(&cuda, &gguf, &format!("blk.{l}.ffn_gate_exps.bias"))?);
                    }
                    if gguf.has_tensor(&format!("blk.{l}.ffn_up_exps.bias")) {
                        moe_up_bias_cpu = Some(read_f32_vec(&gguf, &format!("blk.{l}.ffn_up_exps.bias"))?);
                        moe_up_bias_gpu = Some(upload_f32_tensor(&cuda, &gguf, &format!("blk.{l}.ffn_up_exps.bias"))?);
                    }
                    if gguf.has_tensor(&format!("blk.{l}.ffn_down_exps.bias")) {
                        moe_down_bias_cpu = Some(read_f32_vec(&gguf, &format!("blk.{l}.ffn_down_exps.bias"))?);
                        moe_down_bias_gpu = Some(upload_f32_tensor(&cuda, &gguf, &format!("blk.{l}.ffn_down_exps.bias"))?);
                    }

                    let gi = gguf.tensor(&format!("blk.{l}.ffn_gate_exps.weight"))?;
                    let ui = gguf.tensor(&format!("blk.{l}.ffn_up_exps.weight"))?;
                    let di = gguf.tensor(&format!("blk.{l}.ffn_down_exps.weight"))?;
                    moe_gate_ty = gi.ggml_type;
                    moe_up_ty = ui.ggml_type;
                    moe_down_ty = di.ggml_type;
                    let g_exp_bytes = gi.nbytes / cfg.n_experts;
                    let u_exp_bytes = ui.nbytes / cfg.n_experts;
                    let d_exp_bytes = di.nbytes / cfg.n_experts;
                    match &mut moe_sample_sizes {
                        Some((mg, mu, md)) => {
                            *mg = (*mg).max(g_exp_bytes);
                            *mu = (*mu).max(u_exp_bytes);
                            *md = (*md).max(d_exp_bytes);
                        }
                        None => {
                            moe_sample_sizes = Some((g_exp_bytes, u_exp_bytes, d_exp_bytes));
                        }
                    }

                    moe_expert_locs.reserve(cfg.n_experts);
                    for e in 0..cfg.n_experts {
                        moe_expert_locs.push(ExpertDiskLoc {
                            gate_off: gi.file_offset + (e * g_exp_bytes) as u64,
                            up_off: ui.file_offset + (e * u_exp_bytes) as u64,
                            down_off: di.file_offset + (e * d_exp_bytes) as u64,
                            gate_bytes: g_exp_bytes,
                            up_bytes: u_exp_bytes,
                            down_bytes: d_exp_bytes,
                        });
                    }
                }

                let is_sliding_window = cfg.arch == ModelArch::GptOss && cfg.sliding_window > 0 && (l % 2 == 0);

                layers.push(LayerStorage::Gpu(DenseLayerGpu {
                    attn_norm,
                    attn_q,
                    attn_q_bias,
                    attn_k,
                    attn_k_bias,
                    attn_v,
                    attn_v_bias,
                    attn_o,
                    attn_o_bias,
                    attn_q_norm,
                    attn_k_norm,
                    attn_sinks,
                    sc_in_proj,
                    sc_conv_w,
                    sc_out_proj,
                    ffn_norm,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    moe_router,
                    moe_router_bias,
                    moe_exp_probs_b,
                    moe_gate_bias_cpu,
                    moe_up_bias_cpu,
                    moe_down_bias_cpu,
                    moe_gate_bias_gpu,
                    moe_up_bias_gpu,
                    moe_down_bias_gpu,
                    moe_gate_ty,
                    moe_up_ty,
                    moe_down_ty,
                    moe_expert_locs,
                    is_sliding_window,
                    is_moe: is_moe_layer,
                    is_shortconv,
                    has_attn,
                }));
                gpu_layer_count += 1;
            } else {
                // Tiered CPU/NVMe dense spillover layer (with optional Boundary Partial-Layer GPU Split!)
                let is_boundary = boundary_split_layer == Some(l);
                let has_b_ffn_gu = is_boundary && boundary_split_ffn_gu;

                let boundary_gpu = if is_boundary {
                    let opt_f32 = |suffix: &str| -> Result<Option<GpuBuf>, String> {
                        let n = format!("blk.{l}.{suffix}");
                        if gguf.has_tensor(&n) {
                            Ok(Some(upload_f32_tensor(&cuda, &gguf, &n)?))
                        } else {
                            Ok(None)
                        }
                    };
                    let attn_norm = upload_f32_tensor(&cuda, &gguf, &format!("blk.{l}.attn_norm.weight"))?;
                    let ffn_norm = upload_f32_tensor(&cuda, &gguf, &format!("blk.{l}.ffn_norm.weight"))?;
                    let q = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.attn_q.weight"))?;
                    let k = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.attn_k.weight"))?;
                    let v = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.attn_v.weight"))?;
                    let o = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.attn_output.weight"))?;
                    trunk_bytes += (q.buf.bytes + k.buf.bytes + v.buf.bytes + o.buf.bytes) as u64;
                    let (fg, fu) = if has_b_ffn_gu {
                        let g = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.ffn_gate.weight"))?;
                        let u = upload_weight_tensor_direct(&cuda, &mut direct_loader, &mut load_stage, &gguf, &format!("blk.{l}.ffn_up.weight"))?;
                        trunk_bytes += (g.buf.bytes + u.buf.bytes) as u64;
                        (Some(g), Some(u))
                    } else {
                        (None, None)
                    };
                    Some(Box::new(DenseLayerGpu {
                        attn_norm,
                        attn_q: Some(q),
                        attn_q_bias: opt_f32("attn_q.bias")?,
                        attn_k: Some(k),
                        attn_k_bias: opt_f32("attn_k.bias")?,
                        attn_v: Some(v),
                        attn_v_bias: opt_f32("attn_v.bias")?,
                        attn_o: Some(o),
                        attn_o_bias: opt_f32("attn_output.bias")?,
                        attn_q_norm: opt_f32("attn_q_norm.weight")?,
                        attn_k_norm: opt_f32("attn_k_norm.weight")?,
                        attn_sinks: opt_f32("attn_sinks.weight")?,
                        sc_in_proj: None,
                        sc_conv_w: None,
                        sc_out_proj: None,
                        ffn_norm,
                        ffn_gate: fg,
                        ffn_up: fu,
                        ffn_down: None,
                        moe_router: None,
                        moe_router_bias: None,
                        moe_exp_probs_b: None,
                        moe_gate_bias_cpu: None,
                        moe_up_bias_cpu: None,
                        moe_down_bias_cpu: None,
                        moe_gate_bias_gpu: None,
                        moe_up_bias_gpu: None,
                        moe_down_bias_gpu: None,
                        moe_gate_ty: GgmlType::F32,
                        moe_up_ty: GgmlType::F32,
                        moe_down_ty: GgmlType::F32,
                        moe_expert_locs: Vec::new(),
                        is_sliding_window: false,
                        is_moe: false,
                        is_shortconv: false,
                        has_attn: true,
                    }))
                } else {
                    None
                };

                let attn_q = gguf.tensor(&format!("blk.{l}.attn_q.weight"))?.clone();
                let attn_k = gguf.tensor(&format!("blk.{l}.attn_k.weight"))?.clone();
                let attn_v = gguf.tensor(&format!("blk.{l}.attn_v.weight"))?.clone();
                let attn_o = gguf.tensor(&format!("blk.{l}.attn_output.weight"))?.clone();
                let ffn_gate = gguf.tensor(&format!("blk.{l}.ffn_gate.weight"))?.clone();
                let ffn_up = gguf.tensor(&format!("blk.{l}.ffn_up.weight"))?.clone();
                let ffn_down = gguf.tensor(&format!("blk.{l}.ffn_down.weight"))?.clone();
                let exact_lens = if has_b_ffn_gu {
                    [0, 0, 0, 0, 0, 0, ffn_down.nbytes]
                } else if is_boundary {
                    [0, 0, 0, 0, ffn_gate.nbytes, ffn_up.nbytes, ffn_down.nbytes]
                } else {
                    [
                        attn_q.nbytes,
                        attn_k.nbytes,
                        attn_v.nbytes,
                        attn_o.nbytes,
                        ffn_gate.nbytes,
                        ffn_up.nbytes,
                        ffn_down.nbytes,
                    ]
                };
                let layer_aligned: usize = exact_lens.iter().map(|&b| align_4k_pad(b)).sum();

                let ram_arena = if used_ram_for_dense + layer_aligned <= dense_ram_weight_budget {
                    let mut arena = DenseNvmeArena::new(exact_lens)?;
                    let file_offs = [
                        attn_q.file_offset,
                        attn_k.file_offset,
                        attn_v.file_offset,
                        attn_o.file_offset,
                        ffn_gate.file_offset,
                        ffn_up.file_offset,
                        ffn_down.file_offset,
                    ];
                    let (raw_reqs, mat_idx, cnt) = arena.build_raw_reqs_packed(file_offs, exact_lens);
                    if cnt > 0 {
                        let (_, skips) = direct_loader.submit_direct_wave(&raw_reqs[..cnt])?;
                        let _ = direct_loader.finish_direct_wave()?;
                        arena.set_skips_packed(&skips, &mat_idx, cnt);
                    }
                    used_ram_for_dense += arena.total_bytes;
                    ram_layer_count += 1;
                    Some(arena)
                } else {
                    nvme_layer_count += 1;
                    None
                };

                layers.push(LayerStorage::CpuTiered(DenseLayerCpuMeta {
                    attn_norm: read_f32_vec(&gguf, &format!("blk.{l}.attn_norm.weight"))?,
                    ffn_norm: read_f32_vec(&gguf, &format!("blk.{l}.ffn_norm.weight"))?,
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_o,
                    attn_q_bias: gguf.has_tensor(&format!("blk.{l}.attn_q.bias")).then(|| read_f32_vec(&gguf, &format!("blk.{l}.attn_q.bias")).unwrap()),
                    attn_k_bias: gguf.has_tensor(&format!("blk.{l}.attn_k.bias")).then(|| read_f32_vec(&gguf, &format!("blk.{l}.attn_k.bias")).unwrap()),
                    attn_v_bias: gguf.has_tensor(&format!("blk.{l}.attn_v.bias")).then(|| read_f32_vec(&gguf, &format!("blk.{l}.attn_v.bias")).unwrap()),
                    attn_o_bias: gguf.has_tensor(&format!("blk.{l}.attn_output.bias")).then(|| read_f32_vec(&gguf, &format!("blk.{l}.attn_output.bias")).unwrap()),
                    attn_q_norm: gguf.has_tensor(&format!("blk.{l}.attn_q_norm.weight")).then(|| read_f32_vec(&gguf, &format!("blk.{l}.attn_q_norm.weight")).unwrap()),
                    attn_k_norm: gguf.has_tensor(&format!("blk.{l}.attn_k_norm.weight")).then(|| read_f32_vec(&gguf, &format!("blk.{l}.attn_k_norm.weight")).unwrap()),
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    boundary_gpu,
                    boundary_has_ffn_gu: has_b_ffn_gu,
                    ram_arena,
                }));
            }
        }
        drop(load_stage);

        // Initialize 3-Tier MoE Expert Caches (Tier 0 VRAM + Tier 1 RAM LRU + Tier 2 Direct NVMe)
        let mut vram_exp_cache = None;
        let mut ram_exp_cache = None;
        let mut nvme_reader = None;
        let mut active_expert_bytes = 0u64;
        let mut moe_whole_model_fits = false;
        let mut moe_shadow_prefetch_en = false;

        if let Some((gb, ub, db)) = moe_sample_sizes {
            let moe_layers = layers.iter().filter(|ls| matches!(ls, LayerStorage::Gpu(g) if g.is_moe)).count();
            active_expert_bytes = (gb + ub + db) as u64;
            let total_experts_in_model = moe_layers * cfg.n_experts;

            // Tier 0 VRAM Hot-Expert Cache: use remaining safe VRAM (re-check live free VRAM for WDDM desktop jitter!)
            let used_vram = cuda.allocated_vram.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(vram_start);
            let live_free = cuda.mem_info().map(|(f, _)| f.saturating_sub(180 * 1024 * 1024)).unwrap_or(usize::MAX);
            let rem_vram = vram_budget.saturating_sub(used_vram).min(live_free);
            let vc = VramExpertCache::new(&cuda, rem_vram, gb, ub, db, cfg.n_layers, cfg.n_experts)?;

            // Tier 1 RAM LRU Expert Cache: fixed budget, zero OOM!
            let rc = RamExpertCache::new(ram_budget, gb, ub, db, total_experts_in_model)?;
            let resident_slots = vc.num_slots + rc.capacity_slots();
            moe_whole_model_fits = resident_slots >= total_experts_in_model;
            // Only enable cross-layer shadow-router NVMe prefetch when VRAM+RAM holds < 55% of experts
            // (NVMe-streaming models like 25 GB Qwen3-30B-Q6_K -> +12.7-18.5% faster; 0 overhead on Q2_K/LFM2.5-8B!).
            moe_shadow_prefetch_en = resident_slots * 100 < total_experts_in_model * 55;

            eprintln!(
                "[moe]  Expert size {:.2} MiB | Tier0 VRAM slots: {} ({:.0} MiB, {:.1}% of {}) | Tier1 RAM slots: {} ({:.0} MiB, {:.1}%)",
                (gb + ub + db) as f64 / 1048576.0,
                vc.num_slots,
                vc.pool_bytes as f64 / 1048576.0,
                100.0 * vc.num_slots as f64 / total_experts_in_model.max(1) as f64,
                total_experts_in_model,
                rc.capacity_slots(),
                rc.total_bytes() as f64 / 1048576.0,
                100.0 * rc.capacity_slots() as f64 / total_experts_in_model.max(1) as f64,
            );
            vram_exp_cache = Some(vc);
            ram_exp_cache = Some(rc);
            nvme_reader = Some(direct_loader);
        } else if nvme_layer_count > 0 {
            nvme_reader = Some(direct_loader);
        } else {
            drop(direct_loader);
        }

        let vram_used_mb = cuda.allocated_vram.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1048576.0;
        let b_str = match (boundary_split_layer, boundary_split_ffn_gu) {
            (Some(bl), true) => format!(" (+L{bl} Attn+Gate+Up GPU)"),
            (Some(bl), false) => format!(" (+L{bl} Attn GPU)"),
            _ => String::new(),
        };
        eprintln!(
            "[load] Ready in {:.2}s | Layers: {} GPU{}, {} RAM, {} NVMe | VRAM allocated: {:.1} MiB | RAM weights: {:.0} MiB + arenas {:.0} MiB + CPU KV {:.0} MiB | Trunk: {:.1} MB/tok",
            t_load.elapsed().as_secs_f64(),
            gpu_layer_count,
            b_str,
            ram_layer_count,
            nvme_layer_count,
            vram_used_mb,
            used_ram_for_dense as f64 / 1048576.0,
            arena_pair_bytes as f64 / 1048576.0,
            cpu_kv_bytes as f64 / 1048576.0,
            trunk_bytes as f64 / 1e6
        );

        let can_graph_full = gpu_layer_count == cfg.n_layers && cfg.n_experts == 0;
        let moe_trunk_graphs = HashMap::new();
        let has_cpu_dense = n_cpu_dense_layers > 0;

        let prefetch_max_k = std::env::var("FERROUS_PREFETCH_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .min(5);

        let mut dense_io_worker = None;
        if nvme_layer_count > 0 {
            if let Some(reader) = nvme_reader.take() {
                dense_io_worker = Some(DenseIoWorker::spawn(reader));
            }
        }

        let first_moe_layer = layers
            .iter()
            .position(|ls| matches!(ls, LayerStorage::Gpu(g) if g.is_moe))
            .unwrap_or(cfg.n_layers);
        let last_layer_is_moe = layers
            .last()
            .is_some_and(|ls| matches!(ls, LayerStorage::Gpu(g) if g.is_moe));

        // Live-calibrate RTX 3050 P0 keepalive speed (250k warm-up ensures full P0 Boost before timing!)
        let p0_iters_per_ms = if cfg.n_experts > 0 || has_cpu_dense {
            let p0_blocks = (cuda.sm_count as u32).clamp(4, 20);
            let _ = kernels.p0_keepalive(&cuda, scratch.moe_tmp.ptr, 250_000, p0_blocks, cuda.compute_stream);
            let _ = cuda.sync_stream(cuda.compute_stream);
            let t_cal = Instant::now();
            let cal_iters = 80_000i32;
            let _ = kernels.p0_keepalive(&cuda, scratch.moe_tmp.ptr, cal_iters, p0_blocks, cuda.compute_stream);
            let _ = cuda.sync_stream(cuda.compute_stream);
            let cal_ms = (dur_s(t_cal.elapsed()) * 1000.0).max(0.25);
            (cal_iters as f64 / cal_ms).clamp(15_000.0, 120_000.0)
        } else {
            45_000.0
        };

        let mut model = Self {
            gguf,
            cfg,
            tokenizer,
            cuda,
            kernels,
            cpu_pool,
            tok_emb_info,
            tok_emb_gpu_ptr,
            _tok_emb_gpu_buf,
            output_norm,
            lm_head,
            layers,
            gpu_layer_count,
            moe_whole_model_fits,
            moe_shadow_prefetch_en,
            kv,
            scratch,
            vram_exp_cache,
            ram_exp_cache,
            nvme_reader,
            pending_demote: None,
            pending_prefetch: None,
            prefetch_max_k,
            dense_nvme_arenas,
            dense_io_worker,
            h_boundary_gate,
            trunk_vram_bytes_per_tok: trunk_bytes,
            active_expert_bytes,
            cpu_q8_x: vec![Vec::new(); max_batch],
            cpu_q8_mid: vec![Vec::new(); max_batch],
            cpu_gate: vec![0.0; max_batch * max_ffn],
            cpu_up: vec![0.0; max_batch * max_ffn],
            cpu_down: vec![0.0; max_batch * dim],
            cpu_x_host: if has_cpu_dense { vec![0.0; max_batch * dim] } else { Vec::new() },
            cpu_xb: if has_cpu_dense { vec![0.0; max_batch * dim] } else { Vec::new() },
            cpu_q: if has_cpu_dense { vec![0.0; max_batch * q_dim] } else { Vec::new() },
            cpu_k: if has_cpu_dense { vec![0.0; max_batch * kv_dim] } else { Vec::new() },
            cpu_v: if has_cpu_dense { vec![0.0; max_batch * kv_dim] } else { Vec::new() },
            cpu_attn_out: if has_cpu_dense { vec![0.0; max_batch * q_dim] } else { Vec::new() },
            sync_seq: 0,
            moe_ctrl_slot: 0,
            p0_iters_per_ms,
            first_moe_layer,
            last_layer_is_moe,
            can_graph_full,
            decode_graph_greedy: None,
            decode_graph_logits: None,
            decode_graph_batch: HashMap::new(),
            moe_trunk_graphs,
            moe_exec_graphs: HashMap::new(),
            moe_head_graphs: HashMap::new(),
            dense_prefix_graphs: HashMap::new(),
            dense_head_graphs: HashMap::new(),
        };

        if opts.preload && model.cfg.n_experts > 0 {
            model.prewarm_moe_caches()?;
        }
        if model.cfg.n_experts > 0 {
            model.precapture_moe_graphs()?;
        }

        eprintln!(
            "[load] Total ready (with prewarm+graphs) in {:.2}s",
            t_load.elapsed().as_secs_f64()
        );
        Ok(model)
    }

    /// Sequential QD=16 startup pre-warming of Tier 0 VRAM (+ Tier 1 RAM when full model fits!)
    /// Uses model's own static router prior (`exp_probs_b` or router L2 norm) — 100% honest cold start!
    fn prewarm_moe_caches(&mut self) -> Result<(), String> {
        let Some(ref vcache) = self.vram_exp_cache else { return Ok(()); };
        let Some(ref rcache) = self.ram_exp_cache else { return Ok(()); };
        let n_exp = self.cfg.n_experts;
        let dim = self.cfg.dim;
        let moe_layer_ids: Vec<usize> = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(l, ls)| matches!(ls, LayerStorage::Gpu(g) if g.is_moe).then_some(l))
            .collect();
        if moe_layer_ids.is_empty() {
            return Ok(());
        }
        let total_experts = moe_layer_ids.len() * n_exp;
        let v_slots = vcache.num_slots;
        let r_slots = rcache.capacity_slots();
        let whole_model_fits = v_slots + r_slots >= total_experts;
        let near_full_fits = (v_slots + r_slots) * 100 >= total_experts * 70;
        // Pre-warm sequentially when >= 70% of all MoE experts fit in VRAM + RAM (e.g. LFM2.5-8B 89-100%, Qwen3-30B-Q2_K 70-97%!).
        // On partial-resident 25 GB Q6_K (~41%), leaving VRAM empty lets Prompt Prefill's REAL hot experts fill VRAM immediately!
        if !near_full_fits {
            return Ok(());
        }

        let t0 = Instant::now();
        let base_v_per_layer = v_slots / moe_layer_ids.len();
        let rem_v = v_slots % moe_layer_ids.len();
        let r_target = r_slots.min(total_experts.saturating_sub(v_slots));
        let base_r_per_layer = r_target / moe_layer_ids.len();
        let rem_r = r_target % moe_layer_ids.len();

        // Build per-layer priority order (highest exp_probs_b or highest router row L2 norm first)
        let mut vram_plan: Vec<(usize, usize)> = Vec::with_capacity(v_slots);
        let mut ram_plan: Vec<(usize, usize)> = Vec::with_capacity(r_target);
        let mut row_tmp = vec![0.0f32; dim];

        for (li, &l) in moe_layer_ids.iter().enumerate() {
            let v_quota = base_v_per_layer + usize::from(li < rem_v);
            let r_quota = base_r_per_layer + usize::from(li < rem_r);
            let mut scored: Vec<(usize, f32)> = Vec::with_capacity(n_exp);
            let LayerStorage::Gpu(g) = &self.layers[l] else { unreachable!() };
            if let Some(ref eb) = g.moe_exp_probs_b {
                for e in 0..n_exp {
                    scored.push((e, eb[e]));
                }
            } else if let Ok(r_info) = self.gguf.tensor(&format!("blk.{l}.ffn_gate_inp.weight")) {
                let raw = self.gguf.tensor_bytes(r_info);
                let rb = r_info.ggml_type.row_bytes(dim);
                for e in 0..n_exp {
                    dequantize_row(r_info.ggml_type, &raw[e * rb..(e + 1) * rb], &mut row_tmp);
                    let norm2: f32 = row_tmp.iter().map(|&v| v * v).sum();
                    scored.push((e, norm2));
                }
            } else {
                for e in 0..n_exp {
                    scored.push((e, -(e as f32)));
                }
            }
            scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for (rank, &(e, _)) in scored.iter().enumerate() {
                if rank < v_quota {
                    vram_plan.push((l, e));
                } else if rank < v_quota + r_quota {
                    ram_plan.push((l, e));
                }
            }
        }

        // Sort plans by disk file_offset so NVMe streams sequentially at full ~2.1 GB/s!
        let get_off = |layers: &[LayerStorage], l: usize, e: usize| -> u64 {
            match &layers[l] {
                LayerStorage::Gpu(g) => g.moe_expert_locs[e].gate_off,
                _ => 0,
            }
        };
        vram_plan.sort_unstable_by_key(|&(l, e)| get_off(&self.layers, l, e));
        ram_plan.sort_unstable_by_key(|&(l, e)| get_off(&self.layers, l, e));

        let mut total_io_bytes = 0u64;

        // 1. Stream Tier 0 VRAM plan in 5-expert (15-matrix QD=15) sequential batches -> double-buffered DMA!
        let max_exp_bytes = self.active_expert_bytes as usize;
        let mut stage_bufs: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; max_exp_bytes]).collect();
        for chunk in vram_plan.chunks(5) {
            let locs: Vec<ExpertDiskLoc> = chunk
                .iter()
                .map(|&(l, e)| match &self.layers[l] {
                    LayerStorage::Gpu(g) => g.moe_expert_locs[e],
                    _ => unreachable!(),
                })
                .collect();
            let io_b = {
                let reader = self.nvme_reader.as_mut().unwrap();
                let mut reqs: Vec<DirectReadReq<'_>> = Vec::with_capacity(chunk.len() * 3);
                for (buf, loc) in stage_bufs.iter_mut().zip(locs.iter()) {
                    let (g_s, rest) = buf.split_at_mut(loc.gate_bytes);
                    let (u_s, rest2) = rest.split_at_mut(loc.up_bytes);
                    let d_s = &mut rest2[..loc.down_bytes];
                    reqs.push(DirectReadReq { file_offset: loc.gate_off, dst: g_s });
                    reqs.push(DirectReadReq { file_offset: loc.up_off, dst: u_s });
                    reqs.push(DirectReadReq { file_offset: loc.down_off, dst: d_s });
                }
                reader.read_batch(&mut reqs)?
            };
            total_io_bytes += io_b;
            let vcache = self.vram_exp_cache.as_mut().unwrap();
            for (i, (&(l, e), loc)) in chunk.iter().zip(locs.iter()).enumerate() {
                let buf = &stage_bufs[i];
                let g_s = &buf[..loc.gate_bytes];
                let u_s = &buf[loc.gate_bytes..loc.gate_bytes + loc.up_bytes];
                let d_s = &buf[loc.gate_bytes + loc.up_bytes..loc.gate_bytes + loc.up_bytes + loc.down_bytes];
                vcache.preload_slot(
                    &self.cuda,
                    ExpertKey { layer: l as u16, expert: e as u16 },
                    g_s,
                    u_s,
                    d_s,
                    0,
                )?;
            }
        }
        drop(stage_bufs);
        self.vram_exp_cache.as_mut().unwrap().begin_step(&self.cuda)?;

        // 2. Stream remaining experts ZERO-COPY directly into Tier 1 RAM!
        // Combined with VRAM<->RAM Swap-Demotion: LITERAL 0.00% NVMe misses forever!
        if !ram_plan.is_empty() {
            for chunk in ram_plan.chunks(5) {
                let mut slots = Vec::with_capacity(chunk.len());
                {
                    let rcache = self.ram_exp_cache.as_mut().unwrap();
                    for &(l, e) in chunk {
                        let slot = rcache.alloc_slot(ExpertKey { layer: l as u16, expert: e as u16 }, &slots);
                        slots.push(slot);
                    }
                }
                let locs: Vec<ExpertDiskLoc> = chunk
                    .iter()
                    .map(|&(l, e)| match &self.layers[l] {
                        LayerStorage::Gpu(g) => g.moe_expert_locs[e],
                        _ => unreachable!(),
                    })
                    .collect();
                let mut raw_reqs: Vec<DirectReadRaw> = Vec::with_capacity(chunk.len() * 3);
                {
                    let rcache = self.ram_exp_cache.as_ref().unwrap();
                    for (&slot, loc) in slots.iter().zip(locs.iter()) {
                        let (gp, gc, up, uc, dp, dc) = rcache.slot_direct_raw_ptrs(slot);
                        raw_reqs.push(DirectReadRaw { file_offset: loc.gate_off, raw_dst: gp, raw_cap: gc, exact_len: loc.gate_bytes });
                        raw_reqs.push(DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes });
                        raw_reqs.push(DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes });
                    }
                }
                let (n_sub, skips) = self.nvme_reader.as_mut().unwrap().submit_direct_wave(&raw_reqs)?;
                debug_assert_eq!(n_sub, raw_reqs.len());
                let io_b = self.nvme_reader.as_mut().unwrap().finish_direct_wave()?;
                {
                    let rcache = self.ram_exp_cache.as_mut().unwrap();
                    for (i, &slot) in slots.iter().enumerate() {
                        rcache.set_head_skips(slot, [skips[i * 3], skips[i * 3 + 1], skips[i * 3 + 2]]);
                    }
                }
                total_io_bytes += io_b;
            }
        }

        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[warm] Preloaded {} VRAM + {} RAM experts ({:.2} GB in {:.2}s = {:.2} GB/s | {})",
            vram_plan.len(),
            ram_plan.len(),
            total_io_bytes as f64 / 1e9,
            dt,
            (total_io_bytes as f64 / 1e9) / dt.max(1e-6),
            if whole_model_fits { "100% MODEL RESIDENT — ZERO NVMe MISSES!" } else { "Tier 0 VRAM hot-started" }
        );
        Ok(())
    }

    #[inline]
    fn arm_sync_flag(&mut self) -> u32 {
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

    #[inline]
    fn wait_sync_flag(&self, target: u32, stream: CuStream) -> Result<(), String> {
        // Kick WDDM command queue non-blockingly so GPU starts immediately without kernel-mode wait!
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
            spins += 1;
            // Adaptive hybrid spin: catch sub-420us MoE trunks in userspace (~1us wakeup),
            // then yield to cuStreamSynchronize on multi-ms full-GPU passes so CPU draws 0W
            // and yields 100% Dynamic Boost TDP to the RTX 3050!
            if spins == 12_000 {
                return self.cuda.sync_stream(stream);
            }
        }
    }

    #[inline]
    fn poke_p0_if_needed(&self, last_poke: &mut Instant) -> Result<(), String> {
        if last_poke.elapsed().as_secs_f64() >= 0.0035 {
            let iters = ((0.55 * self.p0_iters_per_ms) as i32).clamp(12_000, 80_000);
            let p0_blocks = (self.cuda.sm_count as u32).clamp(4, 20);
            self.kernels.p0_keepalive(&self.cuda, self.scratch.moe_tmp.ptr, iters, p0_blocks, self.cuda.compute_stream)?;
            let _ = self.cuda.stream_kick(self.cuda.compute_stream);
            *last_poke = Instant::now();
        }
        Ok(())
    }

    #[inline]
    fn set_mapped_delta_flag(&self, active: bool) {
        unsafe {
            std::ptr::write_volatile(
                self.scratch.h_moe_delta_flag.ptr as *mut u32,
                u32::from(active),
            );
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }

    fn capture_moe_exec_graph(
        &mut self,
        slot: usize,
        g_ty: GgmlType,
        d_ty: GgmlType,
        b_cnt: usize,
        max_jobs: usize,
    ) -> Result<CuGraphExec, String> {
        let key = (slot, g_ty, d_ty, b_cnt, max_jobs);
        if let Some(&exec) = self.moe_exec_graphs.get(&key) {
            return Ok(exec);
        }
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim as i32;
        let effn = self.cfg.expert_ffn_dim as i32;
        let ctrl_dev = self.scratch.h_moe_ctrl[slot].dev_ptr;
        self.cuda.sync_stream(stream)?;
        self.cuda.stream_begin_capture(stream)?;
        let ok1 = self.kernels.moe_indirect_gate_up(
            &self.cuda, g_ty, ctrl_dev, self.scratch.x_q8.ptr,
            self.scratch.gate.ptr, self.scratch.up.ptr, effn, dim, max_jobs as u32, stream,
        )?;
        self.kernels.swiglu_and_q8_1_indirect(
            &self.cuda, ctrl_dev, self.scratch.gate.ptr, self.scratch.up.ptr,
            self.scratch.mid_q8.ptr, effn, max_jobs as u32, stream,
        )?;
        let ok2 = self.kernels.moe_indirect_down_add(
            &self.cuda, d_ty, ctrl_dev, self.scratch.mid_q8.ptr,
            self.scratch.x.ptr, dim, effn, b_cnt as u32, stream,
        )?;
        let g = self.cuda.stream_end_capture(stream)?;
        if !ok1 || !ok2 {
            return Err(format!("Unsupported indirect GPU MoE quant types {:?}/{:?}", g_ty, d_ty));
        }
        let exec = self.cuda.graph_instantiate(g)?;
        self.moe_exec_graphs.insert(key, exec);
        Ok(exec)
    }

    /// Pre-capture B=1 MoE trunk (with fused prev-delta add + zero-trap host signal + leading dense prefix),
    /// indirect GPU MoE, & head CUDA Graphs at load time (zero Token-1 capture jitter!)
    fn precapture_moe_graphs(&mut self) -> Result<(), String> {
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim;
        let eps = self.cfg.rms_eps;
        let n_layers = self.cfg.n_layers;
        let first_moe = self.first_moe_layer;
        self.cuda.sync_stream(stream)?;
        for l in 0..n_layers {
            let is_moe = matches!(&self.layers[l], LayerStorage::Gpu(g) if g.is_moe);
            if !is_moe {
                continue;
            }
            let prev_is_moe = l > 0 && matches!(&self.layers[l - 1], LayerStorage::Gpu(gp) if gp.is_moe);
            let gkey = (l, 1usize);
            if !self.moe_trunk_graphs.contains_key(&gkey) {
                self.cuda.stream_begin_capture(stream)?;
                if l == first_moe && first_moe > 0 {
                    for pd in 0..first_moe {
                        self.launch_gpu_layer_trunk(pd, 1, 0, self.scratch.d_pos.ptr, false, false)?;
                    }
                }
                self.launch_gpu_layer_trunk(l, 1, 0, self.scratch.d_pos.ptr, prev_is_moe, true)?;
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                self.moe_trunk_graphs.insert(gkey, exec);
            }
        }
        // Pre-capture indirect GPU MoE exec graphs for B=1 (slots 0..2, max_jobs 4 & 8)
        if first_moe < n_layers {
            if let LayerStorage::Gpu(g) = &self.layers[first_moe] {
                let can_ind = self.cfg.arch != ModelArch::GptOss
                    && g.moe_gate_bias_gpu.is_none()
                    && g.moe_up_bias_gpu.is_none()
                    && g.moe_down_bias_gpu.is_none()
                    && g.moe_gate_ty == g.moe_up_ty
                    && matches!(g.moe_gate_ty, GgmlType::Q2K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0)
                    && matches!(g.moe_down_ty, GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0);
                if can_ind {
                    let g_ty = g.moe_gate_ty;
                    let d_ty = g.moe_down_ty;
                    let max_chunk = self.scratch.max_batch.min(16);
                    let mut job_buckets = vec![4usize.min(max_chunk)];
                    if self.cfg.n_experts_used > 4 && max_chunk >= 8 {
                        job_buckets.push(8);
                    }
                    for &mj in &job_buckets {
                        for slot in 0..2 {
                            let _ = self.capture_moe_exec_graph(slot, g_ty, d_ty, 1, mj)?;
                        }
                    }
                }
            }
        }
        for greedy in [false, true] {
            let hkey = 2 + usize::from(greedy);
            if !self.moe_head_graphs.contains_key(&hkey) {
                self.cuda.stream_begin_capture(stream)?;
                if self.last_layer_is_moe {
                    self.kernels.vec_add_if_flag(
                        &self.cuda,
                        self.scratch.x.ptr,
                        self.scratch.h_moe_delta.dev_ptr,
                        self.scratch.h_moe_delta_flag.dev_ptr,
                        dim as i32,
                        stream,
                    )?;
                }
                if self.lm_head.ty.uses_q8_1_gpu() {
                    self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, 0, self.scratch.x_q8.ptr, dim as i32, eps, 1, stream)?;
                } else {
                    self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, 1, stream)?;
                }
                self.kernels.gemv(&self.cuda, self.lm_head.ty, self.lm_head.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.logits.ptr, 0, self.cfg.vocab_size as i32, dim as i32, 1, false, stream)?;
                if greedy {
                    self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, 1, stream)?;
                    self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, 4, stream)?;
                } else {
                    self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, self.cfg.vocab_size * 4, stream)?;
                }
                self.kernels.signal_host_flag(
                    &self.cuda,
                    self.scratch.h_sync_flag.dev_ptr,
                    self.scratch.h_sync_target.dev_ptr,
                    stream,
                )?;
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                self.moe_head_graphs.insert(hkey, exec);
            }
        }
        Ok(())
    }

    pub fn reset_cache(&mut self) -> Result<(), String> {
        self.finish_pending_prefetch(&[], None, false)?;
        self.flush_pending_demote()?;
        self.kv.pos = 0;
        for sb in self.kv.conv_states.iter().flatten() {
            self.cuda.memset_zero_async(sb.ptr, sb.bytes, self.cuda.compute_stream)?;
        }
        self.cuda.sync_stream(self.cuda.compute_stream)
    }

    pub fn rollback_kv(&mut self, new_pos: usize) {
        self.kv.pos = new_pos.min(self.kv.max_seq);
    }

    /// Snapshot LFM2 shortconv states (only needed if using speculative decode on LFM2)
    pub fn snapshot_conv_states(&self) -> Result<Vec<Vec<u8>>, String> {
        let mut snaps = Vec::new();
        for sb in &self.kv.conv_states {
            if let Some(b) = sb {
                let mut host = vec![0u8; b.bytes];
                self.cuda.d2h(&mut host, b.ptr)?;
                snaps.push(host);
            } else {
                snaps.push(Vec::new());
            }
        }
        Ok(snaps)
    }

    pub fn restore_conv_states(&self, snaps: &[Vec<u8>]) -> Result<(), String> {
        for (sb, data) in self.kv.conv_states.iter().zip(snaps.iter()) {
            if let Some(b) = sb {
                if !data.is_empty() {
                    self.cuda.h2d(b.ptr, data)?;
                }
            }
        }
        Ok(())
    }

    /// Launch GPU Attention sub-block (shared by full GPU layers and Boundary Partial-Layer GPU Split!)
    fn launch_gpu_attn_block(
        &self,
        g: &DenseLayerGpu,
        l: usize,
        b_cnt: usize,
        start_pos: usize,
        d_pos_ptr: CuDevicePtr,
    ) -> Result<(), String> {
        let dim = self.cfg.dim;
        let head_dim = self.cfg.head_dim;
        let eps = self.cfg.rms_eps;
        let b_i32 = b_cnt as i32;
        let stream = self.cuda.compute_stream;
        let aq = g.attn_q.as_ref().unwrap();
        let ak = g.attn_k.as_ref().unwrap();
        let av = g.attn_v.as_ref().unwrap();
        let ao = g.attn_o.as_ref().unwrap();

        if aq.ty.uses_q8_1_gpu() && ak.ty.uses_q8_1_gpu() && av.ty.uses_q8_1_gpu() {
            self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, g.attn_norm.ptr, 0, self.scratch.x_q8.ptr, dim as i32, eps, b_i32, stream)?;
        } else {
            self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, g.attn_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, b_i32, stream)?;
            if aq.ty.uses_q8_1_gpu() || ak.ty.uses_q8_1_gpu() || av.ty.uses_q8_1_gpu() {
                self.kernels.quantize_q8_1(&self.cuda, self.scratch.xb.ptr, self.scratch.x_q8.ptr, dim as i32, b_i32, stream)?;
            }
        }
        if aq.ty == GgmlType::Q4K && ak.ty == GgmlType::Q4K && av.ty == GgmlType::Q4K {
            self.kernels.gemv_qkv_q4_k(
                &self.cuda,
                aq.buf.ptr, ak.buf.ptr, av.buf.ptr,
                g.attn_q_bias.as_ref().map_or(0, |b| b.ptr),
                g.attn_k_bias.as_ref().map_or(0, |b| b.ptr),
                g.attn_v_bias.as_ref().map_or(0, |b| b.ptr),
                self.scratch.x_q8.ptr,
                self.scratch.q.ptr, self.scratch.k.ptr, self.scratch.v.ptr,
                aq.rows as i32, ak.rows as i32, av.rows as i32, dim as i32, b_i32, stream,
            )?;
        } else if aq.ty == GgmlType::Q6K && ak.ty == GgmlType::Q6K && av.ty == GgmlType::Q6K {
            self.kernels.gemv_qkv_q6_k(
                &self.cuda,
                aq.buf.ptr, ak.buf.ptr, av.buf.ptr,
                g.attn_q_bias.as_ref().map_or(0, |b| b.ptr),
                g.attn_k_bias.as_ref().map_or(0, |b| b.ptr),
                g.attn_v_bias.as_ref().map_or(0, |b| b.ptr),
                self.scratch.x_q8.ptr,
                self.scratch.q.ptr, self.scratch.k.ptr, self.scratch.v.ptr,
                aq.rows as i32, ak.rows as i32, av.rows as i32, dim as i32, b_i32, stream,
            )?;
        } else if aq.ty == GgmlType::Q8_0 && ak.ty == GgmlType::Q8_0 && av.ty == GgmlType::Q8_0 {
            self.kernels.gemv_qkv_q8_0(
                &self.cuda,
                aq.buf.ptr, ak.buf.ptr, av.buf.ptr,
                g.attn_q_bias.as_ref().map_or(0, |b| b.ptr),
                g.attn_k_bias.as_ref().map_or(0, |b| b.ptr),
                g.attn_v_bias.as_ref().map_or(0, |b| b.ptr),
                self.scratch.x_q8.ptr,
                self.scratch.q.ptr, self.scratch.k.ptr, self.scratch.v.ptr,
                aq.rows as i32, ak.rows as i32, av.rows as i32, dim as i32, b_i32, stream,
            )?;
        } else {
            self.kernels.gemv(&self.cuda, aq.ty, aq.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.q.ptr, g.attn_q_bias.as_ref().map_or(0, |b| b.ptr), aq.rows as i32, dim as i32, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, ak.ty, ak.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.k.ptr, g.attn_k_bias.as_ref().map_or(0, |b| b.ptr), ak.rows as i32, dim as i32, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, av.ty, av.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.v.ptr, g.attn_v_bias.as_ref().map_or(0, |b| b.ptr), av.rows as i32, dim as i32, b_i32, false, stream)?;
        }

        let layer_kv_heads = self.cfg.kv_heads_per_layer[l].max(1);
        let kc = self.kv.k_layers[l].as_ref().unwrap();
        let vc = self.kv.v_layers[l].as_ref().unwrap();

        // Wave 7A: Fused Q-Norm + K-Norm + RoPE + FP16 KV-Cache Update (1 launch instead of 4!)
        self.kernels.qk_norm_rope_kv_update_f16(
            &self.cuda,
            self.scratch.q.ptr,
            self.scratch.k.ptr,
            self.scratch.v.ptr,
            g.attn_q_norm.as_ref().map_or(0, |qn| qn.ptr),
            g.attn_k_norm.as_ref().map_or(0, |kn| kn.ptr),
            kc.ptr,
            vc.ptr,
            self.cfg.n_heads as i32,
            layer_kv_heads as i32,
            head_dim as i32,
            head_dim as i32,
            eps,
            start_pos as i32,
            d_pos_ptr,
            self.kv.max_seq as i32,
            b_i32,
            self.cfg.rope_base,
            self.cfg.rope_freq_scale,
            self.cfg.yarn_ext_factor,
            self.cfg.yarn_attn_factor,
            self.cfg.yarn_beta_fast,
            self.cfg.yarn_beta_slow,
            self.cfg.rope_orig_ctx as i32,
            self.cfg.rope_mode,
            stream,
        )?;

        let win = if g.is_sliding_window { self.cfg.sliding_window as i32 } else { 0 };
        let scale = 1.0 / (head_dim as f32).sqrt();
        // Wave 7A: Fused GQA Attention + Direct Q8_1 Quantize (eliminates quantize_q8_1 launch & attn_out round-trip!)
        let fuse_q8 = ao.ty.uses_q8_1_gpu() && (head_dim & 31) == 0;
        self.kernels.gqa_attention_f16(
            &self.cuda,
            self.scratch.q.ptr,
            kc.ptr,
            vc.ptr,
            g.attn_sinks.as_ref().map_or(0, |s| s.ptr),
            0,
            if fuse_q8 { 0 } else { self.scratch.attn_out.ptr },
            if fuse_q8 { self.scratch.x_q8.ptr } else { 0 },
            self.cfg.n_heads as i32,
            layer_kv_heads as i32,
            head_dim as i32,
            start_pos as i32,
            d_pos_ptr,
            win,
            scale,
            b_i32,
            stream,
        )?;

        if ao.ty.uses_q8_1_gpu() && !fuse_q8 {
            self.kernels.quantize_q8_1(&self.cuda, self.scratch.attn_out.ptr, self.scratch.x_q8.ptr, ao.cols as i32, b_i32, stream)?;
        }
        self.kernels.gemv(&self.cuda, ao.ty, ao.buf.ptr, self.scratch.attn_out.ptr, self.scratch.x_q8.ptr, self.scratch.x.ptr, g.attn_o_bias.as_ref().map_or(0, |b| b.ptr), ao.rows as i32, ao.cols as i32, b_i32, true, stream)?;
        Ok(())
    }

    /// Launch the GPU portion of a Boundary Partial-Layer Split (Attention, and optionally FFN Gate+Up+SwiGLU!)
    fn launch_boundary_gpu_split(
        &self,
        l: usize,
        b_cnt: usize,
        start_pos: usize,
        d_pos_ptr: CuDevicePtr,
    ) -> Result<(), String> {
        let LayerStorage::CpuTiered(meta) = &self.layers[l] else { return Ok(()); };
        let Some(ref g) = meta.boundary_gpu else { return Ok(()); };
        let dim = self.cfg.dim;
        let eps = self.cfg.rms_eps;
        let b_i32 = b_cnt as i32;
        let stream = self.cuda.compute_stream;

        self.launch_gpu_attn_block(g, l, b_cnt, start_pos, d_pos_ptr)?;
        if meta.boundary_has_ffn_gu {
            let fg = g.ffn_gate.as_ref().unwrap();
            let fu = g.ffn_up.as_ref().unwrap();
            if fg.ty.uses_q8_1_gpu() && fu.ty.uses_q8_1_gpu() {
                self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, g.ffn_norm.ptr, 0, self.scratch.x_q8.ptr, dim as i32, eps, b_i32, stream)?;
            } else {
                self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, g.ffn_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, b_i32, stream)?;
                if fg.ty.uses_q8_1_gpu() || fu.ty.uses_q8_1_gpu() {
                    self.kernels.quantize_q8_1(&self.cuda, self.scratch.xb.ptr, self.scratch.x_q8.ptr, dim as i32, b_i32, stream)?;
                }
            }
            self.kernels.gemv(&self.cuda, fg.ty, fg.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.gate.ptr, 0, fg.rows as i32, dim as i32, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, fu.ty, fu.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.up.ptr, 0, fu.rows as i32, dim as i32, b_i32, false, stream)?;
            self.kernels.swiglu(&self.cuda, self.scratch.gate.ptr, self.scratch.up.ptr, (b_cnt * fg.rows) as i32, stream)?;
            if let Some(ref h_bg) = self.h_boundary_gate {
                self.cuda.d2h_async(h_bg.ptr, self.scratch.gate.ptr, b_cnt * fg.rows * 4, stream)?;
            }
        }
        Ok(())
    }

    /// Launch a GPU layer's trunk kernels (either directly or inside CUDA Graph capture!)
    fn launch_gpu_layer_trunk(
        &self,
        l: usize,
        b_cnt: usize,
        start_pos: usize,
        d_pos_ptr: CuDevicePtr,
        with_prev_delta: bool,
        with_host_signal: bool,
    ) -> Result<(), String> {
        let dim = self.cfg.dim;
        let eps = self.cfg.rms_eps;
        let b_i32 = b_cnt as i32;
        let stream = self.cuda.compute_stream;
        let LayerStorage::Gpu(g) = &self.layers[l] else { unreachable!() };

        // Wave 7I: Fused zero-copy mapped CPU MoE delta add from Layer l-1 (eliminates 96 WDDM launches/tok!)
        if with_prev_delta {
            self.kernels.vec_add_if_flag(
                &self.cuda,
                self.scratch.x.ptr,
                self.scratch.h_moe_delta.dev_ptr,
                self.scratch.h_moe_delta_flag.dev_ptr,
                (b_cnt * dim) as i32,
                stream,
            )?;
        }

        // Pre-mixer RMSNorm (fused with Q8_1 quantization when attention/shortconv uses Q8_1!)
        if g.has_attn {
            self.launch_gpu_attn_block(g, l, b_cnt, start_pos, d_pos_ptr)?;
        } else if g.is_shortconv {
            let inp = g.sc_in_proj.as_ref().unwrap();
            let cw = g.sc_conv_w.as_ref().unwrap();
            let outp = g.sc_out_proj.as_ref().unwrap();
            let st = self.kv.conv_states[l].as_ref().unwrap();

            if inp.ty.uses_q8_1_gpu() {
                self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, g.attn_norm.ptr, 0, self.scratch.x_q8.ptr, dim as i32, eps, b_i32, stream)?;
            } else {
                self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, g.attn_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, b_i32, stream)?;
            }
            self.kernels.gemv(&self.cuda, inp.ty, inp.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.sc_in.ptr, 0, inp.rows as i32, dim as i32, b_i32, false, stream)?;
            self.kernels.lfm2_shortconv(&self.cuda, self.scratch.sc_in.ptr, cw.ptr, st.ptr, self.scratch.xb2.ptr, dim as i32, self.cfg.shortconv_l_cache as i32, b_i32, stream)?;
            if outp.ty.uses_q8_1_gpu() {
                self.kernels.quantize_q8_1(&self.cuda, self.scratch.xb2.ptr, self.scratch.x_q8.ptr, dim as i32, b_i32, stream)?;
            }
            self.kernels.gemv(&self.cuda, outp.ty, outp.buf.ptr, self.scratch.xb2.ptr, self.scratch.x_q8.ptr, self.scratch.x.ptr, 0, dim as i32, dim as i32, b_i32, true, stream)?;
        }

        // Pre-FFN RMSNorm + FFN (fused RMSNorm+Q8_1 and fused SwiGLU+Q8_1!)
        if !g.is_moe {
            let fg = g.ffn_gate.as_ref().unwrap();
            let fu = g.ffn_up.as_ref().unwrap();
            let fd = g.ffn_down.as_ref().unwrap();
            if fg.ty.uses_q8_1_gpu() && fu.ty.uses_q8_1_gpu() {
                self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, g.ffn_norm.ptr, 0, self.scratch.x_q8.ptr, dim as i32, eps, b_i32, stream)?;
            } else {
                self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, g.ffn_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, b_i32, stream)?;
                if fg.ty.uses_q8_1_gpu() || fu.ty.uses_q8_1_gpu() {
                    self.kernels.quantize_q8_1(&self.cuda, self.scratch.xb.ptr, self.scratch.x_q8.ptr, dim as i32, b_i32, stream)?;
                }
            }
            if b_cnt == 1 && fg.ty == GgmlType::Q4K && fu.ty == GgmlType::Q4K {
                self.kernels.gemv_gate_up_dual_q4_k_b1(&self.cuda, fg.buf.ptr, fu.buf.ptr, self.scratch.x_q8.ptr, self.scratch.gate.ptr, self.scratch.up.ptr, fg.rows as i32, dim as i32, stream)?;
            } else {
                self.kernels.gemv(&self.cuda, fg.ty, fg.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.gate.ptr, 0, fg.rows as i32, dim as i32, b_i32, false, stream)?;
                self.kernels.gemv(&self.cuda, fu.ty, fu.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.up.ptr, 0, fu.rows as i32, dim as i32, b_i32, false, stream)?;
            }
            if fd.ty.uses_q8_1_gpu() {
                self.kernels.swiglu_and_q8_1(&self.cuda, self.scratch.gate.ptr, self.scratch.up.ptr, self.scratch.x_q8.ptr, fg.rows as i32, b_i32, stream)?;
            } else {
                self.kernels.swiglu(&self.cuda, self.scratch.gate.ptr, self.scratch.up.ptr, (b_cnt * fg.rows) as i32, stream)?;
            }
            self.kernels.gemv(&self.cuda, fd.ty, fd.buf.ptr, self.scratch.gate.ptr, self.scratch.x_q8.ptr, self.scratch.x.ptr, 0, dim as i32, fd.cols as i32, b_i32, true, stream)?;
        } else {
            // MoE: need BOTH xb (for F32 router + CPU experts) AND x_q8 (for GPU VRAM hot experts)!
            let r = g.moe_router.as_ref().unwrap();
            if r.ty.uses_q8_1_gpu() || g.moe_gate_ty.uses_q8_1_gpu() || g.moe_up_ty.uses_q8_1_gpu() {
                self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, g.ffn_norm.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, dim as i32, eps, b_i32, stream)?;
            } else {
                self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, g.ffn_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, b_i32, stream)?;
            }
            self.kernels.gemv(
                &self.cuda,
                r.ty,
                r.buf.ptr,
                self.scratch.xb.ptr,
                self.scratch.x_q8.ptr,
                self.scratch.router_out.ptr,
                g.moe_router_bias.as_ref().map_or(0, |b| b.ptr),
                self.cfg.n_experts as i32,
                dim as i32,
                b_i32,
                false,
                stream,
            )?;
            let r_bytes = b_cnt * self.cfg.n_experts * 4;
            let x_bytes = b_cnt * dim * 4;
            self.cuda.d2h_async(self.scratch.h_router.ptr, self.scratch.router_out.ptr, r_bytes, stream)?;
            self.cuda.d2h_async(self.scratch.h_x.ptr, self.scratch.xb.ptr, x_bytes, stream)?;

            // Wave 5: GPU-Graphed Shadow-Router for Layer l+1 (costs only ~5.3 us on RTX 3050!).
            // Predicts ~73% of Layer l+1 cold NVMe misses from Layer l's normalized hidden state `xb`,
            // enabling 100% overlapped cross-layer async NVMe prefetching behind Layer l CPU + Layer l+1 GPU!
            if b_cnt == 1 && self.moe_shadow_prefetch_en && self.prefetch_max_k > 0 && l + 1 < self.cfg.n_layers {
                if let LayerStorage::Gpu(g_next) = &self.layers[l + 1] {
                    if g_next.is_moe {
                        if let Some(ref r_next) = g_next.moe_router {
                            self.kernels.gemv(
                                &self.cuda,
                                r_next.ty,
                                r_next.buf.ptr,
                                self.scratch.xb.ptr,
                                self.scratch.x_q8.ptr,
                                self.scratch.shadow_router_out.ptr,
                                g_next.moe_router_bias.as_ref().map_or(0, |b| b.ptr),
                                self.cfg.n_experts as i32,
                                dim as i32,
                                1,
                                false,
                                stream,
                            )?;
                            self.cuda.d2h_async(
                                self.scratch.h_shadow_router.ptr,
                                self.scratch.shadow_router_out.ptr,
                                self.cfg.n_experts * 4,
                                stream,
                            )?;
                        }
                    }
                }
            }

            // Wave 7I: Zero-trap mapped-pinned host completion signal (kills 48 WDDM cuStreamSynchronize traps/tok!)
            if with_host_signal {
                self.kernels.signal_host_flag(
                    &self.cuda,
                    self.scratch.h_sync_flag.dev_ptr,
                    self.scratch.h_sync_target.dev_ptr,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Forward pass for `tokens` (batch `B = tokens.len()`, 1 <= B <= max_batch).
    /// Uses full-model CUDA Graph capture+replay for VRAM-resident decode (1 WDDM launch per token!)
    /// and per-layer CUDA Graphs for MoE trunks!
    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        is_decode: bool,
        greedy_gpu_only: bool,
        stats: &mut RunStats,
    ) -> Result<(Option<u32>, usize), String> {
        let b_cnt = tokens.len();
        if b_cnt == 0 || b_cnt > self.scratch.max_batch {
            return Err(format!("Invalid batch size {b_cnt} (max {})", self.scratch.max_batch));
        }
        let start_pos = self.kv.pos;
        if start_pos + b_cnt > self.kv.max_seq {
            return Err(format!("Context length exceeded: {} + {} > {}", start_pos, b_cnt, self.kv.max_seq));
        }

        let dim = self.cfg.dim;
        let stream = self.cuda.compute_stream;
        let n_layers = self.cfg.n_layers;
        let kv_dim_global = self.cfg.n_kv_heads * self.cfg.head_dim;
        let eps = self.cfg.rms_eps;
        let b_i32 = b_cnt as i32;

        // === FAST PATH: FULL-MODEL CUDA GRAPH REPLAY FOR VRAM-RESIDENT DECODE (B=1) ===
        if is_decode && b_cnt == 1 && self.can_graph_full {
            let t_gpu = Instant::now();
            let use_gpu_emb = self.tok_emb_gpu_ptr != 0;
            // Pack [pos, tok_id] into 8 bytes -> ONE single 8-byte H2D when GPU embed is active!
            unsafe {
                let p = self.scratch.h_pos.ptr as *mut i32;
                *p = start_pos as i32;
                *p.add(1) = (tokens[0] as usize).min(self.cfg.vocab_size - 1) as i32;
            }
            if use_gpu_emb {
                self.cuda.h2d_async(self.scratch.d_pos.ptr, self.scratch.h_pos.ptr, 8, stream)?;
            } else {
                let emb_row_bytes = self.tok_emb_info.ggml_type.row_bytes(dim);
                let emb_raw = self.gguf.tensor_bytes(&self.tok_emb_info);
                let tid = (tokens[0] as usize).min(self.cfg.vocab_size - 1);
                let src = &emb_raw[tid * emb_row_bytes..(tid + 1) * emb_row_bytes];
                dequantize_row(self.tok_emb_info.ggml_type, src, &mut self.scratch.h_x.as_f32_mut_slice()[..dim]);
                self.cuda.h2d_async(self.scratch.x.ptr, self.scratch.h_x.ptr, dim * 4, stream)?;
                self.cuda.h2d_async(self.scratch.d_pos.ptr, self.scratch.h_pos.ptr, 4, stream)?;
            }

            let graph_slot_empty = if greedy_gpu_only {
                self.decode_graph_greedy.is_none()
            } else {
                self.decode_graph_logits.is_none()
            };

            if graph_slot_empty {
                self.cuda.sync_stream(stream)?;
                self.cuda.stream_begin_capture(stream)?;
                if use_gpu_emb {
                    let d_tok_ptr = self.scratch.d_pos.ptr + 4;
                    self.kernels.embed_lookup(&self.cuda, self.tok_emb_info.ggml_type, self.tok_emb_gpu_ptr, d_tok_ptr, self.scratch.x.ptr, dim as i32, stream)?;
                }
                for l in 0..n_layers {
                    self.launch_gpu_layer_trunk(l, 1, 0, self.scratch.d_pos.ptr, false, false)?;
                }
                if self.lm_head.ty.uses_q8_1_gpu() {
                    self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, 0, self.scratch.x_q8.ptr, dim as i32, eps, 1, stream)?;
                } else {
                    self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, 1, stream)?;
                }
                self.kernels.gemv(&self.cuda, self.lm_head.ty, self.lm_head.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.logits.ptr, 0, self.cfg.vocab_size as i32, dim as i32, 1, false, stream)?;
                if greedy_gpu_only {
                    self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, 1, stream)?;
                    self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, 4, stream)?;
                } else {
                    self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, self.cfg.vocab_size * 4, stream)?;
                }
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                if greedy_gpu_only {
                    self.decode_graph_greedy = Some(exec);
                } else {
                    self.decode_graph_logits = Some(exec);
                }
            }

            let exec = if greedy_gpu_only {
                self.decode_graph_greedy.unwrap()
            } else {
                self.decode_graph_logits.unwrap()
            };
            self.cuda.graph_launch(exec, stream)?;
            self.cuda.sync_stream(stream)?;

            self.kv.pos = start_pos + 1;
            stats.t_gpu_trunk_s += dur_s(t_gpu.elapsed());
            stats.vram_bytes_read += self.trunk_vram_bytes_per_tok;
            let cur_kv_bytes = (self.kv.pos * kv_dim_global * 2 * 2 * self.kv.k_layers.iter().filter(|x| x.is_some()).count()) as u64;
            stats.vram_bytes_read += cur_kv_bytes;

            if greedy_gpu_only {
                stats.pcie_bytes_xfer += if use_gpu_emb { 12 } else { (dim * 4 + 8) as u64 };
                let tok = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
                return Ok((Some(tok), 1));
            } else {
                stats.pcie_bytes_xfer += (self.cfg.vocab_size * 4 + 8) as u64;
                return Ok((None, 1));
            }
        }

        // === FAST PATH B: BATCHED CUDA GRAPH REPLAY FOR SPECULATIVE VERIFY (B=2..8, VRAM-RESIDENT!) ===
        if is_decode && b_cnt >= 2 && b_cnt <= 8 && self.can_graph_full {
            let t_gpu = Instant::now();
            let emb_row_bytes = self.tok_emb_info.ggml_type.row_bytes(dim);
            let emb_raw = self.gguf.tensor_bytes(&self.tok_emb_info);
            {
                let h_x = self.scratch.h_x.as_f32_mut_slice();
                for (bi, &tok) in tokens.iter().enumerate() {
                    let tid = (tok as usize).min(self.cfg.vocab_size - 1);
                    let src = &emb_raw[tid * emb_row_bytes..(tid + 1) * emb_row_bytes];
                    dequantize_row(self.tok_emb_info.ggml_type, src, &mut h_x[bi * dim..(bi + 1) * dim]);
                }
            }
            unsafe { *(self.scratch.h_pos.ptr as *mut i32) = start_pos as i32; }
            self.cuda.h2d_async(self.scratch.x.ptr, self.scratch.h_x.ptr, b_cnt * dim * 4, stream)?;
            self.cuda.h2d_async(self.scratch.d_pos.ptr, self.scratch.h_pos.ptr, 4, stream)?;

            let g_key = b_cnt * 2 + if greedy_gpu_only { 1 } else { 0 };
            if !self.decode_graph_batch.contains_key(&g_key) {
                self.cuda.sync_stream(stream)?;
                self.cuda.stream_begin_capture(stream)?;
                for l in 0..n_layers {
                    self.launch_gpu_layer_trunk(l, b_cnt, 0, self.scratch.d_pos.ptr, false, false)?;
                }
                if self.lm_head.ty.uses_q8_1_gpu() {
                    self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, 0, self.scratch.x_q8.ptr, dim as i32, eps, b_i32, stream)?;
                } else {
                    self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, b_i32, stream)?;
                }
                self.kernels.gemv(&self.cuda, self.lm_head.ty, self.lm_head.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.logits.ptr, 0, self.cfg.vocab_size as i32, dim as i32, b_i32, false, stream)?;
                if greedy_gpu_only {
                    self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, b_i32, stream)?;
                    self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, b_cnt * 4, stream)?;
                } else {
                    self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, b_cnt * self.cfg.vocab_size * 4, stream)?;
                }
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                self.decode_graph_batch.insert(g_key, exec);
            }

            let exec = self.decode_graph_batch[&g_key];
            self.cuda.graph_launch(exec, stream)?;
            self.cuda.sync_stream(stream)?;

            self.kv.pos = start_pos + b_cnt;
            stats.t_gpu_trunk_s += dur_s(t_gpu.elapsed());
            stats.vram_bytes_read += self.trunk_vram_bytes_per_tok;
            if greedy_gpu_only {
                stats.pcie_bytes_xfer += (b_cnt * dim * 4 + 4 + b_cnt * 4) as u64;
                let tok0 = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
                return Ok((Some(tok0), b_cnt));
            } else {
                stats.pcie_bytes_xfer += (b_cnt * (dim + self.cfg.vocab_size) * 4 + 4) as u64;
                return Ok((None, b_cnt));
            }
        }

        // === FAST PATH C: HYBRID GPU PREFIX (+ BOUNDARY SPLIT) + CPU/NVME ZERO-COPY PING-PONG DENSE PATH ===
        if self.cfg.n_experts == 0 && self.gpu_layer_count < n_layers {
            let gpu_n = self.gpu_layer_count;
            let has_boundary_gpu = matches!(
                &self.layers[gpu_n],
                LayerStorage::CpuTiered(m) if m.boundary_gpu.is_some()
            );
            let first_cpu_is_nvme = matches!(
                &self.layers[gpu_n],
                LayerStorage::CpuTiered(m) if m.ram_arena.is_none()
            );
            let mut pre_submitted_first = false;

            if gpu_n == 0 && !has_boundary_gpu {
                // --cpu-only path: dequantize embeddings directly into cpu_x_host!
                let emb_row_bytes = self.tok_emb_info.ggml_type.row_bytes(dim);
                let emb_raw = self.gguf.tensor_bytes(&self.tok_emb_info);
                for (bi, &tok) in tokens.iter().enumerate() {
                    let tid = (tok as usize).min(self.cfg.vocab_size - 1);
                    let src = &emb_raw[tid * emb_row_bytes..(tid + 1) * emb_row_bytes];
                    dequantize_row(
                        self.tok_emb_info.ggml_type,
                        src,
                        &mut self.cpu_x_host[bi * dim..(bi + 1) * dim],
                    );
                }
                if first_cpu_is_nvme {
                    self.dense_io_worker.as_mut().unwrap().submit_layer(
                        &self.layers,
                        self.dense_nvme_arenas.as_mut().unwrap(),
                        0,
                        0,
                    );
                    pre_submitted_first = true;
                }
            } else {
                let t_gpu = Instant::now();
                let use_gpu_emb = b_cnt == 1 && self.tok_emb_gpu_ptr != 0;
                if is_decode && b_cnt <= 8 {
                    unsafe {
                        let p = self.scratch.h_pos.ptr as *mut i32;
                        *p = start_pos as i32;
                        if use_gpu_emb {
                            *p.add(1) = (tokens[0] as usize).min(self.cfg.vocab_size - 1) as i32;
                        }
                    }
                    if use_gpu_emb {
                        self.cuda.h2d_async(self.scratch.d_pos.ptr, self.scratch.h_pos.ptr, 8, stream)?;
                    } else {
                        let emb_row_bytes = self.tok_emb_info.ggml_type.row_bytes(dim);
                        let emb_raw = self.gguf.tensor_bytes(&self.tok_emb_info);
                        {
                            let h_x = self.scratch.h_x.as_f32_mut_slice();
                            for (bi, &tok) in tokens.iter().enumerate() {
                                let tid = (tok as usize).min(self.cfg.vocab_size - 1);
                                let src = &emb_raw[tid * emb_row_bytes..(tid + 1) * emb_row_bytes];
                                dequantize_row(self.tok_emb_info.ggml_type, src, &mut h_x[bi * dim..(bi + 1) * dim]);
                            }
                        }
                        self.cuda.h2d_async(self.scratch.x.ptr, self.scratch.h_x.ptr, b_cnt * dim * 4, stream)?;
                        self.cuda.h2d_async(self.scratch.d_pos.ptr, self.scratch.h_pos.ptr, 4, stream)?;
                    }

                    if !self.dense_prefix_graphs.contains_key(&b_cnt) {
                        self.cuda.sync_stream(stream)?;
                        self.cuda.stream_begin_capture(stream)?;
                        if use_gpu_emb {
                            let d_tok_ptr = self.scratch.d_pos.ptr + 4;
                            self.kernels.embed_lookup(
                                &self.cuda,
                                self.tok_emb_info.ggml_type,
                                self.tok_emb_gpu_ptr,
                                d_tok_ptr,
                                self.scratch.x.ptr,
                                dim as i32,
                                stream,
                            )?;
                        }
                        for l in 0..gpu_n {
                            self.launch_gpu_layer_trunk(l, b_cnt, 0, self.scratch.d_pos.ptr, false, false)?;
                        }
                        if has_boundary_gpu {
                            self.launch_boundary_gpu_split(gpu_n, b_cnt, 0, self.scratch.d_pos.ptr)?;
                        }
                        self.cuda.d2h_async(self.scratch.h_x.ptr, self.scratch.x.ptr, b_cnt * dim * 4, stream)?;
                        let g = self.cuda.stream_end_capture(stream)?;
                        let exec = self.cuda.graph_instantiate(g)?;
                        self.dense_prefix_graphs.insert(b_cnt, exec);
                    }
                    let exec = self.dense_prefix_graphs[&b_cnt];
                    self.cuda.graph_launch(exec, stream)?;
                    let _ = self.cuda.stream_kick(stream);
                } else {
                    // Prefill or B > 8: direct ungraphed GPU prefix (+ boundary split) + D2H h_x
                    let emb_row_bytes = self.tok_emb_info.ggml_type.row_bytes(dim);
                    let emb_raw = self.gguf.tensor_bytes(&self.tok_emb_info);
                    {
                        let h_x = self.scratch.h_x.as_f32_mut_slice();
                        for (bi, &tok) in tokens.iter().enumerate() {
                            let tid = (tok as usize).min(self.cfg.vocab_size - 1);
                            let src = &emb_raw[tid * emb_row_bytes..(tid + 1) * emb_row_bytes];
                            dequantize_row(self.tok_emb_info.ggml_type, src, &mut h_x[bi * dim..(bi + 1) * dim]);
                        }
                    }
                    self.cuda.h2d_async(self.scratch.x.ptr, self.scratch.h_x.ptr, b_cnt * dim * 4, stream)?;
                    for l in 0..gpu_n {
                        self.launch_gpu_layer_trunk(l, b_cnt, start_pos, 0, false, false)?;
                    }
                    if has_boundary_gpu {
                        self.launch_boundary_gpu_split(gpu_n, b_cnt, start_pos, 0)?;
                    }
                    self.cuda.d2h_async(self.scratch.h_x.ptr, self.scratch.x.ptr, b_cnt * dim * 4, stream)?;
                }

                // Overlap first NVMe dense layer DMA with GPU prefix execution!
                if first_cpu_is_nvme {
                    self.dense_io_worker.as_mut().unwrap().submit_layer(
                        &self.layers,
                        self.dense_nvme_arenas.as_mut().unwrap(),
                        gpu_n,
                        0,
                    );
                    pre_submitted_first = true;
                }

                self.cuda.sync_stream(stream)?;
                if is_decode {
                    stats.t_gpu_trunk_s += dur_s(t_gpu.elapsed());
                    stats.pcie_bytes_xfer += (b_cnt * dim * 4 * if use_gpu_emb { 1 } else { 2 }) as u64;
                }
                self.cpu_x_host[..b_cnt * dim]
                    .copy_from_slice(&self.scratch.h_x.as_f32_slice()[..b_cnt * dim]);
            }

            // Execute all CPU Tier-1 RAM & Tier-2 Ping-Pong NVMe layers with 0 GPU roundtrips!
            self.execute_cpu_dense_range(gpu_n, n_layers, b_cnt, start_pos, is_decode, pre_submitted_first, stats)?;

            // Final GPU Head (H2D + RMSNorm + LM Head + Argmax/Logits — 1 CUDA Graph launch on decode!)
            let t_head = Instant::now();
            let n_logit_rows = if !is_decode && b_cnt > 1 { 1 } else { b_cnt };
            if is_decode && b_cnt <= 8 {
                self.scratch.h_x.as_f32_mut_slice()[..b_cnt * dim]
                    .copy_from_slice(&self.cpu_x_host[..b_cnt * dim]);
                let hkey = b_cnt * 2 + if greedy_gpu_only { 1 } else { 0 };
                if !self.dense_head_graphs.contains_key(&hkey) {
                    self.cuda.sync_stream(stream)?;
                    self.cuda.stream_begin_capture(stream)?;
                    self.cuda.h2d_async(self.scratch.x.ptr, self.scratch.h_x.ptr, b_cnt * dim * 4, stream)?;
                    if self.lm_head.ty.uses_q8_1_gpu() {
                        self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, 0, self.scratch.x_q8.ptr, dim as i32, eps, b_i32, stream)?;
                    } else {
                        self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, b_i32, stream)?;
                    }
                    self.kernels.gemv(&self.cuda, self.lm_head.ty, self.lm_head.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.logits.ptr, 0, self.cfg.vocab_size as i32, dim as i32, b_i32, false, stream)?;
                    if greedy_gpu_only {
                        self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, b_i32, stream)?;
                        self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, b_cnt * 4, stream)?;
                    } else {
                        self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, b_cnt * self.cfg.vocab_size * 4, stream)?;
                    }
                    let g = self.cuda.stream_end_capture(stream)?;
                    let exec = self.cuda.graph_instantiate(g)?;
                    self.dense_head_graphs.insert(hkey, exec);
                }
                let exec = self.dense_head_graphs[&hkey];
                self.cuda.graph_launch(exec, stream)?;
                self.cuda.sync_stream(stream)?;

                self.kv.pos = start_pos + b_cnt;
                stats.t_gpu_trunk_s += dur_s(t_head.elapsed());
                stats.vram_bytes_read += self.trunk_vram_bytes_per_tok;
                let gpu_kv_layers = self.kv.k_layers.iter().filter(|x| x.is_some()).count();
                stats.vram_bytes_read += (self.kv.pos * kv_dim_global * 2 * 2 * gpu_kv_layers) as u64;
                if greedy_gpu_only {
                    stats.pcie_bytes_xfer += (b_cnt * dim * 4 + b_cnt * 4) as u64;
                    let tok = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
                    return Ok((Some(tok), b_cnt));
                } else {
                    stats.pcie_bytes_xfer += (b_cnt * (dim + self.cfg.vocab_size) * 4) as u64;
                    return Ok((None, b_cnt));
                }
            } else {
                // Prefill / B > 8 final head: upload only last row when prefilling B > 1!
                let src_row_off = if !is_decode && b_cnt > 1 { (b_cnt - 1) * dim } else { 0 };
                self.scratch.h_x.as_f32_mut_slice()[..n_logit_rows * dim]
                    .copy_from_slice(&self.cpu_x_host[src_row_off..src_row_off + n_logit_rows * dim]);
                self.cuda.h2d_async(self.scratch.x.ptr, self.scratch.h_x.ptr, n_logit_rows * dim * 4, stream)?;
                if self.lm_head.ty.uses_q8_1_gpu() {
                    self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, 0, self.scratch.x_q8.ptr, dim as i32, eps, n_logit_rows as i32, stream)?;
                } else {
                    self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, n_logit_rows as i32, stream)?;
                }
                self.kernels.gemv(&self.cuda, self.lm_head.ty, self.lm_head.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.logits.ptr, 0, self.cfg.vocab_size as i32, dim as i32, n_logit_rows as i32, false, stream)?;
                self.kv.pos = start_pos + b_cnt;
                if greedy_gpu_only {
                    self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, n_logit_rows as i32, stream)?;
                    self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, n_logit_rows * 4, stream)?;
                    self.cuda.sync_stream(stream)?;
                    if is_decode {
                        stats.t_gpu_trunk_s += dur_s(t_head.elapsed());
                        stats.vram_bytes_read += self.trunk_vram_bytes_per_tok;
                        stats.pcie_bytes_xfer += (n_logit_rows * (dim * 4 + 4)) as u64;
                    }
                    let tok = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
                    return Ok((Some(tok), n_logit_rows));
                } else {
                    let logit_bytes = n_logit_rows * self.cfg.vocab_size * 4;
                    self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, logit_bytes, stream)?;
                    self.cuda.sync_stream(stream)?;
                    if is_decode {
                        stats.t_gpu_trunk_s += dur_s(t_head.elapsed());
                        stats.vram_bytes_read += self.trunk_vram_bytes_per_tok;
                        stats.pcie_bytes_xfer += (n_logit_rows * dim * 4 + logit_bytes) as u64;
                    }
                    return Ok((None, n_logit_rows));
                }
            }
        }

        // Complete any in-flight async cross-layer NVMe prefetch, VRAM->RAM demotion & H2D promotion from previous step!
        self.finish_pending_prefetch(&[], None, false)?;
        self.flush_pending_demote()?;
        if let Some(vcache) = self.vram_exp_cache.as_mut() {
            vcache.begin_step(&self.cuda)?;
        }

        // 1. Lookup token embeddings from mmap on CPU -> pinned H2D into scratch.x
        let emb_row_bytes = self.tok_emb_info.ggml_type.row_bytes(dim);
        let emb_raw = self.gguf.tensor_bytes(&self.tok_emb_info);
        {
            let h_x = self.scratch.h_x.as_f32_mut_slice();
            for (bi, &tok) in tokens.iter().enumerate() {
                let tid = (tok as usize).min(self.cfg.vocab_size - 1);
                let src = &emb_raw[tid * emb_row_bytes..(tid + 1) * emb_row_bytes];
                dequantize_row(self.tok_emb_info.ggml_type, src, &mut h_x[bi * dim..(bi + 1) * dim]);
            }
        }
        self.cuda.h2d_async(self.scratch.x.ptr, self.scratch.h_x.ptr, b_cnt * dim * 4, stream)?;
        if is_decode {
            stats.pcie_bytes_xfer += (b_cnt * dim * 4) as u64;
        }

        // Upload dynamic d_pos once per step for MoE per-layer trunk CUDA Graphs (B=1..8!)
        let use_moe_trunk_graph = is_decode && b_cnt <= 8 && self.cfg.n_experts > 0;
        self.set_mapped_delta_flag(false);
        if use_moe_trunk_graph {
            unsafe { *(self.scratch.h_pos.ptr as *mut i32) = start_pos as i32; }
            self.cuda.h2d_async(self.scratch.d_pos.ptr, self.scratch.h_pos.ptr, 4, stream)?;
        }

        // 2. Transformer / Hybrid ShortConv + MoE Layer Stack
        let t_all_gpu = Instant::now();
        let first_moe = self.first_moe_layer;
        for l in 0..n_layers {
            if use_moe_trunk_graph && l < first_moe {
                continue; // Leading dense layers fused directly into `moe_trunk_graphs[(first_moe, b_cnt)]`!
            }
            let is_gpu = matches!(self.layers[l], LayerStorage::Gpu(_));
            if is_gpu {
                let is_moe = match &self.layers[l] {
                    LayerStorage::Gpu(g) => g.is_moe,
                    _ => unreachable!(),
                };
                if is_moe && use_moe_trunk_graph {
                    let t_tr = Instant::now();
                    let gkey = (l, b_cnt);
                    if !self.moe_trunk_graphs.contains_key(&gkey) {
                        let prev_is_moe = l > 0 && matches!(&self.layers[l - 1], LayerStorage::Gpu(gp) if gp.is_moe);
                        self.cuda.sync_stream(stream)?;
                        self.cuda.stream_begin_capture(stream)?;
                        if l == first_moe && first_moe > 0 {
                            for pd in 0..first_moe {
                                self.launch_gpu_layer_trunk(pd, b_cnt, 0, self.scratch.d_pos.ptr, false, false)?;
                            }
                        }
                        self.launch_gpu_layer_trunk(l, b_cnt, 0, self.scratch.d_pos.ptr, prev_is_moe, true)?;
                        let g = self.cuda.stream_end_capture(stream)?;
                        let exec = self.cuda.graph_instantiate(g)?;
                        self.moe_trunk_graphs.insert(gkey, exec);
                    }
                    let exec = self.moe_trunk_graphs[&gkey];
                    let target = self.arm_sync_flag();
                    self.cuda.graph_launch(exec, stream)?;
                    self.wait_sync_flag(target, stream)?;
                    stats.t_gpu_trunk_s += dur_s(t_tr.elapsed());
                    stats.pcie_bytes_xfer += (b_cnt * (self.cfg.n_experts + dim) * 4) as u64;
                    let next_is_graphed = (l + 1 == n_layers)
                        || matches!(&self.layers[l + 1], LayerStorage::Gpu(gn) if gn.is_moe);
                    self.execute_moe_layer(l, b_cnt, is_decode, true, next_is_graphed, stats)?;
                } else {
                    let t_tr = Instant::now();
                    self.launch_gpu_layer_trunk(l, b_cnt, start_pos, 0, false, false)?;
                    if is_moe {
                        self.cuda.sync_stream(stream)?;
                        if is_decode {
                            stats.t_gpu_trunk_s += dur_s(t_tr.elapsed());
                            stats.pcie_bytes_xfer += (b_cnt * (self.cfg.n_experts + dim) * 4) as u64;
                        }
                        self.execute_moe_layer(l, b_cnt, is_decode, false, false, stats)?;
                    }
                }
            } else {
                return Err(format!("Unexpected CpuTiered layer {l} in MoE/full-GPU path"));
            }
        }

        // 3. Final RMSNorm + LM Head (CUDA-Graphed + zero-copy mapped delta add + zero-trap spin wait!)
        let t_head = Instant::now();
        let n_logit_rows = if !is_decode && b_cnt > 1 { 1 } else { b_cnt };
        if is_decode && b_cnt <= 8 && self.cfg.n_experts > 0 {
            let hkey = b_cnt * 2 + if greedy_gpu_only { 1 } else { 0 };
            if !self.moe_head_graphs.contains_key(&hkey) {
                self.cuda.sync_stream(stream)?;
                self.cuda.stream_begin_capture(stream)?;
                if self.last_layer_is_moe {
                    self.kernels.vec_add_if_flag(
                        &self.cuda,
                        self.scratch.x.ptr,
                        self.scratch.h_moe_delta.dev_ptr,
                        self.scratch.h_moe_delta_flag.dev_ptr,
                        (b_cnt * dim) as i32,
                        stream,
                    )?;
                }
                if self.lm_head.ty.uses_q8_1_gpu() {
                    self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, 0, self.scratch.x_q8.ptr, dim as i32, eps, b_i32, stream)?;
                } else {
                    self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, b_i32, stream)?;
                }
                self.kernels.gemv(&self.cuda, self.lm_head.ty, self.lm_head.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.logits.ptr, 0, self.cfg.vocab_size as i32, dim as i32, b_i32, false, stream)?;
                if greedy_gpu_only {
                    self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, b_i32, stream)?;
                    self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, b_cnt * 4, stream)?;
                } else {
                    self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, b_cnt * self.cfg.vocab_size * 4, stream)?;
                }
                self.kernels.signal_host_flag(
                    &self.cuda,
                    self.scratch.h_sync_flag.dev_ptr,
                    self.scratch.h_sync_target.dev_ptr,
                    stream,
                )?;
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                self.moe_head_graphs.insert(hkey, exec);
            }
            let exec = self.moe_head_graphs[&hkey];
            let target = self.arm_sync_flag();
            self.cuda.graph_launch(exec, stream)?;
            self.wait_sync_flag(target, stream)?;

            self.kv.pos = start_pos + b_cnt;
            stats.vram_bytes_read += self.trunk_vram_bytes_per_tok;
            let cur_kv_bytes = (self.kv.pos * kv_dim_global * 2 * 2 * self.kv.k_layers.iter().filter(|x| x.is_some()).count()) as u64;
            stats.vram_bytes_read += cur_kv_bytes;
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

        self.kernels.rms_norm(&self.cuda, self.scratch.x.ptr, self.output_norm.ptr, self.scratch.xb.ptr, dim as i32, eps, b_i32, stream)?;

        if !is_decode && b_cnt > 1 {
            let last_x = self.scratch.xb.ptr + ((b_cnt - 1) * dim * 4) as u64;
            if self.lm_head.ty.uses_q8_1_gpu() {
                self.kernels.quantize_q8_1(&self.cuda, last_x, self.scratch.x_q8.ptr, dim as i32, 1, stream)?;
            }
            self.kernels.gemv(&self.cuda, self.lm_head.ty, self.lm_head.buf.ptr, last_x, self.scratch.x_q8.ptr, self.scratch.logits.ptr, 0, self.cfg.vocab_size as i32, dim as i32, 1, false, stream)?;
        } else {
            if self.lm_head.ty.uses_q8_1_gpu() {
                self.kernels.quantize_q8_1(&self.cuda, self.scratch.xb.ptr, self.scratch.x_q8.ptr, dim as i32, b_i32, stream)?;
            }
            self.kernels.gemv(&self.cuda, self.lm_head.ty, self.lm_head.buf.ptr, self.scratch.xb.ptr, self.scratch.x_q8.ptr, self.scratch.logits.ptr, 0, self.cfg.vocab_size as i32, dim as i32, b_i32, false, stream)?;
        }

        self.kv.pos = start_pos + b_cnt;
        if is_decode {
            stats.vram_bytes_read += self.trunk_vram_bytes_per_tok;
            let cur_kv_bytes = (self.kv.pos * kv_dim_global * 2 * 2 * self.kv.k_layers.iter().filter(|x| x.is_some()).count()) as u64;
            stats.vram_bytes_read += cur_kv_bytes;
        }

        if greedy_gpu_only {
            self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, n_logit_rows as i32, stream)?;
            self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, n_logit_rows * 4, stream)?;
            self.cuda.sync_stream(stream)?;
            if is_decode {
                let total_dt = dur_s(t_all_gpu.elapsed());
                if self.cfg.n_experts == 0 && self.can_graph_full {
                    stats.t_gpu_trunk_s += total_dt;
                } else {
                    stats.t_gpu_trunk_s += dur_s(t_head.elapsed());
                }
                stats.pcie_bytes_xfer += (n_logit_rows * 4) as u64;
            }
            let tok = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
            return Ok((Some(tok), n_logit_rows));
        }

        let logit_bytes = n_logit_rows * self.cfg.vocab_size * 4;
        self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, logit_bytes, stream)?;
        self.cuda.sync_stream(stream)?;
        if is_decode {
            let total_dt = dur_s(t_all_gpu.elapsed());
            if self.cfg.n_experts == 0 && self.can_graph_full {
                stats.t_gpu_trunk_s += total_dt;
            } else {
                stats.t_gpu_trunk_s += dur_s(t_head.elapsed());
            }
            stats.pcie_bytes_xfer += logit_bytes as u64;
        }
        Ok((None, n_logit_rows))
    }

    #[inline]
    pub fn argmax_row(&self, row: usize) -> u32 {
        unsafe { *(self.scratch.h_argmax.ptr as *const i32).add(row) as u32 }
    }

    pub fn logits_row(&self, row: usize) -> &[f32] {
        let v = self.cfg.vocab_size;
        &self.scratch.h_logits.as_f32_slice()[row * v..(row + 1) * v]
    }

    pub fn logits_row_mut(&mut self, row: usize) -> &mut [f32] {
        let v = self.cfg.vocab_size;
        &mut self.scratch.h_logits.as_f32_mut_slice()[row * v..(row + 1) * v]
    }

    /// Hybrid 3-Tier Sparse MoE Layer Execution (Tier 0 VRAM CUDA + Tier 1 RAM AVX2 + Tier 2 Async NVMe)
    /// Note: router logits and xb have ALREADY been computed and copied to pinned host memory
    /// by `launch_gpu_layer_trunk` (possibly inside a CUDA Graph!).
    fn execute_moe_layer(
        &mut self,
        l: usize,
        b_cnt: usize,
        is_decode: bool,
        use_moe_graph: bool,
        next_is_graphed_consumer: bool,
        stats: &mut RunStats,
    ) -> Result<(), String> {
        let dim = self.cfg.dim;
        let effn = self.cfg.expert_ffn_dim;
        let n_exp = self.cfg.n_experts;
        let top_k = self.cfg.n_experts_used;
        let stream = self.cuda.compute_stream;

        // 1. Top-K Expert Routing & Unique Expert Grouping across all B tokens
        let mut expert_routes: HashMap<usize, Vec<(usize, f32)>> = HashMap::with_capacity(top_k * b_cnt);
        let gating_func = self.cfg.expert_gating_func;
        let is_gpt_oss = self.cfg.arch == ModelArch::GptOss;
        let is_lfm2 = self.cfg.arch == ModelArch::Lfm2Moe;
        {
            let router_vals = self.scratch.h_router.as_f32_slice();
            let LayerStorage::Gpu(g) = &self.layers[l] else { unreachable!() };
            let exp_bias = g.moe_exp_probs_b.as_deref();

            let mut scores = vec![0.0f32; n_exp];
            let mut sel_scores = vec![(0usize, 0.0f32); n_exp];
            for bi in 0..b_cnt {
                let row = &router_vals[bi * n_exp..(bi + 1) * n_exp];
                if is_lfm2 || gating_func == 2 {
                    // Sigmoid gating + optional exp_probs_b selection bias
                    for e in 0..n_exp {
                        let p = 1.0 / (1.0 + (-row[e]).exp());
                        scores[e] = p;
                        let sb = p + exp_bias.map_or(0.0, |eb| eb[e]);
                        sel_scores[e] = (e, sb);
                    }
                    sel_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let mut wsum = 0.0f32;
                    for k in 0..top_k {
                        wsum += scores[sel_scores[k].0];
                    }
                    let inv = if wsum > 1e-12 { 1.0 / wsum } else { 1.0 };
                    for k in 0..top_k {
                        let eid = sel_scores[k].0;
                        expert_routes.entry(eid).or_default().push((bi, scores[eid] * inv));
                    }
                } else if is_gpt_oss {
                    // gpt-oss: top-k BEFORE softmax, then softmax over the selected top-k logits!
                    for e in 0..n_exp {
                        sel_scores[e] = (e, row[e]);
                    }
                    sel_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let max_v = sel_scores[0].1;
                    let mut wsum = 0.0f32;
                    let mut top_w = [0.0f32; 16];
                    for k in 0..top_k {
                        let v = (sel_scores[k].1 - max_v).exp();
                        top_w[k] = v;
                        wsum += v;
                    }
                    let inv = 1.0 / wsum;
                    for k in 0..top_k {
                        let eid = sel_scores[k].0;
                        expert_routes.entry(eid).or_default().push((bi, top_w[k] * inv));
                    }
                } else {
                    // Qwen3-MoE: softmax over all experts, select top-K, re-normalize (norm_topk_prob=true)
                    let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for e in 0..n_exp {
                        let v = (row[e] - max_v).exp();
                        scores[e] = v;
                        sum += v;
                    }
                    let inv_all = 1.0 / sum;
                    for e in 0..n_exp {
                        sel_scores[e] = (e, scores[e] * inv_all);
                    }
                    sel_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let mut wsum = 0.0f32;
                    for k in 0..top_k {
                        wsum += sel_scores[k].1;
                    }
                    let inv = if wsum > 1e-12 { 1.0 / wsum } else { 1.0 };
                    for k in 0..top_k {
                        let eid = sel_scores[k].0;
                        expert_routes.entry(eid).or_default().push((bi, sel_scores[k].1 * inv));
                    }
                }
            }
        }

        // If an async VRAM->RAM demotion from an earlier layer belongs to THIS layer, commit it before lookup!
        if matches!(self.pending_demote, Some((_, ek, _)) if ek.layer as usize == l) {
            self.flush_pending_demote()?;
        }

        // If an in-flight cross-layer NVMe prefetch is NOT for this decode layer, finish & discard it now!
        if let Some((pf_l, _)) = self.pending_prefetch {
            if !is_decode || b_cnt != 1 || pf_l != l {
                self.finish_pending_prefetch(&[], if is_decode { Some(stats) } else { None }, is_decode)?;
            }
        }

        // 3. Classify active experts across Tier 0 (VRAM), Tier 1 (RAM LRU), In-Flight Prefetch, & Tier 2 (NVMe Cold)
        let mut gpu_jobs: Vec<(usize, VramExpertPtrs, Vec<(usize, f32)>)> = Vec::new();
        let mut cpu_ram_hits: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
        let mut pf_hits: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
        let mut nvme_misses: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        let mut protected_ram_slots: Vec<usize> = Vec::new();

        let layer_exp_bytes = {
            let LayerStorage::Gpu(g) = &self.layers[l] else { unreachable!() };
            g.moe_expert_locs.first().map_or(self.active_expert_bytes, |loc| loc.total_bytes() as u64)
        };

        {
            let vcache = self.vram_exp_cache.as_mut().unwrap();
            let rcache = self.ram_exp_cache.as_mut().unwrap();
            let pf_slice = self.pending_prefetch.as_ref().map(|(_, v)| v.as_slice());
            for (eid, routes) in expert_routes {
                let key = ExpertKey { layer: l as u16, expert: eid as u16 };
                vcache.record_hit(key);
                if let Some(ptrs) = vcache.get(key) {
                    if is_decode {
                        stats.tier0_vram_hits += 1;
                        stats.vram_bytes_read += layer_exp_bytes;
                    }
                    gpu_jobs.push((eid, ptrs, routes));
                } else if let Some(slot) = rcache.touch(key) {
                    if is_decode {
                        stats.tier1_ram_hits += 1;
                        stats.ram_bytes_read += layer_exp_bytes;
                    }
                    protected_ram_slots.push(slot);
                    cpu_ram_hits.push((eid, slot, routes));
                } else if let Some(pf_slot) = pf_slice.and_then(|v| {
                    v.iter().find_map(|&(pk, ps, _)| (pk == key).then_some(ps))
                }) {
                    // Shadow-router HIT: this cold expert is ALREADY streaming in via NVMe DMA since Layer l-1!
                    if is_decode {
                        stats.tier2_nvme_misses += 1;
                        stats.ram_bytes_read += layer_exp_bytes;
                    }
                    protected_ram_slots.push(pf_slot);
                    pf_hits.push((eid, pf_slot, routes));
                } else {
                    if is_decode {
                        stats.tier2_nvme_misses += 1;
                        stats.ram_bytes_read += layer_exp_bytes;
                    }
                    nvme_misses.push((eid, routes));
                }
            }
        }

        // 4. LAUNCH TIER 0 VRAM HOT EXPERTS ON GPU IMMEDIATELY (ASYNC ON COMPUTE STREAM!)
        // Batched Multi-Expert Kernels collapse 34 WDDM launches/layer -> ONLY 3 LAUNCHES/LAYER!
        // While GPU crunches VRAM experts at 187 GB/s, CPU simultaneously fetches Tier 2 NVMe
        // and runs Tier 1 RAM AVX-512 VNNI experts in parallel!!
        let has_gpu_jobs = !gpu_jobs.is_empty();
        let mut gpu_used_moe_acc = false;
        if has_gpu_jobs {
            let LayerStorage::Gpu(g) = &self.layers[l] else { unreachable!() };
            let g_ty = g.moe_gate_ty;
            let u_ty = g.moe_up_ty;
            let d_ty = g.moe_down_ty;
            let gb_base = g.moe_gate_bias_gpu.as_ref().map(|b| b.ptr);
            let ub_base = g.moe_up_bias_gpu.as_ref().map(|b| b.ptr);
            let db_base = g.moe_down_bias_gpu.as_ref().map(|b| b.ptr);

            let can_batch_gpu = !is_gpt_oss
                && gb_base.is_none()
                && ub_base.is_none()
                && db_base.is_none()
                && g_ty == u_ty
                && matches!(g_ty, GgmlType::Q2K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0)
                && matches!(d_ty, GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0);

            let max_chunk = self.scratch.max_batch.min(16);
            let mut flat: Vec<(VramExpertPtrs, usize, f32)> = Vec::with_capacity(top_k * b_cnt);
            if can_batch_gpu {
                for &(_, ptrs, ref routes) in &gpu_jobs {
                    for &(bi, weight) in routes {
                        flat.push((ptrs, bi, weight));
                    }
                }
            }

            if can_batch_gpu {
                if use_moe_graph && flat.len() <= 32 {
                    // Wave 7I: Indirect-Control Graphed GPU MoE (collapses 3 WDDM launches -> 1 cuGraphLaunch!)
                    for chunk in flat.chunks(max_chunk) {
                        let slot = self.moe_ctrl_slot;
                        self.moe_ctrl_slot ^= 1;
                        let max_jobs = chunk.len().next_power_of_two().clamp(1, max_chunk).max(4.min(max_chunk));
                        let exec = self.capture_moe_exec_graph(slot, g_ty, d_ty, b_cnt, max_jobs)?;
                        let mut ctrl = MoeIndirectCtrl {
                            gate: [0; 16],
                            up: [0; 16],
                            down: [0; 16],
                            weight: [0.0; 16],
                            tok_bi: [0; 16],
                            n_jobs: chunk.len() as i32,
                            batch_b: b_cnt as i32,
                        };
                        for (j, &(ptrs, bi, weight)) in chunk.iter().enumerate() {
                            ctrl.gate[j] = ptrs.gate;
                            ctrl.up[j] = ptrs.up;
                            ctrl.down[j] = ptrs.down;
                            ctrl.weight[j] = weight;
                            ctrl.tok_bi[j] = bi as i32;
                        }
                        unsafe {
                            std::ptr::write_volatile(self.scratch.h_moe_ctrl[slot].ptr as *mut MoeIndirectCtrl, ctrl);
                        }
                        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                        self.cuda.graph_launch(exec, stream)?;
                    }
                } else {
                    for chunk in flat.chunks(max_chunk) {
                        let n_j = chunk.len();
                        let mut gu_args = MoeGateUpArgs16 {
                            gate: [0; 16],
                            up: [0; 16],
                            tok_bi: [0; 16],
                            n_jobs: n_j as i32,
                            _pad: 0,
                        };
                        let mut dn_args = MoeDownArgs16 {
                            down: [0; 16],
                            weight: [0.0; 16],
                            tok_bi: [0; 16],
                            n_jobs: n_j as i32,
                            batch_b: b_cnt as i32,
                        };
                        for (j, &(ptrs, bi, weight)) in chunk.iter().enumerate() {
                            gu_args.gate[j] = ptrs.gate;
                            gu_args.up[j] = ptrs.up;
                            gu_args.tok_bi[j] = bi as i32;
                            dn_args.down[j] = ptrs.down;
                            dn_args.weight[j] = weight;
                            dn_args.tok_bi[j] = bi as i32;
                        }
                        self.kernels.moe_batch_gate_up(
                            &self.cuda, g_ty, gu_args, self.scratch.x_q8.ptr,
                            self.scratch.gate.ptr, self.scratch.up.ptr,
                            effn as i32, dim as i32, stream,
                        )?;
                        self.kernels.swiglu_and_q8_1(
                            &self.cuda, self.scratch.gate.ptr, self.scratch.up.ptr,
                            self.scratch.mid_q8.ptr, effn as i32, n_j as i32, stream,
                        )?;
                        self.kernels.moe_batch_down_add(
                            &self.cuda, d_ty, dn_args, self.scratch.mid_q8.ptr,
                            self.scratch.x.ptr, dim as i32, effn as i32, stream,
                        )?;
                    }
                }
                if !cpu_ram_hits.is_empty() || !pf_hits.is_empty() || !nvme_misses.is_empty() {
                    let _ = self.cuda.stream_kick(stream);
                }
            } else {
                gpu_used_moe_acc = true;
                self.kernels.vec_zero(&self.cuda, self.scratch.moe_acc.ptr, (b_cnt * dim) as i32, stream)?;
                for (eid, ptrs, routes) in &gpu_jobs {
                    let gb_ptr = gb_base.map_or(0, |p| p + (*eid * effn * 4) as u64);
                    let ub_ptr = ub_base.map_or(0, |p| p + (*eid * effn * 4) as u64);
                    let db_ptr = db_base.map_or(0, |p| p + (*eid * dim * 4) as u64);

                    for &(bi, weight) in routes {
                        let x_ptr = self.scratch.xb.ptr + (bi * dim * 4) as u64;
                        let xq_ptr = self.scratch.x_q8.ptr + (bi * ((dim + 31) / 32) * 40) as u64;
                        let acc_ptr = self.scratch.moe_acc.ptr + (bi * dim * 4) as u64;
                        self.kernels.gemv(&self.cuda, g_ty, ptrs.gate, x_ptr, xq_ptr, self.scratch.gate.ptr, gb_ptr, effn as i32, dim as i32, 1, false, stream)?;
                        self.kernels.gemv(&self.cuda, u_ty, ptrs.up, x_ptr, xq_ptr, self.scratch.up.ptr, ub_ptr, effn as i32, dim as i32, 1, false, stream)?;
                        if is_gpt_oss {
                            self.kernels.swiglu_oai(&self.cuda, self.scratch.gate.ptr, self.scratch.up.ptr, effn as i32, 1.702, 7.0, stream)?;
                            if d_ty.uses_q8_1_gpu() {
                                self.kernels.quantize_q8_1(&self.cuda, self.scratch.gate.ptr, self.scratch.mid_q8.ptr, effn as i32, 1, stream)?;
                            }
                        } else if d_ty.uses_q8_1_gpu() {
                            self.kernels.swiglu_and_q8_1(&self.cuda, self.scratch.gate.ptr, self.scratch.up.ptr, self.scratch.mid_q8.ptr, effn as i32, 1, stream)?;
                        } else {
                            self.kernels.swiglu(&self.cuda, self.scratch.gate.ptr, self.scratch.up.ptr, effn as i32, stream)?;
                        }
                        self.kernels.gemv(&self.cuda, d_ty, ptrs.down, self.scratch.gate.ptr, self.scratch.mid_q8.ptr, self.scratch.moe_tmp.ptr, db_ptr, dim as i32, effn as i32, 1, false, stream)?;
                        self.kernels.vec_axpy(&self.cuda, acc_ptr, self.scratch.moe_tmp.ptr, weight, dim as i32, stream)?;
                    }
                }
            }
            // Note: do NOT sync yet — GPU runs concurrently while CPU executes Tier 1/2 experts below!
        }

        // 5 + 6. TRUE 3-WAY CONCURRENT PIPELINING + CROSS-LAYER SHADOW-ROUTER NVMe PREFETCH!
        //   (a) GPU VRAM hot experts are ALREADY running async on `compute_stream`
        //   (b) Case 1 (zero unpredicted NVMe misses): run `cpu_ram_hits` while Layer l-1's shadow prefetch
        //       finishes in background -> commit -> launch Layer l+1 shadow prefetch -> run `pf_hits`!
        //   (c) Case 2 (unpredicted NVMe misses): finish prior prefetch -> merge `pf_hits` into `cpu_ram_hits`
        //       -> submit `nvme_misses` non-blocking -> run `cpu_ram_hits` in parallel -> finish `nvme_misses`
        //       -> launch Layer l+1 shadow prefetch -> run `nvme_arrived` in parallel!
        let has_ram_hits = !cpu_ram_hits.is_empty();
        let has_pf_hits = !pf_hits.is_empty();
        let has_nvme_misses = !nvme_misses.is_empty();
        let has_any_cpu = has_ram_hits || has_pf_hits || has_nvme_misses;
        let can_shadow_pf = is_decode
            && b_cnt == 1
            && self.moe_shadow_prefetch_en
            && self.prefetch_max_k > 0
            && l + 1 < self.cfg.n_layers;

        // Wave 7I: Live-Calibrated Periodic RTX 3050 P0 Micro-Heartbeat!
        // Calibrated strictly below CPU+NVMe wall time so GPU stays locked in P0 Boost (6001 MHz VRAM)
        // with ZERO stalling tail before Layer l+1!
        let exp_mb = layer_exp_bytes as f64 / 1e6;
        let est_wait_ms = (nvme_misses.len() as f64) * (exp_mb / 1.8)
            + ((cpu_ram_hits.len() + pf_hits.len()) as f64) * (exp_mb / crate::profiler::HW_RAM_BW_GBS);
        let mut last_gpu_poke = Instant::now();
        if has_any_cpu && est_wait_ms >= 1.5 {
            let pulse_ms = (est_wait_ms * 0.50).clamp(0.65, 2.2);
            let iters = ((pulse_ms * self.p0_iters_per_ms) as i32).clamp(15_000, 220_000);
            let p0_blocks = (self.cuda.sm_count as u32).clamp(4, 20);
            let _ = self.kernels.p0_keepalive(&self.cuda, self.scratch.moe_tmp.ptr, iters, p0_blocks, stream);
            let _ = self.cuda.stream_kick(stream);
            last_gpu_poke = Instant::now();
        }

        // Quantize input activation h_x once for CPU VNNI (overlaps GPU + in-flight NVMe!)
        let mut t_cpu_total_s = 0.0f64;
        if has_any_cpu {
            let t_q = Instant::now();
            let h_x = self.scratch.h_x.as_f32_slice();
            for bi in 0..b_cnt {
                quantize_f32_to_cpu_q8(&h_x[bi * dim..(bi + 1) * dim], &mut self.cpu_q8_x[bi]);
            }
            t_cpu_total_s += dur_s(t_q.elapsed());
        }

        let cpu_all_jobs: Vec<(usize, usize, Vec<(usize, f32)>)>;
        if !has_nvme_misses {
            // === CASE 1: ZERO UNPREDICTED COLD MISSES! ===
            if self.pending_prefetch.is_none() {
                // NVMe reader is ALREADY idle -> launch Layer l+1 shadow prefetch BEFORE running `cpu_ram_hits`!
                if can_shadow_pf {
                    self.launch_shadow_prefetch_next(l, &protected_ram_slots, stats)?;
                }
                if has_ram_hits {
                    let t_c = Instant::now();
                    self.run_cpu_moe_subset(l, b_cnt, is_gpt_oss, &cpu_ram_hits, true);
                    t_cpu_total_s += dur_s(t_c.elapsed());
                }
                cpu_all_jobs = cpu_ram_hits;
            } else {
                // Execute Tier 1 RAM hits right now while GPU AND in-flight Layer l shadow prefetch complete!
                if has_ram_hits {
                    let t_c = Instant::now();
                    self.run_cpu_moe_subset(l, b_cnt, is_gpt_oss, &cpu_ram_hits, true);
                    t_cpu_total_s += dur_s(t_c.elapsed());
                    if has_pf_hits {
                        self.poke_p0_if_needed(&mut last_gpu_poke)?;
                    }
                }
                // Complete & commit ONLY confirmed shadow-prefetch hits (mispredictions return to scratch with 0 evictions!)
                let hit_keys: Vec<ExpertKey> = pf_hits
                    .iter()
                    .map(|&(eid, _, _)| ExpertKey { layer: l as u16, expert: eid as u16 })
                    .collect();
                self.finish_pending_prefetch(&hit_keys, if is_decode { Some(stats) } else { None }, is_decode)?;
                // NVMe reader is now idle -> IMMEDIATELY launch Layer l+1 shadow prefetch BEFORE running `pf_hits`!
                if can_shadow_pf {
                    self.launch_shadow_prefetch_next(l, &protected_ram_slots, stats)?;
                }
                // Execute arrived shadow-prefetch hits on CPU IN PARALLEL with Layer l+1 NVMe DMA!
                if has_pf_hits {
                    let t_c2 = Instant::now();
                    self.run_cpu_moe_subset(l, b_cnt, is_gpt_oss, &pf_hits, !has_ram_hits);
                    t_cpu_total_s += dur_s(t_c2.elapsed());
                }
                let mut all = cpu_ram_hits;
                all.extend(pf_hits);
                cpu_all_jobs = all;
            }
        } else {
            // === CASE 2: 1+ UNPREDICTED COLD MISSES (Adaptive Wave-by-Wave NVMe<->CPU Double-Buffering!) ===
            if self.pending_prefetch.is_some() {
                let hit_keys: Vec<ExpertKey> = pf_hits
                    .iter()
                    .map(|&(eid, _, _)| ExpertKey { layer: l as u16, expert: eid as u16 })
                    .collect();
                self.finish_pending_prefetch(&hit_keys, if is_decode { Some(stats) } else { None }, is_decode)?;
            }
            if has_pf_hits {
                cpu_ram_hits.extend(pf_hits);
            }

            let n_miss = nvme_misses.len();
            let mut allocated_slots = Vec::with_capacity(n_miss);
            let mut raw_reqs: Vec<DirectReadRaw> = Vec::with_capacity(n_miss * 3);
            let mut t_io_wait_s = 0.0f64;

            let t_sub = Instant::now();
            {
                let vcache_hits = &self.vram_exp_cache.as_ref().unwrap().hit_counts;
                let rcache = self.ram_exp_cache.as_mut().unwrap();
                for (eid, _) in &nvme_misses {
                    let key = ExpertKey { layer: l as u16, expert: *eid as u16 };
                    let slot = rcache.alloc_slot_lfu(key, &protected_ram_slots, vcache_hits, n_exp);
                    protected_ram_slots.push(slot);
                    allocated_slots.push(slot);
                }
            }
            {
                let LayerStorage::Gpu(g) = &self.layers[l] else { unreachable!() };
                let rcache = self.ram_exp_cache.as_ref().unwrap();
                for ((eid, _), &slot) in nvme_misses.iter().zip(allocated_slots.iter()) {
                    let loc = g.moe_expert_locs[*eid];
                    let (gp, gc, up, uc, dp, dc) = rcache.slot_direct_raw_ptrs(slot);
                    raw_reqs.push(DirectReadRaw { file_offset: loc.gate_off, raw_dst: gp, raw_cap: gc, exact_len: loc.gate_bytes });
                    raw_reqs.push(DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes });
                    raw_reqs.push(DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes });
                }
            }

            let wave_exps = if n_miss <= 3 { n_miss } else if n_miss <= 6 { 2 } else { 3 };
            let w0_exps = if !cpu_ram_hits.is_empty() && n_miss > wave_exps {
                ((cpu_ram_hits.len() + 1) / 3).clamp(wave_exps, 4).min(n_miss)
            } else {
                wave_exps.min(n_miss)
            };
            let mut slot_skips: Vec<[u16; 3]> = vec![[0; 3]; n_miss];
            let (first_n, first_skips) = self.nvme_reader.as_mut().unwrap().submit_direct_wave(&raw_reqs[..w0_exps * 3])?;
            for k in 0..first_n {
                slot_skips[k / 3][k % 3] = first_skips[k];
            }
            t_io_wait_s += dur_s(t_sub.elapsed());

            // Run ALL RAM + shadow-prefetched experts on CPU IN PARALLEL with Wave 0 NVMe DMA + GPU!
            let mut delta_initialized = !cpu_ram_hits.is_empty();
            if delta_initialized {
                let t_c = Instant::now();
                self.run_cpu_moe_subset(l, b_cnt, is_gpt_oss, &cpu_ram_hits, true);
                t_cpu_total_s += dur_s(t_c.elapsed());
                self.poke_p0_if_needed(&mut last_gpu_poke)?;
            }

            let mut io_bytes_total = 0u64;
            let mut nvme_arrived_all: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_miss);
            let mut miss_iter = nvme_misses.into_iter().zip(allocated_slots.iter().copied());
            let mut cur_e0 = 0usize;
            let mut cur_e1 = w0_exps;

            loop {
                let t_fin = Instant::now();
                io_bytes_total += self.nvme_reader.as_mut().unwrap().finish_direct_wave()?;
                t_io_wait_s += dur_s(t_fin.elapsed());

                {
                    let rcache = self.ram_exp_cache.as_mut().unwrap();
                    for idx_e in cur_e0..cur_e1 {
                        rcache.set_head_skips(allocated_slots[idx_e], slot_skips[idx_e]);
                    }
                }

                let mut wave_jobs: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::with_capacity(cur_e1 - cur_e0);
                for _ in cur_e0..cur_e1 {
                    if let Some(((eid, routes), slot)) = miss_iter.next() {
                        wave_jobs.push((eid, slot, routes));
                    }
                }

                // BEFORE running CPU on this wave, IMMEDIATELY submit next NVMe wave (or Layer l+1 shadow prefetch)!
                let has_next_wave = cur_e1 < n_miss;
                // Only poke P0 if another NVMe wave remains OR current CPU wave >= 3 experts (~0.8+ ms),
                // so P0 keepalive NEVER overshoots a tiny final CPU wave and stalls Layer l+1!
                if has_next_wave || wave_jobs.len() >= 3 {
                    self.poke_p0_if_needed(&mut last_gpu_poke)?;
                }
                let next_e0 = cur_e1;
                let next_e1 = (cur_e1 + wave_exps).min(n_miss);
                if has_next_wave {
                    let t_ns = Instant::now();
                    let (n_sub, skips) = self
                        .nvme_reader
                        .as_mut()
                        .unwrap()
                        .submit_direct_wave(&raw_reqs[next_e0 * 3..next_e1 * 3])?;
                    for k in 0..n_sub {
                        let abs_k = next_e0 * 3 + k;
                        slot_skips[abs_k / 3][abs_k % 3] = skips[k];
                    }
                    t_io_wait_s += dur_s(t_ns.elapsed());
                } else if can_shadow_pf {
                    self.launch_shadow_prefetch_next(l, &protected_ram_slots, stats)?;
                }

                let t_c2 = Instant::now();
                self.run_cpu_moe_subset(l, b_cnt, is_gpt_oss, &wave_jobs, !delta_initialized);
                delta_initialized = true;
                t_cpu_total_s += dur_s(t_c2.elapsed());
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
                stats.t_cpu_experts_s += t_cpu_total_s;
                stats.pcie_bytes_xfer += (b_cnt * dim * 4) as u64;
            }
            if next_is_graphed_consumer {
                // Wave 7A: ZERO H2D copy + ZERO extra vec_add launch!
                // Next layer's trunk graph (or final head graph) reads `h_moe_delta` directly over zero-copy PCIe!
                self.set_mapped_delta_flag(true);
            } else {
                self.set_mapped_delta_flag(false);
                let d_bytes = b_cnt * dim * 4;
                self.cuda.h2d_async(self.scratch.moe_tmp.ptr, self.scratch.h_moe_delta.ptr, d_bytes, stream)?;
                self.kernels.vec_add(&self.cuda, self.scratch.x.ptr, self.scratch.moe_tmp.ptr, (b_cnt * dim) as i32, stream)?;
            }
        } else {
            self.set_mapped_delta_flag(false);
        }

        // Only add moe_acc if fallback non-batched GPU path was used (batched path already added into x!)
        if has_gpu_jobs && gpu_used_moe_acc {
            self.kernels.vec_add(&self.cuda, self.scratch.x.ptr, self.scratch.moe_acc.ptr, (b_cnt * dim) as i32, stream)?;
        }

        // 7. Dynamic Async Hot-Expert Promotion + 100% ASYNC PIPELINED VRAM<->RAM SWAP-DEMOTION!
        // Both D2H demotion and H2D promotion execute asynchronously on `copy_stream` with ZERO blocking sync!
        if !cpu_all_jobs.is_empty() {
            let t_prom = Instant::now();
            let max_promos = {
                let vcache = self.vram_exp_cache.as_ref().unwrap();
                if vcache.has_empty_slots() {
                    8
                } else if is_decode {
                    1
                } else {
                    4
                }
            };
            let mut promoted_this_layer = 0usize;
            for &(eid, slot, _) in &cpu_all_jobs {
                if promoted_this_layer >= max_promos {
                    break;
                }
                // Before queueing a new swap that could reuse `demote_pinned`, flush any prior in-flight demotion
                // (usually already finished on DMA engine during earlier layers -> ~1 us!).
                if self.pending_demote.is_some() && !self.vram_exp_cache.as_ref().unwrap().has_empty_slots() {
                    self.flush_pending_demote()?;
                }
                let key = ExpertKey { layer: l as u16, expert: eid as u16 };
                let loc = match &self.layers[l] {
                    LayerStorage::Gpu(g) => g.moe_expert_locs[eid],
                    _ => unreachable!(),
                };
                let (promoted, evicted) = {
                    let vcache = self.vram_exp_cache.as_mut().unwrap();
                    let rcache = self.ram_exp_cache.as_ref().unwrap();
                    let (gb, ub, db) = rcache.slot_slices_sized(slot, loc.gate_bytes, loc.up_bytes, loc.down_bytes);
                    vcache.maybe_promote_or_swap(&self.cuda, key, gb, ub, db)?
                };
                if promoted {
                    let rcache = self.ram_exp_cache.as_mut().unwrap();
                    if let Some(ev_key) = evicted {
                        // Reserve this RAM slot until async D2H completes on `copy_stream` (ZERO blocking sync!)
                        let ev_loc = match &self.layers[ev_key.layer as usize] {
                            LayerStorage::Gpu(g) => g.moe_expert_locs[ev_key.expert as usize],
                            _ => unreachable!(),
                        };
                        rcache.reserve_for_demote(slot, key);
                        self.pending_demote = Some((slot, ev_key, ev_loc));
                        if is_decode {
                            stats.pcie_bytes_xfer += ev_loc.total_bytes() as u64;
                        }
                    } else {
                        rcache.remove(key);
                    }
                    promoted_this_layer += 1;
                    if is_decode {
                        stats.vram_promotions += 1;
                        stats.pcie_bytes_xfer += loc.total_bytes() as u64;
                    }
                }
            }
            if is_decode && promoted_this_layer > 0 {
                stats.t_vram_promote_s += dur_s(t_prom.elapsed());
            }
        }

        Ok(())
    }

    /// Commits any in-flight async VRAM->RAM demotion from `demote_pinned` into its reserved RAM slot.
    fn flush_pending_demote(&mut self) -> Result<(), String> {
        let Some((ram_slot, ev_key, ev_loc)) = self.pending_demote.take() else {
            return Ok(());
        };
        let vcache = self.vram_exp_cache.as_mut().unwrap();
        let rcache = self.ram_exp_cache.as_mut().unwrap();
        vcache.sync_copy_stream(&self.cuda)?;
        let (dg, du, dd) = vcache.demote_slices(ev_loc.gate_bytes, ev_loc.up_bytes, ev_loc.down_bytes);
        rcache.commit_demoted_slot(ram_slot, ev_key, dg, du, dd);
        Ok(())
    }

    /// Completes any in-flight cross-layer shadow-router NVMe prefetch wave:
    /// - Confirmed hits (`hit_keys`) are committed into the live LFU-LRU RAM cache
    /// - Mispredictions are discarded back to `shadow_scratch` with ZERO warm RAM evictions!
    fn finish_pending_prefetch(
        &mut self,
        hit_keys: &[ExpertKey],
        stats: Option<&mut RunStats>,
        is_decode: bool,
    ) -> Result<(), String> {
        let Some((_, items)) = self.pending_prefetch.take() else {
            return Ok(());
        };
        let t_fin = Instant::now();
        let io_b = self.nvme_reader.as_mut().unwrap().finish_direct_wave()?;
        let dt = dur_s(t_fin.elapsed());
        let rcache = self.ram_exp_cache.as_mut().unwrap();
        for (key, slot, skips) in items {
            if hit_keys.contains(&key) {
                rcache.commit_prefetched_slot(slot, key, skips);
            } else {
                rcache.discard_prefetched_slot(slot);
            }
        }
        if is_decode {
            if let Some(s) = stats {
                s.t_nvme_io_s += dt;
                s.nvme_bytes_read += io_b;
            }
        }
        Ok(())
    }

    /// Submits a non-blocking zero-copy NVMe shadow-prefetch wave for up to `prefetch_max_k` predicted
    /// cold experts of Layer `l + 1`, using the GPU-graphed shadow-router logits in `h_shadow_router`.
    fn launch_shadow_prefetch_next(
        &mut self,
        l: usize,
        protected_ram_slots: &[usize],
        stats: &mut RunStats,
    ) -> Result<(), String> {
        debug_assert!(self.pending_prefetch.is_none());
        let next_l = l + 1;
        if next_l >= self.cfg.n_layers || self.prefetch_max_k == 0 {
            return Ok(());
        }
        let LayerStorage::Gpu(g_next) = &self.layers[next_l] else {
            return Ok(());
        };
        if !g_next.is_moe || g_next.moe_router.is_none() {
            return Ok(());
        }
        let rcap = self.ram_exp_cache.as_ref().unwrap().capacity_slots();
        if rcap <= protected_ram_slots.len() + 8 {
            return Ok(());
        }

        let n_exp = self.cfg.n_experts;
        let top_k = self.cfg.n_experts_used;
        let is_lfm2 = self.cfg.arch == ModelArch::Lfm2Moe || self.cfg.expert_gating_func == 2;
        let shadow_vals = &self.scratch.h_shadow_router.as_f32_slice()[..n_exp];
        let exp_bias = g_next.moe_exp_probs_b.as_deref();

        // Rank Layer l+1 experts using the shadow-router logits (already computed on GPU in ~5.3 us!)
        let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(n_exp);
        if is_lfm2 {
            for e in 0..n_exp {
                let p = 1.0 / (1.0 + (-shadow_vals[e]).exp());
                ranked.push((e, p + exp_bias.map_or(0.0, |eb| eb[e])));
            }
        } else {
            for e in 0..n_exp {
                ranked.push((e, shadow_vals[e]));
            }
        }
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        // High-confidence filter: only shadow-prefetch cold experts in the TOP HALF of shadow top-K
        // (~85-90% precision! Eliminates low-confidence Rank #5-#7 mispredictions that waste single-channel DDR4 DMA!)
        let conf_top = ((top_k + 1) / 2).max(1);
        let mut cold_eids: Vec<usize> = Vec::with_capacity(self.prefetch_max_k);
        {
            let vcache = self.vram_exp_cache.as_ref().unwrap();
            let rcache = self.ram_exp_cache.as_ref().unwrap();
            let demote_key = self.pending_demote.map(|(_, ek, _)| ek);
            for &(eid, _) in ranked.iter().take(conf_top) {
                let key = ExpertKey { layer: next_l as u16, expert: eid as u16 };
                if vcache.contains(key) || rcache.contains(key) || demote_key == Some(key) {
                    continue;
                }
                cold_eids.push(eid);
                if cold_eids.len() >= self.prefetch_max_k {
                    break;
                }
            }
        }
        if cold_eids.is_empty() {
            return Ok(());
        }

        let t_sub = Instant::now();
        let mut slots: Vec<usize> = Vec::with_capacity(cold_eids.len());
        {
            let vcache_hits = &self.vram_exp_cache.as_ref().unwrap().hit_counts;
            let rcache = self.ram_exp_cache.as_mut().unwrap();
            for _ in &cold_eids {
                let slot = rcache.alloc_prefetch_slot_lfu(protected_ram_slots, vcache_hits, n_exp);
                slots.push(slot);
            }
        }
        let mut raw_reqs: Vec<DirectReadRaw> = Vec::with_capacity(cold_eids.len() * 3);
        {
            let LayerStorage::Gpu(g_next) = &self.layers[next_l] else { unreachable!() };
            let rcache = self.ram_exp_cache.as_ref().unwrap();
            for (&eid, &slot) in cold_eids.iter().zip(slots.iter()) {
                let loc = g_next.moe_expert_locs[eid];
                let (gp, gc, up, uc, dp, dc) = rcache.slot_direct_raw_ptrs(slot);
                raw_reqs.push(DirectReadRaw { file_offset: loc.gate_off, raw_dst: gp, raw_cap: gc, exact_len: loc.gate_bytes });
                raw_reqs.push(DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes });
                raw_reqs.push(DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes });
            }
        }
        let (n_sub, skips) = self.nvme_reader.as_mut().unwrap().submit_direct_wave(&raw_reqs)?;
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

    /// Runs a subset of RAM-resident CPU MoE experts using 2 lock-free AVX-512 VNNI barriers,
    /// writing or accumulating weighted results directly into pinned `self.scratch.h_moe_delta`.
    fn run_cpu_moe_subset(
        &mut self,
        l: usize,
        b_cnt: usize,
        is_gpt_oss: bool,
        subset: &[(usize, usize, Vec<(usize, f32)>)],
        zero_delta: bool,
    ) {
        if subset.is_empty() {
            return;
        }
        let dim = self.cfg.dim;
        let effn = self.cfg.expert_ffn_dim;
        let LayerStorage::Gpu(g) = &self.layers[l] else { unreachable!() };
        let g_ty = g.moe_gate_ty;
        let u_ty = g.moe_up_ty;
        let d_ty = g.moe_down_ty;
        let g_row_bytes = g_ty.row_bytes(dim);
        let u_row_bytes = u_ty.row_bytes(dim);
        let d_row_bytes = d_ty.row_bytes(effn);
        let gb_cpu = g.moe_gate_bias_cpu.as_deref();
        let ub_cpu = g.moe_up_bias_cpu.as_deref();
        let db_cpu = g.moe_down_bias_cpu.as_deref();
        let rcache = self.ram_exp_cache.as_ref().unwrap();
        let h_x = self.scratch.h_x.as_f32_slice();
        let has_vnni = self.cpu_pool.has_vnni;

        struct CpuJobDesc<'a> {
            g_bytes: &'a [u8],
            u_bytes: &'a [u8],
            d_bytes: &'a [u8],
            g_bias: Option<&'a [f32]>,
            u_bias: Option<&'a [f32]>,
            d_bias: Option<&'a [f32]>,
            routes: &'a [(usize, f32)],
            mid_base: usize,
        }
        let mut total_mids = 0usize;
        let mut jobs: Vec<CpuJobDesc<'_>> = Vec::with_capacity(subset.len());
        for (eid, slot, routes) in subset {
            let loc = g.moe_expert_locs[*eid];
            let (g_b, u_b, d_b) = rcache.slot_slices_sized(*slot, loc.gate_bytes, loc.up_bytes, loc.down_bytes);
            jobs.push(CpuJobDesc {
                g_bytes: g_b,
                u_bytes: u_b,
                d_bytes: d_b,
                g_bias: gb_cpu.map(|b| &b[*eid * effn..(*eid + 1) * effn]),
                u_bias: ub_cpu.map(|b| &b[*eid * effn..(*eid + 1) * effn]),
                d_bias: db_cpu.map(|b| &b[*eid * dim..(*eid + 1) * dim]),
                routes: routes.as_slice(),
                mid_base: total_mids,
            });
            total_mids += routes.len();
        }
        if self.cpu_gate.len() < total_mids * effn {
            self.cpu_gate.resize(total_mids * effn, 0.0);
        }
        if self.cpu_q8_mid.len() < total_mids {
            self.cpu_q8_mid.resize_with(total_mids, Vec::new);
        }

        // BARRIER 1: Fused Gate + Up + SwiGLU across all experts in subset
        let total_gu_rows = jobs.len() * effn;
        let gate_ptr = self.cpu_gate.as_mut_ptr() as usize;
        let cpu_q8_x_ref = &self.cpu_q8_x;
        self.cpu_pool.parallel_for(|tid, nt| {
            let chunk = (total_gu_rows + nt - 1) / nt;
            let idx0 = tid * chunk;
            let idx1 = (idx0 + chunk).min(total_gu_rows);
            if idx0 >= idx1 {
                return;
            }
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
                    xs_f32[t] = &h_x[bi * dim..(bi + 1) * dim];
                    xs_q8[t] = cpu_q8_x_ref[bi].as_slice();
                }
                let xf = &xs_f32[..n_tok];
                let xq = &xs_q8[..n_tok];
                if n_tok == 1 && g_ty == u_ty {
                    for r in r_start..r_end {
                        let gw = &job.g_bytes[r * g_row_bytes..(r + 1) * g_row_bytes];
                        let uw = &job.u_bytes[r * u_row_bytes..(r + 1) * u_row_bytes];
                        let (g0, u0) = vec_dot_quant_2row_b1_dispatched(has_vnni, g_ty, gw, uw, xf[0], xq[0]);
                        let gv = g0 + job.g_bias.map_or(0.0, |b| b[r]);
                        let uv = u0 + job.u_bias.map_or(0.0, |b| b[r]);
                        let act = if is_gpt_oss {
                            let gc = gv.min(7.0);
                            let uc = uv.clamp(-7.0, 7.0);
                            (gc / (1.0 + (-1.702 * gc).exp())) * (uc + 1.0)
                        } else {
                            (gv / (1.0 + (-gv).exp())) * uv
                        };
                        unsafe {
                            *gate_base.add(job.mid_base * effn + r) = act;
                        }
                    }
                } else {
                    for r in r_start..r_end {
                        let gw = &job.g_bytes[r * g_row_bytes..(r + 1) * g_row_bytes];
                        let uw = &job.u_bytes[r * u_row_bytes..(r + 1) * u_row_bytes];
                        vec_dot_quant_multi_dispatched(has_vnni, g_ty, gw, xf, xq, &mut g_tmp[..n_tok]);
                        vec_dot_quant_multi_dispatched(has_vnni, u_ty, uw, xf, xq, &mut u_tmp[..n_tok]);
                        let gb = job.g_bias.map_or(0.0, |b| b[r]);
                        let ub = job.u_bias.map_or(0.0, |b| b[r]);
                        for t in 0..n_tok {
                            let gv = g_tmp[t] + gb;
                            let uv = u_tmp[t] + ub;
                            let act = if is_gpt_oss {
                                let gc = gv.min(7.0);
                                let uc = uv.clamp(-7.0, 7.0);
                                (gc / (1.0 + (-1.702 * gc).exp())) * (uc + 1.0)
                            } else {
                                (gv / (1.0 + (-gv).exp())) * uv
                            };
                            unsafe {
                                *gate_base.add((job.mid_base + t) * effn + r) = act;
                            }
                        }
                    }
                }
                cur = ji * effn + r_end;
            }
        });

        for m in 0..total_mids {
            quantize_f32_to_cpu_q8(&self.cpu_gate[m * effn..(m + 1) * effn], &mut self.cpu_q8_mid[m]);
        }

        // BARRIER 2: Fused Down + Weighted Accumulate into pinned `delta[0..B*dim]`
        let delta = self.scratch.h_moe_delta.as_f32_mut_slice();
        let delta_ptr = delta.as_mut_ptr() as usize;
        let cpu_gate_ref = &self.cpu_gate;
        let cpu_q8_mid_ref = &self.cpu_q8_mid;
        self.cpu_pool.parallel_for(|tid, nt| {
            let chunk = (dim + nt - 1) / nt;
            let r0 = tid * chunk;
            let r1 = (r0 + chunk).min(dim);
            if r0 >= r1 {
                return;
            }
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
                    mf[t] = &cpu_gate_ref[m * effn..(m + 1) * effn];
                    mq[t] = cpu_q8_mid_ref[m].as_slice();
                }
                let mf_s = &mf[..n_tok];
                let mq_s = &mq[..n_tok];
                if n_tok == 1 {
                    let (bi, w) = job.routes[0];
                    let mut r = r0;
                    while r + 2 <= r1 {
                        let dw0 = &job.d_bytes[r * d_row_bytes..(r + 1) * d_row_bytes];
                        let dw1 = &job.d_bytes[(r + 1) * d_row_bytes..(r + 2) * d_row_bytes];
                        let (v0, v1) = vec_dot_quant_2row_b1_dispatched(has_vnni, d_ty, dw0, dw1, mf_s[0], mq_s[0]);
                        let db0 = job.d_bias.map_or(0.0, |b| b[r]);
                        let db1 = job.d_bias.map_or(0.0, |b| b[r + 1]);
                        unsafe {
                            *delta_base.add(bi * dim + r) += w * (v0 + db0);
                            *delta_base.add(bi * dim + r + 1) += w * (v1 + db1);
                        }
                        r += 2;
                    }
                    if r < r1 {
                        let dw = &job.d_bytes[r * d_row_bytes..(r + 1) * d_row_bytes];
                        vec_dot_quant_multi_dispatched(has_vnni, d_ty, dw, mf_s, mq_s, &mut d_tmp[..1]);
                        let db = job.d_bias.map_or(0.0, |b| b[r]);
                        unsafe {
                            *delta_base.add(bi * dim + r) += w * (d_tmp[0] + db);
                        }
                    }
                } else {
                    for r in r0..r1 {
                        let dw = &job.d_bytes[r * d_row_bytes..(r + 1) * d_row_bytes];
                        vec_dot_quant_multi_dispatched(has_vnni, d_ty, dw, mf_s, mq_s, &mut d_tmp[..n_tok]);
                        let db = job.d_bias.map_or(0.0, |b| b[r]);
                        for (t, &(bi, w)) in job.routes.iter().enumerate() {
                            unsafe {
                                let dst = delta_base.add(bi * dim + r);
                                *dst += w * (d_tmp[t] + db);
                            }
                        }
                    }
                }
            }
        });
    }

    /// High-throughput Tier-1 RAM + Tier-2 Zero-Copy Ping-Pong NVMe execution for 10B-24B+ dense models!
    /// - ZERO GPU/PCIe roundtrips across the entire CPU/NVMe layer suffix (CPU-native FP16 KV + F16C GQA!)
    /// - ZERO per-layer heap allocations or bounce copies (pre-allocated scratch + 4K-aligned Direct-I/O arenas!)
    /// - 100% overlapped double-buffered Ping-Pong NVMe prefetch of Layer `l+1` while 6 cores run Layer `l`!
    /// - Fused 5-barrier AVX-512 VNNI: [Q+K+V], [Parallel QK-Norm+RoPE+F16C GQA], [Attn_O+Res], [Gate+Up+SwiGLU], [Down+Res]!
    fn execute_cpu_dense_range(
        &mut self,
        start_l: usize,
        end_l: usize,
        b_cnt: usize,
        start_pos: usize,
        is_decode: bool,
        pre_submitted_first: bool,
        stats: &mut RunStats,
    ) -> Result<(), String> {
        debug_assert!(b_cnt <= 16, "CPU dense VNNI batch must be <= 16");
        let dim = self.cfg.dim;
        let n_heads = self.cfg.n_heads;
        let hd = self.cfg.head_dim;
        let q_dim = n_heads * hd;
        let ffn_dim = self.cfg.ffn_dim;
        let eps = self.cfg.rms_eps;
        let scale = 1.0 / (hd as f32).sqrt();
        let has_vnni = self.cpu_pool.has_vnni;

        let mut in_flight_slot: Option<(usize, usize)> = if pre_submitted_first {
            Some((start_l, 0))
        } else {
            None
        };

        for l in start_l..end_l {
            let is_nvme_cur = matches!(
                &self.layers[l],
                LayerStorage::CpuTiered(m) if m.ram_arena.is_none()
            );
            let next_is_nvme = l + 1 < end_l
                && matches!(
                    &self.layers[l + 1],
                    LayerStorage::CpuTiered(m) if m.ram_arena.is_none()
                );

            let cur_arena_slot: Option<usize>;
            if !is_nvme_cur {
                cur_arena_slot = None;
                // Last RAM layer before NVMe suffix: wake persistent NVMe worker thread to submit+complete Layer l+1!
                if in_flight_slot.is_none() && next_is_nvme {
                    self.dense_io_worker.as_mut().unwrap().submit_layer(
                        &self.layers,
                        self.dense_nvme_arenas.as_mut().unwrap(),
                        l + 1,
                        0,
                    );
                    in_flight_slot = Some((l + 1, 0));
                }
            } else {
                let slot = if let Some((fl, s)) = in_flight_slot.take() {
                    debug_assert_eq!(fl, l);
                    // On the FINAL NVMe layer, wake RTX 3050 from P8 -> P0 (6001 MHz VRAM) 100% hidden
                    // inside the ~160 ms NVMe wait so GPU LM Head + next prefix run at full 187 GB/s!
                    let has_gpu_side_pre = start_l > 0
                        || matches!(&self.layers[start_l], LayerStorage::CpuTiered(m) if m.boundary_gpu.is_some());
                    if is_decode && has_gpu_side_pre && l + 1 == end_l {
                        let _ = self.kernels.p0_keepalive(&self.cuda, self.scratch.moe_tmp.ptr, 4_000_000, 20, self.cuda.compute_stream);
                        let _ = self.cuda.stream_kick(self.cuda.compute_stream);
                    }
                    let t_io = Instant::now();
                    let io_b = self
                        .dense_io_worker
                        .as_mut()
                        .unwrap()
                        .wait_layer(self.dense_nvme_arenas.as_mut().unwrap())?;
                    if is_decode {
                        stats.t_nvme_io_s += dur_s(t_io.elapsed());
                        stats.nvme_bytes_read += io_b;
                    }
                    s
                } else {
                    // Safety fallback if no prior prefetch was active
                    let t_io = Instant::now();
                    self.dense_io_worker.as_mut().unwrap().submit_layer(
                        &self.layers,
                        self.dense_nvme_arenas.as_mut().unwrap(),
                        l,
                        0,
                    );
                    let io_b = self
                        .dense_io_worker
                        .as_mut()
                        .unwrap()
                        .wait_layer(self.dense_nvme_arenas.as_mut().unwrap())?;
                    if is_decode {
                        stats.t_nvme_io_s += dur_s(t_io.elapsed());
                        stats.nvme_bytes_read += io_b;
                    }
                    0
                };
                // Immediately dispatch Layer l+1 to persistent NVMe worker into opposite ping-pong arena!
                // ZERO thread::spawn overhead AND hides Windows NtReadFile IRP setup behind CPU compute!
                if next_is_nvme {
                    let next_slot = slot ^ 1;
                    self.dense_io_worker.as_mut().unwrap().submit_layer(
                        &self.layers,
                        self.dense_nvme_arenas.as_mut().unwrap(),
                        l + 1,
                        next_slot,
                    );
                    in_flight_slot = Some((l + 1, next_slot));
                }
                cur_arena_slot = Some(slot);
            }

            let t_cpu = Instant::now();
            // Keep RTX 3050 solidly locked in P0 (6001 MHz VRAM) during RAM-only dense suffix!
            // (For NVMe-streamed layers, P0 wake is triggered right before BARRIER 5 FFN Down on the FINAL layer!)
            let has_gpu_side = start_l > 0
                || matches!(&self.layers[start_l], LayerStorage::CpuTiered(m) if m.boundary_gpu.is_some());
            if is_decode && has_gpu_side && !is_nvme_cur {
                let rel = l - start_l;
                if rel % 2 == 0 {
                    let _ = self.kernels.p0_keepalive(&self.cuda, self.scratch.moe_tmp.ptr, 1_600_000, 20, self.cuda.compute_stream);
                } else if l + 1 == end_l {
                    let _ = self.kernels.p0_keepalive(&self.cuda, self.scratch.moe_tmp.ptr, 400_000, 20, self.cuda.compute_stream);
                }
            }

            let kv_heads = self.cfg.kv_heads_per_layer[l].max(1);
            let kv_dim = kv_heads * hd;
            let kv_group = n_heads / kv_heads;

            let LayerStorage::CpuTiered(meta) = &self.layers[l] else {
                unreachable!()
            };
            let skip_attn = meta.boundary_gpu.is_some();
            let skip_ffn_gu = meta.boundary_has_ffn_gu;
            let exact_lens = meta.cpu_exact_lens();
            let arena: &DenseNvmeArena = match cur_arena_slot {
                Some(s) => &self.dense_nvme_arenas.as_ref().unwrap()[s],
                None => meta.ram_arena.as_ref().unwrap(),
            };
            let q_w = arena.mat_slice(0, exact_lens[0]);
            let k_w = arena.mat_slice(1, exact_lens[1]);
            let v_w = arena.mat_slice(2, exact_lens[2]);
            let o_w = arena.mat_slice(3, exact_lens[3]);
            let g_w = arena.mat_slice(4, exact_lens[4]);
            let u_w = arena.mat_slice(5, exact_lens[5]);
            let d_w = arena.mat_slice(6, exact_lens[6]);

            if is_decode {
                let layer_bytes: usize = exact_lens.iter().sum();
                let cpu_kv_read = if skip_attn { 0 } else { (start_pos + b_cnt) * kv_dim * 2 * 2 };
                stats.ram_bytes_read += (layer_bytes + cpu_kv_read) as u64;
            }

            if !skip_attn {
            // Pre-Attn RMSNorm + Q8_0 Quantize
            for bi in 0..b_cnt {
                let xs = &self.cpu_x_host[bi * dim..(bi + 1) * dim];
                let ss: f32 = xs.iter().map(|&v| v * v).sum();
                let sc = 1.0 / (ss / dim as f32 + eps).sqrt();
                let xb_row = &mut self.cpu_xb[bi * dim..(bi + 1) * dim];
                for i in 0..dim {
                    xb_row[i] = xs[i] * sc * meta.attn_norm[i];
                }
                quantize_f32_to_cpu_q8(xb_row, &mut self.cpu_q8_x[bi]);
            }

            // BARRIER 1: Fused Q + K + V MatMul in a single thread-pool dispatch!
            {
                let q_ty = meta.attn_q.ggml_type;
                let k_ty = meta.attn_k.ggml_type;
                let v_ty = meta.attn_v.ggml_type;
                let q_rb = q_ty.row_bytes(dim);
                let k_rb = k_ty.row_bytes(dim);
                let v_rb = v_ty.row_bytes(dim);
                let q_bias = meta.attn_q_bias.as_deref();
                let k_bias = meta.attn_k_bias.as_deref();
                let v_bias = meta.attn_v_bias.as_deref();
                let total_rows = q_dim + kv_dim + kv_dim;
                let q_ptr = self.cpu_q.as_mut_ptr() as usize;
                let k_ptr = self.cpu_k.as_mut_ptr() as usize;
                let v_ptr = self.cpu_v.as_mut_ptr() as usize;
                let xb_ref = &self.cpu_xb;
                let q8_ref = &self.cpu_q8_x;

                self.cpu_pool.parallel_for(|tid, nt| {
                    let chunk = (total_rows + nt - 1) / nt;
                    let r0 = tid * chunk;
                    let r1 = (r0 + chunk).min(total_rows);
                    if r0 >= r1 {
                        return;
                    }
                    let mut xf: [&[f32]; 16] = [&[]; 16];
                    let mut xq: [&[CpuQ8Block]; 16] = [&[]; 16];
                    for bi in 0..b_cnt {
                        xf[bi] = &xb_ref[bi * dim..(bi + 1) * dim];
                        xq[bi] = q8_ref[bi].as_slice();
                    }
                    let xfs = &xf[..b_cnt];
                    let xqs = &xq[..b_cnt];
                    let mut tmp = [0.0f32; 16];
                    let qb = q_ptr as *mut f32;
                    let kb = k_ptr as *mut f32;
                    let vb = v_ptr as *mut f32;

                    if b_cnt == 1 {
                        // Wave 7A: 2-row paired B=1 VNNI over Q, K, and V!
                        let mut gr = r0;
                        while gr < r1 {
                            if gr + 1 < r1 && gr + 1 < q_dim {
                                let r = gr;
                                let (v0, v1) = vec_dot_quant_2row_b1_dispatched(
                                    has_vnni, q_ty,
                                    &q_w[r * q_rb..(r + 1) * q_rb],
                                    &q_w[(r + 1) * q_rb..(r + 2) * q_rb],
                                    xfs[0], xqs[0],
                                );
                                unsafe {
                                    *qb.add(r) = v0 + q_bias.map_or(0.0, |b| b[r]);
                                    *qb.add(r + 1) = v1 + q_bias.map_or(0.0, |b| b[r + 1]);
                                }
                                gr += 2;
                            } else if gr < q_dim {
                                let r = gr;
                                vec_dot_quant_multi_dispatched(has_vnni, q_ty, &q_w[r * q_rb..(r + 1) * q_rb], xfs, xqs, &mut tmp[..1]);
                                unsafe { *qb.add(r) = tmp[0] + q_bias.map_or(0.0, |b| b[r]); }
                                gr += 1;
                            } else if gr + 1 < r1 && gr + 1 < q_dim + kv_dim {
                                let r = gr - q_dim;
                                let (v0, v1) = vec_dot_quant_2row_b1_dispatched(
                                    has_vnni, k_ty,
                                    &k_w[r * k_rb..(r + 1) * k_rb],
                                    &k_w[(r + 1) * k_rb..(r + 2) * k_rb],
                                    xfs[0], xqs[0],
                                );
                                unsafe {
                                    *kb.add(r) = v0 + k_bias.map_or(0.0, |b| b[r]);
                                    *kb.add(r + 1) = v1 + k_bias.map_or(0.0, |b| b[r + 1]);
                                }
                                gr += 2;
                            } else if gr < q_dim + kv_dim {
                                let r = gr - q_dim;
                                vec_dot_quant_multi_dispatched(has_vnni, k_ty, &k_w[r * k_rb..(r + 1) * k_rb], xfs, xqs, &mut tmp[..1]);
                                unsafe { *kb.add(r) = tmp[0] + k_bias.map_or(0.0, |b| b[r]); }
                                gr += 1;
                            } else if gr + 1 < r1 {
                                let r = gr - q_dim - kv_dim;
                                let (v0, v1) = vec_dot_quant_2row_b1_dispatched(
                                    has_vnni, v_ty,
                                    &v_w[r * v_rb..(r + 1) * v_rb],
                                    &v_w[(r + 1) * v_rb..(r + 2) * v_rb],
                                    xfs[0], xqs[0],
                                );
                                unsafe {
                                    *vb.add(r) = v0 + v_bias.map_or(0.0, |b| b[r]);
                                    *vb.add(r + 1) = v1 + v_bias.map_or(0.0, |b| b[r + 1]);
                                }
                                gr += 2;
                            } else {
                                let r = gr - q_dim - kv_dim;
                                vec_dot_quant_multi_dispatched(has_vnni, v_ty, &v_w[r * v_rb..(r + 1) * v_rb], xfs, xqs, &mut tmp[..1]);
                                unsafe { *vb.add(r) = tmp[0] + v_bias.map_or(0.0, |b| b[r]); }
                                gr += 1;
                            }
                        }
                    } else {
                        for gr in r0..r1 {
                            if gr < q_dim {
                                let r = gr;
                                vec_dot_quant_multi_dispatched(has_vnni, q_ty, &q_w[r * q_rb..(r + 1) * q_rb], xfs, xqs, &mut tmp[..b_cnt]);
                                let bv = q_bias.map_or(0.0, |b| b[r]);
                                for bi in 0..b_cnt {
                                    unsafe { *qb.add(bi * q_dim + r) = tmp[bi] + bv; }
                                }
                            } else if gr < q_dim + kv_dim {
                                let r = gr - q_dim;
                                vec_dot_quant_multi_dispatched(has_vnni, k_ty, &k_w[r * k_rb..(r + 1) * k_rb], xfs, xqs, &mut tmp[..b_cnt]);
                                let bv = k_bias.map_or(0.0, |b| b[r]);
                                for bi in 0..b_cnt {
                                    unsafe { *kb.add(bi * kv_dim + r) = tmp[bi] + bv; }
                                }
                            } else {
                                let r = gr - q_dim - kv_dim;
                                vec_dot_quant_multi_dispatched(has_vnni, v_ty, &v_w[r * v_rb..(r + 1) * v_rb], xfs, xqs, &mut tmp[..b_cnt]);
                                let bv = v_bias.map_or(0.0, |b| b[r]);
                                for bi in 0..b_cnt {
                                    unsafe { *vb.add(bi * kv_dim + r) = tmp[bi] + bv; }
                                }
                            }
                        }
                    }
                });
            }

            // K-Norm + RoPE(K) + CPU FP16 KV Cache Update (zero PCIe/WDDM roundtrips!)
            let k_cache = self.kv.k_cpu_layers[l].as_mut().unwrap();
            let v_cache = self.kv.v_cpu_layers[l].as_mut().unwrap();
            for bi in 0..b_cnt {
                let pos = start_pos + bi;
                if let Some(ref kn) = meta.attn_k_norm {
                    for h in 0..kv_heads {
                        let sl = &mut self.cpu_k[(bi * kv_heads + h) * hd..(bi * kv_heads + h + 1) * hd];
                        let ss: f32 = sl.iter().map(|&v| v * v).sum();
                        let sc = 1.0 / (ss / hd as f32 + eps).sqrt();
                        for i in 0..hd {
                            sl[i] = sl[i] * sc * kn[i];
                        }
                    }
                }
                for h in 0..kv_heads {
                    let sl = &mut self.cpu_k[(bi * kv_heads + h) * hd..(bi * kv_heads + h + 1) * hd];
                    cpu_apply_rope_head(sl, pos, &self.cfg);
                }
                let dst_off = pos * kv_dim;
                f32_slice_to_f16_fast(&self.cpu_k[bi * kv_dim..(bi + 1) * kv_dim], &mut k_cache[dst_off..dst_off + kv_dim]);
                f32_slice_to_f16_fast(&self.cpu_v[bi * kv_dim..(bi + 1) * kv_dim], &mut v_cache[dst_off..dst_off + kv_dim]);
            }

            // BARRIER 2: Parallel Q-Norm + RoPE(Q) + F16C AVX2 GQA Attention over all (bi, qh) heads!
            {
                let total_qh = b_cnt * n_heads;
                let q_ptr = self.cpu_q.as_mut_ptr() as usize;
                let a_ptr = self.cpu_attn_out.as_mut_ptr() as usize;
                let q_norm_ref = meta.attn_q_norm.as_deref();
                let kc_slice: &[u16] = k_cache.as_slice();
                let vc_slice: &[u16] = v_cache.as_slice();
                let cfg_ref = &self.cfg;

                self.cpu_pool.parallel_for(|tid, nt| {
                    let chunk = (total_qh + nt - 1) / nt;
                    let i0 = tid * chunk;
                    let i1 = (i0 + chunk).min(total_qh);
                    if i0 >= i1 {
                        return;
                    }
                    let mut stack_scores = [0.0f32; 2048];
                    let mut heap_scores: Vec<f32> = Vec::new();
                    for idx in i0..i1 {
                        let bi = idx / n_heads;
                        let qh = idx % n_heads;
                        let kh = qh / kv_group;
                        let cur_pos = start_pos + bi;
                        let head_off = (bi * n_heads + qh) * hd;
                        let q_sl = unsafe { std::slice::from_raw_parts_mut((q_ptr as *mut f32).add(head_off), hd) };
                        if let Some(qn) = q_norm_ref {
                            let ss: f32 = q_sl.iter().map(|&v| v * v).sum();
                            let sc = 1.0 / (ss / hd as f32 + eps).sqrt();
                            for i in 0..hd {
                                q_sl[i] = q_sl[i] * sc * qn[i];
                            }
                        }
                        cpu_apply_rope_head(q_sl, cur_pos, cfg_ref);
                        let out_sl = unsafe { std::slice::from_raw_parts_mut((a_ptr as *mut f32).add(head_off), hd) };
                        if cur_pos + 1 <= stack_scores.len() {
                            cpu_gqa_attention_head_slice(q_sl, kc_slice, vc_slice, kv_heads, kh, hd, 0, cur_pos, scale, out_sl, &mut stack_scores[..cur_pos + 1]);
                        } else {
                            cpu_gqa_attention_head(q_sl, kc_slice, vc_slice, kv_heads, kh, hd, 0, cur_pos, scale, out_sl, &mut heap_scores);
                        }
                    }
                });
            }

            // Quantize attn_out -> cpu_q8_mid, then BARRIER 3: Attn_O + Residual Add straight into cpu_x_host!
            for bi in 0..b_cnt {
                quantize_f32_to_cpu_q8(&self.cpu_attn_out[bi * q_dim..(bi + 1) * q_dim], &mut self.cpu_q8_mid[bi]);
            }
            {
                let o_ty = meta.attn_o.ggml_type;
                let o_rb = o_ty.row_bytes(q_dim);
                let o_bias = meta.attn_o_bias.as_deref();
                let x_ptr = self.cpu_x_host.as_mut_ptr() as usize;
                let a_ref = &self.cpu_attn_out;
                let q8_ref = &self.cpu_q8_mid;
                self.cpu_pool.parallel_for(|tid, nt| {
                    let chunk = (dim + nt - 1) / nt;
                    let r0 = tid * chunk;
                    let r1 = (r0 + chunk).min(dim);
                    if r0 >= r1 {
                        return;
                    }
                    let mut af: [&[f32]; 16] = [&[]; 16];
                    let mut aq: [&[CpuQ8Block]; 16] = [&[]; 16];
                    for bi in 0..b_cnt {
                        af[bi] = &a_ref[bi * q_dim..(bi + 1) * q_dim];
                        aq[bi] = q8_ref[bi].as_slice();
                    }
                    let afs = &af[..b_cnt];
                    let aqs = &aq[..b_cnt];
                    let mut tmp = [0.0f32; 16];
                    let xb_base = x_ptr as *mut f32;
                    if b_cnt == 1 {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (v0, v1) = vec_dot_quant_2row_b1_dispatched(
                                has_vnni, o_ty,
                                &o_w[r * o_rb..(r + 1) * o_rb],
                                &o_w[(r + 1) * o_rb..(r + 2) * o_rb],
                                afs[0], aqs[0],
                            );
                            unsafe {
                                *xb_base.add(r) += v0 + o_bias.map_or(0.0, |b| b[r]);
                                *xb_base.add(r + 1) += v1 + o_bias.map_or(0.0, |b| b[r + 1]);
                            }
                            r += 2;
                        }
                        if r < r1 {
                            vec_dot_quant_multi_dispatched(has_vnni, o_ty, &o_w[r * o_rb..(r + 1) * o_rb], afs, aqs, &mut tmp[..1]);
                            unsafe { *xb_base.add(r) += tmp[0] + o_bias.map_or(0.0, |b| b[r]); }
                        }
                    } else {
                        for r in r0..r1 {
                            vec_dot_quant_multi_dispatched(has_vnni, o_ty, &o_w[r * o_rb..(r + 1) * o_rb], afs, aqs, &mut tmp[..b_cnt]);
                            let bv = o_bias.map_or(0.0, |b| b[r]);
                            for bi in 0..b_cnt {
                                unsafe { *xb_base.add(bi * dim + r) += tmp[bi] + bv; }
                            }
                        }
                    }
                });
            }
            } // end !skip_attn

            if skip_ffn_gu {
                // Boundary split ran Attention + FFN Gate + Up + SwiGLU on GPU: copy SwiGLU activation from pinned host!
                let h_bg = self.h_boundary_gate.as_ref().unwrap().as_f32_slice();
                self.cpu_gate[..b_cnt * ffn_dim].copy_from_slice(&h_bg[..b_cnt * ffn_dim]);
            } else {
            // Pre-FFN RMSNorm + Q8_0 Quantize
            for bi in 0..b_cnt {
                let xs = &self.cpu_x_host[bi * dim..(bi + 1) * dim];
                let ss: f32 = xs.iter().map(|&v| v * v).sum();
                let sc = 1.0 / (ss / dim as f32 + eps).sqrt();
                let xb_row = &mut self.cpu_xb[bi * dim..(bi + 1) * dim];
                for i in 0..dim {
                    xb_row[i] = xs[i] * sc * meta.ffn_norm[i];
                }
                quantize_f32_to_cpu_q8(xb_row, &mut self.cpu_q8_x[bi]);
            }

            // BARRIER 4: Fused FFN Gate + Up + SwiGLU (zero intermediate cpu_up memory traffic!)
            {
                let g_ty = meta.ffn_gate.ggml_type;
                let u_ty = meta.ffn_up.ggml_type;
                let g_rb = g_ty.row_bytes(dim);
                let u_rb = u_ty.row_bytes(dim);
                let gate_ptr = self.cpu_gate.as_mut_ptr() as usize;
                let xb_ref = &self.cpu_xb;
                let q8_ref = &self.cpu_q8_x;
                self.cpu_pool.parallel_for(|tid, nt| {
                    let chunk = (ffn_dim + nt - 1) / nt;
                    let r0 = tid * chunk;
                    let r1 = (r0 + chunk).min(ffn_dim);
                    if r0 >= r1 {
                        return;
                    }
                    let mut xf: [&[f32]; 16] = [&[]; 16];
                    let mut xq: [&[CpuQ8Block]; 16] = [&[]; 16];
                    for bi in 0..b_cnt {
                        xf[bi] = &xb_ref[bi * dim..(bi + 1) * dim];
                        xq[bi] = q8_ref[bi].as_slice();
                    }
                    let xfs = &xf[..b_cnt];
                    let xqs = &xq[..b_cnt];
                    let mut g_tmp = [0.0f32; 16];
                    let mut u_tmp = [0.0f32; 16];
                    let gb = gate_ptr as *mut f32;
                    if b_cnt == 1 && g_ty == u_ty {
                        for r in r0..r1 {
                            let (gv, uv) = vec_dot_quant_2row_b1_dispatched(
                                has_vnni, g_ty,
                                &g_w[r * g_rb..(r + 1) * g_rb],
                                &u_w[r * u_rb..(r + 1) * u_rb],
                                xfs[0], xqs[0],
                            );
                            let act = (gv / (1.0 + (-gv).exp())) * uv;
                            unsafe { *gb.add(r) = act; }
                        }
                    } else {
                        for r in r0..r1 {
                            vec_dot_quant_multi_dispatched(has_vnni, g_ty, &g_w[r * g_rb..(r + 1) * g_rb], xfs, xqs, &mut g_tmp[..b_cnt]);
                            vec_dot_quant_multi_dispatched(has_vnni, u_ty, &u_w[r * u_rb..(r + 1) * u_rb], xfs, xqs, &mut u_tmp[..b_cnt]);
                            for bi in 0..b_cnt {
                                let gv = g_tmp[bi];
                                let act = (gv / (1.0 + (-gv).exp())) * u_tmp[bi];
                                unsafe { *gb.add(bi * ffn_dim + r) = act; }
                            }
                        }
                    }
                });
            }
            } // end !skip_ffn_gu

            // On the FINAL NVMe layer, top up the P0 boost timer (already awake from pre-join wake -> only ~1.5 ms @ P0!)
            // right before BARRIER 5 (FFN Down, ~10 ms), so LM Head + next token's GPU prefix run at full 187 GB/s!
            if is_decode && has_gpu_side && is_nvme_cur && l + 1 == end_l {
                let _ = self.kernels.p0_keepalive(&self.cuda, self.scratch.moe_tmp.ptr, 600_000, 20, self.cuda.compute_stream);
            }

            // Quantize SwiGLU activation -> cpu_q8_mid, then BARRIER 5: FFN Down + Residual Add!
            for bi in 0..b_cnt {
                quantize_f32_to_cpu_q8(&self.cpu_gate[bi * ffn_dim..(bi + 1) * ffn_dim], &mut self.cpu_q8_mid[bi]);
            }
            {
                let d_ty = meta.ffn_down.ggml_type;
                let d_rb = d_ty.row_bytes(ffn_dim);
                let x_ptr = self.cpu_x_host.as_mut_ptr() as usize;
                let g_ref = &self.cpu_gate;
                let q8_ref = &self.cpu_q8_mid;
                self.cpu_pool.parallel_for(|tid, nt| {
                    let chunk = (dim + nt - 1) / nt;
                    let r0 = tid * chunk;
                    let r1 = (r0 + chunk).min(dim);
                    if r0 >= r1 {
                        return;
                    }
                    let mut gf: [&[f32]; 16] = [&[]; 16];
                    let mut gq: [&[CpuQ8Block]; 16] = [&[]; 16];
                    for bi in 0..b_cnt {
                        gf[bi] = &g_ref[bi * ffn_dim..(bi + 1) * ffn_dim];
                        gq[bi] = q8_ref[bi].as_slice();
                    }
                    let gfs = &gf[..b_cnt];
                    let gqs = &gq[..b_cnt];
                    let mut tmp = [0.0f32; 16];
                    let xb_base = x_ptr as *mut f32;
                    if b_cnt == 1 {
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let (v0, v1) = vec_dot_quant_2row_b1_dispatched(
                                has_vnni, d_ty,
                                &d_w[r * d_rb..(r + 1) * d_rb],
                                &d_w[(r + 1) * d_rb..(r + 2) * d_rb],
                                gfs[0], gqs[0],
                            );
                            unsafe {
                                *xb_base.add(r) += v0;
                                *xb_base.add(r + 1) += v1;
                            }
                            r += 2;
                        }
                        if r < r1 {
                            vec_dot_quant_multi_dispatched(has_vnni, d_ty, &d_w[r * d_rb..(r + 1) * d_rb], gfs, gqs, &mut tmp[..1]);
                            unsafe { *xb_base.add(r) += tmp[0]; }
                        }
                    } else {
                        for r in r0..r1 {
                            vec_dot_quant_multi_dispatched(has_vnni, d_ty, &d_w[r * d_rb..(r + 1) * d_rb], gfs, gqs, &mut tmp[..b_cnt]);
                            for bi in 0..b_cnt {
                                unsafe { *xb_base.add(bi * dim + r) += tmp[bi]; }
                            }
                        }
                    }
                });
            }

            if is_decode {
                stats.t_cpu_experts_s += dur_s(t_cpu.elapsed());
            }
        }
        // Drain any trailing in-flight NVMe job cleanly
        if in_flight_slot.take().is_some() {
            let _ = self
                .dense_io_worker
                .as_mut()
                .unwrap()
                .wait_layer(self.dense_nvme_arenas.as_mut().unwrap());
        }
        Ok(())
    }

    pub fn update_peak_mem(&self, stats: &mut RunStats) {
        stats.peak_vram_bytes = self.cuda.peak_vram.load(std::sync::atomic::Ordering::Relaxed);
        let (_, peak_ram) = get_process_ram_bytes();
        stats.peak_ram_bytes = stats.peak_ram_bytes.max(peak_ram);
    }
}

impl Drop for LlmModel {
    fn drop(&mut self) {
        // Ensure all overlapped Windows NVMe DMA, persistent DenseIoWorker, and CUDA ops finish BEFORE freeing buffers!
        let _ = self.finish_pending_prefetch(&[], None, false);
        let _ = self.flush_pending_demote();
        let _ = self.dense_io_worker.take();
        let _ = self.cuda.sync_stream(self.cuda.compute_stream);
        if let Some(g) = self.decode_graph_greedy.take() {
            self.cuda.graph_exec_destroy(g);
        }
        if let Some(g) = self.decode_graph_logits.take() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.decode_graph_batch.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.moe_trunk_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.moe_exec_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.moe_head_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.dense_prefix_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.dense_head_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        self.scratch.h_x.free_with(&self.cuda);
        self.scratch.h_moe_delta.free_with(&self.cuda);
        self.scratch.h_moe_delta_flag.free_with(&self.cuda);
        self.scratch.h_sync_flag.free_with(&self.cuda);
        self.scratch.h_sync_target.free_with(&self.cuda);
        self.scratch.h_moe_ctrl[0].free_with(&self.cuda);
        self.scratch.h_moe_ctrl[1].free_with(&self.cuda);
        self.scratch.h_router.free_with(&self.cuda);
        self.scratch.h_shadow_router.free_with(&self.cuda);
        self.scratch.h_logits.free_with(&self.cuda);
        self.scratch.h_argmax.free_with(&self.cuda);
        self.scratch.h_pos.free_with(&self.cuda);
        if let Some(ref mut bg) = self.h_boundary_gate {
            bg.free_with(&self.cuda);
        }
    }
}

struct DenseIoJob {
    slot: usize,
    mat_idx: [usize; 7],
    cnt: usize,
    reqs: [DirectReadRaw; 7],
}
unsafe impl Send for DenseIoJob {}

struct DenseIoShared {
    pending: Option<DenseIoJob>,
    done: Option<(usize, [usize; 7], usize, Result<([u16; crate::tiered::MAX_QD], u64), String>)>,
    shutdown: bool,
}

/// Persistent background NVMe I/O worker thread for Tier-2 Dense Ping-Pong streaming.
/// Eliminates ~30 Windows `thread::spawn` + join syscalls per token on 20B+ dense models!
struct DenseIoWorker {
    shared: Arc<(Mutex<DenseIoShared>, Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl DenseIoWorker {
    fn spawn(mut reader: DirectNvmeReader) -> Self {
        let shared = Arc::new((
            Mutex::new(DenseIoShared {
                pending: None,
                done: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let sh = Arc::clone(&shared);
        let handle = std::thread::spawn(move || {
            let (mu, cv) = &*sh;
            loop {
                let job = {
                    let mut g = mu.lock().unwrap();
                    while g.pending.is_none() && !g.shutdown {
                        g = cv.wait(g).unwrap();
                    }
                    if g.shutdown && g.pending.is_none() {
                        return;
                    }
                    g.pending.take().unwrap()
                };
                let res = if job.cnt == 0 {
                    Ok(([0u16; crate::tiered::MAX_QD], 0u64))
                } else {
                    match reader.submit_direct_wave(&job.reqs[..job.cnt]) {
                        Ok((_, skips)) => match reader.finish_direct_wave() {
                            Ok(io_b) => Ok((skips, io_b)),
                            Err(e) => Err(e),
                        },
                        Err(e) => Err(e),
                    }
                };
                let mut g = mu.lock().unwrap();
                g.done = Some((job.slot, job.mat_idx, job.cnt, res));
                cv.notify_one();
            }
        });
        Self {
            shared,
            handle: Some(handle),
        }
    }

    fn submit_layer(
        &mut self,
        layers: &[LayerStorage],
        arenas: &mut [DenseNvmeArena; 2],
        l: usize,
        slot: usize,
    ) {
        let LayerStorage::CpuTiered(meta) = &layers[l] else {
            unreachable!("Layer {l} is not CpuTiered");
        };
        let file_offs = [
            meta.attn_q.file_offset,
            meta.attn_k.file_offset,
            meta.attn_v.file_offset,
            meta.attn_o.file_offset,
            meta.ffn_gate.file_offset,
            meta.ffn_up.file_offset,
            meta.ffn_down.file_offset,
        ];
        let exact_lens = meta.cpu_exact_lens();
        let (reqs, mat_idx, cnt) = arenas[slot].build_raw_reqs_packed(file_offs, exact_lens);
        let (mu, cv) = &*self.shared;
        let mut g = mu.lock().unwrap();
        g.done = None;
        g.pending = Some(DenseIoJob {
            slot,
            mat_idx,
            cnt,
            reqs,
        });
        cv.notify_one();
    }

    fn wait_layer(&mut self, arenas: &mut [DenseNvmeArena; 2]) -> Result<u64, String> {
        let (mu, cv) = &*self.shared;
        let (slot, mat_idx, cnt, res) = {
            let mut g = mu.lock().unwrap();
            while g.done.is_none() {
                g = cv.wait(g).unwrap();
            }
            g.done.take().unwrap()
        };
        let (skips, io_b) = res?;
        arenas[slot].set_skips_packed(&skips, &mat_idx, cnt);
        Ok(io_b)
    }
}

impl Drop for DenseIoWorker {
    fn drop(&mut self) {
        {
            let (mu, cv) = &*self.shared;
            let mut g = mu.lock().unwrap();
            g.shutdown = true;
            cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
