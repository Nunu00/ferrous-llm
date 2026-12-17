#![allow(dead_code)]
mod cuda;
mod dflash2;
mod gguf;
mod gpu_ops;
mod model;
mod profiler;
mod quant;
mod qwen4;
mod sampler;
mod spec;
mod tiered;
mod tokenizer;

#[cfg(test)]
mod tests;

use std::io::{self, BufRead, Write};
use std::sync::Arc;

use cuda::CudaContext;
use gguf::GgufFile;
use gpu_ops::GpuKernels;
use model::{LlmModel, LoadOptions};
use profiler::{HW_NVME_QD8_GBS, HW_RAM_BW_GBS, HW_VRAM_BW_GBS, RunStats};
use sampler::{Sampler, SamplerConfig};
use spec::{SpecMode, generate, generate_incremental};
use tokenizer::Tokenizer;

/// Incremental UTF-8 live token streamer (zero garbled multi-byte emojis/punctuation!)
struct StreamPrinter {
    pending: Vec<u8>,
}

impl StreamPrinter {
    fn new() -> Self {
        Self { pending: Vec::new() }
    }

    fn push_token(&mut self, tok: u32, tokenizer: &Tokenizer) {
        if tokenizer.is_stop(tok) {
            return;
        }
        let bytes = tokenizer.decode_token_bytes(tok);
        if bytes.is_empty() {
            return;
        }
        self.pending.extend_from_slice(&bytes);
        let mut stdout = io::stdout();
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let _ = stdout.write_all(s.as_bytes());
                let _ = stdout.flush();
                self.pending.clear();
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let _ = stdout.write_all(&self.pending[..valid]);
                    let _ = stdout.flush();
                    self.pending.drain(..valid);
                }
                if e.error_len().is_some() {
                    // Invalid byte sequence: flush lossily so stream never stalls
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    let _ = stdout.write_all(s.as_bytes());
                    let _ = stdout.flush();
                    self.pending.clear();
                }
            }
        }
    }

    fn finish(&mut self) {
        let mut stdout = io::stdout();
        if !self.pending.is_empty() {
            let s = String::from_utf8_lossy(&self.pending).into_owned();
            let _ = stdout.write_all(s.as_bytes());
            self.pending.clear();
        }
        let _ = writeln!(stdout);
        let _ = stdout.flush();
    }
}

fn print_usage() {
    eprintln!(
        r#"ferrous-llm — From-scratch Rust + sm_61 Pascal CUDA + Zen 3 AVX2/F16C/FMA LLM & MoE Inference Engine

USAGE:
  ferrous-llm chat    --model <file.gguf> [OPTIONS]   # Interactive live-streaming chat!
  ferrous-llm run     --model <file.gguf> [OPTIONS]
  ferrous-llm bench   --model <file.gguf> [OPTIONS]
  ferrous-llm profile --model <file.gguf> [OPTIONS]
  ferrous-llm info    --model <file.gguf>

OPTIONS:
  --model <PATH>        Path to GGUF v2/v3 model file
  --prompt <TEXT>       Input prompt text
  --chat                Wrap prompt in architecture chat template
  --max-tokens <N>      Tokens to generate (default: 128)
  --ctx <N>             Max context / KV cache length (default: 2048)
  --temp <F>            Sampling temperature (0.0 = greedy, default: 0.0)
  --top-k <N>           Top-K sampling (default: 40)
  --top-p <F>           Top-P nucleus sampling (default: 0.9)
  --repeat-penalty <F>  Repetition penalty (default: 1.0)
  --seed <N>            PRNG seed (default: 42)
  --vram-mb <N>         Explicit VRAM budget in MiB (0 = auto)
  --ram-mb <N>          Explicit RAM expert cache budget in MiB (0 = auto)
  --threads <N>         CPU worker threads for RAM experts (0 = auto)
  --spec <MODE>         Speculative decoding: none | ngram | draft | mtp | dflash2
  --draft-model <PATH>  Small GGUF draft model for `--spec draft` or `--spec dflash2`
  --ple <PATH>          Optional Split-2 PLE Engram GGUF for Qwen4-35B-A3B (auto-detected if omitted)
  --spec-k <N>          Draft lookahead tokens K (default: 4)
  --runs <N>            Number of timed runs for `bench` (default: 2)
  --think / --no-think  Enable or suppress <think> reasoning block (when supported)
  --no-preload          Disable startup MoE cache pre-warming (for cold-start A/B tests)
  --cpu-only            Force tiered CPU/NVMe path for dense layers (testing)
"#
    );
}

struct CliArgs {
    cmd: String,
    model: String,
    prompt: String,
    chat: bool,
    max_tokens: usize,
    ctx: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    repeat_penalty: f32,
    seed: u64,
    vram_mb: usize,
    ram_mb: usize,
    threads: usize,
    spec: String,
    draft_model: Option<String>,
    ple_path: Option<String>,
    spec_k: usize,
    runs: usize,
    cpu_only: bool,
    think: Option<bool>,
    preload: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err("Missing subcommand".into());
    }
    let cmd = args[1].clone();
    if cmd == "-h" || cmd == "--help" {
        print_usage();
        std::process::exit(0);
    }

    let is_chat_cmd = cmd == "chat";
    let mut cli = CliArgs {
        cmd,
        model: String::new(),
        prompt: "Explain in 3 concise sentences how Mixture-of-Experts language models achieve fast inference.".to_string(),
        chat: is_chat_cmd,
        max_tokens: if is_chat_cmd { 512 } else { 128 },
        ctx: 2048,
        temp: if is_chat_cmd { 0.7 } else { 0.0 },
        top_k: 40,
        top_p: 0.9,
        repeat_penalty: if is_chat_cmd { 1.08 } else { 1.0 },
        seed: 42,
        vram_mb: 0,
        ram_mb: 0,
        threads: 0,
        spec: "none".to_string(),
        draft_model: None,
        ple_path: None,
        spec_k: 4,
        runs: 2,
        cpu_only: false,
        think: None,
        preload: true,
    };

    let mut temp_explicit = false;
    let mut rep_explicit = false;
    let mut i = 2;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<String, String> {
            args.get(idx + 1)
                .cloned()
                .ok_or_else(|| format!("Missing value for {flag}"))
        };
        match flag {
            "--model" | "-m" => { cli.model = next(i)?; i += 2; }
            "--prompt" | "-p" => { cli.prompt = next(i)?; i += 2; }
            "--chat" => { cli.chat = true; i += 1; }
            "--max-tokens" | "-n" => { cli.max_tokens = next(i)?.parse().map_err(|_| "bad --max-tokens")?; i += 2; }
            "--ctx" | "-c" => { cli.ctx = next(i)?.parse().map_err(|_| "bad --ctx")?; i += 2; }
            "--temp" => { cli.temp = next(i)?.parse().map_err(|_| "bad --temp")?; temp_explicit = true; i += 2; }
            "--top-k" => { cli.top_k = next(i)?.parse().map_err(|_| "bad --top-k")?; i += 2; }
            "--top-p" => { cli.top_p = next(i)?.parse().map_err(|_| "bad --top-p")?; i += 2; }
            "--repeat-penalty" => { cli.repeat_penalty = next(i)?.parse().map_err(|_| "bad --repeat-penalty")?; rep_explicit = true; i += 2; }
            "--seed" => { cli.seed = next(i)?.parse().map_err(|_| "bad --seed")?; i += 2; }
            "--vram-mb" => { cli.vram_mb = next(i)?.parse().map_err(|_| "bad --vram-mb")?; i += 2; }
            "--ram-mb" => { cli.ram_mb = next(i)?.parse().map_err(|_| "bad --ram-mb")?; i += 2; }
            "--threads" | "-t" => { cli.threads = next(i)?.parse().map_err(|_| "bad --threads")?; i += 2; }
            "--spec" => { cli.spec = next(i)?; i += 2; }
            "--draft-model" | "--draft" => { cli.draft_model = Some(next(i)?); i += 2; }
            "--ple" => { cli.ple_path = Some(next(i)?); i += 2; }
            "--spec-k" => { cli.spec_k = next(i)?.parse().map_err(|_| "bad --spec-k")?; i += 2; }
            "--runs" => { cli.runs = next(i)?.parse().map_err(|_| "bad --runs")?; i += 2; }
            "--cpu-only" => { cli.cpu_only = true; i += 1; }
            "--think" => { cli.think = Some(true); i += 1; }
            "--no-think" => { cli.think = Some(false); i += 1; }
            "--no-preload" => { cli.preload = false; i += 1; }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    if cli.model.is_empty() {
        return Err("Missing required --model <file.gguf>".into());
    }
    // Speculative decoding (MTP / DFlash2 / N-Gram) verifies greedy argmax drafts on GPU (16 B D2H vs 4 MB logits!).
    // In `chat` mode, default to fast greedy sampling when `--spec` is active unless user explicitly passed `--temp`.
    if is_chat_cmd && cli.spec != "none" && !temp_explicit {
        cli.temp = 0.0;
        if !rep_explicit {
            cli.repeat_penalty = 1.0;
        }
    }
    Ok(cli)
}

fn cmd_info(model_path: &str) -> Result<(), String> {
    let g = GgufFile::open(model_path)?;
    let total_tensor_bytes: usize = g.tensors.values().map(|t| t.nbytes).sum();
    let mut by_type = std::collections::BTreeMap::<&str, (usize, usize)>::new();
    for t in g.tensors.values() {
        let e = by_type.entry(t.ggml_type.name()).or_default();
        e.0 += 1;
        e.1 += t.nbytes;
    }
    println!("GGUF File    : {}", model_path);
    println!("Version      : v{} | Arch: {} | Tensors: {} | File: {:.2} GB", g.version, g.arch(), g.tensors.len(), g.mmap.len() as f64 / 1e9);
    println!("Tensor Data  : {:.2} GB (alignment={})", total_tensor_bytes as f64 / 1e9, g.alignment);
    println!("Quant Types  :");
    for (k, (cnt, bytes)) in by_type {
        println!("  {:8}: {:4} tensors ({:7.2} MiB)", k, cnt, bytes as f64 / 1048576.0);
    }
    println!("Hardware Ceilings (measured):");
    println!("  Tier 0 VRAM : {:.2} GB/s | Tier 1 RAM : {:.2} GB/s | Tier 2 NVMe QD=8 : {:.2} GB/s", HW_VRAM_BW_GBS, HW_RAM_BW_GBS, HW_NVME_QD8_GBS);
    Ok(())
}

fn run_main() -> Result<(), String> {
    let cli = parse_args()?;
    if cli.cmd == "info" {
        return cmd_info(&cli.model);
    }

    let cuda = Arc::new(CudaContext::new(0)?);
    let kernels = Arc::new(GpuKernels::load(&cuda)?);

    let spec_mode = match cli.spec.as_str() {
        "none" => SpecMode::None,
        "ngram" => SpecMode::Ngram { n: 3, k: cli.spec_k },
        "mtp" => SpecMode::Mtp { k: cli.spec_k },
        "dflash2" => {
            if cli.draft_model.is_none() {
                return Err("--spec dflash2 requires --draft-model <dflash2.gguf>".into());
            }
            SpecMode::DFlash2 { k: cli.spec_k }
        }
        "draft" => {
            if cli.draft_model.is_none() {
                return Err("--spec draft requires --draft-model <path>".into());
            }
            SpecMode::Draft { k: cli.spec_k }
        }
        other => return Err(format!("Unknown --spec mode: {other} (expected none|ngram|draft|mtp|dflash2)")),
    };

    // Detect Qwen4 (`qwen4exp`) architecture early and dispatch to dedicated Qwen4Model engine!
    let peek_arch = {
        let g = GgufFile::open(&cli.model)?;
        g.arch().to_string()
    };
    if peek_arch == "qwen4exp" {
        let t_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: cli.vram_mb,
            ram_cache_mb: cli.ram_mb,
            cpu_threads: cli.threads,
            max_batch: (cli.spec_k + 2).max(8),
            force_cpu_only: cli.cpu_only,
            preload: cli.preload,
        };
        let mut q4 = qwen4::Qwen4Model::load(
            &cli.model,
            cli.ple_path.as_deref(),
            if matches!(spec_mode, SpecMode::DFlash2 { .. }) { cli.draft_model.as_deref() } else { None },
            matches!(spec_mode, SpecMode::Mtp { .. }),
            Arc::clone(&cuda),
            Arc::clone(&kernels),
            &t_opts,
        )?;
        let formatted = if cli.chat {
            q4.tokenizer.format_chat_ex(&cli.prompt, None, cli.think)
        } else {
            cli.prompt.clone()
        };
        let prompt_tokens = q4.tokenizer.encode(&formatted, None);
        let sampler_cfg = SamplerConfig {
            temperature: cli.temp,
            top_k: cli.top_k,
            top_p: cli.top_p,
            repeat_penalty: cli.repeat_penalty,
            repeat_last_n: 64,
            seed: cli.seed,
        };
        match cli.cmd.as_str() {
            "run" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut printer = StreamPrinter::new();
                let (_toks, stats) = q4.generate(&prompt_tokens, cli.max_tokens, &mut sampler, spec_mode, |tok, tkr| {
                    printer.push_token(tok, tkr);
                })?;
                printer.finish();
                stats.print_summary(false);
                return Ok(());
            }
            "profile" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let (toks, stats) = q4.generate(&prompt_tokens, cli.max_tokens, &mut sampler, spec_mode, |_, _| {})?;
                println!("{}", q4.tokenizer.decode(&toks));
                stats.print_summary(true);
                return Ok(());
            }
            "bench" => {
                let runs = cli.runs.max(1);
                let mut best_tps = 0.0f64;
                let mut sum_tps = 0.0f64;
                let mut last_stats = None;
                let mut sample_out = String::new();
                for r in 0..runs {
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks, stats) = q4.generate(&prompt_tokens, cli.max_tokens, &mut sampler, spec_mode, |_, _| {})?;
                    let tps = stats.decode_tps();
                    if tps > best_tps { best_tps = tps; }
                    sum_tps += tps;
                    eprintln!(
                        "[bench run {}/{}] TTFT: {:.0} ms ({:.1} T/s) | decode: {:.2} T/s (cold1-5: {:.2} | steady: {:.2}) | VRAM: {:.1}% | RAM: {:.1}% | NVMe: {:.1}%",
                        r + 1, runs, stats.ttft_ms, stats.prompt_tps(), tps, stats.first5_tps(), stats.steady_tps(),
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                    );
                    if r == runs - 1 {
                        sample_out = q4.tokenizer.decode(&toks);
                    }
                    last_stats = Some(stats);
                }
                println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
                if let Some(st) = last_stats {
                    st.print_summary(true);
                    eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
                }
                return Ok(());
            }
            "chat" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut think_opt = cli.think;
                let mut last_stats: Option<RunStats> = None;
                let stdin = io::stdin();
                eprintln!("\n=== ferrous-llm Qwen4 Interactive Chat (live streaming) ===");
                eprintln!("Commands: /think (toggle reasoning) | /stats (full breakdown) | /clear (reset KV) | /exit (quit)\n");
                loop {
                    print!("You> ");
                    let _ = io::stdout().flush();
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))? == 0 { break; }
                    let msg = line.trim();
                    if msg.is_empty() { continue; }
                    if matches!(msg, "/exit" | "/quit" | "exit" | "quit") { break; }
                    if msg == "/think" {
                        let cur = think_opt.unwrap_or(false);
                        think_opt = Some(!cur);
                        eprintln!("[chat] Thinking: {}", if !cur { "ON" } else { "OFF" });
                        continue;
                    }
                    if msg == "/clear" || msg == "/reset" {
                        q4.reset_cache()?;
                        eprintln!("[chat] Context cleared (VRAM/RAM hot-expert caches kept warm!).\n");
                        continue;
                    }
                    if msg == "/stats" {
                        if let Some(ref st) = last_stats {
                            st.print_summary(true);
                        } else {
                            eprintln!("[chat] No turns run yet.");
                        }
                        continue;
                    }
                    let txt = q4.tokenizer.format_chat_ex(msg, None, think_opt);
                    let toks = q4.tokenizer.encode(&txt, None);
                    print!("\nAI> ");
                    let _ = io::stdout().flush();
                    let mut printer = StreamPrinter::new();
                    let (gen_toks, stats) = q4.generate(&toks, cli.max_tokens, &mut sampler, spec_mode, |t, tkr| {
                        printer.push_token(t, tkr);
                    })?;
                    printer.finish();
                    if stats.spec_steps > 0 {
                        let acc_pct = 100.0 * stats.spec_accepted as f64 / stats.spec_drafted.max(1) as f64;
                        let tps_step = (stats.spec_steps + stats.spec_accepted) as f64 / stats.spec_steps as f64;
                        eprintln!(
                            "[{:.2} T/s | {} tok | TTFT {:.0} ms | Spec {:.0}% ({:.2} tok/step) | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}%]\n",
                            stats.decode_tps(), gen_toks.len(), stats.ttft_ms, acc_pct, tps_step,
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        );
                    } else {
                        eprintln!(
                            "[{:.2} T/s | {} tok | TTFT {:.0} ms | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}%]\n",
                            stats.decode_tps(), gen_toks.len(), stats.ttft_ms,
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        );
                    }
                    last_stats = Some(stats);
                }
                return Ok(());
            }
            other => return Err(format!("Unknown subcommand: {other}")),
        }
    }

    // Load draft model FIRST if requested so target's VRAM expert cache cleanly budgets remaining VRAM!
    let mut draft_model = if let Some(ref dp) = cli.draft_model {
        let d_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: 0,
            ram_cache_mb: 512,
            cpu_threads: cli.threads,
            max_batch: 16,
            force_cpu_only: false,
            preload: false,
        };
        eprintln!("[spec] Loading draft model: {dp}");
        Some(LlmModel::load(dp, Arc::clone(&cuda), Arc::clone(&kernels), &d_opts)?)
    } else {
        None
    };

    let t_opts = LoadOptions {
        max_ctx: cli.ctx,
        vram_budget_mb: cli.vram_mb,
        ram_cache_mb: cli.ram_mb,
        cpu_threads: cli.threads,
        max_batch: (cli.spec_k + 2).max(16),
        force_cpu_only: cli.cpu_only,
        preload: cli.preload,
    };
    let mut model = LlmModel::load(&cli.model, Arc::clone(&cuda), Arc::clone(&kernels), &t_opts)?;

    let formatted = if cli.chat {
        model.tokenizer.format_chat_ex(&cli.prompt, None, cli.think)
    } else {
        cli.prompt.clone()
    };
    let prompt_tokens = model.tokenizer.encode(&formatted, None);

    let sampler_cfg = SamplerConfig {
        temperature: cli.temp,
        top_k: cli.top_k,
        top_p: cli.top_p,
        repeat_penalty: cli.repeat_penalty,
        repeat_last_n: 64,
        seed: cli.seed,
    };

    match cli.cmd.as_str() {
        "chat" => {
            let mut sampler = Sampler::new(sampler_cfg);
            let mut history: Vec<u32> = Vec::new();
            let mut has_turn = false;
            let mut last_stats: Option<RunStats> = None;
            let mut think_opt = cli.think;
            let stdin = io::stdin();

            eprintln!("\n=== ferrous-llm Interactive Chat (live token streaming) ===");
            eprintln!("Commands: /clear (reset) | /think (toggle thinking) | /stats (full breakdown) | /exit (quit)\n");

            loop {
                print!("You> ");
                let _ = io::stdout().flush();
                let mut line = String::new();
                let n = stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))?;
                if n == 0 {
                    break;
                }
                let user_msg = line.trim();
                if user_msg.is_empty() {
                    continue;
                }
                match user_msg {
                    "/exit" | "/quit" | "exit" | "quit" => break,
                    "/clear" | "/reset" => {
                        model.reset_cache()?;
                        if let Some(d) = draft_model.as_mut() {
                            d.reset_cache()?;
                        }
                        history.clear();
                        has_turn = false;
                        eprintln!("[chat] Context cleared (VRAM/RAM hot-expert caches kept warm!).\n");
                        continue;
                    }
                    "/think" => {
                        let cur = think_opt.unwrap_or(false);
                        think_opt = Some(!cur);
                        eprintln!("[chat] Thinking mode: {}", if !cur { "ON" } else { "OFF" });
                        continue;
                    }
                    "/stats" => {
                        if let Some(ref st) = last_stats {
                            st.print_summary(true);
                        } else {
                            eprintln!("[chat] No turns run yet.");
                        }
                        continue;
                    }
                    _ => {}
                }

                // Auto-reset KV cache if nearing context limit (preserving hot VRAM/RAM experts!)
                let mut reset_kv = !has_turn;
                if has_turn && model.kv.pos + 64 >= model.kv.max_seq {
                    eprintln!("[chat] Context limit reached ({} tok) — resetting conversation KV (experts stay warm!).", model.kv.max_seq);
                    reset_kv = true;
                }

                let turn_text = if reset_kv {
                    model.tokenizer.format_chat_ex(user_msg, None, think_opt)
                } else {
                    model.tokenizer.format_chat_followup_ex(user_msg, think_opt)
                };
                let mut turn_tokens = model.tokenizer.encode(&turn_text, Some(reset_kv));
                // If previous turn hit max_tokens without emitting stop, feed its final un-cached token first
                if !reset_kv {
                    if let Some(&last_h) = history.last() {
                        if !model.tokenizer.is_stop(last_h) && model.kv.pos < history.len() {
                            turn_tokens.insert(0, last_h);
                        }
                    }
                }
                if !reset_kv && model.kv.pos + turn_tokens.len() + 16 >= model.kv.max_seq {
                    reset_kv = true;
                    let fresh_text = model.tokenizer.format_chat_ex(user_msg, None, think_opt);
                    turn_tokens = model.tokenizer.encode(&fresh_text, Some(true));
                }

                let avail_gen = model.kv.max_seq.saturating_sub((if reset_kv { 0 } else { model.kv.pos }) + turn_tokens.len() + 2);
                let max_gen = cli.max_tokens.min(avail_gen.max(1));

                print!("\nAI> ");
                let _ = io::stdout().flush();
                let mut printer = StreamPrinter::new();
                let (gen_toks, stats) = generate_incremental(
                    &mut model,
                    draft_model.as_mut(),
                    &turn_tokens,
                    &mut history,
                    reset_kv,
                    max_gen,
                    &mut sampler,
                    spec_mode,
                    |tok, tkr| printer.push_token(tok, tkr),
                )?;
                printer.finish();
                has_turn = true;

                let tot_exp = stats.tier0_vram_hits + stats.tier1_ram_hits + stats.tier2_nvme_misses;
                if tot_exp > 0 {
                    eprintln!(
                        "[{:.2} T/s | {} tok | TTFT {:.0} ms | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}% | ctx {}/{}]\n",
                        stats.decode_tps(),
                        gen_toks.len(),
                        stats.ttft_ms,
                        stats.vram_hit_rate(),
                        100.0 * stats.tier1_ram_hits as f64 / tot_exp as f64,
                        100.0 * stats.tier2_nvme_misses as f64 / tot_exp as f64,
                        model.kv.pos,
                        model.kv.max_seq,
                    );
                } else {
                    eprintln!(
                        "[{:.2} T/s | {} tok | TTFT {:.0} ms | ctx {}/{}]\n",
                        stats.decode_tps(),
                        gen_toks.len(),
                        stats.ttft_ms,
                        model.kv.pos,
                        model.kv.max_seq,
                    );
                }
                last_stats = Some(stats);
            }
            Ok(())
        }
        "run" => {
            let mut sampler = Sampler::new(sampler_cfg);
            let mut printer = StreamPrinter::new();
            let (_gen_toks, stats) = generate(
                &mut model,
                draft_model.as_mut(),
                &prompt_tokens,
                cli.max_tokens,
                &mut sampler,
                spec_mode,
                |tok, tkr| printer.push_token(tok, tkr),
            )?;
            printer.finish();
            stats.print_summary(false);
            Ok(())
        }
        "profile" => {
            let mut sampler = Sampler::new(sampler_cfg);
            let (gen_toks, stats) = generate(
                &mut model,
                draft_model.as_mut(),
                &prompt_tokens,
                cli.max_tokens,
                &mut sampler,
                spec_mode,
                |_, _| {},
            )?;
            println!("{}", model.tokenizer.decode(&gen_toks));
            stats.print_summary(true);
            Ok(())
        }
        "bench" => {
            let runs = cli.runs.max(1);
            let mut best_tps = 0.0f64;
            let mut sum_tps = 0.0f64;
            let mut last_stats = None;
            let mut sample_out = String::new();
            for r in 0..runs {
                let mut sampler = Sampler::new(sampler_cfg.clone());
                let (gen_toks, stats) = generate(
                    &mut model,
                    draft_model.as_mut(),
                    &prompt_tokens,
                    cli.max_tokens,
                    &mut sampler,
                    spec_mode,
                    |_, _| {},
                )?;
                let tps = stats.decode_tps();
                if tps > best_tps {
                    best_tps = tps;
                }
                sum_tps += tps;
                eprintln!(
                    "[bench run {}/{}] TTFT: {:.0} ms ({:.1} T/s) | decode: {:.2} T/s (cold1-5: {:.2} | steady: {:.2}) | VRAM: {:.1}% | RAM: {:.1}% | NVMe: {:.1}%",
                    r + 1,
                    runs,
                    stats.ttft_ms,
                    stats.prompt_tps(),
                    tps,
                    stats.first5_tps(),
                    stats.steady_tps(),
                    stats.vram_hit_rate(),
                    stats.ram_hit_rate(),
                    stats.nvme_miss_rate(),
                );
                if r == runs - 1 {
                    sample_out = model.tokenizer.decode(&gen_toks);
                }
                last_stats = Some(stats);
            }
            println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
            if let Some(st) = last_stats {
                st.print_summary(true);
                eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
            }
            Ok(())
        }
        other => Err(format!("Unknown subcommand: {other}")),
    }
}

fn main() {
    if let Err(e) = run_main() {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
