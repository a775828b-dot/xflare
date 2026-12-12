//! Offline Striped Multi-Precision Weight Packer CLI (`xflare_pack`, XFW v1/v2 & `TP=2`).

use std::io;
use std::path::PathBuf;
use xflare_cpu::pack::{PackConfig, pack_checkpoint};

fn parse_usize_csv(s: &str, label: &str) -> io::Result<Vec<usize>> {
    s.split(',')
        .map(|tok| {
            tok.trim().parse::<usize>().map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Invalid integer in {label}: {tok:?} ({e})"),
                )
            })
        })
        .collect()
}

fn next_arg<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> &'a str {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .unwrap_or_else(|| {
            eprintln!("Missing value for {flag}");
            std::process::exit(2);
        })
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut cfg = PackConfig::default();
    let mut has_model_dir = false;

    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--model-dir" => {
                cfg.model_dir = PathBuf::from(next_arg(&args, &mut i, flag));
                has_model_dir = true;
            }
            "--out-dirs" => {
                cfg.out_dirs = next_arg(&args, &mut i, flag)
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
                    .collect();
            }
            "--layer-offset" => cfg.layer_offset = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--num-layers" => cfg.num_layers = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--num-experts" => cfg.num_experts = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--hidden" => cfg.hidden = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--inter" => cfg.inter = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--tp-size" => cfg.tp_size = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--num-nodes" => cfg.num_nodes = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--workers" => cfg.workers = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--act" => cfg.act_mode = next_arg(&args, &mut i, flag).to_string(),
            "--swiglu-limit" => cfg.swiglu_limit = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--situ-gate-cap" => cfg.situ_gate_cap = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--situ-up-cap" => cfg.situ_up_cap = next_arg(&args, &mut i, flag).parse().unwrap(),
            "--inter-blocks" => {
                cfg.inter_blocks = Some(parse_usize_csv(next_arg(&args, &mut i, flag), flag)?);
            }
            "--hidden-blocks" => {
                cfg.hidden_blocks = Some(parse_usize_csv(next_arg(&args, &mut i, flag), flag)?);
            }
            "--w13-layout" => cfg.w13_layout = Some(next_arg(&args, &mut i, flag).to_string()),
            "--xfw-v1" => cfg.force_v1 = true,
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if !has_model_dir || cfg.out_dirs.is_empty() {
        eprintln!("Usage: xflare_pack --model-dir <DIR> --out-dirs <D1[,D2,...]> [--tp-size N] [--num-nodes N] ...");
        std::process::exit(2);
    }

    pack_checkpoint(&cfg)
}
