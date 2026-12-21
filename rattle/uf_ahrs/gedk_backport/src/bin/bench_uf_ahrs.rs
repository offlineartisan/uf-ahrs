use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use uf_ahrs_gedk::dsp::{
    INPUT_STRIDE, MADGWICK_STRIDE, MAHONY_STRIDE, VQF_STRIDE, parse_f32_le, run_madgwick_6d_batch,
    run_madgwick_9d_batch, run_mahony_6d_batch, run_mahony_9d_batch, run_vqf_6d_batch,
    run_vqf_9d_batch,
};

const WARMUP_ITERS: usize = 5;
const BENCH_ROUNDS: usize = 51;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

struct Stats {
    median_ns_per_frame: f64,
    p99_ns_per_frame: f64,
    min_ns_per_frame: f64,
    median_total_us: f64,
}

fn bench_mode<F>(name: &str, frames: usize, mut run_once: F) -> Stats
where
    F: FnMut() -> f32,
{
    for _ in 0..WARMUP_ITERS {
        let checksum = black_box(run_once());
        assert!(checksum.is_finite(), "{name} produced non-finite output");
    }

    let mut round_ns = Vec::with_capacity(BENCH_ROUNDS);
    for _ in 0..BENCH_ROUNDS {
        let start = Instant::now();
        let checksum = black_box(run_once());
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        assert!(checksum.is_finite(), "{name} produced non-finite output");
        round_ns.push(elapsed_ns);
    }

    round_ns.sort_by(|a, b| a.total_cmp(b));
    let median_ns = round_ns[BENCH_ROUNDS / 2];
    let p99_idx = ((BENCH_ROUNDS - 1) * 99) / 100;
    let p99_ns = round_ns[p99_idx];
    let min_ns = round_ns[0];

    let stats = Stats {
        median_ns_per_frame: median_ns / frames as f64,
        p99_ns_per_frame: p99_ns / frames as f64,
        min_ns_per_frame: min_ns / frames as f64,
        median_total_us: median_ns / 1000.0,
    };

    println!(
        "{name:<13} frames={frames:<6} median={:>7.3} ns/frame  p99={:>7.3} ns/frame  min={:>7.3} ns/frame  (median={:>9.3} us)",
        stats.median_ns_per_frame,
        stats.p99_ns_per_frame,
        stats.min_ns_per_frame,
        stats.median_total_us
    );
    stats
}

fn main() {
    let bytes = fs::read(oracle_dir().join("inputs/long_horizon_50k.f32.bin"))
        .expect("failed to read long_horizon_50k input");
    let inputs = parse_f32_le(&bytes);
    let frames = inputs.len() / INPUT_STRIDE;
    assert_eq!(inputs.len(), frames * INPUT_STRIDE);

    let mut out_mahony = vec![0.0_f32; frames * MAHONY_STRIDE];
    let mut out_madgwick = vec![0.0_f32; frames * MADGWICK_STRIDE];
    let mut out_vqf = vec![0.0_f32; frames * VQF_STRIDE];

    println!(
        "uf_ahrs_gedk baseline benchmark (suite=long_horizon_50k, frames={frames}, warmup={WARMUP_ITERS}, rounds={BENCH_ROUNDS}, backend=rust)"
    );

    let s1 = bench_mode("mahony_6d", frames, || {
        run_mahony_6d_batch(black_box(&inputs), black_box(&mut out_mahony));
        out_mahony[out_mahony.len() - MAHONY_STRIDE]
    });
    let s2 = bench_mode("mahony_9d", frames, || {
        run_mahony_9d_batch(black_box(&inputs), black_box(&mut out_mahony));
        out_mahony[out_mahony.len() - MAHONY_STRIDE]
    });
    let s3 = bench_mode("madgwick_6d", frames, || {
        run_madgwick_6d_batch(black_box(&inputs), black_box(&mut out_madgwick));
        out_madgwick[out_madgwick.len() - MADGWICK_STRIDE]
    });
    let s4 = bench_mode("madgwick_9d", frames, || {
        run_madgwick_9d_batch(black_box(&inputs), black_box(&mut out_madgwick));
        out_madgwick[out_madgwick.len() - MADGWICK_STRIDE]
    });
    let s5 = bench_mode("vqf_6d", frames, || {
        run_vqf_6d_batch(black_box(&inputs), black_box(&mut out_vqf));
        out_vqf[out_vqf.len() - VQF_STRIDE]
    });
    let s6 = bench_mode("vqf_9d", frames, || {
        run_vqf_9d_batch(black_box(&inputs), black_box(&mut out_vqf));
        out_vqf[out_vqf.len() - VQF_STRIDE]
    });

    let total_median_us = s1.median_total_us
        + s2.median_total_us
        + s3.median_total_us
        + s4.median_total_us
        + s5.median_total_us
        + s6.median_total_us;
    println!("end_to_end_sum_median_us={total_median_us:.3}");
}
