use std::fs;
use std::path::PathBuf;

use uf_ahrs_gedk::dsp::{
    INPUT_STRIDE, MADGWICK_STRIDE, MAHONY_STRIDE, VQF_STRIDE, parse_f32_le, run_madgwick_6d_batch,
    run_madgwick_9d_batch, run_mahony_6d_batch, run_mahony_9d_batch, run_vqf_6d_batch,
    run_vqf_9d_batch,
};
use uf_ahrs_gedk::ui::UfAhrsView;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn load_f32(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("failed to read oracle file");
    parse_f32_le(&bytes)
}

fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    let ba = a.to_bits();
    let bb = b.to_bits();
    if ba == bb {
        return 0;
    }
    // Ordered IEEE-754 bit mapping for finite values.
    let oa = if (ba >> 31) != 0 {
        0x8000_0000u32.wrapping_sub(ba)
    } else {
        ba.wrapping_add(0x8000_0000u32)
    };
    let ob = if (bb >> 31) != 0 {
        0x8000_0000u32.wrapping_sub(bb)
    } else {
        bb.wrapping_add(0x8000_0000u32)
    };
    oa.abs_diff(ob)
}

struct ParityReport {
    max_abs: f32,
    max_ulp: u32,
    nan_count: usize,
    inf_count: usize,
    q_norm_min: f64,
    q_norm_max: f64,
    first_mismatch: Option<(usize, usize, f32, f32)>,
}

fn verify_stream(
    suite: &str,
    filter: &str,
    stride: usize,
    frames: usize,
    actual: &[f32],
    expected: &[f32],
    max_norm_tol: f64,
) -> ParityReport {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{suite}/{filter}: length mismatch"
    );
    assert_eq!(
        actual.len(),
        frames * stride,
        "{suite}/{filter}: frame count mismatch"
    );

    let mut max_abs = 0.0_f32;
    let mut max_ulp = 0_u32;
    let mut nan_count = 0_usize;
    let mut inf_count = 0_usize;
    let mut q_norm_min = f64::INFINITY;
    let mut q_norm_max = f64::NEG_INFINITY;
    let mut first_mismatch = None;

    for frame in 0..frames {
        let base = frame * stride;
        let w = actual[base] as f64;
        let x = actual[base + 1] as f64;
        let y = actual[base + 2] as f64;
        let z = actual[base + 3] as f64;
        let qn = (w * w + x * x + y * y + z * z).sqrt();
        assert!(
            qn.is_finite(),
            "{suite}/{filter} frame {frame}: non-finite q_norm"
        );
        q_norm_min = q_norm_min.min(qn);
        q_norm_max = q_norm_max.max(qn);
        assert!(
            (qn - 1.0).abs() <= max_norm_tol,
            "{suite}/{filter} frame {frame}: q_norm={qn} outside tol={max_norm_tol}"
        );

        for field in 0..stride {
            let a = actual[base + field];
            let e = expected[base + field];
            if a.is_nan() {
                nan_count += 1;
            } else if a.is_infinite() {
                inf_count += 1;
            }
            let diff = (a - e).abs();
            if diff > max_abs {
                max_abs = diff;
            }
            let ulp = ulp_diff_f32(a, e);
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            if a.to_bits() != e.to_bits() && first_mismatch.is_none() {
                first_mismatch = Some((frame, field, a, e));
            }
        }
    }

    println!(
        "{suite:<17} {filter:<12} frames={frames:<6} max_abs={max_abs:.3e}  max_ulp={max_ulp:<4} nan={nan_count} inf={inf_count} q_norm=[{q_norm_min:.9}, {q_norm_max:.9}]"
    );
    if let Some((fr, fi, a, e)) = first_mismatch {
        println!(
            "  first mismatch at frame={fr} field={fi}: actual={a:.9} (0x{:08x}) expected={e:.9} (0x{:08x})",
            a.to_bits(),
            e.to_bits()
        );
    }

    ParityReport {
        max_abs,
        max_ulp,
        nan_count,
        inf_count,
        q_norm_min,
        q_norm_max,
        first_mismatch,
    }
}

fn check_suite(suite: &str, expected_frames: usize) {
    let inputs = load_f32(&format!("inputs/{suite}.f32.bin"));
    assert_eq!(inputs.len(), expected_frames * INPUT_STRIDE);

    let mut out_mahony = vec![0.0_f32; expected_frames * MAHONY_STRIDE];
    let mut out_madgwick = vec![0.0_f32; expected_frames * MADGWICK_STRIDE];
    let mut out_vqf = vec![0.0_f32; expected_frames * VQF_STRIDE];

    let specs: [(&str, usize, f64); 6] = [
        ("mahony_6d", MAHONY_STRIDE, 1e-6),
        ("mahony_9d", MAHONY_STRIDE, 1e-6),
        ("madgwick_6d", MADGWICK_STRIDE, 1e-6),
        ("madgwick_9d", MADGWICK_STRIDE, 1e-6),
        // Vqf::heading_orientation multiplies UnitQuaternion factors without renormalizing (~1.0000102 max)
        ("vqf_6d", VQF_STRIDE, 2e-5),
        ("vqf_9d", VQF_STRIDE, 2e-5),
    ];

    let mut failed = Vec::new();
    for (filter, stride, tol) in specs {
        let actual: &[f32] = match filter {
            "mahony_6d" => {
                run_mahony_6d_batch(&inputs, &mut out_mahony);
                &out_mahony
            }
            "mahony_9d" => {
                run_mahony_9d_batch(&inputs, &mut out_mahony);
                &out_mahony
            }
            "madgwick_6d" => {
                run_madgwick_6d_batch(&inputs, &mut out_madgwick);
                &out_madgwick
            }
            "madgwick_9d" => {
                run_madgwick_9d_batch(&inputs, &mut out_madgwick);
                &out_madgwick
            }
            "vqf_6d" => {
                run_vqf_6d_batch(&inputs, &mut out_vqf);
                &out_vqf
            }
            "vqf_9d" => {
                run_vqf_9d_batch(&inputs, &mut out_vqf);
                &out_vqf
            }
            _ => unreachable!(),
        };
        let expected = load_f32(&format!("golden/{suite}__{filter}.f32.bin"));
        let rep = verify_stream(
            suite,
            filter,
            stride,
            expected_frames,
            actual,
            &expected,
            tol,
        );
        assert_eq!(rep.nan_count, 0, "{suite}/{filter}: NaN detected");
        assert_eq!(rep.inf_count, 0, "{suite}/{filter}: Inf detected");
        assert!(rep.q_norm_min >= 1.0 - tol && rep.q_norm_max <= 1.0 + tol);
        if rep.max_ulp != 0 || rep.max_abs != 0.0 || rep.first_mismatch.is_some() {
            failed.push((filter, rep.max_abs, rep.max_ulp));
        }
    }

    assert!(
        failed.is_empty(),
        "{suite}: non-zero ULP mismatches: {failed:?}"
    );
}

#[test]
fn parity_motion_4096() {
    check_suite("motion_4096", 4096);
}

#[test]
fn parity_silence_1024() {
    check_suite("silence_1024", 1024);
}

#[test]
fn parity_extreme_1024() {
    check_suite("extreme_1024", 1024);
}

#[test]
fn parity_long_horizon_50k() {
    check_suite("long_horizon_50k", 50_000);
}

#[test]
fn vqf_flag_counts_match_manifest() {
    let cases: [(&str, usize, usize, usize, usize, usize); 4] = [
        ("motion_4096", 4096, 976, 4096, 976, 2220),
        ("silence_1024", 1024, 0, 1024, 0, 1024),
        ("extreme_1024", 1024, 0, 1024, 0, 1024),
        ("long_horizon_50k", 50_000, 0, 50_000, 0, 36_546),
    ];
    for (suite, frames, exp_rest_6, exp_dist_6, exp_rest_9, exp_dist_9) in cases {
        let inputs = load_f32(&format!("inputs/{suite}.f32.bin"));
        let mut out = vec![0.0_f32; frames * VQF_STRIDE];

        run_vqf_6d_batch(&inputs, &mut out);
        let rest_6 = out.chunks_exact(VQF_STRIDE).filter(|r| r[8] == 1.0).count();
        let dist_6 = out.chunks_exact(VQF_STRIDE).filter(|r| r[9] == 1.0).count();
        assert_eq!(rest_6, exp_rest_6, "{suite}/vqf_6d rest_frames");
        assert_eq!(dist_6, exp_dist_6, "{suite}/vqf_6d mag_disturbed_frames");

        run_vqf_9d_batch(&inputs, &mut out);
        let rest_9 = out.chunks_exact(VQF_STRIDE).filter(|r| r[8] == 1.0).count();
        let dist_9 = out.chunks_exact(VQF_STRIDE).filter(|r| r[9] == 1.0).count();
        assert_eq!(rest_9, exp_rest_9, "{suite}/vqf_9d rest_frames");
        assert_eq!(dist_9, exp_dist_9, "{suite}/vqf_9d mag_disturbed_frames");
    }
}

#[test]
fn ui_view_defaults() {
    let view = UfAhrsView::default();
    assert_eq!(view.backend, "rust");
    assert_eq!(view.active_filter, "vqf");
    assert_eq!(view.mode, "9d");
    assert_eq!(view.sample_rate_hz, 100.0);
    assert_eq!(view.frames, 50_000);
}
