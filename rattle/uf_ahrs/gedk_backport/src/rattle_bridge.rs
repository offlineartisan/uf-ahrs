//! Optional FFI bridge to the proved Rattle `uf_ahrs` whole-batch AHRS kernels.
//!
//! Runtime selection via `UF_AHRS_RATTLE`:
//! - `rust` (default): pure-Rust Bucket A backport
//! - `base`: proved scalar Rattle kernels (`uf_ahrs_base`)
//! - `opt` | `all`: proved SIMD Rattle kernels (`uf_ahrs_opt`)

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Base,
    Opt,
}

#[inline]
pub fn current_mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("UF_AHRS_RATTLE").ok().as_deref().map(str::trim) {
        Some("base") => RattleMode::Base,
        Some("opt") | Some("all") => RattleMode::Opt,
        _ => RattleMode::Rust,
    })
}

unsafe extern "C" {
    fn uf_ahrs_rattle_mahony_6d_base(
        inputs_ptr: *const f32, inputs_len: usize,
        out_ptr: *mut f32, out_len: usize,
        frames: usize, dt: f32, kp: f32, ki: f32,
    );
    fn uf_ahrs_rattle_mahony_9d_base(
        inputs_ptr: *const f32, inputs_len: usize,
        out_ptr: *mut f32, out_len: usize,
        frames: usize, dt: f32, kp: f32, ki: f32,
    );
    fn uf_ahrs_rattle_madgwick_6d_base(
        inputs_ptr: *const f32, inputs_len: usize,
        out_ptr: *mut f32, out_len: usize,
        frames: usize, dt: f32, beta: f32,
    );
    fn uf_ahrs_rattle_madgwick_9d_base(
        inputs_ptr: *const f32, inputs_len: usize,
        out_ptr: *mut f32, out_len: usize,
        frames: usize, dt: f32, beta: f32,
    );
    fn uf_ahrs_rattle_mahony_6d_opt(
        inputs_ptr: *const f32, inputs_len: usize,
        out_ptr: *mut f32, out_len: usize,
        frames: usize, dt: f32, kp: f32, ki: f32,
    );
    fn uf_ahrs_rattle_mahony_9d_opt(
        inputs_ptr: *const f32, inputs_len: usize,
        out_ptr: *mut f32, out_len: usize,
        frames: usize, dt: f32, kp: f32, ki: f32,
    );
    fn uf_ahrs_rattle_madgwick_6d_opt(
        inputs_ptr: *const f32, inputs_len: usize,
        out_ptr: *mut f32, out_len: usize,
        frames: usize, dt: f32, beta: f32,
    );
    fn uf_ahrs_rattle_madgwick_9d_opt(
        inputs_ptr: *const f32, inputs_len: usize,
        out_ptr: *mut f32, out_len: usize,
        frames: usize, dt: f32, beta: f32,
    );
    fn uf_ahrs_rattle_lpf_mat3_steady_opt(
        x_ptr: *mut f32, x_len: usize,
        ba_ptr: *const f32, ba_len: usize,
        s0_ptr: *mut f32, s0_len: usize,
        s1_ptr: *mut f32, s1_len: usize,
    );
}

#[inline]
pub fn mahony_6d_batch(mode: RattleMode, inputs: &[f32], out: &mut [f32], frames: usize, dt: f32, kp: f32, ki: f32) {
    unsafe {
        match mode {
            RattleMode::Base => uf_ahrs_rattle_mahony_6d_base(inputs.as_ptr(), inputs.len(), out.as_mut_ptr(), out.len(), frames, dt, kp, ki),
            RattleMode::Opt => uf_ahrs_rattle_mahony_6d_opt(inputs.as_ptr(), inputs.len(), out.as_mut_ptr(), out.len(), frames, dt, kp, ki),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn mahony_9d_batch(mode: RattleMode, inputs: &[f32], out: &mut [f32], frames: usize, dt: f32, kp: f32, ki: f32) {
    unsafe {
        match mode {
            RattleMode::Base => uf_ahrs_rattle_mahony_9d_base(inputs.as_ptr(), inputs.len(), out.as_mut_ptr(), out.len(), frames, dt, kp, ki),
            RattleMode::Opt => uf_ahrs_rattle_mahony_9d_opt(inputs.as_ptr(), inputs.len(), out.as_mut_ptr(), out.len(), frames, dt, kp, ki),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn madgwick_6d_batch(mode: RattleMode, inputs: &[f32], out: &mut [f32], frames: usize, dt: f32, beta: f32) {
    unsafe {
        match mode {
            RattleMode::Base => uf_ahrs_rattle_madgwick_6d_base(inputs.as_ptr(), inputs.len(), out.as_mut_ptr(), out.len(), frames, dt, beta),
            RattleMode::Opt => uf_ahrs_rattle_madgwick_6d_opt(inputs.as_ptr(), inputs.len(), out.as_mut_ptr(), out.len(), frames, dt, beta),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn madgwick_9d_batch(mode: RattleMode, inputs: &[f32], out: &mut [f32], frames: usize, dt: f32, beta: f32) {
    unsafe {
        match mode {
            RattleMode::Base => uf_ahrs_rattle_madgwick_9d_base(inputs.as_ptr(), inputs.len(), out.as_mut_ptr(), out.len(), frames, dt, beta),
            RattleMode::Opt => uf_ahrs_rattle_madgwick_9d_opt(inputs.as_ptr(), inputs.len(), out.as_mut_ptr(), out.len(), frames, dt, beta),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn lpf_mat3_steady_opt(x: &mut [f32; 9], ba: &[f32; 5], s0: &mut [f32; 9], s1: &mut [f32; 9]) {
    unsafe {
        uf_ahrs_rattle_lpf_mat3_steady_opt(
            x.as_mut_ptr(), 9,
            ba.as_ptr(), 5,
            s0.as_mut_ptr(), 9,
            s1.as_mut_ptr(), 9,
        );
    }
}
