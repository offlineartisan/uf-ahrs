//! Pure-Rust (`std` only) port of `uf-ahrs` v0.3.0 covering all 6 filter modes
//! frozen in `oracle/manifest.json`: Mahony 6D/9D, Madgwick 6D/9D, and VQF 6D/9D.
//!
//! All arithmetic preserves `uf-ahrs` / `nalgebra` IEEE-754 `f32` operation order
//! for Regime B (`0 ULP`) parity with zero external DSP dependencies.

use core::f32::consts::{PI, SQRT_2};
use core::time::Duration;

pub const SAMPLE_PERIOD_MS: u64 = 10;
pub const INPUT_STRIDE: usize = 9;
pub const MAHONY_STRIDE: usize = 7;
pub const MADGWICK_STRIDE: usize = 4;
pub const VQF_STRIDE: usize = 10;

const BIAS_SCALE: f32 = 100.0;

/// Decode little-endian bytes into a `Vec<f32>`.
#[must_use]
pub fn parse_f32_le(bytes: &[u8]) -> Vec<f32> {
    assert!(
        bytes.len().is_multiple_of(4),
        "input byte length {} is not a multiple of 4",
        bytes.len()
    );
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub const fn zeros() -> Self {
        Self { x: 0.0, y: 0.0 }
    }

    #[inline]
    pub fn splat(v: f32) -> Self {
        Self { x: v, y: v }
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
        }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
        }
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
        }
    }

    #[inline]
    pub fn unscale(self, s: f32) -> Self {
        Self {
            x: self.x / s,
            y: self.y / s,
        }
    }

    #[inline]
    pub fn norm(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn zeros() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    #[inline]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }

    #[inline]
    pub fn unscale(self, s: f32) -> Self {
        Self {
            x: self.x / s,
            y: self.y / s,
            z: self.z / s,
        }
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn norm_squared(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f32 {
        self.norm_squared().sqrt()
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    #[inline]
    pub fn try_normalize(self, min_norm: f32) -> Option<Self> {
        let n = self.norm();
        if n <= min_norm {
            None
        } else {
            Some(self.unscale(n))
        }
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let n = self.norm();
        self.unscale(n)
    }

    #[inline]
    pub fn abs_max(self) -> f32 {
        self.x.abs().max(self.y.abs()).max(self.z.abs())
    }

    /// Matches `nalgebra::Vector3::simd_clamp(splat(lo), splat(hi))` semantics
    /// verbatim (`PartialOrd::lt`/`gt` compare all lanes together) for Regime B
    /// (`0 ULP`) parity with `uf-ahrs` v0.3.0.
    #[inline]
    pub fn clamp_uniform(self, lo: f32, hi: f32) -> Self {
        if self.x < lo && self.y < lo && self.z < lo {
            Self::splat(lo)
        } else if self.x > hi && self.y > hi && self.z > hi {
            Self::splat(hi)
        } else {
            self
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Mat3 {
    pub m11: f32,
    pub m12: f32,
    pub m13: f32,
    pub m21: f32,
    pub m22: f32,
    pub m23: f32,
    pub m31: f32,
    pub m32: f32,
    pub m33: f32,
}

impl Mat3 {
    #[inline]
    pub const fn zeros() -> Self {
        Self {
            m11: 0.0,
            m12: 0.0,
            m13: 0.0,
            m21: 0.0,
            m22: 0.0,
            m23: 0.0,
            m31: 0.0,
            m32: 0.0,
            m33: 0.0,
        }
    }

    #[inline]
    pub const fn identity() -> Self {
        Self {
            m11: 1.0,
            m12: 0.0,
            m13: 0.0,
            m21: 0.0,
            m22: 1.0,
            m23: 0.0,
            m31: 0.0,
            m32: 0.0,
            m33: 1.0,
        }
    }

    #[inline]
    pub const fn from_diagonal(v: Vec3) -> Self {
        Self {
            m11: v.x,
            m12: 0.0,
            m13: 0.0,
            m21: 0.0,
            m22: v.y,
            m23: 0.0,
            m31: 0.0,
            m32: 0.0,
            m33: v.z,
        }
    }

    #[inline]
    pub const fn splat(v: f32) -> Self {
        Self {
            m11: v,
            m12: v,
            m13: v,
            m21: v,
            m22: v,
            m23: v,
            m31: v,
            m32: v,
            m33: v,
        }
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            m11: self.m11 + rhs.m11,
            m12: self.m12 + rhs.m12,
            m13: self.m13 + rhs.m13,
            m21: self.m21 + rhs.m21,
            m22: self.m22 + rhs.m22,
            m23: self.m23 + rhs.m23,
            m31: self.m31 + rhs.m31,
            m32: self.m32 + rhs.m32,
            m33: self.m33 + rhs.m33,
        }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            m11: self.m11 - rhs.m11,
            m12: self.m12 - rhs.m12,
            m13: self.m13 - rhs.m13,
            m21: self.m21 - rhs.m21,
            m22: self.m22 - rhs.m22,
            m23: self.m23 - rhs.m23,
            m31: self.m31 - rhs.m31,
            m32: self.m32 - rhs.m32,
            m33: self.m33 - rhs.m33,
        }
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self {
            m11: self.m11 * s,
            m12: self.m12 * s,
            m13: self.m13 * s,
            m21: self.m21 * s,
            m22: self.m22 * s,
            m23: self.m23 * s,
            m31: self.m31 * s,
            m32: self.m32 * s,
            m33: self.m33 * s,
        }
    }

    #[inline]
    pub fn unscale(self, s: f32) -> Self {
        Self {
            m11: self.m11 / s,
            m12: self.m12 / s,
            m13: self.m13 / s,
            m21: self.m21 / s,
            m22: self.m22 / s,
            m23: self.m23 / s,
            m31: self.m31 / s,
            m32: self.m32 / s,
            m33: self.m33 / s,
        }
    }

    #[inline]
    pub const fn transpose(self) -> Self {
        Self {
            m11: self.m11,
            m12: self.m21,
            m13: self.m31,
            m21: self.m12,
            m22: self.m22,
            m23: self.m32,
            m31: self.m13,
            m32: self.m23,
            m33: self.m33,
        }
    }

    #[inline]
    pub fn mul_mat(self, rhs: Self) -> Self {
        Self {
            m11: self.m11 * rhs.m11 + self.m12 * rhs.m21 + self.m13 * rhs.m31,
            m12: self.m11 * rhs.m12 + self.m12 * rhs.m22 + self.m13 * rhs.m32,
            m13: self.m11 * rhs.m13 + self.m12 * rhs.m23 + self.m13 * rhs.m33,
            m21: self.m21 * rhs.m11 + self.m22 * rhs.m21 + self.m23 * rhs.m31,
            m22: self.m21 * rhs.m12 + self.m22 * rhs.m22 + self.m23 * rhs.m32,
            m23: self.m21 * rhs.m13 + self.m22 * rhs.m23 + self.m23 * rhs.m33,
            m31: self.m31 * rhs.m11 + self.m32 * rhs.m21 + self.m33 * rhs.m31,
            m32: self.m31 * rhs.m12 + self.m32 * rhs.m22 + self.m33 * rhs.m32,
            m33: self.m31 * rhs.m13 + self.m32 * rhs.m23 + self.m33 * rhs.m33,
        }
    }

    #[inline]
    pub fn mul_vec(self, rhs: Vec3) -> Vec3 {
        Vec3 {
            x: self.m11 * rhs.x + self.m12 * rhs.y + self.m13 * rhs.z,
            y: self.m21 * rhs.x + self.m22 * rhs.y + self.m23 * rhs.z,
            z: self.m31 * rhs.x + self.m32 * rhs.y + self.m33 * rhs.z,
        }
    }

    /// Exact operation order matching `nalgebra`'s `SquareMatrix::try_inverse_mut` for 3x3.
    #[inline]
    pub fn try_inverse(self) -> Option<Self> {
        let minor_m12_m23 = self.m22 * self.m33 - self.m32 * self.m23;
        let minor_m11_m23 = self.m21 * self.m33 - self.m31 * self.m23;
        let minor_m11_m22 = self.m21 * self.m32 - self.m31 * self.m22;

        let determinant =
            self.m11 * minor_m12_m23 - self.m12 * minor_m11_m23 + self.m13 * minor_m11_m22;

        if determinant == 0.0 {
            None
        } else {
            Some(Self {
                m11: minor_m12_m23 / determinant,
                m12: (self.m13 * self.m32 - self.m33 * self.m12) / determinant,
                m13: (self.m12 * self.m23 - self.m22 * self.m13) / determinant,
                m21: -minor_m11_m23 / determinant,
                m22: (self.m11 * self.m33 - self.m31 * self.m13) / determinant,
                m23: (self.m13 * self.m21 - self.m23 * self.m11) / determinant,
                m31: minor_m11_m22 / determinant,
                m32: (self.m12 * self.m31 - self.m32 * self.m11) / determinant,
                m33: (self.m11 * self.m22 - self.m21 * self.m12) / determinant,
            })
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Quat {
    pub w: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Quat {
    #[inline]
    pub const fn new(w: f32, x: f32, y: f32, z: f32) -> Self {
        Self { w, x, y, z }
    }

    #[inline]
    pub const fn from_parts(w: f32, v: Vec3) -> Self {
        Self {
            w,
            x: v.x,
            y: v.y,
            z: v.z,
        }
    }

    #[inline]
    pub const fn identity() -> Self {
        Self {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    #[inline]
    pub const fn vec(self) -> Vec3 {
        Vec3 {
            x: self.x,
            y: self.y,
            z: self.z,
        }
    }

    #[inline]
    pub const fn conjugate(self) -> Self {
        Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            w: self.w - rhs.w,
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self {
            w: self.w * s,
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }

    #[inline]
    pub fn norm(self) -> f32 {
        // Exact `nalgebra` U4 `dotx` summation order: (x^2 + z^2) + (y^2 + w^2).
        ((self.x * self.x + self.z * self.z) + (self.y * self.y + self.w * self.w)).sqrt()
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct UnitQuat {
    q: Quat,
}

impl UnitQuat {
    #[inline]
    pub const fn identity() -> Self {
        Self {
            q: Quat::identity(),
        }
    }

    #[inline]
    pub const fn new_unchecked(q: Quat) -> Self {
        Self { q }
    }

    #[inline]
    pub fn from_quaternion(q: Quat) -> Self {
        let n = q.norm();
        Self {
            q: Quat::new(q.w / n, q.x / n, q.y / n, q.z / n),
        }
    }

    #[inline]
    pub fn from_z_angle(angle: f32) -> Self {
        let half = angle / 2.0;
        Self {
            q: Quat::new(libm_cosf(half), 0.0, 0.0, libm_sinf(half)),
        }
    }

    #[inline]
    pub const fn as_quat(self) -> Quat {
        self.q
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            q: self.q.mul(rhs.q),
        }
    }

    /// Exact operation order matching `nalgebra`'s `UnitQuaternion * Vector3`.
    #[inline]
    pub fn mul_vec(self, rhs: Vec3) -> Vec3 {
        let qv = self.q.vec();
        let t = qv.cross(rhs).scale(2.0);
        let cross = qv.cross(t);
        t.scale(self.q.w).add(cross).add(rhs)
    }

    /// Exact operation order matching `nalgebra`'s `UnitQuaternion::to_rotation_matrix`.
    #[inline]
    pub fn to_rotation_matrix(self) -> Mat3 {
        let i = self.q.x;
        let j = self.q.y;
        let k = self.q.z;
        let w = self.q.w;

        let ww = w * w;
        let ii = i * i;
        let jj = j * j;
        let kk = k * k;
        let ij = i * j * 2.0;
        let wk = w * k * 2.0;
        let wj = w * j * 2.0;
        let ik = i * k * 2.0;
        let jk = j * k * 2.0;
        let wi = w * i * 2.0;

        Mat3 {
            m11: ww + ii - jj - kk,
            m12: ij - wk,
            m13: wj + ik,
            m21: wk + ij,
            m22: ww - ii + jj - kk,
            m23: jk - wi,
            m31: ik - wj,
            m32: wi + jk,
            m33: ww - ii - jj + kk,
        }
    }
}

#[inline]
fn integrate_gyro(orientation: UnitQuat, gyro: Vec3, dt: f32) -> UnitQuat {
    if dt == 0.0 {
        return orientation;
    }

    let half_rotation = gyro.scale(0.5 * dt);
    let half_angle = half_rotation.norm();
    let (sh, ch) = libm_sincosf_pos_fast(half_angle);
    let sinc = if half_angle < 1e-3 {
        1.0 - half_angle * half_angle / 6.0
    } else {
        sh / half_angle
    };
    let increment = Quat::from_parts(ch, half_rotation.scale(sinc));
    UnitQuat::from_quaternion(orientation.as_quat().mul(increment))
}

#[inline]
fn try_normalize_vec4(
    x: f32,
    y: f32,
    z: f32,
    w: f32,
    min_norm: f32,
) -> Option<(f32, f32, f32, f32)> {
    // Exact `nalgebra` U4 `dotx` summation order: (x^2 + z^2) + (y^2 + w^2).
    let n = ((x * x + z * z) + (y * y + w * w)).sqrt();
    if n <= min_norm {
        None
    } else {
        Some((x / n, y / n, z / n, w / n))
    }
}

#[inline]
fn try_normalize_vec6_padded(
    x: f32,
    y: f32,
    z: f32,
    w: f32,
    min_norm: f32,
) -> Option<(f32, f32, f32, f32)> {
    // Exact `nalgebra` generic `dotx` summation order for Vector6 with trailing zeros.
    let n = (((x * x + y * y) + z * z) + w * w).sqrt();
    if n <= min_norm {
        None
    } else {
        Some((x / n, y / n, z / n, w / n))
    }
}

// ============================================================================
// Mahony
// ============================================================================

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct MahonyParams {
    pub kp: f32,
    pub ki: f32,
}

impl Default for MahonyParams {
    fn default() -> Self {
        Self {
            kp: 0.74,
            ki: 0.0012,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Mahony {
    sample_period: Duration,
    params: MahonyParams,
    pub bias: Vec3,
    quaternion: UnitQuat,
}

impl Mahony {
    #[must_use]
    pub fn new(sample_period: Duration, params: MahonyParams) -> Self {
        Self {
            sample_period,
            params,
            bias: Vec3::zeros(),
            quaternion: UnitQuat::identity(),
        }
    }

    #[must_use]
    pub fn orientation(&self) -> UnitQuat {
        self.quaternion
    }

    pub fn reset(&mut self) {
        self.bias = Vec3::zeros();
        self.quaternion = UnitQuat::identity();
    }

    #[inline]
    fn update_gyro_raw(&mut self, gyroscope: Vec3, dt: f32) -> UnitQuat {
        self.quaternion = integrate_gyro(self.quaternion, gyroscope, dt);
        self.quaternion
    }

    #[inline]
    pub fn update_imu(&mut self, gyroscope: Vec3, accelerometer: Vec3) -> UnitQuat {
        let dt = self.sample_period.as_secs_f32();
        let q = self.quaternion.as_quat();

        let Some(accel) = accelerometer.try_normalize(f32::EPSILON) else {
            return self.update_gyro_raw(gyroscope, dt);
        };

        let v = Vec3::new(
            2.0 * (q.x * q.z - q.w * q.y),
            2.0 * (q.w * q.x + q.y * q.z),
            q.w * q.w - q.x * q.x - q.y * q.y + q.z * q.z,
        );

        let e = accel.cross(v);
        let b_dot = e.scale(-self.params.ki);
        self.bias = self.bias.add(b_dot.scale(dt));
        let corrected = gyroscope.add(e.scale(self.params.kp)).sub(self.bias);
        self.update_gyro_raw(corrected, dt)
    }

    #[inline]
    pub fn update(&mut self, gyroscope: Vec3, accelerometer: Vec3, magnetometer: Vec3) -> UnitQuat {
        let dt = self.sample_period.as_secs_f32();
        let Some(accel) = accelerometer.try_normalize(f32::EPSILON) else {
            return self.update_gyro_raw(gyroscope, dt);
        };

        let Some(mag) = magnetometer.try_normalize(f32::EPSILON) else {
            return self.update_imu(gyroscope, accelerometer);
        };

        let q = self.quaternion.as_quat();
        let h = q.mul(Quat::from_parts(0.0, mag).mul(q.conjugate()));
        let bx = Vec2::new(h.x, h.y).norm();
        let bz = h.z;

        let v = Vec3::new(
            2.0 * (q.x * q.z - q.w * q.y),
            2.0 * (q.w * q.x + q.y * q.z),
            q.w * q.w - q.x * q.x - q.y * q.y + q.z * q.z,
        );

        let w = Vec3::new(
            2.0 * bx * (0.5 - q.y * q.y - q.z * q.z) + 2.0 * bz * (q.x * q.z - q.w * q.y),
            2.0 * bx * (q.x * q.y - q.w * q.z) + 2.0 * bz * (q.w * q.x + q.y * q.z),
            2.0 * bx * (q.w * q.y + q.x * q.z) + 2.0 * bz * (0.5 - q.x * q.x - q.y * q.y),
        );

        let e = accel.cross(v).add(mag.cross(w));
        let b_dot = e.scale(-self.params.ki);
        self.bias = self.bias.add(b_dot.scale(dt));

        let corrected = gyroscope.add(e.scale(self.params.kp)).sub(self.bias);
        self.update_gyro_raw(corrected, dt)
    }
}

// ============================================================================
// Madgwick
// ============================================================================

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct MadgwickParams {
    pub beta: f32,
}

impl Default for MadgwickParams {
    fn default() -> Self {
        Self { beta: 0.05 }
    }
}

#[derive(Debug, Clone)]
pub struct Madgwick {
    sample_period: Duration,
    params: MadgwickParams,
    quaternion: UnitQuat,
}

impl Madgwick {
    #[must_use]
    pub fn new(sample_period: Duration, params: MadgwickParams) -> Self {
        Self {
            sample_period,
            params,
            quaternion: UnitQuat::identity(),
        }
    }

    #[must_use]
    pub fn orientation(&self) -> UnitQuat {
        self.quaternion
    }

    pub fn reset(&mut self) {
        self.quaternion = UnitQuat::identity();
    }

    #[inline]
    pub fn update_imu(&mut self, gyroscope: Vec3, accelerometer: Vec3) -> UnitQuat {
        let dt = self.sample_period.as_secs_f32();
        let predicted = integrate_gyro(self.quaternion, gyroscope, dt);
        self.correct_imu(accelerometer, dt, predicted)
    }

    #[inline]
    pub fn update(&mut self, gyroscope: Vec3, accelerometer: Vec3, magnetometer: Vec3) -> UnitQuat {
        let dt = self.sample_period.as_secs_f32();
        let predicted = integrate_gyro(self.quaternion, gyroscope, dt);
        self.correct_marg(accelerometer, magnetometer, dt, predicted)
    }

    #[inline]
    fn correct_imu(&mut self, accelerometer: Vec3, dt: f32, predicted: UnitQuat) -> UnitQuat {
        let q = self.quaternion.as_quat();
        let half: f32 = 0.5;

        let Some(accel) = accelerometer.try_normalize(f32::EPSILON) else {
            self.quaternion = predicted;
            return self.quaternion;
        };

        let f0 = 2.0 * (q.x * q.z - q.w * q.y) - accel.x;
        let f1 = 2.0 * (q.w * q.x + q.y * q.z) - accel.y;
        let f2 = 2.0 * (half - q.x * q.x - q.y * q.y) - accel.z;

        let g0 = (-2.0 * q.y) * f0 + (2.0 * q.x) * f1 + 0.0 * f2 + 0.0;
        let g1 = (2.0 * q.z) * f0 + (2.0 * q.w) * f1 + (-4.0 * q.x) * f2 + 0.0;
        let g2 = (-2.0 * q.w) * f0 + (2.0 * q.z) * f1 + (-4.0 * q.y) * f2 + 0.0;
        let g3 = (2.0 * q.x) * f0 + (2.0 * q.y) * f1 + 0.0 * f2 + 0.0;

        let Some((sx, sy, sz, sw)) = try_normalize_vec4(g0, g1, g2, g3, f32::EPSILON) else {
            self.quaternion = predicted;
            return self.quaternion;
        };
        let correction = Quat::new(sx, sy, sz, sw).scale(self.params.beta);
        self.quaternion = UnitQuat::from_quaternion(predicted.as_quat().sub(correction.scale(dt)));
        self.quaternion
    }

    #[inline]
    fn correct_marg(
        &mut self,
        accelerometer: Vec3,
        magnetometer: Vec3,
        dt: f32,
        predicted: UnitQuat,
    ) -> UnitQuat {
        let q = self.quaternion.as_quat();
        let half: f32 = 0.5;

        let Some(accel) = accelerometer.try_normalize(f32::EPSILON) else {
            self.quaternion = predicted;
            return self.quaternion;
        };

        let Some(mag) = magnetometer.try_normalize(f32::EPSILON) else {
            return self.correct_imu(accelerometer, dt, predicted);
        };

        let h = q.mul(Quat::from_parts(0.0, mag).mul(q.conjugate()));
        let bx = Vec2::new(h.x, h.y).norm();
        let bz = h.z;

        let f0 = 2.0 * (q.x * q.z - q.w * q.y) - accel.x;
        let f1 = 2.0 * (q.w * q.x + q.y * q.z) - accel.y;
        let f2 = 2.0 * (half - q.x * q.x - q.y * q.y) - accel.z;
        let f3 =
            2.0 * bx * (half - q.y * q.y - q.z * q.z) + 2.0 * bz * (q.x * q.z - q.w * q.y) - mag.x;
        let f4 = 2.0 * bx * (q.x * q.y - q.w * q.z) + 2.0 * bz * (q.w * q.x + q.y * q.z) - mag.y;
        let f5 =
            2.0 * bx * (q.w * q.y + q.x * q.z) + 2.0 * bz * (half - q.x * q.x - q.y * q.y) - mag.z;

        let g0 = (-2.0 * q.y) * f0
            + (2.0 * q.x) * f1
            + 0.0 * f2
            + (-2.0 * bz * q.y) * f3
            + (-2.0 * bx * q.z + 2.0 * bz * q.x) * f4
            + (2.0 * bx * q.y) * f5;
        let g1 = (2.0 * q.z) * f0
            + (2.0 * q.w) * f1
            + (-4.0 * q.x) * f2
            + (2.0 * bz * q.z) * f3
            + (2.0 * bx * q.y + 2.0 * bz * q.w) * f4
            + (2.0 * bx * q.z - 4.0 * bz * q.x) * f5;
        let g2 = (-2.0 * q.w) * f0
            + (2.0 * q.z) * f1
            + (-4.0 * q.y) * f2
            + (-4.0 * bx * q.y - 2.0 * bz * q.w) * f3
            + (2.0 * bx * q.x + 2.0 * bz * q.z) * f4
            + (2.0 * bx * q.w - 4.0 * bz * q.y) * f5;
        let g3 = (2.0 * q.x) * f0
            + (2.0 * q.y) * f1
            + 0.0 * f2
            + (-4.0 * bx * q.z + 2.0 * bz * q.x) * f3
            + (-2.0 * bx * q.w + 2.0 * bz * q.y) * f4
            + (2.0 * bx * q.x) * f5;

        let Some((sx, sy, sz, sw)) = try_normalize_vec6_padded(g0, g1, g2, g3, f32::EPSILON) else {
            self.quaternion = predicted;
            return self.quaternion;
        };
        let correction = Quat::new(sx, sy, sz, sw).scale(self.params.beta);
        self.quaternion = UnitQuat::from_quaternion(predicted.as_quat().sub(correction.scale(dt)));
        self.quaternion
    }
}

// ============================================================================
// Mean-initialized 2nd-order Butterworth LPF (exact `uf-ahrs` / `idsp` match)
// ============================================================================

pub fn second_order_butterworth(tau: Duration, sampling_time: Duration) -> ([f32; 3], [f32; 2]) {
    if tau.is_zero() {
        return ([1.0, 0.0, 0.0], [0.0, 0.0]);
    }

    let tau_s = tau.as_secs_f32();
    let ts = sampling_time.as_secs_f32();

    let fc = SQRT_2 / (2.0 * PI * tau_s);
    let c = (PI * fc * ts).tan();
    let d = c * c + SQRT_2 * c + 1.0;

    let b0 = c * c / d;
    let b1 = 2.0 * b0;
    let b2 = b0;

    let a1 = (2.0 * (c * c - 1.0)) / d;
    let a2 = (1.0 - SQRT_2 * c + c * c) / d;

    ([b0, b1, b2], [a1, a2])
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeanInitLpf2 {
    sample_count: u32,
    initialized: bool,
    ba: [f32; 5],
    tau: Duration,
    sampling_rate: Duration,
    state: [Vec2; 2],
    pub last_output: Vec2,
}

impl MeanInitLpf2 {
    pub fn with_coeffs(tau: Duration, sampling_rate: Duration, b: [f32; 3], a: [f32; 2]) -> Self {
        Self {
            sample_count: 0,
            initialized: false,
            ba: [b[0], b[1], b[2], a[0], a[1]],
            tau,
            sampling_rate,
            state: [Vec2::zeros(), Vec2::zeros()],
            last_output: Vec2::splat(f32::NAN),
        }
    }

    #[inline]
    pub fn filter(&mut self, x: Vec2) -> Vec2 {
        if !self.initialized {
            self.sample_count += 1;
            self.state[1] = self.state[1].add(x);
            let elapsed = self.sample_count as f32 * self.sampling_rate.as_secs_f32();
            if elapsed >= self.tau.as_secs_f32() {
                let x0 = self.state[1].unscale(self.sample_count as f32);
                self.state[0] = x0.scale(1.0 - self.ba[0]);
                self.state[1] = x0.scale(self.ba[2] - self.ba[4]);
                self.initialized = true;
                self.last_output = x0;
                return x0;
            }
            return self.state[1].unscale(self.sample_count as f32);
        }

        let [b0, b1, b2, a1, a2] = self.ba;
        let y = self.state[0].add(x.scale(b0));
        self.state[0] = self.state[1].add(x.scale(b1)).sub(y.scale(a1));
        self.state[1] = x.scale(b2).sub(y.scale(a2));
        self.last_output = y;
        y
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeanInitLpf3 {
    sample_count: u32,
    initialized: bool,
    ba: [f32; 5],
    tau: Duration,
    sampling_rate: Duration,
    state: [Vec3; 2],
    pub last_output: Vec3,
}

impl MeanInitLpf3 {
    pub fn with_coeffs(tau: Duration, sampling_rate: Duration, b: [f32; 3], a: [f32; 2]) -> Self {
        Self {
            sample_count: 0,
            initialized: false,
            ba: [b[0], b[1], b[2], a[0], a[1]],
            tau,
            sampling_rate,
            state: [Vec3::zeros(), Vec3::zeros()],
            last_output: Vec3::splat(f32::NAN),
        }
    }

    #[inline]
    pub fn filter(&mut self, x: Vec3) -> Vec3 {
        if !self.initialized {
            self.sample_count += 1;
            self.state[1] = self.state[1].add(x);
            let elapsed = self.sample_count as f32 * self.sampling_rate.as_secs_f32();
            if elapsed >= self.tau.as_secs_f32() {
                let x0 = self.state[1].unscale(self.sample_count as f32);
                self.state[0] = x0.scale(1.0 - self.ba[0]);
                self.state[1] = x0.scale(self.ba[2] - self.ba[4]);
                self.initialized = true;
                self.last_output = x0;
                return x0;
            }
            return self.state[1].unscale(self.sample_count as f32);
        }

        let [b0, b1, b2, a1, a2] = self.ba;
        let y = self.state[0].add(x.scale(b0));
        self.state[0] = self.state[1].add(x.scale(b1)).sub(y.scale(a1));
        self.state[1] = x.scale(b2).sub(y.scale(a2));
        self.last_output = y;
        y
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeanInitLpfMat3 {
    sample_count: u32,
    initialized: bool,
    ba: [f32; 5],
    tau: Duration,
    sampling_rate: Duration,
    state: [Mat3; 2],
    pub last_output: Mat3,
}

impl MeanInitLpfMat3 {
    pub fn with_coeffs(tau: Duration, sampling_rate: Duration, b: [f32; 3], a: [f32; 2]) -> Self {
        Self {
            sample_count: 0,
            initialized: false,
            ba: [b[0], b[1], b[2], a[0], a[1]],
            tau,
            sampling_rate,
            state: [Mat3::zeros(), Mat3::zeros()],
            last_output: Mat3::splat(f32::NAN),
        }
    }

    #[inline]
    pub fn filter(&mut self, x: Mat3) -> Mat3 {
        if !self.initialized {
            self.sample_count += 1;
            self.state[1] = self.state[1].add(x);
            let elapsed = self.sample_count as f32 * self.sampling_rate.as_secs_f32();
            if elapsed >= self.tau.as_secs_f32() {
                let x0 = self.state[1].unscale(self.sample_count as f32);
                self.state[0] = x0.scale(1.0 - self.ba[0]);
                self.state[1] = x0.scale(self.ba[2] - self.ba[4]);
                self.initialized = true;
                self.last_output = x0;
                return x0;
            }
            return self.state[1].unscale(self.sample_count as f32);
        }

        let [b0, b1, b2, a1, a2] = self.ba;
        let y = self.state[0].add(x.scale(b0));
        self.state[0] = self.state[1].add(x.scale(b1)).sub(y.scale(a1));
        self.state[1] = x.scale(b2).sub(y.scale(a2));
        self.last_output = y;
        y
    }
}

// ============================================================================
// VQF
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct VqfParams {
    pub tau_accelerometer: Duration,
    pub tau_magnetometer: Duration,
    pub do_magnetometer_update: bool,
    pub do_bias_estimation: bool,
    pub do_rest_bias_estimation: bool,
    pub bias_sigma_initial: f32,
    pub bias_forgetting_time: Duration,
    pub bias_clip: f32,
    pub bias_sigma_motion: f32,
    pub bias_vertical_forgetting_factor: f32,
    pub bias_sigma_rest: f32,
    pub rest_min_duration: Duration,
    pub rest_filter_tau: Duration,
    pub rest_threshold_gyro: f32,
    pub rest_threshold_accel: f32,
    pub magnetometer_current_tau: Duration,
    pub magnetometer_reference_tau: Duration,
    pub magnetometer_norm_threshold: f32,
    pub magnetometer_dip_threshold: f32,
    pub magnetometer_new_time: Duration,
    pub magnetometer_new_first_time: Duration,
    pub magnetometer_new_min_gyro: f32,
    pub magnetometer_min_undisturbed_time: Duration,
    pub magnetometer_max_rejection_time: Duration,
    pub magnetometer_rejection_factor: f32,
}

impl Default for VqfParams {
    fn default() -> Self {
        Self {
            tau_accelerometer: Duration::from_secs_f32(3.0),
            tau_magnetometer: Duration::from_secs_f32(9.0),
            do_magnetometer_update: true,
            do_bias_estimation: true,
            do_rest_bias_estimation: true,
            bias_sigma_initial: 0.5,
            bias_forgetting_time: Duration::from_secs(100),
            bias_clip: 2.0,
            bias_sigma_motion: 0.1,
            bias_vertical_forgetting_factor: 0.0001,
            bias_sigma_rest: 0.03,
            rest_min_duration: Duration::from_secs_f32(1.5),
            rest_filter_tau: Duration::from_secs_f32(0.5),
            rest_threshold_gyro: 2.0,
            rest_threshold_accel: 0.5,
            magnetometer_current_tau: Duration::from_secs_f32(0.05),
            magnetometer_reference_tau: Duration::from_secs_f32(20.0),
            magnetometer_norm_threshold: 0.1,
            magnetometer_dip_threshold: 10.0,
            magnetometer_new_time: Duration::from_secs(20),
            magnetometer_new_first_time: Duration::from_secs(5),
            magnetometer_new_min_gyro: 20.0,
            magnetometer_min_undisturbed_time: Duration::from_secs_f32(0.5),
            magnetometer_max_rejection_time: Duration::from_mins(1),
            magnetometer_rejection_factor: 2.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VqfBiasCoefficients {
    p0: f32,
    v: f32,
    motion_w: f32,
    vertical_w: f32,
    rest_w: f32,
}

impl VqfBiasCoefficients {
    fn new(accel_rate: Duration, params: &VqfParams) -> Self {
        let p0 = (params.bias_sigma_initial * BIAS_SCALE).powf(2.0);
        let v = (0.1 * 100.0_f32).powf(2.0) * accel_rate.as_secs_f32()
            / params.bias_forgetting_time.as_secs_f32();

        let p_motion = (params.bias_sigma_motion * BIAS_SCALE).powf(2.0);
        let motion_w = p_motion * p_motion / v + p_motion;
        let vertical_w = motion_w / params.bias_vertical_forgetting_factor.max(1e-10);

        let p_rest = (params.bias_sigma_rest * BIAS_SCALE).powf(2.0);
        let rest_w = p_rest * p_rest / v + p_rest;

        Self {
            p0,
            v,
            motion_w,
            vertical_w,
            rest_w,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VqfCoefficients {
    accel_b: [f32; 3],
    accel_a: [f32; 2],
    rest_gyro_b: [f32; 3],
    rest_gyro_a: [f32; 2],
    rest_accel_b: [f32; 3],
    rest_accel_a: [f32; 2],
    magnetometer_norm_dip_b: [f32; 3],
    magnetometer_norm_dip_a: [f32; 2],
    magnetometer_k: f32,
    magnetometer_reference_k: f32,
    bias: VqfBiasCoefficients,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VqfState {
    pub gyroscope: UnitQuat,
    pub accelerometer: UnitQuat,
    pub delta: f32,
    rest: Option<Duration>,
    pub is_magnetometer_disturbed: bool,
    pub magnetometer_k_init: f32,
    pub last_magnetometer_disagreement_angle: f32,
    pub last_magnetometer_correction_angular_rate: f32,
    pub accelerometer_low_pass: MeanInitLpf3,
    pub rest_gyro_low_pass: MeanInitLpf3,
    pub rest_accel_low_pass: MeanInitLpf3,
    pub motion_bias_estimate_rotation_low_pass: MeanInitLpfMat3,
    pub motion_bias_estimate_low_pass: MeanInitLpf2,
    pub magnetometer_norm_dip_low_pass: MeanInitLpf2,
    pub bias: Vec3,
    pub bias_p: Mat3,
    pub magnetometer_reference_norm: f32,
    pub magnetometer_reference_dip: f32,
    pub magnetometer_undisturbed_duration: Duration,
    pub magnetometer_rejection_duration: Duration,
    pub magnetometer_candidate_norm: f32,
    pub magnetometer_candidate_dip: f32,
    pub magnetometer_candidate_duration: Duration,
}

impl VqfState {
    fn new(
        coefficients: &VqfCoefficients,
        params: &VqfParams,
        gyro_rate: Duration,
        accel_rate: Duration,
        mag_rate: Duration,
    ) -> Self {
        Self {
            gyroscope: UnitQuat::identity(),
            accelerometer: UnitQuat::identity(),
            delta: 0.0,
            rest: None,
            is_magnetometer_disturbed: true,
            magnetometer_k_init: 1.0,
            last_magnetometer_disagreement_angle: 0.0,
            last_magnetometer_correction_angular_rate: 0.0,
            accelerometer_low_pass: MeanInitLpf3::with_coeffs(
                params.tau_accelerometer,
                accel_rate,
                coefficients.accel_b,
                coefficients.accel_a,
            ),
            rest_gyro_low_pass: MeanInitLpf3::with_coeffs(
                params.rest_filter_tau,
                gyro_rate,
                coefficients.rest_gyro_b,
                coefficients.rest_gyro_a,
            ),
            rest_accel_low_pass: MeanInitLpf3::with_coeffs(
                params.rest_filter_tau,
                accel_rate,
                coefficients.rest_accel_b,
                coefficients.rest_accel_a,
            ),
            motion_bias_estimate_rotation_low_pass: MeanInitLpfMat3::with_coeffs(
                params.tau_accelerometer,
                accel_rate,
                coefficients.accel_b,
                coefficients.accel_a,
            ),
            motion_bias_estimate_low_pass: MeanInitLpf2::with_coeffs(
                params.tau_accelerometer,
                accel_rate,
                coefficients.accel_b,
                coefficients.accel_a,
            ),
            magnetometer_norm_dip_low_pass: MeanInitLpf2::with_coeffs(
                params.magnetometer_current_tau,
                mag_rate,
                coefficients.magnetometer_norm_dip_b,
                coefficients.magnetometer_norm_dip_a,
            ),
            bias: Vec3::zeros(),
            bias_p: Mat3::identity().scale(coefficients.bias.p0),
            magnetometer_reference_norm: 0.0,
            magnetometer_reference_dip: 0.0,
            magnetometer_undisturbed_duration: Duration::ZERO,
            magnetometer_rejection_duration: params.magnetometer_max_rejection_time,
            magnetometer_candidate_norm: -1.0,
            magnetometer_candidate_dip: 0.0,
            magnetometer_candidate_duration: Duration::ZERO,
        }
    }
}

#[inline]
fn gain_from_tau(tau: Duration, t_s: Duration) -> f32 {
    if tau.is_zero() {
        1.0
    } else if tau.as_secs_f32() < 0.0 {
        0.0
    } else {
        1.0 - (-t_s.as_secs_f32() / tau.as_secs_f32()).exp()
    }
}

#[derive(Debug, Clone)]
pub struct Vqf {
    pub coefficients: VqfCoefficients,
    parameters: VqfParams,
    pub state: VqfState,
    gyro_rate: Duration,
    accel_rate: Duration,
    mag_rate: Duration,
}

impl Vqf {
    #[must_use]
    pub fn new(sample_period: Duration, params: VqfParams) -> Self {
        Self::new_with_sensor_rates(sample_period, sample_period, sample_period, params)
    }

    #[must_use]
    pub fn new_with_sensor_rates(
        gyro_rate: Duration,
        accel_rate: Duration,
        mag_rate: Duration,
        params: VqfParams,
    ) -> Self {
        let (accel_b, accel_a) = second_order_butterworth(params.tau_accelerometer, accel_rate);
        let (rest_gyro_b, rest_gyro_a) =
            second_order_butterworth(params.rest_filter_tau, gyro_rate);
        let (rest_accel_b, rest_accel_a) =
            second_order_butterworth(params.rest_filter_tau, accel_rate);
        let (magnetometer_norm_dip_b, magnetometer_norm_dip_a) =
            second_order_butterworth(params.magnetometer_current_tau, mag_rate);

        let magnetometer_k = gain_from_tau(params.tau_magnetometer, mag_rate);
        let magnetometer_reference_k = gain_from_tau(params.magnetometer_reference_tau, mag_rate);
        let bias = VqfBiasCoefficients::new(accel_rate, &params);

        let coefficients = VqfCoefficients {
            accel_b,
            accel_a,
            rest_gyro_b,
            rest_gyro_a,
            rest_accel_b,
            rest_accel_a,
            magnetometer_norm_dip_b,
            magnetometer_norm_dip_a,
            magnetometer_k,
            magnetometer_reference_k,
            bias,
        };

        Self {
            state: VqfState::new(&coefficients, &params, gyro_rate, accel_rate, mag_rate),
            coefficients,
            parameters: params,
            gyro_rate,
            accel_rate,
            mag_rate,
        }
    }

    pub fn reset(&mut self) {
        self.state = VqfState::new(
            &self.coefficients,
            &self.parameters,
            self.gyro_rate,
            self.accel_rate,
            self.mag_rate,
        );
    }

    #[inline]
    #[must_use]
    pub fn is_rest_phase(&self) -> bool {
        self.state
            .rest
            .is_some_and(|rest_duration| rest_duration >= self.parameters.rest_min_duration)
    }

    #[inline]
    #[must_use]
    pub fn orientation(&self) -> UnitQuat {
        self.state.accelerometer.mul(self.state.gyroscope)
    }

    #[inline]
    #[must_use]
    pub fn heading_orientation(&self) -> UnitQuat {
        let heading_quat = UnitQuat::from_z_angle(self.state.delta);
        heading_quat.mul(self.orientation())
    }

    #[inline]
    pub fn update_imu(&mut self, gyro: Vec3, accel: Vec3) -> UnitQuat {
        self.gyroscope_update(gyro);
        self.accelerometer_update(accel);
        self.heading_orientation()
    }

    #[inline]
    pub fn update(&mut self, gyro: Vec3, accel: Vec3, mag: Vec3) -> UnitQuat {
        self.gyroscope_update(gyro);
        self.accelerometer_update(accel);
        self.magnetometer_update(mag);
        self.heading_orientation()
    }

    #[inline]
    pub fn gyroscope_update(&mut self, gyro: Vec3) {
        if self.parameters.do_rest_bias_estimation {
            self.gyro_rest_detection(gyro);
        }

        let unbiased_gyro = gyro.sub(self.state.bias);
        let gyro_norm = unbiased_gyro.norm();

        if gyro_norm <= f32::EPSILON {
            return;
        }

        let half_angle = (self.gyro_rate.as_secs_f32() * gyro_norm) / 2.0;
        let cosine = libm_cosf(half_angle);
        let sine = libm_sinf(half_angle) / gyro_norm;
        let gyro_step = Quat::new(
            cosine,
            sine * unbiased_gyro.x,
            sine * unbiased_gyro.y,
            sine * unbiased_gyro.z,
        );

        self.state.gyroscope =
            UnitQuat::from_quaternion(self.state.gyroscope.as_quat().mul(gyro_step));
    }

    #[inline]
    fn gyro_rest_detection(&mut self, gyro: Vec3) {
        let gyro_lp = self.state.rest_gyro_low_pass.filter(gyro);
        let deviation = gyro.sub(gyro_lp);
        let squared_deviation = deviation.dot(deviation);

        let bias_clip = self.parameters.bias_clip.to_radians();
        if squared_deviation
            >= self.parameters.rest_threshold_gyro * self.parameters.rest_threshold_gyro
            || gyro_lp.abs_max() > bias_clip
        {
            self.state.rest = None;
        }
    }

    #[inline]
    pub fn accelerometer_update(&mut self, accel: Vec3) {
        if accel.norm() <= f32::EPSILON {
            return;
        }

        if self.parameters.do_rest_bias_estimation {
            self.accel_rest_detection(accel);
        }

        let acc_earth = self.state.gyroscope.mul_vec(accel);
        let accel_low_pass = self.state.accelerometer_low_pass.filter(acc_earth);
        let acc_earth = self.state.accelerometer.mul_vec(accel_low_pass).normalize();
        let q_w = f32::midpoint(acc_earth.z, 1.0).sqrt();

        let inclination_correction = if q_w > f32::EPSILON {
            let q_x = acc_earth.y / (2.0 * q_w);
            let q_y = -acc_earth.x / (2.0 * q_w);
            UnitQuat::from_quaternion(Quat::new(q_w, q_x, q_y, 0.0))
        } else {
            UnitQuat::from_quaternion(Quat::new(0.0, 1.0, 0.0, 0.0))
        };

        self.state.accelerometer = inclination_correction.mul(self.state.accelerometer);
        self.bias_estimation_step(acc_earth);
    }

    #[inline]
    fn accel_rest_detection(&mut self, acc: Vec3) {
        let accel_lp = self.state.rest_accel_low_pass.filter(acc);
        let deviation = acc.sub(accel_lp);
        let squared_deviation = deviation.dot(deviation);

        if squared_deviation
            >= self.parameters.rest_threshold_accel * self.parameters.rest_threshold_accel
        {
            self.state.rest = None;
        } else {
            self.state.rest = Some(self.state.rest.unwrap_or_default() + self.accel_rate);
        }
    }

    fn bias_estimation_step(&mut self, acc_earth: Vec3) {
        let bias_clip = self.parameters.bias_clip.to_radians();
        let mut bias = self.state.bias;

        let accel_gyro_quat = self.orientation();
        let r_mat = accel_gyro_quat.to_rotation_matrix();

        let rb_hat = Vec2::new(
            r_mat.m11 * bias.x + r_mat.m12 * bias.y + r_mat.m13 * bias.z,
            r_mat.m21 * bias.x + r_mat.m22 * bias.y + r_mat.m23 * bias.z,
        );

        let r = self
            .state
            .motion_bias_estimate_rotation_low_pass
            .filter(r_mat);
        let bias_lp = self.state.motion_bias_estimate_low_pass.filter(rb_hat);

        let (e, r, w) = if self.is_rest_phase() && self.parameters.do_rest_bias_estimation {
            (
                self.state.rest_gyro_low_pass.last_output.sub(bias),
                Mat3::identity(),
                Some(Vec3::splat(self.coefficients.bias.rest_w)),
            )
        } else if self.parameters.do_bias_estimation {
            let acc_rate = self.accel_rate.as_secs_f32();
            (
                Vec3::new(
                    -acc_earth.y / acc_rate + bias_lp.x
                        - r.m11 * bias.x
                        - r.m12 * bias.y
                        - r.m13 * bias.z,
                    acc_earth.x / acc_rate + bias_lp.y
                        - r.m21 * bias.x
                        - r.m22 * bias.y
                        - r.m23 * bias.z,
                    0.0,
                ),
                r,
                Some(Vec3::new(
                    self.coefficients.bias.motion_w,
                    self.coefficients.bias.motion_w,
                    self.coefficients.bias.vertical_w,
                )),
            )
        } else {
            (Vec3::zeros(), r, None)
        };

        if self.state.bias_p.m11 < self.coefficients.bias.p0 {
            self.state.bias_p.m11 += self.coefficients.bias.v;
        }
        if self.state.bias_p.m22 < self.coefficients.bias.p0 {
            self.state.bias_p.m22 += self.coefficients.bias.v;
        }
        if self.state.bias_p.m33 < self.coefficients.bias.p0 {
            self.state.bias_p.m33 += self.coefficients.bias.v;
        }

        if let Some(w) = w {
            let e = e.clamp_uniform(-bias_clip, bias_clip);

            let w_diag = Mat3::from_diagonal(w);
            let r_transpose = r.transpose();
            let r_p = r.mul_mat(self.state.bias_p);

            let regularization = 1e-9_f32;
            let w_r_p_r_t = w_diag.add(r_p.mul_mat(r_transpose));
            let w_r_p_r_t_inv = w_r_p_r_t
                .add(Mat3::identity().scale(regularization))
                .try_inverse()
                .or_else(|| {
                    w_r_p_r_t
                        .add(Mat3::identity().scale(regularization * 100.0))
                        .try_inverse()
                });
            let Some(w_r_p_r_t_inv) = w_r_p_r_t_inv else {
                return;
            };
            let k = self
                .state
                .bias_p
                .mul_mat(r_transpose)
                .mul_mat(w_r_p_r_t_inv);

            bias = bias.add(k.mul_vec(e));

            let i = Mat3::identity();
            let k_r = k.mul_mat(r);
            let i_minus_kr = i.sub(k_r);
            let p = self.state.bias_p;
            self.state.bias_p = i_minus_kr
                .mul_mat(p)
                .mul_mat(i_minus_kr.transpose())
                .add(k.mul_mat(w_diag).mul_mat(k.transpose()));

            self.state.bias = bias.clamp_uniform(-bias_clip, bias_clip);
        }
    }

    fn do_magnetometer_update(&mut self, mag: Vec3) {
        let mag_earth = self.orientation().mul_vec(mag);
        let mag_norm = mag_earth.norm();
        let mut mag_norm_dip = Vec2::new(mag_norm, -(mag_earth.z / mag_norm).asin());
        if self.parameters.magnetometer_current_tau > Duration::ZERO {
            mag_norm_dip = self
                .state
                .magnetometer_norm_dip_low_pass
                .filter(mag_norm_dip);
        }

        let mag_norm_th =
            self.parameters.magnetometer_norm_threshold * self.state.magnetometer_reference_norm;
        let mag_dip_th = self.parameters.magnetometer_dip_threshold.to_radians();

        if (mag_norm_dip.x - self.state.magnetometer_reference_norm).abs() < mag_norm_th
            && (mag_norm_dip.y - self.state.magnetometer_reference_dip).abs() < mag_dip_th
        {
            self.state.magnetometer_undisturbed_duration += self.mag_rate;
            if self.state.magnetometer_undisturbed_duration
                >= self.parameters.magnetometer_min_undisturbed_time
            {
                self.state.is_magnetometer_disturbed = false;
                self.state.magnetometer_reference_norm +=
                    self.coefficients.magnetometer_reference_k
                        * (mag_norm_dip.x - self.state.magnetometer_reference_norm);
                self.state.magnetometer_reference_dip += self.coefficients.magnetometer_reference_k
                    * (mag_norm_dip.y - self.state.magnetometer_reference_dip);
            }
        } else {
            self.state.magnetometer_undisturbed_duration = Duration::ZERO;
            self.state.is_magnetometer_disturbed = true;
        }

        let mag_candidate_norm_th =
            self.parameters.magnetometer_norm_threshold * self.state.magnetometer_candidate_norm;
        if (mag_norm_dip.x - self.state.magnetometer_candidate_norm).abs() < mag_candidate_norm_th
            && (mag_norm_dip.y - self.state.magnetometer_candidate_dip).abs() < mag_dip_th
        {
            if self.state.rest_gyro_low_pass.last_output.norm()
                >= self.parameters.magnetometer_new_min_gyro.to_radians()
            {
                self.state.magnetometer_candidate_duration += self.mag_rate;
            }
            self.state.magnetometer_candidate_norm += self.coefficients.magnetometer_reference_k
                * (mag_norm_dip.x - self.state.magnetometer_candidate_norm);
            self.state.magnetometer_candidate_dip += self.coefficients.magnetometer_reference_k
                * (mag_norm_dip.y - self.state.magnetometer_candidate_dip);

            if self.state.is_magnetometer_disturbed
                && (self.state.magnetometer_candidate_duration
                    >= self.parameters.magnetometer_new_time
                    || (self.state.magnetometer_reference_norm == 0.0
                        && self.state.magnetometer_candidate_duration
                            >= self.parameters.magnetometer_new_first_time))
            {
                self.state.magnetometer_reference_norm = self.state.magnetometer_candidate_norm;
                self.state.magnetometer_reference_dip = self.state.magnetometer_candidate_dip;
                self.state.is_magnetometer_disturbed = false;
                self.state.magnetometer_undisturbed_duration =
                    self.parameters.magnetometer_min_undisturbed_time;
            }
        } else {
            self.state.magnetometer_candidate_duration = Duration::ZERO;
            self.state.magnetometer_candidate_norm = mag_norm_dip.x;
            self.state.magnetometer_candidate_dip = mag_norm_dip.y;
        }
    }

    pub fn magnetometer_update(&mut self, mag: Vec3) {
        if mag.norm() <= f32::EPSILON {
            return;
        }

        let mag_earth = self.orientation().mul_vec(mag);

        if self.parameters.do_magnetometer_update {
            self.do_magnetometer_update(mag);
        }
        self.state.last_magnetometer_disagreement_angle =
            libm_atan2f(-mag_earth.y, mag_earth.x) - self.state.delta;
        if self.state.last_magnetometer_disagreement_angle > PI {
            self.state.last_magnetometer_disagreement_angle -= 2.0 * PI;
        } else if self.state.last_magnetometer_disagreement_angle < -PI {
            self.state.last_magnetometer_disagreement_angle += 2.0 * PI;
        }

        let mut k = self.coefficients.magnetometer_k;
        if self.parameters.do_magnetometer_update {
            if self.state.is_magnetometer_disturbed {
                if self.state.magnetometer_rejection_duration
                    <= self.parameters.magnetometer_max_rejection_time
                {
                    self.state.magnetometer_rejection_duration += self.mag_rate;
                    k = 0.0;
                } else {
                    k /= self.parameters.magnetometer_rejection_factor;
                }
            } else {
                let reduction =
                    self.parameters.magnetometer_rejection_factor * self.mag_rate.as_secs_f32();
                self.state.magnetometer_rejection_duration = Duration::from_secs_f32(
                    (self.state.magnetometer_rejection_duration.as_secs_f32() - reduction).max(0.0),
                );
            }
        }

        if self.state.magnetometer_k_init != 0.0 {
            if k < self.state.magnetometer_k_init {
                k = self.state.magnetometer_k_init;
            }
            self.state.magnetometer_k_init /= self.state.magnetometer_k_init + 1.0;
            if self.state.magnetometer_k_init * self.parameters.tau_magnetometer.as_secs_f32()
                < self.mag_rate.as_secs_f32()
            {
                self.state.magnetometer_k_init = 0.0;
            }
        }

        self.state.delta += k * self.state.last_magnetometer_disagreement_angle;
        self.state.last_magnetometer_correction_angular_rate =
            k * self.state.last_magnetometer_disagreement_angle / self.mag_rate.as_secs_f32();

        if self.state.delta > PI {
            self.state.delta -= 2.0 * PI;
        } else if self.state.delta < -PI {
            self.state.delta += 2.0 * PI;
        }
    }
}

// ============================================================================
// Pure-Rust `msun` / `libm` 0.2.16 `f32` helpers (for 0-ULP Regime B parity)
// ============================================================================

#[inline]
fn k_sinf(x: f64) -> f32 {
    const S1: f64 = -0.166666666416265235595;
    const S2: f64 = 0.0083333293858894631756;
    const S3: f64 = -0.000198393348360966317347;
    const S4: f64 = 0.0000027183114939898219064;
    let z = x * x;
    let w = z * z;
    let r = S3 + z * S4;
    let s = z * x;
    ((x + s * (S1 + z * S2)) + s * w * r) as f32
}

#[inline]
fn k_cosf(x: f64) -> f32 {
    const C0: f64 = -0.499999997251031003120;
    const C1: f64 = 0.0416666233237390631894;
    const C2: f64 = -0.00138867637746099294692;
    const C3: f64 = 0.0000243904487962774090654;
    let z = x * x;
    let w = z * z;
    let r = C2 + z * C3;
    (((1.0 + z * C0) + w * C1) + (w * z) * r) as f32
}

/// Pure-Rust `sinf` matching `libm` 0.2.16 (FreeBSD/SunPro `s_sinf.c`).
#[inline]
fn libm_sinf(x: f32) -> f32 {
    use core::f64::consts::FRAC_PI_2;
    const S1_PIO2: f64 = FRAC_PI_2;
    const S2_PIO2: f64 = 2.0 * FRAC_PI_2;
    const S3_PIO2: f64 = 3.0 * FRAC_PI_2;
    const S4_PIO2: f64 = 4.0 * FRAC_PI_2;

    let x64 = x as f64;
    let mut ix = x.to_bits();
    let sign = (ix >> 31) != 0;
    ix &= 0x7fff_ffff;

    if ix <= 0x3f49_0fda {
        if ix < 0x3980_0000 {
            return x;
        }
        return k_sinf(x64);
    }
    if ix <= 0x407b_53d1 {
        if ix <= 0x4016_cbe3 {
            return if sign {
                -k_cosf(x64 + S1_PIO2)
            } else {
                k_cosf(x64 - S1_PIO2)
            };
        }
        return k_sinf(if sign {
            -(x64 + S2_PIO2)
        } else {
            -(x64 - S2_PIO2)
        });
    }
    if ix <= 0x40e2_31d5 {
        if ix <= 0x40af_eddf {
            return if sign {
                k_cosf(x64 + S3_PIO2)
            } else {
                -k_cosf(x64 - S3_PIO2)
            };
        }
        return k_sinf(if sign { x64 + S4_PIO2 } else { x64 - S4_PIO2 });
    }
    x.sin()
}

/// Pure-Rust `cosf` matching `libm` 0.2.16 (FreeBSD/SunPro `s_cosf.c`).
#[inline]
fn libm_cosf(x: f32) -> f32 {
    use core::f64::consts::FRAC_PI_2;
    const C1_PIO2: f64 = FRAC_PI_2;
    const C2_PIO2: f64 = 2.0 * FRAC_PI_2;
    const C3_PIO2: f64 = 3.0 * FRAC_PI_2;
    const C4_PIO2: f64 = 4.0 * FRAC_PI_2;

    let x64 = x as f64;
    let mut ix = x.to_bits();
    let sign = (ix >> 31) != 0;
    ix &= 0x7fff_ffff;

    if ix <= 0x3f49_0fda {
        if ix < 0x3980_0000 {
            return 1.0;
        }
        return k_cosf(x64);
    }
    if ix <= 0x407b_53d1 {
        if ix > 0x4016_cbe3 {
            return -k_cosf(if sign { x64 + C2_PIO2 } else { x64 - C2_PIO2 });
        } else if sign {
            return k_sinf(x64 + C1_PIO2);
        } else {
            return k_sinf(C1_PIO2 - x64);
        }
    }
    if ix <= 0x40e2_31d5 {
        if ix > 0x40af_eddf {
            return k_cosf(if sign { x64 + C4_PIO2 } else { x64 - C4_PIO2 });
        } else if sign {
            return k_sinf(-x64 - C3_PIO2);
        } else {
            return k_sinf(x64 - C3_PIO2);
        }
    }
    x.cos()
}

/// Pure-Rust `atanf` matching `libm` 0.2.16 (FreeBSD/SunPro `s_atanf.c`).
#[inline]
fn libm_atanf(mut x: f32) -> f32 {
    const ATAN_HI: [f32; 4] = [
        4.6364760399e-01,
        7.8539812565e-01,
        9.8279368877e-01,
        1.5707962513e+00,
    ];
    const ATAN_LO: [f32; 4] = [
        5.0121582440e-09,
        3.7748947079e-08,
        3.4473217170e-08,
        7.5497894159e-08,
    ];
    const A_T: [f32; 5] = [
        3.3333328366e-01,
        -1.9999158382e-01,
        1.4253635705e-01,
        -1.0648017377e-01,
        6.1687607318e-02,
    ];

    let x1p_120 = f32::from_bits(0x0380_0000);
    let mut ix = x.to_bits();
    let sign = (ix >> 31) != 0;
    ix &= 0x7fff_ffff;

    if ix >= 0x4c80_0000 {
        if x.is_nan() {
            return x;
        }
        let z = ATAN_HI[3] + x1p_120;
        return if sign { -z } else { z };
    }
    let id = if ix < 0x3ee0_0000 {
        if ix < 0x3980_0000 {
            if ix < 0x0080_0000 {
                let _ = core::hint::black_box(x * x);
            }
            return x;
        }
        -1
    } else {
        x = x.abs();
        if ix < 0x3f98_0000 {
            if ix < 0x3f30_0000 {
                x = (2.0 * x - 1.0) / (2.0 + x);
                0
            } else {
                x = (x - 1.0) / (x + 1.0);
                1
            }
        } else if ix < 0x401c_0000 {
            x = (x - 1.5) / (1.0 + 1.5 * x);
            2
        } else {
            x = -1.0 / x;
            3
        }
    };
    let z = x * x;
    let w = z * z;
    let s1 = z * (A_T[0] + w * (A_T[2] + w * A_T[4]));
    let s2 = w * (A_T[1] + w * A_T[3]);
    if id < 0 {
        return x - x * (s1 + s2);
    }
    let id = id as usize;
    let z = ATAN_HI[id] - ((x * (s1 + s2) - ATAN_LO[id]) - x);
    if sign { -z } else { z }
}

/// Pure-Rust `atan2f` matching `libm` 0.2.16 (FreeBSD/SunPro `e_atan2f.c`).
#[inline]
fn libm_atan2f(y: f32, x: f32) -> f32 {
    const MSUN_PI: f32 = 3.1415927410e+00;
    const PI_LO: f32 = -8.7422776573e-08;

    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    let mut ix = x.to_bits();
    let mut iy = y.to_bits();

    if ix == 0x3f80_0000 {
        return libm_atanf(y);
    }
    let m = ((iy >> 31) & 1) | ((ix >> 30) & 2);
    ix &= 0x7fff_ffff;
    iy &= 0x7fff_ffff;

    if iy == 0 {
        return match m {
            0 | 1 => y,
            2 => MSUN_PI,
            _ => -MSUN_PI,
        };
    }
    if ix == 0 {
        return if m & 1 != 0 {
            -MSUN_PI / 2.0
        } else {
            MSUN_PI / 2.0
        };
    }
    if ix == 0x7f80_0000 {
        return if iy == 0x7f80_0000 {
            match m {
                0 => MSUN_PI / 4.0,
                1 => -MSUN_PI / 4.0,
                2 => 3.0 * MSUN_PI / 4.0,
                _ => -3.0 * MSUN_PI / 4.0,
            }
        } else {
            match m {
                0 => 0.0,
                1 => -0.0,
                2 => MSUN_PI,
                _ => -MSUN_PI,
            }
        };
    }
    if (ix + (26 << 23) < iy) || (iy == 0x7f80_0000) {
        return if m & 1 != 0 {
            -MSUN_PI / 2.0
        } else {
            MSUN_PI / 2.0
        };
    }

    let z = if (m & 2 != 0) && (iy + (26 << 23) < ix) {
        0.0
    } else {
        libm_atanf((y / x).abs())
    };
    match m {
        0 => z,
        1 => -z,
        2 => MSUN_PI - (z - PI_LO),
        _ => (z - PI_LO) - MSUN_PI,
    }
}

// ============================================================================
// Slice-based batch entry points matching `oracle/manifest.json`
// ============================================================================

/// Fused shared-polynomial `(sinf(x), cosf(x))` for `x >= 0` (`0 ULP` vs `libm` 0.2.16).
#[inline(always)]
fn libm_sincosf_pos_fast(x: f32) -> (f32, f32) {
    let ix = x.to_bits() & 0x7fff_ffff;
    if ix <= 0x3f49_0fda {
        if ix < 0x3980_0000 {
            return (x, 1.0);
        }
        const S1: f64 = -0.166666666416265235595;
        const S2: f64 = 0.0083333293858894631756;
        const S3: f64 = -0.000198393348360966317347;
        const S4: f64 = 0.0000027183114939898219064;
        const C0: f64 = -0.499999997251031003120;
        const C1: f64 = 0.0416666233237390631894;
        const C2: f64 = -0.00138867637746099294692;
        const C3: f64 = 0.0000243904487962774090654;
        let x64 = x as f64;
        let z = x64 * x64;
        let w = z * z;
        let sr = S3 + z * S4;
        let ss = z * x64;
        let sv = ((x64 + ss * (S1 + z * S2)) + ss * w * sr) as f32;
        let cr = C2 + z * C3;
        let cv = (((1.0 + z * C0) + w * C1) + (w * z) * cr) as f32;
        return (sv, cv);
    }
    (libm_sinf(x), libm_cosf(x))
}

#[inline]
pub fn run_mahony_6d_batch(inputs: &[f32], out: &mut [f32]) {
    assert!(inputs.len().is_multiple_of(INPUT_STRIDE));
    let frames = inputs.len() / INPUT_STRIDE;
    assert_eq!(out.len(), frames * MAHONY_STRIDE);

    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust {
            let dt = Duration::from_millis(SAMPLE_PERIOD_MS).as_secs_f32();
            let p = MahonyParams::default();
            crate::rattle_bridge::mahony_6d_batch(mode, inputs, out, frames, dt, p.kp, p.ki);
            return;
        }
    }

    let mut filter = Mahony::new(
        Duration::from_millis(SAMPLE_PERIOD_MS),
        MahonyParams::default(),
    );
    for (inp, dst) in inputs
        .chunks_exact(INPUT_STRIDE)
        .zip(out.chunks_exact_mut(MAHONY_STRIDE))
    {
        let g = Vec3::new(inp[0], inp[1], inp[2]);
        let a = Vec3::new(inp[3], inp[4], inp[5]);
        let q = filter.update_imu(g, a).as_quat();
        let b = filter.bias;
        dst[0] = q.w;
        dst[1] = q.x;
        dst[2] = q.y;
        dst[3] = q.z;
        dst[4] = b.x;
        dst[5] = b.y;
        dst[6] = b.z;
    }
}

pub fn run_mahony_9d_batch(inputs: &[f32], out: &mut [f32]) {
    assert!(inputs.len().is_multiple_of(INPUT_STRIDE));
    let frames = inputs.len() / INPUT_STRIDE;
    assert_eq!(out.len(), frames * MAHONY_STRIDE);

    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust {
            let dt = Duration::from_millis(SAMPLE_PERIOD_MS).as_secs_f32();
            let p = MahonyParams::default();
            crate::rattle_bridge::mahony_9d_batch(mode, inputs, out, frames, dt, p.kp, p.ki);
            return;
        }
    }

    let mut filter = Mahony::new(
        Duration::from_millis(SAMPLE_PERIOD_MS),
        MahonyParams::default(),
    );
    for (inp, dst) in inputs
        .chunks_exact(INPUT_STRIDE)
        .zip(out.chunks_exact_mut(MAHONY_STRIDE))
    {
        let g = Vec3::new(inp[0], inp[1], inp[2]);
        let a = Vec3::new(inp[3], inp[4], inp[5]);
        let m = Vec3::new(inp[6], inp[7], inp[8]);
        let q = filter.update(g, a, m).as_quat();
        let b = filter.bias;
        dst[0] = q.w;
        dst[1] = q.x;
        dst[2] = q.y;
        dst[3] = q.z;
        dst[4] = b.x;
        dst[5] = b.y;
        dst[6] = b.z;
    }
}

pub fn run_madgwick_6d_batch(inputs: &[f32], out: &mut [f32]) {
    assert!(inputs.len().is_multiple_of(INPUT_STRIDE));
    let frames = inputs.len() / INPUT_STRIDE;
    assert_eq!(out.len(), frames * MADGWICK_STRIDE);

    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust {
            let dt = Duration::from_millis(SAMPLE_PERIOD_MS).as_secs_f32();
            let p = MadgwickParams::default();
            crate::rattle_bridge::madgwick_6d_batch(mode, inputs, out, frames, dt, p.beta);
            return;
        }
    }

    let mut filter = Madgwick::new(
        Duration::from_millis(SAMPLE_PERIOD_MS),
        MadgwickParams::default(),
    );
    for (inp, dst) in inputs
        .chunks_exact(INPUT_STRIDE)
        .zip(out.chunks_exact_mut(MADGWICK_STRIDE))
    {
        let g = Vec3::new(inp[0], inp[1], inp[2]);
        let a = Vec3::new(inp[3], inp[4], inp[5]);
        let q = filter.update_imu(g, a).as_quat();
        dst[0] = q.w;
        dst[1] = q.x;
        dst[2] = q.y;
        dst[3] = q.z;
    }
}

pub fn run_madgwick_9d_batch(inputs: &[f32], out: &mut [f32]) {
    assert!(inputs.len().is_multiple_of(INPUT_STRIDE));
    let frames = inputs.len() / INPUT_STRIDE;
    assert_eq!(out.len(), frames * MADGWICK_STRIDE);

    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust {
            let dt = Duration::from_millis(SAMPLE_PERIOD_MS).as_secs_f32();
            let p = MadgwickParams::default();
            crate::rattle_bridge::madgwick_9d_batch(mode, inputs, out, frames, dt, p.beta);
            return;
        }
    }

    let mut filter = Madgwick::new(
        Duration::from_millis(SAMPLE_PERIOD_MS),
        MadgwickParams::default(),
    );
    for (inp, dst) in inputs
        .chunks_exact(INPUT_STRIDE)
        .zip(out.chunks_exact_mut(MADGWICK_STRIDE))
    {
        let g = Vec3::new(inp[0], inp[1], inp[2]);
        let a = Vec3::new(inp[3], inp[4], inp[5]);
        let m = Vec3::new(inp[6], inp[7], inp[8]);
        let q = filter.update(g, a, m).as_quat();
        dst[0] = q.w;
        dst[1] = q.x;
        dst[2] = q.y;
        dst[3] = q.z;
    }
}

pub fn run_vqf_6d_batch(inputs: &[f32], out: &mut [f32]) {
    assert!(inputs.len().is_multiple_of(INPUT_STRIDE));
    let frames = inputs.len() / INPUT_STRIDE;
    assert_eq!(out.len(), frames * VQF_STRIDE);

    let mut filter = Vqf::new(
        Duration::from_millis(SAMPLE_PERIOD_MS),
        VqfParams::default(),
    );
    for (inp, dst) in inputs
        .chunks_exact(INPUT_STRIDE)
        .zip(out.chunks_exact_mut(VQF_STRIDE))
    {
        let g = Vec3::new(inp[0], inp[1], inp[2]);
        let a = Vec3::new(inp[3], inp[4], inp[5]);
        let q = filter.update_imu(g, a).as_quat();
        let b = filter.state.bias;
        dst[0] = q.w;
        dst[1] = q.x;
        dst[2] = q.y;
        dst[3] = q.z;
        dst[4] = b.x;
        dst[5] = b.y;
        dst[6] = b.z;
        dst[7] = filter.state.delta;
        dst[8] = if filter.is_rest_phase() { 1.0 } else { 0.0 };
        dst[9] = if filter.state.is_magnetometer_disturbed {
            1.0
        } else {
            0.0
        };
    }
}

pub fn run_vqf_9d_batch(inputs: &[f32], out: &mut [f32]) {
    assert!(inputs.len().is_multiple_of(INPUT_STRIDE));
    let frames = inputs.len() / INPUT_STRIDE;
    assert_eq!(out.len(), frames * VQF_STRIDE);

    let mut filter = Vqf::new(
        Duration::from_millis(SAMPLE_PERIOD_MS),
        VqfParams::default(),
    );
    for (inp, dst) in inputs
        .chunks_exact(INPUT_STRIDE)
        .zip(out.chunks_exact_mut(VQF_STRIDE))
    {
        let g = Vec3::new(inp[0], inp[1], inp[2]);
        let a = Vec3::new(inp[3], inp[4], inp[5]);
        let m = Vec3::new(inp[6], inp[7], inp[8]);
        let q = filter.update(g, a, m).as_quat();
        let b = filter.state.bias;
        dst[0] = q.w;
        dst[1] = q.x;
        dst[2] = q.y;
        dst[3] = q.z;
        dst[4] = b.x;
        dst[5] = b.y;
        dst[6] = b.z;
        dst[7] = filter.state.delta;
        dst[8] = if filter.is_rest_phase() { 1.0 } else { 0.0 };
        dst[9] = if filter.state.is_magnetometer_disturbed {
            1.0
        } else {
            0.0
        };
    }
}
