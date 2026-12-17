#![allow(unsafe_op_in_unsafe_fn, dead_code)]
use std::cell::UnsafeCell;
use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    BF16 = 30,
    MXFP4 = 39,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            6 => Some(Self::Q5_0),
            8 => Some(Self::Q8_0),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            30 => Some(Self::BF16),
            39 => Some(Self::MXFP4),
            _ => None,
        }
    }

    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q5_0 | Self::Q8_0 | Self::MXFP4 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    #[inline]
    pub const fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q5_0 => 22,
            Self::Q8_0 => 34,
            Self::MXFP4 => 17,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    #[inline]
    pub const fn row_bytes(self, ne0: usize) -> usize {
        (ne0 / self.block_size()) * self.type_size()
    }

    #[inline]
    pub const fn uses_q8_1_gpu(self) -> bool {
        matches!(
            self,
            Self::Q4_0 | Self::Q5_0 | Self::Q8_0 | Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K
        )
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q5_0 => "Q5_0",
            Self::Q8_0 => "Q8_0",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::BF16 => "BF16",
            Self::MXFP4 => "MXFP4",
        }
    }
}

pub const KVALUES_MXFP4: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
];

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal fp16
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 112;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
pub fn e8m0_to_f32_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        ((x - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

#[inline(always)]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline(always)]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline(always)]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Exact FP32 reference dequantizer for a single row of length `k`
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    let k = dst.len();
    match ty {
        GgmlType::F32 => {
            for (i, out) in dst.iter_mut().enumerate() {
                *out = f32::from_le_bytes([
                    src[i * 4],
                    src[i * 4 + 1],
                    src[i * 4 + 2],
                    src[i * 4 + 3],
                ]);
            }
        }
        GgmlType::F16 => {
            for (i, out) in dst.iter_mut().enumerate() {
                *out = f16_to_f32(read_u16_le(src, i * 2));
            }
        }
        GgmlType::BF16 => {
            for (i, out) in dst.iter_mut().enumerate() {
                *out = bf16_to_f32(read_u16_le(src, i * 2));
            }
        }
        GgmlType::Q4_0 => {
            let nb = k / 32;
            for b in 0..nb {
                let blk = &src[b * 18..(b + 1) * 18];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[2 + j];
                    out[j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                    out[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q5_0 => {
            let nb = k / 32;
            for b in 0..nb {
                let blk = &src[b * 22..(b + 1) * 22];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let qh = read_u32_le(blk, 2);
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[6 + j];
                    let xh0 = (((qh >> j) & 1) << 4) as u8;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                    let x0 = ((byte & 0x0F) | xh0) as i32 - 16;
                    let x1 = ((byte >> 4) | xh1) as i32 - 16;
                    out[j] = x0 as f32 * d;
                    out[j + 16] = x1 as f32 * d;
                }
            }
        }
        GgmlType::Q8_0 => {
            let nb = k / 32;
            for b in 0..nb {
                let blk = &src[b * 34..(b + 1) * 34];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    out[j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::MXFP4 => {
            let nb = k / 32;
            for b in 0..nb {
                let blk = &src[b * 17..(b + 1) * 17];
                let d = e8m0_to_f32_half(blk[0]);
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[1 + j];
                    out[j] = KVALUES_MXFP4[(byte & 0x0F) as usize] as f32 * d;
                    out[j + 16] = KVALUES_MXFP4[(byte >> 4) as usize] as f32 * d;
                }
            }
        }
        GgmlType::Q2K => {
            let nb = k / 256;
            for b in 0..nb {
                let blk = &src[b * 84..(b + 1) * 84];
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_to_f32(read_u16_le(blk, 80));
                let dmin = f16_to_f32(read_u16_le(blk, 82));
                let out = &mut dst[b * 256..(b + 1) * 256];
                let mut is = 0usize;
                let mut y = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0F) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16 {
                            out[y] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                            y += 1;
                        }
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0F) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16 {
                            out[y] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                            y += 1;
                        }
                    }
                }
            }
        }
        GgmlType::Q3K => {
            let nb = k / 256;
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0f0f_0f0f;
            for b in 0..nb {
                let blk = &src[b * 110..(b + 1) * 110];
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let sc_raw = &blk[96..108];
                let d_all = f16_to_f32(read_u16_le(blk, 108));

                let a0 = read_u32_le(sc_raw, 0);
                let a1 = read_u32_le(sc_raw, 4);
                let tmp = read_u32_le(sc_raw, 8);
                let u = [
                    (a0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4),
                    (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
                    ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
                    ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
                ];
                let mut sc = [0u8; 16];
                for i in 0..4 {
                    sc[i * 4..(i + 1) * 4].copy_from_slice(&u[i].to_le_bytes());
                }

                let out = &mut dst[b * 256..(b + 1) * 256];
                let mut is = 0usize;
                let mut m: u8 = 1;
                let mut y = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let dl = d_all * (sc[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[l] >> shift) & 3) as i32
                                - if (hmask[l] & m) != 0 { 0 } else { 4 };
                            out[y] = dl * qv as f32;
                            y += 1;
                        }
                        let dl = d_all * (sc[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[l + 16] >> shift) & 3) as i32
                                - if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                            out[y] = dl * qv as f32;
                            y += 1;
                        }
                        m = m.wrapping_shl(1);
                    }
                }
            }
        }
        GgmlType::Q4K => {
            let nb = k / 256;
            for b in 0..nb {
                let blk = &src[b * 144..(b + 1) * 144];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let dmin = f16_to_f32(read_u16_le(blk, 2));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let out = &mut dst[b * 256..(b + 1) * 256];
                let mut is = 0usize;
                let mut y = 0usize;
                for chunk in 0..4 {
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    for l in 0..32 {
                        out[y + l] = d1 * (q[l] & 0x0F) as f32 - min1;
                    }
                    for l in 0..32 {
                        out[y + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                    y += 64;
                    is += 2;
                }
            }
        }
        GgmlType::Q5K => {
            let nb = k / 256;
            for b in 0..nb {
                let blk = &src[b * 176..(b + 1) * 176];
                let d = f16_to_f32(read_u16_le(blk, 0));
                let dmin = f16_to_f32(read_u16_le(blk, 2));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let out = &mut dst[b * 256..(b + 1) * 256];
                let mut is = 0usize;
                let mut y = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for chunk in 0..4 {
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    for l in 0..32 {
                        let h = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        out[y + l] = d1 * ((q[l] & 0x0F) + h) as f32 - min1;
                    }
                    for l in 0..32 {
                        let h = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[y + 32 + l] = d2 * ((q[l] >> 4) + h) as f32 - min2;
                    }
                    y += 64;
                    is += 2;
                    u1 = u1.wrapping_shl(2);
                    u2 = u2.wrapping_shl(2);
                }
            }
        }
        GgmlType::Q6K => {
            let nb = k / 256;
            for b in 0..nb {
                let blk = &src[b * 210..(b + 1) * 210];
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_to_f32(read_u16_le(blk, 208));
                let out = &mut dst[b * 256..(b + 1) * 256];
                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    let base = half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        out[base + l + 0] = d * (sc[is + 0] as i8) as f32 * q1 as f32;
                        out[base + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        out[base + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        out[base + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Quantized CPU activation (Q8_1-style per 32-element block) for fast integer
// AVX2 / AVX-512 VNNI dot products (direct RAM-resident MoE expert execution!)
// ============================================================================
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct CpuQ8Block {
    pub qs: [i8; 32], // offset 0 -> guaranteed 32-byte aligned for YMM loads!
    pub d: f32,
    pub s: f32,      // d * sum(qs[0..32])
    pub s0: f32,     // d * sum(qs[0..16])
    pub s1: f32,     // d * sum(qs[16..32])
}

pub fn quantize_f32_to_cpu_q8(x: &[f32], out: &mut Vec<CpuQ8Block>) {
    let nb = x.len() / 32;
    out.clear();
    out.reserve(nb);
    for b in 0..nb {
        let xs = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in xs {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let mut qs = [0i8; 32];
        let mut sum0 = 0i32;
        let mut sum1 = 0i32;
        for i in 0..16 {
            let q = (xs[i] * id).round().clamp(-127.0, 127.0) as i8;
            qs[i] = q;
            sum0 += q as i32;
        }
        for i in 16..32 {
            let q = (xs[i] * id).round().clamp(-127.0, 127.0) as i8;
            qs[i] = q;
            sum1 += q as i32;
        }
        out.push(CpuQ8Block {
            d,
            s: d * (sum0 + sum1) as f32,
            s0: d * sum0 as f32,
            s1: d * sum1 as f32,
            qs,
        });
    }
}

// AVX2 helper: dot product of 16 unsigned bytes [0..255] with 16 signed bytes [-127..127]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_u8_i8_16_avx2(u: std::arch::x86_64::__m128i, s: std::arch::x86_64::__m128i) -> i32 {
    use std::arch::x86_64::*;
    let p = _mm_maddubs_epi16(u, s);
    let p32 = _mm_madd_epi16(p, _mm_set1_epi16(1));
    let hi = _mm_srli_si128::<8>(p32);
    let s1 = _mm_add_epi32(p32, hi);
    let s2 = _mm_add_epi32(s1, _mm_srli_si128::<4>(s1));
    _mm_cvtsi128_si32(s2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_u8_i8_32_avx2(u: std::arch::x86_64::__m256i, s: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let p = _mm256_maddubs_epi16(u, s);
    let p32 = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
    let lo = _mm256_castsi256_si128(p32);
    let hi = _mm256_extracti128_si256::<1>(p32);
    let sum = _mm_add_epi32(lo, hi);
    let sum = _mm_add_epi32(sum, _mm_srli_si128::<8>(sum));
    let sum = _mm_add_epi32(sum, _mm_srli_si128::<4>(sum));
    _mm_cvtsi128_si32(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q4_0_avx2(w_row: &[u8], x_q8: &[CpuQ8Block]) -> f32 {
    use std::arch::x86_64::*;
    let nb = x_q8.len();
    let mask = _mm_set1_epi8(0x0F);
    let mut acc = 0.0f32;
    let mut ptr = w_row.as_ptr();
    for b in 0..nb {
        let d_bits = (ptr as *const u16).read_unaligned();
        let wd = f16_to_f32(d_bits);
        let qbytes = _mm_loadu_si128(ptr.add(2) as *const __m128i);
        let lo = _mm_and_si128(qbytes, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qbytes), mask);
        let xq = &x_q8[b];
        let x0 = _mm_load_si128(xq.qs.as_ptr() as *const __m128i);
        let x1 = _mm_load_si128(xq.qs.as_ptr().add(16) as *const __m128i);
        let p0 = _mm_maddubs_epi16(lo, x0);
        let p1 = _mm_maddubs_epi16(hi, x1);
        let p = _mm_add_epi16(p0, p1);
        let p32 = _mm_madd_epi16(p, _mm_set1_epi16(1));
        let s1 = _mm_add_epi32(p32, _mm_srli_si128::<8>(p32));
        let s2 = _mm_add_epi32(s1, _mm_srli_si128::<4>(s1));
        let sumi = _mm_cvtsi128_si32(s2);
        acc += wd * (xq.d * sumi as f32 - 8.0 * xq.s);
        ptr = ptr.add(18);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q4_k_avx2(w_row: &[u8], x_q8: &[CpuQ8Block]) -> f32 {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let mut acc = 0.0f32;
    for b in 0..nb_k {
        let blk = &w_row[b * 144..(b + 1) * 144];
        let d = f16_to_f32(read_u16_le(blk, 0));
        let dmin = f16_to_f32(read_u16_le(blk, 2));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut is = 0usize;
        for chunk in 0..4 {
            let qv = _mm256_loadu_si256(qs.as_ptr().add(chunk * 32) as *const __m256i);
            let lo = _mm256_and_si256(qv, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask);
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let x0 = &x_q8[b * 8 + is];
            let x1 = &x_q8[b * 8 + is + 1];
            let xv0 = _mm256_load_si256(x0.qs.as_ptr() as *const __m256i);
            let xv1 = _mm256_load_si256(x1.qs.as_ptr() as *const __m256i);
            let s0 = dot_u8_i8_32_avx2(lo, xv0);
            let s1 = dot_u8_i8_32_avx2(hi, xv1);
            acc += d * sc1 as f32 * x0.d * s0 as f32 - dmin * m1 as f32 * x0.s;
            acc += d * sc2 as f32 * x1.d * s1 as f32 - dmin * m2 as f32 * x1.s;
            is += 2;
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q2_k_avx2(w_row: &[u8], x_q8: &[CpuQ8Block]) -> f32 {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    let mask = _mm_set1_epi8(0x03);
    let mut acc = 0.0f32;
    for b in 0..nb_k {
        let blk = &w_row[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(read_u16_le(blk, 80));
        let dmin = f16_to_f32(read_u16_le(blk, 82));
        let mut is = 0usize;
        for half in 0..2 {
            let q0_raw = _mm_loadu_si128(qs.as_ptr().add(half * 32) as *const __m128i);
            let q1_raw = _mm_loadu_si128(qs.as_ptr().add(half * 32 + 16) as *const __m128i);
            let mut q0 = q0_raw;
            let mut q1 = q1_raw;
            for j in 0..4 {
                let xq = &x_q8[b * 8 + half * 4 + j];
                let x0 = _mm_load_si128(xq.qs.as_ptr() as *const __m128i);
                let x1 = _mm_load_si128(xq.qs.as_ptr().add(16) as *const __m128i);
                let u0 = _mm_and_si128(q0, mask);
                let u1 = _mm_and_si128(q1, mask);
                let s0 = dot_u8_i8_16_avx2(u0, x0);
                let s1 = dot_u8_i8_16_avx2(u1, x1);
                let sc0 = scales[is];
                let sc1 = scales[is + 1];
                is += 2;
                acc += d * (sc0 & 0x0F) as f32 * xq.d * s0 as f32 - dmin * (sc0 >> 4) as f32 * xq.s0;
                acc += d * (sc1 & 0x0F) as f32 * xq.d * s1 as f32 - dmin * (sc1 >> 4) as f32 * xq.s1;
                q0 = _mm_srli_epi16::<2>(q0);
                q1 = _mm_srli_epi16::<2>(q1);
            }
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q3_k_avx2(w_row: &[u8], x_q8: &[CpuQ8Block]) -> f32 {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let mask3 = _mm_set1_epi8(0x03);
    let four = _mm_set1_epi8(4);
    let mut acc = 0.0f32;
    for b in 0..nb_k {
        let blk = &w_row[b * 110..(b + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc_raw = &blk[96..108];
        let d_all = f16_to_f32(read_u16_le(blk, 108));

        let a0 = read_u32_le(sc_raw, 0);
        let a1 = read_u32_le(sc_raw, 4);
        let tmp = read_u32_le(sc_raw, 8);
        let u = [
            (a0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4),
            (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
            ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
            ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
        ];
        let mut sc = [0u8; 16];
        for i in 0..4 {
            sc[i * 4..(i + 1) * 4].copy_from_slice(&u[i].to_le_bytes());
        }

        let hm0 = _mm_loadu_si128(hmask.as_ptr() as *const __m128i);
        let hm1 = _mm_loadu_si128(hmask.as_ptr().add(16) as *const __m128i);
        let mut is = 0usize;
        let mut m_bit = 1i8;
        for half in 0..2 {
            let mut q0 = _mm_loadu_si128(qs.as_ptr().add(half * 32) as *const __m128i);
            let mut q1 = _mm_loadu_si128(qs.as_ptr().add(half * 32 + 16) as *const __m128i);
            for j in 0..4 {
                let mb = _mm_set1_epi8(m_bit);
                // high bit is 4 when (hm & m_bit) != 0, 0 otherwise -> unsigned value in [0..7], then subtract 4*s
                let hb0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(hm0, mb), _mm_setzero_si128()), four);
                let hb1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(hm1, mb), _mm_setzero_si128()), four);
                let u0 = _mm_or_si128(_mm_and_si128(q0, mask3), hb0);
                let u1 = _mm_or_si128(_mm_and_si128(q1, mask3), hb1);

                let xq = &x_q8[b * 8 + half * 4 + j];
                let x0 = _mm_load_si128(xq.qs.as_ptr() as *const __m128i);
                let x1 = _mm_load_si128(xq.qs.as_ptr().add(16) as *const __m128i);
                let s0 = dot_u8_i8_16_avx2(u0, x0);
                let s1 = dot_u8_i8_16_avx2(u1, x1);
                let dl0 = d_all * (sc[is] as i32 - 32) as f32;
                let dl1 = d_all * (sc[is + 1] as i32 - 32) as f32;
                is += 2;
                acc += dl0 * (xq.d * s0 as f32 - 4.0 * xq.s0);
                acc += dl1 * (xq.d * s1 as f32 - 4.0 * xq.s1);
                q0 = _mm_srli_epi16::<2>(q0);
                q1 = _mm_srli_epi16::<2>(q1);
                m_bit = m_bit.wrapping_shl(1);
            }
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q6_k_avx2(w_row: &[u8], x_q8: &[CpuQ8Block]) -> f32 {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    let mask_lo = _mm_set1_epi8(0x0F);
    let mask_2 = _mm_set1_epi8(0x03);
    let mut acc = 0.0f32;
    for b in 0..nb_k {
        let blk = &w_row[b * 210..(b + 1) * 210];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = f16_to_f32(read_u16_le(blk, 208));
        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let ql0a = _mm_loadu_si128(ql.as_ptr() as *const __m128i);
            let ql0b = _mm_loadu_si128(ql.as_ptr().add(16) as *const __m128i);
            let ql1a = _mm_loadu_si128(ql.as_ptr().add(32) as *const __m128i);
            let ql1b = _mm_loadu_si128(ql.as_ptr().add(48) as *const __m128i);
            let qha = _mm_loadu_si128(qh.as_ptr() as *const __m128i);
            let qhb = _mm_loadu_si128(qh.as_ptr().add(16) as *const __m128i);

            // 4 parts of 32 elements each; value = unsigned u in [0..63] minus 32
            let parts = [
                (
                    _mm_or_si128(_mm_and_si128(ql0a, mask_lo), _mm_slli_epi16::<4>(_mm_and_si128(qha, mask_2))),
                    _mm_or_si128(_mm_and_si128(ql0b, mask_lo), _mm_slli_epi16::<4>(_mm_and_si128(qhb, mask_2))),
                ),
                (
                    _mm_or_si128(_mm_and_si128(ql1a, mask_lo), _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<2>(qha), mask_2))),
                    _mm_or_si128(_mm_and_si128(ql1b, mask_lo), _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<2>(qhb), mask_2))),
                ),
                (
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(ql0a), mask_lo), _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<4>(qha), mask_2))),
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(ql0b), mask_lo), _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<4>(qhb), mask_2))),
                ),
                (
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(ql1a), mask_lo), _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<6>(qha), mask_2))),
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(ql1b), mask_lo), _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<6>(qhb), mask_2))),
                ),
            ];
            for p in 0..4 {
                let xq = &x_q8[b * 8 + half * 4 + p];
                let x0 = _mm_load_si128(xq.qs.as_ptr() as *const __m128i);
                let x1 = _mm_load_si128(xq.qs.as_ptr().add(16) as *const __m128i);
                let s0 = dot_u8_i8_16_avx2(parts[p].0, x0);
                let s1 = dot_u8_i8_16_avx2(parts[p].1, x1);
                let sc0 = (sc[p * 2] as i8) as f32;
                let sc1 = (sc[p * 2 + 1] as i8) as f32;
                acc += d * sc0 * (xq.d * s0 as f32 - 32.0 * xq.s0);
                acc += d * sc1 * (xq.d * s1 as f32 - 32.0 * xq.s1);
            }
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_mxfp4_avx2(w_row: &[u8], x_q8: &[CpuQ8Block]) -> f32 {
    use std::arch::x86_64::*;
    let nb = x_q8.len();
    // LUT shifted by +12 so all entries are unsigned [0..24] for maddubs_epi16!
    // Actual values = lut_u8 - 12 => dot = d * (x.d * sumi - 12 * x.s)
    let lut = _mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0,
    );
    let mask = _mm_set1_epi8(0x0F);
    let mut acc = 0.0f32;
    let mut ptr = w_row.as_ptr();
    for b in 0..nb {
        let d = e8m0_to_f32_half(*ptr);
        let qbytes = _mm_loadu_si128(ptr.add(1) as *const __m128i);
        let lo = _mm_shuffle_epi8(lut, _mm_and_si128(qbytes, mask));
        let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(qbytes), mask));
        let xq = &x_q8[b];
        let x0 = _mm_load_si128(xq.qs.as_ptr() as *const __m128i);
        let x1 = _mm_load_si128(xq.qs.as_ptr().add(16) as *const __m128i);
        let p = _mm_add_epi16(_mm_maddubs_epi16(lo, x0), _mm_maddubs_epi16(hi, x1));
        let p32 = _mm_madd_epi16(p, _mm_set1_epi16(1));
        let s1 = _mm_add_epi32(p32, _mm_srli_si128::<8>(p32));
        let s2 = _mm_add_epi32(s1, _mm_srli_si128::<4>(s1));
        let sumi = _mm_cvtsi128_si32(s2);
        acc += d * (xq.d * sumi as f32 - 12.0 * xq.s);
        ptr = ptr.add(17);
    }
    acc
}

/// Fast quantized row dot product using AVX2 SIMD (falls back cleanly for rare formats)
#[inline]
pub fn vec_dot_quant_fast(ty: GgmlType, w_row: &[u8], x_f32: &[f32], x_q8: &[CpuQ8Block]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                match ty {
                    GgmlType::Q4_0 => return vec_dot_q4_0_avx2(w_row, x_q8),
                    GgmlType::Q4K => return vec_dot_q4_k_avx2(w_row, x_q8),
                    GgmlType::Q5K => {
                        if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma") {
                            let mut o = [0.0f32; 1];
                            vec_dot_q5_k_multi_avx2(w_row, &[x_q8], &mut o);
                            return o[0];
                        }
                    }
                    GgmlType::Q8_0 => {
                        if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma") {
                            let mut o = [0.0f32; 1];
                            vec_dot_q8_0_multi_avx2(w_row, &[x_q8], &mut o);
                            return o[0];
                        }
                    }
                    GgmlType::Q2K => return vec_dot_q2_k_avx2(w_row, x_q8),
                    GgmlType::Q3K => return vec_dot_q3_k_avx2(w_row, x_q8),
                    GgmlType::Q6K => return vec_dot_q6_k_avx2(w_row, x_q8),
                    GgmlType::MXFP4 => return vec_dot_mxfp4_avx2(w_row, x_q8),
                    _ => {}
                }
            }
        }
    }
    // Generic exact fallback for Q5_0, Q8_0, Q5_K, F32, F16, BF16
    let k = x_f32.len();
    match ty {
        GgmlType::Q8_0 => {
            let nb = k / 32;
            let mut acc = 0.0f32;
            for b in 0..nb {
                let blk = &w_row[b * 34..(b + 1) * 34];
                let wd = f16_to_f32(read_u16_le(blk, 0));
                let xq = &x_q8[b];
                let mut sumi = 0i32;
                for j in 0..32 {
                    sumi += (blk[2 + j] as i8) as i32 * xq.qs[j] as i32;
                }
                acc += wd * xq.d * sumi as f32;
            }
            acc
        }
        GgmlType::F32 => {
            let mut acc = 0.0f32;
            for i in 0..k {
                let w = f32::from_le_bytes([
                    w_row[i * 4],
                    w_row[i * 4 + 1],
                    w_row[i * 4 + 2],
                    w_row[i * 4 + 3],
                ]);
                acc += w * x_f32[i];
            }
            acc
        }
        _ => {
            let mut tmp = vec![0.0f32; k];
            dequantize_row(ty, w_row, &mut tmp);
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += tmp[i] * x_f32[i];
            }
            acc
        }
    }
}

// ============================================================================
// AVX-512 VNNI (Tiger Lake-H i5-11260H verified!) Unpack-Once Multi-Batch Kernels
// Unpacks each quantized superblock ONCE from single-channel DDR4-2667 RAM and
// dots against B=1..16 token activations via hardware `_mm512_dpbusd_epi32`!
// ============================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_u8_i8_32_vnni(u: std::arch::x86_64::__m256i, s: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
    let lo = _mm256_castsi256_si128(p32);
    let hi = _mm256_extracti128_si256::<1>(p32);
    let sum = _mm_add_epi32(lo, hi);
    let sum = _mm_add_epi32(sum, _mm_srli_si128::<8>(sum));
    let sum = _mm_add_epi32(sum, _mm_srli_si128::<4>(sum));
    _mm_cvtsi128_si32(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_u8_i8_16_vnni(u: std::arch::x86_64::__m128i, s: std::arch::x86_64::__m128i) -> i32 {
    use std::arch::x86_64::*;
    let p32 = _mm_dpbusd_epi32(_mm_setzero_si128(), u, s);
    let sum = _mm_add_epi32(p32, _mm_srli_si128::<8>(p32));
    let sum = _mm_add_epi32(sum, _mm_srli_si128::<4>(sum));
    _mm_cvtsi128_si32(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s1 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    let s3 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
    _mm_cvtss_f32(s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q2_k_multi_vnni(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb_k = xs_q8[0].len() / 8;
    let mask = _mm256_set1_epi8(0x03);
    let mask_lo4 = _mm_set1_epi8(0x0F);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    if b_cnt == 1 {
        let xq_slice = xs_q8[0];
        let mut acc_v = _mm256_setzero_ps();
        for b in 0..nb_k {
            let blk = w_ptr.add(b * 84);
            if b + 1 < nb_k {
                _mm_prefetch(w_ptr.add((b + 1) * 84) as *const i8, _MM_HINT_T0);
            }
            let dd_u32 = (blk.add(80) as *const u32).read_unaligned() as i32;
            let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128(dd_u32));
            let v_d = _mm256_broadcastss_ps(dd_ps);
            let v_dmin = _mm256_broadcastss_ps(_mm_shuffle_ps::<1>(dd_ps, dd_ps));
            for half in 0..2 {
                let q0 = _mm256_loadu_si256(blk.add(16 + half * 32) as *const __m256i);
                let q1 = _mm256_srli_epi16::<2>(q0);
                let q2 = _mm256_srli_epi16::<4>(q0);
                let q3 = _mm256_srli_epi16::<6>(q0);

                let base_x = b * 8 + half * 4;
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(q0, mask), _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(q1, mask), _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(q2, mask), _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(q3, mask), _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i));

                // 2 hadd instructions collapse all 4 VNNI vectors -> [s0_0..3 | s1_0..3] with ZERO GPR stall!
                let sums_i = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums_f = _mm256_cvtepi32_ps(sums_i);

                let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk.add(half * 8) as *const __m128i), deinterleave);
                let sc_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sc8, mask_lo4)));
                let sc_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(sc8), mask_lo4)));

                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);

                acc_v = _mm256_fmadd_ps(_mm256_mul_ps(v_d, sc_lo), _mm256_mul_ps(xd8, sums_f), acc_v);
                acc_v = _mm256_fnmadd_ps(_mm256_mul_ps(v_dmin, sc_hi), xs8, acc_v);
            }
        }
        outs[0] = hsum256_ps(acc_v);
        return;
    }
    match b_cnt {
        2 => { vec_dot_q2_k_multi_vnni_const::<2>(w_row, xs_q8, outs); return; }
        3 => { vec_dot_q2_k_multi_vnni_const::<3>(w_row, xs_q8, outs); return; }
        4 => { vec_dot_q2_k_multi_vnni_const::<4>(w_row, xs_q8, outs); return; }
        5 => { vec_dot_q2_k_multi_vnni_const::<5>(w_row, xs_q8, outs); return; }
        6 => { vec_dot_q2_k_multi_vnni_const::<6>(w_row, xs_q8, outs); return; }
        7 => { vec_dot_q2_k_multi_vnni_const::<7>(w_row, xs_q8, outs); return; }
        8 => { vec_dot_q2_k_multi_vnni_const::<8>(w_row, xs_q8, outs); return; }
        _ => {}
    }

    let mut accs = [_mm256_setzero_ps(); 16];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 84);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 84) as *const i8, _MM_HINT_T0);
        }
        let dd_u32 = (blk.add(80) as *const u32).read_unaligned() as i32;
        let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128(dd_u32));
        let v_d = _mm256_broadcastss_ps(dd_ps);
        let v_dmin = _mm256_broadcastss_ps(_mm_shuffle_ps::<1>(dd_ps, dd_ps));
        for half in 0..2 {
            let q0 = _mm256_loadu_si256(blk.add(16 + half * 32) as *const __m256i);
            let u0 = _mm256_and_si256(q0, mask);
            let u1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask);
            let u2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask);
            let u3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask);

            let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk.add(half * 8) as *const __m128i), deinterleave);
            let d_sc = _mm256_mul_ps(v_d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sc8, mask_lo4))));
            let m_sc = _mm256_mul_ps(v_dmin, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(sc8), mask_lo4))));

            let base_x = b * 8 + half * 4;
            for bi in 0..b_cnt {
                let xq_slice = xs_q8[bi];
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i));

                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);

                accs[bi] = _mm256_fmadd_ps(d_sc, _mm256_mul_ps(xd8, sums_f), accs[bi]);
                accs[bi] = _mm256_fnmadd_ps(m_sc, xs8, accs[bi]);
            }
        }
    }
    for bi in 0..b_cnt {
        outs[bi] = hsum256_ps(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q2_k_multi_vnni_const<const B: usize>(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb_k = xs_q8[0].len() / 8;
    let mask = _mm256_set1_epi8(0x03);
    let mask_lo4 = _mm_set1_epi8(0x0F);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    let mut accs = [_mm256_setzero_ps(); B];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 84);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 84) as *const i8, _MM_HINT_T0);
        }
        let dd_u32 = (blk.add(80) as *const u32).read_unaligned() as i32;
        let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128(dd_u32));
        let v_d = _mm256_broadcastss_ps(dd_ps);
        let v_dmin = _mm256_broadcastss_ps(_mm_shuffle_ps::<1>(dd_ps, dd_ps));
        for half in 0..2 {
            let q0 = _mm256_loadu_si256(blk.add(16 + half * 32) as *const __m256i);
            let u0 = _mm256_and_si256(q0, mask);
            let u1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask);
            let u2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask);
            let u3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask);

            let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk.add(half * 8) as *const __m128i), deinterleave);
            let d_sc = _mm256_mul_ps(v_d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sc8, mask_lo4))));
            let m_sc = _mm256_mul_ps(v_dmin, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(sc8), mask_lo4))));

            let base_x = b * 8 + half * 4;
            for bi in 0..B {
                let xq_slice = *xs_q8.get_unchecked(bi);
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i));

                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);

                accs[bi] = _mm256_fmadd_ps(d_sc, _mm256_mul_ps(xd8, sums_f), accs[bi]);
                accs[bi] = _mm256_fnmadd_ps(m_sc, xs8, accs[bi]);
            }
        }
    }
    for bi in 0..B {
        *outs.get_unchecked_mut(bi) = hsum256_ps(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q3_k_multi_vnni_const<const B: usize>(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb_k = xs_q8[0].len() / 8;
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let mask3 = _mm256_set1_epi8(0x03);
    let four = _mm256_set1_epi8(4);
    let four_f = _mm256_set1_ps(4.0);
    let bias32 = _mm256_set1_epi32(32);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    let mut accs = [_mm256_setzero_ps(); B];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 110);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 110) as *const i8, _MM_HINT_T0);
        }
        let d_u16 = (blk.add(108) as *const u16).read_unaligned() as i32;
        let v_dall = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16)));

        let a0 = (blk.add(96) as *const u32).read_unaligned();
        let a1 = (blk.add(100) as *const u32).read_unaligned();
        let tmp = (blk.add(104) as *const u32).read_unaligned();
        let sc_lo64 = (((a0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4)) as u64)
            | ((((a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4)) as u64) << 32);
        let sc_hi64 = ((((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4)) as u64)
            | (((((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4)) as u64) << 32);
        let sc_halves = [sc_lo64, sc_hi64];

        let hm = _mm256_loadu_si256(blk as *const __m256i);
        let mut m_bit = 1i8;
        for half in 0..2 {
            let q0 = _mm256_loadu_si256(blk.add(32 + half * 32) as *const __m256i);
            let l0 = _mm256_and_si256(q0, mask3);
            let l1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask3);
            let l2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask3);
            let l3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask3);

            let k0 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
            m_bit = m_bit.wrapping_shl(1);
            let k1 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
            m_bit = m_bit.wrapping_shl(1);
            let k2 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
            m_bit = m_bit.wrapping_shl(1);
            let k3 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
            m_bit = m_bit.wrapping_shl(1);

            let u0 = _mm256_mask_add_epi8(l0, k0, l0, four);
            let u1 = _mm256_mask_add_epi8(l1, k1, l1, four);
            let u2 = _mm256_mask_add_epi8(l2, k2, l2, four);
            let u3 = _mm256_mask_add_epi8(l3, k3, l3, four);

            let sc8 = _mm_shuffle_epi8(_mm_cvtsi64_si128(sc_halves[half] as i64), deinterleave);
            let dl_v = _mm256_mul_ps(v_dall, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(sc8), bias32)));

            let base_x = b * 8 + half * 4;
            for bi in 0..B {
                let xq_slice = *xs_q8.get_unchecked(bi);
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i));

                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);

                let term = _mm256_fmsub_ps(xd8, sums_f, _mm256_mul_ps(four_f, xs8));
                accs[bi] = _mm256_fmadd_ps(dl_v, term, accs[bi]);
            }
        }
    }
    for bi in 0..B {
        *outs.get_unchecked_mut(bi) = hsum256_ps(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q3_k_multi_vnni(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    match xs_q8.len() {
        2 => { vec_dot_q3_k_multi_vnni_const::<2>(w_row, xs_q8, outs); return; }
        3 => { vec_dot_q3_k_multi_vnni_const::<3>(w_row, xs_q8, outs); return; }
        4 => { vec_dot_q3_k_multi_vnni_const::<4>(w_row, xs_q8, outs); return; }
        5 => { vec_dot_q3_k_multi_vnni_const::<5>(w_row, xs_q8, outs); return; }
        6 => { vec_dot_q3_k_multi_vnni_const::<6>(w_row, xs_q8, outs); return; }
        7 => { vec_dot_q3_k_multi_vnni_const::<7>(w_row, xs_q8, outs); return; }
        8 => { vec_dot_q3_k_multi_vnni_const::<8>(w_row, xs_q8, outs); return; }
        _ => {}
    }
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb_k = xs_q8[0].len() / 8;
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let mask3 = _mm256_set1_epi8(0x03);
    let four = _mm256_set1_epi8(4);
    let four_f = _mm256_set1_ps(4.0);
    let bias32 = _mm256_set1_epi32(32);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    if b_cnt == 1 {
        let xq_slice = xs_q8[0];
        let mut acc_v = _mm256_setzero_ps();
        for b in 0..nb_k {
            let blk = w_ptr.add(b * 110);
            if b + 1 < nb_k {
                _mm_prefetch(w_ptr.add((b + 1) * 110) as *const i8, _MM_HINT_T0);
            }
            let d_u16 = (blk.add(108) as *const u16).read_unaligned() as i32;
            let v_dall = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16)));

            let a0 = (blk.add(96) as *const u32).read_unaligned();
            let a1 = (blk.add(100) as *const u32).read_unaligned();
            let tmp = (blk.add(104) as *const u32).read_unaligned();
            let sc_lo64 = (((a0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4)) as u64)
                | ((((a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4)) as u64) << 32);
            let sc_hi64 = ((((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4)) as u64)
                | (((((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4)) as u64) << 32);
            let sc_halves = [sc_lo64, sc_hi64];

            let hm = _mm256_loadu_si256(blk as *const __m256i);
            let mut m_bit = 1i8;
            for half in 0..2 {
                let q0 = _mm256_loadu_si256(blk.add(32 + half * 32) as *const __m256i);
                let l0 = _mm256_and_si256(q0, mask3);
                let l1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask3);
                let l2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask3);
                let l3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask3);

                // AVX-512BW 2-instruction high-bit merge!
                let k0 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
                m_bit = m_bit.wrapping_shl(1);
                let k1 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
                m_bit = m_bit.wrapping_shl(1);
                let k2 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
                m_bit = m_bit.wrapping_shl(1);
                let k3 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
                m_bit = m_bit.wrapping_shl(1);

                let u0 = _mm256_mask_add_epi8(l0, k0, l0, four);
                let u1 = _mm256_mask_add_epi8(l1, k1, l1, four);
                let u2 = _mm256_mask_add_epi8(l2, k2, l2, four);
                let u3 = _mm256_mask_add_epi8(l3, k3, l3, four);

                let base_x = b * 8 + half * 4;
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i));

                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let sc8 = _mm_shuffle_epi8(_mm_cvtsi64_si128(sc_halves[half] as i64), deinterleave);
                let sc_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(sc8), bias32));

                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);

                let term = _mm256_fmsub_ps(xd8, sums_f, _mm256_mul_ps(four_f, xs8));
                acc_v = _mm256_fmadd_ps(_mm256_mul_ps(v_dall, sc_f), term, acc_v);
            }
        }
        outs[0] = hsum256_ps(acc_v);
        return;
    }

    let mut accs = [_mm256_setzero_ps(); 16];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 110);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 110) as *const i8, _MM_HINT_T0);
        }
        let d_u16 = (blk.add(108) as *const u16).read_unaligned() as i32;
        let v_dall = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16)));

        let a0 = (blk.add(96) as *const u32).read_unaligned();
        let a1 = (blk.add(100) as *const u32).read_unaligned();
        let tmp = (blk.add(104) as *const u32).read_unaligned();
        let sc_lo64 = (((a0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4)) as u64)
            | ((((a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4)) as u64) << 32);
        let sc_hi64 = ((((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4)) as u64)
            | (((((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4)) as u64) << 32);
        let sc_halves = [sc_lo64, sc_hi64];

        let hm = _mm256_loadu_si256(blk as *const __m256i);
        let mut m_bit = 1i8;
        for half in 0..2 {
            let q0 = _mm256_loadu_si256(blk.add(32 + half * 32) as *const __m256i);
            let l0 = _mm256_and_si256(q0, mask3);
            let l1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask3);
            let l2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask3);
            let l3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask3);

            let k0 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
            m_bit = m_bit.wrapping_shl(1);
            let k1 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
            m_bit = m_bit.wrapping_shl(1);
            let k2 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
            m_bit = m_bit.wrapping_shl(1);
            let k3 = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(m_bit));
            m_bit = m_bit.wrapping_shl(1);

            let u0 = _mm256_mask_add_epi8(l0, k0, l0, four);
            let u1 = _mm256_mask_add_epi8(l1, k1, l1, four);
            let u2 = _mm256_mask_add_epi8(l2, k2, l2, four);
            let u3 = _mm256_mask_add_epi8(l3, k3, l3, four);

            let sc8 = _mm_shuffle_epi8(_mm_cvtsi64_si128(sc_halves[half] as i64), deinterleave);
            let dl_v = _mm256_mul_ps(v_dall, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(sc8), bias32)));

            let base_x = b * 8 + half * 4;
            for bi in 0..b_cnt {
                let xq_slice = xs_q8[bi];
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i));

                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);

                let term = _mm256_fmsub_ps(xd8, sums_f, _mm256_mul_ps(four_f, xs8));
                accs[bi] = _mm256_fmadd_ps(dl_v, term, accs[bi]);
            }
        }
    }
    for bi in 0..b_cnt {
        outs[bi] = hsum256_ps(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_0_multi_vnni(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb = xs_q8[0].len();
    let mask = _mm_set1_epi8(0x0F);
    for v in &mut outs[..b_cnt] {
        *v = 0.0;
    }
    let mut ptr = w_row.as_ptr();
    for b in 0..nb {
        let wd = f16_to_f32((ptr as *const u16).read_unaligned());
        let qbytes = _mm_loadu_si128(ptr.add(2) as *const __m128i);
        let lo = _mm_and_si128(qbytes, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qbytes), mask);
        let u32_vec = _mm256_set_m128i(hi, lo);
        for bi in 0..b_cnt {
            let xq = &xs_q8[bi][b];
            let xv = _mm256_load_si256(xq.qs.as_ptr() as *const __m256i);
            let sumi = dot_u8_i8_32_vnni(u32_vec, xv);
            outs[bi] += wd * (xq.d * sumi as f32 - 8.0 * xq.s);
        }
        ptr = ptr.add(18);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
#[inline]
unsafe fn hsum128_ps(v: std::arch::x86_64::__m128) -> f32 {
    use std::arch::x86_64::*;
    let s1 = _mm_add_ps(v, _mm_movehl_ps(v, v));
    let s2 = _mm_add_ss(s1, _mm_shuffle_ps::<1>(s1, s1));
    _mm_cvtss_f32(s2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q4_k_multi_vnni_const<const B: usize>(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb_k = xs_q8[0].len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    let mut accs = [_mm_setzero_ps(); B];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 144);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 1) * 144 + 64) as *const i8, _MM_HINT_T0);
        }
        let dd_u32 = (blk as *const u32).read_unaligned() as i32;
        let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128(dd_u32));
        let v_d = _mm_shuffle_ps::<0x00>(dd_ps, dd_ps);
        let v_dmin = _mm_shuffle_ps::<0x55>(dd_ps, dd_ps);
        let scales = std::slice::from_raw_parts(blk.add(4), 12);

        for half in 0..2 {
            let c0 = half * 2;
            let is0 = half * 4;
            let qv0 = _mm256_loadu_si256(blk.add(16 + c0 * 32) as *const __m256i);
            let qv1 = _mm256_loadu_si256(blk.add(16 + (c0 + 1) * 32) as *const __m256i);
            let lo0 = _mm256_and_si256(qv0, mask);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask);
            let lo1 = _mm256_and_si256(qv1, mask);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask);

            let (sc0, m0) = get_scale_min_k4(is0, scales);
            let (sc1, m1) = get_scale_min_k4(is0 + 1, scales);
            let (sc2, m2) = get_scale_min_k4(is0 + 2, scales);
            let (sc3, m3) = get_scale_min_k4(is0 + 3, scales);
            let d_sc = _mm_mul_ps(v_d, _mm_setr_ps(sc0 as f32, sc1 as f32, sc2 as f32, sc3 as f32));
            let m_sc = _mm_mul_ps(v_dmin, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32));

            let base_x = b * 8 + is0;
            for bi in 0..B {
                let xq_slice = *xs_q8.get_unchecked(bi);
                let x0 = xq_slice.get_unchecked(base_x);
                let x1 = xq_slice.get_unchecked(base_x + 1);
                let x2 = xq_slice.get_unchecked(base_x + 2);
                let x3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, lo0, _mm256_load_si256(x0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, hi0, _mm256_load_si256(x1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, lo1, _mm256_load_si256(x2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, hi1, _mm256_load_si256(x3.qs.as_ptr() as *const __m256i));

                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);

                accs[bi] = _mm_fmadd_ps(d_sc, _mm_mul_ps(v_xd, sums4), accs[bi]);
                accs[bi] = _mm_fnmadd_ps(m_sc, v_xs, accs[bi]);
            }
        }
    }
    for bi in 0..B {
        *outs.get_unchecked_mut(bi) = hsum128_ps(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q4_k_multi_vnni(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    match xs_q8.len() {
        2 => { vec_dot_q4_k_multi_vnni_const::<2>(w_row, xs_q8, outs); return; }
        3 => { vec_dot_q4_k_multi_vnni_const::<3>(w_row, xs_q8, outs); return; }
        4 => { vec_dot_q4_k_multi_vnni_const::<4>(w_row, xs_q8, outs); return; }
        5 => { vec_dot_q4_k_multi_vnni_const::<5>(w_row, xs_q8, outs); return; }
        6 => { vec_dot_q4_k_multi_vnni_const::<6>(w_row, xs_q8, outs); return; }
        7 => { vec_dot_q4_k_multi_vnni_const::<7>(w_row, xs_q8, outs); return; }
        8 => { vec_dot_q4_k_multi_vnni_const::<8>(w_row, xs_q8, outs); return; }
        _ => {}
    }
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb_k = xs_q8[0].len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    if b_cnt == 1 {
        let xq_slice = xs_q8[0];
        let mut acc_v = _mm_setzero_ps();
        for b in 0..nb_k {
            let blk = w_ptr.add(b * 144);
            if b + 1 < nb_k {
                _mm_prefetch(w_ptr.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_ptr.add((b + 1) * 144 + 64) as *const i8, _MM_HINT_T0);
            }
            let dd_u32 = (blk as *const u32).read_unaligned() as i32;
            let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128(dd_u32));
            let v_d = _mm_shuffle_ps::<0x00>(dd_ps, dd_ps);
            let v_dmin = _mm_shuffle_ps::<0x55>(dd_ps, dd_ps);
            let scales = std::slice::from_raw_parts(blk.add(4), 12);

            for half in 0..2 {
                let c0 = half * 2;
                let is0 = half * 4;
                let qv0 = _mm256_loadu_si256(blk.add(16 + c0 * 32) as *const __m256i);
                let qv1 = _mm256_loadu_si256(blk.add(16 + (c0 + 1) * 32) as *const __m256i);
                let lo0 = _mm256_and_si256(qv0, mask);
                let hi0 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask);
                let lo1 = _mm256_and_si256(qv1, mask);
                let hi1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask);

                let base_x = b * 8 + is0;
                let x0 = xq_slice.get_unchecked(base_x);
                let x1 = xq_slice.get_unchecked(base_x + 1);
                let x2 = xq_slice.get_unchecked(base_x + 2);
                let x3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, lo0, _mm256_load_si256(x0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, hi0, _mm256_load_si256(x1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, lo1, _mm256_load_si256(x2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, hi1, _mm256_load_si256(x3.qs.as_ptr() as *const __m256i));

                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));

                let (sc0, m0) = get_scale_min_k4(is0, scales);
                let (sc1, m1) = get_scale_min_k4(is0 + 1, scales);
                let (sc2, m2) = get_scale_min_k4(is0 + 2, scales);
                let (sc3, m3) = get_scale_min_k4(is0 + 3, scales);
                let v_sc = _mm_setr_ps(sc0 as f32, sc1 as f32, sc2 as f32, sc3 as f32);
                let v_m = _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32);
                let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);

                acc_v = _mm_fmadd_ps(_mm_mul_ps(v_d, v_sc), _mm_mul_ps(v_xd, sums4), acc_v);
                acc_v = _mm_fnmadd_ps(_mm_mul_ps(v_dmin, v_m), v_xs, acc_v);
            }
        }
        outs[0] = hsum128_ps(acc_v);
        return;
    }

    let mut accs = [_mm_setzero_ps(); 16];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 144);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 1) * 144 + 64) as *const i8, _MM_HINT_T0);
        }
        let dd_u32 = (blk as *const u32).read_unaligned() as i32;
        let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128(dd_u32));
        let v_d = _mm_shuffle_ps::<0x00>(dd_ps, dd_ps);
        let v_dmin = _mm_shuffle_ps::<0x55>(dd_ps, dd_ps);
        let scales = std::slice::from_raw_parts(blk.add(4), 12);

        for half in 0..2 {
            let c0 = half * 2;
            let is0 = half * 4;
            let qv0 = _mm256_loadu_si256(blk.add(16 + c0 * 32) as *const __m256i);
            let qv1 = _mm256_loadu_si256(blk.add(16 + (c0 + 1) * 32) as *const __m256i);
            let lo0 = _mm256_and_si256(qv0, mask);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask);
            let lo1 = _mm256_and_si256(qv1, mask);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask);

            let (sc0, m0) = get_scale_min_k4(is0, scales);
            let (sc1, m1) = get_scale_min_k4(is0 + 1, scales);
            let (sc2, m2) = get_scale_min_k4(is0 + 2, scales);
            let (sc3, m3) = get_scale_min_k4(is0 + 3, scales);
            let d_sc = _mm_mul_ps(v_d, _mm_setr_ps(sc0 as f32, sc1 as f32, sc2 as f32, sc3 as f32));
            let m_sc = _mm_mul_ps(v_dmin, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32));

            let base_x = b * 8 + is0;
            for bi in 0..b_cnt {
                let xq_slice = xs_q8[bi];
                let x0 = xq_slice.get_unchecked(base_x);
                let x1 = xq_slice.get_unchecked(base_x + 1);
                let x2 = xq_slice.get_unchecked(base_x + 2);
                let x3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, lo0, _mm256_load_si256(x0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, hi0, _mm256_load_si256(x1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, lo1, _mm256_load_si256(x2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, hi1, _mm256_load_si256(x3.qs.as_ptr() as *const __m256i));

                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);

                accs[bi] = _mm_fmadd_ps(d_sc, _mm_mul_ps(v_xd, sums4), accs[bi]);
                accs[bi] = _mm_fnmadd_ps(m_sc, v_xs, accs[bi]);
            }
        }
    }
    for bi in 0..b_cnt {
        outs[bi] = hsum128_ps(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q5_k_multi_vnni_const<const B: usize>(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb_k = xs_q8[0].len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    let mut accs = [_mm_setzero_ps(); B];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 176);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 1) * 176 + 64) as *const i8, _MM_HINT_T0);
        }
        let dd_u32 = (blk as *const u32).read_unaligned() as i32;
        let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128(dd_u32));
        let v_d = _mm_shuffle_ps::<0x00>(dd_ps, dd_ps);
        let v_dmin = _mm_shuffle_ps::<0x55>(dd_ps, dd_ps);
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qh = _mm256_loadu_si256(blk.add(16) as *const __m256i);

        let mut u_bit: u8 = 1;
        for half in 0..2 {
            let c0 = half * 2;
            let is0 = half * 4;
            let qv0 = _mm256_loadu_si256(blk.add(48 + c0 * 32) as *const __m256i);
            let qv1 = _mm256_loadu_si256(blk.add(48 + (c0 + 1) * 32) as *const __m256i);

            let k0 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8(u_bit as i8));
            u_bit = u_bit.wrapping_shl(1);
            let k1 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8(u_bit as i8));
            u_bit = u_bit.wrapping_shl(1);
            let k2 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8(u_bit as i8));
            u_bit = u_bit.wrapping_shl(1);
            let k3 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8(u_bit as i8));
            u_bit = u_bit.wrapping_shl(1);

            let lo0_raw = _mm256_and_si256(qv0, mask);
            let hi0_raw = _mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask);
            let lo1_raw = _mm256_and_si256(qv1, mask);
            let hi1_raw = _mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask);

            let lo0 = _mm256_mask_add_epi8(lo0_raw, k0, lo0_raw, bit16);
            let hi0 = _mm256_mask_add_epi8(hi0_raw, k1, hi0_raw, bit16);
            let lo1 = _mm256_mask_add_epi8(lo1_raw, k2, lo1_raw, bit16);
            let hi1 = _mm256_mask_add_epi8(hi1_raw, k3, hi1_raw, bit16);

            let (sc0, m0) = get_scale_min_k4(is0, scales);
            let (sc1, m1) = get_scale_min_k4(is0 + 1, scales);
            let (sc2, m2) = get_scale_min_k4(is0 + 2, scales);
            let (sc3, m3) = get_scale_min_k4(is0 + 3, scales);
            let d_sc = _mm_mul_ps(v_d, _mm_setr_ps(sc0 as f32, sc1 as f32, sc2 as f32, sc3 as f32));
            let m_sc = _mm_mul_ps(v_dmin, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32));

            let base_x = b * 8 + is0;
            for bi in 0..B {
                let xq_slice = *xs_q8.get_unchecked(bi);
                let x0 = xq_slice.get_unchecked(base_x);
                let x1 = xq_slice.get_unchecked(base_x + 1);
                let x2 = xq_slice.get_unchecked(base_x + 2);
                let x3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, lo0, _mm256_load_si256(x0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, hi0, _mm256_load_si256(x1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, lo1, _mm256_load_si256(x2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, hi1, _mm256_load_si256(x3.qs.as_ptr() as *const __m256i));

                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);

                accs[bi] = _mm_fmadd_ps(d_sc, _mm_mul_ps(v_xd, sums4), accs[bi]);
                accs[bi] = _mm_fnmadd_ps(m_sc, v_xs, accs[bi]);
            }
        }
    }
    for bi in 0..B {
        *outs.get_unchecked_mut(bi) = hsum128_ps(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q5_k_multi_vnni(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    match xs_q8.len() {
        1 => { vec_dot_q5_k_multi_vnni_const::<1>(w_row, xs_q8, outs); return; }
        2 => { vec_dot_q5_k_multi_vnni_const::<2>(w_row, xs_q8, outs); return; }
        3 => { vec_dot_q5_k_multi_vnni_const::<3>(w_row, xs_q8, outs); return; }
        4 => { vec_dot_q5_k_multi_vnni_const::<4>(w_row, xs_q8, outs); return; }
        5 => { vec_dot_q5_k_multi_vnni_const::<5>(w_row, xs_q8, outs); return; }
        6 => { vec_dot_q5_k_multi_vnni_const::<6>(w_row, xs_q8, outs); return; }
        7 => { vec_dot_q5_k_multi_vnni_const::<7>(w_row, xs_q8, outs); return; }
        8 => { vec_dot_q5_k_multi_vnni_const::<8>(w_row, xs_q8, outs); return; }
        _ => {}
    }
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb_k = xs_q8[0].len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    let mut accs = [_mm_setzero_ps(); 16];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 176);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 1) * 176 + 64) as *const i8, _MM_HINT_T0);
        }
        let dd_u32 = (blk as *const u32).read_unaligned() as i32;
        let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128(dd_u32));
        let v_d = _mm_shuffle_ps::<0x00>(dd_ps, dd_ps);
        let v_dmin = _mm_shuffle_ps::<0x55>(dd_ps, dd_ps);
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qh = _mm256_loadu_si256(blk.add(16) as *const __m256i);

        let mut u_bit: u8 = 1;
        for half in 0..2 {
            let c0 = half * 2;
            let is0 = half * 4;
            let qv0 = _mm256_loadu_si256(blk.add(48 + c0 * 32) as *const __m256i);
            let qv1 = _mm256_loadu_si256(blk.add(48 + (c0 + 1) * 32) as *const __m256i);

            let k0 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8(u_bit as i8));
            u_bit = u_bit.wrapping_shl(1);
            let k1 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8(u_bit as i8));
            u_bit = u_bit.wrapping_shl(1);
            let k2 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8(u_bit as i8));
            u_bit = u_bit.wrapping_shl(1);
            let k3 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8(u_bit as i8));
            u_bit = u_bit.wrapping_shl(1);

            let lo0_raw = _mm256_and_si256(qv0, mask);
            let hi0_raw = _mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask);
            let lo1_raw = _mm256_and_si256(qv1, mask);
            let hi1_raw = _mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask);

            let lo0 = _mm256_mask_add_epi8(lo0_raw, k0, lo0_raw, bit16);
            let hi0 = _mm256_mask_add_epi8(hi0_raw, k1, hi0_raw, bit16);
            let lo1 = _mm256_mask_add_epi8(lo1_raw, k2, lo1_raw, bit16);
            let hi1 = _mm256_mask_add_epi8(hi1_raw, k3, hi1_raw, bit16);

            let (sc0, m0) = get_scale_min_k4(is0, scales);
            let (sc1, m1) = get_scale_min_k4(is0 + 1, scales);
            let (sc2, m2) = get_scale_min_k4(is0 + 2, scales);
            let (sc3, m3) = get_scale_min_k4(is0 + 3, scales);
            let d_sc = _mm_mul_ps(v_d, _mm_setr_ps(sc0 as f32, sc1 as f32, sc2 as f32, sc3 as f32));
            let m_sc = _mm_mul_ps(v_dmin, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32));

            let base_x = b * 8 + is0;
            for bi in 0..b_cnt {
                let xq_slice = xs_q8[bi];
                let x0 = xq_slice.get_unchecked(base_x);
                let x1 = xq_slice.get_unchecked(base_x + 1);
                let x2 = xq_slice.get_unchecked(base_x + 2);
                let x3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, lo0, _mm256_load_si256(x0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, hi0, _mm256_load_si256(x1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, lo1, _mm256_load_si256(x2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, hi1, _mm256_load_si256(x3.qs.as_ptr() as *const __m256i));

                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);

                accs[bi] = _mm_fmadd_ps(d_sc, _mm_mul_ps(v_xd, sums4), accs[bi]);
                accs[bi] = _mm_fnmadd_ps(m_sc, v_xs, accs[bi]);
            }
        }
    }
    for bi in 0..b_cnt {
        outs[bi] = hsum128_ps(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q6_k_multi_vnni_const<const B: usize>(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb_k = xs_q8[0].len() / 8;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_2 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_ps(32.0);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    let mut accs = [_mm256_setzero_ps(); B];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 210);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 1) * 210 + 128) as *const i8, _MM_HINT_T0);
        }
        let d_u16 = (blk.add(208) as *const u16).read_unaligned() as i32;
        let v_d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16)));

        for half in 0..2 {
            let ql0 = _mm256_loadu_si256(blk.add(half * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(blk.add(half * 64 + 32) as *const __m256i);
            let qhv = _mm256_loadu_si256(blk.add(128 + half * 32) as *const __m256i);

            let u0 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, mask_2)),
            );
            let u1 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qhv), mask_2)),
            );
            let u2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qhv), mask_2)),
            );
            let u3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qhv), mask_2)),
            );

            let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk.add(192 + half * 8) as *const __m128i), deinterleave);
            let d_sc = _mm256_mul_ps(v_d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc8)));

            let base_x = b * 8 + half * 4;
            for bi in 0..B {
                let xq_slice = *xs_q8.get_unchecked(bi);
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i));

                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);

                let term = _mm256_fmsub_ps(xd8, sums_f, _mm256_mul_ps(c32, xs8));
                accs[bi] = _mm256_fmadd_ps(d_sc, term, accs[bi]);
            }
        }
    }
    for bi in 0..B {
        *outs.get_unchecked_mut(bi) = hsum256_ps(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q6_k_multi_vnni(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    match xs_q8.len() {
        2 => { vec_dot_q6_k_multi_vnni_const::<2>(w_row, xs_q8, outs); return; }
        3 => { vec_dot_q6_k_multi_vnni_const::<3>(w_row, xs_q8, outs); return; }
        4 => { vec_dot_q6_k_multi_vnni_const::<4>(w_row, xs_q8, outs); return; }
        5 => { vec_dot_q6_k_multi_vnni_const::<5>(w_row, xs_q8, outs); return; }
        6 => { vec_dot_q6_k_multi_vnni_const::<6>(w_row, xs_q8, outs); return; }
        7 => { vec_dot_q6_k_multi_vnni_const::<7>(w_row, xs_q8, outs); return; }
        8 => { vec_dot_q6_k_multi_vnni_const::<8>(w_row, xs_q8, outs); return; }
        _ => {}
    }
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb_k = xs_q8[0].len() / 8;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_2 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_ps(32.0);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    if b_cnt == 1 {
        let xq_slice = xs_q8[0];
        let mut acc_v = _mm256_setzero_ps();
        for b in 0..nb_k {
            let blk = w_ptr.add(b * 210);
            if b + 1 < nb_k {
                _mm_prefetch(w_ptr.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_ptr.add((b + 1) * 210 + 128) as *const i8, _MM_HINT_T0);
            }
            let d_u16 = (blk.add(208) as *const u16).read_unaligned() as i32;
            let v_d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16)));

            for half in 0..2 {
                let ql0 = _mm256_loadu_si256(blk.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(blk.add(half * 64 + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(blk.add(128 + half * 32) as *const __m256i);

                let u0 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_lo),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, mask_2)),
                );
                let u1 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_lo),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qhv), mask_2)),
                );
                let u2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qhv), mask_2)),
                );
                let u3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qhv), mask_2)),
                );

                let base_x = b * 8 + half * 4;
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i));

                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk.add(192 + half * 8) as *const __m128i), deinterleave);
                let sc_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc8));

                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);

                let term = _mm256_fmsub_ps(xd8, sums_f, _mm256_mul_ps(c32, xs8));
                acc_v = _mm256_fmadd_ps(_mm256_mul_ps(v_d, sc_f), term, acc_v);
            }
        }
        outs[0] = hsum256_ps(acc_v);
        return;
    }

    let mut accs = [_mm256_setzero_ps(); 16];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 210);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 1) * 210 + 128) as *const i8, _MM_HINT_T0);
        }
        let d_u16 = (blk.add(208) as *const u16).read_unaligned() as i32;
        let v_d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16)));

        for half in 0..2 {
            let ql0 = _mm256_loadu_si256(blk.add(half * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(blk.add(half * 64 + 32) as *const __m256i);
            let qhv = _mm256_loadu_si256(blk.add(128 + half * 32) as *const __m256i);

            let u0 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, mask_2)),
            );
            let u1 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qhv), mask_2)),
            );
            let u2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qhv), mask_2)),
            );
            let u3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qhv), mask_2)),
            );

            let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk.add(192 + half * 8) as *const __m128i), deinterleave);
            let d_sc = _mm256_mul_ps(v_d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc8)));

            let base_x = b * 8 + half * 4;
            for bi in 0..b_cnt {
                let xq_slice = xs_q8[bi];
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);

                let p0 = _mm256_dpbusd_epi32(zero, u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i));
                let p1 = _mm256_dpbusd_epi32(zero, u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i));
                let p2 = _mm256_dpbusd_epi32(zero, u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i));
                let p3 = _mm256_dpbusd_epi32(zero, u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i));

                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);

                let term = _mm256_fmsub_ps(xd8, sums_f, _mm256_mul_ps(c32, xs8));
                accs[bi] = _mm256_fmadd_ps(d_sc, term, accs[bi]);
            }
        }
    }
    for bi in 0..b_cnt {
        outs[bi] = hsum256_ps(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q8_0_multi_vnni(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb = xs_q8[0].len();
    let sign_flip = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let w_ptr = w_row.as_ptr();

    for v in &mut outs[..b_cnt] {
        *v = 0.0;
    }
    let mut b = 0usize;
    let mut accs = [_mm_setzero_ps(); 16];
    let c128 = _mm_set1_ps(128.0);
    while b + 4 <= nb {
        let p0_ptr = w_ptr.add(b * 34);
        let p1_ptr = w_ptr.add((b + 1) * 34);
        let p2_ptr = w_ptr.add((b + 2) * 34);
        let p3_ptr = w_ptr.add((b + 3) * 34);
        if b + 8 <= nb {
            _mm_prefetch(w_ptr.add((b + 4) * 34) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 6) * 34) as *const i8, _MM_HINT_T0);
        }
        let d0 = (p0_ptr as *const u16).read_unaligned();
        let d1 = (p1_ptr as *const u16).read_unaligned();
        let d2 = (p2_ptr as *const u16).read_unaligned();
        let d3 = (p3_ptr as *const u16).read_unaligned();
        let d_u64 = (d0 as u64) | ((d1 as u64) << 16) | ((d2 as u64) << 32) | ((d3 as u64) << 48);
        let v_wd = _mm_cvtph_ps(_mm_cvtsi64_si128(d_u64 as i64));

        // Signed i8 -> unsigned u8 = w + 128 via xor 0x80
        let u0 = _mm256_xor_si256(_mm256_loadu_si256(p0_ptr.add(2) as *const __m256i), sign_flip);
        let u1 = _mm256_xor_si256(_mm256_loadu_si256(p1_ptr.add(2) as *const __m256i), sign_flip);
        let u2 = _mm256_xor_si256(_mm256_loadu_si256(p2_ptr.add(2) as *const __m256i), sign_flip);
        let u3 = _mm256_xor_si256(_mm256_loadu_si256(p3_ptr.add(2) as *const __m256i), sign_flip);

        for bi in 0..b_cnt {
            let xq_slice = xs_q8[bi];
            let x0 = xq_slice.get_unchecked(b);
            let x1 = xq_slice.get_unchecked(b + 1);
            let x2 = xq_slice.get_unchecked(b + 2);
            let x3 = xq_slice.get_unchecked(b + 3);

            let dp0 = _mm256_dpbusd_epi32(zero, u0, _mm256_load_si256(x0.qs.as_ptr() as *const __m256i));
            let dp1 = _mm256_dpbusd_epi32(zero, u1, _mm256_load_si256(x1.qs.as_ptr() as *const __m256i));
            let dp2 = _mm256_dpbusd_epi32(zero, u2, _mm256_load_si256(x2.qs.as_ptr() as *const __m256i));
            let dp3 = _mm256_dpbusd_epi32(zero, u3, _mm256_load_si256(x3.qs.as_ptr() as *const __m256i));

            let h = _mm256_hadd_epi32(_mm256_hadd_epi32(dp0, dp1), _mm256_hadd_epi32(dp2, dp3));
            let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
            let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);

            let term = _mm_fmsub_ps(v_xd, sums4, _mm_mul_ps(c128, v_xs));
            accs[bi] = _mm_fmadd_ps(v_wd, term, accs[bi]);
        }
        b += 4;
    }
    for bi in 0..b_cnt {
        outs[bi] = hsum128_ps(accs[bi]);
    }
    while b < nb {
        let p = w_ptr.add(b * 34);
        let wd = f16_to_f32((p as *const u16).read_unaligned());
        let u = _mm256_xor_si256(_mm256_loadu_si256(p.add(2) as *const __m256i), sign_flip);
        for bi in 0..b_cnt {
            let xq = xs_q8[bi].get_unchecked(b);
            let s = dot_u8_i8_32_vnni(u, _mm256_load_si256(xq.qs.as_ptr() as *const __m256i));
            outs[bi] += wd * (xq.d * s as f32 - 128.0 * xq.s);
        }
        b += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_mxfp4_multi_vnni(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb = xs_q8[0].len();
    let lut = _mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0,
    );
    let mask = _mm_set1_epi8(0x0F);
    for v in &mut outs[..b_cnt] {
        *v = 0.0;
    }
    let mut ptr = w_row.as_ptr();
    for b in 0..nb {
        let d = e8m0_to_f32_half(*ptr);
        let qbytes = _mm_loadu_si128(ptr.add(1) as *const __m128i);
        let lo = _mm_shuffle_epi8(lut, _mm_and_si128(qbytes, mask));
        let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(qbytes), mask));
        let u32_vec = _mm256_set_m128i(hi, lo);
        for bi in 0..b_cnt {
            let xq = &xs_q8[bi][b];
            let xv = _mm256_load_si256(xq.qs.as_ptr() as *const __m256i);
            let sumi = dot_u8_i8_32_vnni(u32_vec, xv);
            outs[bi] += d * (xq.d * sumi as f32 - 12.0 * xq.s);
        }
        ptr = ptr.add(17);
    }
}

#[inline]
pub fn detect_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ============================================================================
// Zen 3 / x86-64 AVX2 + F16C + FMA 256-bit YMM Unpack-Once Multi-Batch & 2-Row Kernels!
// Full Wave-7 parity on CPUs without AVX-512 VNNI (e.g. AMD Ryzen 5000 Zen 3):
//   - Eliminates heap alloc + scalar fallback on Q5_K & Q8_0 (20-40x faster!)
//   - Unpacks each superblock ONCE from Dual-Channel DDR4 across B=1..8 tokens
//   - Pairs 2 rows per activation load (Gate+Up / 2-Row Down) with F16C + FMA + prefetch
// ============================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn dpbusd_avx2(u: std::arch::x86_64::__m256i, s: std::arch::x86_64::__m256i, ones: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), ones)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn dpbusd_i8_avx2(w: std::arch::x86_64::__m256i, x: std::arch::x86_64::__m256i, ones: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // Bit-exact for all w in [-128..127] and x in [-127..127]:
    // sign_epi8(-128, -128) wraps to 0x80 (+128 unsigned in maddubs), sign_epi8(x, -128) = -x.
    // Max pair sum = 128*127*2 = 32512 <= 32767 (zero i16 saturation!).
    let aw = _mm256_sign_epi8(w, w);
    let sx = _mm256_sign_epi8(x, w);
    _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn merge_hbit_avx2(
    lo: std::arch::x86_64::__m256i,
    hm: std::arch::x86_64::__m256i,
    mb: std::arch::x86_64::__m256i,
    bit_vec: std::arch::x86_64::__m256i,
    zero: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let hb = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, mb), zero), bit_vec);
    _mm256_or_si256(lo, hb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn hsum256_ps_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s1 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    let s3 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
    _mm_cvtss_f32(s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn hsum128_ps_avx2(v: std::arch::x86_64::__m128) -> f32 {
    use std::arch::x86_64::*;
    let s1 = _mm_add_ps(v, _mm_movehl_ps(v, v));
    let s2 = _mm_add_ss(s1, _mm_shuffle_ps::<1>(s1, s1));
    _mm_cvtss_f32(s2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn vec_dot_q4_k_multi_avx2(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb_k = xs_q8[0].len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let w_ptr = w_row.as_ptr();
    let mut accs = [_mm_setzero_ps(); 16];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 144);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 1) * 144 + 64) as *const i8, _MM_HINT_T0);
        }
        let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128((blk as *const u32).read_unaligned() as i32));
        let v_d = _mm_shuffle_ps::<0x00>(dd_ps, dd_ps);
        let v_dmin = _mm_shuffle_ps::<0x55>(dd_ps, dd_ps);
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        for half in 0..2 {
            let c0 = half * 2;
            let is0 = half * 4;
            let qv0 = _mm256_loadu_si256(blk.add(16 + c0 * 32) as *const __m256i);
            let qv1 = _mm256_loadu_si256(blk.add(16 + (c0 + 1) * 32) as *const __m256i);
            let lo0 = _mm256_and_si256(qv0, mask);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask);
            let lo1 = _mm256_and_si256(qv1, mask);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask);
            let (sc0, m0) = get_scale_min_k4(is0, scales);
            let (sc1, m1) = get_scale_min_k4(is0 + 1, scales);
            let (sc2, m2) = get_scale_min_k4(is0 + 2, scales);
            let (sc3, m3) = get_scale_min_k4(is0 + 3, scales);
            let d_sc = _mm_mul_ps(v_d, _mm_setr_ps(sc0 as f32, sc1 as f32, sc2 as f32, sc3 as f32));
            let m_sc = _mm_mul_ps(v_dmin, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32));
            let base_x = b * 8 + is0;
            for bi in 0..b_cnt {
                let xq_slice = *xs_q8.get_unchecked(bi);
                let x0 = xq_slice.get_unchecked(base_x);
                let x1 = xq_slice.get_unchecked(base_x + 1);
                let x2 = xq_slice.get_unchecked(base_x + 2);
                let x3 = xq_slice.get_unchecked(base_x + 3);
                let p0 = dpbusd_avx2(lo0, _mm256_load_si256(x0.qs.as_ptr() as *const __m256i), ones);
                let p1 = dpbusd_avx2(hi0, _mm256_load_si256(x1.qs.as_ptr() as *const __m256i), ones);
                let p2 = dpbusd_avx2(lo1, _mm256_load_si256(x2.qs.as_ptr() as *const __m256i), ones);
                let p3 = dpbusd_avx2(hi1, _mm256_load_si256(x3.qs.as_ptr() as *const __m256i), ones);
                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);
                accs[bi] = _mm_fmadd_ps(d_sc, _mm_mul_ps(v_xd, sums4), accs[bi]);
                accs[bi] = _mm_fnmadd_ps(m_sc, v_xs, accs[bi]);
            }
        }
    }
    for bi in 0..b_cnt {
        *outs.get_unchecked_mut(bi) = hsum128_ps_avx2(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn vec_dot_q5_k_multi_avx2(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb_k = xs_q8[0].len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let w_ptr = w_row.as_ptr();
    let mut accs = [_mm_setzero_ps(); 16];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 176);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 1) * 176 + 64) as *const i8, _MM_HINT_T0);
        }
        let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128((blk as *const u32).read_unaligned() as i32));
        let v_d = _mm_shuffle_ps::<0x00>(dd_ps, dd_ps);
        let v_dmin = _mm_shuffle_ps::<0x55>(dd_ps, dd_ps);
        let scales = std::slice::from_raw_parts(blk.add(4), 12);
        let qh = _mm256_loadu_si256(blk.add(16) as *const __m256i);
        let mut u_bit: u8 = 1;
        for half in 0..2 {
            let c0 = half * 2;
            let is0 = half * 4;
            let qv0 = _mm256_loadu_si256(blk.add(48 + c0 * 32) as *const __m256i);
            let qv1 = _mm256_loadu_si256(blk.add(48 + (c0 + 1) * 32) as *const __m256i);
            let mb0 = _mm256_set1_epi8(u_bit as i8); u_bit = u_bit.wrapping_shl(1);
            let mb1 = _mm256_set1_epi8(u_bit as i8); u_bit = u_bit.wrapping_shl(1);
            let mb2 = _mm256_set1_epi8(u_bit as i8); u_bit = u_bit.wrapping_shl(1);
            let mb3 = _mm256_set1_epi8(u_bit as i8); u_bit = u_bit.wrapping_shl(1);
            let lo0 = merge_hbit_avx2(_mm256_and_si256(qv0, mask), qh, mb0, bit16, zero);
            let hi0 = merge_hbit_avx2(_mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask), qh, mb1, bit16, zero);
            let lo1 = merge_hbit_avx2(_mm256_and_si256(qv1, mask), qh, mb2, bit16, zero);
            let hi1 = merge_hbit_avx2(_mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask), qh, mb3, bit16, zero);
            let (sc0, m0) = get_scale_min_k4(is0, scales);
            let (sc1, m1) = get_scale_min_k4(is0 + 1, scales);
            let (sc2, m2) = get_scale_min_k4(is0 + 2, scales);
            let (sc3, m3) = get_scale_min_k4(is0 + 3, scales);
            let d_sc = _mm_mul_ps(v_d, _mm_setr_ps(sc0 as f32, sc1 as f32, sc2 as f32, sc3 as f32));
            let m_sc = _mm_mul_ps(v_dmin, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32));
            let base_x = b * 8 + is0;
            for bi in 0..b_cnt {
                let xq_slice = *xs_q8.get_unchecked(bi);
                let x0 = xq_slice.get_unchecked(base_x);
                let x1 = xq_slice.get_unchecked(base_x + 1);
                let x2 = xq_slice.get_unchecked(base_x + 2);
                let x3 = xq_slice.get_unchecked(base_x + 3);
                let p0 = dpbusd_avx2(lo0, _mm256_load_si256(x0.qs.as_ptr() as *const __m256i), ones);
                let p1 = dpbusd_avx2(hi0, _mm256_load_si256(x1.qs.as_ptr() as *const __m256i), ones);
                let p2 = dpbusd_avx2(lo1, _mm256_load_si256(x2.qs.as_ptr() as *const __m256i), ones);
                let p3 = dpbusd_avx2(hi1, _mm256_load_si256(x3.qs.as_ptr() as *const __m256i), ones);
                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
                let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);
                accs[bi] = _mm_fmadd_ps(d_sc, _mm_mul_ps(v_xd, sums4), accs[bi]);
                accs[bi] = _mm_fnmadd_ps(m_sc, v_xs, accs[bi]);
            }
        }
    }
    for bi in 0..b_cnt {
        *outs.get_unchecked_mut(bi) = hsum128_ps_avx2(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn vec_dot_q6_k_multi_avx2(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb_k = xs_q8[0].len() / 8;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_2 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_ps(32.0);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let ones = _mm256_set1_epi16(1);
    let w_ptr = w_row.as_ptr();
    let mut accs = [_mm256_setzero_ps(); 16];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 210);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 1) * 210 + 128) as *const i8, _MM_HINT_T0);
        }
        let v_d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((blk.add(208) as *const u16).read_unaligned() as i32)));
        for half in 0..2 {
            let ql0 = _mm256_loadu_si256(blk.add(half * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(blk.add(half * 64 + 32) as *const __m256i);
            let qhv = _mm256_loadu_si256(blk.add(128 + half * 32) as *const __m256i);
            let u0 = _mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, mask_2)));
            let u1 = _mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qhv), mask_2)));
            let u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qhv), mask_2)));
            let u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qhv), mask_2)));
            let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk.add(192 + half * 8) as *const __m128i), deinterleave);
            let d_sc = _mm256_mul_ps(v_d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc8)));
            let base_x = b * 8 + half * 4;
            for bi in 0..b_cnt {
                let xq_slice = *xs_q8.get_unchecked(bi);
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);
                let p0 = dpbusd_avx2(u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i), ones);
                let p1 = dpbusd_avx2(u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i), ones);
                let p2 = dpbusd_avx2(u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i), ones);
                let p3 = dpbusd_avx2(u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i), ones);
                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);
                accs[bi] = _mm256_fmadd_ps(d_sc, _mm256_fmsub_ps(xd8, sums_f, _mm256_mul_ps(c32, xs8)), accs[bi]);
            }
        }
    }
    for bi in 0..b_cnt {
        *outs.get_unchecked_mut(bi) = hsum256_ps_avx2(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn vec_dot_q2_k_multi_avx2(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb_k = xs_q8[0].len() / 8;
    let mask = _mm256_set1_epi8(0x03);
    let mask_lo4 = _mm_set1_epi8(0x0F);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let ones = _mm256_set1_epi16(1);
    let w_ptr = w_row.as_ptr();
    let mut accs = [_mm256_setzero_ps(); 16];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 84);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 84) as *const i8, _MM_HINT_T0);
        }
        let dd_ps = _mm_cvtph_ps(_mm_cvtsi32_si128((blk.add(80) as *const u32).read_unaligned() as i32));
        let v_d = _mm256_broadcastss_ps(dd_ps);
        let v_dmin = _mm256_broadcastss_ps(_mm_shuffle_ps::<1>(dd_ps, dd_ps));
        for half in 0..2 {
            let q0 = _mm256_loadu_si256(blk.add(16 + half * 32) as *const __m256i);
            let u0 = _mm256_and_si256(q0, mask);
            let u1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask);
            let u2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask);
            let u3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask);
            let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk.add(half * 8) as *const __m128i), deinterleave);
            let d_sc = _mm256_mul_ps(v_d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sc8, mask_lo4))));
            let m_sc = _mm256_mul_ps(v_dmin, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(sc8), mask_lo4))));
            let base_x = b * 8 + half * 4;
            for bi in 0..b_cnt {
                let xq_slice = *xs_q8.get_unchecked(bi);
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);
                let p0 = dpbusd_avx2(u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i), ones);
                let p1 = dpbusd_avx2(u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i), ones);
                let p2 = dpbusd_avx2(u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i), ones);
                let p3 = dpbusd_avx2(u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i), ones);
                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);
                accs[bi] = _mm256_fmadd_ps(d_sc, _mm256_mul_ps(xd8, sums_f), accs[bi]);
                accs[bi] = _mm256_fnmadd_ps(m_sc, xs8, accs[bi]);
            }
        }
    }
    for bi in 0..b_cnt {
        *outs.get_unchecked_mut(bi) = hsum256_ps_avx2(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn vec_dot_q3_k_multi_avx2(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb_k = xs_q8[0].len() / 8;
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let mask3 = _mm256_set1_epi8(0x03);
    let four = _mm256_set1_epi8(4);
    let four_f = _mm256_set1_ps(4.0);
    let bias32 = _mm256_set1_epi32(32);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let w_ptr = w_row.as_ptr();
    let mut accs = [_mm256_setzero_ps(); 16];
    for b in 0..nb_k {
        let blk = w_ptr.add(b * 110);
        if b + 1 < nb_k {
            _mm_prefetch(w_ptr.add((b + 1) * 110) as *const i8, _MM_HINT_T0);
        }
        let v_dall = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((blk.add(108) as *const u16).read_unaligned() as i32)));
        let a0 = (blk.add(96) as *const u32).read_unaligned();
        let a1 = (blk.add(100) as *const u32).read_unaligned();
        let tmp = (blk.add(104) as *const u32).read_unaligned();
        let sc_halves = [
            (((a0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4)) as u64)
                | ((((a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4)) as u64) << 32),
            ((((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4)) as u64)
                | (((((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4)) as u64) << 32),
        ];
        let hm = _mm256_loadu_si256(blk as *const __m256i);
        let mut m_bit = 1i8;
        for half in 0..2 {
            let q0 = _mm256_loadu_si256(blk.add(32 + half * 32) as *const __m256i);
            let mb0 = _mm256_set1_epi8(m_bit); m_bit = m_bit.wrapping_shl(1);
            let mb1 = _mm256_set1_epi8(m_bit); m_bit = m_bit.wrapping_shl(1);
            let mb2 = _mm256_set1_epi8(m_bit); m_bit = m_bit.wrapping_shl(1);
            let mb3 = _mm256_set1_epi8(m_bit); m_bit = m_bit.wrapping_shl(1);
            let u0 = merge_hbit_avx2(_mm256_and_si256(q0, mask3), hm, mb0, four, zero);
            let u1 = merge_hbit_avx2(_mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask3), hm, mb1, four, zero);
            let u2 = merge_hbit_avx2(_mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask3), hm, mb2, four, zero);
            let u3 = merge_hbit_avx2(_mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask3), hm, mb3, four, zero);
            let sc8 = _mm_shuffle_epi8(_mm_cvtsi64_si128(sc_halves[half] as i64), deinterleave);
            let dl_v = _mm256_mul_ps(v_dall, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(sc8), bias32)));
            let base_x = b * 8 + half * 4;
            for bi in 0..b_cnt {
                let xq_slice = *xs_q8.get_unchecked(bi);
                let xq0 = xq_slice.get_unchecked(base_x);
                let xq1 = xq_slice.get_unchecked(base_x + 1);
                let xq2 = xq_slice.get_unchecked(base_x + 2);
                let xq3 = xq_slice.get_unchecked(base_x + 3);
                let p0 = dpbusd_avx2(u0, _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i), ones);
                let p1 = dpbusd_avx2(u1, _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i), ones);
                let p2 = dpbusd_avx2(u2, _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i), ones);
                let p3 = dpbusd_avx2(u3, _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i), ones);
                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
                let xd8 = _mm256_set_m128(xd4, xd4);
                let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);
                accs[bi] = _mm256_fmadd_ps(dl_v, _mm256_fmsub_ps(xd8, sums_f, _mm256_mul_ps(four_f, xs8)), accs[bi]);
            }
        }
    }
    for bi in 0..b_cnt {
        *outs.get_unchecked_mut(bi) = hsum256_ps_avx2(accs[bi]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn vec_dot_q8_0_multi_avx2(w_row: &[u8], xs_q8: &[&[CpuQ8Block]], outs: &mut [f32]) {
    use std::arch::x86_64::*;
    let b_cnt = xs_q8.len();
    let nb = xs_q8[0].len();
    let ones = _mm256_set1_epi16(1);
    let w_ptr = w_row.as_ptr();
    let mut accs = [_mm_setzero_ps(); 16];
    let mut b = 0usize;
    while b + 4 <= nb {
        let p0 = w_ptr.add(b * 34);
        let p1 = w_ptr.add((b + 1) * 34);
        let p2 = w_ptr.add((b + 2) * 34);
        let p3 = w_ptr.add((b + 3) * 34);
        if b + 8 <= nb {
            _mm_prefetch(w_ptr.add((b + 4) * 34) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_ptr.add((b + 6) * 34) as *const i8, _MM_HINT_T0);
        }
        let d_u64 = ((p0 as *const u16).read_unaligned() as u64)
            | (((p1 as *const u16).read_unaligned() as u64) << 16)
            | (((p2 as *const u16).read_unaligned() as u64) << 32)
            | (((p3 as *const u16).read_unaligned() as u64) << 48);
        let v_wd = _mm_cvtph_ps(_mm_cvtsi64_si128(d_u64 as i64));
        let w0 = _mm256_loadu_si256(p0.add(2) as *const __m256i);
        let w1 = _mm256_loadu_si256(p1.add(2) as *const __m256i);
        let w2 = _mm256_loadu_si256(p2.add(2) as *const __m256i);
        let w3 = _mm256_loadu_si256(p3.add(2) as *const __m256i);
        for bi in 0..b_cnt {
            let xq_slice = *xs_q8.get_unchecked(bi);
            let x0 = xq_slice.get_unchecked(b);
            let x1 = xq_slice.get_unchecked(b + 1);
            let x2 = xq_slice.get_unchecked(b + 2);
            let x3 = xq_slice.get_unchecked(b + 3);
            let dp0 = dpbusd_i8_avx2(w0, _mm256_load_si256(x0.qs.as_ptr() as *const __m256i), ones);
            let dp1 = dpbusd_i8_avx2(w1, _mm256_load_si256(x1.qs.as_ptr() as *const __m256i), ones);
            let dp2 = dpbusd_i8_avx2(w2, _mm256_load_si256(x2.qs.as_ptr() as *const __m256i), ones);
            let dp3 = dpbusd_i8_avx2(w3, _mm256_load_si256(x3.qs.as_ptr() as *const __m256i), ones);
            let h = _mm256_hadd_epi32(_mm256_hadd_epi32(dp0, dp1), _mm256_hadd_epi32(dp2, dp3));
            let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
            let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            accs[bi] = _mm_fmadd_ps(_mm_mul_ps(v_wd, v_xd), sums4, accs[bi]);
        }
        b += 4;
    }
    for bi in 0..b_cnt {
        *outs.get_unchecked_mut(bi) = hsum128_ps_avx2(accs[bi]);
    }
    while b < nb {
        let p = w_ptr.add(b * 34);
        let wd = f16_to_f32((p as *const u16).read_unaligned());
        let wv = _mm256_loadu_si256(p.add(2) as *const __m256i);
        for bi in 0..b_cnt {
            let xq = xs_q8[bi].get_unchecked(b);
            let dp = dpbusd_i8_avx2(wv, _mm256_load_si256(xq.qs.as_ptr() as *const __m256i), ones);
            let lo = _mm256_castsi256_si128(dp);
            let hi = _mm256_extracti128_si256::<1>(dp);
            let s = _mm_add_epi32(lo, hi);
            let s = _mm_add_epi32(s, _mm_srli_si128::<8>(s));
            let s = _mm_add_epi32(s, _mm_srli_si128::<4>(s));
            *outs.get_unchecked_mut(bi) += wd * xq.d * _mm_cvtsi128_si32(s) as f32;
        }
        b += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn vec_dot_q4_k_2row_avx2(w0: &[u8], w1: &[u8], x_q8: &[CpuQ8Block]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let p0_base = w0.as_ptr();
    let p1_base = w1.as_ptr();
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    for b in 0..nb_k {
        let blk0 = p0_base.add(b * 144);
        let blk1 = p1_base.add(b * 144);
        if b + 1 < nb_k {
            _mm_prefetch(p0_base.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p0_base.add((b + 1) * 144 + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 144 + 64) as *const i8, _MM_HINT_T0);
        }
        let dd0 = _mm_cvtph_ps(_mm_cvtsi32_si128((blk0 as *const u32).read_unaligned() as i32));
        let vd0 = _mm_shuffle_ps::<0x00>(dd0, dd0);
        let vm0 = _mm_shuffle_ps::<0x55>(dd0, dd0);
        let sc0_raw = std::slice::from_raw_parts(blk0.add(4), 12);
        let dd1 = _mm_cvtph_ps(_mm_cvtsi32_si128((blk1 as *const u32).read_unaligned() as i32));
        let vd1 = _mm_shuffle_ps::<0x00>(dd1, dd1);
        let vm1 = _mm_shuffle_ps::<0x55>(dd1, dd1);
        let sc1_raw = std::slice::from_raw_parts(blk1.add(4), 12);
        for half in 0..2 {
            let c0 = half * 2;
            let is0 = half * 4;
            let base_x = b * 8 + is0;
            let x0 = x_q8.get_unchecked(base_x);
            let x1 = x_q8.get_unchecked(base_x + 1);
            let x2 = x_q8.get_unchecked(base_x + 2);
            let x3 = x_q8.get_unchecked(base_x + 3);
            let xv0 = _mm256_load_si256(x0.qs.as_ptr() as *const __m256i);
            let xv1 = _mm256_load_si256(x1.qs.as_ptr() as *const __m256i);
            let xv2 = _mm256_load_si256(x2.qs.as_ptr() as *const __m256i);
            let xv3 = _mm256_load_si256(x3.qs.as_ptr() as *const __m256i);
            let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);
            for (blk, vd, vm, sc_raw, acc) in [(blk0, vd0, vm0, sc0_raw, &mut acc0), (blk1, vd1, vm1, sc1_raw, &mut acc1)] {
                let qv0 = _mm256_loadu_si256(blk.add(16 + c0 * 32) as *const __m256i);
                let qv1 = _mm256_loadu_si256(blk.add(16 + (c0 + 1) * 32) as *const __m256i);
                let p0 = dpbusd_avx2(_mm256_and_si256(qv0, mask), xv0, ones);
                let p1 = dpbusd_avx2(_mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask), xv1, ones);
                let p2 = dpbusd_avx2(_mm256_and_si256(qv1, mask), xv2, ones);
                let p3 = dpbusd_avx2(_mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask), xv3, ones);
                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let (s0, m0) = get_scale_min_k4(is0, sc_raw);
                let (s1, m1) = get_scale_min_k4(is0 + 1, sc_raw);
                let (s2, m2) = get_scale_min_k4(is0 + 2, sc_raw);
                let (s3, m3) = get_scale_min_k4(is0 + 3, sc_raw);
                *acc = _mm_fmadd_ps(_mm_mul_ps(vd, _mm_setr_ps(s0 as f32, s1 as f32, s2 as f32, s3 as f32)), _mm_mul_ps(v_xd, sums4), *acc);
                *acc = _mm_fnmadd_ps(_mm_mul_ps(vm, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32)), v_xs, *acc);
            }
        }
    }
    (hsum128_ps_avx2(acc0), hsum128_ps_avx2(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn vec_dot_q5_k_2row_avx2(w0: &[u8], w1: &[u8], x_q8: &[CpuQ8Block]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let p0_base = w0.as_ptr();
    let p1_base = w1.as_ptr();
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    for b in 0..nb_k {
        let blk0 = p0_base.add(b * 176);
        let blk1 = p1_base.add(b * 176);
        if b + 1 < nb_k {
            _mm_prefetch(p0_base.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p0_base.add((b + 1) * 176 + 112) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 176 + 112) as *const i8, _MM_HINT_T0);
        }
        let dd0 = _mm_cvtph_ps(_mm_cvtsi32_si128((blk0 as *const u32).read_unaligned() as i32));
        let vd0 = _mm_shuffle_ps::<0x00>(dd0, dd0);
        let vm0 = _mm_shuffle_ps::<0x55>(dd0, dd0);
        let sc0_raw = std::slice::from_raw_parts(blk0.add(4), 12);
        let qh0 = _mm256_loadu_si256(blk0.add(16) as *const __m256i);
        let dd1 = _mm_cvtph_ps(_mm_cvtsi32_si128((blk1 as *const u32).read_unaligned() as i32));
        let vd1 = _mm_shuffle_ps::<0x00>(dd1, dd1);
        let vm1 = _mm_shuffle_ps::<0x55>(dd1, dd1);
        let sc1_raw = std::slice::from_raw_parts(blk1.add(4), 12);
        let qh1 = _mm256_loadu_si256(blk1.add(16) as *const __m256i);
        let mut u_bit: u8 = 1;
        for half in 0..2 {
            let c0 = half * 2;
            let is0 = half * 4;
            let base_x = b * 8 + is0;
            let x0 = x_q8.get_unchecked(base_x);
            let x1 = x_q8.get_unchecked(base_x + 1);
            let x2 = x_q8.get_unchecked(base_x + 2);
            let x3 = x_q8.get_unchecked(base_x + 3);
            let xv0 = _mm256_load_si256(x0.qs.as_ptr() as *const __m256i);
            let xv1 = _mm256_load_si256(x1.qs.as_ptr() as *const __m256i);
            let xv2 = _mm256_load_si256(x2.qs.as_ptr() as *const __m256i);
            let xv3 = _mm256_load_si256(x3.qs.as_ptr() as *const __m256i);
            let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);
            let mb0 = _mm256_set1_epi8(u_bit as i8);
            let mb1 = _mm256_set1_epi8(u_bit.wrapping_shl(1) as i8);
            let mb2 = _mm256_set1_epi8(u_bit.wrapping_shl(2) as i8);
            let mb3 = _mm256_set1_epi8(u_bit.wrapping_shl(3) as i8);
            u_bit = u_bit.wrapping_shl(4);
            for (blk, qh, vd, vm, sc_raw, acc) in [(blk0, qh0, vd0, vm0, sc0_raw, &mut acc0), (blk1, qh1, vd1, vm1, sc1_raw, &mut acc1)] {
                let qv0 = _mm256_loadu_si256(blk.add(48 + c0 * 32) as *const __m256i);
                let qv1 = _mm256_loadu_si256(blk.add(48 + (c0 + 1) * 32) as *const __m256i);
                let p0 = dpbusd_avx2(merge_hbit_avx2(_mm256_and_si256(qv0, mask), qh, mb0, bit16, zero), xv0, ones);
                let p1 = dpbusd_avx2(merge_hbit_avx2(_mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask), qh, mb1, bit16, zero), xv1, ones);
                let p2 = dpbusd_avx2(merge_hbit_avx2(_mm256_and_si256(qv1, mask), qh, mb2, bit16, zero), xv2, ones);
                let p3 = dpbusd_avx2(merge_hbit_avx2(_mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask), qh, mb3, bit16, zero), xv3, ones);
                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let (s0, m0) = get_scale_min_k4(is0, sc_raw);
                let (s1, m1) = get_scale_min_k4(is0 + 1, sc_raw);
                let (s2, m2) = get_scale_min_k4(is0 + 2, sc_raw);
                let (s3, m3) = get_scale_min_k4(is0 + 3, sc_raw);
                *acc = _mm_fmadd_ps(_mm_mul_ps(vd, _mm_setr_ps(s0 as f32, s1 as f32, s2 as f32, s3 as f32)), _mm_mul_ps(v_xd, sums4), *acc);
                *acc = _mm_fnmadd_ps(_mm_mul_ps(vm, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32)), v_xs, *acc);
            }
        }
    }
    (hsum128_ps_avx2(acc0), hsum128_ps_avx2(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn vec_dot_q6_k_2row_avx2(w0: &[u8], w1: &[u8], x_q8: &[CpuQ8Block]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_2 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_ps(32.0);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let ones = _mm256_set1_epi16(1);
    let p0_base = w0.as_ptr();
    let p1_base = w1.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for b in 0..nb_k {
        let blk0 = p0_base.add(b * 210);
        let blk1 = p1_base.add(b * 210);
        if b + 1 < nb_k {
            _mm_prefetch(p0_base.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p0_base.add((b + 1) * 210 + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 210 + 128) as *const i8, _MM_HINT_T0);
        }
        let vd0 = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((blk0.add(208) as *const u16).read_unaligned() as i32)));
        let vd1 = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((blk1.add(208) as *const u16).read_unaligned() as i32)));
        for half in 0..2 {
            let base_x = b * 8 + half * 4;
            let xq0 = x_q8.get_unchecked(base_x);
            let xq1 = x_q8.get_unchecked(base_x + 1);
            let xq2 = x_q8.get_unchecked(base_x + 2);
            let xq3 = x_q8.get_unchecked(base_x + 3);
            let xv0 = _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i);
            let xv1 = _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i);
            let xv2 = _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i);
            let xv3 = _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i);
            let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
            let xd8 = _mm256_set_m128(xd4, xd4);
            let xs32 = _mm256_mul_ps(c32, _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1));
            for (blk, vd, acc) in [(blk0, vd0, &mut acc0), (blk1, vd1, &mut acc1)] {
                let ql0 = _mm256_loadu_si256(blk.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(blk.add(half * 64 + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(blk.add(128 + half * 32) as *const __m256i);
                let u0 = _mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, mask_2)));
                let u1 = _mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qhv), mask_2)));
                let u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qhv), mask_2)));
                let u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qhv), mask_2)));
                let p0 = dpbusd_avx2(u0, xv0, ones);
                let p1 = dpbusd_avx2(u1, xv1, ones);
                let p2 = dpbusd_avx2(u2, xv2, ones);
                let p3 = dpbusd_avx2(u3, xv3, ones);
                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk.add(192 + half * 8) as *const __m128i), deinterleave);
                let sc_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc8));
                *acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, sc_f), _mm256_fmsub_ps(xd8, sums_f, xs32), *acc);
            }
        }
    }
    (hsum256_ps_avx2(acc0), hsum256_ps_avx2(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn vec_dot_q8_0_2row_avx2(w0: &[u8], w1: &[u8], x_q8: &[CpuQ8Block]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb = x_q8.len();
    let ones = _mm256_set1_epi16(1);
    let p0_base = w0.as_ptr();
    let p1_base = w1.as_ptr();
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut b = 0usize;
    while b + 4 <= nb {
        let x0 = x_q8.get_unchecked(b);
        let x1 = x_q8.get_unchecked(b + 1);
        let x2 = x_q8.get_unchecked(b + 2);
        let x3 = x_q8.get_unchecked(b + 3);
        let xv0 = _mm256_load_si256(x0.qs.as_ptr() as *const __m256i);
        let xv1 = _mm256_load_si256(x1.qs.as_ptr() as *const __m256i);
        let xv2 = _mm256_load_si256(x2.qs.as_ptr() as *const __m256i);
        let xv3 = _mm256_load_si256(x3.qs.as_ptr() as *const __m256i);
        let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
        for (p_base, acc) in [(p0_base, &mut acc0), (p1_base, &mut acc1)] {
            let q0 = p_base.add(b * 34);
            let q1 = p_base.add((b + 1) * 34);
            let q2 = p_base.add((b + 2) * 34);
            let q3 = p_base.add((b + 3) * 34);
            if b + 8 <= nb {
                _mm_prefetch(p_base.add((b + 4) * 34) as *const i8, _MM_HINT_T0);
            }
            let d_u64 = ((q0 as *const u16).read_unaligned() as u64)
                | (((q1 as *const u16).read_unaligned() as u64) << 16)
                | (((q2 as *const u16).read_unaligned() as u64) << 32)
                | (((q3 as *const u16).read_unaligned() as u64) << 48);
            let v_wd = _mm_cvtph_ps(_mm_cvtsi64_si128(d_u64 as i64));
            let dp0 = dpbusd_i8_avx2(_mm256_loadu_si256(q0.add(2) as *const __m256i), xv0, ones);
            let dp1 = dpbusd_i8_avx2(_mm256_loadu_si256(q1.add(2) as *const __m256i), xv1, ones);
            let dp2 = dpbusd_i8_avx2(_mm256_loadu_si256(q2.add(2) as *const __m256i), xv2, ones);
            let dp3 = dpbusd_i8_avx2(_mm256_loadu_si256(q3.add(2) as *const __m256i), xv3, ones);
            let h = _mm256_hadd_epi32(_mm256_hadd_epi32(dp0, dp1), _mm256_hadd_epi32(dp2, dp3));
            let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
            *acc = _mm_fmadd_ps(_mm_mul_ps(v_wd, v_xd), sums4, *acc);
        }
        b += 4;
    }
    let mut o0 = hsum128_ps_avx2(acc0);
    let mut o1 = hsum128_ps_avx2(acc1);
    while b < nb {
        let xq = x_q8.get_unchecked(b);
        let xv = _mm256_load_si256(xq.qs.as_ptr() as *const __m256i);
        let q0 = p0_base.add(b * 34);
        let q1 = p1_base.add(b * 34);
        for (qp, out) in [(q0, &mut o0), (q1, &mut o1)] {
            let dp = dpbusd_i8_avx2(_mm256_loadu_si256(qp.add(2) as *const __m256i), xv, ones);
            let lo = _mm256_castsi256_si128(dp);
            let hi = _mm256_extracti128_si256::<1>(dp);
            let s = _mm_add_epi32(lo, hi);
            let s = _mm_add_epi32(s, _mm_srli_si128::<8>(s));
            let s = _mm_add_epi32(s, _mm_srli_si128::<4>(s));
            *out += f16_to_f32((qp as *const u16).read_unaligned()) * xq.d * _mm_cvtsi128_si32(s) as f32;
        }
        b += 1;
    }
    (o0, o1)
}

/// Fast multi-batch dot product with pre-resolved SIMD flag (zero per-row feature check!).
#[inline]
pub fn vec_dot_quant_multi_dispatched(
    has_vnni: bool,
    ty: GgmlType,
    w_row: &[u8],
    xs_f32: &[&[f32]],
    xs_q8: &[&[CpuQ8Block]],
    outs: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_vnni {
        unsafe {
            match ty {
                GgmlType::Q2K => { vec_dot_q2_k_multi_vnni(w_row, xs_q8, outs); return; }
                GgmlType::Q3K => { vec_dot_q3_k_multi_vnni(w_row, xs_q8, outs); return; }
                GgmlType::Q4_0 => { vec_dot_q4_0_multi_vnni(w_row, xs_q8, outs); return; }
                GgmlType::Q4K => { vec_dot_q4_k_multi_vnni(w_row, xs_q8, outs); return; }
                GgmlType::Q5K => { vec_dot_q5_k_multi_vnni(w_row, xs_q8, outs); return; }
                GgmlType::Q6K => { vec_dot_q6_k_multi_vnni(w_row, xs_q8, outs); return; }
                GgmlType::Q8_0 => { vec_dot_q8_0_multi_vnni(w_row, xs_q8, outs); return; }
                GgmlType::MXFP4 => { vec_dot_mxfp4_multi_vnni(w_row, xs_q8, outs); return; }
                _ => {}
            }
        }
    } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma") {
        unsafe {
            match ty {
                GgmlType::Q2K => { vec_dot_q2_k_multi_avx2(w_row, xs_q8, outs); return; }
                GgmlType::Q3K => { vec_dot_q3_k_multi_avx2(w_row, xs_q8, outs); return; }
                GgmlType::Q4K => { vec_dot_q4_k_multi_avx2(w_row, xs_q8, outs); return; }
                GgmlType::Q5K => { vec_dot_q5_k_multi_avx2(w_row, xs_q8, outs); return; }
                GgmlType::Q6K => { vec_dot_q6_k_multi_avx2(w_row, xs_q8, outs); return; }
                GgmlType::Q8_0 => { vec_dot_q8_0_multi_avx2(w_row, xs_q8, outs); return; }
                _ => {}
            }
        }
    }
    for b in 0..xs_f32.len() {
        outs[b] = vec_dot_quant_fast(ty, w_row, xs_f32[b], xs_q8[b]);
    }
}

/// Fast 2-row paired B=1 AVX-512 VNNI dot products: loads `x_q8` + `xd`/`xs` ONCE into YMM
/// registers and computes BOTH `(dot(w0, x), dot(w1, x))` with 2 independent FMA/VNNI chains!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q4_k_2row_vnni(w0: &[u8], w1: &[u8], x_q8: &[CpuQ8Block]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let p0_base = w0.as_ptr();
    let p1_base = w1.as_ptr();
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    for b in 0..nb_k {
        let blk0 = p0_base.add(b * 144);
        let blk1 = p1_base.add(b * 144);
        if b + 1 < nb_k {
            _mm_prefetch(p0_base.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p0_base.add((b + 1) * 144 + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 144 + 64) as *const i8, _MM_HINT_T0);
        }
        let dd0 = _mm_cvtph_ps(_mm_cvtsi32_si128((blk0 as *const u32).read_unaligned() as i32));
        let vd0 = _mm_shuffle_ps::<0x00>(dd0, dd0);
        let vm0 = _mm_shuffle_ps::<0x55>(dd0, dd0);
        let sc0_raw = std::slice::from_raw_parts(blk0.add(4), 12);

        let dd1 = _mm_cvtph_ps(_mm_cvtsi32_si128((blk1 as *const u32).read_unaligned() as i32));
        let vd1 = _mm_shuffle_ps::<0x00>(dd1, dd1);
        let vm1 = _mm_shuffle_ps::<0x55>(dd1, dd1);
        let sc1_raw = std::slice::from_raw_parts(blk1.add(4), 12);

        for half in 0..2 {
            let c0 = half * 2;
            let is0 = half * 4;
            let base_x = b * 8 + is0;
            let x0 = x_q8.get_unchecked(base_x);
            let x1 = x_q8.get_unchecked(base_x + 1);
            let x2 = x_q8.get_unchecked(base_x + 2);
            let x3 = x_q8.get_unchecked(base_x + 3);
            let xv0 = _mm256_load_si256(x0.qs.as_ptr() as *const __m256i);
            let xv1 = _mm256_load_si256(x1.qs.as_ptr() as *const __m256i);
            let xv2 = _mm256_load_si256(x2.qs.as_ptr() as *const __m256i);
            let xv3 = _mm256_load_si256(x3.qs.as_ptr() as *const __m256i);
            let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);

            // Row 0
            {
                let qv0 = _mm256_loadu_si256(blk0.add(16 + c0 * 32) as *const __m256i);
                let qv1 = _mm256_loadu_si256(blk0.add(16 + (c0 + 1) * 32) as *const __m256i);
                let p0 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(qv0, mask), xv0);
                let p1 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask), xv1);
                let p2 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(qv1, mask), xv2);
                let p3 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask), xv3);
                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let (s0, m0) = get_scale_min_k4(is0, sc0_raw);
                let (s1, m1) = get_scale_min_k4(is0 + 1, sc0_raw);
                let (s2, m2) = get_scale_min_k4(is0 + 2, sc0_raw);
                let (s3, m3) = get_scale_min_k4(is0 + 3, sc0_raw);
                acc0 = _mm_fmadd_ps(_mm_mul_ps(vd0, _mm_setr_ps(s0 as f32, s1 as f32, s2 as f32, s3 as f32)), _mm_mul_ps(v_xd, sums4), acc0);
                acc0 = _mm_fnmadd_ps(_mm_mul_ps(vm0, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32)), v_xs, acc0);
            }
            // Row 1 (reuses xv0..xv3, v_xd, v_xs from registers!)
            {
                let qv0 = _mm256_loadu_si256(blk1.add(16 + c0 * 32) as *const __m256i);
                let qv1 = _mm256_loadu_si256(blk1.add(16 + (c0 + 1) * 32) as *const __m256i);
                let p0 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(qv0, mask), xv0);
                let p1 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask), xv1);
                let p2 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(qv1, mask), xv2);
                let p3 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask), xv3);
                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let (s0, m0) = get_scale_min_k4(is0, sc1_raw);
                let (s1, m1) = get_scale_min_k4(is0 + 1, sc1_raw);
                let (s2, m2) = get_scale_min_k4(is0 + 2, sc1_raw);
                let (s3, m3) = get_scale_min_k4(is0 + 3, sc1_raw);
                acc1 = _mm_fmadd_ps(_mm_mul_ps(vd1, _mm_setr_ps(s0 as f32, s1 as f32, s2 as f32, s3 as f32)), _mm_mul_ps(v_xd, sums4), acc1);
                acc1 = _mm_fnmadd_ps(_mm_mul_ps(vm1, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32)), v_xs, acc1);
            }
        }
    }
    (hsum128_ps(acc0), hsum128_ps(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q5_k_2row_vnni(w0: &[u8], w1: &[u8], x_q8: &[CpuQ8Block]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    let mask = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let zero = _mm256_setzero_si256();
    let p0_base = w0.as_ptr();
    let p1_base = w1.as_ptr();
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    for b in 0..nb_k {
        let blk0 = p0_base.add(b * 176);
        let blk1 = p1_base.add(b * 176);
        if b + 1 < nb_k {
            _mm_prefetch(p0_base.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p0_base.add((b + 1) * 176 + 112) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 176) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 176 + 112) as *const i8, _MM_HINT_T0);
        }
        let dd0 = _mm_cvtph_ps(_mm_cvtsi32_si128((blk0 as *const u32).read_unaligned() as i32));
        let vd0 = _mm_shuffle_ps::<0x00>(dd0, dd0);
        let vm0 = _mm_shuffle_ps::<0x55>(dd0, dd0);
        let sc0_raw = std::slice::from_raw_parts(blk0.add(4), 12);
        let qh0 = _mm256_loadu_si256(blk0.add(16) as *const __m256i);

        let dd1 = _mm_cvtph_ps(_mm_cvtsi32_si128((blk1 as *const u32).read_unaligned() as i32));
        let vd1 = _mm_shuffle_ps::<0x00>(dd1, dd1);
        let vm1 = _mm_shuffle_ps::<0x55>(dd1, dd1);
        let sc1_raw = std::slice::from_raw_parts(blk1.add(4), 12);
        let qh1 = _mm256_loadu_si256(blk1.add(16) as *const __m256i);

        let mut u_bit: u8 = 1;
        for half in 0..2 {
            let c0 = half * 2;
            let is0 = half * 4;
            let base_x = b * 8 + is0;
            let x0 = x_q8.get_unchecked(base_x);
            let x1 = x_q8.get_unchecked(base_x + 1);
            let x2 = x_q8.get_unchecked(base_x + 2);
            let x3 = x_q8.get_unchecked(base_x + 3);
            let xv0 = _mm256_load_si256(x0.qs.as_ptr() as *const __m256i);
            let xv1 = _mm256_load_si256(x1.qs.as_ptr() as *const __m256i);
            let xv2 = _mm256_load_si256(x2.qs.as_ptr() as *const __m256i);
            let xv3 = _mm256_load_si256(x3.qs.as_ptr() as *const __m256i);
            let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
            let v_xs = _mm_setr_ps(x0.s, x1.s, x2.s, x3.s);

            let mb0 = _mm256_set1_epi8(u_bit as i8);
            let mb1 = _mm256_set1_epi8(u_bit.wrapping_shl(1) as i8);
            let mb2 = _mm256_set1_epi8(u_bit.wrapping_shl(2) as i8);
            let mb3 = _mm256_set1_epi8(u_bit.wrapping_shl(3) as i8);
            u_bit = u_bit.wrapping_shl(4);

            // Row 0
            {
                let qv0 = _mm256_loadu_si256(blk0.add(48 + c0 * 32) as *const __m256i);
                let qv1 = _mm256_loadu_si256(blk0.add(48 + (c0 + 1) * 32) as *const __m256i);
                let l0 = _mm256_and_si256(qv0, mask);
                let h0 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask);
                let l1 = _mm256_and_si256(qv1, mask);
                let h1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask);
                let p0 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l0, _mm256_test_epi8_mask(qh0, mb0), l0, bit16), xv0);
                let p1 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(h0, _mm256_test_epi8_mask(qh0, mb1), h0, bit16), xv1);
                let p2 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l1, _mm256_test_epi8_mask(qh0, mb2), l1, bit16), xv2);
                let p3 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(h1, _mm256_test_epi8_mask(qh0, mb3), h1, bit16), xv3);
                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let (s0, m0) = get_scale_min_k4(is0, sc0_raw);
                let (s1, m1) = get_scale_min_k4(is0 + 1, sc0_raw);
                let (s2, m2) = get_scale_min_k4(is0 + 2, sc0_raw);
                let (s3, m3) = get_scale_min_k4(is0 + 3, sc0_raw);
                acc0 = _mm_fmadd_ps(_mm_mul_ps(vd0, _mm_setr_ps(s0 as f32, s1 as f32, s2 as f32, s3 as f32)), _mm_mul_ps(v_xd, sums4), acc0);
                acc0 = _mm_fnmadd_ps(_mm_mul_ps(vm0, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32)), v_xs, acc0);
            }
            // Row 1
            {
                let qv0 = _mm256_loadu_si256(blk1.add(48 + c0 * 32) as *const __m256i);
                let qv1 = _mm256_loadu_si256(blk1.add(48 + (c0 + 1) * 32) as *const __m256i);
                let l0 = _mm256_and_si256(qv0, mask);
                let h0 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv0), mask);
                let l1 = _mm256_and_si256(qv1, mask);
                let h1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv1), mask);
                let p0 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l0, _mm256_test_epi8_mask(qh1, mb0), l0, bit16), xv0);
                let p1 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(h0, _mm256_test_epi8_mask(qh1, mb1), h0, bit16), xv1);
                let p2 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l1, _mm256_test_epi8_mask(qh1, mb2), l1, bit16), xv2);
                let p3 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(h1, _mm256_test_epi8_mask(qh1, mb3), h1, bit16), xv3);
                let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
                let (s0, m0) = get_scale_min_k4(is0, sc1_raw);
                let (s1, m1) = get_scale_min_k4(is0 + 1, sc1_raw);
                let (s2, m2) = get_scale_min_k4(is0 + 2, sc1_raw);
                let (s3, m3) = get_scale_min_k4(is0 + 3, sc1_raw);
                acc1 = _mm_fmadd_ps(_mm_mul_ps(vd1, _mm_setr_ps(s0 as f32, s1 as f32, s2 as f32, s3 as f32)), _mm_mul_ps(v_xd, sums4), acc1);
                acc1 = _mm_fnmadd_ps(_mm_mul_ps(vm1, _mm_setr_ps(m0 as f32, m1 as f32, m2 as f32, m3 as f32)), v_xs, acc1);
            }
        }
    }
    (hsum128_ps(acc0), hsum128_ps(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q6_k_2row_vnni(w0: &[u8], w1: &[u8], x_q8: &[CpuQ8Block]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_2 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_ps(32.0);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let zero = _mm256_setzero_si256();
    let p0_base = w0.as_ptr();
    let p1_base = w1.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for b in 0..nb_k {
        let blk0 = p0_base.add(b * 210);
        let blk1 = p1_base.add(b * 210);
        if b + 1 < nb_k {
            _mm_prefetch(p0_base.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p0_base.add((b + 1) * 210 + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 210 + 128) as *const i8, _MM_HINT_T0);
        }
        let vd0 = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((blk0.add(208) as *const u16).read_unaligned() as i32)));
        let vd1 = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((blk1.add(208) as *const u16).read_unaligned() as i32)));

        for half in 0..2 {
            let base_x = b * 8 + half * 4;
            let xq0 = x_q8.get_unchecked(base_x);
            let xq1 = x_q8.get_unchecked(base_x + 1);
            let xq2 = x_q8.get_unchecked(base_x + 2);
            let xq3 = x_q8.get_unchecked(base_x + 3);
            let xv0 = _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i);
            let xv1 = _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i);
            let xv2 = _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i);
            let xv3 = _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i);
            let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
            let xd8 = _mm256_set_m128(xd4, xd4);
            let xs32 = _mm256_mul_ps(c32, _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1));

            // Row 0
            {
                let ql0 = _mm256_loadu_si256(blk0.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(blk0.add(half * 64 + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(blk0.add(128 + half * 32) as *const __m256i);
                let u0 = _mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, mask_2)));
                let u1 = _mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qhv), mask_2)));
                let u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qhv), mask_2)));
                let u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qhv), mask_2)));
                let p0 = _mm256_dpbusd_epi32(zero, u0, xv0);
                let p1 = _mm256_dpbusd_epi32(zero, u1, xv1);
                let p2 = _mm256_dpbusd_epi32(zero, u2, xv2);
                let p3 = _mm256_dpbusd_epi32(zero, u3, xv3);
                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk0.add(192 + half * 8) as *const __m128i), deinterleave);
                let sc_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc8));
                acc0 = _mm256_fmadd_ps(_mm256_mul_ps(vd0, sc_f), _mm256_fmsub_ps(xd8, sums_f, xs32), acc0);
            }
            // Row 1
            {
                let ql0 = _mm256_loadu_si256(blk1.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(blk1.add(half * 64 + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(blk1.add(128 + half * 32) as *const __m256i);
                let u0 = _mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(qhv, mask_2)));
                let u1 = _mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qhv), mask_2)));
                let u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qhv), mask_2)));
                let u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo), _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qhv), mask_2)));
                let p0 = _mm256_dpbusd_epi32(zero, u0, xv0);
                let p1 = _mm256_dpbusd_epi32(zero, u1, xv1);
                let p2 = _mm256_dpbusd_epi32(zero, u2, xv2);
                let p3 = _mm256_dpbusd_epi32(zero, u3, xv3);
                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk1.add(192 + half * 8) as *const __m128i), deinterleave);
                let sc_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc8));
                acc1 = _mm256_fmadd_ps(_mm256_mul_ps(vd1, sc_f), _mm256_fmsub_ps(xd8, sums_f, xs32), acc1);
            }
        }
    }
    (hsum256_ps(acc0), hsum256_ps(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q2_k_2row_vnni(w0: &[u8], w1: &[u8], x_q8: &[CpuQ8Block]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    let mask = _mm256_set1_epi8(0x03);
    let mask_lo4 = _mm_set1_epi8(0x0F);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let zero = _mm256_setzero_si256();
    let p0_base = w0.as_ptr();
    let p1_base = w1.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for b in 0..nb_k {
        let blk0 = p0_base.add(b * 84);
        let blk1 = p1_base.add(b * 84);
        if b + 1 < nb_k {
            _mm_prefetch(p0_base.add((b + 1) * 84) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 84) as *const i8, _MM_HINT_T0);
        }
        let dd0 = _mm_cvtph_ps(_mm_cvtsi32_si128((blk0.add(80) as *const u32).read_unaligned() as i32));
        let vd0 = _mm256_broadcastss_ps(dd0);
        let vm0 = _mm256_broadcastss_ps(_mm_shuffle_ps::<1>(dd0, dd0));
        let dd1 = _mm_cvtph_ps(_mm_cvtsi32_si128((blk1.add(80) as *const u32).read_unaligned() as i32));
        let vd1 = _mm256_broadcastss_ps(dd1);
        let vm1 = _mm256_broadcastss_ps(_mm_shuffle_ps::<1>(dd1, dd1));
        for half in 0..2 {
            let base_x = b * 8 + half * 4;
            let xq0 = x_q8.get_unchecked(base_x);
            let xq1 = x_q8.get_unchecked(base_x + 1);
            let xq2 = x_q8.get_unchecked(base_x + 2);
            let xq3 = x_q8.get_unchecked(base_x + 3);
            let xv0 = _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i);
            let xv1 = _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i);
            let xv2 = _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i);
            let xv3 = _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i);
            let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
            let xd8 = _mm256_set_m128(xd4, xd4);
            let xs8 = _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1);

            {
                let q0 = _mm256_loadu_si256(blk0.add(16 + half * 32) as *const __m256i);
                let p0 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(q0, mask), xv0);
                let p1 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask), xv1);
                let p2 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask), xv2);
                let p3 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask), xv3);
                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk0.add(half * 8) as *const __m128i), deinterleave);
                let sc_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sc8, mask_lo4)));
                let sc_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(sc8), mask_lo4)));
                acc0 = _mm256_fmadd_ps(_mm256_mul_ps(vd0, sc_lo), _mm256_mul_ps(xd8, sums_f), acc0);
                acc0 = _mm256_fnmadd_ps(_mm256_mul_ps(vm0, sc_hi), xs8, acc0);
            }
            {
                let q0 = _mm256_loadu_si256(blk1.add(16 + half * 32) as *const __m256i);
                let p0 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(q0, mask), xv0);
                let p1 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask), xv1);
                let p2 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask), xv2);
                let p3 = _mm256_dpbusd_epi32(zero, _mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask), xv3);
                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let sc8 = _mm_shuffle_epi8(_mm_loadl_epi64(blk1.add(half * 8) as *const __m128i), deinterleave);
                let sc_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sc8, mask_lo4)));
                let sc_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(sc8), mask_lo4)));
                acc1 = _mm256_fmadd_ps(_mm256_mul_ps(vd1, sc_lo), _mm256_mul_ps(xd8, sums_f), acc1);
                acc1 = _mm256_fnmadd_ps(_mm256_mul_ps(vm1, sc_hi), xs8, acc1);
            }
        }
    }
    (hsum256_ps(acc0), hsum256_ps(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q3_k_2row_vnni(w0: &[u8], w1: &[u8], x_q8: &[CpuQ8Block]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb_k = x_q8.len() / 8;
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let mask3 = _mm256_set1_epi8(0x03);
    let four = _mm256_set1_epi8(4);
    let four_f = _mm256_set1_ps(4.0);
    let bias32 = _mm256_set1_epi32(32);
    let deinterleave = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    let zero = _mm256_setzero_si256();
    let p0_base = w0.as_ptr();
    let p1_base = w1.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for b in 0..nb_k {
        let blk0 = p0_base.add(b * 110);
        let blk1 = p1_base.add(b * 110);
        if b + 1 < nb_k {
            _mm_prefetch(p0_base.add((b + 1) * 110) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1_base.add((b + 1) * 110) as *const i8, _MM_HINT_T0);
        }
        let vd0 = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((blk0.add(108) as *const u16).read_unaligned() as i32)));
        let vd1 = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((blk1.add(108) as *const u16).read_unaligned() as i32)));

        let decode_sc = |blk: *const u8| -> [u64; 2] {
            let a0 = (blk.add(96) as *const u32).read_unaligned();
            let a1 = (blk.add(100) as *const u32).read_unaligned();
            let tmp = (blk.add(104) as *const u32).read_unaligned();
            [
                (((a0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4)) as u64)
                    | ((((a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4)) as u64) << 32),
                ((((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4)) as u64)
                    | (((((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4)) as u64) << 32),
            ]
        };
        let sc0_h = decode_sc(blk0);
        let sc1_h = decode_sc(blk1);
        let hm0 = _mm256_loadu_si256(blk0 as *const __m256i);
        let hm1 = _mm256_loadu_si256(blk1 as *const __m256i);

        let mut m_bit = 1i8;
        for half in 0..2 {
            let base_x = b * 8 + half * 4;
            let xq0 = x_q8.get_unchecked(base_x);
            let xq1 = x_q8.get_unchecked(base_x + 1);
            let xq2 = x_q8.get_unchecked(base_x + 2);
            let xq3 = x_q8.get_unchecked(base_x + 3);
            let xv0 = _mm256_load_si256(xq0.qs.as_ptr() as *const __m256i);
            let xv1 = _mm256_load_si256(xq1.qs.as_ptr() as *const __m256i);
            let xv2 = _mm256_load_si256(xq2.qs.as_ptr() as *const __m256i);
            let xv3 = _mm256_load_si256(xq3.qs.as_ptr() as *const __m256i);
            let xd4 = _mm_setr_ps(xq0.d, xq1.d, xq2.d, xq3.d);
            let xd8 = _mm256_set_m128(xd4, xd4);
            let xs4 = _mm256_mul_ps(four_f, _mm256_setr_ps(xq0.s0, xq1.s0, xq2.s0, xq3.s0, xq0.s1, xq1.s1, xq2.s1, xq3.s1));

            let mb0 = _mm256_set1_epi8(m_bit);
            let mb1 = _mm256_set1_epi8(m_bit.wrapping_shl(1));
            let mb2 = _mm256_set1_epi8(m_bit.wrapping_shl(2));
            let mb3 = _mm256_set1_epi8(m_bit.wrapping_shl(3));
            m_bit = m_bit.wrapping_shl(4);

            {
                let q0 = _mm256_loadu_si256(blk0.add(32 + half * 32) as *const __m256i);
                let l0 = _mm256_and_si256(q0, mask3);
                let l1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask3);
                let l2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask3);
                let l3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask3);
                let p0 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l0, _mm256_test_epi8_mask(hm0, mb0), l0, four), xv0);
                let p1 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l1, _mm256_test_epi8_mask(hm0, mb1), l1, four), xv1);
                let p2 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l2, _mm256_test_epi8_mask(hm0, mb2), l2, four), xv2);
                let p3 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l3, _mm256_test_epi8_mask(hm0, mb3), l3, four), xv3);
                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let sc8 = _mm_shuffle_epi8(_mm_cvtsi64_si128(sc0_h[half] as i64), deinterleave);
                let sc_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(sc8), bias32));
                acc0 = _mm256_fmadd_ps(_mm256_mul_ps(vd0, sc_f), _mm256_fmsub_ps(xd8, sums_f, xs4), acc0);
            }
            {
                let q0 = _mm256_loadu_si256(blk1.add(32 + half * 32) as *const __m256i);
                let l0 = _mm256_and_si256(q0, mask3);
                let l1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q0), mask3);
                let l2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q0), mask3);
                let l3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q0), mask3);
                let p0 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l0, _mm256_test_epi8_mask(hm1, mb0), l0, four), xv0);
                let p1 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l1, _mm256_test_epi8_mask(hm1, mb1), l1, four), xv1);
                let p2 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l2, _mm256_test_epi8_mask(hm1, mb2), l2, four), xv2);
                let p3 = _mm256_dpbusd_epi32(zero, _mm256_mask_add_epi8(l3, _mm256_test_epi8_mask(hm1, mb3), l3, four), xv3);
                let sums_f = _mm256_cvtepi32_ps(_mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3)));
                let sc8 = _mm_shuffle_epi8(_mm_cvtsi64_si128(sc1_h[half] as i64), deinterleave);
                let sc_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(sc8), bias32));
                acc1 = _mm256_fmadd_ps(_mm256_mul_ps(vd1, sc_f), _mm256_fmsub_ps(xd8, sums_f, xs4), acc1);
            }
        }
    }
    (hsum256_ps(acc0), hsum256_ps(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn vec_dot_q8_0_2row_vnni(w0: &[u8], w1: &[u8], x_q8: &[CpuQ8Block]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let nb = x_q8.len();
    let sign_flip = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let c128 = _mm_set1_ps(128.0);
    let p0_base = w0.as_ptr();
    let p1_base = w1.as_ptr();
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut b = 0usize;
    while b + 4 <= nb {
        let x0 = x_q8.get_unchecked(b);
        let x1 = x_q8.get_unchecked(b + 1);
        let x2 = x_q8.get_unchecked(b + 2);
        let x3 = x_q8.get_unchecked(b + 3);
        let xv0 = _mm256_load_si256(x0.qs.as_ptr() as *const __m256i);
        let xv1 = _mm256_load_si256(x1.qs.as_ptr() as *const __m256i);
        let xv2 = _mm256_load_si256(x2.qs.as_ptr() as *const __m256i);
        let xv3 = _mm256_load_si256(x3.qs.as_ptr() as *const __m256i);
        let v_xd = _mm_setr_ps(x0.d, x1.d, x2.d, x3.d);
        let v_xs128 = _mm_mul_ps(c128, _mm_setr_ps(x0.s, x1.s, x2.s, x3.s));

        for (p_base, acc) in [(p0_base, &mut acc0), (p1_base, &mut acc1)] {
            let q0 = p_base.add(b * 34);
            let q1 = p_base.add((b + 1) * 34);
            let q2 = p_base.add((b + 2) * 34);
            let q3 = p_base.add((b + 3) * 34);
            if b + 8 <= nb {
                _mm_prefetch(p_base.add((b + 4) * 34) as *const i8, _MM_HINT_T0);
            }
            let d_u64 = ((q0 as *const u16).read_unaligned() as u64)
                | (((q1 as *const u16).read_unaligned() as u64) << 16)
                | (((q2 as *const u16).read_unaligned() as u64) << 32)
                | (((q3 as *const u16).read_unaligned() as u64) << 48);
            let v_wd = _mm_cvtph_ps(_mm_cvtsi64_si128(d_u64 as i64));
            let dp0 = _mm256_dpbusd_epi32(zero, _mm256_xor_si256(_mm256_loadu_si256(q0.add(2) as *const __m256i), sign_flip), xv0);
            let dp1 = _mm256_dpbusd_epi32(zero, _mm256_xor_si256(_mm256_loadu_si256(q1.add(2) as *const __m256i), sign_flip), xv1);
            let dp2 = _mm256_dpbusd_epi32(zero, _mm256_xor_si256(_mm256_loadu_si256(q2.add(2) as *const __m256i), sign_flip), xv2);
            let dp3 = _mm256_dpbusd_epi32(zero, _mm256_xor_si256(_mm256_loadu_si256(q3.add(2) as *const __m256i), sign_flip), xv3);
            let h = _mm256_hadd_epi32(_mm256_hadd_epi32(dp0, dp1), _mm256_hadd_epi32(dp2, dp3));
            let sums4 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)));
            *acc = _mm_fmadd_ps(v_wd, _mm_fmsub_ps(v_xd, sums4, v_xs128), *acc);
        }
        b += 4;
    }
    let mut o0 = hsum128_ps(acc0);
    let mut o1 = hsum128_ps(acc1);
    while b < nb {
        let xq = x_q8.get_unchecked(b);
        let xv = _mm256_load_si256(xq.qs.as_ptr() as *const __m256i);
        let q0 = p0_base.add(b * 34);
        let q1 = p1_base.add(b * 34);
        let s0 = dot_u8_i8_32_vnni(_mm256_xor_si256(_mm256_loadu_si256(q0.add(2) as *const __m256i), sign_flip), xv);
        let s1 = dot_u8_i8_32_vnni(_mm256_xor_si256(_mm256_loadu_si256(q1.add(2) as *const __m256i), sign_flip), xv);
        o0 += f16_to_f32((q0 as *const u16).read_unaligned()) * (xq.d * s0 as f32 - 128.0 * xq.s);
        o1 += f16_to_f32((q1 as *const u16).read_unaligned()) * (xq.d * s1 as f32 - 128.0 * xq.s);
        b += 1;
    }
    (o0, o1)
}

#[inline]
pub fn vec_dot_quant_2row_b1_dispatched(
    has_vnni: bool,
    ty: GgmlType,
    w_row0: &[u8],
    w_row1: &[u8],
    x_f32: &[f32],
    x_q8: &[CpuQ8Block],
) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if has_vnni {
        unsafe {
            match ty {
                GgmlType::Q4K => return vec_dot_q4_k_2row_vnni(w_row0, w_row1, x_q8),
                GgmlType::Q5K => return vec_dot_q5_k_2row_vnni(w_row0, w_row1, x_q8),
                GgmlType::Q6K => return vec_dot_q6_k_2row_vnni(w_row0, w_row1, x_q8),
                GgmlType::Q2K => return vec_dot_q2_k_2row_vnni(w_row0, w_row1, x_q8),
                GgmlType::Q3K => return vec_dot_q3_k_2row_vnni(w_row0, w_row1, x_q8),
                GgmlType::Q8_0 => return vec_dot_q8_0_2row_vnni(w_row0, w_row1, x_q8),
                _ => {}
            }
        }
    } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma") {
        unsafe {
            match ty {
                GgmlType::Q4K => return vec_dot_q4_k_2row_avx2(w_row0, w_row1, x_q8),
                GgmlType::Q5K => return vec_dot_q5_k_2row_avx2(w_row0, w_row1, x_q8),
                GgmlType::Q6K => return vec_dot_q6_k_2row_avx2(w_row0, w_row1, x_q8),
                GgmlType::Q8_0 => return vec_dot_q8_0_2row_avx2(w_row0, w_row1, x_q8),
                _ => {}
            }
        }
    }
    let mut o0 = [0.0f32; 1];
    let mut o1 = [0.0f32; 1];
    let xf = [x_f32];
    let xq = [x_q8];
    vec_dot_quant_multi_dispatched(has_vnni, ty, w_row0, &xf, &xq, &mut o0);
    vec_dot_quant_multi_dispatched(has_vnni, ty, w_row1, &xf, &xq, &mut o1);
    (o0[0], o1[0])
}

/// Multi-batch dot product: reads weight row ONCE from DDR4 RAM and dots against `B` activation vectors!
#[inline]
pub fn vec_dot_quant_multi(
    ty: GgmlType,
    w_row: &[u8],
    xs_f32: &[&[f32]],
    xs_q8: &[&[CpuQ8Block]],
    outs: &mut [f32],
) {
    vec_dot_quant_multi_dispatched(detect_avx512_vnni(), ty, w_row, xs_f32, xs_q8, outs);
}

// ============================================================================
// Persistent LOCK-FREE Spinning CPU Thread Pool (zero mutexes on hot path!)
// Workers spin ~2ms between MoE layers before parking on Condvar; main thread
// only touches Mutex/Condvar if sleeping > 0!
// ============================================================================
struct PoolShared {
    num_threads: usize,
    generation: AtomicUsize,
    done_count: AtomicUsize,
    sleeping: AtomicUsize,
    shutdown: AtomicBool,
    job_fn: UnsafeCell<Option<*const (dyn Fn(usize, usize) + Sync)>>,
    mu: Mutex<usize>,
    cv: Condvar,
}

unsafe impl Send for PoolShared {}
unsafe impl Sync for PoolShared {}

pub struct CpuPool {
    shared: Arc<PoolShared>,
    handles: Vec<thread::JoinHandle<()>>,
    pub has_vnni: bool,
}

impl CpuPool {
    pub fn new(num_threads: usize) -> Self {
        let nt = num_threads.max(1);
        let shared = Arc::new(PoolShared {
            num_threads: nt,
            generation: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job_fn: UnsafeCell::new(None),
            mu: Mutex::new(0),
            cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(nt.saturating_sub(1));
        for tid in 1..nt {
            let sh = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                let mut local_gen = 0usize;
                loop {
                    // Spin ~350 us (16_000 PAUSE) to bridge layer barriers without stealing Dynamic Boost GPU power
                    let mut spins = 0u32;
                    while sh.generation.load(Ordering::Acquire) == local_gen {
                        if sh.shutdown.load(Ordering::Relaxed) {
                            return;
                        }
                        if spins < 16_000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            sh.sleeping.fetch_add(1, Ordering::SeqCst);
                            let mut g = sh.mu.lock().unwrap();
                            while sh.generation.load(Ordering::SeqCst) == local_gen
                                && !sh.shutdown.load(Ordering::SeqCst)
                            {
                                g = sh.cv.wait(g).unwrap();
                            }
                            drop(g);
                            sh.sleeping.fetch_sub(1, Ordering::SeqCst);
                            if sh.shutdown.load(Ordering::Relaxed) {
                                return;
                            }
                            break;
                        }
                    }
                    local_gen = sh.generation.load(Ordering::Acquire);
                    if sh.shutdown.load(Ordering::Relaxed) {
                        return;
                    }
                    // Safe: main thread wrote job_fn BEFORE releasing `generation`, and won't
                    // clear job_fn until ALL workers increment `done_count` with Release!
                    let ptr = unsafe { *sh.job_fn.get() };
                    if let Some(f) = ptr {
                        unsafe { (&*f)(tid, sh.num_threads) };
                    }
                    sh.done_count.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            shared,
            handles,
            has_vnni: detect_avx512_vnni(),
        }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.num_threads
    }

    pub fn parallel_for<F: Fn(usize, usize) + Sync>(&self, f: F) {
        let nt = self.shared.num_threads;
        if nt <= 1 {
            f(0, 1);
            return;
        }
        let trait_obj: &(dyn Fn(usize, usize) + Sync) = &f;
        let ptr: *const (dyn Fn(usize, usize) + Sync) = unsafe { std::mem::transmute(trait_obj) };
        unsafe {
            *self.shared.job_fn.get() = Some(ptr);
        }
        self.shared.done_count.store(0, Ordering::Release);
        let next_gen = self.shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
        // Zero-syscall fast path: only lock Condvar when at least 1 worker actually parked!
        if self.shared.sleeping.load(Ordering::SeqCst) > 0 {
            let mut g = self.shared.mu.lock().unwrap();
            *g = next_gen;
            self.shared.cv.notify_all();
        }
        // Main thread runs chunk 0
        f(0, nt);
        // Wait for worker threads 1..nt
        let target = nt - 1;
        while self.shared.done_count.load(Ordering::Acquire) < target {
            std::hint::spin_loop();
        }
        unsafe {
            *self.shared.job_fn.get() = None;
        }
    }

    /// Parallel quantized matrix-vector (or small-batch GEMM) directly in RAM:
    /// W is [N, K] quantized as `ty`; xs has B vectors of length K; outs has B vectors of length N.
    pub fn matmul_quant_batch(
        &self,
        ty: GgmlType,
        w_bytes: &[u8],
        bias: Option<&[f32]>,
        n: usize,
        k: usize,
        xs_f32: &[&[f32]],
        xs_q8: &[&[CpuQ8Block]],
        outs: &mut [f32], // [B, N]
    ) {
        let row_bytes = ty.row_bytes(k);
        let b_cnt = xs_f32.len();
        let outs_ptr = outs.as_mut_ptr() as usize;
        let has_vnni = self.has_vnni;
        self.parallel_for(|tid, nt| {
            let chunk = (n + nt - 1) / nt;
            let r0 = tid * chunk;
            let r1 = (r0 + chunk).min(n);
            if r0 >= r1 {
                return;
            }
            let mut tmp_out = [0.0f32; 16];
            let out_base = outs_ptr as *mut f32;
            for r in r0..r1 {
                let w_row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
                vec_dot_quant_multi_dispatched(has_vnni, ty, w_row, xs_f32, xs_q8, &mut tmp_out[..b_cnt]);
                let b_val = bias.map_or(0.0, |bv| bv[r]);
                for bi in 0..b_cnt {
                    unsafe {
                        *out_base.add(bi * n + r) = tmp_out[bi] + b_val;
                    }
                }
            }
        });
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut g = self.shared.mu.lock().unwrap();
            *g += 1;
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// ============================================================================
// Fast F16C + FMA Vector Helpers for CPU-Native FP16 KV Cache & GQA Attention
// ============================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn dot_f32_f16_avx2(q: &[f32], k_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let qv = _mm256_loadu_ps(q.as_ptr().add(i));
        let kh = _mm_loadu_si128(k_f16.as_ptr().add(i) as *const __m128i);
        let kv = _mm256_cvtph_ps(kh);
        acc = _mm256_fmadd_ps(qv, kv, acc);
        i += 8;
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps::<1>(acc);
    let s1 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    let s3 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
    let mut sum = _mm_cvtss_f32(s3);
    while i < n {
        sum += q[i] * f16_to_f32(k_f16[i]);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn axpy_f16_avx2(dst: &mut [f32], v_f16: &[u16], weight: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let wv = _mm256_set1_ps(weight);
    let mut i = 0usize;
    while i + 8 <= n {
        let dv = _mm256_loadu_ps(dst.as_ptr().add(i));
        let vh = _mm_loadu_si128(v_f16.as_ptr().add(i) as *const __m128i);
        let vv = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(wv, vv, dv));
        i += 8;
    }
    while i < n {
        dst[i] += weight * f16_to_f32(v_f16[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f32_to_f16_slice_avx2(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let sv = _mm256_loadu_ps(src.as_ptr().add(i));
        let dh = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(sv);
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, dh);
        i += 8;
    }
    while i < n {
        dst[i] = f32_to_f16(src[i]);
        i += 1;
    }
}

#[inline]
pub fn dot_f32_f16_fast(q: &[f32], k_f16: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma") {
        return unsafe { dot_f32_f16_avx2(q, k_f16) };
    }
    q.iter().zip(k_f16.iter()).map(|(&a, &b)| a * f16_to_f32(b)).sum()
}

#[inline]
pub fn axpy_f16_fast(dst: &mut [f32], v_f16: &[u16], weight: f32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma") {
        unsafe { axpy_f16_avx2(dst, v_f16, weight); }
        return;
    }
    for (d, &v) in dst.iter_mut().zip(v_f16.iter()) {
        *d += weight * f16_to_f32(v);
    }
}

#[inline]
pub fn f32_slice_to_f16_fast(src: &[f32], dst: &mut [u16]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        unsafe { f32_to_f16_slice_avx2(src, dst); }
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_f16(s);
    }
}
