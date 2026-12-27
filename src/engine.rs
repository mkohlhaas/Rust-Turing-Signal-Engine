use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::ops::{Add, Div, Mul, Sub};

/// Number of voices processed in parallel per SIMD group.
///
/// Voices are independent, so we can compute 4 voices' worth of feedforward
/// math in parallel SSE registers. Single-sample feedback (`Delay`) and
/// memory tape access remain per-voice scalar within the group.
#[cfg(target_arch = "x86_64")]
pub const SIMD_VOICES: usize = 4;

#[cfg(not(target_arch = "x86_64"))]
pub const SIMD_VOICES: usize = 1;

// =============================================================================
// Cross-voice SIMD helpers (x86_64 SSE, stable std::arch)
// =============================================================================

/// A vector of 4 f32 lanes, one voice per lane.
///
/// On x86_64 this is backed by `__m128` SSE registers; on other targets it
/// degrades to a plain `[f32; 4]` with scalar element-wise ops.
#[cfg(target_arch = "x86_64")]
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct Simd4(std::arch::x86_64::__m128);

#[cfg(target_arch = "x86_64")]
impl Simd4 {
    #[inline(always)]
    pub fn from_array(a: [f32; 4]) -> Self {
        unsafe { Self(std::arch::x86_64::_mm_setr_ps(a[0], a[1], a[2], a[3])) }
    }

    #[inline(always)]
    pub fn to_array(self) -> [f32; 4] {
        let mut a = [0.0f32; 4];
        unsafe { std::arch::x86_64::_mm_storeu_ps(a.as_mut_ptr(), self.0) };
        a
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        unsafe { Self(std::arch::x86_64::_mm_add_ps(self.0, other.0)) }
    }

    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        unsafe { Self(std::arch::x86_64::_mm_sub_ps(self.0, other.0)) }
    }

    #[inline(always)]
    pub fn mul(self, other: Self) -> Self {
        unsafe { Self(std::arch::x86_64::_mm_mul_ps(self.0, other.0)) }
    }

    #[inline(always)]
    pub fn div(self, other: Self) -> Self {
        unsafe { Self(std::arch::x86_64::_mm_div_ps(self.0, other.0)) }
    }

    /// Component-wise greater-than: returns bitmask where lane i is set if self[i] > other[i].
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u32 {
        unsafe {
            std::arch::x86_64::_mm_movemask_ps(std::arch::x86_64::_mm_cmpgt_ps(self.0, other.0))
                as u32
        }
    }

    /// Blend: where mask lane is set, take `other`, else take `self`.
    #[inline(always)]
    pub fn blend(self, mask: u32, other: Self) -> Self {
        unsafe {
            let sel = std::arch::x86_64::_mm_castsi128_ps(std::arch::x86_64::_mm_set_epi32(
                -((mask >> 3 & 1) as i32),
                -((mask >> 2 & 1) as i32),
                -((mask >> 1 & 1) as i32),
                -((mask & 1) as i32),
            ));
            Self(std::arch::x86_64::_mm_blendv_ps(self.0, other.0, sel))
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct Simd4([f32; 4]);

#[cfg(not(target_arch = "x86_64"))]
impl Simd4 {
    #[inline(always)]
    pub fn from_array(a: [f32; 4]) -> Self {
        Self(a)
    }

    #[inline(always)]
    pub fn to_array(self) -> [f32; 4] {
        self.0
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self([self.0[0] + other.0[0], self.0[1] + other.0[1], self.0[2] + other.0[2], self.0[3] + other.0[3]])
    }

    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self([self.0[0] - other.0[0], self.0[1] - other.0[1], self.0[2] - other.0[2], self.0[3] - other.0[3]])
    }

    #[inline(always)]
    pub fn mul(self, other: Self) -> Self {
        Self([self.0[0] * other.0[0], self.0[1] * other.0[1], self.0[2] * other.0[2], self.0[3] * other.0[3]])
    }

    #[inline(always)]
    pub fn div(self, other: Self) -> Self {
        Self([self.0[0] / other.0[0], self.0[1] / other.0[1], self.0[2] / other.0[2], self.0[3] / other.0[3]])
    }

    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u32 {
        let mut mask = 0u32;
        for i in 0..4 {
            if self.0[i] > other.0[i] {
                mask |= 1 << i;
            }
        }
        mask
    }

    #[inline(always)]
    pub fn blend(self, mask: u32, other: Self) -> Self {
        let mut out = self.0;
        for i in 0..4 {
            if (mask >> i) & 1 == 1 {
                out[i] = other.0[i];
            }
        }
        Self(out)
    }
}
///
/// Processing in blocks improves cache locality (wire arrays stay in L1/L2)
/// and reduces per-sample dispatch overhead in `process()`. Single-sample
/// feedback (`Delay`) is still executed sequentially within a block because
/// sample `n+1` depends on sample `n`.
pub const BLOCK: usize = 64;

pub type NodeId = usize;
pub type WireId = u16;
pub type TapeId = u16;

#[derive(Clone, Debug)]
pub struct TapeSpec {
    pub len: usize,
    pub shared: bool,
}

/// Coefficients for a 2nd-order biquad filter (Transposed Direct Form II).
/// Computed at compile time on the main thread; not stored in VoiceState.
#[derive(Clone, Copy, Debug)]
pub struct BiquadCoeffs {
    pub b0: f32,
    pub b1: f32,
    pub b2: f32,
    pub a1: f32,
    pub a2: f32,
}

impl BiquadCoeffs {
    pub fn lowpass(norm_freq: f32, q: f32) -> Self {
        let omega = 2.0 * std::f32::consts::PI * norm_freq;
        let sin_w = omega.sin();
        let cos_w = omega.cos();
        let alpha = sin_w / (2.0 * q);

        let b0 = (1.0 - cos_w) * 0.5;
        let b1 = 1.0 - cos_w;
        let b2 = (1.0 - cos_w) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;

        let inv_a0 = 1.0 / a0;
        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug)]
pub enum OpCode {
    Add {
        a: WireId,
        b: WireId,
        out: WireId,
    },
    Sub {
        a: WireId,
        b: WireId,
        out: WireId,
    },
    Mul {
        a: WireId,
        b: WireId,
        out: WireId,
    },
    /// Fused multiply-add: out = a * b + c. Produced by the peephole optimizer
    /// when it detects a `Mul` immediately followed by an `Add` on the same temp wire.
    FusedMulAdd {
        a: WireId,
        b: WireId,
        c: WireId,
        out: WireId,
    },
    Div {
        a: WireId,
        b: WireId,
        out: WireId,
    },
    Gt {
        a: WireId,
        b: WireId,
        out: WireId,
    },
    Select {
        cond: WireId,
        a: WireId,
        b: WireId,
        out: WireId,
    },
    Floor {
        input: WireId,
        out: WireId,
    },
    Tanh {
        input: WireId,
        out: WireId,
    },

    /// Fused z^-1 delay for block processing.
    ///
    /// Executed sequentially per-sample within the block:
    ///   read_out[0] = prev (carry state from previous block)
    ///   read_out[i] = write_input[i-1]  for i in 1..len
    ///   carry = write_input[len-1]
    ///
    /// `write_input` must have been computed for sample `i-1` before
    /// `read_out[i]` is needed by downstream ops — which is guaranteed
    /// because we execute all ops for sample `i` before moving to `i+1`.
    Delay {
        delay_idx: u16,
        read_out: WireId,
        write_input: WireId,
    },

    /// Read from circular memory tape (branchless bitmask wrapping at runtime)
    TapeRead {
        tape: TapeId,
        addr: WireId,
        out: WireId,
    },
    /// Write into circular memory tape; returns val passthrough on `out`
    TapeWrite {
        tape: TapeId,
        addr: WireId,
        val: WireId,
        out: WireId,
    },

    /// Stateless oversampling loop primitive.
    /// Executed per-sample within the block (recursive per-sample inner loop).
    Oversample {
        factor: u8,
        start_op: u16,
        end_op: u16,
        in_wire: WireId,
        sub_in_wire: WireId,
        sub_out_wire: WireId,
        out_wire: WireId,
    },

    /// Read host-controlled per-voice pitch (Hz) onto a wire
    NoteFreq {
        out: WireId,
    },
    /// Read host-controlled per-voice gate (0.0 or 1.0) onto a wire
    NoteGate {
        out: WireId,
    },
    /// Read host-controlled per-voice velocity (0.0..1.0) onto a wire
    NoteVel {
        out: WireId,
    },
    /// Read smoothed CLAP parameter value onto a wire
    ClapParam {
        id: u16,
        out: WireId,
    },

    /// Stereo audio output sink
    Out {
        left: WireId,
        right: WireId,
    },
    /// Read host audio input channel onto a wire (for master FX bus)
    AudioIn {
        channel: u8,
        out: WireId,
    },
}

pub struct CompiledGraph {
    pub ops: Vec<OpCode>,
    /// Pre-populated constants; one block (`[f32; BLOCK]`) per wire,
    /// copied once per VoiceState.
    pub initial_wires: Vec<[f32; BLOCK]>,
    pub delay_count: usize,
    pub tapes: Vec<TapeSpec>,
    /// JIT-compiled version of the op schedule (None if compilation fails;
    /// falls back to the scalar interpreter).
    pub jit: Option<crate::jit::JitCompiledGraph>,
    /// JIT-compiled version that processes 4 voices in parallel via F32X4
    /// vectors (None if compilation fails or SIMD not available).
    pub jit_simd4: Option<crate::jit::JitCompiledGraphSimd4>,
}

pub struct VoiceState {
    pub active: bool,
    pub note_id: Option<i32>,
    pub note: u8,
    pub pitch_hz: f32,
    pub gate: f32,
    pub velocity: f32,
    pub idle_samples: usize,
    /// Host audio input for master FX bus (one stereo frame per sample in the block)
    pub audio_in: [[f32; 2]; BLOCK],
    /// One block of samples per wire. Only indices `0..len` are valid for a
    /// given `tick_block` call.
    pub wires: Vec<[f32; BLOCK]>,
    pub delays: Vec<f32>,
    pub tapes: Vec<Vec<f32>>,
}

impl VoiceState {
    pub fn new(graph: &CompiledGraph) -> Self {
        let tapes = graph.tapes.iter().map(|spec| vec![0.0; spec.len]).collect();

        Self {
            active: false,
            note_id: None,
            note: 0,
            pitch_hz: 440.0,
            gate: 0.0,
            velocity: 0.0,
            idle_samples: 0,
            audio_in: [[0.0; 2]; BLOCK],
            wires: graph.initial_wires.clone(),
            delays: vec![0.0; graph.delay_count],
            tapes,
        }
    }

    pub fn trigger(&mut self, note_id: Option<i32>, note: u8, velocity: f32) {
        self.active = true;
        self.note_id = note_id;
        self.note = note;
        self.pitch_hz = 440.0 * 2.0f32.powf((note as f32 - 69.0) / 12.0);
        self.gate = 1.0;
        self.velocity = velocity;
        self.idle_samples = 0;

        // Reset all z^-1 states (including oversampling filters) & memory tapes
        self.delays.fill(0.0);
        self.audio_in = [[0.0; 2]; BLOCK];
        for tape in &mut self.tapes {
            tape.fill(0.0);
        }
    }

    pub fn matches(&self, note_id: Option<i32>, note: u8) -> bool {
        match (self.note_id, note_id) {
            (Some(a), Some(b)) => a == b,
            _ => self.note == note,
        }
    }
}

impl CompiledGraph {
    /// Tick one voice for `len` samples (<= BLOCK), writing stereo output.
    ///
    /// Executes all ops for sample `lane` before moving to `lane + 1`, so
    /// single-sample feedback (`Delay`) stays correct within a block.
    #[inline]
    pub fn tick_block(
        &self,
        state: &mut VoiceState,
        params: &[f32],
        len: usize,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        for lane in 0..len {
            self.run_block_slice_for_lane(
                0,
                self.ops.len(),
                state,
                params,
                len,
                lane,
                false,
                out_l,
                out_r,
            );
        }
    }

    /// Tick one voice using the JIT-compiled function.
    ///
    /// Falls back to the scalar `tick_block` if JIT is not available.
    pub fn tick_block_jit(
        &self,
        state: &mut VoiceState,
        params: &[f32],
        audio_in: &[[f32; 2]],
        len: usize,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        if let Some(ref jit) = self.jit {
            unsafe {
                jit.call(
                    &mut state.wires,
                    &mut state.delays,
                    &mut state.tapes,
                    &self
                        .tapes
                        .iter()
                        .map(|t| t.len)
                        .collect::<Vec<_>>(),
                    params,
                    audio_in,
                    state.pitch_hz,
                    state.gate,
                    state.velocity,
                    len,
                    out_l,
                    out_r,
                );
            }
        } else {
            self.tick_block(state, params, len, out_l, out_r);
        }
    }

    /// Tick 4 voices using the cross-voice SIMD JIT-compiled function.
    ///
    /// Feedforward math runs as F32X4 vector instructions across all 4 voices.
    /// Falls back to `tick_block_simd4` (interpreted SIMD) if JIT SIMD is
    /// not available.
    pub fn tick_block_jit_simd4(
        &self,
        voices: &mut [VoiceState; SIMD_VOICES],
        params: &[f32],
        len: usize,
        out_l: &mut [[f32; BLOCK]; SIMD_VOICES],
        out_r: &mut [[f32; BLOCK]; SIMD_VOICES],
    ) {
        if let Some(ref jit) = self.jit_simd4 {
            unsafe {
                // Destructure to avoid borrowing multiple array elements mutably at once
                let [v0, v1, v2, v3] = voices;
                jit.call(
                    [&mut v0.wires, &mut v1.wires, &mut v2.wires, &mut v3.wires],
                    [&mut v0.delays, &mut v1.delays, &mut v2.delays, &mut v3.delays],
                    [&mut v0.tapes, &mut v1.tapes, &mut v2.tapes, &mut v3.tapes],
                    &self
                        .tapes
                        .iter()
                        .map(|t| t.len)
                        .collect::<Vec<_>>(),
                    params,
                    [&v0.audio_in, &v1.audio_in, &v2.audio_in, &v3.audio_in],
                    [v0.pitch_hz, v1.pitch_hz, v2.pitch_hz, v3.pitch_hz],
                    [v0.gate, v1.gate, v2.gate, v3.gate],
                    [v0.velocity, v1.velocity, v2.velocity, v3.velocity],
                    len,
                    out_l,
                    out_r,
                );
            }
        } else {
            self.tick_block_simd4(voices, params, len, out_l, out_r);
        }
    }

    /// Tick `SIMD_VOICES` voices in parallel using cross-voice SIMD.
    ///
    /// Each wire value is stored as a `Simd4` with one lane per voice, so
    /// feedforward math (Add/Mul/Sub/etc.) executes as a single SSE
    /// instruction across all 4 voices. Single-sample feedback (`Delay`),
    /// tape access, and oversampling remain per-voice scalar — these are
    /// executed in a small inner loop over the 4 voices.
    ///
    /// `voices` must contain exactly `SIMD_VOICES` entries.
    pub fn tick_block_simd4(
        &self,
        voices: &mut [VoiceState; SIMD_VOICES],
        params: &[f32],
        len: usize,
        out_l: &mut [[f32; BLOCK]; SIMD_VOICES],
        out_r: &mut [[f32; BLOCK]; SIMD_VOICES],
    ) {
        for lane in 0..len {
            // Execute all ops for this sample lane across all voices.
            // SIMD-able ops run as one vector op; scalar ops run per-voice.
            for op in &self.ops {
                match op {
                    // ----- SIMD-able arithmetic -----
                    OpCode::Add { a, b, out } => {
                        let va = Simd4::from_array([
                            voices[0].wires[*a as usize][lane],
                            voices[1].wires[*a as usize][lane],
                            voices[2].wires[*a as usize][lane],
                            voices[3].wires[*a as usize][lane],
                        ]);
                        let vb = Simd4::from_array([
                            voices[0].wires[*b as usize][lane],
                            voices[1].wires[*b as usize][lane],
                            voices[2].wires[*b as usize][lane],
                            voices[3].wires[*b as usize][lane],
                        ]);
                        let r = va.add(vb).to_array();
                        voices[0].wires[*out as usize][lane] = r[0];
                        voices[1].wires[*out as usize][lane] = r[1];
                        voices[2].wires[*out as usize][lane] = r[2];
                        voices[3].wires[*out as usize][lane] = r[3];
                    }
                    OpCode::Sub { a, b, out } => {
                        let va = Simd4::from_array([
                            voices[0].wires[*a as usize][lane],
                            voices[1].wires[*a as usize][lane],
                            voices[2].wires[*a as usize][lane],
                            voices[3].wires[*a as usize][lane],
                        ]);
                        let vb = Simd4::from_array([
                            voices[0].wires[*b as usize][lane],
                            voices[1].wires[*b as usize][lane],
                            voices[2].wires[*b as usize][lane],
                            voices[3].wires[*b as usize][lane],
                        ]);
                        let r = va.sub(vb).to_array();
                        voices[0].wires[*out as usize][lane] = r[0];
                        voices[1].wires[*out as usize][lane] = r[1];
                        voices[2].wires[*out as usize][lane] = r[2];
                        voices[3].wires[*out as usize][lane] = r[3];
                    }
                    OpCode::Mul { a, b, out } => {
                        let va = Simd4::from_array([
                            voices[0].wires[*a as usize][lane],
                            voices[1].wires[*a as usize][lane],
                            voices[2].wires[*a as usize][lane],
                            voices[3].wires[*a as usize][lane],
                        ]);
                        let vb = Simd4::from_array([
                            voices[0].wires[*b as usize][lane],
                            voices[1].wires[*b as usize][lane],
                            voices[2].wires[*b as usize][lane],
                            voices[3].wires[*b as usize][lane],
                        ]);
                        let r = va.mul(vb).to_array();
                        voices[0].wires[*out as usize][lane] = r[0];
                        voices[1].wires[*out as usize][lane] = r[1];
                        voices[2].wires[*out as usize][lane] = r[2];
                        voices[3].wires[*out as usize][lane] = r[3];
                    }
                    OpCode::Div { a, b, out } => {
                        let va = Simd4::from_array([
                            voices[0].wires[*a as usize][lane],
                            voices[1].wires[*a as usize][lane],
                            voices[2].wires[*a as usize][lane],
                            voices[3].wires[*a as usize][lane],
                        ]);
                        let vb = Simd4::from_array([
                            voices[0].wires[*b as usize][lane],
                            voices[1].wires[*b as usize][lane],
                            voices[2].wires[*b as usize][lane],
                            voices[3].wires[*b as usize][lane],
                        ]);
                        let r = va.div(vb).to_array();
                        voices[0].wires[*out as usize][lane] = r[0];
                        voices[1].wires[*out as usize][lane] = r[1];
                        voices[2].wires[*out as usize][lane] = r[2];
                        voices[3].wires[*out as usize][lane] = r[3];
                    }
                    OpCode::FusedMulAdd { a, b, c, out } => {
                        let va = Simd4::from_array([
                            voices[0].wires[*a as usize][lane],
                            voices[1].wires[*a as usize][lane],
                            voices[2].wires[*a as usize][lane],
                            voices[3].wires[*a as usize][lane],
                        ]);
                        let vb = Simd4::from_array([
                            voices[0].wires[*b as usize][lane],
                            voices[1].wires[*b as usize][lane],
                            voices[2].wires[*b as usize][lane],
                            voices[3].wires[*b as usize][lane],
                        ]);
                        let vc = Simd4::from_array([
                            voices[0].wires[*c as usize][lane],
                            voices[1].wires[*c as usize][lane],
                            voices[2].wires[*c as usize][lane],
                            voices[3].wires[*c as usize][lane],
                        ]);
                        let r = va.mul(vb).add(vc).to_array();
                        voices[0].wires[*out as usize][lane] = r[0];
                        voices[1].wires[*out as usize][lane] = r[1];
                        voices[2].wires[*out as usize][lane] = r[2];
                        voices[3].wires[*out as usize][lane] = r[3];
                    }
                    OpCode::Gt { a, b, out } => {
                        let va = Simd4::from_array([
                            voices[0].wires[*a as usize][lane],
                            voices[1].wires[*a as usize][lane],
                            voices[2].wires[*a as usize][lane],
                            voices[3].wires[*a as usize][lane],
                        ]);
                        let vb = Simd4::from_array([
                            voices[0].wires[*b as usize][lane],
                            voices[1].wires[*b as usize][lane],
                            voices[2].wires[*b as usize][lane],
                            voices[3].wires[*b as usize][lane],
                        ]);
                        let mask = va.cmp_gt(vb);
                        voices[0].wires[*out as usize][lane] = if mask & 1 == 1 { 1.0 } else { 0.0 };
                        voices[1].wires[*out as usize][lane] = if mask & 2 == 2 { 1.0 } else { 0.0 };
                        voices[2].wires[*out as usize][lane] = if mask & 4 == 4 { 1.0 } else { 0.0 };
                        voices[3].wires[*out as usize][lane] = if mask & 8 == 8 { 1.0 } else { 0.0 };
                    }
                    OpCode::Select { cond, a, b, out } => {
                        let va = Simd4::from_array([
                            voices[0].wires[*cond as usize][lane],
                            voices[1].wires[*cond as usize][lane],
                            voices[2].wires[*cond as usize][lane],
                            voices[3].wires[*cond as usize][lane],
                        ]);
                        let va_mask = va.cmp_gt(Simd4::from_array([0.0, 0.0, 0.0, 0.0]));
                        let sa = Simd4::from_array([
                            voices[0].wires[*a as usize][lane],
                            voices[1].wires[*a as usize][lane],
                            voices[2].wires[*a as usize][lane],
                            voices[3].wires[*a as usize][lane],
                        ]);
                        let sb = Simd4::from_array([
                            voices[0].wires[*b as usize][lane],
                            voices[1].wires[*b as usize][lane],
                            voices[2].wires[*b as usize][lane],
                            voices[3].wires[*b as usize][lane],
                        ]);
                        let r = sa.blend(va_mask, sb).to_array();
                        voices[0].wires[*out as usize][lane] = r[0];
                        voices[1].wires[*out as usize][lane] = r[1];
                        voices[2].wires[*out as usize][lane] = r[2];
                        voices[3].wires[*out as usize][lane] = r[3];
                    }
                    OpCode::Floor { input, out } => {
                        // No SSE floor intrinsic available pre-SSE4.1; scalar per voice.
                        for voice in voices.iter_mut() {
                            voice.wires[*out as usize][lane] =
                                voice.wires[*input as usize][lane].floor();
                        }
                    }
                    OpCode::Tanh { input, out } => {
                        // No fast SIMD tanh; scalar per voice.
                        for voice in voices.iter_mut() {
                            voice.wires[*out as usize][lane] =
                                voice.wires[*input as usize][lane].tanh();
                        }
                    }
                    // ----- Scalar per-voice ops -----
                    OpCode::Delay { delay_idx, read_out, write_input } => {
                        for voice in voices.iter_mut() {
                            let prev = voice.delays[*delay_idx as usize];
                            let input_val = if lane == 0 {
                                prev
                            } else {
                                voice.wires[*write_input as usize][lane - 1]
                            };
                            voice.wires[*read_out as usize][lane] = input_val;
                            if lane == len - 1 {
                                voice.delays[*delay_idx as usize] =
                                    voice.wires[*write_input as usize][len - 1];
                            }
                        }
                    }
                    OpCode::TapeRead { tape, addr, out } => {
                        for voice in voices.iter_mut() {
                            let buf = &voice.tapes[*tape as usize];
                            let mask = buf.len() - 1;
                            let idx =
                                (voice.wires[*addr as usize][lane] as isize as usize) & mask;
                            voice.wires[*out as usize][lane] = buf[idx];
                        }
                    }
                    OpCode::TapeWrite { tape, addr, val, out } => {
                        for voice in voices.iter_mut() {
                            let buf = &mut voice.tapes[*tape as usize];
                            let mask = buf.len() - 1;
                            let idx =
                                (voice.wires[*addr as usize][lane] as isize as usize) & mask;
                            let vv = voice.wires[*val as usize][lane] + 1e-24 - 1e-24;
                            buf[idx] = vv;
                            voice.wires[*out as usize][lane] = vv;
                        }
                    }
                    OpCode::Oversample { factor, start_op, end_op, in_wire, sub_in_wire, sub_out_wire, out_wire } => {
                        // Oversample is recursive per-sample; execute per voice.
                        for voice in voices.iter_mut() {
                            let x = voice.wires[*in_wire as usize][lane];
                            for step in 0..*factor {
                                voice.wires[*sub_in_wire as usize][lane] =
                                    if step == 0 { x * (*factor as f32) } else { 0.0 };
                                self.run_block_slice_for_lane(
                                    *start_op as usize,
                                    *end_op as usize,
                                    voice,
                                    params,
                                    len,
                                    lane,
                                    true,
                                    &mut [0.0],
                                    &mut [0.0],
                                );
                            }
                            voice.wires[*out_wire as usize][lane] =
                                voice.wires[*sub_out_wire as usize][lane];
                        }
                    }
                    OpCode::NoteFreq { out } => {
                        for voice in voices.iter_mut() {
                            voice.wires[*out as usize][lane] = voice.pitch_hz;
                        }
                    }
                    OpCode::NoteGate { out } => {
                        for voice in voices.iter_mut() {
                            voice.wires[*out as usize][lane] = voice.gate;
                        }
                    }
                    OpCode::NoteVel { out } => {
                        for voice in voices.iter_mut() {
                            voice.wires[*out as usize][lane] = voice.velocity;
                        }
                    }
                    OpCode::ClapParam { id, out } => {
                        for voice in voices.iter_mut() {
                            voice.wires[*out as usize][lane] = params[*id as usize];
                        }
                    }
                    OpCode::Out { left, right } => {
                        out_l[0][lane] = voices[0].wires[*left as usize][lane];
                        out_l[1][lane] = voices[1].wires[*left as usize][lane];
                        out_l[2][lane] = voices[2].wires[*left as usize][lane];
                        out_l[3][lane] = voices[3].wires[*left as usize][lane];
                        out_r[0][lane] = voices[0].wires[*right as usize][lane];
                        out_r[1][lane] = voices[1].wires[*right as usize][lane];
                        out_r[2][lane] = voices[2].wires[*right as usize][lane];
                        out_r[3][lane] = voices[3].wires[*right as usize][lane];
                    }
                    OpCode::AudioIn { channel, out } => {
                        for voice in voices.iter_mut() {
                            voice.wires[*out as usize][lane] =
                                voice.audio_in[lane][*channel as usize];
                        }
                    }
                }
            }
        }
    }

    /// Execute ops `start..end` for a single sample lane.
    ///
    /// All wire reads/writes use `wires[wire][lane]`. Used by `tick_block` for
    /// each lane, and recursively by `Oversample` (which re-enters with the
    /// same lane index so inner ops write to the correct lane).
    #[allow(clippy::too_many_arguments)]
    fn run_block_slice_for_lane(
        &self,
        start: usize,
        end: usize,
        state: &mut VoiceState,
        params: &[f32],
        len: usize,
        lane: usize,
        substep_mode: bool,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let mut pc = start;
        while pc < end {
            match self.ops[pc] {
                OpCode::Add { a, b, out } => {
                    state.wires[out as usize][lane] =
                        state.wires[a as usize][lane] + state.wires[b as usize][lane];
                }
                OpCode::Sub { a, b, out } => {
                    state.wires[out as usize][lane] =
                        state.wires[a as usize][lane] - state.wires[b as usize][lane];
                }
                OpCode::Mul { a, b, out } => {
                    state.wires[out as usize][lane] =
                        state.wires[a as usize][lane] * state.wires[b as usize][lane];
                }
                OpCode::FusedMulAdd { a, b, c, out } => {
                    state.wires[out as usize][lane] = state.wires[a as usize][lane]
                        * state.wires[b as usize][lane]
                        + state.wires[c as usize][lane];
                }
                OpCode::Div { a, b, out } => {
                    let denom = state.wires[b as usize][lane];
                    state.wires[out as usize][lane] = if denom.abs() > 1e-12 {
                        state.wires[a as usize][lane] / denom
                    } else {
                        0.0
                    };
                }
                OpCode::Gt { a, b, out } => {
                    state.wires[out as usize][lane] =
                        if state.wires[a as usize][lane] > state.wires[b as usize][lane] {
                            1.0
                        } else {
                            0.0
                        };
                }
                OpCode::Select { cond, a, b, out } => {
                    state.wires[out as usize][lane] =
                        if state.wires[cond as usize][lane] > 0.0 {
                            state.wires[a as usize][lane]
                        } else {
                            state.wires[b as usize][lane]
                        };
                }
                OpCode::Floor { input, out } => {
                    state.wires[out as usize][lane] =
                        state.wires[input as usize][lane].floor();
                }
                OpCode::Tanh { input, out } => {
                    state.wires[out as usize][lane] =
                        state.wires[input as usize][lane].tanh();
                }
                OpCode::Delay { delay_idx, read_out, write_input } => {
                    let d_idx = delay_idx as usize;
                    let prev = state.delays[d_idx];
                    // In substep mode (oversample inner ops), the Delay carry
                    // persists between sub-steps within the same sample, not
                    // between lanes. Always read/write state.delays directly.
                    let input_val = if substep_mode || lane == 0 {
                        prev
                    } else {
                        state.wires[write_input as usize][lane - 1]
                    };
                    state.wires[read_out as usize][lane] = input_val;
                    if substep_mode || lane == len - 1 {
                        state.delays[d_idx] = state.wires[write_input as usize][lane];
                    }
                }
                OpCode::TapeRead { tape, addr, out } => {
                    let buf = &state.tapes[tape as usize];
                    let mask = buf.len() - 1;
                    let idx =
                        (state.wires[addr as usize][lane] as isize as usize) & mask;
                    state.wires[out as usize][lane] = buf[idx];
                }
                OpCode::TapeWrite {
                    tape,
                    addr,
                    val,
                    out,
                } => {
                    let buf = &mut state.tapes[tape as usize];
                    let mask = buf.len() - 1;
                    let idx =
                        (state.wires[addr as usize][lane] as isize as usize) & mask;
                    let v = state.wires[val as usize][lane] + 1e-24 - 1e-24;
                    buf[idx] = v;
                    state.wires[out as usize][lane] = v;
                }
                OpCode::Oversample {
                    factor,
                    start_op,
                    end_op,
                    in_wire,
                    sub_in_wire,
                    sub_out_wire,
                    out_wire,
                } => {
                    let x = state.wires[in_wire as usize][lane];
                    for step in 0..factor {
                        state.wires[sub_in_wire as usize][lane] =
                            if step == 0 { x * (factor as f32) } else { 0.0 };
                        // Execute the inner slice for this same lane.
                        // substep_mode=true: Delay carry persists between
                        // sub-steps within this sample.
                        self.run_block_slice_for_lane(
                            start_op as usize,
                            end_op as usize,
                            state,
                            params,
                            len,
                            lane,
                            true,
                            &mut [0.0],
                            &mut [0.0],
                        );
                    }
                    state.wires[out_wire as usize][lane] =
                        state.wires[sub_out_wire as usize][lane];
                }
                OpCode::NoteFreq { out } => {
                    state.wires[out as usize][lane] = state.pitch_hz;
                }
                OpCode::NoteGate { out } => {
                    state.wires[out as usize][lane] = state.gate;
                }
                OpCode::NoteVel { out } => {
                    state.wires[out as usize][lane] = state.velocity;
                }
                OpCode::ClapParam { id, out } => {
                    state.wires[out as usize][lane] = params[id as usize];
                }
                OpCode::Out { left, right } => {
                    out_l[lane] = state.wires[left as usize][lane];
                    out_r[lane] = state.wires[right as usize][lane];
                }
                OpCode::AudioIn { channel, out } => {
                    state.wires[out as usize][lane] = state.audio_in[lane][channel as usize];
                }
            }
            pc += 1;
        }
    }
}

// =============================================================================
// eDSL Types
// =============================================================================

#[derive(Clone, Copy, Debug)]
pub struct Signal(pub NodeId);

pub struct FeedbackHandle {
    delay_node: NodeId,
}

impl FeedbackHandle {
    /// Connects the computed signal back into the z^-1 register input
    pub fn set(self, input: Signal) {
        GraphBuilder::with(|g| {
            if let NodeKind::Delay1 { input: slot } = &mut g.nodes[self.delay_node] {
                *slot = Some(input.0);
            }
        });
    }
}

impl Signal {
    /// Comparison: self > rhs ? 1.0 : 0.0
    pub fn gt(self, rhs: Signal) -> Signal {
        GraphBuilder::with(|g| g.push(NodeKind::Gt(self.0, rhs.0)))
    }

    /// Comparison: self > val ? 1.0 : 0.0
    pub fn gt_const(self, val: f32) -> Signal {
        let c = GraphBuilder::with(|g| g.constant(val));
        self.gt(c)
    }

    /// Approximate equality for discrete state machines: |self - val| < 0.1 ? 1.0 : 0.0
    pub fn eq_const(self, val: f32) -> Signal {
        let hi = self.gt_const(val - 0.1);
        let lo = GraphBuilder::with(|g| g.constant(val + 0.1)).gt(self);
        hi * lo
    }

    /// Branchless conditional: if self > 0.0 { a } else { b }
    pub fn select(self, a: Signal, b: Signal) -> Signal {
        GraphBuilder::with(|g| {
            g.push(NodeKind::Select {
                cond: self.0,
                a: a.0,
                b: b.0,
            })
        })
    }

    /// Floor: round down to nearest integer
    pub fn floor(self) -> Signal {
        GraphBuilder::with(|g| g.push(NodeKind::Floor(self.0)))
    }

    /// Tanh saturation
    pub fn tanh(self) -> Signal {
        GraphBuilder::with(|g| g.push(NodeKind::Tanh(self.0)))
    }

    /// Wrap signal into [0.0, max) using x - floor(x/max)*max
    pub fn wrap(self, max: f32) -> Signal {
        let inv_max = 1.0 / max;
        self - (self * inv_max).floor() * max
    }
}

macro_rules! impl_binop {
    ($trait:ident, $method:ident, $variant:ident) => {
        impl $trait for Signal {
            type Output = Signal;
            fn $method(self, rhs: Signal) -> Signal {
                GraphBuilder::with(|g| g.push(NodeKind::$variant(self.0, rhs.0)))
            }
        }
        impl $trait<f32> for Signal {
            type Output = Signal;
            fn $method(self, rhs: f32) -> Signal {
                let c = GraphBuilder::with(|g| g.constant(rhs));
                self.$method(c)
            }
        }
        impl $trait<Signal> for f32 {
            type Output = Signal;
            fn $method(self, rhs: Signal) -> Signal {
                let c = GraphBuilder::with(|g| g.constant(self));
                c.$method(rhs)
            }
        }
    };
}

impl_binop!(Add, add, Add);
impl_binop!(Sub, sub, Sub);
impl_binop!(Mul, mul, Mul);
impl_binop!(Div, div, Div);

// =============================================================================
// Graph IR & Compiler
// =============================================================================

pub enum NodeKind {
    Const(f32),
    Add(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Div(NodeId, NodeId),
    Gt(NodeId, NodeId),
    Select {
        cond: NodeId,
        a: NodeId,
        b: NodeId,
    },
    Floor(NodeId),
    Tanh(NodeId),
    /// z^-1 state register. `input` is filled by FeedbackHandle::set().
    Delay1 {
        input: Option<NodeId>,
    },
    TapeRead {
        tape: TapeId,
        addr: NodeId,
    },
    TapeWrite {
        tape: TapeId,
        addr: NodeId,
        val: NodeId,
    },
    /// Placeholder wire inside an Oversample block representing the
    /// zero-stuffed input signal. Populated by OpCode::Oversample at runtime.
    SubgraphInput,
    Oversample {
        factor: u8,
        input: NodeId,
        sub_in_node: NodeId,
        sub_out_node: NodeId,
        inner_nodes: Vec<NodeId>,
    },
    NoteFreq,
    NoteGate,
    NoteVel,
    ClapParam {
        id: u16,
    },
    AudioIn {
        channel: u8,
    },
    Out {
        left: NodeId,
        right: NodeId,
    },
}

#[derive(Default)]
pub struct GraphBuilder {
    nodes: Vec<NodeKind>,
    tapes: Vec<TapeSpec>,
    /// Stack of active Oversample scopes. Top = innermost active scope.
    /// Each entry records the NodeIds created inside that scope.
    scope_stack: Vec<Vec<NodeId>>,
}

thread_local! {
    static CURRENT_BUILDER: RefCell<Option<GraphBuilder>> = const { RefCell::new(None) };
}

pub struct GraphContext;

impl GraphContext {
    pub fn c(&self, val: f32) -> Signal {
        GraphBuilder::with(|g| g.constant(val))
    }
    pub fn note_freq(&self) -> Signal {
        GraphBuilder::with(|g| g.push(NodeKind::NoteFreq))
    }
    pub fn note_gate(&self) -> Signal {
        GraphBuilder::with(|g| g.push(NodeKind::NoteGate))
    }
    pub fn note_vel(&self) -> Signal {
        GraphBuilder::with(|g| g.push(NodeKind::NoteVel))
    }
    pub fn param(&self, id: u16) -> Signal {
        GraphBuilder::with(|g| g.push(NodeKind::ClapParam { id }))
    }
    pub fn audio_in(&self, channel: u8) -> Signal {
        GraphBuilder::with(|g| g.push(NodeKind::AudioIn { channel }))
    }
    pub fn feedback(&self) -> (Signal, FeedbackHandle) {
        GraphBuilder::with(|g| {
            let sig = g.push(NodeKind::Delay1 { input: None });
            (sig, FeedbackHandle { delay_node: sig.0 })
        })
    }
    /// Allocate a circular memory tape (length rounded up to power-of-two).
    pub fn alloc_tape(&self, min_len: usize, shared: bool) -> TapeId {
        GraphBuilder::with(|g| {
            let id = g.tapes.len() as TapeId;
            g.tapes.push(TapeSpec {
                len: min_len.next_power_of_two(),
                shared,
            });
            id
        })
    }
    /// Read from circular tape at `addr` (wrapped automatically at runtime)
    pub fn tape_read(&self, tape: TapeId, addr: Signal) -> Signal {
        GraphBuilder::with(|g| g.push(NodeKind::TapeRead { tape, addr: addr.0 }))
    }
    /// Write `val` into tape at `addr`; returns `val` passthrough
    pub fn tape_write(&self, tape: TapeId, addr: Signal, val: Signal) -> Signal {
        GraphBuilder::with(|g| {
            g.push(NodeKind::TapeWrite {
                tape,
                addr: addr.0,
                val: val.0,
            })
        })
    }
    /// Linearly interpolated circular tape lookup
    pub fn tape_read_interp(&self, tape: TapeId, pos: Signal) -> Signal {
        let idx0 = pos.floor();
        let frac = pos - idx0;
        let idx1 = idx0 + 1.0;
        let s0 = self.tape_read(tape, idx0);
        let s1 = self.tape_read(tape, idx1);
        s0 + frac * (s1 - s0)
    }

    /// Transposed Direct Form II Biquad built entirely from eDSL primitives.
    /// Uses two Delay1 registers (z1, z2) for filter state.
    pub fn biquad_df2t(&self, input: Signal, c: &BiquadCoeffs) -> Signal {
        let (z1, w_z1) = self.feedback();
        let (z2, w_z2) = self.feedback();

        let y = input * c.b0 + z1;
        w_z1.set(input * c.b1 - y * c.a1 + z2);
        w_z2.set(input * c.b2 - y * c.a2);
        y
    }

    /// 1-pole lowpass filter in pure eDSL.
    /// y[n] = y[n-1] + g * (x[n] - y[n-1])
    /// Uses one Delay1 register for state.
    pub fn one_pole_lp(&self, input: Signal, g: f32) -> Signal {
        let (z, w_z) = self.feedback();
        let y = z + g * (input - z);
        w_z.set(y);
        y
    }

    /// 4th-order Butterworth lowpass filter (24 dB/oct) in pure eDSL.
    /// Cascades two 2nd-order biquads (Q = 0.5412 and Q = 1.3066).
    pub fn butterworth_4th_lp(&self, input: Signal, norm_freq: f32) -> Signal {
        let c1 = BiquadCoeffs::lowpass(norm_freq, 0.5411961);
        let c2 = BiquadCoeffs::lowpass(norm_freq, 1.306563);

        let s1 = self.biquad_df2t(input, &c1);
        self.biquad_df2t(s1, &c2)
    }

    /// Oversamples closure `f` by `factor`x using pure eDSL anti-aliasing filters.
    /// Uses 1-pole filters instead of 4th-order Butterworth to reduce Delay1
    /// state (2 registers instead of 8) and math ops per oversample block.
    pub fn oversample<F>(&mut self, factor: u8, input: Signal, f: F) -> Signal
    where
        F: FnOnce(&mut GraphContext, Signal) -> Signal,
    {
        if factor <= 1 {
            return f(self, input);
        }

        GraphBuilder::with(|g| g.scope_stack.push(Vec::new()));

        // Raw zero-stuffed wire populated by OpCode::Oversample at runtime
        let raw_sub_in = GraphBuilder::with(|g| g.push(NodeKind::SubgraphInput));

        // Anti-imaging upsampling filter (1-pole, one Delay1 register)
        let norm_freq = 0.21 / (factor as f32);
        let g = (2.0 * std::f32::consts::PI * norm_freq).clamp(0.001, 0.999);
        let upsampled_in = self.one_pole_lp(raw_sub_in, g);

        // User's oversampled DSP closure
        let user_out = f(self, upsampled_in);

        // Anti-aliasing downsampling filter (1-pole, one Delay1 register)
        let downsampled_out = self.one_pole_lp(user_out, g);

        let inner_nodes = GraphBuilder::with(|g| {
            g.scope_stack
                .pop()
                .expect("Mismatched oversample scope stack")
        });

        GraphBuilder::with(|g| {
            g.push(NodeKind::Oversample {
                factor,
                input: input.0,
                sub_in_node: raw_sub_in.0,
                sub_out_node: downsampled_out.0,
                inner_nodes,
            })
        })
    }

    pub fn out(&self, left: Signal, right: Signal) {
        GraphBuilder::with(|g| {
            g.push(NodeKind::Out {
                left: left.0,
                right: right.0,
            });
        });
    }
}

impl GraphBuilder {
    pub fn build<F: FnOnce(&mut GraphContext)>(f: F) -> Result<CompiledGraph, String> {
        CURRENT_BUILDER.with(|b| *b.borrow_mut() = Some(GraphBuilder::default()));
        let mut ctx = GraphContext;
        f(&mut ctx);
        let builder = CURRENT_BUILDER.with(|b| b.borrow_mut().take().unwrap());
        builder.compile()
    }

    fn with<R, F: FnOnce(&mut GraphBuilder) -> R>(f: F) -> R {
        CURRENT_BUILDER.with(|b| {
            f(b.borrow_mut()
                .as_mut()
                .expect("Signal operations must run inside GraphBuilder::build"))
        })
    }

    fn push(&mut self, kind: NodeKind) -> Signal {
        let id = self.nodes.len();
        self.nodes.push(kind);
        // Record this node ID in the current innermost scope, if any
        if let Some(current_scope) = self.scope_stack.last_mut() {
            current_scope.push(id);
        }
        Signal(id)
    }

    fn constant(&mut self, val: f32) -> Signal {
        // Only deduplicate constants within the current scope
        let search_range: Vec<NodeId> = if let Some(scope) = self.scope_stack.last() {
            scope.clone()
        } else {
            (0..self.nodes.len()).collect()
        };
        for i in search_range {
            if let NodeKind::Const(existing) = self.nodes[i] {
                if existing.to_bits() == val.to_bits() {
                    return Signal(i);
                }
            }
        }
        self.push(NodeKind::Const(val))
    }

    /// Returns the data-input node IDs for a given NodeKind.
    fn node_inputs(node: &NodeKind) -> Vec<NodeId> {
        match node {
            NodeKind::Const(_)
            | NodeKind::SubgraphInput
            | NodeKind::Delay1 { .. }
            | NodeKind::NoteFreq
            | NodeKind::NoteGate
            | NodeKind::NoteVel
            | NodeKind::ClapParam { .. }
            | NodeKind::AudioIn { .. } => Vec::new(),
            NodeKind::Add(a, b)
            | NodeKind::Sub(a, b)
            | NodeKind::Mul(a, b)
            | NodeKind::Div(a, b)
            | NodeKind::Gt(a, b) => vec![*a, *b],
            NodeKind::Select { cond, a, b } => vec![*cond, *a, *b],
            NodeKind::Floor(x) | NodeKind::Tanh(x) => vec![*x],
            NodeKind::TapeRead { addr, .. } => vec![*addr],
            NodeKind::TapeWrite { addr, val, .. } => vec![*addr, *val],
            NodeKind::Oversample { input, .. } => vec![*input],
            NodeKind::Out { left, right } => vec![*left, *right],
        }
    }

    /// Returns true if `target` transitively depends on `source` via data edges.
    fn depends_on(&self, target: NodeId, source: NodeId) -> bool {
        let mut stack = vec![target];
        let mut visited = vec![false; self.nodes.len()];
        while let Some(curr) = stack.pop() {
            if curr == source {
                return true;
            }
            if visited[curr] {
                continue;
            }
            visited[curr] = true;
            for &inp in &Self::node_inputs(&self.nodes[curr]) {
                stack.push(inp);
            }
        }
        false
    }

    /// Collect all external (non-inner) node IDs that `start` transitively depends on.
    /// Used to ensure Oversample blocks run after all their outer-scope dependencies.
    fn collect_external_deps(
        &self,
        start: NodeId,
        inner_set: &HashSet<NodeId>,
        visited: &mut [bool],
        deps: &mut Vec<NodeId>,
    ) {
        if visited[start] {
            return;
        }
        visited[start] = true;

        if inner_set.contains(&start) {
            // Walk into inner node's inputs
            for &inp in &Self::node_inputs(&self.nodes[start]) {
                self.collect_external_deps(inp, inner_set, visited, deps);
            }
        } else {
            // External dependency found
            deps.push(start);
        }
    }

    fn compile(self) -> Result<CompiledGraph, String> {
        let total = self.nodes.len();
        let all_nodes: Vec<NodeId> = (0..total).collect();

        let mut ctx = CompileCtx {
            wire_map: vec![None; total],
            initial_wires: Vec::with_capacity(total),
            next_delay: 0,
            ops: Vec::with_capacity(total + 16),
        };

        self.compile_scope(&all_nodes, None, &mut ctx)?;

        // Peephole optimizations: dead-code elimination + FMA fusion
        peephole_optimize(&mut ctx.ops);

        // Attempt JIT compilation (falls back to None on failure)
        let jit = crate::jit::JitCompiledGraph::new(
            &ctx.ops,
            ctx.initial_wires.len(),
            ctx.next_delay as usize,
            self.tapes.len(),
            6, // param_count: cutoff, res, drive, gain, delay_mix, delay_feedback
        )
        .ok();

        // Attempt cross-voice SIMD JIT compilation (falls back to None on failure)
        let jit_simd4 = crate::jit::JitCompiledGraphSimd4::new(
            &ctx.ops,
            ctx.initial_wires.len(),
            ctx.next_delay as usize,
            self.tapes.len(),
            6,
        )
        .ok();

        Ok(CompiledGraph {
            ops: ctx.ops,
            initial_wires: ctx.initial_wires,
            delay_count: ctx.next_delay as usize,
            tapes: self.tapes,
            jit,
            jit_simd4,
        })
    }

    /// Topologically sorts and emits instructions for a single scope
    /// (either the root graph or the body of an `Oversample` block).
    fn compile_scope(
        &self,
        scope_candidates: &[NodeId],
        sub_in_node: Option<NodeId>,
        ctx: &mut CompileCtx,
    ) -> Result<(), String> {
        // Exclude nodes belonging to any nested Oversample blocks within this scope
        let mut is_nested = vec![false; self.nodes.len()];
        for &nid in scope_candidates {
            if let NodeKind::Oversample { inner_nodes, .. } = &self.nodes[nid] {
                for &child in inner_nodes {
                    is_nested[child] = true;
                }
            }
        }
        let scope_nodes: Vec<NodeId> = scope_candidates
            .iter()
            .copied()
            .filter(|&nid| !is_nested[nid])
            .collect();

        let n = scope_nodes.len();
        let mut local_idx = vec![usize::MAX; self.nodes.len()];
        for (i, &nid) in scope_nodes.iter().enumerate() {
            local_idx[nid] = i;
        }

        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut in_degree = vec![0usize; n];

        let mut add_edge = |from_global: NodeId, to_local: usize| {
            let from_local = local_idx[from_global];
            if from_local != usize::MAX && from_local != to_local {
                adj[from_local].push(to_local);
                in_degree[to_local] += 1;
            }
        };

        let mut tape_reads: Vec<(TapeId, usize)> = Vec::new();
        let mut tape_writes: Vec<(TapeId, usize)> = Vec::new();

        // 1. Build data dependency edges (ignoring Delay1 inputs to break cycles)
        for (to_local, &nid) in scope_nodes.iter().enumerate() {
            for inp in Self::node_inputs(&self.nodes[nid]) {
                add_edge(inp, to_local);
            }

            // Additional edges for Oversample: external dependencies of inner nodes
            if let NodeKind::Oversample { inner_nodes, .. } = &self.nodes[nid] {
                let inner_set: HashSet<NodeId> = inner_nodes.iter().copied().collect();
                let mut visited = vec![false; self.nodes.len()];
                let mut external_deps = Vec::new();
                for &inner_id in inner_nodes {
                    self.collect_external_deps(
                        inner_id,
                        &inner_set,
                        &mut visited,
                        &mut external_deps,
                    );
                }
                for &dep in &external_deps {
                    add_edge(dep, to_local);
                }
            }

            match &self.nodes[nid] {
                NodeKind::TapeRead { tape, .. } => tape_reads.push((*tape, to_local)),
                NodeKind::TapeWrite { tape, .. } => tape_writes.push((*tape, to_local)),
                _ => {}
            }
        }

        // 2. Enforce Read-Before-Write ordering per TapeId
        for &(r_tape, r_local) in &tape_reads {
            for &(w_tape, w_local) in &tape_writes {
                if r_tape == w_tape
                    && !self.depends_on(scope_nodes[r_local], scope_nodes[w_local])
                    && r_local != w_local
                {
                    adj[r_local].push(w_local);
                    in_degree[w_local] += 1;
                }
            }
        }

        // 3. Kahn's Topological Sort
        let mut queue: VecDeque<usize> = in_degree
            .iter()
            .enumerate()
            .filter_map(|(i, &deg)| if deg == 0 { Some(i) } else { None })
            .collect();

        let mut sorted = Vec::with_capacity(n);
        while let Some(u) = queue.pop_front() {
            sorted.push(scope_nodes[u]);
            for &v in &adj[u] {
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    queue.push_back(v);
                }
            }
        }

        if sorted.len() != n {
            return Err("Cycle detected without a Delay1 (feedback) node!".to_string());
        }

        // 4. Allocate wires & emit DelayRead opcodes (broadcast prev state to all lanes)
        let mut scope_delays: Vec<(u16, NodeId)> = Vec::new();
        for &nid in &sorted {
            let init_val = match self.nodes[nid] {
                NodeKind::Const(v) => v,
                _ => 0.0,
            };
            let out_w = ctx.alloc_wire(nid, init_val);

            if let NodeKind::Delay1 { input } = self.nodes[nid] {
                let d_idx = ctx.next_delay;
                ctx.next_delay += 1;
                ctx.ops.push(OpCode::Delay {
                    delay_idx: d_idx,
                    read_out: out_w,
                    write_input: 0, // placeholder, filled below
                });
                if let Some(src) = input {
                    scope_delays.push((d_idx, src));
                }
            }
        }

        // 5. Emit computational OpCodes in topological order
        for &nid in &sorted {
            if Some(nid) == sub_in_node {
                continue; // Populated by OpCode::Oversample at runtime
            }
            let out = ctx.wire(nid);
            match &self.nodes[nid] {
                NodeKind::Const(_) | NodeKind::SubgraphInput => {}
                NodeKind::Delay1 { input } => {
                    // Fused Delay op: fill in write_input wire now that it's assigned.
                    // The op was already pushed in step 4; find it by matching delay_idx.
                    // We locate the most recent Delay op whose write_input is still 0.
                    let src_wire = ctx.wire(input.expect("Delay1 input not connected"));
                    // Patch the last emitted Delay op for this delay_idx.
                    // Since Delay ops are emitted in order of sorted Delay1 nodes,
                    // and scope_delays is parallel, we find by matching.
                    let mut found = false;
                    for op in ctx.ops.iter_mut().rev() {
                        if let OpCode::Delay {
                            read_out,
                            write_input,
                            ..
                        } = op
                        {
                            if *read_out == out && *write_input == 0 {
                                *write_input = src_wire;
                                found = true;
                                break;
                            }
                        }
                    }
                    debug_assert!(found, "Delay op not found for patching");
                }
                NodeKind::Add(a, b) => ctx.ops.push(OpCode::Add {
                    a: ctx.wire(*a),
                    b: ctx.wire(*b),
                    out,
                }),
                NodeKind::Sub(a, b) => ctx.ops.push(OpCode::Sub {
                    a: ctx.wire(*a),
                    b: ctx.wire(*b),
                    out,
                }),
                NodeKind::Mul(a, b) => ctx.ops.push(OpCode::Mul {
                    a: ctx.wire(*a),
                    b: ctx.wire(*b),
                    out,
                }),
                NodeKind::Div(a, b) => ctx.ops.push(OpCode::Div {
                    a: ctx.wire(*a),
                    b: ctx.wire(*b),
                    out,
                }),
                NodeKind::Gt(a, b) => ctx.ops.push(OpCode::Gt {
                    a: ctx.wire(*a),
                    b: ctx.wire(*b),
                    out,
                }),
                NodeKind::Select { cond, a, b } => ctx.ops.push(OpCode::Select {
                    cond: ctx.wire(*cond),
                    a: ctx.wire(*a),
                    b: ctx.wire(*b),
                    out,
                }),
                NodeKind::Floor(x) => ctx.ops.push(OpCode::Floor {
                    input: ctx.wire(*x),
                    out,
                }),
                NodeKind::Tanh(x) => ctx.ops.push(OpCode::Tanh {
                    input: ctx.wire(*x),
                    out,
                }),
                NodeKind::TapeRead { tape, addr } => ctx.ops.push(OpCode::TapeRead {
                    tape: *tape,
                    addr: ctx.wire(*addr),
                    out,
                }),
                NodeKind::TapeWrite { tape, addr, val } => ctx.ops.push(OpCode::TapeWrite {
                    tape: *tape,
                    addr: ctx.wire(*addr),
                    val: ctx.wire(*val),
                    out,
                }),
                NodeKind::NoteFreq => ctx.ops.push(OpCode::NoteFreq { out }),
                NodeKind::NoteGate => ctx.ops.push(OpCode::NoteGate { out }),
                NodeKind::NoteVel => ctx.ops.push(OpCode::NoteVel { out }),
                NodeKind::ClapParam { id } => ctx.ops.push(OpCode::ClapParam { id: *id, out }),
                NodeKind::AudioIn { channel } => ctx.ops.push(OpCode::AudioIn {
                    channel: *channel,
                    out,
                }),
                NodeKind::Out { left, right } => ctx.ops.push(OpCode::Out {
                    left: ctx.wire(*left),
                    right: ctx.wire(*right),
                }),
                NodeKind::Oversample {
                    factor,
                    input,
                    sub_in_node,
                    sub_out_node,
                    inner_nodes,
                } => {
                    let out_w = out;
                    let in_w = ctx.wire(*input);

                    // Reserve placeholder slot for the Oversample header
                    let header_pc = ctx.ops.len();
                    ctx.ops.push(OpCode::Tanh { input: 0, out: 0 }); // Placeholder

                    let start_op = ctx.ops.len() as u16;
                    // Compile inner scope — this allocates wires for sub_in_node,
                    // sub_out_node, and all inner ops, placing them contiguously.
                    self.compile_scope(inner_nodes, Some(*sub_in_node), ctx)?;
                    let end_op = ctx.ops.len() as u16;

                    // Now that inner scope has run, wires for sub_in/sub_out exist
                    let sub_in_w = ctx.wire(*sub_in_node);
                    let sub_out_w = ctx.wire(*sub_out_node);

                    ctx.ops[header_pc] = OpCode::Oversample {
                        factor: *factor,
                        start_op,
                        end_op,
                        in_wire: in_w,
                        sub_in_wire: sub_in_w,
                        sub_out_wire: sub_out_w,
                        out_wire: out_w,
                    };
                }
            }
        }

        // 6. Delay ops were already emitted with correct write_input in step 5.
        // No separate DelayWrite phase needed — the carry is captured inside
        // the Delay op at sample len-1.

        Ok(())
    }
}

/// Peephole optimizations on the compiled op schedule.
///
/// Runs two passes:
/// 1. **Dead-code elimination** via backward liveness analysis. Ops whose
///    output wire is never read (transitively from `Out`) are removed.
/// 2. **FMA fusion**: a `Mul(a, b, t)` immediately followed by `Add(t, c, out)`
///    is fused into a single `FusedMulAdd(a, b, c, out)`, saving one op and one
///    temp wire per fusion.
pub fn peephole_optimize(ops: &mut Vec<OpCode>) {
    use std::collections::HashSet;

    // =========================================================================
    // Pass 1: Dead-code elimination via backward liveness
    // =========================================================================
    let mut live_wires: HashSet<WireId> = HashSet::new();
    let mut live_ops: Vec<bool> = vec![false; ops.len()];

    // Root set: wires read by `Out` are always live
    for (i, op) in ops.iter().enumerate() {
        if let OpCode::Out { left, right } = op {
            live_wires.insert(*left);
            live_wires.insert(*right);
            live_ops[i] = true;
        }
    }

    // Scan backwards: an op is live if it writes a live wire.
    for (i, op) in ops.iter().enumerate().rev() {
        let written = match op {
            OpCode::Add { out, .. }
            | OpCode::Sub { out, .. }
            | OpCode::Mul { out, .. }
            | OpCode::Div { out, .. }
            | OpCode::Gt { out, .. }
            | OpCode::Select { out, .. }
            | OpCode::Floor { out, .. }
            | OpCode::Tanh { out, .. } => *out,
            OpCode::Delay { read_out, .. } => *read_out,
            OpCode::TapeRead { out, .. } | OpCode::TapeWrite { out, .. } => *out,
            OpCode::Oversample { out_wire, .. } => *out_wire,
            OpCode::NoteFreq { out }
            | OpCode::NoteGate { out }
            | OpCode::NoteVel { out }
            | OpCode::ClapParam { out, .. }
            | OpCode::AudioIn { out, .. }
            | OpCode::FusedMulAdd { out, .. } => *out,
            OpCode::Out { .. } => continue,
        };

        if live_wires.contains(&written) {
            live_ops[i] = true;
            live_wires.remove(&written);

            // Mark input wires as live
            match op {
                OpCode::Add { a, b, .. }
                | OpCode::Sub { a, b, .. }
                | OpCode::Mul { a, b, .. }
                | OpCode::Div { a, b, .. }
                | OpCode::Gt { a, b, .. } => {
                    live_wires.insert(*a);
                    live_wires.insert(*b);
                }
                OpCode::FusedMulAdd { a, b, c, .. } => {
                    live_wires.insert(*a);
                    live_wires.insert(*b);
                    live_wires.insert(*c);
                }
                OpCode::Select { cond, a, b, .. } => {
                    live_wires.insert(*cond);
                    live_wires.insert(*a);
                    live_wires.insert(*b);
                }
                OpCode::Floor { input, .. } | OpCode::Tanh { input, .. } => {
                    live_wires.insert(*input);
                }
                OpCode::Delay { write_input, .. } => {
                    live_wires.insert(*write_input);
                }
                OpCode::TapeRead { addr, .. } => {
                    live_wires.insert(*addr);
                }
                OpCode::TapeWrite { addr, val, .. } => {
                    live_wires.insert(*addr);
                    live_wires.insert(*val);
                }
                OpCode::Oversample { in_wire, .. } => {
                    live_wires.insert(*in_wire);
                }
                OpCode::NoteFreq { .. }
                | OpCode::NoteGate { .. }
                | OpCode::NoteVel { .. }
                | OpCode::ClapParam { .. }
                | OpCode::AudioIn { .. }
                | OpCode::Out { .. } => {}
            }
        }
    }

    // Compact: keep only live ops
    let mut kept: Vec<OpCode> = Vec::with_capacity(ops.len());
    for (i, op) in ops.iter().enumerate() {
        if live_ops[i] {
            kept.push(*op);
        }
    }
    *ops = kept;

    // =========================================================================
    // Pass 2: FMA fusion
    // =========================================================================
    // Pattern: Mul(a, b, t) followed immediately by Add(t, c, out)
    //          (or Add(c, t, out) — add is commutative)
    // Replace with FusedMulAdd(a, b, c, out)
    let mut fused: Vec<OpCode> = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        if i + 1 < ops.len() {
            let mul = &ops[i];
            let add = &ops[i + 1];
            if let (OpCode::Mul { a, b, out: t }, OpCode::Add { a: ta, b: tb, out }) = (mul, add)
            {
                if *ta == *t || *tb == *t {
                    let c = if *ta == *t { *tb } else { *ta };
                    fused.push(OpCode::FusedMulAdd {
                        a: *a,
                        b: *b,
                        c,
                        out: *out,
                    });
                    i += 2;
                    continue;
                }
            }
        }
        fused.push(ops[i]);
        i += 1;
    }
    *ops = fused;
}

struct CompileCtx {
    wire_map: Vec<Option<WireId>>,
    initial_wires: Vec<[f32; BLOCK]>,
    next_delay: u16,
    ops: Vec<OpCode>,
}

impl CompileCtx {
    fn alloc_wire(&mut self, node: NodeId, init_val: f32) -> WireId {
        if let Some(w) = self.wire_map[node] {
            return w;
        }
        let w = self.initial_wires.len() as WireId;
        self.initial_wires.push([init_val; BLOCK]);
        self.wire_map[node] = Some(w);
        w
    }

    fn wire(&self, node: NodeId) -> WireId {
        self.wire_map[node]
            .unwrap_or_else(|| panic!("Unassigned wire for node {node}"))
    }
}
