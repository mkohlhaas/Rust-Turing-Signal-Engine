use hound::{SampleFormat, WavSpec, WavWriter};

pub type WireId = u16;

#[repr(u8)]
#[derive(Clone, Copy, Debug)]
pub enum OpCode {
    Const {
        val: f32,
        out: WireId,
    },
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

    /// Reads z^-1 state register into a wire at the start of a sample tick
    DelayRead {
        delay_idx: u16,
        out: WireId,
    },
    /// Commits a wire into a z^-1 state register at the end of a sample tick
    DelayWrite {
        delay_idx: u16,
        input: WireId,
    },

    /// Stereo audio output sink
    Out {
        left: WireId,
        right: WireId,
    },
}

pub struct CompiledGraph {
    pub ops: Vec<OpCode>,
    pub wire_count: usize,
    pub delay_count: usize,
}

pub struct VoiceState {
    pub wires: Vec<f32>,
    pub delays: Vec<f32>,
}

impl VoiceState {
    pub fn new(graph: &CompiledGraph) -> Self {
        Self {
            wires: vec![0.0; graph.wire_count],
            delays: vec![0.0; graph.delay_count],
        }
    }
}

impl CompiledGraph {
    #[inline]
    pub fn tick_voice(&self, state: &mut VoiceState) -> (f32, f32) {
        let mut out_l = 0.0;
        let mut out_r = 0.0;

        for &op in &self.ops {
            match op {
                OpCode::Const { val, out } => {
                    state.wires[out as usize] = val;
                }
                OpCode::Add { a, b, out } => {
                    state.wires[out as usize] = state.wires[a as usize] + state.wires[b as usize];
                }
                OpCode::Sub { a, b, out } => {
                    state.wires[out as usize] = state.wires[a as usize] - state.wires[b as usize];
                }
                OpCode::Mul { a, b, out } => {
                    state.wires[out as usize] = state.wires[a as usize] * state.wires[b as usize];
                }
                OpCode::Gt { a, b, out } => {
                    state.wires[out as usize] = if state.wires[a as usize] > state.wires[b as usize]
                    {
                        1.0
                    } else {
                        0.0
                    };
                }
                OpCode::Select { cond, a, b, out } => {
                    state.wires[out as usize] = if state.wires[cond as usize] > 0.0 {
                        state.wires[a as usize]
                    } else {
                        state.wires[b as usize]
                    };
                }
                OpCode::DelayRead { delay_idx, out } => {
                    state.wires[out as usize] = state.delays[delay_idx as usize];
                }
                OpCode::DelayWrite { delay_idx, input } => {
                    // Flush subnormals (+1e-24 - 1e-24) to prevent x86 CPU spikes
                    let val = state.wires[input as usize] + 1e-24 - 1e-24;
                    state.delays[delay_idx as usize] = val;
                }
                OpCode::Out { left, right } => {
                    out_l = state.wires[left as usize];
                    out_r = state.wires[right as usize];
                }
            }
        }

        (out_l, out_r)
    }
}

/// Hand-assembled bytecode for:
///   220 Hz Phasor -> Sawtooth -> 1-Pole Lowpass Filter
fn build_handwritten_saw_lp(sample_rate: f32) -> CompiledGraph {
    let freq = 220.0;
    let inc = freq / sample_rate;
    let cutoff_coeff = 0.06;
    let master_gain = 0.25;

    // Wire map:
    // w0: phase (z^-1)
    // w1: lp_state (z^-1)
    // w2: const inc
    // w3: raw = phase + inc
    // w4: const 1.0
    // w5: cond = raw > 1.0
    // w6: raw - 1.0
    // w7: const 2.0
    // w8: phase * 2.0
    // w9: saw = phase * 2.0 - 1.0
    // w10: const cutoff_coeff
    // w11: diff = saw - lp_state
    // w12: delta = cutoff * diff
    // w13: lp_out
    // w14: next_phase (wrapped)
    // w15: const master_gain
    // w16: final_out

    let ops = vec![
        // --- Phase 1: Read z^-1 state registers ---
        OpCode::DelayRead {
            delay_idx: 0,
            out: 0,
        },
        OpCode::DelayRead {
            delay_idx: 1,
            out: 1,
        },
        // --- Phase 2: Phasor & Sawtooth ---
        OpCode::Const { val: inc, out: 2 },
        OpCode::Add { a: 0, b: 2, out: 3 },
        OpCode::Const { val: 1.0, out: 4 },
        OpCode::Gt { a: 3, b: 4, out: 5 },
        OpCode::Sub { a: 3, b: 4, out: 6 },
        OpCode::Select {
            cond: 5,
            a: 6,
            b: 3,
            out: 14,
        }, // w14 = next_phase
        OpCode::Const { val: 2.0, out: 7 },
        OpCode::Mul { a: 0, b: 7, out: 8 },
        OpCode::Sub { a: 8, b: 4, out: 9 }, // w9 = saw
        // --- Phase 3: 1-Pole Lowpass Filter ---
        OpCode::Const {
            val: cutoff_coeff,
            out: 10,
        },
        OpCode::Sub {
            a: 9,
            b: 1,
            out: 11,
        },
        OpCode::Mul {
            a: 10,
            b: 11,
            out: 12,
        },
        OpCode::Add {
            a: 1,
            b: 12,
            out: 13,
        },
        // --- Phase 4: Gain & Output ---
        OpCode::Const {
            val: master_gain,
            out: 15,
        },
        OpCode::Mul {
            a: 13,
            b: 15,
            out: 16,
        },
        OpCode::Out {
            left: 16,
            right: 16,
        },
        // --- Phase 5: Commit next z^-1 states ---
        OpCode::DelayWrite {
            delay_idx: 0,
            input: 14,
        },
        OpCode::DelayWrite {
            delay_idx: 1,
            input: 13,
        },
    ];

    CompiledGraph {
        ops,
        wire_count: 17,
        delay_count: 2,
    }
}

fn main() {
    let sample_rate = 48_000;
    let duration_secs = 2;
    let total_samples = sample_rate * duration_secs;

    let graph = build_handwritten_saw_lp(sample_rate as f32);
    let mut voice = VoiceState::new(&graph);

    let spec = WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };

    let mut writer = WavWriter::create("test.wav", spec).expect("Failed to create test.wav");

    for _ in 0..total_samples {
        let (l, r) = graph.tick_voice(&mut voice);
        assert!(
            l.is_finite() && r.is_finite(),
            "Non-finite sample detected!"
        );
        writer.write_sample(l).unwrap();
        writer.write_sample(r).unwrap();
    }

    writer.finalize().unwrap();
    println!(
        "Rendered {} samples to test.wav successfully!",
        total_samples
    );
}
