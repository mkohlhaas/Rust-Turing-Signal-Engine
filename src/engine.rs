use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::ops::{Add, Div, Mul, Sub};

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
    /// Zero-stuffs `in_wire` into `sub_in_wire` for `factor` steps,
    /// executes `ops[start_op..end_op]`, then copies `sub_out_wire` to `out_wire`.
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
    pub initial_wires: Vec<f32>, // Pre-populated constants; copied once per VoiceState
    pub delay_count: usize,
    pub tapes: Vec<TapeSpec>,
}

pub struct VoiceState {
    pub active: bool,
    pub note_id: Option<i32>,
    pub note: u8,
    pub pitch_hz: f32,
    pub gate: f32,
    pub velocity: f32,
    pub idle_samples: usize,
    /// Host audio input for master FX bus (channel 0 = left, channel 1 = right)
    pub audio_in: [f32; 2],
    pub wires: Vec<f32>,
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
            audio_in: [0.0; 2],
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
        self.audio_in = [0.0; 2];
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
    #[inline]
    pub fn tick_voice(&self, state: &mut VoiceState, params: &[f32]) -> (f32, f32) {
        let mut out_l = 0.0;
        let mut out_r = 0.0;
        self.run_op_slice(0, self.ops.len(), state, params, &mut out_l, &mut out_r);
        (out_l, out_r)
    }

    fn run_op_slice(
        &self,
        start: usize,
        end: usize,
        state: &mut VoiceState,
        params: &[f32],
        out_l: &mut f32,
        out_r: &mut f32,
    ) {
        let mut pc = start;
        while pc < end {
            match self.ops[pc] {
                OpCode::Add { a, b, out } => {
                    state.wires[out as usize] = state.wires[a as usize] + state.wires[b as usize];
                }
                OpCode::Sub { a, b, out } => {
                    state.wires[out as usize] = state.wires[a as usize] - state.wires[b as usize];
                }
                OpCode::Mul { a, b, out } => {
                    state.wires[out as usize] = state.wires[a as usize] * state.wires[b as usize];
                }
                OpCode::Div { a, b, out } => {
                    let denom = state.wires[b as usize];
                    state.wires[out as usize] = if denom.abs() > 1e-12 {
                        state.wires[a as usize] / denom
                    } else {
                        0.0
                    };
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
                OpCode::Floor { input, out } => {
                    state.wires[out as usize] = state.wires[input as usize].floor();
                }
                OpCode::Tanh { input, out } => {
                    state.wires[out as usize] = state.wires[input as usize].tanh();
                }
                OpCode::DelayRead { delay_idx, out } => {
                    state.wires[out as usize] = state.delays[delay_idx as usize];
                }
                OpCode::DelayWrite { delay_idx, input } => {
                    let val = state.wires[input as usize] + 1e-24 - 1e-24;
                    state.delays[delay_idx as usize] = val;
                }
                OpCode::TapeRead { tape, addr, out } => {
                    let buf = &state.tapes[tape as usize];
                    let idx = (state.wires[addr as usize] as isize as usize) & (buf.len() - 1);
                    state.wires[out as usize] = buf[idx];
                }
                OpCode::TapeWrite {
                    tape,
                    addr,
                    val,
                    out,
                } => {
                    let buf = &mut state.tapes[tape as usize];
                    let idx = (state.wires[addr as usize] as isize as usize) & (buf.len() - 1);
                    let v = state.wires[val as usize] + 1e-24 - 1e-24;
                    buf[idx] = v;
                    state.wires[out as usize] = v;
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
                    let x_1x = state.wires[in_wire as usize];
                    for step in 0..factor {
                        // Zero-stuffing: on step 0, inject input * factor; on other steps, inject 0.
                        state.wires[sub_in_wire as usize] = if step == 0 {
                            x_1x * (factor as f32)
                        } else {
                            0.0
                        };
                        self.run_op_slice(
                            start_op as usize,
                            end_op as usize,
                            state,
                            params,
                            out_l,
                            out_r,
                        );
                        // On the final step, capture the downsampled output.
                        if step == factor - 1 {
                            state.wires[out_wire as usize] = state.wires[sub_out_wire as usize];
                        }
                    }
                    pc = end_op as usize;
                    continue;
                }
                OpCode::NoteFreq { out } => state.wires[out as usize] = state.pitch_hz,
                OpCode::NoteGate { out } => state.wires[out as usize] = state.gate,
                OpCode::NoteVel { out } => state.wires[out as usize] = state.velocity,
                OpCode::ClapParam { id, out } => {
                    state.wires[out as usize] = params[id as usize];
                }
                OpCode::Out { left, right } => {
                    *out_l = state.wires[left as usize];
                    *out_r = state.wires[right as usize];
                }
                OpCode::AudioIn { channel, out } => {
                    state.wires[out as usize] = state.audio_in[channel as usize];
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

    /// 4th-order Butterworth lowpass filter (24 dB/oct) in pure eDSL.
    /// Cascades two 2nd-order biquads (Q = 0.5412 and Q = 1.3066).
    pub fn butterworth_4th_lp(&self, input: Signal, norm_freq: f32) -> Signal {
        let c1 = BiquadCoeffs::lowpass(norm_freq, 0.5411961);
        let c2 = BiquadCoeffs::lowpass(norm_freq, 1.3065630);

        let s1 = self.biquad_df2t(input, &c1);
        self.biquad_df2t(s1, &c2)
    }

    /// Oversamples closure `f` by `factor`x using pure eDSL anti-aliasing filters.
    /// No dedicated filter state is stored in VoiceState — all filter memory
    /// lives in standard Delay1 registers.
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

        // Anti-imaging upsampling filter (pure eDSL Delay1 + Mul + Add)
        let norm_freq = 0.21 / (factor as f32);
        let upsampled_in = self.butterworth_4th_lp(raw_sub_in, norm_freq);

        // User's oversampled DSP closure
        let user_out = f(self, upsampled_in);

        // Anti-aliasing downsampling filter (pure eDSL Delay1 + Mul + Add)
        let downsampled_out = self.butterworth_4th_lp(user_out, norm_freq);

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

        Ok(CompiledGraph {
            ops: ctx.ops,
            initial_wires: ctx.initial_wires,
            delay_count: ctx.next_delay as usize,
            tapes: self.tapes,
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

        // 4. Allocate wires & emit DelayRead opcodes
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
                ctx.ops.push(OpCode::DelayRead {
                    delay_idx: d_idx,
                    out: out_w,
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
                NodeKind::Const(_) | NodeKind::Delay1 { .. } | NodeKind::SubgraphInput => {}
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

        // 6. Emit DelayWrite opcodes for this scope
        for (delay_idx, src) in scope_delays {
            ctx.ops.push(OpCode::DelayWrite {
                delay_idx,
                input: ctx.wire(src),
            });
        }

        Ok(())
    }
}

struct CompileCtx {
    wire_map: Vec<Option<WireId>>,
    initial_wires: Vec<f32>,
    next_delay: u16,
    ops: Vec<OpCode>,
}

impl CompileCtx {
    fn alloc_wire(&mut self, node: NodeId, init_val: f32) -> WireId {
        if let Some(w) = self.wire_map[node] {
            return w;
        }
        let w = self.initial_wires.len() as WireId;
        self.initial_wires.push(init_val);
        self.wire_map[node] = Some(w);
        w
    }

    fn wire(&self, node: NodeId) -> WireId {
        self.wire_map[node].unwrap_or_else(|| panic!("Unassigned wire for node {node}"))
    }
}
