use std::cell::RefCell;
use std::collections::VecDeque;
use std::ops::{Add, Div, Mul, Sub};

pub type NodeId = usize;
pub type WireId = u16;
pub type TapeId = u16;

#[derive(Clone, Debug)]
pub struct TapeSpec {
    pub len: usize,
    pub shared: bool,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug)]
pub enum OpCode {
    Add { a: WireId, b: WireId, out: WireId },
    Sub { a: WireId, b: WireId, out: WireId },
    Mul { a: WireId, b: WireId, out: WireId },
    Div { a: WireId, b: WireId, out: WireId },
    Gt { a: WireId, b: WireId, out: WireId },
    Select { cond: WireId, a: WireId, b: WireId, out: WireId },
    Floor { input: WireId, out: WireId },

    /// Reads z^-1 state register into a wire at the start of a sample tick
    DelayRead { delay_idx: u16, out: WireId },
    /// Commits a wire into a z^-1 state register at the end of a sample tick
    DelayWrite { delay_idx: u16, input: WireId },

    /// Read from circular memory tape (branchless bitmask wrapping at runtime)
    TapeRead { tape: TapeId, addr: WireId, out: WireId },
    /// Write into circular memory tape; returns val passthrough on `out`
    TapeWrite { tape: TapeId, addr: WireId, val: WireId, out: WireId },

    /// Read host-controlled per-voice pitch (Hz) onto a wire
    NoteFreq { out: WireId },
    /// Read host-controlled per-voice gate (0.0 or 1.0) onto a wire
    NoteGate { out: WireId },

    /// Stereo audio output sink
    Out { left: WireId, right: WireId },
}

pub struct CompiledGraph {
    pub ops: Vec<OpCode>,
    pub initial_wires: Vec<f32>, // Pre-populated constants; copied once per VoiceState
    pub delay_count: usize,
    pub tapes: Vec<TapeSpec>,
}

pub struct VoiceState {
    pub pitch_hz: f32,
    pub gate: f32,
    pub wires: Vec<f32>,
    pub delays: Vec<f32>,
    pub tapes: Vec<Vec<f32>>,
}

impl VoiceState {
    pub fn new(graph: &CompiledGraph) -> Self {
        let tapes = graph
            .tapes
            .iter()
            .map(|spec| vec![0.0; spec.len])
            .collect();

        Self {
            pitch_hz: 440.0,
            gate: 0.0,
            wires: graph.initial_wires.clone(),
            delays: vec![0.0; graph.delay_count],
            tapes,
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
                OpCode::Add { a, b, out } => {
                    state.wires[out as usize] =
                        state.wires[a as usize] + state.wires[b as usize];
                }
                OpCode::Sub { a, b, out } => {
                    state.wires[out as usize] =
                        state.wires[a as usize] - state.wires[b as usize];
                }
                OpCode::Mul { a, b, out } => {
                    state.wires[out as usize] =
                        state.wires[a as usize] * state.wires[b as usize];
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
                    state.wires[out as usize] =
                        if state.wires[a as usize] > state.wires[b as usize] {
                            1.0
                        } else {
                            0.0
                        };
                }
                OpCode::Select { cond, a, b, out } => {
                    state.wires[out as usize] =
                        if state.wires[cond as usize] > 0.0 {
                            state.wires[a as usize]
                        } else {
                            state.wires[b as usize]
                        };
                }
                OpCode::Floor { input, out } => {
                    state.wires[out as usize] = state.wires[input as usize].floor();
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
                    // Power-of-two length guaranteed by compiler -> bitmask wrap
                    let idx = (state.wires[addr as usize] as isize as usize) & (buf.len() - 1);
                    state.wires[out as usize] = buf[idx];
                }
                OpCode::TapeWrite { tape, addr, val, out } => {
                    let buf = &mut state.tapes[tape as usize];
                    let idx = (state.wires[addr as usize] as isize as usize) & (buf.len() - 1);
                    let v = state.wires[val as usize] + 1e-24 - 1e-24;
                    buf[idx] = v;
                    state.wires[out as usize] = v;
                }
                OpCode::NoteFreq { out } => state.wires[out as usize] = state.pitch_hz,
                OpCode::NoteGate { out } => state.wires[out as usize] = state.gate,
                OpCode::Out { left, right } => {
                    out_l = state.wires[left as usize];
                    out_r = state.wires[right as usize];
                }
            }
        }

        (out_l, out_r)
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
    Select { cond: NodeId, a: NodeId, b: NodeId },
    Floor(NodeId),
    /// z^-1 state register. `input` is filled by FeedbackHandle::set().
    Delay1 { input: Option<NodeId> },
    TapeRead { tape: TapeId, addr: NodeId },
    TapeWrite { tape: TapeId, addr: NodeId, val: NodeId },
    NoteFreq,
    NoteGate,
    Out { left: NodeId, right: NodeId },
}

#[derive(Default)]
pub struct GraphBuilder {
    nodes: Vec<NodeKind>,
    tapes: Vec<TapeSpec>,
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
        Signal(id)
    }

    fn constant(&mut self, val: f32) -> Signal {
        // Deduplicate identical constants (by bit pattern)
        for (i, node) in self.nodes.iter().enumerate() {
            if let NodeKind::Const(existing) = node {
                if existing.to_bits() == val.to_bits() {
                    return Signal(i);
                }
            }
        }
        self.push(NodeKind::Const(val))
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
            match &self.nodes[curr] {
                NodeKind::Add(a, b) | NodeKind::Sub(a, b)
                | NodeKind::Mul(a, b) | NodeKind::Div(a, b)
                | NodeKind::Gt(a, b) => stack.extend([*a, *b]),
                NodeKind::Select { cond, a, b } => stack.extend([*cond, *a, *b]),
                NodeKind::Floor(x) => stack.push(*x),
                NodeKind::TapeRead { addr, .. } => stack.push(*addr),
                NodeKind::TapeWrite { addr, val, .. } => stack.extend([*addr, *val]),
                NodeKind::Out { left, right } => stack.extend([*left, *right]),
                NodeKind::Delay1 { .. }
                | NodeKind::Const(_)
                | NodeKind::NoteFreq
                | NodeKind::NoteGate => {}
            }
        }
        false
    }

    fn compile(self) -> Result<CompiledGraph, String> {
        let n = self.nodes.len();
        let mut adj: Vec<Vec<NodeId>> = vec![Vec::new(); n];
        let mut in_degree = vec![0usize; n];

        let mut add_edge = |from: NodeId, to: NodeId| {
            adj[from].push(to);
            in_degree[to] += 1;
        };

        let mut tape_reads: Vec<(TapeId, NodeId)> = Vec::new();
        let mut tape_writes: Vec<(TapeId, NodeId)> = Vec::new();

        // 1. Build DAG dependency edges.
        //    Delay1 inputs are IGNORED here — that breaks feedback cycles.
        for (to, node) in self.nodes.iter().enumerate() {
            match node {
                NodeKind::Const(_)
                | NodeKind::NoteFreq
                | NodeKind::NoteGate
                | NodeKind::Delay1 { .. } => {}
                NodeKind::Add(a, b)
                | NodeKind::Sub(a, b)
                | NodeKind::Mul(a, b)
                | NodeKind::Div(a, b)
                | NodeKind::Gt(a, b) => {
                    add_edge(*a, to);
                    add_edge(*b, to);
                }
                NodeKind::Select { cond, a, b } => {
                    add_edge(*cond, to);
                    add_edge(*a, to);
                    add_edge(*b, to);
                }
                NodeKind::Floor(x) => add_edge(*x, to),
                NodeKind::TapeRead { tape, addr } => {
                    add_edge(*addr, to);
                    tape_reads.push((*tape, to));
                }
                NodeKind::TapeWrite { tape, addr, val } => {
                    add_edge(*addr, to);
                    add_edge(*val, to);
                    tape_writes.push((*tape, to));
                }
                NodeKind::Out { left, right } => {
                    add_edge(*left, to);
                    add_edge(*right, to);
                }
            }
        }

        // 2. Enforce Read-Before-Write ordering per TapeId.
        //    For each (tape, read_node) and (tape, write_node), add an edge
        //    read_node -> write_node unless read already depends on write.
        for &(r_tape, r_node) in &tape_reads {
            for &(w_tape, w_node) in &tape_writes {
                if r_tape == w_tape && !self.depends_on(r_node, w_node) {
                    add_edge(r_node, w_node);
                }
            }
        }

        // 3. Kahn's Topological Sort
        let mut queue: VecDeque<NodeId> = in_degree
            .iter()
            .enumerate()
            .filter_map(|(i, &deg)| if deg == 0 { Some(i) } else { None })
            .collect();

        let mut sorted = Vec::with_capacity(n);
        while let Some(u) = queue.pop_front() {
            sorted.push(u);
            for &v in &adj[u] {
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    queue.push_back(v);
                }
            }
        }

        if sorted.len() != n {
            return Err(
                "Cycle detected without a Delay1 (feedback) node!".to_string(),
            );
        }

        // 4. Allocate wires & hoist Const values into initial_wires
        let mut wire_map = vec![0u16; n];
        let mut initial_wires = Vec::with_capacity(n);
        for &nid in &sorted {
            let w = initial_wires.len() as u16;
            wire_map[nid] = w;
            initial_wires.push(match self.nodes[nid] {
                NodeKind::Const(v) => v,
                _ => 0.0,
            });
        }

        let mut ops = Vec::with_capacity(n + 8);
        let mut delays_to_write: Vec<(u16, NodeId)> = Vec::new();
        let mut next_delay = 0u16;

        // Phase A: Emit DelayRead opcodes (read z^-1 state from previous sample)
        for &nid in &sorted {
            if let NodeKind::Delay1 { input } = self.nodes[nid] {
                let d_idx = next_delay;
                next_delay += 1;
                ops.push(OpCode::DelayRead {
                    delay_idx: d_idx,
                    out: wire_map[nid],
                });
                if let Some(src) = input {
                    delays_to_write.push((d_idx, src));
                }
            }
        }

        // Phase B: Emit computational OpCodes in topological order
        for &nid in &sorted {
            let out = wire_map[nid];
            match self.nodes[nid] {
                NodeKind::Const(_) | NodeKind::Delay1 { .. } => {} // Const hoisted; Delay1 read already emitted
                NodeKind::Add(a, b) => ops.push(OpCode::Add {
                    a: wire_map[a],
                    b: wire_map[b],
                    out,
                }),
                NodeKind::Sub(a, b) => ops.push(OpCode::Sub {
                    a: wire_map[a],
                    b: wire_map[b],
                    out,
                }),
                NodeKind::Mul(a, b) => ops.push(OpCode::Mul {
                    a: wire_map[a],
                    b: wire_map[b],
                    out,
                }),
                NodeKind::Div(a, b) => ops.push(OpCode::Div {
                    a: wire_map[a],
                    b: wire_map[b],
                    out,
                }),
                NodeKind::Gt(a, b) => ops.push(OpCode::Gt {
                    a: wire_map[a],
                    b: wire_map[b],
                    out,
                }),
                NodeKind::Select { cond, a, b } => ops.push(OpCode::Select {
                    cond: wire_map[cond],
                    a: wire_map[a],
                    b: wire_map[b],
                    out,
                }),
                NodeKind::Floor(x) => ops.push(OpCode::Floor {
                    input: wire_map[x],
                    out,
                }),
                NodeKind::TapeRead { tape, addr } => ops.push(OpCode::TapeRead {
                    tape,
                    addr: wire_map[addr],
                    out,
                }),
                NodeKind::TapeWrite { tape, addr, val } => ops.push(OpCode::TapeWrite {
                    tape,
                    addr: wire_map[addr],
                    val: wire_map[val],
                    out,
                }),
                NodeKind::NoteFreq => ops.push(OpCode::NoteFreq { out }),
                NodeKind::NoteGate => ops.push(OpCode::NoteGate { out }),
                NodeKind::Out { left, right } => ops.push(OpCode::Out {
                    left: wire_map[left],
                    right: wire_map[right],
                }),
            }
        }

        // Phase C: Emit DelayWrite opcodes (commit new z^-1 state for next sample)
        for (delay_idx, src) in delays_to_write {
            ops.push(OpCode::DelayWrite {
                delay_idx,
                input: wire_map[src],
            });
        }

        Ok(CompiledGraph {
            ops,
            initial_wires,
            delay_count: next_delay as usize,
            tapes: self.tapes,
        })
    }
}
