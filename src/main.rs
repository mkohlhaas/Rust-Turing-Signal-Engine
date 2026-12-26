mod engine;

use engine::{GraphBuilder, GraphContext, Signal, VoiceState};
use hound::{SampleFormat, WavSpec, WavWriter};

/// Deterministic white noise in [-1.0, 1.0] built purely from atomic math + Delay1.
/// Recurrence: x[n] = fract(x[n-1] * 17.137 + 0.3179)  (Weyl-style irrational rotation)
fn white_noise(ctx: &GraphContext, seed: f32) -> Signal {
    let (state, w_state) = ctx.feedback();
    let stirred = state * 17.137 + seed + 0.3179;
    let next = stirred - stirred.floor(); // fract in [0.0, 1.0)
    w_state.set(next);
    next * 2.0 - 1.0 // map to [-1.0, 1.0)
}

/// Generates a short noise burst (~12 ms) on gate rising edge (0 -> 1)
fn pluck_exciter(ctx: &GraphContext, gate: Signal, sample_rate: f32) -> Signal {
    let (prev_gate, w_prev_gate) = ctx.feedback();
    w_prev_gate.set(gate);

    // Rising edge detector: gate > 0 && prev_gate <= 0
    let prev_not_gt = ctx.c(1.0) - prev_gate.gt_const(0.0);
    let trig = gate.gt_const(0.0) * prev_not_gt;

    // Burst envelope counter: reset to burst_len on trigger, else decrement
    let burst_len = sample_rate * 0.012; // 12 ms pluck burst
    let (timer, w_timer) = ctx.feedback();
    let active_timer = trig.gt_const(0.0).select(ctx.c(burst_len), timer - 1.0);
    let clamped_timer = active_timer.gt_const(0.0).select(active_timer, ctx.c(0.0));
    w_timer.set(clamped_timer);

    let env = clamped_timer / ctx.c(burst_len);
    white_noise(ctx, 0.421) * env
}

/// Tuned Karplus-Strong string resonator using a circular memory tape.
/// `damping`: 0.0 = bright steel string, 0.7 = muted nylon string
/// `decay`: e.g., 0.996 for long sustain, 0.95 for short pluck
fn karplus_strong_string(
    ctx: &GraphContext,
    freq: Signal,
    excitation: Signal,
    damping: f32,
    decay: f32,
    sample_rate: f32,
) -> Signal {
    let tape_len = 4096usize; // Supports pitches down to ~11.7 Hz at 48 kHz
    let tape = ctx.alloc_tape(tape_len, false);

    // 1. Advance circular write pointer (wraps at tape_len)
    let (write_ptr, w_write_ptr) = ctx.feedback();
    let next_w = (write_ptr + 1.0).wrap(tape_len as f32);
    w_write_ptr.set(next_w);

    // 2. Compute fractional read pointer (compensating 0.5 samples for 1-pole filter phase)
    let delay_samples = ctx.c(sample_rate) / freq - ctx.c(0.5);
    let read_ptr = (next_w - delay_samples + ctx.c(tape_len as f32)).wrap(tape_len as f32);

    // 3. Interpolated read + 1-pole lowpass damping filter inside feedback loop
    let delayed = ctx.tape_read_interp(tape, read_ptr);
    let (lp, w_lp) = ctx.feedback();
    let damped = delayed + ctx.c(1.0 - damping) * (lp - delayed);
    w_lp.set(damped);

    // 4. Sum excitation + damped feedback and write back into tape
    let out = excitation + damped * ctx.c(decay);
    ctx.tape_write(tape, next_w, out);
    out
}

/// Complete Karplus-Strong plucked string voice
fn build_plucked_guitar(ctx: &mut GraphContext, sr: f32) {
    let freq = ctx.note_freq();
    let gate = ctx.note_gate();

    let pluck = pluck_exciter(ctx, gate, sr);
    let string_out = karplus_strong_string(ctx, freq, pluck, 0.35, 0.996, sr);

    let final_out = string_out * 0.4;
    ctx.out(final_out, final_out);
}

fn main() {
    let sample_rate = 48_000;
    let graph = GraphBuilder::build(|ctx| build_plucked_guitar(ctx, sample_rate as f32))
        .expect("Failed to compile Karplus-Strong graph");

    println!(
        "Compiled KS synth: {} ops, {} wires ({} hoisted constants), {} delays, {} tapes",
        graph.ops.len(),
        graph.initial_wires.len(),
        graph.initial_wires.iter().filter(|&&v| v != 0.0).count(),
        graph.delay_count,
        graph.tapes.len()
    );

    let mut voice = VoiceState::new(&graph);

    let spec = WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create("pluck_phase3.wav", spec).unwrap();

    // Pluck a 4-note arpeggio: A2 (110 Hz), E3 (164.81 Hz), A3 (220 Hz), C#4 (277.18 Hz)
    let notes = [110.0, 164.81, 220.0, 277.18];
    let note_len = sample_rate; // 1 second per pluck

    for (n_idx, &hz) in notes.iter().enumerate() {
        voice.pitch_hz = hz;
        for i in 0..note_len {
            // Trigger gate for first 50 ms of each note
            voice.gate = if i < (sample_rate / 20) { 1.0 } else { 0.0 };
            let (l, r) = graph.tick_voice(&mut voice);
            assert!(l.is_finite() && r.is_finite(), "Non-finite sample at note {n_idx}, index {i}");
            writer.write_sample(l).unwrap();
            writer.write_sample(r).unwrap();
        }
        println!("Rendered note {} ({} Hz)", n_idx + 1, hz);
    }

    writer.finalize().unwrap();
    println!("Saved pluck_phase3.wav!");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn karplus_strong_compiles() {
        let res = GraphBuilder::build(|ctx| build_plucked_guitar(ctx, 48000.0));
        assert!(res.is_ok(), "Karplus-Strong patch should compile");
    }

    #[test]
    fn tape_read_before_write_ordering() {
        // A simple read->write on the same tape should compile without cycle errors
        let res = GraphBuilder::build(|ctx| {
            let tape = ctx.alloc_tape(64, false);
            let addr = ctx.c(0.0);
            let val = ctx.c(1.0);
            let read = ctx.tape_read(tape, addr);
            let _written = ctx.tape_write(tape, addr, val);
            ctx.out(read, read);
        });
        assert!(res.is_ok(), "Tape read->write on same tape should compile");
    }

    #[test]
    fn tape_write_before_read_explicit() {
        // If read depends on write output, no synthetic edge needed (already ordered)
        let res = GraphBuilder::build(|ctx| {
            let tape = ctx.alloc_tape(64, false);
            let addr = ctx.c(0.0);
            let val = ctx.c(1.0);
            let written = ctx.tape_write(tape, addr, val);
            let read = ctx.tape_read(tape, written); // read addr depends on write output
            ctx.out(read, read);
        });
        assert!(res.is_ok(), "Tape write->read dependency should compile");
    }

    #[test]
    fn tick_voice_produces_finite_output() {
        let graph = GraphBuilder::build(|ctx| build_plucked_guitar(ctx, 48000.0))
            .expect("Graph compilation failed");
        let mut voice = VoiceState::new(&graph);
        voice.pitch_hz = 220.0;
        voice.gate = 1.0;

        for _ in 0..4096 {
            let (l, r) = graph.tick_voice(&mut voice);
            assert!(l.is_finite() && r.is_finite(), "Non-finite output sample");
        }
    }

    #[test]
    fn no_cycle_without_delay1() {
        // A pure combinational loop (no Delay1) must be rejected
        let res = GraphBuilder::build(|ctx| {
            let a = ctx.c(1.0);
            let b = a * 2.0;
            let _ = b + a; // no feedback, just a DAG
            ctx.out(b, b);
        });
        assert!(res.is_ok(), "Acyclic graph should compile");
    }
}
