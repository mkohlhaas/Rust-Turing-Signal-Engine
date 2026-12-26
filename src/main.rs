mod engine;

use engine::{GraphBuilder, GraphContext, Signal, VoiceState};
use hound::{SampleFormat, WavSpec, WavWriter};

/// Reusable 0.0 -> 1.0 Phasor
fn phasor(ctx: &GraphContext, freq: Signal, sample_rate: f32) -> Signal {
    let (phase, w_phase) = ctx.feedback();
    let raw = phase + freq * (1.0 / sample_rate);
    let wrapped = raw.gt_const(1.0).select(raw - 1.0, raw);
    w_phase.set(wrapped);
    phase
}

/// Zero-Delay-Style (TPT) 12 dB/oct State-Variable Lowpass Filter
fn tpt_svf_lp(ctx: &GraphContext, input: Signal, g: Signal, k: Signal) -> Signal {
    let (ic1eq, w_ic1) = ctx.feedback();
    let (ic2eq, w_ic2) = ctx.feedback();

    let denom = 1.0 + g * (g + k);
    let hp = (input - k * ic1eq - g * ic1eq - ic2eq) / denom;
    let v1 = g * hp;
    let bp = v1 + ic1eq;
    let v2 = g * bp;
    let lp = v2 + ic2eq;

    w_ic1.set(bp + v1);
    w_ic2.set(lp + v2);

    lp
}

/// 4-State Finite State Machine ADSR Envelope
/// States: 0 = Idle, 1 = Attack, 2 = Decay, 3 = Release
fn adsr(
    ctx: &GraphContext,
    gate: Signal,
    attack: f32,
    decay: f32,
    sustain: f32,
    release: f32,
) -> Signal {
    let (state, w_state) = ctx.feedback();
    let (env, w_env) = ctx.feedback();

    let is_gated = gate.gt_const(0.0);
    let reached_peak = env.gt_const(0.99);

    // State transitions when gate is high:
    //   Idle (0) -> Attack (1)
    let s1 = state.eq_const(0.0).select(ctx.c(1.0), state);
    //   Attack (1) & env >= 0.99 -> Decay (2)
    let active_state = (s1.eq_const(1.0) * reached_peak).select(ctx.c(2.0), s1);

    // Gate off -> Release (3)
    let next_state = is_gated.select(active_state, ctx.c(3.0));
    w_state.set(next_state);

    // Target & slew rate per stage
    let target = next_state
        .eq_const(1.0)
        .select(ctx.c(1.0), next_state.eq_const(2.0).select(ctx.c(sustain), ctx.c(0.0)));

    let rate = next_state.eq_const(1.0).select(
        ctx.c(attack),
        next_state.eq_const(2.0).select(ctx.c(decay), ctx.c(release)),
    );

    let out = env + rate * (target - env);
    w_env.set(out);
    out
}

/// Complete subtractive synth voice: dual detuned saws -> TPT SVF -> ADSR VCA
fn build_subtractive_synth(ctx: &mut GraphContext, sr: f32) {
    let freq = ctx.note_freq();
    let gate = ctx.note_gate();

    // Dual detuned sawtooth oscillators
    let saw1 = phasor(ctx, freq, sr) * 2.0 - 1.0;
    let saw2 = phasor(ctx, freq * 1.006, sr) * 2.0 - 1.0;
    let osc_mix = (saw1 + saw2) * 0.5;

    // Envelope
    let env = adsr(ctx, gate, 0.002, 0.00015, 0.35, 0.0001);

    // Filter: sweep cutoff with envelope, fixed resonance
    let g = ctx.c(0.02) + env * 0.33;
    let k = ctx.c(0.35);
    let filtered = tpt_svf_lp(ctx, osc_mix, g, k);

    // VCA + output
    let out = filtered * env * 0.3;
    ctx.out(out, out);
}

fn main() {
    let sample_rate = 48_000;
    let graph = GraphBuilder::build(|ctx| build_subtractive_synth(ctx, sample_rate as f32))
        .expect("Graph compilation failed");

    println!(
        "Compiled synth: {} ops, {} wires ({} hoisted constants), {} delays",
        graph.ops.len(),
        graph.initial_wires.len(),
        graph.initial_wires.iter().filter(|&&v| v != 0.0).count(),
        graph.delay_count
    );

    let mut voice = VoiceState::new(&graph);
    voice.pitch_hz = 110.0; // A2

    let spec = WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create("test_phase2.wav", spec).unwrap();

    // Hold note for 1.2s, release for 0.8s
    for i in 0..(sample_rate * 2) {
        voice.gate = if i < (sample_rate as f32 * 1.2) as u32 {
            1.0
        } else {
            0.0
        };
        let (l, r) = graph.tick_voice(&mut voice);
        assert!(l.is_finite() && r.is_finite(), "Non-finite sample at index {i}");
        writer.write_sample(l).unwrap();
        writer.write_sample(r).unwrap();
    }

    writer.finalize().unwrap();
    println!("Rendered test_phase2.wav!");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_feedback_loop_compiles() {
        let res = GraphBuilder::build(|ctx| {
            let (y, w_y) = ctx.feedback();
            let next = y * 0.5 + 1.0;
            w_y.set(next);
            ctx.out(next, next);
        });
        assert!(res.is_ok(), "Feedback loop with Delay1 should compile");
    }

    #[test]
    fn phasor_compiles_without_error() {
        let res = GraphBuilder::build(|ctx| {
            let freq = ctx.note_freq();
            let _phase = phasor(ctx, freq, 48000.0);
            ctx.out(_phase, _phase);
        });
        assert!(res.is_ok(), "Phasor patch should compile");
    }

    #[test]
    fn full_synth_compiles() {
        let res = GraphBuilder::build(|ctx| build_subtractive_synth(ctx, 48000.0));
        assert!(res.is_ok(), "Full synth patch should compile");
    }

    #[test]
    fn tick_voice_produces_finite_output() {
        let graph = GraphBuilder::build(|ctx| build_subtractive_synth(ctx, 48000.0))
            .expect("Graph compilation failed");
        let mut voice = VoiceState::new(&graph);
        voice.pitch_hz = 220.0;
        voice.gate = 1.0;

        for _ in 0..1024 {
            let (l, r) = graph.tick_voice(&mut voice);
            assert!(l.is_finite() && r.is_finite(), "Non-finite output sample");
        }
    }
}
