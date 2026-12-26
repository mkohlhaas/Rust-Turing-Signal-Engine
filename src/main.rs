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

fn render_waveshaper(filename: &str, use_oversampling: bool) {
    let sample_rate = 48_000;
    let graph = GraphBuilder::build(|ctx| {
        let freq = ctx.note_freq();
        let saw = phasor(ctx, freq, sample_rate as f32) * 2.0 - 1.0;

        let driven = if use_oversampling {
            // 4x oversampled Tanh saturation with pure-eDSL Butterworth filters
            ctx.oversample(4, saw, |_ctx, x_4x| (x_4x * 12.0).tanh())
        } else {
            // Raw 1x Tanh saturation (will alias harshly at high frequencies)
            (saw * 12.0).tanh()
        };

        let out = driven * 0.25;
        ctx.out(out, out);
    })
    .expect("Failed to compile waveshaper graph");

    let mut voice = VoiceState::new(&graph);
    voice.pitch_hz = 1760.0; // High A6 — aliasing is very audible here

    let spec = WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(filename, spec).unwrap();

    for _ in 0..(sample_rate * 2) {
        let (l, r) = graph.tick_voice(&mut voice);
        assert!(l.is_finite() && r.is_finite(), "Non-finite sample detected!");
        writer.write_sample(l).unwrap();
        writer.write_sample(r).unwrap();
    }
    writer.finalize().unwrap();
}

fn main() {
    render_waveshaper("alias_1x.wav", false);
    println!("Rendered alias_1x.wav (1x waveshaping)");

    render_waveshaper("clean_4x.wav", true);
    println!("Rendered clean_4x.wav (4x oversampled waveshaping)");

    println!("\nPhase 4 complete. Compare alias_1x.wav vs clean_4x.wav:");
    println!("  - alias_1x.wav: harsh metallic intermodulation noise below 1760 Hz");
    println!("  - clean_4x.wav: clean integer harmonics only");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanh_compiles() {
        let res = GraphBuilder::build(|ctx| {
            let x = ctx.note_freq();
            let y = x.tanh();
            ctx.out(y, y);
        });
        assert!(res.is_ok(), "Tanh should compile");
    }

    #[test]
    fn oversample_compiles() {
        let res = GraphBuilder::build(|ctx| {
            let freq = ctx.note_freq();
            let saw = phasor(ctx, freq, 48000.0) * 2.0 - 1.0;
            let distorted = ctx.oversample(4, saw, |_ctx, x| (x * 12.0).tanh());
            ctx.out(distorted, distorted);
        });
        assert!(res.is_ok(), "Oversample should compile");
    }

    #[test]
    fn nested_oversample_compiles() {
        let res = GraphBuilder::build(|ctx| {
            let freq = ctx.note_freq();
            let saw = phasor(ctx, freq, 48000.0) * 2.0 - 1.0;
            let inner = ctx.oversample(2, saw, |_ctx, x| x.tanh());
            let outer = ctx.oversample(4, inner, |_ctx, x| (x * 2.0).tanh());
            ctx.out(outer, outer);
        });
        assert!(res.is_ok(), "Nested oversample should compile");
    }

    #[test]
    fn biquad_in_oversample_compiles() {
        let res = GraphBuilder::build(|ctx| {
            let freq = ctx.note_freq();
            let saw = phasor(ctx, freq, 48000.0) * 2.0 - 1.0;
            let filtered = ctx.oversample(4, saw, |ctx, x| {
                // Butterworth 4th-order lowpass inside the oversampled block
                ctx.butterworth_4th_lp(x, 0.1)
            });
            ctx.out(filtered, filtered);
        });
        assert!(res.is_ok(), "Biquad inside oversample should compile");
    }

    #[test]
    fn tick_voice_produces_finite_output() {
        let graph = GraphBuilder::build(|ctx| {
            let freq = ctx.note_freq();
            let saw = phasor(ctx, freq, 48000.0) * 2.0 - 1.0;
            let distorted = ctx.oversample(4, saw, |_ctx, x| (x * 12.0).tanh());
            ctx.out(distorted, distorted);
        })
        .expect("Graph compilation failed");
        let mut voice = VoiceState::new(&graph);
        voice.pitch_hz = 1760.0;
        voice.gate = 1.0;

        for _ in 0..4096 {
            let (l, r) = graph.tick_voice(&mut voice);
            assert!(l.is_finite() && r.is_finite(), "Non-finite output sample");
        }
    }

    #[test]
    fn oversample_compile_stats() {
        let graph = GraphBuilder::build(|ctx| {
            let freq = ctx.note_freq();
            let saw = phasor(ctx, freq, 48000.0) * 2.0 - 1.0;
            let distorted = ctx.oversample(4, saw, |_ctx, x| (x * 12.0).tanh());
            ctx.out(distorted, distorted);
        })
        .expect("Graph compilation failed");

        // Should have: phasor (feedback+const+add+gt+sub+select), saw math,
        // oversample header + 2 biquads (4 Delay1 each = 8 delays) + tanh + out
        println!("Oversample graph: {} ops, {} wires, {} delays",
                 graph.ops.len(), graph.initial_wires.len(), graph.delay_count);
        assert!(graph.delay_count >= 8, "Should have at least 8 delay registers for 2 biquads");
    }
}
