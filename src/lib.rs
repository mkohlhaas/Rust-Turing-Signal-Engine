mod engine;

use engine::{GraphBuilder, GraphContext, Signal, VoiceState, BLOCK, SIMD_VOICES};
use nih_plug::prelude::*;
use std::num::NonZeroU32;
use std::sync::Arc;

mod jit;

// Default polyphony; can be changed by constructing the plugin with a
// different voice count before activation.
const DEFAULT_MAX_VOICES: usize = 16;

// =============================================================================
// Modular eDSL Synth Patch (Polyphonic Subtractive Voice)
// =============================================================================

fn phasor(ctx: &GraphContext, freq: Signal, sr: f32) -> Signal {
    let (phase, w_phase) = ctx.feedback();
    let raw = phase + freq * (1.0 / sr);
    let wrapped = raw.gt_const(1.0).select(raw - 1.0, raw);
    w_phase.set(wrapped);
    phase
}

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

    let s1 = state.eq_const(0.0).select(ctx.c(1.0), state);
    let active_state = (s1.eq_const(1.0) * reached_peak).select(ctx.c(2.0), s1);
    let next_state = is_gated.select(active_state, ctx.c(3.0));
    w_state.set(next_state);

    let target = next_state.eq_const(1.0).select(
        ctx.c(1.0),
        next_state.eq_const(2.0).select(ctx.c(sustain), ctx.c(0.0)),
    );

    let rate = next_state.eq_const(1.0).select(
        ctx.c(attack),
        next_state
            .eq_const(2.0)
            .select(ctx.c(decay), ctx.c(release)),
    );

    let out = env + rate * (target - env);
    w_env.set(out);
    out
}

fn build_poly_synth_voice(ctx: &mut GraphContext, sr: f32) {
    let freq = ctx.note_freq();
    let gate = ctx.note_gate();
    let vel = ctx.note_vel();

    // Parameters mapped by index
    let cutoff_param = ctx.param(0); // 0.02 .. 0.45
    let res_param = ctx.param(1); // 0.05 .. 1.9
    let drive_param = ctx.param(2); // 1.0  .. 8.0
    let gain_param = ctx.param(3); // 0.0  .. 0.5

    // Dual detuned saw oscillators
    let saw1 = phasor(ctx, freq, sr) * 2.0 - 1.0;
    let saw2 = phasor(ctx, freq * 1.005, sr) * 2.0 - 1.0;
    let osc_mix = (saw1 + saw2) * 0.5;

    let env = adsr(ctx, gate, 0.003, 0.0002, 0.45, 0.00015);

    // 4x oversampled filter + nonlinear saturation
    let saturated = ctx.oversample(4, osc_mix, |ctx, x_4x| {
        let g = (cutoff_param + env * 0.25) * 0.25;
        let filtered = tpt_svf_lp(ctx, x_4x, g, res_param);
        (filtered * drive_param).tanh()
    });

    let out = saturated * env * vel * gain_param;
    ctx.out(out, out);
}

// =============================================================================
// Master FX Patch (Stereo Ping-Pong Delay + Soft Clipper)
// =============================================================================

fn build_master_fx(ctx: &mut GraphContext, sr: f32) {
    let in_l = ctx.audio_in(0);
    let in_r = ctx.audio_in(1);

    // Master FX parameters (IDs 4 and 5, continuing after voice params 0..3)
    let delay_mix = ctx.param(4); // 0.0 .. 0.6
    let delay_feedback = ctx.param(5); // 0.0 .. 0.85

    // Allocate two 2-second circular memory tapes
    let tape_len = (sr as usize * 2).next_power_of_two();
    let tape_l = ctx.alloc_tape(tape_len, false);
    let tape_r = ctx.alloc_tape(tape_len, false);

    // Shared circular write pointer
    let (write_ptr, w_write_ptr) = ctx.feedback();
    let next_w = (write_ptr + 1.0).wrap(tape_len as f32);
    w_write_ptr.set(next_w);

    // Dotted-eighth / quarter stereo offset (375 ms Left, 500 ms Right)
    let delay_samples_l = sr * 0.375;
    let delay_samples_r = sr * 0.500;

    let read_ptr_l =
        (next_w - ctx.c(delay_samples_l) + ctx.c(tape_len as f32)).wrap(tape_len as f32);
    let read_ptr_r =
        (next_w - ctx.c(delay_samples_r) + ctx.c(tape_len as f32)).wrap(tape_len as f32);

    let tap_l = ctx.tape_read_interp(tape_l, read_ptr_l);
    let tap_r = ctx.tape_read_interp(tape_r, read_ptr_r);

    // Gentle 1-pole tone damping inside the delay feedback loop
    let (damp_l, w_damp_l) = ctx.feedback();
    let (damp_r, w_damp_r) = ctx.feedback();
    let filt_l = damp_l + ctx.c(0.35) * (tap_l - damp_l);
    let filt_r = damp_r + ctx.c(0.35) * (tap_r - damp_r);
    w_damp_l.set(filt_l);
    w_damp_r.set(filt_r);

    // Cross-feed Left -> Right and Right -> Left for ping-pong stereo width
    ctx.tape_write(tape_l, next_w, in_l + filt_r * delay_feedback);
    ctx.tape_write(tape_r, next_w, in_r + filt_l * delay_feedback);

    // Wet/Dry mix + analog-style Tanh master safety limiter
    let mix_l = (in_l + filt_l * delay_mix).tanh();
    let mix_r = (in_r + filt_r * delay_mix).tanh();

    ctx.out(mix_l, mix_r);
}

// =============================================================================
// CLAP Parameters
// =============================================================================

#[derive(Params)]
pub struct SynthParams {
    #[id = "cutoff"]
    pub cutoff: FloatParam,
    #[id = "res"]
    pub resonance: FloatParam,
    #[id = "drive"]
    pub drive: FloatParam,
    #[id = "gain"]
    pub gain: FloatParam,
    #[id = "dly_mix"]
    pub delay_mix: FloatParam,
    #[id = "dly_fb"]
    pub delay_feedback: FloatParam,
}

impl Default for SynthParams {
    fn default() -> Self {
        Self {
            cutoff: FloatParam::new(
                "Cutoff",
                0.12,
                FloatRange::Skewed {
                    min: 0.01,
                    max: 0.45,
                    factor: FloatRange::skew_factor(-1.5),
                },
            )
            .with_smoother(SmoothingStyle::Logarithmic(20.0)),

            resonance: FloatParam::new(
                "Resonance",
                0.6,
                FloatRange::Linear {
                    min: 0.05,
                    max: 1.9,
                },
            )
            .with_smoother(SmoothingStyle::Linear(20.0)),

            drive: FloatParam::new("Drive", 1.5, FloatRange::Linear { min: 1.0, max: 8.0 })
                .with_smoother(SmoothingStyle::Linear(20.0)),

            gain: FloatParam::new(
                "Master Gain",
                0.25,
                FloatRange::Linear { min: 0.0, max: 0.5 },
            )
            .with_smoother(SmoothingStyle::Linear(20.0)),

            delay_mix: FloatParam::new(
                "Delay Mix",
                0.25,
                FloatRange::Linear { min: 0.0, max: 0.6 },
            )
            .with_smoother(SmoothingStyle::Linear(20.0)),

            delay_feedback: FloatParam::new(
                "Delay Feedback",
                0.45,
                FloatRange::Linear {
                    min: 0.0,
                    max: 0.85,
                },
            )
            .with_smoother(SmoothingStyle::Linear(20.0)),
        }
    }
}

// =============================================================================
// CLAP Plugin
// =============================================================================

pub struct TuringSynth {
    params: Arc<SynthParams>,
    graph: Option<engine::CompiledGraph>,
    voices: Vec<VoiceState>,
    next_voice_rr: usize,
    max_voices: usize,

    // Global Master Effects Bus (runs once per sample after voice sum)
    fx_graph: Option<engine::CompiledGraph>,
    fx_state: Option<VoiceState>,
}

impl Default for TuringSynth {
    fn default() -> Self {
        Self {
            params: Arc::new(SynthParams::default()),
            graph: None,
            voices: Vec::new(),
            next_voice_rr: 0,
            max_voices: DEFAULT_MAX_VOICES,
            fx_graph: None,
            fx_state: None,
        }
    }
}

impl Plugin for TuringSynth {
    const NAME: &'static str = "TuringSynth";
    const VENDOR: &'static str = "TuringDSP";
    const URL: &'static str = "https://github.com/mkohlhaas/Rust-Turing-Signal-Engine";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = "0.1.0";

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: None,
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    const MIDI_INPUT: MidiConfig = MidiConfig::Basic;
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn initialize(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        _context: &mut impl InitContext<Self>,
    ) -> bool {
        let compiled = GraphBuilder::build(|ctx| {
            build_poly_synth_voice(ctx, buffer_config.sample_rate);
        })
        .expect("Failed to compile TuringSynth DSP graph");

        let fx_compiled = GraphBuilder::build(|ctx| {
            build_master_fx(ctx, buffer_config.sample_rate);
        })
        .expect("Failed to compile master FX graph");

        // Pre-allocate all voices on the main/init thread
        self.voices = (0..self.max_voices)
            .map(|_| VoiceState::new(&compiled))
            .collect();
        self.graph = Some(compiled);

        // Pre-allocate master FX state (single instance)
        self.fx_state = Some(VoiceState::new(&fx_compiled));
        self.fx_graph = Some(fx_compiled);

        true
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.active = false;
            v.gate = 0.0;
            v.delays.fill(0.0);
            v.audio_in = [[0.0; 2]; BLOCK];
            for t in &mut v.tapes {
                t.fill(0.0);
            }
        }
        if let Some(fx) = &mut self.fx_state {
            fx.delays.fill(0.0);
            fx.audio_in = [[0.0; 2]; BLOCK];
            for t in &mut fx.tapes {
                t.fill(0.0);
            }
        }
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let n_frames = buffer.samples();
        let mut frame_idx = 0;
        let mut samples = buffer.iter_samples();

        let mut next_event = context.next_event();

        // Process in blocks of BLOCK frames for cache locality.
        // Single-sample feedback (`Delay`) stays sequential within a block;
        // feedforward math runs on contiguous wire arrays.
        while frame_idx < n_frames {
            let len = (n_frames - frame_idx).min(BLOCK);
            let block_end = frame_idx + len;

            // 1. Dispatch all CLAP / MIDI events whose timing falls in this block.
            while let Some(event) = next_event {
                if event.timing() as usize >= block_end {
                    break;
                }
                match event {
                    NoteEvent::NoteOn {
                        note,
                        velocity,
                        voice_id,
                        ..
                    } => {
                        let slot = self.allocate_voice();
                        self.voices[slot].trigger(voice_id, note, velocity);
                    }
                    NoteEvent::NoteOff { note, voice_id, .. } => {
                        for v in &mut self.voices {
                            if v.active && v.matches(voice_id, note) {
                                v.gate = 0.0;
                            }
                        }
                    }
                    NoteEvent::Choke { note, voice_id, .. } => {
                        for v in &mut self.voices {
                            if v.active && v.matches(voice_id, note) {
                                v.active = false;
                                v.gate = 0.0;
                            }
                        }
                    }
                    NoteEvent::PolyTuning { voice_id, tuning, .. } => {
                        // CLAP per-note pitch expression (MPE / micro-pitch)
                        for v in &mut self.voices {
                            if v.active && v.note_id == voice_id {
                                let semis = (v.note as f32 - 69.0) + tuning;
                                v.pitch_hz = 440.0 * 2.0f32.powf(semis / 12.0);
                            }
                        }
                    }
                    _ => {}
                }
                next_event = context.next_event();
            }

            // 2. Advance parameter smoothers once per block.
            //    (Sample-accurate automation can be restored by computing
            //     per-sample param arrays instead.)
            let param_vals = [
                self.params.cutoff.smoothed.next(),
                self.params.resonance.smoothed.next(),
                self.params.drive.smoothed.next(),
                self.params.gain.smoothed.next(),
                self.params.delay_mix.smoothed.next(),
                self.params.delay_feedback.smoothed.next(),
            ];

            // 3. Sum all active voices into block buffers.
            let mut sum_l = [0.0; BLOCK];
            let mut sum_r = [0.0; BLOCK];

            // Process voices in cross-voice SIMD groups of 4 for feedforward
            // math. Remaining 1-3 voices fall back to the scalar path.
            let voice_chunks = self.voices.chunks_mut(SIMD_VOICES);
            for chunk in voice_chunks {
                if chunk.len() == SIMD_VOICES {
                    // SIMD path: 4 voices at once (JIT SIMD if available, else interpreted SIMD)
                    let arr: &mut [VoiceState; SIMD_VOICES] = chunk.try_into().unwrap();
                    let mut l_out = [[0.0; BLOCK]; SIMD_VOICES];
                    let mut r_out = [[0.0; BLOCK]; SIMD_VOICES];
                    let g = self.graph.as_ref().expect("voice graph not compiled");
                    g.tick_block_jit_simd4(arr, &param_vals, len, &mut l_out, &mut r_out);

                    // Sum horizontally and check auto-sleep per voice
                    for v in 0..SIMD_VOICES {
                        let voice = &mut arr[v];
                        if !voice.active {
                            continue;
                        }
                        for i in 0..len {
                            sum_l[i] += l_out[v][i];
                            sum_r[i] += r_out[v][i];
                        }

                        // Auto-sleep silent voices after release tail finishes
                        if voice.gate <= 0.0
                            && l_out[v][len - 1].abs() < 1e-5
                            && r_out[v][len - 1].abs() < 1e-5
                        {
                            voice.idle_samples += len;
                            if voice.idle_samples > 2048 {
                                voice.active = false;
                            }
                        } else {
                            voice.idle_samples = 0;
                        }
                    }
                } else {
                    // Scalar path for remaining 1-3 voices
                    for voice in chunk.iter_mut() {
                        if !voice.active {
                            continue;
                        }
                        let g = self.graph.as_ref().expect("voice graph not compiled");
                        let mut l = [0.0; BLOCK];
                        let mut r = [0.0; BLOCK];
                        let audio_in = voice.audio_in; // Copy: [[f32; 2]; BLOCK] is Copy
                        g.tick_block_jit(voice, &param_vals, &audio_in, len, &mut l, &mut r);
                        for i in 0..len {
                            sum_l[i] += l[i];
                            sum_r[i] += r[i];
                        }

                        // Auto-sleep silent voices after release tail finishes
                        if voice.gate <= 0.0
                            && l[len - 1].abs() < 1e-5
                            && r[len - 1].abs() < 1e-5
                        {
                            voice.idle_samples += len;
                            if voice.idle_samples > 2048 {
                                voice.active = false;
                            }
                        } else {
                            voice.idle_samples = 0;
                        }
                    }
                }
            }

            // 4. Run summed output through master FX bus (block-based).
            let (mut final_l, mut final_r) = (sum_l, sum_r);
            if let (Some(fx_g), Some(fx_s)) =
                (self.fx_graph.as_ref(), self.fx_state.as_mut())
            {
                // Feed the per-sample summed audio into the FX graph's input wires.
                for i in 0..len {
                    fx_s.audio_in[i] = [sum_l[i], sum_r[i]];
                }
                let mut fl = [0.0; BLOCK];
                let mut fr = [0.0; BLOCK];
                let audio_in = fx_s.audio_in; // Copy: [[f32; 2]; BLOCK] is Copy
                fx_g.tick_block_jit(fx_s, &param_vals, &audio_in, len, &mut fl, &mut fr);
                final_l = fl;
                final_r = fr;
            }

            // 5. Write stereo output to host.
            for i in 0..len {
                if let Some(mut frame) = samples.next() {
                    *frame.get_mut(0).expect("left channel") = final_l[i];
                    *frame.get_mut(1).expect("right channel") = final_r[i];
                }
            }

            frame_idx += len;
        }

        ProcessStatus::Normal
    }
}

impl TuringSynth {
    fn allocate_voice(&mut self) -> usize {
        // Prefer an inactive voice first
        if let Some(idx) = self.voices.iter().position(|v| !v.active) {
            return idx;
        }
        // Otherwise steal oldest/round-robin voice
        let idx = self.next_voice_rr;
        self.next_voice_rr = (self.next_voice_rr + 1) % self.max_voices;
        idx
    }
}

impl ClapPlugin for TuringSynth {
    const CLAP_ID: &'static str = "com.turingdsp.turingsynth";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("Turing-complete signal-flow synthesizer");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::Instrument,
        ClapFeature::Synthesizer,
        ClapFeature::Stereo,
    ];
}

nih_export_clap!(TuringSynth);
