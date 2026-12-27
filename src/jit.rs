use crate::engine::{BLOCK, OpCode};
use cranelift_codegen::ir::{self, types, condcodes::FloatCC, InstBuilder};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use target_lexicon::Triple;

/// A JIT-compiled version of a `CompiledGraph`'s op schedule.
///
/// Compiled once at graph-build time (main thread), then called from the
/// audio thread for each voice block. Replaces the `match`-based interpreter
/// with straight-line machine code, eliminating per-op dispatch overhead.
pub struct JitCompiledGraph {
    func_ptr: *mut std::ffi::c_void,
    wire_count: usize,
    delay_count: usize,
    tape_count: usize,
    param_count: usize,
}

unsafe impl Send for JitCompiledGraph {}
unsafe impl Sync for JitCompiledGraph {}

impl JitCompiledGraph {
    pub fn new(
        ops: &[OpCode],
        wire_count: usize,
        delay_count: usize,
        tape_count: usize,
        param_count: usize,
    ) -> Result<Self, String> {
        let func_ptr = compile_jit_function(ops, wire_count, delay_count, tape_count, param_count)?;
        Ok(JitCompiledGraph {
            func_ptr,
            wire_count,
            delay_count,
            tape_count,
            param_count,
        })
    }

    /// Call the compiled function for one voice block.
    ///
    /// # Safety
    /// The caller must ensure all pointers are valid for the duration of the call.
    pub unsafe fn call(
        &self,
        wires: &mut [[f32; BLOCK]],
        delays: &mut [f32],
        tapes: &mut [Vec<f32>],
        tape_lens: &[usize],
        params: &[f32],
        audio_in: &[[f32; 2]],
        pitch_hz: f32,
        gate: f32,
        velocity: f32,
        len: usize,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        type FuncType = unsafe extern "C" fn(
            *mut f32,     // wires_ptr: wire_count * BLOCK f32s
            *mut f32,     // delays_ptr: delay_count f32s
            *mut *mut f32,// tapes_ptr: tape_count tape data pointers
            *mut usize,   // tape_lens_ptr: tape_count tape lengths
            *const f32,   // params_ptr: param_count f32s
            i32,          // len
            *mut f32,     // out_l_ptr
            *mut f32,     // out_r_ptr
            *const f32,   // audio_in_ptr: len * 2 f32s (lane * 2 + channel)
            f32,          // pitch_hz
            f32,          // gate
            f32,          // velocity
        ) -> ();

        let func: FuncType = std::mem::transmute(self.func_ptr);

        // Build tape pointer array (each Vec<f32> is a separate allocation)
        let mut tape_ptrs: Vec<*mut f32> = tapes.iter_mut().map(|t| t.as_mut_ptr()).collect();

        // Flatten audio_in to [f32; 2] per lane
        let audio_in_flat: Vec<f32> = audio_in.iter().flat_map(|&[l, r]| [l, r]).collect();

        func(
            wires.as_mut_ptr() as *mut f32,
            delays.as_mut_ptr(),
            tape_ptrs.as_mut_ptr(),
            tape_lens.as_ptr() as *mut usize,
            params.as_ptr(),
            len as i32,
            out_l.as_mut_ptr(),
            out_r.as_mut_ptr(),
            audio_in_flat.as_ptr(),
            pitch_hz,
            gate,
            velocity,
        );
    }
}

/// Compile an `OpCode` schedule to native machine code via Cranelift JIT.
fn compile_jit_function(
    ops: &[OpCode],
    wire_count: usize,
    delay_count: usize,
    _tape_count: usize,
    _param_count: usize,
) -> Result<*mut std::ffi::c_void, String> {
    let triple = Triple::host();
    let _isa = cranelift_codegen::isa::lookup(triple)
        .map_err(|e| format!("No ISA for host triple: {:?}", e))?;

    let libcall_names = Box::new(cranelift_module::default_libcall_names());
    let jit_builder = JITBuilder::with_flags(&[], libcall_names)
        .map_err(|e| format!("JITBuilder error: {:?}", e))?;
    let mut jit_module = JITModule::new(jit_builder);

    // ---- Function signature ----
    // (i64 wires_ptr, i64 delays_ptr, i64 tapes_ptr, i64 tape_lens_ptr,
    //  i64 params_ptr, i32 len, i64 out_l_ptr, i64 out_r_ptr,
    //  i64 audio_in_ptr, f32 pitch_hz, f32 gate, f32 velocity) -> ()
    let mut sig = ir::Signature::new(CallConv::SystemV);
    sig.params.push(ir::AbiParam::new(types::I64)); // wires_ptr
    sig.params.push(ir::AbiParam::new(types::I64)); // delays_ptr
    sig.params.push(ir::AbiParam::new(types::I64)); // tapes_ptr
    sig.params.push(ir::AbiParam::new(types::I64)); // tape_lens_ptr
    sig.params.push(ir::AbiParam::new(types::I64)); // params_ptr
    sig.params.push(ir::AbiParam::new(types::I32)); // len
    sig.params.push(ir::AbiParam::new(types::I64)); // out_l_ptr
    sig.params.push(ir::AbiParam::new(types::I64)); // out_r_ptr
    sig.params.push(ir::AbiParam::new(types::I64)); // audio_in_ptr
    sig.params.push(ir::AbiParam::new(types::F32)); // pitch_hz
    sig.params.push(ir::AbiParam::new(types::F32)); // gate
    sig.params.push(ir::AbiParam::new(types::F32)); // velocity

    let func_id = jit_module
        .declare_function("tick_block_jit", Linkage::Export, &sig)
        .map_err(|e| format!("declare_function: {:?}", e))?;

    // ---- Build function body ----
    let mut codegen_ctx = Context::new();
    codegen_ctx.func = ir::Function::new();
    let param_types: Vec<ir::Type> = sig.params.iter().map(|p| p.value_type).collect();
    codegen_ctx.func.signature = sig;

    let mut builder_ctx = FunctionBuilderContext::new();
    let mut builder = FunctionBuilder::new(&mut codegen_ctx.func, &mut builder_ctx);

    // Entry block with function params as block params
    let entry_block = builder.create_block();
    for &pty in &param_types {
        builder.append_block_param(entry_block, pty);
    }
    builder.switch_to_block(entry_block);

    let ep = builder.block_params(entry_block);
    let wires_ptr = ep[0];
    let delays_ptr = ep[1];
    let tapes_ptr = ep[2];
    let tape_lens_ptr = ep[3];
    let params_ptr = ep[4];
    let len_param = ep[5];
    let out_l_ptr = ep[6];
    let out_r_ptr = ep[7];
    let audio_in_ptr = ep[8];
    let pitch_hz_val = ep[9];
    let gate_val = ep[10];
    let velocity_val = ep[11];

    // ---- Constants ----
    let i64_one = builder.ins().iconst(types::I64, 1);
    let i64_zero = builder.ins().iconst(types::I64, 0);
    let block_size = BLOCK as i64 * 4;
    let block_size_imm = builder.ins().iconst(types::I64, block_size);
    let f32_zero = builder.ins().iconst(types::F32, 0);
    let f32_one = builder.ins().iconst(types::F32, 1);
    let i64_4 = builder.ins().iconst(types::I64, 4);
    let i64_8 = builder.ins().iconst(types::I64, 8);
    let f32_1e_12 = builder.ins().iconst(types::F32, 1e-12_f32.to_bits() as i64);

    // ---- Load initial delay values ----
    let mut initial_carries: Vec<ir::Value> = Vec::with_capacity(delay_count);
    for d in 0..delay_count {
        let addr = builder.ins().iadd_imm(delays_ptr, (d as i64) * 4);
        let val = builder.ins().load(types::F32, ir::MemFlags::new(), addr, 0);
        initial_carries.push(val);
    }

    // ---- Loop header block ----
    let mut loop_param_types = vec![types::I64];
    for _ in 0..delay_count {
        loop_param_types.push(types::F32);
    }
    let loop_header = builder.create_block();
    for &pty in &loop_param_types {
        builder.append_block_param(loop_header, pty);
    }

    // Branch from entry to loop header
    let mut loop_args = vec![i64_zero];
    loop_args.extend_from_slice(&initial_carries);
    builder.ins().jump(loop_header, &loop_args);

    // ---- Switch to loop header ----
    builder.switch_to_block(loop_header);
    let lp = builder.block_params(loop_header);
    let counter = lp[0];
    let mut delay_carries: Vec<ir::Value> = lp[1..].to_vec();

    // ---- Loop condition: counter < len ----
    let len_i64 = builder.ins().uextend(types::I64, len_param);
    let cond = builder.ins().icmp(ir::condcodes::IntCC::SignedLessThan, counter, len_i64);
    let loop_body = builder.create_block();
    let exit_block = builder.create_block();
    builder.ins().brif(cond, loop_body, &[], exit_block, &[]);

    // ---- Switch to loop body ----
    builder.switch_to_block(loop_body);

    // Wire SSA tracking (reset per lane — all None at start of loop body)
    let mut wire_values: Vec<Option<ir::Value>> = vec![None; wire_count];

    // Emit each op for the current lane
    for op in ops {
        emit_op_inline(
            &mut builder, &mut wire_values, &mut delay_carries,
            wires_ptr, delays_ptr, tapes_ptr, tape_lens_ptr, params_ptr,
            audio_in_ptr, counter,
            op,
            pitch_hz_val, gate_val, velocity_val,
            out_l_ptr, out_r_ptr,
            f32_zero, f32_one, i64_4, i64_8, block_size_imm, i64_one, f32_1e_12,
            ops,
        );
    }

    // ---- Back edge: increment counter and branch to loop header ----
    let new_counter = builder.ins().iadd(counter, i64_one);
    let mut back_args = vec![new_counter];
    back_args.extend_from_slice(&delay_carries);
    builder.ins().jump(loop_header, &back_args);

    // ---- Switch to exit block ----
    builder.switch_to_block(exit_block);

    // Store delay carries back to memory
    for (d, carry) in delay_carries.iter().enumerate() {
        let addr = builder.ins().iadd_imm(delays_ptr, (d as i64) * 4);
        builder.ins().store(ir::MemFlags::new(), *carry, addr, 0);
    }

    // Return unit (void function)
    builder.ins().return_(&[]);

    builder.finalize();

    // ---- Define in JIT module (compiles internally) ----
    jit_module
        .define_function(func_id, &mut codegen_ctx)
        .map_err(|e| format!("JIT define_function: {:?}", e))?;

    let ptr = jit_module.get_finalized_function(func_id);

    Ok(ptr as *mut std::ffi::c_void)
}

/// Emit a single op for the current lane, inline within loop_body.
#[allow(clippy::too_many_arguments)]
fn emit_op_inline(
    builder: &mut FunctionBuilder,
    wire_values: &mut Vec<Option<ir::Value>>,
    delay_carries: &mut Vec<ir::Value>,
    wires_ptr: ir::Value,
    delays_ptr: ir::Value,
    tapes_ptr: ir::Value,
    tape_lens_ptr: ir::Value,
    params_ptr: ir::Value,
    audio_in_ptr: ir::Value,
    lane: ir::Value,
    op: &OpCode,
    pitch_hz: ir::Value,
    gate: ir::Value,
    velocity: ir::Value,
    out_l_ptr: ir::Value,
    out_r_ptr: ir::Value,
    f32_zero: ir::Value,
    f32_one: ir::Value,
    i64_4: ir::Value,
    i64_8: ir::Value,
    block_size_imm: ir::Value,
    i64_one: ir::Value,
    f32_1e_12: ir::Value,
    ops: &[OpCode],
) {
    // Helper: load a wire value lazily (cached per lane in wire_values)
    macro_rules! load_wire {
        ($wire_id:expr) => {{
            let idx = $wire_id as usize;
            if let Some(v) = wire_values[idx] {
                v
            } else {
                let wire_id_const = builder.ins().iconst(types::I16, $wire_id as i64);
                let wid_i64 = builder.ins().uextend(types::I64, wire_id_const);
                let wire_off = builder.ins().imul(wid_i64, block_size_imm);
                let lane_off = builder.ins().imul(lane, i64_4);
                let addr = builder.ins().iadd(wires_ptr, wire_off);
                let addr = builder.ins().iadd(addr, lane_off);
                let val = builder.ins().load(types::F32, ir::MemFlags::new(), addr, 0);
                wire_values[idx] = Some(val);
                val
            }
        }};
    }

    // Helper: store a wire value (updates cache and memory)
    macro_rules! store_wire {
        ($wire_id:expr, $val:expr) => {{
            let idx = $wire_id as usize;
            wire_values[idx] = Some($val);
            let wire_id_const = builder.ins().iconst(types::I16, $wire_id as i64);
            let wid_i64 = builder.ins().uextend(types::I64, wire_id_const);
            let wire_off = builder.ins().imul(wid_i64, block_size_imm);
            let lane_off = builder.ins().imul(lane, i64_4);
            let addr = builder.ins().iadd(wires_ptr, wire_off);
            let addr = builder.ins().iadd(addr, lane_off);
            builder.ins().store(ir::MemFlags::new(), $val, addr, 0);
        }};
    }

    match op {
        OpCode::Add { a, b, out } => {
            let va = load_wire!(*a);
            let vb = load_wire!(*b);
            let res = builder.ins().fadd(va, vb);
            store_wire!(*out, res);
        }
        OpCode::Sub { a, b, out } => {
            let va = load_wire!(*a);
            let vb = load_wire!(*b);
            let res = builder.ins().fsub(va, vb);
            store_wire!(*out, res);
        }
        OpCode::Mul { a, b, out } => {
            let va = load_wire!(*a);
            let vb = load_wire!(*b);
            let res = builder.ins().fmul(va, vb);
            store_wire!(*out, res);
        }
        OpCode::Div { a, b, out } => {
            let va = load_wire!(*a);
            let vb = load_wire!(*b);
            let abs_b = builder.ins().fabs(vb);
            let cond = builder.ins().fcmp(FloatCC::GreaterThan, abs_b, f32_1e_12);
            let div_res = builder.ins().fdiv(va, vb);
            let zero = builder.ins().iconst(types::F32, 0);
            let res = builder.ins().select(cond, div_res, zero);
            store_wire!(*out, res);
        }
        OpCode::Gt { a, b, out } => {
            let va = load_wire!(*a);
            let vb = load_wire!(*b);
            let cond = builder.ins().fcmp(FloatCC::GreaterThan, va, vb);
            let res = builder.ins().select(cond, f32_one, f32_zero);
            store_wire!(*out, res);
        }
        OpCode::Select { cond, a, b, out } => {
            let vc = load_wire!(*cond);
            let cond_mask = builder.ins().fcmp(FloatCC::GreaterThan, vc, f32_zero);
            let va = load_wire!(*a);
            let vb = load_wire!(*b);
            let res = builder.ins().select(cond_mask, va, vb);
            store_wire!(*out, res);
        }
        OpCode::Floor { input, out } => {
            let vi = load_wire!(*input);
            let res = builder.ins().floor(vi);
            store_wire!(*out, res);
        }
        OpCode::Tanh { input, out } => {
            let vi = load_wire!(*input);
            // tanh(x) ≈ x * (27 + x^2) / (27 + 3*x^2) — accurate enough for audio saturation
            let x2 = builder.ins().fmul(vi, vi);
            let f27 = builder.ins().iconst(types::F32, 27);
            let f3 = builder.ins().iconst(types::F32, 3);
            let f27_x2 = builder.ins().fadd(f27, x2);
            let num = builder.ins().fmul(vi, f27_x2);
            let f3_x2 = builder.ins().fmul(f3, x2);
            let den = builder.ins().fadd(f27, f3_x2);
            let res = builder.ins().fdiv(num, den);
            store_wire!(*out, res);
        }
        OpCode::Delay { delay_idx, read_out, write_input } => {
            let d_idx = *delay_idx as usize;
            let carry = delay_carries[d_idx];
            store_wire!(*read_out, carry);
            let new_carry = load_wire!(*write_input);
            delay_carries[d_idx] = new_carry;
        }
        OpCode::TapeRead { tape, addr, out } => {
            let vaddr = load_wire!(*addr);
            emit_tape_read(
                builder, wire_values,
                tapes_ptr, tape_lens_ptr,
                vaddr, *tape, *out,
                lane, wires_ptr,
                block_size_imm, i64_4, i64_one, i64_8,
            );
        }
        OpCode::TapeWrite { tape, addr, val, out } => {
            let vaddr = load_wire!(*addr);
            let vval = load_wire!(*val);
            emit_tape_write(
                builder,
                tapes_ptr, tape_lens_ptr,
                vaddr, vval, *tape,
                lane, wires_ptr,
                block_size_imm, i64_4, i64_one, i64_8,
            );
            store_wire!(*out, vval);
        }
        OpCode::Oversample { factor, start_op, end_op, in_wire, sub_in_wire, sub_out_wire, out_wire } => {
            let x = load_wire!(*in_wire);
            let factor_f32 = builder.ins().iconst(types::F32, *factor as i64);
            let x_scaled = builder.ins().fmul(x, factor_f32);

            for step in 0..*factor {
                let sub_in_val = if step == 0 { x_scaled } else { f32_zero };
                store_wire!(*sub_in_wire, sub_in_val);

                // Execute inner ops inline
                for inner_op in &ops[*start_op as usize..*end_op as usize] {
                    emit_op_inline(
                        builder, wire_values, delay_carries,
                        wires_ptr, delays_ptr, tapes_ptr, tape_lens_ptr, params_ptr,
                        audio_in_ptr, lane,
                        inner_op,
                        pitch_hz, gate, velocity,
                        out_l_ptr, out_r_ptr,
                        f32_zero, f32_one, i64_4, i64_8, block_size_imm, i64_one, f32_1e_12,
                        ops,
                    );
                }

                if step == factor - 1 {
                    let sub_out = load_wire!(*sub_out_wire);
                    store_wire!(*out_wire, sub_out);
                }
            }
        }
        OpCode::NoteFreq { out } => {
            store_wire!(*out, pitch_hz);
        }
        OpCode::NoteGate { out } => {
            store_wire!(*out, gate);
        }
        OpCode::NoteVel { out } => {
            store_wire!(*out, velocity);
        }
        OpCode::ClapParam { id, out } => {
            let id_id_const = builder.ins().iconst(types::I16, *id as i64);
            let id_i64 = builder.ins().uextend(types::I64, id_id_const);
            let param_off = builder.ins().imul(id_i64, i64_4);
            let param_addr = builder.ins().iadd(params_ptr, param_off);
            let val = builder.ins().load(types::F32, ir::MemFlags::new(), param_addr, 0);
            store_wire!(*out, val);
        }
        OpCode::Out { left, right } => {
            let vl = load_wire!(*left);
            let vr = load_wire!(*right);
            let lane_off = builder.ins().imul(lane, i64_4);
            let out_l_addr = builder.ins().iadd(out_l_ptr, lane_off);
            let out_r_addr = builder.ins().iadd(out_r_ptr, lane_off);
            builder.ins().store(ir::MemFlags::new(), vl, out_l_addr, 0);
            builder.ins().store(ir::MemFlags::new(), vr, out_r_addr, 0);
        }
        OpCode::AudioIn { channel, out } => {
            let two_i64 = builder.ins().iconst(types::I64, 2);
            let lane_times_2 = builder.ins().imul(lane, two_i64);
            let chan_id_const = builder.ins().iconst(types::I16, *channel as i64);
            let chan_i64 = builder.ins().uextend(types::I64, chan_id_const);
            let offset = builder.ins().iadd(lane_times_2, chan_i64);
            let byte_off = builder.ins().imul(offset, i64_4);
            let addr = builder.ins().iadd(audio_in_ptr, byte_off);
            let val = builder.ins().load(types::F32, ir::MemFlags::new(), addr, 0);
            store_wire!(*out, val);
        }
        OpCode::FusedMulAdd { a, b, c, out } => {
            let va = load_wire!(*a);
            let vb = load_wire!(*b);
            let vc = load_wire!(*c);
            let res = builder.ins().fma(va, vb, vc);
            store_wire!(*out, res);
        }
    }
}

/// Emit a tape read inline (stores result to wire cache and memory).
#[allow(clippy::too_many_arguments)]
fn emit_tape_read(
    builder: &mut FunctionBuilder,
    wire_values: &mut Vec<Option<ir::Value>>,
    tapes_ptr: ir::Value,
    tape_lens_ptr: ir::Value,
    addr_val: ir::Value,
    tape: u16,
    out: u16,
    lane: ir::Value,
    wires_ptr: ir::Value,
    block_size_imm: ir::Value,
    i64_4: ir::Value,
    i64_one: ir::Value,
    i64_8: ir::Value,
) {
    let tape_id_const = builder.ins().iconst(types::I16, tape as i64);
    let tape_id_i64 = builder.ins().uextend(types::I64, tape_id_const);
    let tape_slot = builder.ins().imul(tape_id_i64, i64_8);
    let tape_ptr_slot = builder.ins().iadd(tapes_ptr, tape_slot);
    let tape_data_ptr = builder.ins().load(types::I64, ir::MemFlags::new(), tape_ptr_slot, 0);

    let tape_len_slot = builder.ins().imul(tape_id_i64, i64_8);
    let tape_len_ptr_slot = builder.ins().iadd(tape_lens_ptr, tape_len_slot);
    let tape_len = builder.ins().load(types::I64, ir::MemFlags::new(), tape_len_ptr_slot, 0);

    let addr_i64 = builder.ins().uextend(types::I64, addr_val);
    let mask = builder.ins().isub(tape_len, i64_one);
    let idx = builder.ins().band(addr_i64, mask);
    let byte_offset = builder.ins().imul(idx, i64_4);
    let tape_addr = builder.ins().iadd(tape_data_ptr, byte_offset);
    let val = builder.ins().load(types::F32, ir::MemFlags::new(), tape_addr, 0);

    // Store to wire cache and memory
    let idx = out as usize;
    wire_values[idx] = Some(val);
    let out_id_const = builder.ins().iconst(types::I16, out as i64);
    let wid_i64 = builder.ins().uextend(types::I64, out_id_const);
    let wire_off = builder.ins().imul(wid_i64, block_size_imm);
    let lane_off = builder.ins().imul(lane, i64_4);
    let addr = builder.ins().iadd(wires_ptr, wire_off);
    let addr = builder.ins().iadd(addr, lane_off);
    builder.ins().store(ir::MemFlags::new(), val, addr, 0);
}

/// Emit a tape write inline.
#[allow(clippy::too_many_arguments)]
fn emit_tape_write(
    builder: &mut FunctionBuilder,
    tapes_ptr: ir::Value,
    tape_lens_ptr: ir::Value,
    addr_val: ir::Value,
    val: ir::Value,
    tape: u16,
    _lane: ir::Value,
    _wires_ptr: ir::Value,
    _block_size_imm: ir::Value,
    i64_4: ir::Value,
    i64_one: ir::Value,
    i64_8: ir::Value,
) {
    let tape_id_const = builder.ins().iconst(types::I16, tape as i64);
    let tape_id_i64 = builder.ins().uextend(types::I64, tape_id_const);
    let tape_slot = builder.ins().imul(tape_id_i64, i64_8);
    let tape_ptr_slot = builder.ins().iadd(tapes_ptr, tape_slot);
    let tape_data_ptr = builder.ins().load(types::I64, ir::MemFlags::new(), tape_ptr_slot, 0);

    let tape_len_slot = builder.ins().imul(tape_id_i64, i64_8);
    let tape_len_ptr_slot = builder.ins().iadd(tape_lens_ptr, tape_len_slot);
    let tape_len = builder.ins().load(types::I64, ir::MemFlags::new(), tape_len_ptr_slot, 0);

    let addr_i64 = builder.ins().uextend(types::I64, addr_val);
    let mask = builder.ins().isub(tape_len, i64_one);
    let idx = builder.ins().band(addr_i64, mask);
    let byte_offset = builder.ins().imul(idx, i64_4);
    let tape_addr = builder.ins().iadd(tape_data_ptr, byte_offset);

    builder.ins().store(ir::MemFlags::new(), val, tape_addr, 0);
}
