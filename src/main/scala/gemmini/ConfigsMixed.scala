package gemmini

import chisel3._
import org.chipsalliance.cde.config.{Config, Parameters}
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.subsystem._
import freechips.rocketchip.tile.{BuildRoCC, OpcodeSet}

// =============================================================================
// Mixed-precision Gemmini config
//
// Goal: fp16-mul / fp32-accumulate coexisting with int8 and int2 in the merged
// tiered MpExeUnit (see memory: gemmini-mixed-precision-design).
//
// TYPE STRATEGY (locked):
//   inputType  = weightType = Float(5,11)   // 16-bit CONTAINER
//       - fp16 mode : bits interpreted as Float(5,11)
//       - int8 mode : low byte  (.asUInt(7,0).asSInt)
//       - int2 mode : low 2 bits
//     The int reinterpretation happens INSIDE MpExeUnit, NOT via Arithmetic[T].
//     16-bit container => sp_width = DIM*16; bus carries fp16 directly.
//
//   spatialArrayOutputType = accType = Float(8,24)   // fp32
//       Each lane converts its result (fp16-product OR int-product) to fp32 at
//       its output, so out_c / resp / acc are UNIFORMLY fp32. This removes the
//       need for a mode-aware accumulator/AccPipe (the former "deepest blocker").
//       Cost: int8 cross-K-tile accumulation is fp32-bounded (exact while the
//       running sum < 2^24; int2 effectively always exact). Acceptable since
//       fp32 is the end goal.
//
// ADDER TREE (in MpExeUnit, NOT set here): stays DUAL — cheap integer trees for
//   the int-only lanes (exact per pass), an AddRecFN-based FpAdderTree for the
//   fp/full lanes. Only the per-lane OUTPUT is converted to fp32.
//
// PROVISIONAL (finalized during the MpExeUnit tiered restructuring):
//   - weightType width no longer drives int2 packing. In the current MpExeUnit,
//     mp_ma_num = meshRows * (inputType.getWidth / weightType.getWidth); with
//     both = 16 this ratio is 1, so the old int2 4x-packing is gone. The
//     fp16 / int8 / int2 lane tiers must instead be set EXPLICITLY in MpExeUnit.
//   - Therefore this config LOCKS the four datatypes and basic sizing and
//     compiles/typechecks as a valid GemminiArrayConfig[Float,Float,Float], but
//     it is only FUNCTIONALLY correct once FpUnit.scala + the MpExeUnit changes
//     land. It is the type/parameter anchor for that work.
// =============================================================================

object GemminiMixedConfigs {
  // Base on the known-good FP16 config (already Float types + Float scale args),
  // then override exactly the fields our design fixes.
  val mixedFp16Config = GemminiFPConfigs.FP16DefaultConfig.copy(
    opcodes = OpcodeSet.custom3,

    // --- datatypes (the four locked decisions) ---
    inputType              = Float(5, 11),   // 16-bit container (fp16 / int8 / int2)
    weightType             = Float(5, 11),   // 16-bit weight container
    spatialArrayOutputType = Float(8, 24),   // lanes emit fp32
    accType                = Float(8, 24),   // fp32 accumulate

    // --- array size: match the int (default) Gemmini so int8/int2 behavior is comparable ---
    tileRows = 1, tileColumns = 1,
    meshRows = 16, meshColumns = 16,

    sp_capacity  = CapacityInKilobytes(256),
    acc_capacity = CapacityInKilobytes(64),

    headerFileName = "gemmini_params_mixed.h",
  )

  // ===========================================================================
  // mergedConfig — single unified int8/int2/fp16 engine (the "merge" direction).
  // Types follow the INT config (SInt8 / SInt2), NOT a Float container, so:
  //
  //   sp_width = meshColumns(16) * tileColumns(1) * inputType.getWidth(8) = 128b
  //
  //   - DIM = 16 (meshRows = meshColumns = 16). int8/int2 run the full 16x16.
  //   - int8 : 16 elements / 128b spad row -> full 16-deep contraction in 1 read.
  //   - fp16 : reconstructed from 2 int8 bytes -> 8 fp16 / 128b row. A logical
  //            16-deep fp contraction therefore needs 2 reads, accumulated as an
  //            INTERNAL 2-pass inside FpMularray (the 2-pass exists PRECISELY
  //            because the spad is 128b). fp uses ma_length = DIM/2 = 8 (half the
  //            FpPEs) -> fp mesh area ~ half of full-DIM.
  //   - acc cells = 32b (SInt32). The accumulator ADDER is mode-aware DUAL
  //     (int32 4xDIM parallel + fp32 DIM shared) in AccumulatorMem/AccPipe;
  //     int accumulates int32 (exact), fp accumulates fp32. Not a single type.
  //   - dataflow = WS. fp path reached via a RUNTIME mode (not type dispatch).
  //
  // Paired RTL still required for functional completeness:
  //   FpMularray 2-pass accumulator (FpUnit.scala) + FpPE 2-weight select +
  //   dual acc adder (AccumulatorMem/Scratchpad) + exe-unit dispatch unify +
  //   fp16-from-2-bytes reconstruction in the fp feed.
  // ===========================================================================
  val mergedConfig = GemminiConfigs.defaultConfig.copy(
    opcodes        = OpcodeSet.custom3,
    dataflow       = Dataflow.WS,
    // DIM=16 (128b spad = 16*int8), spad 512KB / acc 256KB.
    tileRows = 1, tileColumns = 1,
    meshRows = 16, meshColumns = 16,
    sp_capacity  = CapacityInKilobytes(512),
    acc_capacity = CapacityInKilobytes(256),
    // 32-bit mesh output so the resp/acc path carries fp32 without truncation.
    // int output uses this SInt(32); the fp unit emits its own Float(8,24) (also
    // 32b) -> different TYPES, same width, both fit the resp data lanes.
    spatialArrayOutputType = SInt(32.W),
    // build the shared fp32 acc adder (DIM AddRecFN) next to the per-bank int32
    // adders, so fp results accumulate in fp32 while int8/int2 stay exact int32.
    support_fp     = true,
    // Piecewise-linear activation on the mvout: kills BitNet's CPU SiLU (28.9 ms) and
    // YOLO's leaky-ReLU epilogue (~14 Mcyc/iter).
    //
    // 12 segments, not 8. Segment count is an ACCURACY knob, not an area knob -- each lane
    // has exactly one MulAddRecFN either way, and 8 -> 12 only adds 4 breakpoint comparators
    // and widens the coefficient mux. Measured SiLU minimax error with pinned asymptotes:
    // 4 seg 0.1187 | 6 seg 0.0239 | 8 seg ~0.014 | 12 seg 0.00886. Against the int8
    // quantisation noise the model already tolerates (max/440 RMS, = 0.0125 at range 5.5),
    // 8 is merely comparable while 12 is half of it, i.e. negligible for ANY plausible
    // activation range. Since the bitstream is a 12-hour commit, spend the comparators.
    has_pwl        = true,
    pwl_segments   = 12,
    pwl_sets       = 4,
    // headerFileName defaults to "gemmini_params.h" -> the merged config emits the
    // params header directly to the file the SW includes (no copy, no _merged.h).
  )
}

// Standalone RoCC config (custom3). Use for elaboration/test of the mixed unit.
class GemminiMixedConfig extends Config((site, here, up) => {
  case BuildRoCC => Seq(
    (p: Parameters) => {
      implicit val q = p
      implicit val v = implicitly[ValName]
      LazyModule(new Gemmini(GemminiMixedConfigs.mixedFp16Config))
    }
  )
})

// Standalone RoCC config (custom3) for the unified merge engine.
class MergedGemminiConfig extends Config((site, here, up) => {
  case BuildRoCC => Seq(
    (p: Parameters) => {
      implicit val q = p
      implicit val v = implicitly[ValName]
      LazyModule(new Gemmini(GemminiMixedConfigs.mergedConfig))
    }
  )
})

// =============================================================================
// DualGemmini (int + fp16/fp32) sharing one scratchpad — modeled on
// GemminiConfigs.DualGemminiConfig but with the fp side = mixedFp16Config
// (Float(5,11) in / Float(8,24) acc, routed to FpExeUnit via type-dispatch).
//
//   int side : chipConfig  (int2/int8, T=SInt)   opcode custom3
//   fp  side : mixedFp16Config (fp16/fp32, T=Float(5,11)) opcode custom2
//   16x16 int + 8x8 fp so sp_width matches (128b) and SharedExtMem requires hold.
//
// NOTE: the SharedExtMem `require`s fire at Chisel ELABORATION, not `sbt
// compile`. A clean compile only typechecks this; run a full elaboration
// (ChiselStage / chipyard build) to confirm the bank-matching requires pass.
// int-side fixes vs the stock DualGemminiConfig (which would fail these here):
//   sp_singleported=true and acc_banks=2 to match the fp side.
// =============================================================================
class DualGemminiFp16Config extends Config((site, here, up) => {
  case BuildRoCC => {
    var int_gemmini: Gemmini[_, _, _] = null
    var fp_gemmini: Gemmini[_, _, _] = null

    val int_fn = (p: Parameters) => {
      implicit val q = p
      int_gemmini = LazyModule(new Gemmini(GemminiConfigs.chipConfig.copy(
        opcodes = OpcodeSet.custom3,
        sp_capacity = CapacityInKilobytes(512), acc_capacity = CapacityInKilobytes(256), // defaultConfig level
        sp_singleported = true,   // match fp side (SharedExtMem require)
        acc_banks = 4,            // shared-acc require only needs int.acc_banks == fp.acc_banks
        use_shared_ext_mem = true,
        clock_gate = true
      )))
      int_gemmini
    }

    val fp_fn = (p: Parameters) => {
      implicit val q = p
      fp_gemmini = LazyModule(new Gemmini(GemminiMixedConfigs.mixedFp16Config.copy(
        opcodes = OpcodeSet.custom2,
        sp_capacity = CapacityInKilobytes(512), acc_capacity = CapacityInKilobytes(256), // defaultConfig level
        tileColumns = 1, tileRows = 1,
        meshColumns = 8, meshRows = 8,
        acc_singleported = true, acc_banks = 4, acc_sub_banks = 2,
        use_shared_ext_mem = true,
        ex_read_from_acc = false,
        ex_write_to_spad = false,
        hardcode_d_to_garbage_addr = true,
        headerFileName = "gemmini_params_mixed_fp16.h",
        acc_latency = 3,
        dataflow = Dataflow.WS,
        mesh_output_delay = 3,
        clock_gate = true
      )))

      InModuleBody {
        require(int_gemmini.config.sp_banks == fp_gemmini.config.sp_banks)
        require(int_gemmini.config.acc_banks == fp_gemmini.config.acc_banks)
        require(int_gemmini.config.acc_sub_banks == fp_gemmini.config.acc_sub_banks)
        require(int_gemmini.config.sp_singleported && fp_gemmini.config.sp_singleported)
        require(int_gemmini.config.acc_singleported && fp_gemmini.config.acc_singleported)

        require(int_gemmini.config.sp_bank_entries == fp_gemmini.config.sp_bank_entries)
        require(int_gemmini.spad.module.spad_mems(0).mask_len == fp_gemmini.spad.module.spad_mems(0).mask_len)
        require(int_gemmini.spad.module.spad_mems(0).mask_elem.getWidth == fp_gemmini.spad.module.spad_mems(0).mask_elem.getWidth)

        require(int_gemmini.config.acc_bank_entries == fp_gemmini.config.acc_bank_entries / 2)
        require(int_gemmini.config.acc_sub_banks == fp_gemmini.config.acc_sub_banks)
        require(int_gemmini.spad.module.acc_mems(0).mask_len == fp_gemmini.spad.module.acc_mems(0).mask_len * 2)
        require(int_gemmini.spad.module.acc_mems(0).mask_elem.getWidth == fp_gemmini.spad.module.acc_mems(0).mask_elem.getWidth)

        val spad_mask_len = int_gemmini.spad.module.spad_mems(0).mask_len
        val spad_data_len = int_gemmini.spad.module.spad_mems(0).mask_elem.getWidth
        val acc_mask_len = int_gemmini.spad.module.acc_mems(0).mask_len
        val acc_data_len = int_gemmini.spad.module.acc_mems(0).mask_elem.getWidth

        val shared_mem = Module(new SharedExtMem(
          int_gemmini.config.sp_banks, int_gemmini.config.acc_banks, int_gemmini.config.acc_sub_banks,
          int_gemmini.config.sp_bank_entries, spad_mask_len, spad_data_len,
          int_gemmini.config.acc_bank_entries / int_gemmini.config.acc_sub_banks, acc_mask_len, acc_data_len
        ))
        shared_mem.io.in(0) <> int_gemmini.module.ext_mem_io.get
        shared_mem.io.in(1) <> fp_gemmini.module.ext_mem_io.get
      }

      fp_gemmini
    }

    up(BuildRoCC) ++ Seq(int_fn, fp_fn)
  }
})
