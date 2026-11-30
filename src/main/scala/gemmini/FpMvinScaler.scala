package gemmini

import chisel3._
import chisel3.util._
import hardfloat._

// FP32 -> INT8 mvin scaler.
//
// Each of `block_cols` lanes takes 32 raw fp32 bits (read from DRAM at acc bitwidth,
// 4 B/elem) and computes:
//     int32 = round_near_even(fp32 * scale)         // scale is fp32
//     int8  = clamp(int32, -127, +127)
// The result is emitted as SInt(8) inside a VectorScalarMultiplierResp[SInt8], so it can
// share the existing mvin PixelRepeater / spad-write path (see Scratchpad). This mirrors
// the num_scale_units == -1 branch of VectorScalarMultiplier (simple fixed-latency Pipe),
// which is fine here since we instantiate block_cols parallel converters.
//
// Only the INToRecFN (int->float) step of the stock int8 mvin scale_func differs: for
// fp32 input we feed recFNFromFN directly from the raw 32 bits.
class FpMvinScalerReq[Tag <: Data](block_cols: Int, tag_t: Tag) extends Bundle {
  val in      = Vec(block_cols, UInt(32.W))   // block_cols fp32 lanes (= 512b DRAM row)
  val scale   = UInt(32.W)                     // fp32 scale
  val repeats = UInt(16.W)
  val last    = Bool()
  val tag     = tag_t.cloneType
}

class FpMvinScaler[Tag <: Data](block_cols: Int, tag_t: Tag, latency: Int) extends Module {
  val outType = SInt(8.W)
  val io = IO(new Bundle {
    val req  = Flipped(Decoupled(new FpMvinScalerReq(block_cols, tag_t)))
    val resp = Decoupled(new VectorScalarMultiplierResp(block_cols, outType, tag_t))
  })

  private val expW = 8
  private val sigW = 24

  // fp32 * scale -> round to int -> clamp to [-127, 127] -> SInt8
  def quantize(bits32: UInt, scale32: UInt): SInt = {
    val in_rec  = recFNFromFN(expW, sigW, bits32)
    val scl_rec = recFNFromFN(expW, sigW, scale32)

    val mul = Module(new MulAddRecFN(expW, sigW))
    mul.io.op := 0.U
    mul.io.a  := in_rec
    mul.io.b  := scl_rec
    mul.io.c  := 0.U
    mul.io.roundingMode   := consts.round_near_even
    mul.io.detectTininess := consts.tininess_afterRounding

    val toInt = Module(new RecFNToIN(expW, sigW, 32))
    toInt.io.in          := mul.io.out
    toInt.io.roundingMode := consts.round_near_even
    toInt.io.signedOut    := true.B

    val i32 = toInt.io.out.asSInt   // rounded int32 (RecFNToIN saturates its own out on overflow)
    MuxCase(i32(7, 0).asSInt, Seq(
      (i32 > 127.S)     -> 127.S(8.W),
      (i32 < (-127).S)  -> (-127).S(8.W)
    ))
  }

  // input register + repeats handling (mirrors VectorScalarMultiplier's simple branch)
  val in = Reg(Valid(new FpMvinScalerReq(block_cols, tag_t)))
  val in_fire = WireInit(false.B)
  io.req.ready := !in.valid || (in.bits.repeats === 0.U && in_fire)
  when (io.req.fire) {
    in.valid := io.req.valid
    in.bits  := io.req.bits
  } .elsewhen (in_fire) {
    when (in.bits.repeats === 0.U) { in.valid := false.B }
    in.bits.repeats := in.bits.repeats - 1.U
  }
  when (reset.asBool) { in.valid := false.B }

  val pipe = Module(new Pipeline[VectorScalarMultiplierResp[SInt, Tag]](
    new VectorScalarMultiplierResp(block_cols, outType, tag_t), latency)())
  io.resp <> pipe.io.out
  in_fire := pipe.io.in.fire

  pipe.io.in.valid     := in.valid
  pipe.io.in.bits.tag  := in.bits.tag
  pipe.io.in.bits.last := in.bits.repeats === 0.U && in.bits.last
  pipe.io.in.bits.row  := in.bits.repeats
  pipe.io.in.bits.out  := VecInit(in.bits.in.map(x => quantize(x, in.bits.scale)))
}
