package gemmini

import chisel3._

object Activation {
  val NONE = 0.U
  val RELU = 1.U
  val LAYERNORM = 2.U
  val IGELU = 3.U
  val SOFTMAX = 4.U

  // Piecewise-linear activation on the mvout. REUSES the IGELU encoding rather than taking
  // a new code, because CONFIG_MVOUT_RS1_ACTIVATION_WIDTH is only 2 bits: a 5th code would
  // require widening that field, which relayouts ConfigMvoutRs1 and breaks every hand-packed
  // gemmini_extended3_config_st in all three gemmini.h copies plus every existing binary.
  //
  // Safe because IGELU is a dead encoding here: it is branched on ONLY inside
  // AccumulatorScale, and there only under the has_normalizations gate, which is false in
  // the built config. (LAYERNORM=2 and SOFTMAX=4 are NOT safe to reuse -- LoopMatmulStC
  // branches on them to drive its ln_config/ln_st state machine.)
  //
  // Gemmini elaborates a require(!(has_normalizations && has_pwl)) to catch the collision
  // if anyone ever builds a normalizations-enabled config.
  val PWL = 3.U

  val bitwidth = 3
}
