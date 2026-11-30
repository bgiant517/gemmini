
package gemmini

import chisel3._
import chisel3.util.log2Ceil

object GemminiISA {
  // merged engine: resident per-channel output scale buffer sizing. SCALE_BUF_SLOTS
  // channel-blocks x DIM channels/block = max output channels for per-channel scale.
  // 32 slots => 512 channels (covers whisper conv1d Cout=384). scale_buf_id is the
  // slot index, carried in the existing MvoutRs2 / LocalAddr registers (widened from
  // 4b by stealing spare spacer/garbage bits -- no new instruction/register).
  val SCALE_BUF_SLOTS = 32
  val SCALE_BUF_ID_W  = log2Ceil(SCALE_BUF_SLOTS)   // 5

  // funct values
  val CONFIG_CMD = 0.U
  val LOAD2_CMD = 1.U
  val LOAD_CMD = 2.U
  val STORE_CMD = 3.U
  val COMPUTE_AND_FLIP_CMD = 4.U
  val COMPUTE_AND_STAY_CMD = 5.U
  val PRELOAD_CMD = 6.U
  val FLUSH_CMD = 7.U

  val LOOP_WS = 8.U
  val LOOP_WS_CONFIG_BOUNDS = 9.U
  val LOOP_WS_CONFIG_ADDRS_AB = 10.U
  val LOOP_WS_CONFIG_ADDRS_DC = 11.U
  val LOOP_WS_CONFIG_STRIDES_AB = 12.U
  val LOOP_WS_CONFIG_STRIDES_DC = 13.U

  val LOAD3_CMD = 14.U

  // TODO add orows and ocols to this as well
  val LOOP_CONV_WS = 15.U // no_bias, wrot180, trans_output_1203, trans_weight_1203, trans_input_3120, dw, max_pixels_per_row | no_pool, downsample, input_dilated, act
  val LOOP_CONV_WS_CONFIG_1 = 16.U // batch_size, in_dim, in_channels, out_channels | out_dim, pool_out_dim, stride, padding
  val LOOP_CONV_WS_CONFIG_2 = 17.U // kernel_dim, pool_size, pool_stride, pool_padding | batches, porows, pocols, pochs
  val LOOP_CONV_WS_CONFIG_3 = 18.U // krows, kcols, kchs, lpad | rpad, upad, dpad, plpad
  val LOOP_CONV_WS_CONFIG_4 = 19.U // prad, pupad, pdpad, orows | ocols, kernel_dilation
  val LOOP_CONV_WS_CONFIG_5 = 20.U // *weights | *output
  val LOOP_CONV_WS_CONFIG_6 = 21.U // *bias, *input

  val CLKGATE_EN = 22.U

  val GEMV_LOOP_WS = 23.U
  val GEMV_LOOP_WS_CONFIG_BOUNDS = 24.U
  val GEMV_LOOP_WS_CONFIG_ADDRS_AB = 25.U
  val GEMV_LOOP_WS_CONFIG_ADDRS_DC = 26.U
  val GEMV_LOOP_WS_CONFIG_STRIDES_AB = 27.U
  val GEMV_LOOP_WS_CONFIG_STRIDES_DC = 28.U

  val COMPLETE_CMD = 29.U
  val CLEAR_CMD = 30.U
  val FENCE_CMD = 31.U

  // merged engine: per-channel output scale. Carries the DRAM base address of the
  // per-column scale vector for LoopMatmul/LoopConv to auto-issue the scale mvin.
  val LOOP_WS_CONFIG_ADDR_SCALE = 32.U
  val LOOP_CONV_WS_CONFIG_ADDR_SCALE = 33.U

  // Piecewise-linear activation parameters. A new FUNCT rather than a new CONFIG cmd_type,
  // because rs1[1:0] already holds all four cmd_types (EX/LOAD/STORE/NORM).
  //   rs1 = { breakpoint fp32 [63:32], _, set_id [7:6], seg [5:2], funct-local [1:0] }
  //   rs2 = { slope fp32 [63:32], intercept fp32 [31:0] }
  // Issued once per segment; segment 0's breakpoint is ignored (it is -inf).
  val CONFIG_PWL = 34.U

  // PWL segment index / set id field widths in CONFIG_PWL rs1. 4 bits of segment index
  // covers up to 16 segments, so raising pwl_segments never touches the ISA or software.
  val PWL_SEG_W = 4
  val PWL_SET_W = 2

  // Rank-queue frontend (DESIGN_rank_queue_2026-08-02.md), superseding the
  // urgent/normal dual queue (DESIGN_dualq_tier_arbiter_2026-07-30.md).
  //
  // SLICE_TIER is now a LEGACY NO-OP: the urgent-set it used to drive is
  // replaced by per-slice rank banks. It is still consumed at the RoCC port
  // (never enqueued) so old tier-aware binaries that issue it keep working.
  val SLICE_TIER_CMD = 35.U
  // IRQ_STATUS: xd=1 fetch-and-clear of the COMPLETE accounting.
  //   rd = { rank_err_sticky[48] | bank_count[47:32] (8 x 2b, bank 0 at
  //          [33:32]) | legacy_count[31:16] | zero[15:0] }
  // legacy_count counts COMPLETEs from the default (unranked) queue and sits
  // in the old "normal" field, so a pre-rank kernel reads {urgent=0,
  // normal=legacy} and keeps working. Counters (and rank_err) reset on read;
  // a same-cycle COMPLETE survives as count = 1. Handled at the RoCC port.
  val IRQ_STATUS_CMD = 36.U
  // RANK_SET: (re)allocate a slice bank for the ISSUING process (or, from
  // S-mode with rs1 != 0, for the victim named by rs1's ppn field -- same
  // hybrid as SLICE_TIER had; the kernel issues this in npu_grant, one
  // command per slice). Every enqueued command is routed to its own satp's
  // bank (miss = default queue), so routing is per-identity and a process
  // preempted mid-issue can never leak commands into another bank.
  //   rs2 = { strict[63] | elig_delta[62:36] | bank_id[35:32] | rank[31:0] }
  //   rank = absolute deadline in ~us units (deadline_ns >> 10), compared
  //          wrap-safe. rank == 0xFFFF_FFFF is the "no deadline" (BE)
  //          sentinel: it sorts after every finite rank (kept as a class
  //          flag in hardware -- a wrap-safe compare cannot express +inf).
  //   elig_delta (PIEO, 2026-08-04) = RELATIVE earliest-service offset in the
  //          same 2^10 units (~1.024us, max ~137s), stamped against the HW
  //          time base on arrival. 0 = immediately eligible (the pre-PIEO
  //          encoding, so old callers run unmodified). Until the stamped
  //          instant the bank is skipped by the boundary selector: excluded
  //          entirely if strict[63] is set (shaping), else demoted below the
  //          default chain (work-conserving / soft CBS). rank decides the
  //          ORDER among candidates; elig decides WHEN a bank is a candidate.
  //   Accepted iff the bank is not open (mid-slice) and not aborting; a
  //   closed bank may be reused even with boundary-neutral tail commands
  //   still queued (the new slice queues behind them). Rejections set the
  //   sticky rank_err bit in IRQ_STATUS.
  // Handled at the RoCC port (never enqueued).
  val RANK_SET_CMD = 37.U
  // RANK_CTL: S-mode-only bank control (U-mode issues set rank_err).
  //   rs2 = { quota[27:16] | bank_id[7:4] | op[1:0] }
  //   op 1 = ABORT bank_id
  //   op 2 = SET_QUOTA (2026-08-04): per-chain quota := quota[27:16]
  //          (bank_id ignored; 0 rejected -- it would deadlock every ranked
  //          chain). Must track the app-side GEMMINI_SLICE_LIMIT + tail
  //          slack; reset value 272 = the slice-256 build contract.
  // ABORT reclaims the bank of a process that died mid-slice (the C3 escape
  // hatch): the descriptor is invalidated, queued commands are drained and
  // DISCARDED (executing a partial slice would leave the fetch stream
  // mid-slice forever), and if the boundary arbiter is currently locked on
  // this bank it is released. Config state a half-fetched slice may have
  // clobbered is covered by the SW slice-resume contract (full re-config).
  // Handled at the RoCC port (never enqueued).
  val RANK_CTL_CMD = 38.U

  // One CONFIG_PWL write: segment `seg` of set `set` gets (lower breakpoint, slope,
  // intercept). Segment 0's breakpoint is ignored -- that segment starts at -inf.
  // This rides a dedicated port on ScratchpadWriteMemIO rather than the mvout request:
  // the coefficients are n_seg*3*32 bits, far too wide to push through the write queues,
  // whereas a config port is written once per layer.
  class PwlCfgBundle extends Bundle {
    val set = UInt(PWL_SET_W.W)
    val seg = UInt(PWL_SEG_W.W)
    val bp  = UInt(32.W)
    val m   = UInt(32.W)
    val c   = UInt(32.W)
  }


  // rs1[2:0] values
  val CONFIG_EX = 0.U
  val CONFIG_LOAD = 1.U
  val CONFIG_STORE = 2.U
  val CONFIG_NORM = 3.U

  //==========================================================================
  // cisc-gemmini opcodes
  //==========================================================================
  // TODO the numbers here overlap with the LOOP_WS commands
  val CISC_CONFIG  = 10.U(7.W) // same as COMPUTE_AND_FLIP
  val ADDR_AB      = 11.U(7.W)
  val ADDR_CD      = 12.U(7.W)
  val SIZE_MN      = 13.U(7.W)
  val SIZE_K       = 14.U(7.W)
  val RPT_BIAS     = 15.U(7.W)
  val RESET        = 16.U(7.W)
  val COMPUTE_CISC = 17.U(7.W)

  val COUNTER_OP   = 126.U(7.W)

  //==========================================================================
  // dataflow configuration
  //==========================================================================
  val GARBAGE_ADDR      = "hffffffff".U(32.W)

  val MVIN_RS2_ADDR_WIDTH = 32
  val MVIN_RS2_COLS_WIDTH = 16
  val MVIN_RS2_ROWS_WIDTH = 16

  class MvinRs2(mvin_rows_bits: Int, mvin_cols_bits: Int, local_addr_t: LocalAddr) extends Bundle {
    val _spacer2 = UInt((MVIN_RS2_ROWS_WIDTH - mvin_rows_bits).W)
    val num_rows = UInt(mvin_rows_bits.W)
    val _spacer1 = UInt((MVIN_RS2_COLS_WIDTH - mvin_cols_bits).W)
    val num_cols = UInt(mvin_cols_bits.W)
    val _spacer0 = UInt((MVIN_RS2_ADDR_WIDTH - local_addr_t.getWidth).W)
    val local_addr = local_addr_t.cloneType
  }

  val MVOUT_RS2_ADDR_WIDTH = 32
  val MVOUT_RS2_COLS_WIDTH = 16
  val MVOUT_RS2_ROWS_WIDTH = 16

  class MvoutRs2(mvout_rows_bits: Int, mvout_cols_bits: Int, local_addr_t: LocalAddr) extends Bundle {
    val _spacer2 = UInt((MVOUT_RS2_ROWS_WIDTH - mvout_rows_bits - SCALE_BUF_ID_W).W)
    val scale_buf_id = UInt(SCALE_BUF_ID_W.W)   // merged: per-channel scale resident slot (channel-block)
    val num_rows = UInt(mvout_rows_bits.W)
    val _spacer1 = UInt((MVOUT_RS2_COLS_WIDTH - mvout_cols_bits).W)
    val num_cols = UInt(mvout_cols_bits.W)
    val _spacer0 = UInt((MVOUT_RS2_ADDR_WIDTH - local_addr_t.getWidth).W)
    val local_addr = local_addr_t.cloneType
  }

  val CONFIG_MVIN_RS1_UNUSED_WIDTH = 2
  val CONFIG_MVIN_RS1_SHRINK_WIDTH = 1
  val CONFIG_MVIN_RS1_STATE_ID_WIDTH = 2
  val CONFIG_MVIN_RS1_IS_FP_WIDTH = 1
  val CONFIG_MVIN_RS1_IS_FP_MVIN_WIDTH = 1
  // merged engine: carve 1 bit for fp16 load flag + 1 bit for fp32->int8 mvin flag
  val CONFIG_MVIN_RS1_SPACER_WIDTH = (8 - 2 - 1 - 2) - 1 - 1
  val CONFIG_MVIN_RS1_PIXEL_REPEAT_WIDTH = 8
  val CONFIG_MVIN_RS1_STRIDE_WIDTH = 16
  val CONFIG_MVIN_RS1_SCALE_WIDTH = 32

  class ConfigMvinRs1(scale_bits: Int, stride_bits: Int, pixel_repeat_bits: Int) extends Bundle {
    val _spacer3 = UInt((CONFIG_MVIN_RS1_SCALE_WIDTH - scale_bits).W)
    val scale = UInt(scale_bits.W)
    val _spacer2 = UInt((CONFIG_MVIN_RS1_STRIDE_WIDTH - stride_bits).W)
    val stride = UInt(stride_bits.W)
    val _spacer1 = UInt((CONFIG_MVIN_RS1_PIXEL_REPEAT_WIDTH - pixel_repeat_bits).W)
    val pixel_repeats = UInt(pixel_repeat_bits.W)
    val _spacer0 = UInt(CONFIG_MVIN_RS1_SPACER_WIDTH.W)
    // merged engine: 1 => this mvin reads fp32 (4-byte) data from DRAM and quantizes
    // it to int8 (round(x*scale) clamped to int8) into the input scratchpad.
    val is_fp_mvin = UInt(CONFIG_MVIN_RS1_IS_FP_MVIN_WIDTH.W)
    // merged engine: 1 => this mvin loads fp16 (2-byte) data, splitting each
    // logical DRAM row into 2 spad rows (lo cols / hi cols). 0 => normal int mvin.
    val is_fp = UInt(CONFIG_MVIN_RS1_IS_FP_WIDTH.W)
    val state_id = UInt(CONFIG_MVIN_RS1_STATE_ID_WIDTH.W)
    val shrink = UInt(CONFIG_MVIN_RS1_SHRINK_WIDTH.W)
    val _unused = UInt(CONFIG_MVIN_RS1_UNUSED_WIDTH.W)
  }

  val CONFIG_MVOUT_RS1_CMD_TYPE_WIDTH = 2
  val CONFIG_MVOUT_RS1_ACTIVATION_WIDTH = 2
  val CONFIG_MVOUT_RS1_MAX_POOLING_STRIDE_WIDTH = 2
  val CONFIG_MVOUT_RS1_MAX_POOLING_WINDOW_SIZE_WIDTH = 2
  val CONFIG_MVOUT_RS1_UPPER_ZERO_PADDING_WIDTH = 2
  val CONFIG_MVOUT_RS1_LEFT_ZERO_PADDING_WIDTH = 2
  val CONFIG_MVOUT_RS1_OUTPUT_AS_FLOAT_WIDTH = 1
  val CONFIG_MVOUT_RS1_SPACER_WIDTH = (24 - 2 * 6) - 1
  val CONFIG_MVOUT_RS1_POOL_OUT_DIM_WIDTH = 8
  val CONFIG_MVOUT_RS1_POOL_OUT_ROWS_WIDTH = 8
  val CONFIG_MVOUT_RS1_POOL_OUT_COLS_WIDTH = 8
  val CONFIG_MVOUT_RS1_OUT_ROWS_WIDTH = 8
  val CONFIG_MVOUT_RS1_OUT_COLS_WIDTH = 8

  class ConfigMvoutRs1 extends Bundle {
    val ocols = UInt(CONFIG_MVOUT_RS1_OUT_COLS_WIDTH.W)
    val orows = UInt(CONFIG_MVOUT_RS1_OUT_ROWS_WIDTH.W)
    val pocols = UInt(CONFIG_MVOUT_RS1_POOL_OUT_COLS_WIDTH.W)
    val porows = UInt(CONFIG_MVOUT_RS1_POOL_OUT_ROWS_WIDTH.W)
    val pool_out_dim = UInt(CONFIG_MVOUT_RS1_POOL_OUT_DIM_WIDTH.W)
    val _spacer = UInt((CONFIG_MVOUT_RS1_SPACER_WIDTH - 3 - PWL_SET_W).W)
    // bits 17:16 -- which resident PWL parameter set this mvout uses. Only 2 bits ride the
    // mvout request; the coefficients themselves live in a register file next to
    // AccumulatorScale, so 4 functions (e.g. SiLU/GELU/leaky/ReLU6) stay resident at once
    // and a layer switch never has to reconfigure them.
    val pwl_set_id = UInt(PWL_SET_W.W)
    // merged: bit15. per-ROW (I axis) output scale -- the I-axis twin of per_channel_scale.
    // Each mvout request is ONE accumulator row, so this selects a single scalar from the
    // resident scale_buf instead of a DIM-wide vector. Mutually exclusive with
    // per_channel_scale (v1): combining them would need a per-lane multiplier.
    val per_row_scale = UInt(1.W)
    val per_channel_scale = UInt(1.W)   // merged: bit14, int path, per-column output scale
    val is_fp = UInt(1.W)   // merged: bit13. data is fp32 (raw) vs int32 (->float) when output_as_float
    val output_as_float = UInt(CONFIG_MVOUT_RS1_OUTPUT_AS_FLOAT_WIDTH.W)
    val lpad = UInt(CONFIG_MVOUT_RS1_LEFT_ZERO_PADDING_WIDTH.W)
    val upad = UInt(CONFIG_MVOUT_RS1_UPPER_ZERO_PADDING_WIDTH.W)
    val pool_size = UInt(CONFIG_MVOUT_RS1_MAX_POOLING_WINDOW_SIZE_WIDTH.W)
    val pool_stride = UInt(CONFIG_MVOUT_RS1_MAX_POOLING_STRIDE_WIDTH.W)
    val activation = UInt(CONFIG_MVOUT_RS1_ACTIVATION_WIDTH.W)
    val cmd_type = UInt(CONFIG_MVOUT_RS1_CMD_TYPE_WIDTH.W)
  }

  val CONFIG_MVOUT_RS2_ACC_SCALE_WIDTH = 32
  val CONFIG_MVOUT_RS2_STRIDE_WIDTH = 32

  class ConfigMvoutRs2(acc_scale_bits: Int, stride_bits: Int) extends Bundle {
    val _spacer1 = UInt((CONFIG_MVOUT_RS2_ACC_SCALE_WIDTH - acc_scale_bits).W)
    val acc_scale = UInt(acc_scale_bits.W)
    val _spacer0 = UInt((CONFIG_MVOUT_RS2_STRIDE_WIDTH - stride_bits).W)
    val stride = UInt(stride_bits.W)
  }

  val CONFIG_NORM_RS1_Q_CONST_WIDTH = 32
  val CONFIG_NORM_RS1_SPACER1_WIDTH = 13
  val CONFIG_NORM_RS1_Q_CONST_TYPE_WIDTH = 1
  val CONFIG_NORM_RS1_SET_STATS_ID_ONLY_WIDTH = 1
  val CONFIG_NORM_RS1_ACT_MSB_WIDTH = 1
  val CONFIG_NORM_RS1_NORM_STATS_ID_WIDTH = 8
  val CONFIG_NORM_RS1_SPACER0_WIDTH = 6
  val CONFIG_NORM_RS1_CMD_TYPE_WIDTH = 2

  class ConfigNormRs1(acc_t_bits: Int = 32) extends Bundle {
    val q_const = UInt(acc_t_bits.W)
    val _spacer1 = UInt(CONFIG_NORM_RS1_SPACER1_WIDTH.W)
    val q_const_type = UInt(CONFIG_NORM_RS1_Q_CONST_TYPE_WIDTH.W)
    val set_stats_id_only = UInt(CONFIG_NORM_RS1_SET_STATS_ID_ONLY_WIDTH.W)
    val act_msb = UInt(CONFIG_NORM_RS1_ACT_MSB_WIDTH.W)
    val norm_stats_id = UInt(CONFIG_NORM_RS1_NORM_STATS_ID_WIDTH.W)
    val _spacer0 = UInt(CONFIG_NORM_RS1_SPACER0_WIDTH.W)
    val cmd_type = UInt(CONFIG_NORM_RS1_CMD_TYPE_WIDTH.W)
  }

  val CONFIG_NORM_RS2_QC_WIDTH = 32
  val CONFIG_NORM_RS2_QB_WIDTH = 32

  class ConfigNormRs2(acc_t_bits: Int) extends Bundle {
    val _spacer1 = UInt((CONFIG_NORM_RS2_QC_WIDTH - acc_t_bits).W)
    val qc = UInt(acc_t_bits.W)
    val _spacer0 = UInt((CONFIG_NORM_RS2_QB_WIDTH - acc_t_bits).W)
    val qb = UInt(acc_t_bits.W)
  }

  val CONFIG_EX_RS1_CMD_TYPE_WIDTH = 2
  val CONFIG_EX_RS1_DATAFLOW_WIDTH = 1
  val CONFIG_EX_RS1_ACTIVATION_WIDTH = 2
  val CONFIG_EX_RS1_SPACER0_WIDTH = (7 - 2 - 1 - 2)
  val CONFIG_EX_RS1_SET_ONLY_STRIDES_WIDTH = 1
  val CONFIG_EX_RS1_A_TRANSPOSE_WIDTH = 1
  val CONFIG_EX_RS1_B_TRANSPOSE_WIDTH = 1
  val CONFIG_EX_RS1_SPACER1_WIDTH = (16 - 10)
  val CONFIG_EX_RS1_A_STRIDE_WIDTH = 16
  val CONFIG_EX_RS1_ACC_SCALE_WIDTH = 32

  class ConfigExRs1(acc_scale_bits: Int) extends Bundle {
    val _spacer2 = UInt((CONFIG_EX_RS1_ACC_SCALE_WIDTH - acc_scale_bits).W)
    val acc_scale = UInt(acc_scale_bits.W)
    val a_stride = UInt(CONFIG_EX_RS1_A_STRIDE_WIDTH.W)
    val _spacer1 = UInt((CONFIG_EX_RS1_SPACER1_WIDTH - 1).W)
    val is_fp = UInt(1.W)   // merged engine: 1 = fp16 op -> fp datapath, 0 = int8/int2
    val b_transpose = UInt(CONFIG_EX_RS1_B_TRANSPOSE_WIDTH.W)
    val a_transpose = UInt(CONFIG_EX_RS1_A_TRANSPOSE_WIDTH.W)
    val set_only_strides = UInt(CONFIG_EX_RS1_SET_ONLY_STRIDES_WIDTH.W)
    val _spacer0 = UInt(CONFIG_EX_RS1_SPACER0_WIDTH.W)
    val activation = UInt(CONFIG_EX_RS1_ACTIVATION_WIDTH.W)
    val dataflow = UInt(CONFIG_EX_RS1_DATAFLOW_WIDTH.W)
    val cmd_type = UInt(CONFIG_EX_RS1_CMD_TYPE_WIDTH.W)
  }

  val CONFIG_EX_RS2_IN_SHIFT_WIDTH = 32
  val CONFIG_EX_RS2_RELU6_SHIFT_WIDTH = 16
  val CONFIG_EX_RS2_C_STRIDE_WIDTH = 16

  class ConfigExRs2 extends Bundle {
    val c_stride = UInt(CONFIG_EX_RS2_C_STRIDE_WIDTH.W)
    val relu6_shift = UInt(CONFIG_EX_RS2_RELU6_SHIFT_WIDTH.W)
    val in_shift = UInt(CONFIG_EX_RS2_IN_SHIFT_WIDTH.W)
  }

  val PRELOAD_RS_ADDR_WIDTH = 32
  val PRELOAD_RS_COLS_WIDTH = 16
  val PRELOAD_RS_ROWS_WIDTH = 16

  class PreloadRs(preload_rows_bits: Int, preload_cols_bits: Int, local_addr_t: LocalAddr) extends Bundle {
    val _spacer2 = UInt((PRELOAD_RS_ROWS_WIDTH - preload_rows_bits).W)
    val num_rows = UInt(preload_rows_bits.W)
    val _spacer1 = UInt((PRELOAD_RS_COLS_WIDTH - preload_cols_bits).W)
    val num_cols = UInt(preload_cols_bits.W)
    val _spacer0 = UInt((PRELOAD_RS_ADDR_WIDTH - local_addr_t.getWidth).W)
    val local_addr = local_addr_t.cloneType
  }

  val COMPUTED_RS_ADDR_WIDTH = 32
  val COMPUTED_RS_COLS_WIDTH = 16
  val COMPUTED_RS_ROWS_WIDTH = 16

  class ComputeRs(compute_rows_bits: Int, compute_cols_bits: Int, local_addr_t: LocalAddr) extends Bundle {
    val _spacer2 = UInt((COMPUTED_RS_ROWS_WIDTH - compute_rows_bits).W)
    val num_rows = UInt(compute_rows_bits.W)
    val _spacer1 = UInt((COMPUTED_RS_COLS_WIDTH - compute_cols_bits).W)
    val num_cols = UInt(compute_cols_bits.W)
    val _spacer0 = UInt((COMPUTED_RS_ADDR_WIDTH - local_addr_t.getWidth).W)
    val local_addr = local_addr_t.cloneType
  }
}
