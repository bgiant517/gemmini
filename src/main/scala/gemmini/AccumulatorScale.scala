
package gemmini

import chisel3._
import chisel3.util._
import Util._
import hardfloat._

class AccumulatorReadRespWithFullData[T <: Data: Arithmetic, U <: Data](fullDataType: Vec[Vec[T]], scale_t: U)
  extends Bundle {
  val resp = new AccumulatorReadResp(fullDataType, scale_t)
  val full_data = fullDataType.cloneType
  // Carried so the scale->PWL->convert chain can be split across pipeline stages instead of
  // being one combinational cloud (which blew timing: post-placement WNS -9.26 vs +0.33 on
  // the previous build, failing cells in acc_scale_unit/scaled_float_rec_fma).
  //
  // Only these two need to ride. Everything else the datapath needs -- scale_vec,
  // per_row_scale, row_scale, per_channel_scale, is_fp -- is consumed by the scale multiply,
  // which happens BEFORE the first cut, so those stay live inputs sampled at fire.
  val pwl_set_id = UInt(GemminiISA.PWL_SET_W.W)
  val output_as_float = Bool()
}

class AccumulatorScaleResp[T <: Data: Arithmetic](fullDataType: Vec[Vec[T]], rDataType: Vec[Vec[T]]) extends Bundle {
  val full_data = fullDataType.cloneType
  val data = rDataType.cloneType
  val acc_bank_id = UInt(2.W)
  val fromDMA = Bool()
}

class AccumulatorScaleIO[T <: Data: Arithmetic, U <: Data](
  fullDataType: Vec[Vec[T]], scale_t: U,
  rDataType: Vec[Vec[T]]
) extends Bundle {
  val in = Flipped(Decoupled(new NormalizedOutput[T,U](fullDataType, scale_t)))
  val output_as_float = Input(Bool())
  val is_fp = Input(Bool())   // merged: data is fp32 (raw) vs int32 (->float) when output_as_float
  // per-channel output scale (int path only): when set, multiply each output
  // column `col` by scale_vec(col) instead of the scalar acc_read_resp.scale.
  val per_channel_scale = Input(Bool())
  val scale_vec = Input(Vec(fullDataType.size * fullDataType.head.size, scale_t))
  // per-row output scale (I axis). Each mvout request is ONE accumulator row, so this is a
  // single scalar per request -- it folds into the scalar scale with one SHARED multiplier
  // and costs nothing per lane. Mutually exclusive with per_channel_scale (v1); combining
  // them would need a second multiplier in every lane.
  val per_row_scale = Input(Bool())
  val row_scale = Input(scale_t)
  // Piecewise-linear activation. The coefficient register file lives INSIDE
  // AccumulatorScale, so only a narrow write port and a 2-bit set selector cross this
  // boundary -- pushing n_seg*3*32 bits through the mvout request would be absurd.
  val pwl_cfg = Flipped(Valid(new GemminiISA.PwlCfgBundle))
  val pwl_set_id = Input(UInt(GemminiISA.PWL_SET_W.W))
  val out = Decoupled(new AccumulatorScaleResp[T](fullDataType, rDataType))
}

class AccScaleDataWithIndex[T <: Data: Arithmetic, U <: Data](t: T, u: U) extends Bundle {
  val scale = u.cloneType
  val act = UInt(Activation.bitwidth.W)
  val igelu_qb = t.cloneType
  val igelu_qc = t.cloneType
  val iexp_qln2 = t.cloneType
  val iexp_qln2_inv = t.cloneType
  val mean = t.cloneType
  val max = t.cloneType
  val inv_stddev = u.cloneType
  val inv_sum_exp = u.cloneType
  val data = t.cloneType
  val full_data = t.cloneType
  val id = UInt(2.W) // TODO hardcoded
  val index = UInt()
}

class AccScalePipe[T <: Data, U <: Data](t: T, rDataType: Vec[Vec[T]], scale_func: (T, U) => T, scale_t: U,
                                         latency: Int, has_nonlinear_activations: Boolean, has_normalizations: Boolean)
                                        (implicit ev: Arithmetic[T]) extends Module {
  val u = scale_t
  val io = IO(new Bundle {
    val in = Input(Valid(new AccScaleDataWithIndex(t, u)(ev)))
    val out = Output(Valid(new AccScaleDataWithIndex(t, u)(ev)))
  })
  import ev._
  val out = WireInit(io.in)

  val e = io.in.bits.data

  val act = io.in.bits.act
  // make sure no normalizations gets passed in if no functional units present
  assert(has_normalizations.B || (!io.in.fire) ||
    (act =/= Activation.LAYERNORM && act =/= Activation.SOFTMAX && act =/= Activation.IGELU))

  val e_act = MuxCase(e, Seq(
    (has_nonlinear_activations.B && act === Activation.RELU) -> e.relu,
    (has_nonlinear_activations.B && has_normalizations.B && act === Activation.LAYERNORM) ->
      (e - io.in.bits.mean),
    (has_nonlinear_activations.B && has_normalizations.B && act === Activation.IGELU) ->
      AccumulatorScale.igelu(e, io.in.bits.igelu_qb, io.in.bits.igelu_qc),
    (has_nonlinear_activations.B && has_normalizations.B && act === Activation.SOFTMAX) ->
      AccumulatorScale.iexp(e - io.in.bits.max, io.in.bits.iexp_qln2, io.in.bits.iexp_qln2_inv, io.in.bits.igelu_qb, io.in.bits.igelu_qc),
  ))

  val e_scaled = scale_func(e_act, MuxCase(io.in.bits.scale, Seq(
    (has_nonlinear_activations.B && has_normalizations.B && act === Activation.LAYERNORM) ->
      io.in.bits.inv_stddev,
    (has_nonlinear_activations.B && has_normalizations.B && act === Activation.SOFTMAX) ->
      io.in.bits.inv_sum_exp.asTypeOf(scale_t)
  )).asTypeOf(scale_t))

  val e_clipped = e_scaled.clippedToWidthOf(rDataType.head.head)

  out.bits.data := e_clipped
  io.out := Pipe(out, latency)
}


class AccumulatorScale[T <: Data, U <: Data](
  fullDataType: Vec[Vec[T]], rDataType: Vec[Vec[T]],
  scale_t: U,
  read_small_data: Boolean, read_full_data: Boolean,
  scale_func: (T, U) => T,
  num_scale_units: Int,
  latency: Int,
  has_nonlinear_activations: Boolean, has_normalizations: Boolean,
  support_fp: Boolean = false,
  has_pwl: Boolean = false, pwl_segments: Int = 8, pwl_sets: Int = 4)
  (implicit ev: Arithmetic[T]) extends Module {

  // PWL reuses the IGELU activation encoding (see Activation.scala). If normalizations were
  // ever enabled the two would collide, so refuse to elaborate that combination.
  require(!(has_pwl && has_normalizations),
    "has_pwl reuses the IGELU activation encoding, which has_normalizations also uses")
  require(!has_pwl || pwl_segments >= 2, "pwl_segments must be at least 2")
  require(!has_pwl || pwl_segments <= (1 << GemminiISA.PWL_SEG_W),
    s"pwl_segments exceeds the ${GemminiISA.PWL_SEG_W}-bit CONFIG_PWL segment field")

  import ev._

  val io = IO(new AccumulatorScaleIO[T,U](
    fullDataType, scale_t, rDataType
  )(ev))
  val t = io.in.bits.acc_read_resp.data(0)(0).cloneType
  val acc_read_data = io.in.bits.acc_read_resp.data
  val out = Wire(Decoupled(new AccumulatorScaleResp[T](
    fullDataType, rDataType)(ev)))

  // if (num_scale_units == -1) {
  //   val data = io.in.bits.acc_read_resp.data
  //   val act = io.in.bits.acc_read_resp.act
  //   val igelu_qb = io.in.bits.acc_read_resp.igelu_qb
  //   val igelu_qc = io.in.bits.acc_read_resp.igelu_qc
  //   val iexp_qln2 = io.in.bits.acc_read_resp.iexp_qln2
  //   val iexp_qln2_inv = io.in.bits.acc_read_resp.iexp_qln2_inv
  //   val scale = io.in.bits.acc_read_resp.scale

  //   // val activated_data = VecInit(data.map(v => VecInit(v.map { e =>
  //   //   val e_act = MuxCase(e, Seq(
  //   //     (has_nonlinear_activations.B && act === Activation.RELU) -> e.relu,
  //   //     (has_nonlinear_activations.B && has_normalizations.B && act === Activation.LAYERNORM) ->
  //   //       (e - io.in.bits.mean),
  //   //     (has_nonlinear_activations.B && has_normalizations.B && act === Activation.IGELU) ->
  //   //       AccumulatorScale.igelu(e, igelu_qb, igelu_qc),
  //   //     (has_nonlinear_activations.B && has_normalizations.B && act === Activation.SOFTMAX) ->
  //   //       AccumulatorScale.iexp(e - io.in.bits.max, iexp_qln2, iexp_qln2_inv, igelu_qb, igelu_qc),
  //   //   ))

  //   //   val e_scaled = scale_func(e_act, MuxCase(scale, Seq(
  //   //     (has_nonlinear_activations.B && has_normalizations.B && act === Activation.LAYERNORM) ->
  //   //       io.in.bits.inv_stddev,
  //   //     (has_nonlinear_activations.B && has_normalizations.B && act === Activation.SOFTMAX) ->
  //   //       io.in.bits.inv_sum_exp.asTypeOf(scale_t)
  //   //   )).asTypeOf(scale_t))

  //   //   // val e_clipped = e_scaled.clippedToWidthOf(rDataType.head.head)

  //   //   // e_clipped
  //   //   e_scaled
  //   // })))


    


  //   val clipped_data = VecInit(activated_data.map(v => VecInit(v.map { e_scaled =>
  //     e_scaled.clippedToWidthOf(rDataType.head.head)
  //   })))

  //   val in = Wire(Decoupled(new AccumulatorReadRespWithFullData(fullDataType, scale_t)(ev)))
  //   in.valid := io.in.valid
  //   io.in.ready := in.ready
  //   in.bits.resp := io.in.bits.acc_read_resp
  //   // in.bits.full_data := acc_read_data
  //   // in.bits.resp.data := activated_data
  //   in.bits.full_data := activated_data
  //   in.bits.resp.data := clipped_data

  //   val pipe_out = Pipeline(in, latency)

  //   out.valid := pipe_out.valid
  //   pipe_out.ready := out.ready
  //   out.bits.full_data := pipe_out.bits.full_data
  //   out.bits.data      := pipe_out.bits.resp.data
  //   out.bits.fromDMA   := pipe_out.bits.resp.fromDMA
  //   out.bits.acc_bank_id := pipe_out.bits.resp.acc_bank_id
  // } 
 if (num_scale_units == -1) {
  val data = io.in.bits.acc_read_resp.data
  val act = io.in.bits.acc_read_resp.act
  val igelu_qb = io.in.bits.acc_read_resp.igelu_qb
  val igelu_qc = io.in.bits.acc_read_resp.igelu_qc
  val iexp_qln2 = io.in.bits.acc_read_resp.iexp_qln2
  val iexp_qln2_inv = io.in.bits.acc_read_resp.iexp_qln2_inv
  val scale = io.in.bits.acc_read_resp.scale

  val selected_scale = MuxCase(scale, Seq(
    (has_nonlinear_activations.B && has_normalizations.B && act === Activation.LAYERNORM) ->
      io.in.bits.inv_stddev,
    (has_nonlinear_activations.B && has_normalizations.B && act === Activation.SOFTMAX) ->
      io.in.bits.inv_sum_exp.asTypeOf(scale_t)
  )).asTypeOf(scale_t)

  val selected_scale_f = selected_scale.asTypeOf(Float(8, 24))

  // per-channel scale (int path only): each output column `col` is multiplied by
  // scale_vec(col) instead of the scalar `scale`. Mutually exclusive with
  // LAYERNORM/SOFTMAX, which overwrite selected_scale. fp raw bypass is unaffected.
  assert(!(io.in.valid && io.per_channel_scale &&
    (act === Activation.LAYERNORM || act === Activation.SOFTMAX)),
    "per_channel_scale must not be combined with LAYERNORM/SOFTMAX")

  // Native fp only supports NONE/RELU: preScaleTransform's LAYERNORM/IGELU/SOFTMAX
  // branches are integer-domain ops (e - mean, igelu, iexp) and would corrupt fp32 bits.
  // RELU is safe because SInt.relu only tests/clears the sign bit (== fp32 sign bit).
  // Native fp output rules out the integer-domain ops. IGELU's encoding is exempt when
  // has_pwl, because there it means Activation.PWL -- which operates on the post-scale fp32
  // value and is exactly the BitNet SiLU case. Without this exemption PWL + output_as_float
  // would trip on its intended use.
  assert(!(io.in.valid && io.is_fp &&
    (act === Activation.LAYERNORM || act === Activation.SOFTMAX ||
     (act === Activation.IGELU && !has_pwl.B))),
    "native fp output supports NONE/RELU (and PWL when has_pwl) only")

  // per-row output scale (I axis). One request = one acc row, so row_scale is a scalar and
  // folds into the scalar scale through a SINGLE shared multiplier -- zero per-lane cost.
  // v1 keeps it exclusive with per_channel_scale so this fold is always legal; supporting
  // both at once would require multiplying scale_vec(col) by row_scale in every lane.
  assert(!(io.in.valid && io.per_row_scale && io.per_channel_scale),
    "per_row_scale and per_channel_scale are mutually exclusive (v1)")
  assert(!(io.in.valid && io.per_row_scale &&
    (act === Activation.LAYERNORM || act === Activation.SOFTMAX)),
    "per_row_scale must not be combined with LAYERNORM/SOFTMAX")

  val scaleExpW = selected_scale_f.expWidth
  val scaleSigW = selected_scale_f.sigWidth
  val scalar_scale_rec = recFNFromFN(scaleExpW, scaleSigW, selected_scale_f.bits)
  val row_scale_rec = recFNFromFN(scaleExpW, scaleSigW, io.row_scale.asTypeOf(Float(8, 24)).bits)
  val row_mul = Module(new MulRecFN(scaleExpW, scaleSigW))
  row_mul.io.roundingMode := consts.round_near_even
  row_mul.io.detectTininess := consts.tininess_afterRounding
  row_mul.io.a := scalar_scale_rec
  row_mul.io.b := row_scale_rec
  // The scalar effective scale, in recFN, with the per-row fold already applied.
  val scalar_eff_scale_rec = Mux(io.per_row_scale, row_mul.io.out, scalar_scale_rec)

  // ---------------- PWL activation ----------------
  // Resident coefficients: pwl_sets functions x pwl_segments segments x (breakpoint, slope,
  // intercept). Keeping several sets resident means SiLU/GELU/leaky/ReLU6 can all be loaded
  // at once and a layer switch is just pwl_set_id -- no reconfiguration race between
  // co-running models.
  val pwl_bp = Reg(Vec(pwl_sets, Vec(pwl_segments, UInt(32.W))))
  val pwl_m  = Reg(Vec(pwl_sets, Vec(pwl_segments, UInt(32.W))))
  val pwl_c  = Reg(Vec(pwl_sets, Vec(pwl_segments, UInt(32.W))))
  if (has_pwl) {
    when (io.pwl_cfg.valid) {
      pwl_bp(io.pwl_cfg.bits.set)(io.pwl_cfg.bits.seg) := io.pwl_cfg.bits.bp
      pwl_m (io.pwl_cfg.bits.set)(io.pwl_cfg.bits.seg) := io.pwl_cfg.bits.m
      pwl_c (io.pwl_cfg.bits.set)(io.pwl_cfg.bits.seg) := io.pwl_cfg.bits.c
    }
  }

  // PWL is selected by the activation code, not a separate enable bit -- act is already
  // plumbed from config_st all the way here, so this costs no new request plumbing.
  // Order-preserving integer key for an IEEE-754 fp32 bit pattern, so segment selection uses
  // plain signed comparators instead of CompareRecFN. For b >= 0 the bits are already
  // monotonic; for b < 0 they run backwards, and XORing 0x7fffffff reverses them while
  // keeping every negative below every positive.
  def fpKey(b: UInt): SInt = (b ^ Mux(b(31), "h7fffffff".U(32.W), 0.U(32.W))).asSInt

  def preScaleTransform(e: T): T = {
    MuxCase(e, Seq(
      (has_nonlinear_activations.B && act === Activation.RELU) -> e.relu,
      (has_nonlinear_activations.B && has_normalizations.B && act === Activation.LAYERNORM) ->
        (e - io.in.bits.mean),
      (has_nonlinear_activations.B && has_normalizations.B && act === Activation.IGELU) ->
        AccumulatorScale.igelu(e, igelu_qb, igelu_qc),
      (has_nonlinear_activations.B && has_normalizations.B && act === Activation.SOFTMAX) ->
        AccumulatorScale.iexp(e - io.in.bits.max, iexp_qln2, iexp_qln2_inv, igelu_qb, igelu_qc),
    ))
  }

  // ---- pipeline stages -------------------------------------------------------------
  // The scale -> PWL -> int-convert chain used to be ONE combinational cloud feeding an
  // 8-deep register pipe. Adding the PWL FMA to it blew timing: post-placement WNS -9.26 ns
  // (TNS -6094) against +0.33 on the previous build, with the failing cells in
  // acc_scale_unit/scaled_float_rec_fma chained into acc_scale_unit/mulrec.
  //
  // Pipeline already takes one combinational function per stage, so the same work is split
  // into three chunks separated by registers. TOTAL LATENCY IS UNCHANGED at `latency`, so
  // every upstream queue depth, counter and spad_read_delay assumption still holds.
  //
  // The intermediate travels as standard fp32 (FN) bits inside full_data -- exactly 32 b per
  // lane, so nothing widens. Only pwl_set_id and output_as_float had to join the pipeline
  // bundle: scale_vec / per_row_scale / row_scale / per_channel_scale / is_fp are all
  // consumed by stage 0, which runs at fire time while those inputs are still valid.
  require(latency >= 2, "acc_scale latency must be >= 2 to split the scale/PWL/convert chain")

  type PipeT = AccumulatorReadRespWithFullData[T, U]

  // NOTE ON STRUCTURE: Pipeline's per-stage `comb` hooks cannot be used here. Those closures
  // are elaborated INSIDE the Pipeline module, so they cannot reference this module's IO
  // (io.is_fp, io.scale_vec, io.in.bits.mean via preScaleTransform, the PWL coefficient
  // regfile). Chisel rejects it with "operand ... is not visible from the current module".
  // So each chunk stays here and three Pipelines act as plain register banks between them.
  def stageScale(b: PipeT): PipeT = {
    val o = WireInit(b)
    for (i <- data.indices; j <- data(i).indices) {
      val e = b.resp.data(i)(j)
      val e_act = preScaleTransform(e)

      // Recode the accumulator value into recFN for the scale multiplier. FP Gemmini:
      // e_act is ALREADY a standard float, so recode with recFNFromFN -- INToRecFN would
      // reinterpret the float's bits as a signed integer and corrupt it.
      val rec_in = if (t.isInstanceOf[Float]) {
        val ef = t.asInstanceOf[Float]
        require(ef.expWidth == scaleExpW && ef.sigWidth == scaleSigW,
          "FP accumulator bypass assumes accType matches the scale float format")
        recFNFromFN(ef.expWidth, ef.sigWidth, e_act.asTypeOf(UInt(e_act.getWidth.W)))
      } else {
        val in_to_rec_fn = Module(new INToRecFN(e_act.getWidth, scaleExpW, scaleSigW))
        in_to_rec_fn.io.signedIn := true.B
        in_to_rec_fn.io.in := e_act.asTypeOf(UInt(e_act.getWidth.W))
        in_to_rec_fn.io.roundingMode := consts.round_near_even
        in_to_rec_fn.io.detectTininess := consts.tininess_afterRounding
        if (support_fp) {
          // On the MERGED engine the same SInt(32) carries fp32 bits when is_fp, so the
          // recode has to be picked at RUNTIME rather than at elaboration.
          require(e_act.getWidth == scaleExpW + scaleSigW,
            "merged fp scale: accType must be 32b and the scale format fp32")
          val fp_rec = recFNFromFN(scaleExpW, scaleSigW, e_act.asTypeOf(UInt(e_act.getWidth.W)))
          Mux(io.is_fp, fp_rec, in_to_rec_fn.io.out)
        } else in_to_rec_fn.io.out
      }

      // A pure multiply: MulRecFN rather than MulAddRecFN with c=0 -- same result, no
      // addend align/add path.
      val mulrec = Module(new MulRecFN(scaleExpW, scaleSigW))
      mulrec.io.roundingMode := consts.round_near_even
      mulrec.io.detectTininess := consts.tininess_afterRounding
      mulrec.io.a := rec_in
      // per-column scale when per_channel_scale, else the scalar path -- which already has
      // the per-ROW fold applied by one shared multiplier. col = i*tileColumns + j because
      // data's OUTER index (meshColumns) is the output column.
      val col_idx = i * data(i).size + j
      mulrec.io.b := Mux(io.per_channel_scale,
        recFNFromFN(scaleExpW, scaleSigW, io.scale_vec(col_idx).asTypeOf(Float(8, 24)).bits),
        scalar_eff_scale_rec)

      o.full_data(i)(j) := fNFromRecFN(scaleExpW, scaleSigW, mulrec.io.out).asSInt.asTypeOf(e)
    }
    o
  }

  // stage 1: PWL, on the POST-scale value. SiLU and GELU do not commute with the output
  // scale (RELU does, which is why RELU lives in preScaleTransform).
  def stagePwl(b: PipeT): PipeT = {
    if (!has_pwl) b else {
      val o = WireInit(b)
      val bp = VecInit(Seq.tabulate(pwl_segments)(s => pwl_bp(b.pwl_set_id)(s)))
      val mm = VecInit(Seq.tabulate(pwl_segments)(s => pwl_m (b.pwl_set_id)(s)))
      val cc = VecInit(Seq.tabulate(pwl_segments)(s => pwl_c (b.pwl_set_id)(s)))
      val en = b.resp.act === Activation.PWL
      for (i <- data.indices; j <- data(i).indices) {
        val x_fn  = b.full_data(i)(j).asTypeOf(UInt(32.W))
        val x_key = fpKey(x_fn)
        // segment = how many breakpoints x exceeds; breakpoint 0 is unused (-inf)
        val seg = PopCount((1 until pwl_segments).map(s => x_key > fpKey(bp(s))))
        val fma = Module(new MulAddRecFN(scaleExpW, scaleSigW))
        fma.io.op := 0.U                                  // a*b + c
        fma.io.a := recFNFromFN(scaleExpW, scaleSigW, mm(seg))
        fma.io.b := recFNFromFN(scaleExpW, scaleSigW, x_fn)
        fma.io.c := recFNFromFN(scaleExpW, scaleSigW, cc(seg))
        fma.io.roundingMode := consts.round_near_even
        fma.io.detectTininess := consts.tininess_afterRounding
        val y_fn = fNFromRecFN(scaleExpW, scaleSigW, fma.io.out)
        o.full_data(i)(j) := Mux(en, y_fn.asSInt, x_fn.asSInt).asTypeOf(b.full_data(i)(j))
      }
      o
    }
  }

  // stage 2: float -> int with saturation, the int8 clip, and the fp32/int output select.
  def stageConvert(b: PipeT): PipeT = {
    val o = WireInit(b)
    for (i <- data.indices; j <- data(i).indices) {
      val e = b.resp.data(i)(j)
      val y_fn  = b.full_data(i)(j).asTypeOf(UInt(32.W))
      val y_rec = recFNFromFN(scaleExpW, scaleSigW, y_fn)

      val rec_fn_to_in = Module(new RecFNToIN(scaleExpW, scaleSigW, e.getWidth))
      rec_fn_to_in.io.in := y_rec
      rec_fn_to_in.io.roundingMode := consts.round_near_even
      rec_fn_to_in.io.signedOut := true.B

      val overflow = rec_fn_to_in.io.intExceptionFlags(1)
      val maxsat = ((1 << (e.getWidth - 1)) - 1).S
      val minsat = (-(1 << (e.getWidth - 1))).S
      val sign = rawFloatFromRecFN(scaleExpW, scaleSigW, y_rec).sign
      val sat = Mux(sign, minsat, maxsat)

      val scaled_int = Wire(e.cloneType)
      // Cast both Mux branches to e's type: a no-op for integer e, and for floating-point e
      // it keeps the Mux homogeneous (the int result is unused when output_as_float).
      scaled_int := Mux(overflow, sat.asTypeOf(e), rec_fn_to_in.io.out.asTypeOf(e))

      val scaled_float_bits = Wire(e.cloneType)
      scaled_float_bits := y_fn.asSInt.asTypeOf(e)

      o.full_data(i)(j) := Mux(b.output_as_float, scaled_float_bits, scaled_int)
      o.resp.data(i)(j) := scaled_int.clippedToWidthOf(rDataType.head.head)
    }
    o
  }

  // Three register banks, one per chunk. latency is split 3/3/2 so the total is unchanged
  // and every upstream queue depth / spad_read_delay assumption still holds.
  val L0 = (latency + 1) / 3
  val L1 = (latency + 1) / 3
  val L2 = latency - L0 - L1
  require(L0 >= 1 && L1 >= 1 && L2 >= 1, "latency must be >= 3 to split into three banks")

  val s0 = Wire(Decoupled(new AccumulatorReadRespWithFullData(fullDataType, scale_t)(ev)))
  s0.valid := io.in.valid
  io.in.ready := s0.ready
  // stage 0 combinationally, HERE (needs io.is_fp / io.scale_vec / scalar_eff_scale_rec).
  // pwl_set_id and output_as_float are sampled at fire and then ride the pipeline.
  s0.bits := stageScale({
    val w = Wire(new AccumulatorReadRespWithFullData(fullDataType, scale_t)(ev))
    w.resp := io.in.bits.acc_read_resp
    w.pwl_set_id := io.pwl_set_id
    w.output_as_float := io.output_as_float
    w.full_data := DontCare
    w
  })
  val s0_out = Pipeline(s0, L0)

  val s1 = Wire(Decoupled(new AccumulatorReadRespWithFullData(fullDataType, scale_t)(ev)))
  s1.valid := s0_out.valid
  s0_out.ready := s1.ready
  s1.bits := stagePwl(s0_out.bits)           // needs the PWL coefficient regfile
  val s1_out = Pipeline(s1, L1)

  val in = Wire(Decoupled(new AccumulatorReadRespWithFullData(fullDataType, scale_t)(ev)))
  in.valid := s1_out.valid
  s1_out.ready := in.ready
  in.bits := stageConvert(s1_out.bits)
  val pipe_out = Pipeline(in, L2)

  out.valid := pipe_out.valid
  pipe_out.ready := out.ready
  out.bits.full_data := pipe_out.bits.full_data
  out.bits.data := pipe_out.bits.resp.data
  out.bits.fromDMA := pipe_out.bits.resp.fromDMA
  out.bits.acc_bank_id := pipe_out.bits.resp.acc_bank_id
} else {
    val width = acc_read_data.size * acc_read_data(0).size
    val nEntries = 3
    /*val regs = Reg(Vec(nEntries, Valid(new AccumulatorReadResp[T,U](
      fullDataType, scale_t)(ev))))*/
    val regs = Reg(Vec(nEntries, Valid(new NormalizedOutput[T,U](
      fullDataType, scale_t)(ev))))
    val out_regs = Reg(Vec(nEntries, new AccumulatorScaleResp[T](
      fullDataType, rDataType)(ev)))

    val fired_masks = Reg(Vec(nEntries, Vec(width, Bool())))
    val completed_masks = Reg(Vec(nEntries, Vec(width, Bool())))
    val head_oh = RegInit(1.U(nEntries.W))
    val tail_oh = RegInit(1.U(nEntries.W))
    out.valid := Mux1H(head_oh.asBools, (regs zip completed_masks).map({case (r, c) => r.valid && c.reduce(_&&_)}))
    out.bits  := Mux1H(head_oh.asBools, out_regs)
    when (out.fire) {
      for (i <- 0 until nEntries) {
        when (head_oh(i)) {
          regs(i).valid := false.B
        }
      }
      head_oh := (head_oh << 1).asUInt | head_oh(nEntries-1)
    }

    io.in.ready := !Mux1H(tail_oh.asBools, regs.map(_.valid)) || (tail_oh === head_oh && out.fire)
    when (io.in.fire) {
      for (i <- 0 until nEntries) {
        when (tail_oh(i)) {
          regs(i).valid := true.B
          regs(i).bits  := io.in.bits
          out_regs(i).fromDMA := io.in.bits.acc_read_resp.fromDMA
          out_regs(i).acc_bank_id := io.in.bits.acc_read_resp.acc_bank_id
          fired_masks(i).foreach(_ := false.B)
          completed_masks(i).foreach(_ := false.B)
        }
      }
      tail_oh := (tail_oh << 1).asUInt | tail_oh(nEntries-1)
    }

    val num_units_with_norm = 4 // TODO: move to configs

    val inputs_norm = Seq.fill(width*nEntries) { Wire(Decoupled(new AccScaleDataWithIndex(t, scale_t)(ev))) }
    val inputs_non_norm = Seq.fill(width*nEntries) { Wire(Decoupled(new AccScaleDataWithIndex(t, scale_t)(ev))) }

    val norm_mask = regs.map(r => r.valid && (
      (r.bits.acc_read_resp.act === Activation.SOFTMAX) ||
      (r.bits.acc_read_resp.act === Activation.LAYERNORM) ||
      (r.bits.acc_read_resp.act === Activation.IGELU)
    ))

    // input: norm_mask
    // output: {b2, b1, b0} <-> b_i = whether entry i should use functional units with norm (1 = should)
    val static_assignment_policy = Wire(Vec(1 << nEntries, UInt(nEntries.W)))
    println("static policy for " + num_units_with_norm + " norm units:")
    for (i <- 0 until (1 << nEntries)) {
      val binaryString = String.format("%" + nEntries + "s", i.toBinaryString)
        .replace(' ', '0').toCharArray.toList
      val num_norm : Int = binaryString.count(_ == '1')
      val ratio_of_norm_entries = num_norm.toFloat / nEntries.toFloat
      val ratio_of_norm_units = num_units_with_norm.toFloat / num_scale_units.toFloat
      if (ratio_of_norm_entries >= ratio_of_norm_units) {
        // use norm units for all norm entries
        static_assignment_policy(i.U) := i.U
        println("input pattern " + binaryString.mkString("") + ": " + binaryString.mkString(""))
      } else {
        def flip_n_zeros (s: List[Char], n: Int): List[Char] = {
          if (s.nonEmpty) {
            if ((s.head == '0') && (n > 0))
              '1' :: flip_n_zeros(s.tail, n - 1)
            else
              s.head :: flip_n_zeros(s.tail, n)
          } else {
            assert(n == 0, "cannot flip " + n + " zeros in an empty string")
            List.empty
          }
        }
        val flippedString = flip_n_zeros(
          binaryString, Math.round(ratio_of_norm_units * nEntries) - num_norm)
        val flipped = Integer.parseInt(flippedString.mkString(""), 2)
        static_assignment_policy(i.U) := flipped.U
        println("input pattern " + binaryString.mkString("") + ": " + flipped.toBinaryString)
      }
    }

    //    val inputs = Seq.fill(width*nEntries) { Wire(Decoupled(new AccScaleDataWithIndex(t, scale_t)(ev))) }
    val current_policy = Wire(UInt(nEntries.W))
    val norm_mask_int = Wire(UInt(nEntries.W))
    norm_mask_int := VecInit(norm_mask).asUInt
    dontTouch(norm_mask_int)
    current_policy := static_assignment_policy(norm_mask_int)


    for (i <- 0 until nEntries) {
      for (w <- 0 until width) {
        val input = inputs_norm(i*width+w)

        val acc_read_resp = regs(i).bits.acc_read_resp

        input.valid       := regs(i).valid && !fired_masks(i)(w) && /*norm_mask(i)*/ current_policy(i)
        input.bits.data   := acc_read_resp.data(w / acc_read_data(0).size)(w % acc_read_data(0).size)
        input.bits.full_data := acc_read_resp.data(w / acc_read_data(0).size)(w % acc_read_data(0).size)
        input.bits.scale  := acc_read_resp.scale
        input.bits.act    := acc_read_resp.act
        input.bits.igelu_qb := acc_read_resp.igelu_qb
        input.bits.igelu_qc := acc_read_resp.igelu_qc
        input.bits.iexp_qln2 := acc_read_resp.iexp_qln2
        input.bits.iexp_qln2_inv := acc_read_resp.iexp_qln2_inv
        input.bits.mean := regs(i).bits.mean
        input.bits.max := regs(i).bits.max
        input.bits.inv_stddev := regs(i).bits.inv_stddev
        input.bits.inv_sum_exp := regs(i).bits.inv_sum_exp
        input.bits.id := i.U
        input.bits.index := w.U
        when (input.fire) {
          fired_masks(i)(w) := true.B
        }
      }
    }

    for (i <- 0 until nEntries) {
      for (w <- 0 until width) {
        val input = inputs_non_norm(i*width+w)

        val acc_read_resp = regs(i).bits.acc_read_resp

        input.valid       := regs(i).valid && !fired_masks(i)(w) && (!current_policy(i))
        input.bits.data   := acc_read_resp.data(w / acc_read_data(0).size)(w % acc_read_data(0).size)
        input.bits.full_data := acc_read_resp.data(w / acc_read_data(0).size)(w % acc_read_data(0).size)
        input.bits.scale  := acc_read_resp.scale
        input.bits.act    := acc_read_resp.act
        input.bits.igelu_qb := DontCare
        input.bits.igelu_qc := DontCare
        input.bits.iexp_qln2 := DontCare
        input.bits.iexp_qln2_inv := DontCare
        input.bits.mean := DontCare
        input.bits.max := DontCare
        input.bits.inv_stddev := DontCare
        input.bits.inv_sum_exp := DontCare
        input.bits.id := i.U
        input.bits.index := w.U
        if (num_scale_units == num_units_with_norm) {
          input.ready := false.B
        }
        when (input.fire) {
          fired_masks(i)(w) := true.B
        }
      }
    }

    for (i <- 0 until num_scale_units) {
      val norm_supported = (i < num_units_with_norm) && has_normalizations

      val arbIn =
        if (norm_supported)
          // for norm units, prioritize norm operations
          inputs_norm.zipWithIndex.filter({ case (_, w) => w % num_units_with_norm == i }).map(_._1)
        else
          inputs_non_norm.zipWithIndex.filter({ case (_, w) => w % (num_scale_units - num_units_with_norm) == (i - num_units_with_norm) }).map(_._1)

      val arb = Module(new RRArbiter(new AccScaleDataWithIndex(t, scale_t)(ev), arbIn.length))
      arb.io.in <> arbIn
      arb.io.out.ready := true.B
      val arbOut = Reg(Valid(new AccScaleDataWithIndex(t, scale_t)(ev)))
      arbOut.valid := arb.io.out.valid
      arbOut.bits  := arb.io.out.bits
      when (reset.asBool) {
        arbOut.valid := false.B
      }
      val pipe = Module(new AccScalePipe(t, rDataType, scale_func, scale_t, latency,
            has_nonlinear_activations, norm_supported))

      pipe.io.in := arbOut
      val pipe_out = pipe.io.out

      for (j <- 0 until nEntries) {
        for (w <- 0 until width) {
          val id0 = w % acc_read_data(0).size
          val id1 = w / acc_read_data(0).size
            if ((j*width+w) % num_units_with_norm == i) {
              when (pipe_out.fire && pipe_out.bits.id === j.U && pipe_out.bits.index === w.U) {
                out_regs(j).data     (id1)(id0) := pipe_out.bits.data
                out_regs(j).full_data(id1)(id0) := pipe_out.bits.full_data
                completed_masks(j)(w) := true.B
              }
            }
            if (num_scale_units > num_units_with_norm) {
              if ((j*width+w) % (num_scale_units - num_units_with_norm) == (i - num_units_with_norm)) {
                val id0 = w % acc_read_data(0).size
                val id1 = w / acc_read_data(0).size
                when (pipe_out.fire && pipe_out.bits.id === j.U && pipe_out.bits.index === w.U) {
                  out_regs(j).data     (id1)(id0) := pipe_out.bits.data
                  out_regs(j).full_data(id1)(id0) := pipe_out.bits.full_data
                  completed_masks(j)(w) := true.B
                }
              }
            }
        }
      }
    }
    when (reset.asBool) {
      regs.foreach(_.valid := false.B)
    }
  }

  io.out <> out

  if (read_small_data)
    io.out.bits.data := out.bits.data
  else
    io.out.bits.data := DontCare

  if (read_full_data)
    io.out.bits.full_data := out.bits.full_data
  else
    io.out.bits.full_data := DontCare
}

object AccumulatorScale {
  def igelu[T <: Data](q: T, qb: T, qc: T)(implicit ev: Arithmetic[T]): T = {
    import ev._

    val zero = q.zero
    val one = q.identity
    def neg(x: T) = zero-x

    val q_sign = Mux(q.zero > q, neg(one), one)
    val q_abs = Mux(q.zero > q, neg(q), q)
    val q_clipped = Mux(q_abs > neg(qb), neg(qb), q_abs)
    val q_poly = qc.mac(q_clipped + qb, q_clipped + qb).withWidthOf(q)
    val q_erf = (q_sign * q_poly).withWidthOf(q)
    (q * (q_erf + qc)).withWidthOf(q)
  }

  def iexp[T <: Data](q: T, qln2: T, qln2_inv: T, qb: T, qc: T)(implicit ev: Arithmetic[T]): T = {
    import ev._

    val zero = q.zero
    def neg(x: T) = zero-x

    // qln2_inv needs scale to be 1 / (2 ** 16) / S
    // qln2_inv / S / (2 ** 16) = 1 / ln2
    // q * qln2_inv = x / S / ln2 * S * (2 ** 16) = x / ln2 * (2 ** 16)
    val neg_q_iexp = neg(q)
    val z_iexp = (neg_q_iexp * qln2_inv).asUInt.do_>>(16).asTypeOf(q) // q is non-positive
    val z_iexp_saturated = Wire(z_iexp.cloneType)
    z_iexp_saturated := Mux((5 until 16).map(z_iexp.asUInt(_)).reduce(_ | _), 32.S.asTypeOf(z_iexp), z_iexp)
    val qp_iexp = q.mac(z_iexp, qln2).withWidthOf(q)
    val q_poly_iexp = qc.mac(qp_iexp + qb, qp_iexp + qb).withWidthOf(q)
    // we dont want a rounding shift
    //  TODO: z overflow
    (q_poly_iexp.asUInt.do_>>(z_iexp_saturated.asUInt)).asTypeOf(q)
  }}

