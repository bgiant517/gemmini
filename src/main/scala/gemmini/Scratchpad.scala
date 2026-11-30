
package gemmini

import chisel3._
import chisel3.util._
import org.chipsalliance.cde.config.Parameters
import freechips.rocketchip.diplomacy.{LazyModule, LazyModuleImp}
import freechips.rocketchip.rocket._
import freechips.rocketchip.tile._
import freechips.rocketchip.tilelink._

import Util._

class ScratchpadMemReadRequest[U <: Data](local_addr_t: LocalAddr, scale_t_bits: Int)(implicit p: Parameters) extends CoreBundle {
  val vaddr = UInt(coreMaxAddrBits.W)
  val laddr = local_addr_t.cloneType

  val cols = UInt(16.W) // TODO don't use a magic number for the width here
  val repeats = UInt(16.W) // TODO don't use a magic number for the width here
  val scale = UInt(scale_t_bits.W)
  val has_acc_bitwidth = Bool()
  val all_zeros = Bool()
  val block_stride = UInt(16.W) // TODO magic numbers
  val pixel_repeats = UInt(8.W) // TODO magic numbers
  val cmd_id = UInt(8.W) // TODO don't use a magic number here
  val status = new MStatus
  val satp = new PTBR

}

class ScratchpadMemWriteRequest(local_addr_t: LocalAddr, acc_t_bits: Int, scale_t_bits: Int, acc_scale_cols: Int)
                              (implicit p: Parameters) extends CoreBundle {
  val vaddr = UInt(coreMaxAddrBits.W)
  val laddr = local_addr_t.cloneType

  val acc_act = UInt(Activation.bitwidth.W) // TODO don't use a magic number for the width here
  val acc_scale = UInt(scale_t_bits.W)
  // per-channel output scale (int path): scale_vec(col) multiplies output column col.
  val per_channel_scale = Bool()
  val scale_buf_id = UInt(GemminiISA.SCALE_BUF_ID_W.W)   // which resident scale_buf slot to snapshot from
  val scale_vec = Vec(acc_scale_cols, UInt(scale_t_bits.W))
  // per-row output scale (I axis). One mvout request == one accumulator row, so this is a
  // single scalar, not a vector. It REUSES scale_buf_id: for per-row that field names the
  // ROW-block (i) rather than the channel-block (j), and row_scale_sub picks the row inside
  // it. Reusing the field keeps the ReservationStation's scale_buf RAW/WAR tracking (which
  // keys on scale_buf_id) correct for free, and needs no new MvoutRs2 bits -- 5 bits of
  // scale_buf_id == 32 blocks == 512 rows, exactly the scale_buf capacity.
  val per_row_scale = Bool()
  val row_scale_sub = UInt(log2Ceil(acc_scale_cols).W)
  val row_scale = UInt(scale_t_bits.W)
  // Which resident PWL coefficient set this mvout uses. Only the id rides the request;
  // the coefficients live in a register file inside AccumulatorScale.
  val pwl_set_id = UInt(GemminiISA.PWL_SET_W.W)
  val acc_igelu_qb = UInt(acc_t_bits.W)
  val acc_igelu_qc = UInt(acc_t_bits.W)
  val acc_iexp_qln2 = UInt(acc_t_bits.W)
  val acc_iexp_qln2_inv = UInt(acc_t_bits.W)
  val acc_norm_stats_id = UInt(8.W) // TODO magic number

  val len = UInt(16.W) // TODO don't use a magic number for the width here
  val block = UInt(8.W) // TODO don't use a magic number for the width here

  val cmd_id = UInt(8.W) // TODO don't use a magic number here
  val status = new MStatus
  val satp = new PTBR

  // Pooling variables
  val pool_en = Bool()
  val store_en = Bool()
  val output_as_float = Bool()
  val is_fp = Bool()   // merged: acc is fp32 (raw) vs int32 (->float) when output_as_float
}

class ScratchpadMemWriteResponse extends Bundle {
  val cmd_id = UInt(8.W) // TODO don't use a magic number here
}

class ScratchpadMemReadResponse extends Bundle {
  val bytesRead = UInt(16.W) // TODO magic number here
  val cmd_id = UInt(8.W) // TODO don't use a magic number here
}

class ScratchpadReadMemIO[U <: Data](local_addr_t: LocalAddr, scale_t_bits: Int)(implicit p: Parameters) extends CoreBundle {
  val req = Decoupled(new ScratchpadMemReadRequest(local_addr_t, scale_t_bits))
  val resp = Flipped(Valid(new ScratchpadMemReadResponse))
}

class ScratchpadWriteMemIO(local_addr_t: LocalAddr, acc_t_bits: Int, scale_t_bits: Int, acc_scale_cols: Int)
                         (implicit p: Parameters) extends CoreBundle {
  val req = Decoupled(new ScratchpadMemWriteRequest(local_addr_t, acc_t_bits, scale_t_bits, acc_scale_cols))
  val resp = Flipped(Valid(new ScratchpadMemWriteResponse))
  // PWL coefficient writes (CONFIG_PWL). A dedicated config port rather than a request
  // field: the coefficients are far too wide for the write queues, and they are written
  // once per layer instead of once per mvout.
  val pwl_cfg = Valid(new GemminiISA.PwlCfgBundle)
}

class ScratchpadReadReq(val n: Int) extends Bundle {
  val addr = UInt(log2Ceil(n).W)
  val fromDMA = Bool()
}

class ScratchpadReadResp(val w: Int) extends Bundle {
  val data = UInt(w.W)
  val fromDMA = Bool()
}

class ScratchpadReadIO(val n: Int, val w: Int) extends Bundle {
  val req = Decoupled(new ScratchpadReadReq(n))
  val resp = Flipped(Decoupled(new ScratchpadReadResp(w)))
}

class ScratchpadWriteIO(val n: Int, val w: Int, val mask_len: Int) extends Bundle {
  val en = Output(Bool())
  val addr = Output(UInt(log2Ceil(n).W))
  val mask = Output(Vec(mask_len, Bool()))
  val data = Output(UInt(w.W))
}

class ScratchpadBank(n: Int, w: Int, aligned_to: Int, single_ported: Boolean, use_shared_ext_mem: Boolean, is_dummy: Boolean) extends Module {
  // This is essentially a pipelined SRAM with the ability to stall pipeline stages

  require(w % aligned_to == 0 || w < aligned_to)
  val mask_len = (w / (aligned_to * 8)) max 1 // How many mask bits are there?
  val mask_elem = UInt((w min (aligned_to * 8)).W) // What datatype does each mask bit correspond to?

  val io = IO(new Bundle {
    val read = Flipped(new ScratchpadReadIO(n, w))
    val write = Flipped(new ScratchpadWriteIO(n, w, mask_len))
    val ext_mem = if (use_shared_ext_mem) Some(new ExtMemIO) else None
  })

  val (read, write) = if (is_dummy) {
    def read(addr: UInt, ren: Bool): Data = 0.U
    def write(addr: UInt, wdata: Vec[UInt], wmask: Vec[Bool]): Unit = { }
    (read _, write _)
  } else if (use_shared_ext_mem) {
    def read(addr: UInt, ren: Bool): Data = {
      io.ext_mem.get.read_en := ren
      io.ext_mem.get.read_addr := addr
      io.ext_mem.get.read_data
    }
    io.ext_mem.get.write_en := false.B
    io.ext_mem.get.write_addr := DontCare
    io.ext_mem.get.write_data := DontCare
    io.ext_mem.get.write_mask := DontCare
    def write(addr: UInt, wdata: Vec[UInt], wmask: Vec[Bool]) = {
      io.ext_mem.get.write_en := true.B
      io.ext_mem.get.write_addr := addr
      io.ext_mem.get.write_data := wdata.asUInt
      io.ext_mem.get.write_mask := wmask.asUInt
    }
    (read _, write _)
  } else {
    val mem = SyncReadMem(n, Vec(mask_len, mask_elem))
    def read(addr: UInt, ren: Bool): Data = mem.read(addr, ren)
    def write(addr: UInt, wdata: Vec[UInt], wmask: Vec[Bool]) = mem.write(addr, wdata, wmask)
    (read _, write _)
  }

  // When the scratchpad is single-ported, the writes take precedence
  val singleport_busy_with_write = single_ported.B && io.write.en

  when (io.write.en) {
    if (aligned_to >= w)
      write(io.write.addr, io.write.data.asTypeOf(Vec(mask_len, mask_elem)), VecInit((~(0.U(mask_len.W))).asBools))
    else
      write(io.write.addr, io.write.data.asTypeOf(Vec(mask_len, mask_elem)), io.write.mask)
  }

  val raddr = io.read.req.bits.addr
  val ren = io.read.req.fire
  val rdata = if (single_ported) {
    assert(!(ren && io.write.en))
    read(raddr, ren && !io.write.en).asUInt
  } else {
    read(raddr, ren).asUInt
  }

  val fromDMA = io.read.req.bits.fromDMA

  // Make a queue which buffers the result of an SRAM read if it can't immediately be consumed
  val q = Module(new Queue(new ScratchpadReadResp(w), 1, true, true))
  q.io.enq.valid := RegNext(ren)
  q.io.enq.bits.data := rdata
  q.io.enq.bits.fromDMA := RegNext(fromDMA)

  val q_will_be_empty = (q.io.count +& q.io.enq.fire) - q.io.deq.fire === 0.U
  io.read.req.ready := q_will_be_empty && !singleport_busy_with_write

  io.read.resp <> q.io.deq
}


class Scratchpad[T <: Data, U <: Data, V <: Data](config: GemminiArrayConfig[T, U, V])
    (implicit p: Parameters, ev: Arithmetic[T]) extends LazyModule {

  import config._
  import ev._

  val maxBytes = dma_maxbytes
  val dataBits = dma_buswidth

  val block_rows = meshRows * tileRows
  val block_cols = meshColumns * tileColumns
  val spad_w = inputType.getWidth *  block_cols
  val acc_w = accType.getWidth * block_cols

  val id_node = TLIdentityNode()
  val xbar_node = TLXbar()

  val reader = LazyModule(new StreamReader(config, max_in_flight_mem_reqs, dataBits, maxBytes, spad_w, acc_w, aligned_to,
    sp_banks * sp_bank_entries, acc_banks *  acc_bank_entries , block_rows, use_tlb_register_filter,
    use_firesim_simulation_counters))
  val writer = LazyModule(new StreamWriter(max_in_flight_mem_reqs, dataBits, maxBytes,
    if (acc_read_full_width) acc_w else spad_w, aligned_to, inputType, block_cols, use_tlb_register_filter,
    use_firesim_simulation_counters))

  // TODO make a cross-bar vs two separate ports a config option
  // id_node :=* reader.node
  // id_node :=* writer.node

  xbar_node := TLBuffer() := reader.node // TODO
  xbar_node := TLBuffer() := writer.node
  id_node := TLWidthWidget(config.dma_buswidth/8) := TLBuffer() := xbar_node

  lazy val module = new Impl
  class Impl extends LazyModuleImp(this) with HasCoreParameters {
    val io = IO(new Bundle {
      // DMA ports
      val dma = new Bundle {
        val read = Flipped(new ScratchpadReadMemIO(local_addr_t, mvin_scale_t_bits))
        val write = Flipped(new ScratchpadWriteMemIO(local_addr_t, accType.getWidth, acc_scale_t_bits, meshColumns*tileColumns))
      }

      // SRAM ports
      val srams = new Bundle {
        val read = Flipped(Vec(sp_banks, new ScratchpadReadIO(sp_bank_entries, spad_w)))
        val write = Flipped(Vec(sp_banks, new ScratchpadWriteIO(sp_bank_entries, spad_w, (spad_w / (aligned_to * 8)) max 1)))
      }

      // Accumulator ports
      val acc = new Bundle {
        val read_req = Flipped(Vec(acc_banks, Decoupled(new AccumulatorReadReq(
           acc_bank_entries, accType, acc_scale_t.asInstanceOf[V]
        ))))
        val read_resp = Vec(acc_banks, Decoupled(new AccumulatorScaleResp(
          Vec(meshColumns, Vec(tileColumns, inputType)),
          Vec(meshColumns, Vec(tileColumns, accType))
        )))
        val write = Flipped(Vec(acc_banks, Decoupled(new AccumulatorWriteReq(
           acc_bank_entries, Vec(meshColumns, Vec(tileColumns, accType))
        ))))
      }

      val ext_mem = if (use_shared_ext_mem) {
        Some(new ExtSpadMemIO(sp_banks, acc_banks, acc_sub_banks))
      } else {
        None
      }

      // TLB ports
      val tlb = Vec(2, new FrontendTLBIO)

      // Misc. ports
      val busy = Output(Bool())
      // True while any in-flight store-side work exists, all the way down to
      // outstanding TileLink D-channel acks on the writer.  Use this to gate
      // COMPLETE_CMD / FENCE_CMD retirement so the IRQ/barrier reflects
      // actual memory completion, not just cmd_tracker DMA dispatch.
      val write_busy = Output(Bool())
      val flush = Input(Bool())
      val counter = new CounterEventIO()
    })

    val write_dispatch_q = Queue(io.dma.write.req)
    // per-channel scale buffers: DMA-loaded per-column scales, RESIDENT — one slot per
    // channel-block (buf_id = output-channel / DIM). GemminiISA.SCALE_BUF_SLOTS slots
    // => up to SCALE_BUF_SLOTS*DIM output channels (32*16 = 512). All the channel-blocks'
    // scales are loaded up front, so the mvout just indexes its block.
    val scale_buf = Reg(Vec(GemminiISA.SCALE_BUF_SLOTS, Vec(meshColumns*tileColumns, UInt(acc_scale_t_bits.W))))
    // Write norm/scale queues are necessary to maintain in-order requests to accumulator norm/scale units
    // Writes from main SPAD just flow directly between scale_q and issue_q, while writes
    // From acc are ordered
    val write_norm_q = Module(new Queue(new ScratchpadMemWriteRequest(local_addr_t, accType.getWidth, acc_scale_t_bits, meshColumns*tileColumns), spad_read_delay+2))
    val write_scale_q = Module(new Queue(new ScratchpadMemWriteRequest(local_addr_t, accType.getWidth, acc_scale_t_bits, meshColumns*tileColumns), spad_read_delay+2))
    val write_issue_q = Module(new Queue(new ScratchpadMemWriteRequest(local_addr_t, accType.getWidth, acc_scale_t_bits, meshColumns*tileColumns), spad_read_delay+1, pipe=true))
    val read_issue_q = Module(new Queue(new ScratchpadMemReadRequest(local_addr_t, mvin_scale_t_bits), spad_read_delay+1, pipe=true)) // TODO can't this just be a normal queue?

    write_dispatch_q.ready := false.B

    write_norm_q.io.enq.valid := false.B
    write_norm_q.io.enq.bits := write_dispatch_q.bits
    // snapshot the per-column scale into the mvout request at dispatch, so in-flight
    // mvouts keep their own copy (matches the P2 request-carrying / consumption path).
    when (write_dispatch_q.bits.per_channel_scale) {
      write_norm_q.io.enq.bits.scale_vec := scale_buf(write_dispatch_q.bits.scale_buf_id)
    }
    // per-row: same resident buffer read as a flat row table. Two-level index
    // (block, sub) rather than a flat 512:1 mux, so it synthesizes as 32:1 + DIM:1.
    when (write_dispatch_q.bits.per_row_scale) {
      write_norm_q.io.enq.bits.row_scale :=
        scale_buf(write_dispatch_q.bits.scale_buf_id)(write_dispatch_q.bits.row_scale_sub)
    }
    write_norm_q.io.deq.ready := false.B

    write_scale_q.io.enq.valid := false.B
    write_scale_q.io.enq.bits  := write_norm_q.io.deq.bits
    write_scale_q.io.deq.ready := false.B

    write_issue_q.io.enq.valid := false.B
    write_issue_q.io.enq.bits := write_scale_q.io.deq.bits

    // Garbage can immediately fire from dispatch_q -> norm_q
    when (write_dispatch_q.bits.laddr.is_garbage()) {
      write_norm_q.io.enq <> write_dispatch_q
    }

    // Non-acc or garbage can immediately fire between norm_q and scale_q
    when (write_norm_q.io.deq.bits.laddr.is_garbage() || !write_norm_q.io.deq.bits.laddr.is_acc_addr) {
      write_scale_q.io.enq <> write_norm_q.io.deq
    }

    // Non-acc or garbage can immediately fire between scale_q and issue_q
    when (write_scale_q.io.deq.bits.laddr.is_garbage() || !write_scale_q.io.deq.bits.laddr.is_acc_addr) {
      write_issue_q.io.enq <> write_scale_q.io.deq
    }

    val writeData = Wire(Valid(UInt((spad_w max acc_w).W)))
    writeData.valid := write_issue_q.io.deq.bits.laddr.is_garbage()
    writeData.bits := DontCare
    val fullAccWriteData = Wire(UInt(acc_w.W))
    fullAccWriteData := DontCare
    val writeData_is_full_width = !write_issue_q.io.deq.bits.laddr.is_garbage() &&
      write_issue_q.io.deq.bits.laddr.is_acc_addr && write_issue_q.io.deq.bits.laddr.read_full_acc_row
    val writeData_is_all_zeros = write_issue_q.io.deq.bits.laddr.is_garbage()

    // merged: fp32 pooling. output_as_float / is_fp mvouts write 32-bit elements, so the
    // writer's pooling max must run on fp32 lanes instead of int8 lanes.
    val write_pool_fp32 = write_issue_q.io.deq.bits.output_as_float || write_issue_q.io.deq.bits.is_fp
    // Garbage (pool-padding) rows write the pooling identity. For int8 the post-relu
    // identity 0 is kept (stock behaviour). For fp32 the pooled values are pre-activation
    // and can be negative, so the pad must be -inf (0xFF800000) or an all-negative window
    // would wrongly return 0. Garbage store rows only ever occur while pooling.
    val garbage_fill = Mux(write_pool_fp32,
      Fill((spad_w max acc_w) / 32, "hFF800000".U(32.W)), 0.U)

    writer.module.io.req.valid := write_issue_q.io.deq.valid && writeData.valid
    write_issue_q.io.deq.ready := writer.module.io.req.ready && writeData.valid
    writer.module.io.req.bits.vaddr := write_issue_q.io.deq.bits.vaddr
    // fp32 pooling: a pool window whose LAST element is a garbage (padding) row still
    // carries store_en — its request's len must be sized for the fp32 elements the
    // accumulated data_single_block holds, but writeData_is_full_width is false for
    // garbage laddrs (they never read the acc). Without this, edge-of-image pooled
    // stores truncate to len*1B (harmless for int8, tail-loss for fp32).
    writer.module.io.req.bits.len := Mux(writeData_is_full_width ||
        (write_issue_q.io.deq.bits.laddr.is_garbage() && write_pool_fp32),
      write_issue_q.io.deq.bits.len * (accType.getWidth / 8).U,
      write_issue_q.io.deq.bits.len * (inputType.getWidth / 8).U)
    writer.module.io.req.bits.data := MuxCase(writeData.bits, Seq(
       writeData_is_all_zeros -> garbage_fill,
       writeData_is_full_width -> fullAccWriteData
    ))
    writer.module.io.req.bits.block := write_issue_q.io.deq.bits.block
    writer.module.io.req.bits.status := write_issue_q.io.deq.bits.status
    writer.module.io.req.bits.satp := write_issue_q.io.deq.bits.satp
    writer.module.io.req.bits.pool_en := write_issue_q.io.deq.bits.pool_en
    writer.module.io.req.bits.store_en := write_issue_q.io.deq.bits.store_en
    writer.module.io.req.bits.pool_fp32 := write_pool_fp32

    io.dma.write.resp.valid := false.B
    io.dma.write.resp.bits.cmd_id := write_dispatch_q.bits.cmd_id
    when (write_dispatch_q.bits.laddr.is_garbage() && write_dispatch_q.fire) {
      io.dma.write.resp.valid := true.B
    }

    read_issue_q.io.enq <> io.dma.read.req

    val zero_writer = Module(new ZeroWriter(config, new ScratchpadMemReadRequest(local_addr_t, mvin_scale_t_bits)))

    when (io.dma.read.req.bits.all_zeros) {
      read_issue_q.io.enq.valid := false.B
      io.dma.read.req.ready := zero_writer.io.req.ready
    }

    zero_writer.io.req.valid := io.dma.read.req.valid && io.dma.read.req.bits.all_zeros
    zero_writer.io.req.bits.laddr := io.dma.read.req.bits.laddr
    zero_writer.io.req.bits.cols := io.dma.read.req.bits.cols
    zero_writer.io.req.bits.block_stride := io.dma.read.req.bits.block_stride
    zero_writer.io.req.bits.tag := io.dma.read.req.bits

    val zero_writer_pixel_repeater = Module(new PixelRepeater(inputType, local_addr_t, block_cols, aligned_to, new ScratchpadMemReadRequest(local_addr_t, mvin_scale_t_bits), passthrough = !has_first_layer_optimizations))
    zero_writer_pixel_repeater.io.req.valid := zero_writer.io.resp.valid
    zero_writer_pixel_repeater.io.req.bits.in := 0.U.asTypeOf(Vec(block_cols, inputType))
    zero_writer_pixel_repeater.io.req.bits.laddr := zero_writer.io.resp.bits.laddr
    zero_writer_pixel_repeater.io.req.bits.len := zero_writer.io.resp.bits.tag.cols
    zero_writer_pixel_repeater.io.req.bits.pixel_repeats := zero_writer.io.resp.bits.tag.pixel_repeats
    zero_writer_pixel_repeater.io.req.bits.last := zero_writer.io.resp.bits.last
    zero_writer_pixel_repeater.io.req.bits.tag := zero_writer.io.resp.bits.tag
    zero_writer_pixel_repeater.io.req.bits.mask := {
      val n = inputType.getWidth / 8
      val mask = zero_writer.io.resp.bits.mask
      val expanded = VecInit(mask.flatMap(e => Seq.fill(n)(e)))
      expanded
    }

    zero_writer.io.resp.ready := zero_writer_pixel_repeater.io.req.ready
    zero_writer_pixel_repeater.io.resp.ready := false.B

    reader.module.io.req.valid := read_issue_q.io.deq.valid
    read_issue_q.io.deq.ready := reader.module.io.req.ready
    reader.module.io.req.bits.vaddr := read_issue_q.io.deq.bits.vaddr
    reader.module.io.req.bits.spaddr := Mux(read_issue_q.io.deq.bits.laddr.is_acc_addr,
      read_issue_q.io.deq.bits.laddr.full_acc_addr(), read_issue_q.io.deq.bits.laddr.full_sp_addr())
    reader.module.io.req.bits.len := read_issue_q.io.deq.bits.cols
    reader.module.io.req.bits.repeats := read_issue_q.io.deq.bits.repeats
    reader.module.io.req.bits.pixel_repeats := read_issue_q.io.deq.bits.pixel_repeats
    reader.module.io.req.bits.scale := read_issue_q.io.deq.bits.scale
    reader.module.io.req.bits.is_acc := read_issue_q.io.deq.bits.laddr.is_acc_addr
    reader.module.io.req.bits.accumulate := read_issue_q.io.deq.bits.laddr.accumulate
    reader.module.io.req.bits.is_fp := read_issue_q.io.deq.bits.laddr.is_fp
    reader.module.io.req.bits.is_scale := read_issue_q.io.deq.bits.laddr.is_scale
    reader.module.io.req.bits.scale_buf_id := read_issue_q.io.deq.bits.laddr.scale_buf_id
    reader.module.io.req.bits.has_acc_bitwidth := read_issue_q.io.deq.bits.has_acc_bitwidth
    reader.module.io.req.bits.block_stride := read_issue_q.io.deq.bits.block_stride
    reader.module.io.req.bits.status := read_issue_q.io.deq.bits.status
    reader.module.io.req.bits.satp := read_issue_q.io.deq.bits.satp
    reader.module.io.req.bits.cmd_id := read_issue_q.io.deq.bits.cmd_id

    val (mvin_scale_in, mvin_scale_out) = VectorScalarMultiplier(
      config.mvin_scale_args,
      config.inputType, config.meshColumns * config.tileColumns, chiselTypeOf(reader.module.io.resp.bits),
      is_acc = false
    )
    val (mvin_scale_acc_in, mvin_scale_acc_out) = if (mvin_scale_shared) (mvin_scale_in, mvin_scale_out) else (
      VectorScalarMultiplier(
        config.mvin_scale_acc_args,
        config.accType, config.meshColumns * config.tileColumns, chiselTypeOf(reader.module.io.resp.bits),
        is_acc = true
      )
    )

    // FP32->INT8 mvin scaler. A wide (4B/elem) read destined for the INPUT spad
    // (is_acc=false && has_acc_bitwidth -- a state unused by the int/acc paths) is
    // quantized here (fp32*scale -> round -> clamp[-127,127] -> int8) instead of going
    // through the plain int8 scaler. Only built when the config supports fp.
    val fp_mvin_scaler = if (config.support_fp)
      Some(Module(new FpMvinScaler(config.meshColumns * config.tileColumns,
        chiselTypeOf(reader.module.io.resp.bits),
        config.mvin_scale_args.map(_.latency).getOrElse(0))))
      else None
    val resp_is_fp_mvin = config.support_fp.B && !reader.module.io.resp.bits.is_acc &&
      reader.module.io.resp.bits.has_acc_bitwidth

    // per-channel scale load: divert the DMA read response to scale_buf (one acc-row
    // wide = DIM*scale bits) instead of the spad/acc mvin path. scale_buf is declared
    // above (near the write path) so the mvout dispatch can snapshot it.
    val resp_is_scale = reader.module.io.resp.bits.is_scale
    val scale_resp_fire = reader.module.io.resp.valid && resp_is_scale
    when (scale_resp_fire) {
      // A 64 B scale slot whose DRAM addr is not 64 B-aligned is split by the reader into
      // multiple transactions (e.g. 2 x 32 B). Each response carries only PART of the slot,
      // shifted to its spad_row_offset within the row (BeatMerger), with `mask` marking
      // exactly the valid bytes. Writing the whole slot from `data` (as before) let a later
      // response's shifted-in zero / stale bytes clobber an earlier response's real scales,
      // yielding scale=0 (out=0) or garbage-bit scales (out=inf/nan). Merge PER BYTE using
      // the response mask (aligned_to = 1 => one mask bit per byte) so each response updates
      // only its own valid bytes -- mirroring how the normal mvin path consumes `mask`.
      val scale_slot   = reader.module.io.resp.bits.scale_buf_id
      val scale_old    = scale_buf(scale_slot).asUInt
      val scale_new    = reader.module.io.resp.bits.data
      val scale_mask   = reader.module.io.resp.bits.mask
      val scale_bytesel = Cat((0 until scale_mask.size).reverse.map(i => Fill(8, scale_mask(i))))
      val scale_merged = (scale_old & (~scale_bytesel).asUInt) | (scale_new & scale_bytesel)
      scale_buf(scale_slot) := scale_merged.asTypeOf(scale_buf(0))
    }

    mvin_scale_in.valid := reader.module.io.resp.valid && !resp_is_scale && !resp_is_fp_mvin && (mvin_scale_shared.B || !reader.module.io.resp.bits.is_acc ||
      (reader.module.io.resp.bits.is_acc && !reader.module.io.resp.bits.has_acc_bitwidth))

    // FP32->INT8 mvin: feed the FULL 512b response (16 fp32 lanes) to the fp scaler.
    fp_mvin_scaler.foreach { s =>
      s.io.req.valid       := reader.module.io.resp.valid && !resp_is_scale && resp_is_fp_mvin
      s.io.req.bits.in      := reader.module.io.resp.bits.data.asTypeOf(Vec(config.meshColumns * config.tileColumns, UInt(32.W)))
      s.io.req.bits.scale   := reader.module.io.resp.bits.scale.asTypeOf(UInt(32.W))
      s.io.req.bits.repeats := reader.module.io.resp.bits.repeats
      s.io.req.bits.last    := reader.module.io.resp.bits.last
      s.io.req.bits.tag     := reader.module.io.resp.bits
    }

    mvin_scale_in.bits.in := reader.module.io.resp.bits.data.asTypeOf(chiselTypeOf(mvin_scale_in.bits.in))
    mvin_scale_in.bits.scale := reader.module.io.resp.bits.scale.asTypeOf(mvin_scale_t)
    mvin_scale_in.bits.repeats := reader.module.io.resp.bits.repeats
    mvin_scale_in.bits.pixel_repeats := reader.module.io.resp.bits.pixel_repeats
    mvin_scale_in.bits.last := reader.module.io.resp.bits.last
    mvin_scale_in.bits.tag := reader.module.io.resp.bits

    // The int8 scaler and the fp32->int8 scaler are mutually exclusive per response, so
    // they share the pixel repeater / spad-write path via a valid-priority mux.
    val fp_out_valid = fp_mvin_scaler.map(_.io.resp.valid).getOrElse(false.B)
    val pr_src = fp_mvin_scaler match {
      case Some(s) => Mux(fp_out_valid, s.io.resp.bits, mvin_scale_out.bits)
      case None    => mvin_scale_out.bits
    }
    val mvin_scale_pixel_repeater = Module(new PixelRepeater(inputType, local_addr_t, block_cols, aligned_to, mvin_scale_out.bits.tag.cloneType, passthrough = !has_first_layer_optimizations))
    mvin_scale_pixel_repeater.io.req.valid := mvin_scale_out.valid || fp_out_valid
    mvin_scale_pixel_repeater.io.req.bits.in := pr_src.out
    // Mask: int8 elements are 1 byte, but an fp32 mvin READ is 4 bytes/elem, so the
    // 64-bit DRAM byte-mask must be collapsed to a per-int8-element mask (element i is
    // valid iff any of its 4 source bytes [4i..4i+3] are valid). Non-fp mvin keeps the
    // byte-== element mapping (take N).
    val pr_mask_n = mvin_scale_pixel_repeater.io.req.bits.mask.size
    val pr_is_fp_mvin = config.support_fp.B && !pr_src.tag.is_acc && pr_src.tag.has_acc_bitwidth
    val fp_elem_mask = VecInit((0 until pr_mask_n).map(i =>
      (0 until 4).map(b => pr_src.tag.mask(4*i + b)).reduce(_ || _)))
    mvin_scale_pixel_repeater.io.req.bits.mask := Mux(pr_is_fp_mvin, fp_elem_mask,
      VecInit(pr_src.tag.mask take pr_mask_n))
    mvin_scale_pixel_repeater.io.req.bits.laddr := pr_src.tag.addr.asTypeOf(local_addr_t) + pr_src.row
    mvin_scale_pixel_repeater.io.req.bits.len := pr_src.tag.len
    mvin_scale_pixel_repeater.io.req.bits.pixel_repeats := pr_src.tag.pixel_repeats
    mvin_scale_pixel_repeater.io.req.bits.last := pr_src.last
    mvin_scale_pixel_repeater.io.req.bits.tag := pr_src.tag

    mvin_scale_out.ready := mvin_scale_pixel_repeater.io.req.ready && !fp_out_valid
    fp_mvin_scaler.foreach(_.io.resp.ready := mvin_scale_pixel_repeater.io.req.ready)
    mvin_scale_pixel_repeater.io.resp.ready := false.B

    if (!mvin_scale_shared) {
      mvin_scale_acc_in.valid := reader.module.io.resp.valid && !resp_is_scale &&
        (reader.module.io.resp.bits.is_acc && reader.module.io.resp.bits.has_acc_bitwidth)
      mvin_scale_acc_in.bits.in := reader.module.io.resp.bits.data.asTypeOf(chiselTypeOf(mvin_scale_acc_in.bits.in))
      mvin_scale_acc_in.bits.scale := reader.module.io.resp.bits.scale.asTypeOf(mvin_scale_acc_t)
      mvin_scale_acc_in.bits.repeats := reader.module.io.resp.bits.repeats
      mvin_scale_acc_in.bits.pixel_repeats := 1.U
      mvin_scale_acc_in.bits.last := reader.module.io.resp.bits.last
      mvin_scale_acc_in.bits.tag := reader.module.io.resp.bits

      mvin_scale_acc_out.ready := false.B
    }

    reader.module.io.resp.ready := Mux(resp_is_scale, true.B,
      Mux(resp_is_fp_mvin, fp_mvin_scaler.map(_.io.req.ready).getOrElse(false.B),
      Mux(reader.module.io.resp.bits.is_acc && reader.module.io.resp.bits.has_acc_bitwidth,
        mvin_scale_acc_in.ready, mvin_scale_in.ready)))

    val mvin_scale_finished = mvin_scale_pixel_repeater.io.resp.fire && mvin_scale_pixel_repeater.io.resp.bits.last
    val mvin_scale_acc_finished = mvin_scale_acc_out.fire && mvin_scale_acc_out.bits.last
    val zero_writer_finished = zero_writer_pixel_repeater.io.resp.fire && zero_writer_pixel_repeater.io.resp.bits.last

    val zero_writer_bytes_read = Mux(zero_writer_pixel_repeater.io.resp.bits.laddr.is_acc_addr,
      zero_writer_pixel_repeater.io.resp.bits.tag.cols * (accType.getWidth / 8).U,
      zero_writer_pixel_repeater.io.resp.bits.tag.cols * (inputType.getWidth / 8).U)

    // NOTE: a scale load does NOT complete in a single response. The 64 B (one acc-row-wide)
    // read is split by the reader into multiple transactions -- measured as 2 x 32 B -- and
    // each one sets `last`, so scale_finished fires once per transaction. Whatever is reported
    // as bytesRead here must therefore be the per-response byte count, never a full-row
    // constant, or the cmd_tracker gets over-credited and its bytes_left underflows.
    val scale_finished = scale_resp_fire && reader.module.io.resp.bits.last

    // For DMA read responses, scale gets first priority, then mvin_scale, then
    // mvin_scale_acc, and then zero_writer. Only ONE completion is reported per cycle
    // (io.dma.read.resp is a Valid, no backpressure). The four producers CAN in fact fire the
    // same cycle (scale is an independent reader path; mvin_scale/acc/zero are the write path)
    // -- when they do, the MuxCase below would report only the highest-priority one and DROP
    // the others' credits. That silent drop is the conv1d per-channel hang (a load ends with
    // nreq>ncred and never completes). The .ready gating on each write-path source above defers
    // its last beat one cycle on such a collision, so no credit is lost.
    io.dma.read.resp.valid := mvin_scale_finished || mvin_scale_acc_finished || zero_writer_finished || scale_finished

    // io.dma.read.resp.bits.cmd_id := MuxCase(zero_writer.io.resp.bits.tag.cmd_id, Seq(
    io.dma.read.resp.bits.cmd_id := MuxCase(zero_writer_pixel_repeater.io.resp.bits.tag.cmd_id, Seq(
      // mvin_scale_finished -> mvin_scale_out.bits.tag.cmd_id,
      scale_finished -> reader.module.io.resp.bits.cmd_id,
      mvin_scale_finished -> mvin_scale_pixel_repeater.io.resp.bits.tag.cmd_id,
      mvin_scale_acc_finished -> mvin_scale_acc_out.bits.tag.cmd_id))

    io.dma.read.resp.bits.bytesRead := MuxCase(zero_writer_bytes_read, Seq(
      // mvin_scale_finished -> mvin_scale_out.bits.tag.bytes_read,
      // Report the bytes this response ACTUALLY carried, exactly like every other path here
      // (they all use their tag's bytes_read). This used to be the constant
      // block_cols*acc_scale_t_bits/8 (= one full acc row, 64 B) on the assumption -- see the
      // stale comment at the scale_finished definition -- that a scale load always completes
      // in a single response. It does not: the reader splits the 64 B scale row into TWO
      // 32 B transactions, each of which sets `last` and so fires scale_finished. Crediting a
      // flat 64 B twice over-credits the entry by 64 B, bytes_left underflows its 11-bit
      // field (0 - 64 wraps to 1984, measured: 1664/1856/1408 == 2048-384/192/640), the entry
      // never reaches bytes_left === 0, cmd_completed never fires and the load hangs forever.
      // Confirmed on FireSim: 42 is_scale allocs of 64 B produced 84 responses of 32 B and 84
      // credits of 64 B.
      scale_finished -> reader.module.io.resp.bits.bytes_read,
      mvin_scale_finished -> mvin_scale_pixel_repeater.io.resp.bits.tag.bytes_read,
      mvin_scale_acc_finished -> mvin_scale_acc_out.bits.tag.bytes_read))

    io.tlb(0) <> writer.module.io.tlb
    io.tlb(1) <> reader.module.io.tlb

    writer.module.io.flush := io.flush
    reader.module.io.flush := io.flush

    io.write_busy := writer.module.io.busy || write_issue_q.io.deq.valid || write_norm_q.io.deq.valid || write_scale_q.io.deq.valid || write_dispatch_q.valid
    io.busy := io.write_busy || reader.module.io.busy

    val spad_mems = {
      val banks = Seq.fill(sp_banks) { Module(new ScratchpadBank(
        sp_bank_entries, spad_w,
        aligned_to, config.sp_singleported,
        use_shared_ext_mem, is_dummy
      )) }
      val bank_ios = VecInit(banks.map(_.io))
      // Reading from the SRAM banks
      bank_ios.zipWithIndex.foreach { case (bio, i) =>
        if (use_shared_ext_mem) {
          io.ext_mem.get.spad(i) <> bio.ext_mem.get
        }

        val ex_read_req = io.srams.read(i).req
        val exread = ex_read_req.valid

        // TODO we tie the write dispatch queue's, and write issue queue's, ready and valid signals together here
        val dmawrite = write_dispatch_q.valid && write_norm_q.io.enq.ready &&
          !write_dispatch_q.bits.laddr.is_garbage() &&
          !(bio.write.en && config.sp_singleported.B) &&
          !write_dispatch_q.bits.laddr.is_acc_addr && write_dispatch_q.bits.laddr.sp_bank() === i.U

        bio.read.req.valid := exread || dmawrite
        ex_read_req.ready := bio.read.req.ready

        // The ExecuteController gets priority when reading from SRAMs
        when (exread) {
          bio.read.req.bits.addr := ex_read_req.bits.addr
          bio.read.req.bits.fromDMA := false.B
        }.elsewhen (dmawrite) {
          bio.read.req.bits.addr := write_dispatch_q.bits.laddr.sp_row()
          bio.read.req.bits.fromDMA := true.B

          when (bio.read.req.fire) {
            write_dispatch_q.ready := true.B
            write_norm_q.io.enq.valid := true.B

            io.dma.write.resp.valid := true.B
          }
        }.otherwise {
          bio.read.req.bits := DontCare
        }

        val dma_read_resp = Wire(Decoupled(new ScratchpadReadResp(spad_w)))
        dma_read_resp.valid := bio.read.resp.valid && bio.read.resp.bits.fromDMA
        dma_read_resp.bits := bio.read.resp.bits
        val ex_read_resp = Wire(Decoupled(new ScratchpadReadResp(spad_w)))
        ex_read_resp.valid := bio.read.resp.valid && !bio.read.resp.bits.fromDMA
        ex_read_resp.bits := bio.read.resp.bits

        val dma_read_pipe = Pipeline(dma_read_resp, spad_read_delay)
        val ex_read_pipe = Pipeline(ex_read_resp, spad_read_delay)

        bio.read.resp.ready := Mux(bio.read.resp.bits.fromDMA, dma_read_resp.ready, ex_read_resp.ready)

        dma_read_pipe.ready := writer.module.io.req.ready &&
          !write_issue_q.io.deq.bits.laddr.is_acc_addr && write_issue_q.io.deq.bits.laddr.sp_bank() === i.U && // I believe we don't need to check that write_issue_q is valid here, because if the SRAM's resp is valid, then that means that the write_issue_q's deq should also be valid
          !write_issue_q.io.deq.bits.laddr.is_garbage()
        when (dma_read_pipe.fire) {
          writeData.valid := true.B
          writeData.bits := dma_read_pipe.bits.data
        }

        io.srams.read(i).resp <> ex_read_pipe
      }

      // Writing to the SRAM banks
      bank_ios.zipWithIndex.foreach { case (bio, i) =>
        val exwrite = io.srams.write(i).en

        // val laddr = mvin_scale_out.bits.tag.addr.asTypeOf(local_addr_t) + mvin_scale_out.bits.row
        val laddr = mvin_scale_pixel_repeater.io.resp.bits.laddr

        // val dmaread = mvin_scale_out.valid && !mvin_scale_out.bits.tag.is_acc &&
        val dmaread = mvin_scale_pixel_repeater.io.resp.valid && !mvin_scale_pixel_repeater.io.resp.bits.tag.is_acc &&
          laddr.sp_bank() === i.U

        // We need to make sure that we don't try to return a dma read resp from both zero_writer and either mvin_scale
        // or mvin_acc_scale at the same time. The scalers always get priority in those cases
        /* val zerowrite = zero_writer.io.resp.valid && !zero_writer.io.resp.bits.laddr.is_acc_addr &&
          zero_writer.io.resp.bits.laddr.sp_bank() === i.U && */
        val zerowrite = zero_writer_pixel_repeater.io.resp.valid && !zero_writer_pixel_repeater.io.resp.bits.laddr.is_acc_addr &&
          zero_writer_pixel_repeater.io.resp.bits.laddr.sp_bank() === i.U &&
          // !((mvin_scale_out.valid && mvin_scale_out.bits.last) || (mvin_scale_acc_out.valid && mvin_scale_acc_out.bits.last))
          !((mvin_scale_pixel_repeater.io.resp.valid && mvin_scale_pixel_repeater.io.resp.bits.last) || (mvin_scale_acc_out.valid && mvin_scale_acc_out.bits.last))

        bio.write.en := exwrite || dmaread || zerowrite

        when (exwrite) {
          bio.write.addr := io.srams.write(i).addr
          bio.write.data := io.srams.write(i).data
          bio.write.mask := io.srams.write(i).mask
        }.elsewhen (dmaread) {
          bio.write.addr := laddr.sp_row()
          bio.write.data := mvin_scale_pixel_repeater.io.resp.bits.out.asUInt
          bio.write.mask := mvin_scale_pixel_repeater.io.resp.bits.mask take ((spad_w / (aligned_to * 8)) max 1)

          // CREDIT-COLLISION FIX: the LAST beat drives mvin_scale_finished, which reports this
          // load's byte credit over the SINGLE io.dma.read.resp channel. That channel can only
          // carry ONE finished-event per cycle (MuxCase priority scale > mvin_scale > acc >
          // zero); if a higher-priority finished-event fires the SAME cycle, this credit is
          // silently DROPPED and the cmd_tracker entry ends up nreq>ncred -> never completes ->
          // hang. Measured on FireSim: a 16-row input load got ncred=15 while 18 scale credits
          // flooded the same window. Hold the last beat one cycle on collision so the credit is
          // deferred, not lost. (Non-last beats are unaffected.)
          mvin_scale_pixel_repeater.io.resp.ready := !(mvin_scale_pixel_repeater.io.resp.bits.last && scale_finished)
        }.elsewhen (zerowrite) {
          bio.write.addr := zero_writer_pixel_repeater.io.resp.bits.laddr.sp_row()
          bio.write.data := 0.U
          bio.write.mask := zero_writer_pixel_repeater.io.resp.bits.mask

          zero_writer_pixel_repeater.io.resp.ready := !(zero_writer_pixel_repeater.io.resp.bits.last && (scale_finished || mvin_scale_finished || mvin_scale_acc_finished))
        }.otherwise {
          bio.write.addr := DontCare
          bio.write.data := DontCare
          bio.write.mask := DontCare
        }
      }
      banks
    }

    val acc_row_t = Vec(meshColumns, Vec(tileColumns, accType))
    val spad_row_t = Vec(meshColumns, Vec(tileColumns, inputType))

    val (acc_norm_unit_in, acc_norm_unit_out) = Normalizer(
      is_passthru = !config.has_normalizations,
      max_len = block_cols,
      num_reduce_lanes = -1,
      num_stats = 2,
      latency = 4,
      fullDataType = acc_row_t,
      scale_t = acc_scale_t,
    )

    acc_norm_unit_in.valid := false.B
    acc_norm_unit_in.bits.len := write_norm_q.io.deq.bits.len
    acc_norm_unit_in.bits.stats_id := write_norm_q.io.deq.bits.acc_norm_stats_id
    acc_norm_unit_in.bits.cmd := write_norm_q.io.deq.bits.laddr.norm_cmd
    acc_norm_unit_in.bits.acc_read_resp := DontCare

    val acc_scale_unit = Module(new AccumulatorScale(
      acc_row_t,
      spad_row_t,
      acc_scale_t.asInstanceOf[V],
      acc_read_small_width,
      acc_read_full_width,
      acc_scale_func,
      acc_scale_num_units,
      acc_scale_latency,
      has_nonlinear_activations,
      has_normalizations,
      support_fp,
      has_pwl, pwl_segments, pwl_sets,
    ))

    val acc_waiting_to_be_scaled = write_scale_q.io.deq.valid &&
      !write_scale_q.io.deq.bits.laddr.is_garbage() &&
      write_scale_q.io.deq.bits.laddr.is_acc_addr &&
      write_issue_q.io.enq.ready

    acc_norm_unit_out.ready := acc_scale_unit.io.in.ready && acc_waiting_to_be_scaled
    acc_scale_unit.io.in.valid := acc_norm_unit_out.valid && acc_waiting_to_be_scaled
    acc_scale_unit.io.in.bits  := acc_norm_unit_out.bits
    acc_scale_unit.io.output_as_float := write_scale_q.io.deq.bits.output_as_float
    acc_scale_unit.io.is_fp := write_scale_q.io.deq.bits.is_fp
    // per-channel output scale: the flag + per-column vector ride the mvout request
    // (snapshot at dispatch), so they stay correct for in-flight mvouts.
    acc_scale_unit.io.per_channel_scale := write_scale_q.io.deq.bits.per_channel_scale
    acc_scale_unit.io.scale_vec := write_scale_q.io.deq.bits.scale_vec.asTypeOf(acc_scale_unit.io.scale_vec)
    // per-row output scale: scalar, snapshotted from scale_buf at dispatch like scale_vec.
    acc_scale_unit.io.pwl_cfg := io.dma.write.pwl_cfg
    acc_scale_unit.io.pwl_set_id := write_scale_q.io.deq.bits.pwl_set_id
    acc_scale_unit.io.per_row_scale := write_scale_q.io.deq.bits.per_row_scale
    acc_scale_unit.io.row_scale := write_scale_q.io.deq.bits.row_scale.asTypeOf(acc_scale_unit.io.row_scale)

    when (acc_scale_unit.io.in.fire) {
      write_issue_q.io.enq <> write_scale_q.io.deq
    }

    acc_scale_unit.io.out.ready := false.B

    val dma_resp_ready =
      writer.module.io.req.ready &&
        write_issue_q.io.deq.bits.laddr.is_acc_addr &&
        !write_issue_q.io.deq.bits.laddr.is_garbage()

    when (acc_scale_unit.io.out.bits.fromDMA && dma_resp_ready) {
      // Send the acc-scale result into the DMA
      acc_scale_unit.io.out.ready := true.B
      writeData.valid := acc_scale_unit.io.out.valid
      writeData.bits  := acc_scale_unit.io.out.bits.data.asUInt
      fullAccWriteData := acc_scale_unit.io.out.bits.full_data.asUInt
    }
    for (i <- 0 until acc_banks) {
      // Send the acc-sccale result to the ExController
      io.acc.read_resp(i).valid := false.B
      io.acc.read_resp(i).bits  := acc_scale_unit.io.out.bits
      when (!acc_scale_unit.io.out.bits.fromDMA && acc_scale_unit.io.out.bits.acc_bank_id === i.U) {
        acc_scale_unit.io.out.ready := io.acc.read_resp(i).ready
        io.acc.read_resp(i).valid := acc_scale_unit.io.out.valid
      }
    }

    // val acc_adders = Module(new AccPipeShared(acc_latency-1, acc_row_t, acc_banks ))
    // per-bank int32 adders (4 x DIM).
    val acc_adders = Seq.fill(acc_banks) { Module(new AccPipeShared(acc_latency-1, acc_row_t, 1)) }
    // merged engine: ONE shared fp32 adder (DIM) muxed across banks. fp writes hit
    // a single bank at a time, so Mux1H over the per-bank is_fp&valid is exclusive.
    val fp_acc_adder = if (support_fp) Some(Module(new AccPipeShared(acc_latency-1, acc_row_t, acc_banks, fp = true))) else None

    val acc_mems = {
      val banks = Seq.fill(acc_banks) { Module(new AccumulatorMem(
        acc_bank_entries, 
        acc_row_t, acc_scale_func, acc_scale_t.asInstanceOf[V],
        acc_singleported, acc_sub_banks,
        use_shared_ext_mem,
        acc_latency, accType, is_dummy
      )) }
      val bank_ios = VecInit(banks.map(_.io))

      // Getting the output of the bank that's about to be issued to the writer
      val bank_issued_io = bank_ios(write_issue_q.io.deq.bits.laddr.acc_bank())

      // Reading from the Accumulator banks
      bank_ios.zipWithIndex.foreach { case (bio, i) =>
        if (use_shared_ext_mem) {
          io.ext_mem.get.acc(i) <> bio.ext_mem.get
        }

        // acc_adders.io.in_sel(i) := bio.adder.valid
        // acc_adders.io.ina(i) := bio.adder.op1
        // acc_adders.io.inb(i) := bio.adder.op2
        // bio.adder.sum := acc_adders.io.out

        // int32 path: this bank's per-bank adder, gated off when the write is fp.
        acc_adders(i).io.in_sel(0) := bio.adder.valid && !bio.adder.is_fp
        acc_adders(i).io.ina(0) := bio.adder.op1
        acc_adders(i).io.inb(0) := bio.adder.op2
        bio.adder.sum := acc_adders(i).io.out

        // fp32 path: feed this bank's operands into the shared fp adder (selected
        // only when fp), and broadcast its output back. AccumulatorMem muxes
        // sum/fp_sum by the (delayed) is_fp, so only the fp-active bank consumes it.
        fp_acc_adder match {
          case Some(fpa) =>
            fpa.io.in_sel(i) := bio.adder.valid && bio.adder.is_fp
            fpa.io.ina(i)    := bio.adder.op1
            fpa.io.inb(i)    := bio.adder.op2
            bio.adder.fp_sum := fpa.io.out
          case None =>
            bio.adder.fp_sum := DontCare
        }

        val ex_read_req = io.acc.read_req(i)
        val exread = ex_read_req.valid

        // TODO we tie the write dispatch queue's, and write issue queue's, ready and valid signals together here
        val dmawrite = write_dispatch_q.valid && write_norm_q.io.enq.ready &&
          !write_dispatch_q.bits.laddr.is_garbage() &&
          write_dispatch_q.bits.laddr.is_acc_addr && write_dispatch_q.bits.laddr.acc_bank() === i.U

        bio.read.req.valid := exread || dmawrite
        ex_read_req.ready := bio.read.req.ready

        // The ExecuteController gets priority when reading from accumulator banks
        when (exread) {
          bio.read.req.bits.addr := ex_read_req.bits.addr
          bio.read.req.bits.act := ex_read_req.bits.act
          bio.read.req.bits.igelu_qb := ex_read_req.bits.igelu_qb
          bio.read.req.bits.igelu_qc := ex_read_req.bits.igelu_qc
          bio.read.req.bits.iexp_qln2 := ex_read_req.bits.iexp_qln2
          bio.read.req.bits.iexp_qln2_inv := ex_read_req.bits.iexp_qln2_inv
          bio.read.req.bits.scale := ex_read_req.bits.scale
          bio.read.req.bits.full := false.B
          bio.read.req.bits.fromDMA := false.B
        }.elsewhen (dmawrite) {
          bio.read.req.bits.addr := write_dispatch_q.bits.laddr.acc_row()
          bio.read.req.bits.full := write_dispatch_q.bits.laddr.read_full_acc_row
          bio.read.req.bits.act := write_dispatch_q.bits.acc_act
          bio.read.req.bits.igelu_qb := write_dispatch_q.bits.acc_igelu_qb.asTypeOf(bio.read.req.bits.igelu_qb)
          bio.read.req.bits.igelu_qc := write_dispatch_q.bits.acc_igelu_qc.asTypeOf(bio.read.req.bits.igelu_qc)
          bio.read.req.bits.iexp_qln2 := write_dispatch_q.bits.acc_iexp_qln2.asTypeOf(bio.read.req.bits.iexp_qln2)
          bio.read.req.bits.iexp_qln2_inv := write_dispatch_q.bits.acc_iexp_qln2_inv.asTypeOf(bio.read.req.bits.iexp_qln2_inv)
          bio.read.req.bits.scale := write_dispatch_q.bits.acc_scale.asTypeOf(bio.read.req.bits.scale)
          bio.read.req.bits.fromDMA := true.B

          when (bio.read.req.fire) {
            write_dispatch_q.ready := true.B
            write_norm_q.io.enq.valid := true.B

            io.dma.write.resp.valid := true.B
          }
        }.otherwise {
          bio.read.req.bits := DontCare
        }
        bio.read.resp.ready := false.B

        when (write_norm_q.io.deq.valid &&
          acc_norm_unit_in.ready &&
          bio.read.resp.valid &&
          write_scale_q.io.enq.ready &&
          write_norm_q.io.deq.bits.laddr.is_acc_addr &&
          !write_norm_q.io.deq.bits.laddr.is_garbage() &&
          write_norm_q.io.deq.bits.laddr.acc_bank() === i.U)
        {
          write_norm_q.io.deq.ready := true.B
          acc_norm_unit_in.valid := true.B
          bio.read.resp.ready := true.B

          // Some normalizer commands don't write to main memory, so they don't need to be passed on to the scaling units
          write_scale_q.io.enq.valid := NormCmd.writes_to_main_memory(write_norm_q.io.deq.bits.laddr.norm_cmd)

          acc_norm_unit_in.bits.acc_read_resp := bio.read.resp.bits
          acc_norm_unit_in.bits.acc_read_resp.acc_bank_id := i.U
        }
      }

      // Writing to the accumulator banks
      bank_ios.zipWithIndex.foreach { case (bio, i) =>
        // Order of precedence during writes is ExecuteController, and then mvin_scale, and then mvin_scale_acc, and
        // then zero_writer

        val exwrite = io.acc.write(i).valid
        io.acc.write(i).ready := true.B
        assert(!(exwrite && !bio.write.ready), "Execute controller write to AccumulatorMem was skipped")

        // val from_mvin_scale = mvin_scale_out.valid && mvin_scale_out.bits.tag.is_acc
        val from_mvin_scale = mvin_scale_pixel_repeater.io.resp.valid && mvin_scale_pixel_repeater.io.resp.bits.tag.is_acc
        val from_mvin_scale_acc = mvin_scale_acc_out.valid && mvin_scale_acc_out.bits.tag.is_acc

        // val mvin_scale_laddr = mvin_scale_out.bits.tag.addr.asTypeOf(local_addr_t) + mvin_scale_out.bits.row
        val mvin_scale_laddr = mvin_scale_pixel_repeater.io.resp.bits.laddr
        val mvin_scale_acc_laddr = mvin_scale_acc_out.bits.tag.addr.asTypeOf(local_addr_t) + mvin_scale_acc_out.bits.row

        val dmaread_bank = Mux(from_mvin_scale, mvin_scale_laddr.acc_bank(),
          mvin_scale_acc_laddr.acc_bank())
        val dmaread_row = Mux(from_mvin_scale, mvin_scale_laddr.acc_row(), mvin_scale_acc_laddr.acc_row())

        // We need to make sure that we don't try to return a dma read resp from both mvin_scale and mvin_scale_acc
        // at the same time. mvin_scale always gets priority in this cases
        val spad_last = mvin_scale_pixel_repeater.io.resp.valid && mvin_scale_pixel_repeater.io.resp.bits.last && !mvin_scale_pixel_repeater.io.resp.bits.tag.is_acc

        val dmaread = (from_mvin_scale || from_mvin_scale_acc) &&
          dmaread_bank === i.U /* &&
          (mvin_scale_same.B || from_mvin_scale || !spad_dmaread_last) */

        // We need to make sure that we don't try to return a dma read resp from both zero_writer and either mvin_scale
        // or mvin_acc_scale at the same time. The scalers always get priority in those cases
        /* val zerowrite = zero_writer.io.resp.valid && zero_writer.io.resp.bits.laddr.is_acc_addr &&
          zero_writer.io.resp.bits.laddr.acc_bank() === i.U && */
        val zerowrite = zero_writer_pixel_repeater.io.resp.valid && zero_writer_pixel_repeater.io.resp.bits.laddr.is_acc_addr &&
          zero_writer_pixel_repeater.io.resp.bits.laddr.acc_bank() === i.U &&
          // !((mvin_scale_out.valid && mvin_scale_out.bits.last) || (mvin_scale_acc_out.valid && mvin_scale_acc_out.bits.last))
          !((mvin_scale_pixel_repeater.io.resp.valid && mvin_scale_pixel_repeater.io.resp.bits.last) || (mvin_scale_acc_out.valid && mvin_scale_acc_out.bits.last))

        val consecutive_write_block = RegInit(false.B)
        if (acc_singleported) {
          val consecutive_write_sub_bank = RegInit(0.U((1 max log2Ceil(acc_sub_banks)).W))
          when (bio.write.fire && bio.write.bits.acc &&
            (bio.write.bits.addr(log2Ceil(acc_sub_banks)-1,0) === consecutive_write_sub_bank)) {
            consecutive_write_block := true.B
          } .elsewhen (bio.write.fire && bio.write.bits.acc) {
            consecutive_write_block := false.B
            consecutive_write_sub_bank := bio.write.bits.addr(log2Ceil(acc_sub_banks)-1,0)
          } .otherwise {
            consecutive_write_block := false.B
          }
        }
        bio.write.valid := false.B

        // merged engine: fp accumulate either from the exe (systolic fp result) or
        // from an fp mvin-accumulate (fp resadd). is_fp travels the DMA read path
        // as its own tag field (like accumulate), NOT via the row-only tag.addr.
        bio.write.bits.is_fp := (exwrite && io.acc.write(i).bits.is_fp) ||
          (from_mvin_scale_acc && mvin_scale_acc_out.bits.tag.is_fp) ||
          (from_mvin_scale && mvin_scale_pixel_repeater.io.resp.bits.tag.is_fp)

        bio.write.bits.acc := MuxCase(zero_writer_pixel_repeater.io.resp.bits.laddr.accumulate,
          Seq(exwrite -> io.acc.write(i).bits.acc,
            // from_mvin_scale -> mvin_scale_out.bits.tag.accumulate,
            from_mvin_scale -> mvin_scale_pixel_repeater.io.resp.bits.tag.accumulate,
            from_mvin_scale_acc -> mvin_scale_acc_out.bits.tag.accumulate))

        // bio.write.bits.addr := MuxCase(zero_writer.io.resp.bits.laddr.acc_row(),
        bio.write.bits.addr := MuxCase(zero_writer_pixel_repeater.io.resp.bits.laddr.acc_row(),
          Seq(exwrite -> io.acc.write(i).bits.addr,
            (from_mvin_scale || from_mvin_scale_acc) -> dmaread_row))

        when (exwrite) {
          bio.write.valid := true.B
          bio.write.bits.data := io.acc.write(i).bits.data
          bio.write.bits.mask := io.acc.write(i).bits.mask
        }.elsewhen (dmaread && !spad_last && !consecutive_write_block) {
          bio.write.valid := true.B
          bio.write.bits.data := Mux(from_mvin_scale,
            // VecInit(mvin_scale_out.bits.out.map(e => e.withWidthOf(accType))).asTypeOf(acc_row_t),
            VecInit(mvin_scale_pixel_repeater.io.resp.bits.out.map(e => e.withWidthOf(accType))).asTypeOf(acc_row_t),
            mvin_scale_acc_out.bits.out.asTypeOf(acc_row_t))
          bio.write.bits.mask :=
            Mux(from_mvin_scale,
              {
                val n = accType.getWidth / inputType.getWidth
                // val mask = mvin_scale_out.bits.tag.mask take ((spad_w / (aligned_to * 8)) max 1)
                val mask = mvin_scale_pixel_repeater.io.resp.bits.mask take ((spad_w / (aligned_to * 8)) max 1)
                val expanded = VecInit(mask.flatMap(e => Seq.fill(n)(e)))
                expanded
              },
              mvin_scale_acc_out.bits.tag.mask)

          // CREDIT-COLLISION FIX (see spad path): hold the last beat one cycle if a strictly
          // higher-priority finished-event shares this cycle, so the io.dma.read.resp credit is
          // deferred rather than dropped.
          when(from_mvin_scale) {
            mvin_scale_pixel_repeater.io.resp.ready := bio.write.ready &&
              !(mvin_scale_pixel_repeater.io.resp.bits.last && scale_finished)
          }.otherwise {
            mvin_scale_acc_out.ready := bio.write.ready &&
              !(mvin_scale_acc_out.bits.last && (scale_finished || mvin_scale_finished))
          }
        }.elsewhen (zerowrite && !spad_last && !consecutive_write_block) {
          bio.write.valid := true.B
          bio.write.bits.data := 0.U.asTypeOf(acc_row_t)
          bio.write.bits.mask := {
            val n = accType.getWidth / inputType.getWidth
            val mask = zero_writer_pixel_repeater.io.resp.bits.mask
            val expanded = VecInit(mask.flatMap(e => Seq.fill(n)(e)))
            expanded
          }

          zero_writer_pixel_repeater.io.resp.ready := bio.write.ready &&
            !(zero_writer_pixel_repeater.io.resp.bits.last && (scale_finished || mvin_scale_finished || mvin_scale_acc_finished))
        }.otherwise {
          bio.write.bits.data := DontCare
          bio.write.bits.mask := DontCare
        }
      }
      banks
    }

    // Counter connection
    io.counter := DontCare
    io.counter.collect(reader.module.io.counter)
    io.counter.collect(writer.module.io.counter)
  }
}
