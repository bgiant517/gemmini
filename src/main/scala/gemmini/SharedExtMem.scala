package gemmini

import chisel3._
import chisel3.util._

import Util._
import midas.targetutils.xdc.{XDC, XDCFiles}


class ExtMemIO extends Bundle {
  val read_en = Output(Bool())
  val read_addr = Output(UInt())
  val read_data = Input(UInt())

  val write_en = Output(Bool())
  val write_addr = Output(UInt())
  val write_data = Output(UInt())
  val write_mask = Output(UInt())
}

class ExtSpadMemIO(sp_banks: Int, acc_banks: Int, acc_sub_banks: Int) extends Bundle {
  val spad = Vec(sp_banks, new ExtMemIO)
  val acc = Vec(acc_banks, Vec(acc_sub_banks, new ExtMemIO))
}


class SharedSyncReadMem(nSharers: Int, depth: Int, mask_len: Int, data_len: Int) extends Module {
  val io = IO(new Bundle {
    val in = Vec(nSharers, Flipped(new ExtMemIO()))
  })
  val mem = SyncReadMem(depth, Vec(mask_len, UInt(data_len.W)))
  // Force the shared spad/acc SRAM into BRAM (not LUTRAM). The dual config makes this
  // a single-ported byte-masked memory; Vivado's auto ram_style picks distributed RAM,
  // which explodes LUT usage / congestion at large capacity (vs the single-Gemmini
  // config's BRAM-mapped TwoPortSyncMem). BRAM (not URAM): the acc mem is shallow
  // (~512 deep) so BRAM's flexible aspect ratio fits without waste and is faster.
  //
  // NOTE: RAMStyleHint(mem, ...) can't be used here — `mem` has an aggregate element
  // type (Vec, for byte masking), so FIRRTL lowering splits it into mask_len separate
  // memories; RAMStyleHint's single ReferenceTarget then fails exactRename (N>1
  // candidates). Instead emit the RAM_STYLE XDC with NO target (no rename) and a
  // get_cells glob that catches the split mem cells. Synthesis-only hint (ignored by
  // Verilator); does NOT change RTL or the 1-cycle read latency.
  XDC(XDCFiles.Synthesis,
      "set_property RAM_STYLE block [get_cells -hierarchical -regexp .*SharedSyncReadMem.*_reg.*]")
  val wens = io.in.map(_.write_en)
  val wen = wens.reduce(_||_)
  val waddr = Mux1H(wens, io.in.map(_.write_addr))
  val wmask = Mux1H(wens, io.in.map(_.write_mask))
  val wdata = Mux1H(wens, io.in.map(_.write_data))
  assert(PopCount(wens) <= 1.U)
  val rens = io.in.map(_.read_en)
  assert(PopCount(rens) <= 1.U)
  val ren = rens.reduce(_||_)
  val raddr = Mux1H(rens, io.in.map(_.read_addr))
  val rdata = mem.read(raddr, ren && !wen)
  io.in.foreach(_.read_data := rdata.asUInt)
  when (wen) {
    mem.write(waddr, wdata.asTypeOf(Vec(mask_len, UInt(data_len.W))), wmask.asTypeOf(Vec(mask_len, Bool())))
  }

}

class SharedExtMem(
  sp_banks: Int, acc_banks: Int, acc_sub_banks: Int,
  sp_depth: Int, sp_mask_len: Int, sp_data_len: Int,
  acc_depth: Int, acc_mask_len: Int, acc_data_len: Int
) extends Module {
  val nSharers = 2
  val io = IO(new Bundle {
    val in = Vec(nSharers, Flipped(new ExtSpadMemIO(sp_banks, acc_banks, acc_sub_banks)))
  })
  for (i <- 0 until sp_banks) {
    val spad_mem = Module(new SharedSyncReadMem(nSharers, sp_depth, sp_mask_len, sp_data_len))
    for (w <- 0 until nSharers) {
      spad_mem.io.in(w) <> io.in(w).spad(i)
    }
  }
  for (i <- 0 until acc_banks) {
    for (s <- 0 until acc_sub_banks) {
      val acc_mem = Module(new SharedSyncReadMem(nSharers, acc_depth, acc_mask_len, acc_data_len))

      // ---- sharer 0 = int gemmini: native (full physical row) width ----
      acc_mem.io.in(0) <> io.in(0).acc(i)(s)

      // ---- sharer 1 = fp gemmini: half-width rows packed 2-per-physical-row ----
      // The physical row is int-width (acc_mask_len mask bytes, acc_mask_len*acc_data_len
      // data bits). An fp acc row is HALF that. So fp logical row R maps to physical
      // row R>>1, lower half if R even, upper half if R odd.
      //
      // IMPORTANT: drive every field of acc_mem.io.in(1) (and fp.read_data) EXACTLY
      // ONCE, at full physical width. The previous code did `<>` (which connects at
      // the fp side's NARROW width) and then `:=` overrides with the wider Cat — the
      // pre-connected narrow net truncated the 2x-wide write_data to its lower half,
      // so upper-half writes stored zero (rows 2,3,6,7 came back 0x0).
      val fp        = io.in(1).acc(i)(s)
      val halfBytes = acc_mask_len / 2            // mask bytes in one fp (half) row
      val halfBits  = halfBytes * acc_data_len    // data bits in one fp (half) row
      val wHi       = fp.write_addr(0)            // 1 -> upper half of the physical row

      // WRITE: the fp ext port is the FULL int width (e.g. 512b), but the fp Gemmini
      // only drives its half-width acc row into the LOW half (halfBits); the upper
      // half of fp.write_data is 0. So take ONLY the low half and replicate it into
      // both physical halves; the mask then commits whichever half write_addr selects.
      // (Cat(fp.write_data, fp.write_data) was the bug: it doubled the 512b port to
      //  1024b, the mem kept the low 512b = {upper256=0, data}, so upper rows wrote 0.)
      val fpRow = fp.write_data(halfBits - 1, 0)
      acc_mem.io.in(1).write_en   := fp.write_en
      acc_mem.io.in(1).write_addr := fp.write_addr >> 1
      acc_mem.io.in(1).write_data := Cat(fpRow, fpRow)
      acc_mem.io.in(1).write_mask := Mux(wHi, fp.write_mask << halfBytes, fp.write_mask)

      // READ: address >>1; pick the half once the (1-cycle) synchronous read returns.
      acc_mem.io.in(1).read_en   := fp.read_en
      acc_mem.io.in(1).read_addr := fp.read_addr >> 1
      val rHi         = RegNext(fp.read_addr(0))
      val readHalves  = acc_mem.io.in(1).read_data.asTypeOf(Vec(2, UInt(halfBits.W)))
      fp.read_data := Mux(rHi, readHalves(1), readHalves(0))
    }
  }
}
