
package gemmini

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}

import chisel3._
import chisel3.util._
import org.chipsalliance.cde.config._
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.tile._
import freechips.rocketchip.util.ClockGate
import freechips.rocketchip.tilelink.TLIdentityNode
import GemminiISA._
import Util._

class GemminiCmd(rob_entries: Int)(implicit p: Parameters) extends Bundle {
  val cmd = new RoCCCommand
  val rob_id = UDValid(UInt(log2Up(rob_entries).W))
  val from_matmul_fsm = Bool()
  val from_conv_fsm = Bool()
  val from_gemv_fsm = Bool()
  // Rank-bank index (0-7 = ranked bank, 0xF = default queue), snapshotted
  // ONCE at frontend enqueue from the satp->bank lookup. Snapshotting (rather
  // than re-looking-up at RS alloc/retire) makes a command's bank immune to
  // RANK_SET/RANK_CTL updates that land while it is in flight, so the
  // per-bank IRQ accounting can never mis-attribute a COMPLETE that was
  // enqueued under an older mapping.
  val bank_id = UInt(4.W)
}

class Gemmini[T <: Data : Arithmetic, U <: Data, V <: Data](val config: GemminiArrayConfig[T, U, V])
                                     (implicit p: Parameters)
  extends LazyRoCC (
    opcodes = config.opcodes,
    nPTWPorts = if (config.use_shared_tlb) 1 else 2) {

  Files.write(Paths.get(config.headerFilePath), config.generateHeader().getBytes(StandardCharsets.UTF_8))
  if (System.getenv("GEMMINI_ONLY_GENERATE_GEMMINI_H") == "1") {
    System.exit(1)
  }

  val xLen = p(TileKey).core.xLen
  val spad = LazyModule(new Scratchpad(config))

  override lazy val module = new GemminiModule(this)
  override val tlNode = if (config.use_dedicated_tl_port) spad.id_node else TLIdentityNode()
  override val atlNode = if (config.use_dedicated_tl_port) TLIdentityNode() else spad.id_node

  val node = if (config.use_dedicated_tl_port) tlNode else atlNode
}

class GemminiModule[T <: Data: Arithmetic, U <: Data, V <: Data]
    (outer: Gemmini[T, U, V])
    extends LazyRoCCModuleImp(outer)
    with HasCoreParameters {

  import outer.config._
  import outer.spad

  val ext_mem_io = if (use_shared_ext_mem) Some(IO(new ExtSpadMemIO(sp_banks, acc_banks, acc_sub_banks))) else None
  ext_mem_io.foreach(_ <> outer.spad.module.io.ext_mem.get)

  val tagWidth = 32

  // Counters
  val counters = Module(new CounterController(outer.config.num_counter, outer.xLen))
  // io.resp is driven by a 2-way arbiter (IRQ_STATUS staging + counters) in
  // the per-tier IRQ block below; counters.io.out is connected there.
  counters.io.event_io.external_values(0) := 0.U
  counters.io.event_io.event_signal(0) := false.B
  counters.io.in.valid := false.B
  counters.io.in.bits := DontCare
  counters.io.event_io.collect(spad.module.io.counter)

  // TLB
  implicit val edge = outer.spad.id_node.edges.out.head
  val tlb = Module(new FrontendTLB(2, tlb_size, dma_maxbytes, use_tlb_register_filter, use_firesim_simulation_counters, use_shared_tlb))
  (tlb.io.clients zip outer.spad.module.io.tlb).foreach(t => t._1 <> t._2)

  tlb.io.exp.foreach(_.flush_skip := false.B)
  tlb.io.exp.foreach(_.flush_retry := false.B)

  io.ptw <> tlb.io.ptw

  counters.io.event_io.collect(tlb.io.counter)

  spad.module.io.flush := tlb.io.exp.map(_.flush()).reduce(_ || _)

  val clock_en_reg = RegInit(true.B)
  val gated_clock = if (clock_gate) ClockGate(clock, clock_en_reg, "gemmini_clock_gate") else clock
  outer.spad.module.clock := gated_clock

  /*
  //=========================================================================
  // Frontends: Incoming commands and ROB
  //=========================================================================

  // forward cmd to correct frontend. if the rob is busy, do not forward new
  // commands to tiler, and vice versa
  val is_cisc_mode = RegInit(false.B)

  val raw_cmd = Queue(io.cmd)
  val funct = raw_cmd.bits.inst.funct

  val is_cisc_funct = (funct === CISC_CONFIG) ||
                      (funct === ADDR_AB) ||
                      (funct === ADDR_CD) ||
                      (funct === SIZE_MN) ||
                      (funct === SIZE_K) ||
                      (funct === RPT_BIAS) ||
                      (funct === RESET) ||
                      (funct === COMPUTE_CISC)

  val raw_cisc_cmd = WireInit(raw_cmd)
  val raw_risc_cmd = WireInit(raw_cmd)
  raw_cisc_cmd.valid := false.B
  raw_risc_cmd.valid := false.B
  raw_cmd.ready := false.B

  //-------------------------------------------------------------------------
  // cisc
  val cmd_fsm = CmdFSM(outer.config)
  cmd_fsm.io.cmd <> raw_cisc_cmd
  val tiler = TilerController(outer.config)
  tiler.io.cmd_in <> cmd_fsm.io.tiler

  //-------------------------------------------------------------------------
  // risc
  val unrolled_cmd = LoopUnroller(raw_risc_cmd, outer.config.meshRows * outer.config.tileRows)
  */

  val reservation_station = withClock (gated_clock) { Module(new ReservationStation(outer.config, new GemminiCmd(reservation_station_entries))) }
  counters.io.event_io.collect(reservation_station.io.counter)

  when (io.cmd.valid && io.cmd.bits.inst.funct === CLKGATE_EN && !io.busy) {
    clock_en_reg := io.cmd.bits.rs1(0)
  }

  val io_cmd_is_clear = io.cmd.bits.inst.funct === CLEAR_CMD
  // SLICE_TIER is a legacy no-op (rank banks superseded the urgent set); it
  // is still consumed at the port so old tier-aware binaries keep working.
  val io_cmd_is_slice_tier = io.cmd.bits.inst.funct === SLICE_TIER_CMD
  val io_cmd_is_irqstat = io.cmd.bits.inst.funct === IRQ_STATUS_CMD
  val io_cmd_is_rank_set = io.cmd.bits.inst.funct === RANK_SET_CMD
  val io_cmd_is_rank_ctl = io.cmd.bits.inst.funct === RANK_CTL_CMD
  // Port-bypass commands: consumed at the RoCC interface, never enqueued, so
  // the kernel/ISR can act in one cycle even with a full command backlog.
  val io_cmd_bypass = io_cmd_is_clear || io_cmd_is_slice_tier || io_cmd_is_irqstat ||
    io_cmd_is_rank_set || io_cmd_is_rank_ctl

  //============================================================================
  // Rank-queue frontend (DESIGN_rank_queue_2026-08-02.md)
  //
  // One logical bank per outstanding slice; the RANK is a property of the
  // SLICE (bank), satp is only the routing key, so two pipelined slices of
  // one process carry independent ranks. The boundary selector serves the
  // minimum-rank non-empty bank and switches only right after a COMPLETE
  // fetch -- this removes the "FIFO inside a class" property itself (the F5
  // pigeonhole) instead of adding classes. With no RANK_SET traffic every
  // lookup misses, all commands route to the default chain, and the frontend
  // degenerates to the old single 2048-deep FIFO (bit-identical fetch order).
  //
  // Storage is the shared-pool variant (design alternative C): ORDER is
  // decoupled from STORAGE. All commands live in ONE 2048-entry pool -- the
  // same capacity and C2 sizing invariant as the pre-rank single FIFO, i.e.
  // zero buffer overhead -- and per-slice order is a linked chain per bank
  // descriptor (8 ranked chains + chain 8 for default/unranked traffic).
  // A per-chain quota (272 = one slice + tail slack) restores bank-private
  // blast radius: a slice that overruns its contract stalls only itself.
  //============================================================================
  val rank_bank_entries = 8
  // (2026-08-08) 사슬당 쿼터 실질 해제: 272 -> pool_entries(2048).
  //
  // 왜: 슬라이스 경계를 **시간**(커널이 내려주는 예산 B)이 정하도록 바꾸는 중이다.
  // 272 는 "명령 256개 + tail" 이라는 **개수** 기준이고, 시간 기준으로 자르면 워크로드에
  // 따라 슬라이스가 그보다 훨씬 길어질 수 있다(합성 matmul 실측: 1.8ms 에 이미 257~262개
  // -> 5ms 면 ~700개). 개수 쿼터가 먼저 걸리면 시간 계약이 무의미해지므로 상한을 푼다.
  // 값을 pool_entries 로 두면 `ch_count < rank_quota` 가 사실상 항상 참이라 게이트가
  // 죽고, 남는 유일한 구조적 한계는 공유 풀(2048) 자체가 된다.
  //
  // ⚠ 잃는 것: 사슬별 blast radius. 지금까지는 계약을 어긴 슬라이스가 **자기 사슬만**
  // 막았는데(다른 뱅크는 계속 enqueue 가능), 이제 한 사슬이 풀을 다 먹으면 pool_full 로
  // io.cmd.ready 가 내려가 **코어 RoCC 전체가 정지**한다. 그 방어는 이제 커널이 진다:
  // grant 당 NV_ROCC_RESERVE 선차감 + 링 유도 크레딧 회계(nv_rocc_credits_left).
  // 즉 "HW 가 구조적으로 막던 것"을 "커널이 회계로 막는 것"으로 옮기는 트레이드다.
  // 미등록 발행자(HANDOFF_hw §11)는 그 회계 밖이므로 이 구성에서는 무방비다.
  //
  // 되돌리기: 비트스트림 재빌드 없이 RANK_CTL SET_QUOTA(op 2)로 런타임 복원 가능.
  val rank_bank_depth = 2048
  val BANK_DEFAULT = 15.U(4.W)
  val RANK_INF = ~0.U(32.W)

  val tier_ppn_w = io.cmd.bits.satp.ppn.getWidth

  val bank_valid = RegInit(VecInit(Seq.fill(rank_bank_entries)(false.B)))
  // open = this satp's slice is still being issued (its COMPLETE has not been
  // enqueued yet). The ppn MAPPING outlives open: routing matches on valid &&
  // ppn && current, so the op-level trailing fence in the [.., COMPLETE,
  // FENCE] idiom still lands in its own slice's bank (a closed bank stays
  // current until the next same-ppn RANK_SET). The mapping dies only on
  // reallocation (RANK_SET) or abort (RANK_CTL).
  val bank_open = RegInit(VecInit(Seq.fill(rank_bank_entries)(false.B)))
  val bank_aborting = RegInit(VecInit(Seq.fill(rank_bank_entries)(false.B)))
  val bank_ppn = Reg(Vec(rank_bank_entries, UInt(tier_ppn_w.W)))
  val bank_rank = Reg(Vec(rank_bank_entries, UInt(32.W)))
  // rank == RANK_INF is the "no deadline" (BE) sentinel. It must sort after
  // every finite rank, which the wrap-safe compare cannot express as a
  // number, so it is stored as a class flag.
  val bank_inf = Reg(Vec(rank_bank_entries, Bool()))
  // Allocation sequence for tie-breaks (equal ranks / both-BE): older slice
  // first, so equal-rank service degenerates to FIFO. NOT relied on for
  // program order between two outstanding slices of one process -- the
  // strict same-ppn rank clamp below handles that for finite ranks (seq's
  // wrap window can be exceeded between two grants of a slow process while
  // others churn RANK_SETs). 8 bits => wrap-safe up to 128 live distance;
  // the only remaining seq-ordered same-ppn case is BE-vs-BE, which the
  // kernel guards (never two live inf banks for one model).
  val bank_seq = Reg(Vec(rank_bank_entries, UInt(8.W)))
  val bank_seq_ctr = RegInit(0.U(8.W))
  // current = the ONE routable bank per ppn: set by an accepted RANK_SET
  // (which atomically clears every other same-ppn bank's flag), cleared by
  // ABORT or by a later same-ppn RANK_SET. Single-hart program order puts a
  // slice's commands+tail before the next RANK_SET, so the current bank is
  // exactly where an arriving command belongs -- no seq comparison, hence no
  // wrap window (the 2026-08-10 seed: a same-ppn descriptor staled past
  // seqOlder's 128-grant half-space won the newest-seq pick and swallowed
  // the next slice's whole command stream).
  val bank_current = RegInit(VecInit(Seq.fill(rank_bank_entries)(false.B)))
  // HOLD (2026-08-14). A class-agnostic mechanism: while ANY hold is live,
  // deferred (ineligible, non-strict) banks stay out of the candidate set;
  // when the last one drops they run again with no command, no re-stamp and
  // no kernel round trip. HW never learns what a holder IS -- "who holds"
  // arrives on RANK_SET (kernel policy) and "I am done holding" on COMPLETE
  // (the app, which alone knows whether more commands are coming). That
  // split is deliberate: the C3 gap -- a budget-cut slice mid-job looks
  // exactly like end-of-job to HW -- is unresolvable from the ring alone.
  //
  // Held across the ISSUE GAP: the count deliberately ignores valid/open, so
  // a bank closing between two slices of one chain does not drop the hold
  // (that is precisely the gap we are covering). A later same-ppn RANK_SET
  // carries it to the new bank (same handover idiom as bank_current), so at
  // most one hold per ppn exists by construction. Not accumulated state: a
  // RANK_SET without the bit clears it, exactly like rank/elig/strict, so
  // the kernel re-decides "still a holder?" on every grant.
  val bank_hold = RegInit(VecInit(Seq.fill(rank_bank_entries)(false.B)))
  // Registered for the same reason as elig_ok below: this OR feeds the
  // min-tree that drives best_bank_reg, where the WNS margin is thin (the
  // first hold build closed at +5ps with the combinational form). One cycle
  // of staleness is harmless by the same argument -- a hold appearing or
  // vanishing a cycle late can at worst let a single boundary decision
  // through, and that decision is already a cycle stale via best_bank_reg.
  val hold_any = RegNext(bank_hold.reduce(_ || _), false.B)
  // Service-time measurement (2026-08-15): cycles from a bank's FIRST fetch
  // to its chain draining. This is the one interval SW cannot reconstruct --
  // the kernel sees grant time and ISR completion time, so its measurement
  // mixes QUEUEING with execution, while the slice predictor estimates
  // execution alone. Reporting it closes the predict -> measure -> correct
  // loop in silicon instead of leaving the predictor open-loop.
  val bank_start_cyc = Reg(Vec(rank_bank_entries, UInt(32.W)))
  val bank_started = RegInit(VecInit(Seq.fill(rank_bank_entries)(false.B)))
  val last_svc_cyc = RegInit(0.U(32.W))
  // Sticky protocol-violation flag, reported (and cleared) via IRQ_STATUS
  // bit 63 (repacked 2026-08-10): RANK_SET to an open/aborting/out-of-range
  // bank, or a non-S-mode RANK_CTL. A silent failure here would mean a slice
  // silently lost its rank (routed to the default queue), so it must be
  // observable. bank/reason identify the LAST violation until the fetch-and-
  // clear read (reason: 1 = RANK_SET busy-reject, 2 = RANK_CTL bad op/priv,
  // 3 = RANK_SET out-of-range).
  val rank_err = RegInit(false.B)
  val rank_err_bank = RegInit(0.U(3.W))
  val rank_err_reason = RegInit(0.U(2.W))

  //--------------------------------------------------------------------------
  // PIEO extension (2026-08-04): eligibility -- "earliest service time" per
  // bank, decoupled from rank ("service order"). rank orders the candidates;
  // eligibility decides WHEN a bank may become a candidate at all. This is
  // what lets non-work-conserving policies (CBS bandwidth servers, pacing)
  // live in the queue: the kernel converts a depleted budget into a
  // replenish INSTANT and the selector simply does not see the bank until
  // then. Nothing here ever touches a slice in service -- eligibility is a
  // selection-time gate only, and since RANK_SET is issued once per slice
  // BEFORE the app wakes, a live slice's eligibility can only transition
  // ineligible -> eligible (time passing), never backwards.
  //
  // Time base: a free-running cycle counter, read in 2^10-cycle units
  // (~1.024us at the 1 GHz target -- the same >>10 scale the kernel uses for
  // rank). The counter's zero point is meaningless and never compared against
  // kernel time: RANK_SET carries a RELATIVE delta ("eligible this many us
  // from now"), and the arrival of the command itself is the sync point --
  // bank_elig is stamped as now_us + delta, so all later comparisons stay
  // entirely inside the HW time base. Wrap: 32b x 1.024us ~= 73 min period,
  // wrap-safe sign compare gives a +-36 min window -- vast against ms-scale
  // slice lifetimes and CBS periods.
  val now_ctr = RegInit(0.U(42.W))
  now_ctr := now_ctr + 1.U
  val now_us = now_ctr(41, 10)

  val bank_elig = Reg(Vec(rank_bank_entries, UInt(32.W)))
  // strict = true: an ineligible bank is NOT a candidate (true shaping -- the
  // NPU would rather idle than serve it early). strict = false ("soft", the
  // work-conserving CBS variant): an ineligible bank sorts after EVERYTHING
  // (class 3, below even the default chain), so a depleted server runs only
  // in otherwise-idle time. Per-bank rather than global so the kernel can
  // pick the policy per grant -- strict-vs-soft becomes a SW knob.
  val bank_strict = Reg(Vec(rank_bank_entries, Bool()))

  // Registered eligibility flags: the 32b time compare stays OUT of the
  // min-tree (timing: WNS margin is thin and the tree feeds best_bank_reg).
  // One cycle of staleness is harmless by the same argument as
  // best_bank_reg's: eligibility moves in ~us steps and only forward. The
  // one subtle window -- RANK_SET reusing a bank whose stale flag is still
  // true while the new elig lies in the future -- cannot select anything,
  // because the kernel never reuses a bank before consuming its completion
  // (HW-SW contract #2), so the chain is empty (ch_count==0) and the
  // candidate is invalid regardless of the flag.
  // STICKY false->true: the wrap-safe compare is only consulted while the
  // bank is still ineligible. Without the guard, 2^31 units (~36 min) after
  // the stamped instant the sign compare inverts and a long-lived bank would
  // silently REVERT to ineligible -- a starved strict bank under overnight
  // storm load becomes a non-candidate forever (wedge), and even a delta=0
  // bank would demote to cls 3 after 36 min (C4 hole). With the guard,
  // eligibility is monotonic per stamp; RANK_SET's deterministic write below
  // is the only path back to false.
  val elig_ok = RegInit(VecInit(Seq.fill(rank_bank_entries)(true.B)))
  for (i <- 0 until rank_bank_entries) {
    when (!elig_ok(i)) {
      elig_ok(i) := !((now_us - bank_elig(i))(31))   // now >= elig, wrap-safe
    }
  }

  // Per-chain quota, runtime-settable via RANK_CTL SET_QUOTA (op 2). The
  // reset value keeps the slice-256 build contract (256 + tail slack); the
  // knob exists so slice-size sensitivity experiments don't need a respin.
  val rank_quota = RegInit(rank_bank_depth.U(12.W))

  val io_cmd_priv_s = io.cmd.bits.status.prv >= freechips.rocketchip.rocket.PRV.S.U
  // U-mode can only name itself (key = own satp); S-mode may name a victim in
  // rs1 -- the kernel issues RANK_SET on the grantee's behalf in npu_grant
  // (rs1's low bits are the satp ppn field).
  val rank_key = Mux(io_cmd_priv_s && io.cmd.bits.rs1 =/= 0.U,
    io.cmd.bits.rs1(tier_ppn_w - 1, 0), io.cmd.bits.satp.ppn)

  // Wrap-safe compares (valid while live values span < half the space).
  def rankLt(a: UInt, b: UInt): Bool = (a - b)(31)
  def seqOlder(a: UInt, b: UInt): Bool = (a - b)(7)

  // RANK_SET: rs2 = { strict[63] | elig_delta[62:36] | bank_id[35:32] |
  // rank[31:0] } -- (re)allocate a bank. elig_delta is RELATIVE, in the same
  // 2^10 units as rank (~1.024us), max ~137s; delta == 0 (what every
  // pre-PIEO caller writes in the then-reserved bits) means immediately
  // eligible == the exact pre-PIEO behavior, so old kernels/binaries run
  // unmodified and the no-traffic degeneration argument (C4) is preserved.
  when (io.cmd.fire && io_cmd_is_rank_set) {
    val set_bank_raw = io.cmd.bits.rs2(35, 32)
    val set_bank = set_bank_raw(2, 0)
    val set_rank = io.cmd.bits.rs2(31, 0)
    // rs2[62] was the delta MSB; it is now HOLD, narrowing delta to 26 bits
    // (~68s at the 1.024us tick -- parking windows are milliseconds, so the
    // range is untouched in practice). Backward compatible for free: an old
    // kernel encodes deltas far below 2^26, so bit 62 reads 0 = "no hold" =
    // pre-hold behaviour. RANK_CTL op 3 (SET_ELIG) deliberately keeps its
    // 27-bit delta and never writes bank_hold -- a re-stamp must not silently
    // drop a hold, and the deployed rtpush kernel already encodes that way.
    val set_hold = io.cmd.bits.rs2(62)
    val set_elig_delta = io.cmd.bits.rs2(61, 36)
    val set_strict = io.cmd.bits.rs2(63)
    val bank_in_range = set_bank_raw < rank_bank_entries.U
    val bank_free = !bank_valid(set_bank) ||
      (!bank_open(set_bank) && !bank_aborting(set_bank))
    // Program-order backstop: a process's later slice must never sort ahead
    // of its earlier outstanding slice (commands of one process overtaking
    // each other would break every intra-op dependency). Clamp STRICTLY
    // above the older bank's rank (+1 ~= +1us, harmless pessimism): with a
    // strictly increasing rank the selector orders same-process slices by
    // rank alone, with no reliance on the seq tie-break -- consecutive
    // grants of one process can be separated by arbitrarily many foreign
    // RANK_SETs, which could carry seq past its wrap window.
    val same_ppn = (0 until rank_bank_entries).map(i =>
      bank_valid(i) && bank_ppn(i) === rank_key)
    val same_ppn_inf = (0 until rank_bank_entries).map(i =>
      same_ppn(i) && bank_inf(i)).reduce(_ || _)
    val clamped_rank = (0 until rank_bank_entries).foldLeft(set_rank) { (acc, i) =>
      Mux(same_ppn(i) && !bank_inf(i) && rankLt(acc, bank_rank(i) + 1.U),
        bank_rank(i) + 1.U, acc)
    }
    when (bank_in_range && bank_free) {
      bank_valid(set_bank) := true.B
      bank_open(set_bank) := true.B
      bank_ppn(set_bank) := rank_key
      bank_rank(set_bank) := clamped_rank
      bank_inf(set_bank) := (set_rank === RANK_INF) || same_ppn_inf
      bank_seq(set_bank) := bank_seq_ctr
      bank_seq_ctr := bank_seq_ctr + 1.U
      // Routing handover: this bank becomes the ppn's current routing target;
      // any other same-ppn bank (the just-closed predecessor) stops being
      // one. Same-cycle write order makes the handover atomic, and the
      // last-connect below wins over the loop for set_bank itself.
      for (i <- 0 until rank_bank_entries) {
        when (same_ppn(i)) { bank_current(i) := false.B }
        // Hold rides the same handover: the chain's hold moves to the bank it
        // is now issuing from, keeping "at most one hold per ppn" true even
        // though a chain does NOT stay on one bank (the kernel prefers its
        // previous bank but falls back to first-free, and with SATPSER=0 one
        // process can have two banks open at once).
        when (same_ppn(i)) { bank_hold(i) := false.B }
      }
      bank_current(set_bank) := true.B
      bank_hold(set_bank) := set_hold
      // Re-arm the service-time stamp: the next fetch on this bank is the
      // start of a NEW slice. Without this the stale flag would suppress the
      // stamp and the slice would be measured from its predecessor's start.
      bank_started(set_bank) := false.B
      // Stamp eligibility in the HW time base at the sync point (= this
      // command's arrival), and set the registered flag DETERMINISTICALLY in
      // the same cycle (last-connect wins over the per-cycle update): delta 0
      // is eligible from the accept cycle on -- keeping the legacy path
      // cycle-identical to pre-PIEO (C4) with no 1-cycle stale-garbage
      // window -- and delta > 0 starts ineligible, which is exactly right
      // (now + delta > now).
      bank_elig(set_bank) := now_us + Cat(0.U(6.W), set_elig_delta)
      bank_strict(set_bank) := set_strict
      elig_ok(set_bank) := set_elig_delta === 0.U
    }.otherwise {
      rank_err := true.B
      rank_err_bank := set_bank
      rank_err_reason := Mux(bank_in_range, 1.U, 3.U)
    }
  }

  // RANK_CTL: rs2 = { quota[27:16] | bank_id[7:4] | op[1:0] }. S-mode only.
  //   op 1 = ABORT bank_id (dead-producer reclaim)
  //   op 2 = SET_QUOTA: rank_quota := quota (bank_id ignored). Runtime knob
  //          for the per-chain quota so slice-size experiments don't need a
  //          bitstream respin. HW rejects only quota == 0 (certainly fatal);
  //          the REAL contract is SW's: quota must cover a whole slice's
  //          frontend command count (GEMMINI_SLICE_LIMIT + tail slack) --
  //          ANY smaller value can recreate the chain-full -> io.cmd.ready
  //          low -> uninterruptible RoCC stall freeze (the dualq SLICE_LIMIT
  //          sizing incident). Enforce the floor in the kernel wrapper.
  when (io.cmd.fire && io_cmd_is_rank_ctl) {
    val ctl_bank_raw = io.cmd.bits.rs2(7, 4)
    val ctl_bank = ctl_bank_raw(2, 0)
    val ctl_op = io.cmd.bits.rs2(1, 0)
    val ctl_quota = io.cmd.bits.rs2(27, 16)
    when (io_cmd_priv_s && ctl_op === 1.U && ctl_bank_raw < rank_bank_entries.U) {
      // Aborting an invalid bank is a harmless no-op (idempotent cleanup).
      bank_open(ctl_bank) := false.B
      bank_aborting(ctl_bank) := bank_valid(ctl_bank)
      bank_current(ctl_bank) := false.B
      // Backstop, not the normal path: a job that ends normally has already
      // dropped its hold on the final COMPLETE. ABORT still carries one when
      // the chain died without that COMPLETE (kill / error exit / parent
      // cleanup), and a leaked hold would keep deferred banks parked until
      // their elig delta expires.
      bank_hold(ctl_bank) := false.B
      bank_started(ctl_bank) := false.B
    }.elsewhen (io_cmd_priv_s && ctl_op === 2.U && ctl_quota =/= 0.U) {
      rank_quota := ctl_quota
    }.elsewhen (io_cmd_priv_s && ctl_op === 3.U) {
      // op 3 = SET_ELIG (2026-08-13): re-stamp eligibility of a bank that is
      // ALREADY open. Motivation: a sporadic RT's arrival cannot be predicted,
      // so the frame-clock gate (which stamps at grant time) does not cover it;
      // by the time the RT declares, the BE slices it must not wait behind are
      // already enqueued and RANK_SET is busy-rejected for them.
      //
      // Deliberately NOT a RANK_SET: this writes ONLY the eligibility pair
      // (+strict). Bank identity -- valid/open/ppn/rank/seq/current/inf -- is
      // untouched, so command routing and program order are unaffected. That
      // is the whole point: reusing RANK_SET here would re-run the current
      // handover and re-issue bank_seq, which is exactly the 2026-08-10
      // mis-routing failure mode.
      //
      // Monotonicity: this is a second path that drives elig_ok false, which
      // the sticky-update argument above relies on being rare and paired with
      // a fresh stamp. Both hold -- the stamp is rewritten in the same cycle
      // (last-connect wins over the per-cycle update, same as RANK_SET), so
      // eligibility stays monotone *per stamp* and the 36-min wrap guard is
      // unaffected. A slice already IN SERVICE is not preempted (eligibility
      // is a selection-time gate); the delay applies from the next boundary.
      //
      // A stale target (the bank completed between the kernel's decision and
      // this command) is a benign RACE, not a protocol violation: silently
      // ignored rather than raising rank_err, whose zero-count is a hygiene
      // signal for the routing bugs it was built to catch.
      when (ctl_bank_raw < rank_bank_entries.U && bank_valid(ctl_bank) &&
            bank_open(ctl_bank) && !bank_aborting(ctl_bank)) {
        bank_elig(ctl_bank) := now_us + io.cmd.bits.rs2(62, 36)
        elig_ok(ctl_bank) := io.cmd.bits.rs2(62, 36) === 0.U
        bank_strict(ctl_bank) := io.cmd.bits.rs2(63)
      }
    }.otherwise {
      rank_err := true.B
      rank_err_bank := ctl_bank
      rank_err_reason := 2.U
    }
  }

  val pool_entries = 2048
  val ptr_w = log2Up(pool_entries)
  val nchains = rank_bank_entries + 1
  val default_ch = rank_bank_entries              // chain 8 = default/unranked

  val pool_data = Mem(pool_entries, new GemminiCmd(reservation_station_entries))
  // data and next are SEPARATE memories so an enqueue's entry-write and
  // tail-link are two independent single-port writes (no multiporting).
  val pool_next = Mem(pool_entries, UInt(ptr_w.W))
  // Free list: FIFO of recycled indices + a bump allocator (init_ptr) for
  // never-used ones, which avoids a 2048-cycle reset init sweep.
  val free_q = Mem(pool_entries, UInt(ptr_w.W))
  val free_head = RegInit(0.U(ptr_w.W))
  val free_tail = RegInit(0.U(ptr_w.W))
  val free_count = RegInit(0.U((ptr_w + 1).W))
  val init_ptr = RegInit(0.U((ptr_w + 1).W))
  val pool_used = init_ptr - free_count
  val pool_full = pool_used === pool_entries.U

  val ch_head = Reg(Vec(nchains, UInt(ptr_w.W)))
  val ch_tail = Reg(Vec(nchains, UInt(ptr_w.W)))
  val ch_count = RegInit(VecInit(Seq.fill(nchains)(0.U((ptr_w + 1).W))))

  val alloc_idx = Mux(free_count =/= 0.U, free_q(free_head), init_ptr(ptr_w - 1, 0))

  // Enqueue routing: bind to the ppn's CURRENT bank (the most recently
  // accepted same-ppn RANK_SET -- see bank_current). Program order on a
  // single hart delivers a slice's commands+tail before the next RANK_SET,
  // so current is exact; tail commands arriving between COMPLETE and the
  // next RANK_SET still see their own closed bank as current. This replaces
  // the newest-seq match: seqOlder is wrap-safe only within a 128-grant
  // window, and a same-ppn descriptor staled past it (deep BE stall under
  // RT churn) won "newest" and swallowed the next slice's whole stream
  // (ROOTCAUSE_bankroute_seed_seqwrap_2026-08-10; runs A/B/C gaps
  // 152/165/130). seq now serves only the selector tie-break, whose
  // program-order backstop is the same-ppn rank clamp. At most one bank per
  // ppn is current by construction, so the match vector is one-hot.
  val enq_bank_match = (0 until rank_bank_entries).map(i =>
    bank_valid(i) && !bank_aborting(i) && bank_current(i) &&
      bank_ppn(i) === io.cmd.bits.satp.ppn)
  val enq_bank_hit = enq_bank_match.reduce(_ || _)
  val enq_ch = Mux(enq_bank_hit, OHToUInt(VecInit(enq_bank_match).asUInt), default_ch.U(4.W))
  // Per-chain quota. (2026-08-08) The reset value is now pool_entries, i.e. the
  // gate is effectively disabled and the shared pool is the only structural
  // bound -- slice length is governed by the kernel's TIME budget B, not by a
  // command count. Restore a count bound at runtime with RANK_CTL SET_QUOTA
  // (no respin). See the rank_bank_depth comment for the blast-radius tradeoff.
  val enq_quota_ok = !enq_bank_hit || ch_count(enq_ch) < rank_quota
  val enq_ready = !pool_full && enq_quota_ok
  val enq_fire = io.cmd.valid && !io_cmd_bypass && enq_ready
  when (enq_fire && enq_bank_hit && io.cmd.bits.inst.funct === COMPLETE_CMD) {
    // COMPLETE closes the slice: the bank stays a routing target for
    // boundary-neutral tail commands, but RANK_SET may now reuse it.
    bank_open(enq_ch(2, 0)) := false.B
    // rs1[0] = RELEASE (2026-08-14). Both operands were hard-zero on this
    // command, so no field had to be narrowed and an old binary sends 0 =
    // "keep holding" = pre-hold behaviour. The app is the right issuer: it
    // alone knows whether more commands follow, which is the C3 gap HW cannot
    // resolve. Note this is a DECLARATION, not a report -- an app that is
    // genuinely done may still withhold the bit to keep deferred banks parked.
    //
    // Guarded on bank_hold even though the write is already bank-local
    // (enq_ch is this ppn's current routing target, so no process can name a
    // foreign bank): the guard makes a release from a non-holder an explicit
    // no-op. That matters because release is issued MID-JOB as well -- an app
    // handing the NPU over across a VPU stage releases per stage -- and
    // because every app emits the bit regardless of whether the kernel made
    // it a holder.
    when (io.cmd.bits.rs1(0) && bank_hold(enq_ch(2, 0))) {
      bank_hold(enq_ch(2, 0)) := false.B
    }
  }

  // IRQ_STATUS needs room in its response staging queue (assigned in the IRQ
  // block below); the other bypass commands are always accepted.
  val irqstat_can_accept = Wire(Bool())
  io.cmd.ready := Mux(io_cmd_is_irqstat, irqstat_can_accept,
    Mux(io_cmd_bypass, true.B, enq_ready))

  //============================================================================
  // Boundary selector (generalizes the dualq boundary arbiter). Bank switches
  // happen ONLY right after a COMPLETE_CMD is fetched: a slice's trailing
  // COMPLETE is its end-of-slice marker, and switching anywhere else would
  // let another slice clobber the CONFIG registers a half-fetched slice still
  // depends on (C1). Mid-slice with an empty active bank the selector WAITS
  // -- even if other banks have work (issue-residual, same as dualq); the
  // escape hatch for a DEAD producer is RANK_CTL ABORT.
  //
  // Selection = minimum over candidate keys {class, rank, seq}:
  //   class 0 = finite rank (wrap-safe compare, tie -> older seq)
  //   class 1 = BE (rank sentinel; FIFO by seq among themselves)
  //   class 2 = default queue (legacy/unranked -- served when nothing ranked)
  //   class 3 = soft-ineligible (PIEO): a non-strict bank whose eligible time
  //             has not arrived sorts after EVERYTHING, so a depleted CBS
  //             server gets only otherwise-idle time. Among themselves,
  //             class-3 banks serve FIFO by seq (policy: depleted servers in
  //             arrival order -- rank resumes mattering once eligible). A
  //             STRICT ineligible bank is not a candidate at all (filtered
  //             at c.valid) -- the NPU idles rather than serve it early
  //             (true shaping). The ineligible->eligible transition
  //             re-classes the bank on the next boundary evaluation; a slice
  //             already in service is never affected (selection-time gate
  //             only).
  // The min-reduction is combinational but lands in a register
  // (best_bank_reg); the fetch path consumes only the registered copy, so no
  // comparator sits in the fetch critical path. The one-cycle staleness can
  // at worst delay/mis-pick one boundary decision right after a descriptor
  // change -- an ordering pessimism, never a correctness issue (the fetch
  // itself checks the selected queue's deq.valid).
  //============================================================================
  class RankCand extends Bundle {
    val valid = Bool()
    val cls = UInt(2.W)
    val rank = UInt(32.W)
    val seq = UInt(8.W)
    val idx = UInt(4.W)
  }
  def candMin(a: RankCand, b: RankCand): RankCand = {
    val a_wins = a.valid && (!b.valid ||
      (a.cls < b.cls) ||
      (a.cls === b.cls && a.cls === 0.U && a.rank =/= b.rank && rankLt(a.rank, b.rank)) ||
      (a.cls === b.cls && (a.cls =/= 0.U || a.rank === b.rank) && seqOlder(a.seq, b.seq)))
    Mux(a_wins, a, b)
  }
  val bank_cands = (0 until rank_bank_entries).map { i =>
    val c = Wire(new RankCand)
    // HOLD gate (2026-08-14). A deferred-but-soft bank (ineligible,
    // non-strict) is class-3 backfill: it runs whenever nothing else is
    // ready. That is exactly what made soft deferral useless for gating --
    // "nothing is ready" also describes the ISSUE GAP between two slices of a
    // live chain, so background work slipped into every gap. hold_any closes
    // precisely that gap while keeping soft's virtue: no hold, no cost, so
    // genuinely idle time is still absorbed (strict pays that cost by idling
    // the array outright).
    //
    // Scope is deliberately narrow -- only DEFERRED banks consult it. An
    // eligible bank (ordinary background work that was never pushed) ignores
    // hold entirely, so a long-lived holder cannot starve the CBS floor. And
    // the elig delta remains the upper bound: whichever comes first, "the
    // holders are gone" or "the window expired", frees the bank. Nothing here
    // writes state; parking is a CONDITION, not a mode to enter and leave, so
    // there is no release command, no re-stamp, and nothing to leak.
    val soft_held = !elig_ok(i) && !bank_strict(i) && hold_any
    c.valid := ch_count(i) =/= 0.U && !bank_aborting(i) &&
      (elig_ok(i) || !bank_strict(i)) && !soft_held
    c.cls := Mux(!elig_ok(i), 3.U, Mux(bank_inf(i), 1.U, 0.U))
    c.rank := bank_rank(i)
    c.seq := bank_seq(i)
    c.idx := i.U
    c
  }
  val default_cand = Wire(new RankCand)
  default_cand.valid := ch_count(default_ch) =/= 0.U
  default_cand.cls := 2.U
  default_cand.rank := 0.U
  default_cand.seq := 0.U
  default_cand.idx := BANK_DEFAULT

  val best_cand = (bank_cands :+ default_cand).reduce(candMin)
  val best_bank_reg = RegNext(best_cand.idx, BANK_DEFAULT)
  val best_valid_reg = RegNext(best_cand.valid, false.B)

  val arb_active_bank = RegInit(BANK_DEFAULT)
  val arb_at_boundary = RegInit(true.B)
  // An aborted active bank behaves as an immediate boundary: its producer is
  // dead, no COMPLETE is coming, and the SW slice-resume contract (full
  // re-config) absorbs the half-fetched slice's CONFIG state. This is the
  // release half of RANK_CTL ABORT.
  val arb_active_is_bank = arb_active_bank =/= BANK_DEFAULT
  val arb_active_aborting = arb_active_is_bank && bank_aborting(arb_active_bank(2, 0))
  val arb_boundary_eff = arb_at_boundary || arb_active_aborting
  val arb_sel_valid = Mux(arb_boundary_eff, best_valid_reg, true.B)
  val arb_sel_bank = Mux(arb_boundary_eff, best_bank_reg, arb_active_bank)
  val arb_sel_is_default = arb_sel_bank === BANK_DEFAULT
  // Guard against the one-cycle best_bank_reg staleness right after an abort:
  // never fetch from an aborting bank (its entries are drained-and-discarded
  // below, and issuing part of a dead slice would relock the boundary).
  val arb_sel_aborting = !arb_sel_is_default && bank_aborting(arb_sel_bank(2, 0))

  val raw_cmd = Wire(Decoupled(new GemminiCmd(reservation_station_entries)))
  val sel_ch = Mux(arb_sel_is_default, default_ch.U(4.W), Cat(0.U(1.W), arb_sel_bank(2, 0)))
  val sel_head = ch_head(sel_ch)
  raw_cmd.valid := arb_sel_valid && !arb_sel_aborting && ch_count(sel_ch) =/= 0.U
  // Fetch path = an 11b pointer mux, then ONE pool read -- narrower than the
  // banked variant's 9:1 x ~213b data mux.
  raw_cmd.bits := pool_data(sel_head)

  val deq_fire = raw_cmd.fire
  when (deq_fire) {
    // Pointer chase; reads garbage when the chain empties, which ch_count===0
    // masks (and the enqueue commit below overrides on a same-cycle refill).
    ch_head(sel_ch) := pool_next(sel_head)
  }

  // Abort drain: reclaim ONE entry per cycle, discarding it (issuing part of
  // a dead slice would relock the boundary). Shares the free-list push port
  // with the dequeue path, so it steps only on non-fire cycles.
  val walk_pending = bank_aborting.asUInt.orR
  val walk_ch = PriorityEncoder(bank_aborting)
  val walk_pop = walk_pending && !deq_fire && ch_count(walk_ch) =/= 0.U
  when (walk_pop) { ch_head(walk_ch) := pool_next(ch_head(walk_ch)) }
  when (walk_pending && !deq_fire && ch_count(walk_ch) === 0.U) {
    bank_aborting(walk_ch) := false.B   // drain done: descriptor reusable
    bank_valid(walk_ch) := false.B
  }

  // Free-list bookkeeping. Push sources (dequeue, abort walk) are exclusive
  // by construction; pop happens on allocation (enqueue).
  val free_push_valid = deq_fire || walk_pop
  val free_push_idx = Mux(deq_fire, sel_head, ch_head(walk_ch))
  when (free_push_valid) {
    free_q(free_tail) := free_push_idx
    free_tail := free_tail + 1.U
  }
  val free_pop = enq_fire && free_count =/= 0.U
  when (enq_fire && free_count === 0.U) { init_ptr := init_ptr + 1.U }
  when (free_pop) { free_head := free_head + 1.U }
  when (free_push_valid =/= free_pop) {
    free_count := Mux(free_push_valid, free_count + 1.U, free_count - 1.U)
  }

  // Enqueue commit. Placed AFTER the pop logic on purpose: when a chain's
  // last entry is popped in the same cycle a new one arrives, this head-write
  // must win over the pop's (then-meaningless) pointer chase.
  when (enq_fire) {
    val e = Wire(new GemminiCmd(reservation_station_entries))
    e.cmd := io.cmd.bits
    e.rob_id := DontCare
    e.from_conv_fsm := false.B
    e.from_matmul_fsm := false.B
    e.from_gemv_fsm := false.B
    e.bank_id := Mux(enq_bank_hit, Cat(0.U(1.W), enq_ch(2, 0)), BANK_DEFAULT)
    pool_data(alloc_idx) := e
    val deq_same = deq_fire && sel_ch === enq_ch
    val remain = ch_count(enq_ch) - deq_same.asUInt
    when (remain =/= 0.U) {
      pool_next(ch_tail(enq_ch)) := alloc_idx   // link behind the current tail
    }.otherwise {
      ch_head(enq_ch) := alloc_idx              // chain (re)starts here
    }
    ch_tail(enq_ch) := alloc_idx
  }

  // Chain occupancy: one counter writer per chain and cycle (enqueue and
  // dequeue/walk hitting the same chain in one cycle net to zero).
  for (c <- 0 until nchains) {
    val inc = enq_fire && enq_ch === c.U
    val dec = (deq_fire && sel_ch === c.U) || (walk_pop && walk_ch === c.U)
    when (inc =/= dec) {
      ch_count(c) := Mux(inc, ch_count(c) + 1.U, ch_count(c) - 1.U)
    }
  }
  // Pool conservation: every allocated entry belongs to exactly one chain --
  // catches free-list leaks / double-frees on the spot (sim assert; on FPGA
  // the same compare arms a fetch-and-clear sticky reported via IRQ_STATUS).
  val pool_conservation_ok = ch_count.reduce(_ +& _) === pool_used
  assert(pool_conservation_ok,
    "rank pool leak: chain occupancy != allocated entries")

  val arb_funct = raw_cmd.bits.cmd.inst.funct
  // FENCE is boundary-neutral (2026-08-01): the op-level SW idiom is
  // [.., COMPLETE, FENCE] -- a trailing drain fence AFTER the slice-final
  // COMPLETE. If FENCE consumed the boundary, every process's fetch stream
  // would end mid-"slice" and lock the selector onto a bank that gets no
  // further traffic. FENCE touches no CONFIG state and its RS-side ordering
  // semantics are fetch-order-independent, so releasing the boundary after it
  // clobbers nothing. COUNTER/FLUSH/CLKGATE: standalone commands that may
  // legally appear outside a slice must not consume the boundary either.
  val arb_boundary_neutral =
    arb_funct === COUNTER_OP || arb_funct === FLUSH_CMD || arb_funct === CLKGATE_EN ||
    arb_funct === FENCE_CMD
  when (raw_cmd.fire) {
    arb_active_bank := arb_sel_bank
    arb_at_boundary := (arb_funct === COMPLETE_CMD) || (arb_boundary_eff && arb_boundary_neutral)
  }

  val max_lds = reservation_station_entries_ld
  val max_exs = reservation_station_entries_ex
  val max_sts = reservation_station_entries_st

  val (conv_cmd, loop_conv_unroller_busy) = withClock (gated_clock) { LoopConv(raw_cmd, reservation_station.io.conv_ld_completed, reservation_station.io.conv_st_completed, reservation_station.io.conv_ex_completed,
    meshRows*tileRows, coreMaxAddrBits, reservation_station_entries, max_lds, max_exs, max_sts, sp_banks * sp_bank_entries, acc_banks * acc_bank_entries,
    inputType.getWidth, accType.getWidth, dma_maxbytes,
    new ConfigMvinRs1(mvin_scale_t_bits, block_stride_bits, pixel_repeats_bits), new MvinRs2(mvin_rows_bits, mvin_cols_bits, local_addr_t),
    new ConfigMvoutRs2(acc_scale_t_bits, 32), new MvoutRs2(mvout_rows_bits, mvout_cols_bits, local_addr_t),
    new ConfigExRs1(acc_scale_t_bits), new PreloadRs(mvin_rows_bits, mvin_cols_bits, local_addr_t),
    new PreloadRs(mvout_rows_bits, mvout_cols_bits, local_addr_t),
    new ComputeRs(mvin_rows_bits, mvin_cols_bits, local_addr_t), new ComputeRs(mvin_rows_bits, mvin_cols_bits, local_addr_t),
    has_training_convs, has_max_pool, has_first_layer_optimizations, has_dw_convs) }

  // val (gemv_loop_cmd, gemv_loop_matmul_unroller_busy) = withClock (gated_clock) { GemvLoopMatmul(conv_cmd, reservation_station.io.gemv_ld_completed, reservation_station.io.gemv_st_completed, reservation_station.io.gemv_ex_completed,
  //   meshRows*tileRows, coreMaxAddrBits, reservation_station_entries, max_lds, max_exs, max_sts, sp_banks , sp_bank_entries, acc_banks, acc_bank_entries,
  //   inputType.getWidth, accType.getWidth, dma_maxbytes, new MvinRs2(mvin_rows_bits, mvin_cols_bits, local_addr_t),
  //   new PreloadRs(mvin_rows_bits, mvin_cols_bits, local_addr_t), new PreloadRs(mvout_rows_bits, mvout_cols_bits, local_addr_t),
  //   new ComputeRs(mvin_rows_bits, mvin_cols_bits, local_addr_t), new ComputeRs(mvin_rows_bits, mvin_cols_bits, local_addr_t),
  //   new MvoutRs2(mvout_rows_bits, mvout_cols_bits, local_addr_t)) }


  val (loop_cmd, loop_matmul_unroller_busy) = withClock (gated_clock) { LoopMatmul(conv_cmd, reservation_station.io.matmul_ld_completed, reservation_station.io.matmul_st_completed, reservation_station.io.matmul_ex_completed,
    meshRows*tileRows, coreMaxAddrBits, reservation_station_entries, max_lds, max_exs, max_sts, sp_banks * sp_bank_entries, acc_banks * acc_bank_entries,
    inputType.getWidth, accType.getWidth, dma_maxbytes, new MvinRs2(mvin_rows_bits, mvin_cols_bits, local_addr_t),
    new PreloadRs(mvin_rows_bits, mvin_cols_bits, local_addr_t), new PreloadRs(mvout_rows_bits, mvout_cols_bits, local_addr_t),
    new ComputeRs(mvin_rows_bits, mvin_cols_bits, local_addr_t), new ComputeRs(mvin_rows_bits, mvin_cols_bits, local_addr_t),
    new MvoutRs2(mvout_rows_bits, mvout_cols_bits, local_addr_t)) }

  val unrolled_cmd = Queue(loop_cmd)
  unrolled_cmd.ready := false.B
  counters.io.event_io.connectEventSignal(CounterEvent.LOOP_MATMUL_ACTIVE_CYCLES, loop_matmul_unroller_busy)

  // Wire up controllers to ROB
  reservation_station.io.alloc.valid := false.B
  reservation_station.io.alloc.bits := unrolled_cmd.bits

  /*
  //-------------------------------------------------------------------------
  // finish muxing control signals to rob (risc) or tiler (cisc)
  when (raw_cmd.valid && is_cisc_funct && !rob.io.busy) {
    is_cisc_mode       := true.B
    raw_cisc_cmd.valid := true.B
    raw_cmd.ready      := raw_cisc_cmd.ready
  }
  .elsewhen (raw_cmd.valid && !is_cisc_funct && !tiler.io.busy) {
    is_cisc_mode       := false.B
    raw_risc_cmd.valid := true.B
    raw_cmd.ready      := raw_risc_cmd.ready
  }
  */

  //=========================================================================
  // Controllers
  //=========================================================================
  val load_controller = withClock (gated_clock) { Module(new LoadController(outer.config, coreMaxAddrBits, local_addr_t)) }
  val store_controller = withClock (gated_clock) { Module(new StoreController(outer.config, coreMaxAddrBits, local_addr_t)) }
  val ex_controller = withClock (gated_clock) { Module(new ExecuteController(xLen, tagWidth, outer.config)) }

  counters.io.event_io.collect(load_controller.io.counter)
  counters.io.event_io.collect(store_controller.io.counter)
  counters.io.event_io.collect(ex_controller.io.counter)

  /*
  tiler.io.issue.load.ready := false.B
  tiler.io.issue.store.ready := false.B
  tiler.io.issue.exec.ready := false.B
  */

  reservation_station.io.issue.ld.ready := false.B
  reservation_station.io.issue.st.ready := false.B
  reservation_station.io.issue.ex.ready := false.B

  /*
  when (is_cisc_mode) {
    load_controller.io.cmd  <> tiler.io.issue.load
    store_controller.io.cmd <> tiler.io.issue.store
    ex_controller.io.cmd  <> tiler.io.issue.exec
  }
  .otherwise {
    load_controller.io.cmd.valid := rob.io.issue.ld.valid
    rob.io.issue.ld.ready := load_controller.io.cmd.ready
    load_controller.io.cmd.bits.cmd := rob.io.issue.ld.cmd
    load_controller.io.cmd.bits.cmd.inst.funct := rob.io.issue.ld.cmd.inst.funct
    load_controller.io.cmd.bits.rob_id.push(rob.io.issue.ld.rob_id)

    store_controller.io.cmd.valid := rob.io.issue.st.valid
    rob.io.issue.st.ready := store_controller.io.cmd.ready
    store_controller.io.cmd.bits.cmd := rob.io.issue.st.cmd
    store_controller.io.cmd.bits.cmd.inst.funct := rob.io.issue.st.cmd.inst.funct
    store_controller.io.cmd.bits.rob_id.push(rob.io.issue.st.rob_id)

    ex_controller.io.cmd.valid := rob.io.issue.ex.valid
    rob.io.issue.ex.ready := ex_controller.io.cmd.ready
    ex_controller.io.cmd.bits.cmd := rob.io.issue.ex.cmd
    ex_controller.io.cmd.bits.cmd.inst.funct := rob.io.issue.ex.cmd.inst.funct
    ex_controller.io.cmd.bits.rob_id.push(rob.io.issue.ex.rob_id)
  }
  */

  load_controller.io.cmd.valid := reservation_station.io.issue.ld.valid
  reservation_station.io.issue.ld.ready := load_controller.io.cmd.ready
  load_controller.io.cmd.bits := reservation_station.io.issue.ld.cmd
  load_controller.io.cmd.bits.rob_id.push(reservation_station.io.issue.ld.rob_id)

  store_controller.io.cmd.valid := reservation_station.io.issue.st.valid
  reservation_station.io.issue.st.ready := store_controller.io.cmd.ready
  store_controller.io.cmd.bits := reservation_station.io.issue.st.cmd
  store_controller.io.cmd.bits.rob_id.push(reservation_station.io.issue.st.rob_id)

  ex_controller.io.cmd.valid := reservation_station.io.issue.ex.valid
  reservation_station.io.issue.ex.ready := ex_controller.io.cmd.ready
  ex_controller.io.cmd.bits := reservation_station.io.issue.ex.cmd
  ex_controller.io.cmd.bits.rob_id.push(reservation_station.io.issue.ex.rob_id)

  // Wire up scratchpad to controllers
  spad.module.io.dma.read <> load_controller.io.dma
  spad.module.io.dma.write <> store_controller.io.dma
  reservation_station.io.writer_busy := spad.module.io.write_busy
  ex_controller.io.srams.read <> spad.module.io.srams.read
  ex_controller.io.srams.write <> spad.module.io.srams.write
  spad.module.io.acc.read_req <> ex_controller.io.acc.read_req
  ex_controller.io.acc.read_resp <> spad.module.io.acc.read_resp
  ex_controller.io.acc.write <> spad.module.io.acc.write

  // Im2Col unit
  val im2col = withClock (gated_clock) { Module(new Im2Col(outer.config)) }

  // Wire up Im2col
  counters.io.event_io.collect(im2col.io.counter)
  // im2col.io.sram_reads <> spad.module.io.srams.read
  im2col.io.req <> ex_controller.io.im2col.req
  ex_controller.io.im2col.resp <> im2col.io.resp

  // Wire arbiter for ExecuteController and Im2Col scratchpad reads
  (ex_controller.io.srams.read, im2col.io.sram_reads, spad.module.io.srams.read).zipped.foreach { case (ex_read, im2col_read, spad_read) =>
    val req_arb = Module(new Arbiter(new ScratchpadReadReq(n=sp_bank_entries), 2))

    req_arb.io.in(0) <> ex_read.req
    req_arb.io.in(1) <> im2col_read.req

    spad_read.req <> req_arb.io.out

    // TODO if necessary, change how the responses are handled when fromIm2Col is added to spad read interface

    ex_read.resp.valid := spad_read.resp.valid
    im2col_read.resp.valid := spad_read.resp.valid

    ex_read.resp.bits := spad_read.resp.bits
    im2col_read.resp.bits := spad_read.resp.bits

    spad_read.resp.ready := ex_read.resp.ready  || im2col_read.resp.ready
  }

  // Wire up controllers to ROB
  reservation_station.io.alloc.valid := false.B
  // rob.io.alloc.bits := compressed_cmd.bits
  reservation_station.io.alloc.bits := unrolled_cmd.bits

  /*
  //=========================================================================
  // committed insn return path to frontends
  //=========================================================================

  //-------------------------------------------------------------------------
  // cisc
  tiler.io.completed.exec.valid := ex_controller.io.completed.valid
  tiler.io.completed.exec.bits := ex_controller.io.completed.bits

  tiler.io.completed.load <> load_controller.io.completed
  tiler.io.completed.store <> store_controller.io.completed

  // mux with cisc frontend arbiter
  tiler.io.completed.exec.valid  := ex_controller.io.completed.valid && is_cisc_mode
  tiler.io.completed.load.valid  := load_controller.io.completed.valid && is_cisc_mode
  tiler.io.completed.store.valid := store_controller.io.completed.valid && is_cisc_mode
  */

  //-------------------------------------------------------------------------
  // risc
  val reservation_station_completed_arb = Module(new Arbiter(UInt(log2Up(reservation_station_entries).W), 3))

  reservation_station_completed_arb.io.in(0).valid := ex_controller.io.completed.valid
  reservation_station_completed_arb.io.in(0).bits := ex_controller.io.completed.bits

  reservation_station_completed_arb.io.in(1) <> load_controller.io.completed
  reservation_station_completed_arb.io.in(2) <> store_controller.io.completed

  // mux with cisc frontend arbiter
  reservation_station_completed_arb.io.in(0).valid := ex_controller.io.completed.valid // && !is_cisc_mode
  reservation_station_completed_arb.io.in(1).valid := load_controller.io.completed.valid // && !is_cisc_mode
  reservation_station_completed_arb.io.in(2).valid := store_controller.io.completed.valid // && !is_cisc_mode

  reservation_station.io.completed.valid := reservation_station_completed_arb.io.out.valid
  reservation_station.io.completed.bits := reservation_station_completed_arb.io.out.bits
  reservation_station_completed_arb.io.out.ready := true.B

  // Wire up global RoCC signals
  // busy must look at the WHOLE pool, not the selector output: mid-slice a
  // deferred chain can hold work while raw_cmd.valid (selected chain only)
  // is low, and dropping busy then would break fence()/CLKGATE gating.
  io.busy := pool_used =/= 0.U || loop_conv_unroller_busy || loop_matmul_unroller_busy || reservation_station.io.busy || spad.module.io.busy || unrolled_cmd.valid || loop_cmd.valid || conv_cmd.valid

  //============================================================================
  // Per-bank IRQ accounting.
  //
  // With rank arbitration, completion order is not grant order AT ALL, so
  // FIFO-ring accounting (even per-tier) cannot attribute completions. Each
  // COMPLETE instead retires with the bank_id snapshotted at enqueue, and the
  // kernel -- which assigned the bank in RANK_SET -- maps bank -> model
  // directly, with no ordering assumption left.
  //
  // Per-bank counters are 4b saturating (2026-08-10 bundle: was 2b). The
  // kernel never reuses a bank before consuming its completion, so >1
  // pending per bank is already a protocol violation (asserted in sim) --
  // but the seqwrap misrouting incident showed the FPGA fallout of silent
  // saturation: completions crowded onto one bank evaporated past 3 and the
  // wedge became unrecoverable even after healing. 4b gives headroom 15 and
  // a sticky flag (below) makes any saturation observable on silicon.
  //
  // Default-queue COMPLETEs count in a legacy 8b counter (was 16b; measured
  // max in-flight is ~10). CLEAR_CMD with rs1[0]=0 (old normal) decrements
  // it; rs1[0]=1 (old urgent) is a no-op.
  //
  // ⚠ IRQ_STATUS response layout is REPACKED (see the Cat below) -- the
  // kernel ISR macros (rocc_irq_verRankq2.c NV_IRQ_*) must ship in the same
  // deployment as this bitstream; an old kernel on a new bitstream misreads
  // every field.
  //============================================================================
  val bank_irq_pending = RegInit(VecInit(Seq.fill(rank_bank_entries)(0.U(4.W))))
  val legacy_irq_pending = RegInit(0.U(8.W))
  // Fetch-and-clear stickies: saturation would-lose events and pool-leak
  // (chain occupancy != allocated entries -- the :597 assert, now visible on
  // FPGA). Both re-arm on the next occurrence after a read.
  val bank_sat_sticky = RegInit(false.B)
  val pool_leak_sticky = RegInit(false.B)
  val complete_cmd_fire = reservation_station.io.complete_cmd
  val complete_cmd_bank = reservation_station.io.complete_cmd_bank
  // Service-time capture. Start on the bank's first fetch (not on RANK_SET --
  // that instant includes however long the bank waited to be selected, which
  // is exactly the queueing term we are trying to exclude), stop when the
  // chain drains. Only the last completion is retained: completions are
  // consumed one at a time by the ISR, which reads IRQ_STATUS on each, and a
  // per-bank readout would need its own command for a value the ISR already
  // has a natural moment to collect.
  for (i <- 0 until rank_bank_entries) {
    when (deq_fire && sel_ch === i.U && !bank_started(i)) {
      bank_start_cyc(i) := now_ctr(31, 0)
      bank_started(i) := true.B
    }
    // Guarded on bank_started: a completion with no recorded start (bank
    // aborted and re-granted mid-flight) would otherwise publish garbage.
    when (complete_cmd_fire && complete_cmd_bank === i.U && bank_started(i)) {
      last_svc_cyc := now_ctr(31, 0) - bank_start_cyc(i)
      bank_started(i) := false.B
    }
  }

  val clear_cmd_fire = io.cmd.fire && io_cmd_is_clear
  val clear_is_legacy = !io.cmd.bits.rs1(0)
  val irqstat_fire = io.cmd.fire && io_cmd_is_irqstat

  {
    val inc = complete_cmd_fire && complete_cmd_bank === BANK_DEFAULT
    // CLEAR only decrements a nonzero counter (spurious-CLEAR protection: a
    // same-cycle COMPLETE must not be swallowed by a CLEAR that found
    // nothing pending).
    val dec = clear_cmd_fire && clear_is_legacy && legacy_irq_pending =/= 0.U
    val saturated = legacy_irq_pending === ((1 << 8) - 1).U
    when (irqstat_fire) {
      legacy_irq_pending := Mux(inc, 1.U, 0.U)
    }.elsewhen (inc && !dec && !saturated) {
      legacy_irq_pending := legacy_irq_pending + 1.U
    }.elsewhen (dec && !inc) {
      legacy_irq_pending := legacy_irq_pending - 1.U
    }
    // A wrapped counter would silently drop io.interrupt with completions
    // still unreported; saturate instead and flag it.
    assert(!(inc && !dec && saturated), "legacy irq_pending saturated - COMPLETE would be lost")
  }

  for (i <- 0 until rank_bank_entries) {
    val inc = complete_cmd_fire && complete_cmd_bank === i.U
    val saturated = bank_irq_pending(i) === 15.U
    when (irqstat_fire) {
      bank_irq_pending(i) := Mux(inc, 1.U, 0.U)
    }.elsewhen (inc && !saturated) {
      bank_irq_pending(i) := bank_irq_pending(i) + 1.U
    }
    when (inc && saturated) { bank_sat_sticky := true.B }
    assert(!(inc && saturated), "bank irq_pending saturated - kernel reused a bank before consuming its completion")
  }

  when (!pool_conservation_ok) { pool_leak_sticky := true.B }

  when (irqstat_fire) {
    rank_err := false.B
    rank_err_bank := 0.U
    rank_err_reason := 0.U
    bank_sat_sticky := false.B
    pool_leak_sticky := false.B
  }

  // IRQ_STATUS response staging. io.cmd.ready for IRQ_STATUS is gated on this
  // queue having room, so a response can never be dropped.
  val irqstat_resp_q = Module(new Queue(new RoCCResponse, 1))
  irqstat_can_accept := irqstat_resp_q.io.enq.ready
  irqstat_resp_q.io.enq.valid := irqstat_fire
  irqstat_resp_q.io.enq.bits.rd := io.cmd.bits.inst.rd
  // Repacked layout (2026-08-10 bundle -- kernel NV_IRQ_* macros must match):
  // { rank_err[63] | rank_err_bank[62:60] | rank_err_reason[59:58] |
  //   bank_sat_sticky[57] | pool_leak_sticky[56] |
  //   bank_cnt 4b x 8 [55:24] (bank 0 at [27:24]) |
  //   legacy[23:16] | svc_cyc64[15:0] }
  // [15:0] (2026-08-15, was reserved zero): service cycles of the LAST
  // completed slice in 64-cycle units, saturating. Raw cycles would overflow
  // 16 bits on any real slice; 64-cycle granularity spans ~4.2M cycles, far
  // beyond a slice, and the quantization is orders of magnitude below the
  // spread the predictor already absorbs. Zero until the first completion, so
  // an old kernel that masks the field off is unaffected.
  val svc_scaled = last_svc_cyc >> 6
  val svc_field = Mux(svc_scaled > 65535.U, 65535.U(16.W), svc_scaled(15, 0))
  irqstat_resp_q.io.enq.bits.data := Cat(rank_err, rank_err_bank, rank_err_reason,
    bank_sat_sticky, pool_leak_sticky, bank_irq_pending.asUInt, legacy_irq_pending, svc_field)

  val resp_arb = Module(new Arbiter(new RoCCResponse, 2))
  resp_arb.io.in(0) <> irqstat_resp_q.io.deq   // ISR latency > counter reads
  resp_arb.io.in(1) <> counters.io.out
  io.resp <> resp_arb.io.out

  io.interrupt := legacy_irq_pending =/= 0.U || bank_irq_pending.map(_ =/= 0.U).reduce(_ || _)
  //original interrupt code
  // io.interrupt := tlb.io.exp.map(_.interrupt).reduce(_ || _)

  // assert(!io.interrupt, "Interrupt handlers have not been written yet")

  // Cycle counters
  val incr_ld_cycles = load_controller.io.busy && !store_controller.io.busy && !ex_controller.io.busy
  val incr_st_cycles = !load_controller.io.busy && store_controller.io.busy && !ex_controller.io.busy
  val incr_ex_cycles = !load_controller.io.busy && !store_controller.io.busy && ex_controller.io.busy

  val incr_ld_st_cycles = load_controller.io.busy && store_controller.io.busy && !ex_controller.io.busy
  val incr_ld_ex_cycles = load_controller.io.busy && !store_controller.io.busy && ex_controller.io.busy
  val incr_st_ex_cycles = !load_controller.io.busy && store_controller.io.busy && ex_controller.io.busy

  val incr_ld_st_ex_cycles = load_controller.io.busy && store_controller.io.busy && ex_controller.io.busy

  counters.io.event_io.connectEventSignal(CounterEvent.MAIN_LD_CYCLES, incr_ld_cycles)
  counters.io.event_io.connectEventSignal(CounterEvent.MAIN_ST_CYCLES, incr_st_cycles)
  counters.io.event_io.connectEventSignal(CounterEvent.MAIN_EX_CYCLES, incr_ex_cycles)
  counters.io.event_io.connectEventSignal(CounterEvent.MAIN_LD_ST_CYCLES, incr_ld_st_cycles)
  counters.io.event_io.connectEventSignal(CounterEvent.MAIN_LD_EX_CYCLES, incr_ld_ex_cycles)
  counters.io.event_io.connectEventSignal(CounterEvent.MAIN_ST_EX_CYCLES, incr_st_ex_cycles)
  counters.io.event_io.connectEventSignal(CounterEvent.MAIN_LD_ST_EX_CYCLES, incr_ld_st_ex_cycles)

  // Issue commands to controllers
  // TODO we combinationally couple cmd.ready and cmd.valid signals here
  // when (compressed_cmd.valid) {
  when (unrolled_cmd.valid) {
    // val config_cmd_type = cmd.bits.rs1(1,0) // TODO magic numbers

    //val funct = unrolled_cmd.bits.inst.funct
    val risc_funct = unrolled_cmd.bits.cmd.inst.funct

    val is_flush = risc_funct === FLUSH_CMD
    val is_counter_op = risc_funct === COUNTER_OP
    val is_clock_gate_en = risc_funct === CLKGATE_EN

    /*
    val is_load = (funct === LOAD_CMD) || (funct === CONFIG_CMD && config_cmd_type === CONFIG_LOAD)
    val is_store = (funct === STORE_CMD) || (funct === CONFIG_CMD && config_cmd_type === CONFIG_STORE) ||
      (funct === CONFIG_PWL)   // PWL coefficient writes are handled by StoreController
    val is_ex = (funct === COMPUTE_AND_FLIP_CMD || funct === COMPUTE_AND_STAY_CMD || funct === PRELOAD_CMD) ||
    (funct === CONFIG_CMD && config_cmd_type === CONFIG_EX)
    */

    when (is_flush) {
      val skip = unrolled_cmd.bits.cmd.rs1(0)
      tlb.io.exp.foreach(_.flush_skip := skip)
      tlb.io.exp.foreach(_.flush_retry := !skip)

      unrolled_cmd.ready := true.B // TODO should we wait for an acknowledgement from the TLB?
    }

    .elsewhen (is_counter_op) {
      // If this is a counter access/configuration command, execute immediately
      counters.io.in.valid := unrolled_cmd.valid
      unrolled_cmd.ready := counters.io.in.ready
      counters.io.in.bits := unrolled_cmd.bits.cmd
    }

    .elsewhen (is_clock_gate_en) {
      unrolled_cmd.ready := true.B
    }

    .otherwise {
      reservation_station.io.alloc.valid := true.B

      when(reservation_station.io.alloc.fire) {
        // compressed_cmd.ready := true.B
        unrolled_cmd.ready := true.B
      }
    }
  }

  // Debugging signals
  val pipeline_stall_counter = RegInit(0.U(32.W))
  when (io.cmd.fire) {
    pipeline_stall_counter := 0.U
  }.elsewhen(io.busy) {
    pipeline_stall_counter := pipeline_stall_counter + 1.U
  }
  assert(pipeline_stall_counter < 10000000.U, "pipeline stall")

  /*
  //=========================================================================
  // Wire up global RoCC signals
  //=========================================================================
  io.busy := raw_cmd.valid || unrolled_cmd.valid || rob.io.busy || spad.module.io.busy || tiler.io.busy
  io.interrupt := tlb.io.exp.interrupt

  // hack
  when(is_cisc_mode || !(unrolled_cmd.valid || rob.io.busy || tiler.io.busy)){
    tlb.io.exp.flush_retry := cmd_fsm.io.flush_retry
    tlb.io.exp.flush_skip  := cmd_fsm.io.flush_skip
  }
  */

  //=========================================================================
  // Performance Counters Access
  //=========================================================================

 
}
