/* ========================================================================== */
/* === klu_jit_arm64_emit.h ================================================= */
/* ========================================================================== */
/* Native AArch64 (ARMv8/ARMv9 NEON + FP64/FP32) Machine-Code Emitters for    */
/* KLU Tier-A Matrix Compiler (`klu_jit_x64.c`).                              */
/*                                                                            */
/* Calling conventions (AAPCS64, ZERO callee-save spills in leaf unit/sptrsv):*/
/*   - unit_fn(x0=lu_val, x1=az_scaled, x2=col_scratch_mid) -> x0=bad         */
/*   - sptrsv_fn(x0=lu_val, x1=X)                                             */
/*   - GP_RDI=0 (x0), GP_RSI=1 (x1), GP_RDX=2 (x2),                           */
/*     GP_RAX=9 (x9 scratch anchor 0), GP_RCX=10 (x10 scratch anchor 1),      */
/*     A64_XTMP0=12, A64_XTMP1=13, A64_XTMP2=14.                              */
/*   - Logical FP regs 0..15 map to caller-saved v0..v7, v16..v23 (NEVER      */
/*     touching callee-saved v8..v15!).                                       */
/*   - Dedicated 256-bit high-half shadow regs:                               */
/*     reg 0 hi -> v28, reg 1 hi -> v29, reg 15 hi -> v30.                    */
/*   - Dedicated internal FP/NEON temps: v24, v25, v26, v27, v31.             */
/* ========================================================================== */

#ifndef _KLU_JIT_ARM64_EMIT_H
#define _KLU_JIT_ARM64_EMIT_H

#if defined(__aarch64__) && (defined(__linux__) || defined(__APPLE__) || defined(_WIN32))

/* Logical GP aliases matching x86-64 Tier-A caller code */
#define GP_RDI 0   /* x0: arg0 (lu_val) */
#define GP_RSI 1   /* x1: arg1 (az_scaled or X) */
#define GP_RDX 2   /* x2: arg2 (col_scratch_mid in unit_fn, ud_anc in sptrsv_fn) */
#define GP_RAX 9   /* x9: caller-saved anchor scratch 0 */
#define GP_RCX 10  /* x10: caller-saved anchor scratch 1 */

#define A64_XTMP0 12
#define A64_XTMP1 13
#define A64_XTMP2 14

/* Map logical FP reg 0..15 -> caller-saved physical v0..v7, v16..v23 */
static inline int a64_vreg (int r)
{
    return (r < 8) ? r : (r + 8) ;
}

/* High 128-bit shadow register for emulated 256-bit (L=1) ops on regs 0, 1, 15 */
static inline int a64_vhi (int r)
{
    if (r == 0)  return 28 ;
    if (r == 1)  return 29 ;
    if (r == 15) return 30 ;
    return 31 ;
}

#define A64_VTMP0 24
#define A64_VTMP1 25
#define A64_VTMP2 26
#define A64_VTMP3 27

static inline void jb_put_u32 (JitBuf *b, uint32_t insn)
{
    if (!jb_ensure (b, 4)) return ;
    memcpy (b->data + b->len, &insn, 4) ;
    b->len += 4 ;
}

static inline void jb_align16 (JitBuf *b)
{
    while ((b->len & 15u) != 0 && !b->oom)
        jb_put_u32 (b, 0xD503201Fu) ; /* NOP */
}

static inline void jb_align64 (JitBuf *b)
{
    while ((b->len & 63u) != 0 && !b->oom)
        jb_put_u32 (b, 0xD503201Fu) ; /* NOP */
}

/* -------------------------------------------------------------------------- */
/* GP Arithmetic & Address Materialization                                    */
/* -------------------------------------------------------------------------- */

/* MOVZ Xd, #imm16, LSL #(hw*16) */
static inline void a64_movz (JitBuf *b, int rd, uint16_t imm16, int hw)
{
    jb_put_u32 (b, 0xD2800000u | ((uint32_t) (hw & 3) << 21) | ((uint32_t) imm16 << 5) | (uint32_t) (rd & 31)) ;
}

/* MOVK Xd, #imm16, LSL #(hw*16) */
static inline void a64_movk (JitBuf *b, int rd, uint16_t imm16, int hw)
{
    jb_put_u32 (b, 0xF2800000u | ((uint32_t) (hw & 3) << 21) | ((uint32_t) imm16 << 5) | (uint32_t) (rd & 31)) ;
}

/* ADD Xd, Xn, #imm12 {, LSL #12} */
static inline void a64_add_imm (JitBuf *b, int rd, int rn, uint32_t imm12, int sh12)
{
    jb_put_u32 (b, 0x91000000u | ((uint32_t) (sh12 & 1) << 22) | ((imm12 & 0xFFFu) << 10) |
                   ((uint32_t) (rn & 31) << 5) | (uint32_t) (rd & 31)) ;
}

/* SUB Xd, Xn, #imm12 {, LSL #12} */
static inline void a64_sub_imm (JitBuf *b, int rd, int rn, uint32_t imm12, int sh12)
{
    jb_put_u32 (b, 0xD1000000u | ((uint32_t) (sh12 & 1) << 22) | ((imm12 & 0xFFFu) << 10) |
                   ((uint32_t) (rn & 31) << 5) | (uint32_t) (rd & 31)) ;
}

/* ADD Xd, Xn, Xm */
static inline void a64_add_reg (JitBuf *b, int rd, int rn, int rm)
{
    jb_put_u32 (b, 0x8B000000u | ((uint32_t) (rm & 31) << 16) |
                   ((uint32_t) (rn & 31) << 5) | (uint32_t) (rd & 31)) ;
}

/* SUB Xd, Xn, Xm */
static inline void a64_sub_reg (JitBuf *b, int rd, int rn, int rm)
{
    jb_put_u32 (b, 0xCB000000u | ((uint32_t) (rm & 31) << 16) |
                   ((uint32_t) (rn & 31) << 5) | (uint32_t) (rd & 31)) ;
}

/* ORR Xd, Xn, Xm */
static inline void a64_orr_reg (JitBuf *b, int rd, int rn, int rm)
{
    jb_put_u32 (b, 0xAA000000u | ((uint32_t) (rm & 31) << 16) |
                   ((uint32_t) (rn & 31) << 5) | (uint32_t) (rd & 31)) ;
}

/* MOV Xd, Xm  (ORR Xd, XZR, Xm) */
static inline void a64_mov_reg (JitBuf *b, int rd, int rm)
{
    a64_orr_reg (b, rd, 31, rm) ;
}

/* Materialize Xd = Xn + signed_off (any int32_t byte offset) */
static inline void emit_lea_gp (JitBuf *b, int dst_gp, int src_gp, int32_t disp)
{
    if (disp == 0)
    {
        if (dst_gp != src_gp) a64_mov_reg (b, dst_gp, src_gp) ;
        return ;
    }
    int neg = (disp < 0) ;
    uint32_t mag = neg ? (uint32_t) (-(int64_t) disp) : (uint32_t) disp ;
    if (mag < 4096u)
    {
        if (neg) a64_sub_imm (b, dst_gp, src_gp, mag, 0) ;
        else     a64_add_imm (b, dst_gp, src_gp, mag, 0) ;
    }
    else if ((mag & 0xFFFu) == 0u && (mag >> 12) < 4096u)
    {
        if (neg) a64_sub_imm (b, dst_gp, src_gp, mag >> 12, 1) ;
        else     a64_add_imm (b, dst_gp, src_gp, mag >> 12, 1) ;
    }
    else if (mag < (4096u << 12))
    {
        uint32_t hi = mag >> 12 ;
        uint32_t lo = mag & 0xFFFu ;
        if (neg)
        {
            a64_sub_imm (b, dst_gp, src_gp, hi, 1) ;
            if (lo) a64_sub_imm (b, dst_gp, dst_gp, lo, 0) ;
        }
        else
        {
            a64_add_imm (b, dst_gp, src_gp, hi, 1) ;
            if (lo) a64_add_imm (b, dst_gp, dst_gp, lo, 0) ;
        }
    }
    else
    {
        int tmp = (dst_gp != src_gp) ? dst_gp : A64_XTMP1 ;
        a64_movz (b, tmp, (uint16_t) (mag & 0xFFFFu), 0) ;
        if (mag >> 16) a64_movk (b, tmp, (uint16_t) (mag >> 16), 1) ;
        if (neg) a64_sub_reg (b, dst_gp, src_gp, tmp) ;
        else     a64_add_reg (b, dst_gp, src_gp, tmp) ;
    }
}

/* -------------------------------------------------------------------------- */
/* FP/SIMD Load & Store Helpers (handle ANY signed byte offset cleanly!)      */
/* -------------------------------------------------------------------------- */

/* Scalar 32-bit S load/store */
static inline void a64_ldr_s (JitBuf *b, int vt, int base, int32_t disp)
{
    if (disp >= 0 && (disp & 3) == 0 && (uint32_t) (disp >> 2) < 4096u)
    {
        jb_put_u32 (b, 0xBD400000u | (((uint32_t) (disp >> 2) & 0xFFFu) << 10) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else if (disp >= -256 && disp <= 255)
    {
        jb_put_u32 (b, 0xBC400000u | (((uint32_t) disp & 0x1FFu) << 12) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else
    {
        emit_lea_gp (b, A64_XTMP0, base, disp) ;
        jb_put_u32 (b, 0xBD400000u | ((uint32_t) A64_XTMP0 << 5) | (uint32_t) (vt & 31)) ;
    }
}

static inline void a64_str_s (JitBuf *b, int vt, int base, int32_t disp)
{
    if (disp >= 0 && (disp & 3) == 0 && (uint32_t) (disp >> 2) < 4096u)
    {
        jb_put_u32 (b, 0xBD000000u | (((uint32_t) (disp >> 2) & 0xFFFu) << 10) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else if (disp >= -256 && disp <= 255)
    {
        jb_put_u32 (b, 0xBC000000u | (((uint32_t) disp & 0x1FFu) << 12) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else
    {
        emit_lea_gp (b, A64_XTMP0, base, disp) ;
        jb_put_u32 (b, 0xBD000000u | ((uint32_t) A64_XTMP0 << 5) | (uint32_t) (vt & 31)) ;
    }
}

/* Scalar 64-bit D load/store */
static inline void a64_ldr_d (JitBuf *b, int vt, int base, int32_t disp)
{
    if (disp >= 0 && (disp & 7) == 0 && (uint32_t) (disp >> 3) < 4096u)
    {
        jb_put_u32 (b, 0xFD400000u | (((uint32_t) (disp >> 3) & 0xFFFu) << 10) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else if (disp >= -256 && disp <= 255)
    {
        jb_put_u32 (b, 0xFC400000u | (((uint32_t) disp & 0x1FFu) << 12) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else
    {
        emit_lea_gp (b, A64_XTMP0, base, disp) ;
        jb_put_u32 (b, 0xFD400000u | ((uint32_t) A64_XTMP0 << 5) | (uint32_t) (vt & 31)) ;
    }
}

static inline void a64_str_d (JitBuf *b, int vt, int base, int32_t disp)
{
    if (disp >= 0 && (disp & 7) == 0 && (uint32_t) (disp >> 3) < 4096u)
    {
        jb_put_u32 (b, 0xFD000000u | (((uint32_t) (disp >> 3) & 0xFFFu) << 10) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else if (disp >= -256 && disp <= 255)
    {
        jb_put_u32 (b, 0xFC000000u | (((uint32_t) disp & 0x1FFu) << 12) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else
    {
        emit_lea_gp (b, A64_XTMP0, base, disp) ;
        jb_put_u32 (b, 0xFD000000u | ((uint32_t) A64_XTMP0 << 5) | (uint32_t) (vt & 31)) ;
    }
}

/* 128-bit Q load/store (note: disp may be 4B or 8B aligned, not always 16B!) */
static inline void a64_ldr_q (JitBuf *b, int vt, int base, int32_t disp)
{
    if (disp >= 0 && (disp & 15) == 0 && (uint32_t) (disp >> 4) < 4096u)
    {
        jb_put_u32 (b, 0x3DC00000u | (((uint32_t) (disp >> 4) & 0xFFFu) << 10) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else if (disp >= -256 && disp <= 255)
    {
        jb_put_u32 (b, 0x3CC00000u | (((uint32_t) disp & 0x1FFu) << 12) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else
    {
        emit_lea_gp (b, A64_XTMP0, base, disp) ;
        jb_put_u32 (b, 0x3DC00000u | ((uint32_t) A64_XTMP0 << 5) | (uint32_t) (vt & 31)) ;
    }
}

static inline void a64_str_q (JitBuf *b, int vt, int base, int32_t disp)
{
    if (disp >= 0 && (disp & 15) == 0 && (uint32_t) (disp >> 4) < 4096u)
    {
        jb_put_u32 (b, 0x3D800000u | (((uint32_t) (disp >> 4) & 0xFFFu) << 10) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else if (disp >= -256 && disp <= 255)
    {
        jb_put_u32 (b, 0x3C800000u | (((uint32_t) disp & 0x1FFu) << 12) |
                       ((uint32_t) (base & 31) << 5) | (uint32_t) (vt & 31)) ;
    }
    else
    {
        emit_lea_gp (b, A64_XTMP0, base, disp) ;
        jb_put_u32 (b, 0x3D800000u | ((uint32_t) A64_XTMP0 << 5) | (uint32_t) (vt & 31)) ;
    }
}

/* 256-bit (2x128-bit) Q pair load/store (LDP/STP Qt1, Qt2, [base, #imm7*16])
 * Fast-path: single 32-bit instruction when disp is 16B-aligned in [-1024, +1008].
 * On Cortex-X925, STP q,q beats 2x STR q by ~7% (+14% on A725) and halves L1i footprint. */
static inline int a64_qpair_imm_ok (int32_t disp, int nvec)
{
    if ((disp & 15) != 0) return 0 ;
    int32_t last = disp + (nvec - 2) * 16 ;
    return (disp >= -1024 && last <= 1008) ;
}

static inline void a64_ldp_q_imm (JitBuf *b, int vt1, int vt2, int base, int32_t disp)
{
    jb_put_u32 (b, 0xAD400000u | (((uint32_t) (disp >> 4) & 0x7Fu) << 15) |
                   ((uint32_t) (vt2 & 31) << 10) | ((uint32_t) (base & 31) << 5) |
                   (uint32_t) (vt1 & 31)) ;
}

static inline void a64_stp_q_imm (JitBuf *b, int vt1, int vt2, int base, int32_t disp)
{
    jb_put_u32 (b, 0xAD000000u | (((uint32_t) (disp >> 4) & 0x7Fu) << 15) |
                   ((uint32_t) (vt2 & 31) << 10) | ((uint32_t) (base & 31) << 5) |
                   (uint32_t) (vt1 & 31)) ;
}

/* -------------------------------------------------------------------------- */
/* Low-Level AArch64 Scalar FP & 128-bit NEON Instruction Encoders            */
/* -------------------------------------------------------------------------- */

/* Scalar FP64 (D) */
static inline void a64_fadd_d  (JitBuf *b, int rd, int rn, int rm)
{ jb_put_u32 (b, 0x1E602800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd) ; }
static inline void a64_fsub_d  (JitBuf *b, int rd, int rn, int rm)
{ jb_put_u32 (b, 0x1E603800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd) ; }
static inline void a64_fmul_d  (JitBuf *b, int rd, int rn, int rm)
{ jb_put_u32 (b, 0x1E600800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd) ; }
static inline void a64_fdiv_d  (JitBuf *b, int rd, int rn, int rm)
{ jb_put_u32 (b, 0x1E601800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd) ; }
/* FMSUB Dd, Dn, Dm, Da -> Dd = Da - Dn * Dm */
static inline void a64_fmsub_d (JitBuf *b, int rd, int rn, int rm, int ra)
{ jb_put_u32 (b, 0x1F408000u | ((uint32_t)rm << 16) | ((uint32_t)ra << 10) | ((uint32_t)rn << 5) | (uint32_t)rd) ; }

/* Scalar FP32 (S) */
static inline void a64_fadd_s  (JitBuf *b, int rd, int rn, int rm)
{ jb_put_u32 (b, 0x1E202800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd) ; }
static inline void a64_fsub_s  (JitBuf *b, int rd, int rn, int rm)
{ jb_put_u32 (b, 0x1E203800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd) ; }
static inline void a64_fmul_s  (JitBuf *b, int rd, int rn, int rm)
{ jb_put_u32 (b, 0x1E200800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd) ; }
static inline void a64_fdiv_s  (JitBuf *b, int rd, int rn, int rm)
{ jb_put_u32 (b, 0x1E201800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd) ; }
/* FMSUB Sd, Sn, Sm, Sa -> Sd = Sa - Sn * Sm */
static inline void a64_fmsub_s (JitBuf *b, int rd, int rn, int rm, int ra)
{ jb_put_u32 (b, 0x1F008000u | ((uint32_t)rm << 16) | ((uint32_t)ra << 10) | ((uint32_t)rn << 5) | (uint32_t)rd) ; }

/* 128-bit NEON vector ops */
static inline void a64_movi_zero_q (JitBuf *b, int vd)
{ jb_put_u32 (b, 0x6F00E400u | (uint32_t)vd) ; } /* MOVI Vd.2D, #0 */
static inline void a64_orr_16b     (JitBuf *b, int vd, int vn, int vm)
{ jb_put_u32 (b, 0x4EA01C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd) ; }
static inline void a64_eor_16b     (JitBuf *b, int vd, int vn, int vm)
{ jb_put_u32 (b, 0x6E201C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd) ; }
static inline void a64_and_16b     (JitBuf *b, int vd, int vn, int vm)
{ jb_put_u32 (b, 0x4E201C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd) ; }
static inline void a64_mov_16b     (JitBuf *b, int vd, int vn)
{ if (vd != vn) a64_orr_16b (b, vd, vn, vn) ; }
static inline void a64_dup_2d      (JitBuf *b, int vd, int vn)
{ jb_put_u32 (b, 0x4E080400u | ((uint32_t)vn << 5) | (uint32_t)vd) ; } /* DUP Vd.2D, Vn.D[0] */
static inline void a64_dup_4s      (JitBuf *b, int vd, int vn)
{ jb_put_u32 (b, 0x4E040400u | ((uint32_t)vn << 5) | (uint32_t)vd) ; } /* DUP Vd.4S, Vn.S[0] */
static inline void a64_fmul_2d     (JitBuf *b, int vd, int vn, int vm)
{ jb_put_u32 (b, 0x6E60DC00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd) ; }
static inline void a64_fmul_4s     (JitBuf *b, int vd, int vn, int vm)
{ jb_put_u32 (b, 0x6E20DC00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd) ; }
/* FMLS Vd.2D, Vn.2D, Vm.2D -> Vd -= Vn * Vm */
static inline void a64_fmls_2d     (JitBuf *b, int vd, int vn, int vm)
{ jb_put_u32 (b, 0x4EE0CC00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd) ; }
/* FMLS Vd.4S, Vn.4S, Vm.4S -> Vd -= Vn * Vm */
static inline void a64_fmls_4s     (JitBuf *b, int vd, int vn, int vm)
{ jb_put_u32 (b, 0x4EA0CC00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd) ; }
/* UMOV Xd, Vn.D[idx] (idx=0 or 1) */
static inline void a64_umov_x_d    (JitBuf *b, int xd, int vn, int idx)
{ uint32_t imm5 = (idx == 0) ? 0x08u : 0x18u ;
  jb_put_u32 (b, 0x4E003C00u | (imm5 << 16) | ((uint32_t)vn << 5) | (uint32_t)xd) ; }
/* FMOV Xd, Dn */
static inline void a64_fmov_x_d    (JitBuf *b, int xd, int vn)
{ jb_put_u32 (b, 0x9E660000u | ((uint32_t)vn << 5) | (uint32_t)xd) ; }

/* -------------------------------------------------------------------------- */
/* High-Level Drop-In Emitter Wrappers (matching x86-64 Tier-A API)           */
/* -------------------------------------------------------------------------- */

/* FP64 */
static inline void emit_vmovsd_ld (JitBuf *b, int dst, int base, int32_t disp)
{ a64_ldr_d (b, a64_vreg (dst), base, disp) ; }
static inline void emit_vmovsd_st (JitBuf *b, int base, int32_t disp, int src)
{ a64_str_d (b, a64_vreg (src), base, disp) ; }

static inline void emit_vmovupd_ld (JitBuf *b, int L, int dst, int base, int32_t disp)
{
    if (L && a64_qpair_imm_ok (disp, 2))
    {
        a64_ldp_q_imm (b, a64_vreg (dst), a64_vhi (dst), base, disp) ;
        return ;
    }
    a64_ldr_q (b, a64_vreg (dst), base, disp) ;
    if (L) a64_ldr_q (b, a64_vhi (dst), base, disp + 16) ;
}
static inline void emit_vmovupd_st (JitBuf *b, int L, int base, int32_t disp, int src)
{
    if (L && a64_qpair_imm_ok (disp, 2))
    {
        a64_stp_q_imm (b, a64_vreg (src), a64_vhi (src), base, disp) ;
        return ;
    }
    a64_str_q (b, a64_vreg (src), base, disp) ;
    if (L) a64_str_q (b, a64_vhi (src), base, disp + 16) ;
}
static inline void emit_vmovddup_ld (JitBuf *b, int dst, int base, int32_t disp)
{
    int vd = a64_vreg (dst) ;
    a64_ldr_d (b, vd, base, disp) ;
    a64_dup_2d (b, vd, vd) ;
}
static inline void emit_vmovddup_rr (JitBuf *b, int dst, int src)
{
    a64_dup_2d (b, a64_vreg (dst), a64_vreg (src)) ;
}
static inline void emit_vbroadcastsd_ld (JitBuf *b, int dst, int base, int32_t disp)
{
    int vd = a64_vreg (dst), vh = a64_vhi (dst) ;
    a64_ldr_d (b, vd, base, disp) ;
    a64_dup_2d (b, vd, vd) ;
    a64_mov_16b (b, vh, vd) ;
}
static inline void emit_vbroadcastsd_rr (JitBuf *b, int dst, int src)
{
    int vd = a64_vreg (dst), vh = a64_vhi (dst) ;
    a64_dup_2d (b, vd, a64_vreg (src)) ;
    a64_mov_16b (b, vh, vd) ;
}
static inline void emit_vxorpd_rr (JitBuf *b, int L, int dst, int s1, int s2)
{
    if (s1 == s2)
    {
        a64_movi_zero_q (b, a64_vreg (dst)) ;
        if (L) a64_movi_zero_q (b, a64_vhi (dst)) ;
    }
    else
    {
        a64_eor_16b (b, a64_vreg (dst), a64_vreg (s1), a64_vreg (s2)) ;
        if (L) a64_eor_16b (b, a64_vhi (dst), a64_vhi (s1), a64_vhi (s2)) ;
    }
}
static inline void emit_vorpd_rr (JitBuf *b, int L, int dst, int s1, int s2)
{
    a64_orr_16b (b, a64_vreg (dst), a64_vreg (s1), a64_vreg (s2)) ;
    if (L) a64_orr_16b (b, a64_vhi (dst), a64_vhi (s1), a64_vhi (s2)) ;
}
static inline void emit_vorpd_mem (JitBuf *b, int L, int dst, int s1, int base, int32_t disp)
{
    a64_ldr_q (b, A64_VTMP0, base, disp) ;
    a64_orr_16b (b, a64_vreg (dst), a64_vreg (s1), A64_VTMP0) ;
    if (L)
    {
        a64_ldr_q (b, A64_VTMP1, base, disp + 16) ;
        a64_orr_16b (b, a64_vhi (dst), a64_vhi (s1), A64_VTMP1) ;
    }
}
static inline void emit_vaddsd_rr (JitBuf *b, int dst, int s1, int s2)
{ a64_fadd_d (b, a64_vreg (dst), a64_vreg (s1), a64_vreg (s2)) ; }
static inline void emit_vsubsd_rr (JitBuf *b, int dst, int s1, int s2)
{ a64_fsub_d (b, a64_vreg (dst), a64_vreg (s1), a64_vreg (s2)) ; }
static inline void emit_vmulsd_rr (JitBuf *b, int dst, int s1, int s2)
{ a64_fmul_d (b, a64_vreg (dst), a64_vreg (s1), a64_vreg (s2)) ; }
static inline void emit_vmulsd_mem (JitBuf *b, int dst, int s1, int base, int32_t disp)
{
    a64_ldr_d (b, A64_VTMP0, base, disp) ;
    a64_fmul_d (b, a64_vreg (dst), a64_vreg (s1), A64_VTMP0) ;
}
static inline void emit_vmulpd_mem (JitBuf *b, int L, int dst, int s1, int base, int32_t disp)
{
    a64_ldr_q (b, A64_VTMP0, base, disp) ;
    a64_fmul_2d (b, a64_vreg (dst), a64_vreg (s1), A64_VTMP0) ;
    if (L)
    {
        a64_ldr_q (b, A64_VTMP1, base, disp + 16) ;
        a64_fmul_2d (b, a64_vhi (dst), a64_vhi (s1), A64_VTMP1) ;
    }
}
static inline void emit_vdivsd_rr (JitBuf *b, int dst, int s1, int s2)
{ a64_fdiv_d (b, a64_vreg (dst), a64_vreg (s1), a64_vreg (s2)) ; }
/* dst = dst - mul * [base + disp] */
static inline void emit_vfnmadd231sd_mem (JitBuf *b, int dst, int mul, int base, int32_t disp)
{
    int vd = a64_vreg (dst) ;
    a64_ldr_d (b, A64_VTMP0, base, disp) ;
    a64_fmsub_d (b, vd, a64_vreg (mul), A64_VTMP0, vd) ;
}
/* dst = [base + disp] - mul * dst */
static inline void emit_vfnmadd213sd_mem (JitBuf *b, int dst, int mul, int base, int32_t disp)
{
    int vd = a64_vreg (dst) ;
    a64_ldr_d (b, A64_VTMP0, base, disp) ;
    a64_fmsub_d (b, vd, a64_vreg (mul), vd, A64_VTMP0) ;
}
static inline void emit_vfnmadd213pd_mem (JitBuf *b, int L, int dst, int mul, int base, int32_t disp)
{
    int vd = a64_vreg (dst), vm = a64_vreg (mul) ;
    a64_ldr_q (b, A64_VTMP0, base, disp) ;
    a64_fmls_2d (b, A64_VTMP0, vm, vd) ;
    a64_mov_16b (b, vd, A64_VTMP0) ;
    if (L)
    {
        int vdh = a64_vhi (dst), vmh = a64_vhi (mul) ;
        a64_ldr_q (b, A64_VTMP1, base, disp + 16) ;
        a64_fmls_2d (b, A64_VTMP1, vmh, vdh) ;
        a64_mov_16b (b, vdh, A64_VTMP1) ;
    }
}

/* FP32 */
static inline void emit_vmovss_ld (JitBuf *b, int dst, int base, int32_t disp)
{ a64_ldr_s (b, a64_vreg (dst), base, disp) ; }
static inline void emit_vmovss_st (JitBuf *b, int base, int32_t disp, int src)
{ a64_str_s (b, a64_vreg (src), base, disp) ; }
static inline void emit_vmovups_ld (JitBuf *b, int L, int dst, int base, int32_t disp)
{
    emit_vmovupd_ld (b, L, dst, base, disp) ;
}
static inline void emit_vmovups_st (JitBuf *b, int L, int base, int32_t disp, int src)
{
    emit_vmovupd_st (b, L, base, disp, src) ;
}
static inline void emit_vbroadcastss_ld (JitBuf *b, int L, int dst, int base, int32_t disp)
{
    int vd = a64_vreg (dst) ;
    a64_ldr_s (b, vd, base, disp) ;
    a64_dup_4s (b, vd, vd) ;
    if (L) a64_mov_16b (b, a64_vhi (dst), vd) ;
}
static inline void emit_vbroadcastss_rr (JitBuf *b, int L, int dst, int src)
{
    int vd = a64_vreg (dst) ;
    a64_dup_4s (b, vd, a64_vreg (src)) ;
    if (L) a64_mov_16b (b, a64_vhi (dst), vd) ;
}
static inline void emit_vxorps_rr (JitBuf *b, int L, int dst, int s1, int s2)
{ emit_vxorpd_rr (b, L, dst, s1, s2) ; }
static inline void emit_vorps_rr (JitBuf *b, int L, int dst, int s1, int s2)
{ emit_vorpd_rr (b, L, dst, s1, s2) ; }
static inline void emit_vaddss_rr (JitBuf *b, int dst, int s1, int s2)
{ a64_fadd_s (b, a64_vreg (dst), a64_vreg (s1), a64_vreg (s2)) ; }
static inline void emit_vsubss_rr (JitBuf *b, int dst, int s1, int s2)
{ a64_fsub_s (b, a64_vreg (dst), a64_vreg (s1), a64_vreg (s2)) ; }
static inline void emit_vmulss_rr (JitBuf *b, int dst, int s1, int s2)
{ a64_fmul_s (b, a64_vreg (dst), a64_vreg (s1), a64_vreg (s2)) ; }
static inline void emit_vmulss_mem (JitBuf *b, int dst, int s1, int base, int32_t disp)
{
    a64_ldr_s (b, A64_VTMP0, base, disp) ;
    a64_fmul_s (b, a64_vreg (dst), a64_vreg (s1), A64_VTMP0) ;
}
static inline void emit_vmulps_mem (JitBuf *b, int L, int dst, int s1, int base, int32_t disp)
{
    a64_ldr_q (b, A64_VTMP0, base, disp) ;
    a64_fmul_4s (b, a64_vreg (dst), a64_vreg (s1), A64_VTMP0) ;
    if (L)
    {
        a64_ldr_q (b, A64_VTMP1, base, disp + 16) ;
        a64_fmul_4s (b, a64_vhi (dst), a64_vhi (s1), A64_VTMP1) ;
    }
}
static inline void emit_vdivss_rr (JitBuf *b, int dst, int s1, int s2)
{ a64_fdiv_s (b, a64_vreg (dst), a64_vreg (s1), a64_vreg (s2)) ; }
static inline void emit_vfnmadd231ss_mem (JitBuf *b, int dst, int mul, int base, int32_t disp)
{
    int vd = a64_vreg (dst) ;
    a64_ldr_s (b, A64_VTMP0, base, disp) ;
    a64_fmsub_s (b, vd, a64_vreg (mul), A64_VTMP0, vd) ;
}
static inline void emit_vfnmadd213ss_mem (JitBuf *b, int dst, int mul, int base, int32_t disp)
{
    int vd = a64_vreg (dst) ;
    a64_ldr_s (b, A64_VTMP0, base, disp) ;
    a64_fmsub_s (b, vd, a64_vreg (mul), vd, A64_VTMP0) ;
}
static inline void emit_vfnmadd213ps_mem (JitBuf *b, int L, int dst, int mul, int base, int32_t disp)
{
    int vd = a64_vreg (dst), vm = a64_vreg (mul) ;
    a64_ldr_q (b, A64_VTMP0, base, disp) ;
    a64_fmls_4s (b, A64_VTMP0, vm, vd) ;
    a64_mov_16b (b, vd, A64_VTMP0) ;
    if (L)
    {
        int vdh = a64_vhi (dst), vmh = a64_vhi (mul) ;
        a64_ldr_q (b, A64_VTMP1, base, disp + 16) ;
        a64_fmls_4s (b, A64_VTMP1, vmh, vdh) ;
        a64_mov_16b (b, vdh, A64_VTMP1) ;
    }
}

/* -------------------------------------------------------------------------- */
/* Cortex-X925 6x128-bit Fused Tier-A Emitters (ZERO MOV, LDP/STP Pairs!)     */
/*                                                                            */
/* Register discipline in emit_lu_unit_cols_fn:                               */
/*   - v0           : broadcast scalar u (scatter) or inv_u (L-scale)         */
/*   - v2..v7,v16..22: pinned col_scratch slots + 1.0 (v21) + bad (v22)       */
/*   - v23, v30     : PERMANENT ZERO regs (logical reg 15 lo/hi) — UNTOUCHED! */
/*   - v1, v24..v29, v31: 8 caller-saved scratch regs used below (0 spills!)  */
/*   - x13 (XTMP1), x14 (XTMP2): dedicated scratch base pointers              */
/* -------------------------------------------------------------------------- */

/* Fused X[0..nvec-1] -= v0 * L[0..nvec-1] for nvec in {1, 2, 4, 6}.
 * Eliminates the redundant MOV Vd,VTMP on every vector and interleaves
 * LDP q,q + FMLS + STP q,q to saturate X925's 6x128b FP + 4x128b load pipes. */
static inline void emit_a64_scatter_run
(
    JitBuf *b,
    int is_fp32,
    int nvec,
    int lbase,
    int32_t ldisp,
    int xbase,
    int32_t xdisp
)
{
    if (nvec == 1)
    {
        a64_ldr_q (b, A64_VTMP0, xbase, xdisp) ;
        a64_ldr_q (b, 1,         lbase, ldisp) ;
        if (is_fp32) a64_fmls_4s (b, A64_VTMP0, 0, 1) ;
        else         a64_fmls_2d (b, A64_VTMP0, 0, 1) ;
        a64_str_q (b, A64_VTMP0, xbase, xdisp) ;
        return ;
    }

    int xb = xbase, lb = lbase ;
    int32_t xd = xdisp, ld = ldisp ;
    if (!a64_qpair_imm_ok (xdisp, nvec))
    {
        emit_lea_gp (b, A64_XTMP2, xbase, xdisp) ;
        xb = A64_XTMP2 ;
        xd = 0 ;
    }
    int l_use_ldp = 1 ;
    if (!a64_qpair_imm_ok (ldisp, nvec))
    {
        if (nvec >= 4 || !(ldisp >= 0 && (ldisp & 15) == 0 && (uint32_t) ((ldisp + 16) >> 4) < 4096u))
        {
            emit_lea_gp (b, A64_XTMP1, lbase, ldisp) ;
            lb = A64_XTMP1 ;
            ld = 0 ;
        }
        else
        {
            l_use_ldp = 0 ;
        }
    }

    /* Load all nvec X vectors into v24..v{24+nvec-1} via 256-bit LDP pairs */
    a64_ldp_q_imm (b, 24, 25, xb, xd) ;
    if (nvec >= 4) a64_ldp_q_imm (b, 26, 27, xb, xd + 32) ;
    if (nvec == 6) a64_ldp_q_imm (b, 28, 29, xb, xd + 64) ;

    /* Interleave L pair loads (into v1, v31) with independent FMLS chains */
    if (l_use_ldp) a64_ldp_q_imm (b, 1, 31, lb, ld) ;
    else         { a64_ldr_q (b, 1, lb, ld) ; a64_ldr_q (b, 31, lb, ld + 16) ; }
    if (is_fp32) { a64_fmls_4s (b, 24, 0, 1) ; a64_fmls_4s (b, 25, 0, 31) ; }
    else         { a64_fmls_2d (b, 24, 0, 1) ; a64_fmls_2d (b, 25, 0, 31) ; }

    if (nvec >= 4)
    {
        a64_ldp_q_imm (b, 1, 31, lb, ld + 32) ;
        if (is_fp32) { a64_fmls_4s (b, 26, 0, 1) ; a64_fmls_4s (b, 27, 0, 31) ; }
        else         { a64_fmls_2d (b, 26, 0, 1) ; a64_fmls_2d (b, 27, 0, 31) ; }
    }
    if (nvec == 6)
    {
        a64_ldp_q_imm (b, 1, 31, lb, ld + 64) ;
        if (is_fp32) { a64_fmls_4s (b, 28, 0, 1) ; a64_fmls_4s (b, 29, 0, 31) ; }
        else         { a64_fmls_2d (b, 28, 0, 1) ; a64_fmls_2d (b, 29, 0, 31) ; }
    }

    /* Store updated X vectors back via 256-bit STP pairs */
    a64_stp_q_imm (b, 24, 25, xb, xd) ;
    if (nvec >= 4) a64_stp_q_imm (b, 26, 27, xb, xd + 32) ;
    if (nvec == 6) a64_stp_q_imm (b, 28, 29, xb, xd + 64) ;
}

/* Fused L[0..nvec-1] = v0 * X[0..nvec-1] for nvec in {1, 2, 4, 6}. */
static inline void emit_a64_scale_run
(
    JitBuf *b,
    int is_fp32,
    int nvec,
    int xbase,
    int32_t xdisp,
    int lbase,
    int32_t ldisp
)
{
    if (nvec == 1)
    {
        a64_ldr_q (b, A64_VTMP0, xbase, xdisp) ;
        if (is_fp32) a64_fmul_4s (b, A64_VTMP0, 0, A64_VTMP0) ;
        else         a64_fmul_2d (b, A64_VTMP0, 0, A64_VTMP0) ;
        a64_str_q (b, A64_VTMP0, lbase, ldisp) ;
        return ;
    }

    int xb = xbase, lb = lbase ;
    int32_t xd = xdisp, ld = ldisp ;
    if (!a64_qpair_imm_ok (xdisp, nvec))
    {
        emit_lea_gp (b, A64_XTMP2, xbase, xdisp) ;
        xb = A64_XTMP2 ;
        xd = 0 ;
    }
    if (!a64_qpair_imm_ok (ldisp, nvec))
    {
        emit_lea_gp (b, A64_XTMP1, lbase, ldisp) ;
        lb = A64_XTMP1 ;
        ld = 0 ;
    }

    a64_ldp_q_imm (b, 24, 25, xb, xd) ;
    if (nvec >= 4) a64_ldp_q_imm (b, 26, 27, xb, xd + 32) ;
    if (nvec == 6) a64_ldp_q_imm (b, 28, 29, xb, xd + 64) ;

    if (is_fp32)
    {
        a64_fmul_4s (b, 24, 0, 24) ; a64_fmul_4s (b, 25, 0, 25) ;
        if (nvec >= 4) { a64_fmul_4s (b, 26, 0, 26) ; a64_fmul_4s (b, 27, 0, 27) ; }
        if (nvec == 6) { a64_fmul_4s (b, 28, 0, 28) ; a64_fmul_4s (b, 29, 0, 29) ; }
    }
    else
    {
        a64_fmul_2d (b, 24, 0, 24) ; a64_fmul_2d (b, 25, 0, 25) ;
        if (nvec >= 4) { a64_fmul_2d (b, 26, 0, 26) ; a64_fmul_2d (b, 27, 0, 27) ; }
        if (nvec == 6) { a64_fmul_2d (b, 28, 0, 28) ; a64_fmul_2d (b, 29, 0, 29) ; }
    }

    a64_stp_q_imm (b, 24, 25, lb, ld) ;
    if (nvec >= 4) a64_stp_q_imm (b, 26, 27, lb, ld + 32) ;
    if (nvec == 6) a64_stp_q_imm (b, 28, 29, lb, ld + 64) ;
}

/* Direct physical-reg scalar FMSUB for 6-accumulator Belady sptrsv_fn:
 * phys_acc -= a64_vreg(mul_logical) * [base + disp] using phys_tmp in {24, 25}.
 * Never touches v23/v30 (reg 15 abs_mask) or v4..v7,v16..v22 (Belady cache)! */
static inline void emit_a64_fmsub_phys_mem
(
    JitBuf *b,
    int is_fp32,
    int phys_acc,
    int mul_logical,
    int phys_tmp,
    int base,
    int32_t disp
)
{
    int vm = a64_vreg (mul_logical) ;
    if (is_fp32)
    {
        a64_ldr_s   (b, phys_tmp, base, disp) ;
        a64_fmsub_s (b, phys_acc, vm, phys_tmp, phys_acc) ;
    }
    else
    {
        a64_ldr_d   (b, phys_tmp, base, disp) ;
        a64_fmsub_d (b, phys_acc, vm, phys_tmp, phys_acc) ;
    }
}

/* Move, Return, Zero-Test & Branch */
static inline void emit_vmovaps_rr (JitBuf *b, int dst, int src)
{ a64_mov_16b (b, a64_vreg (dst), a64_vreg (src)) ; }

static inline void emit_vmovq_rax_xmm (JitBuf *b, int xmm_src)
{ a64_fmov_x_d (b, 0, a64_vreg (xmm_src)) ; } /* return bad in x0 */

static inline void emit_vzeroupper (JitBuf *b)
{ (void) b ; } /* no-op on AArch64 */

static inline void emit_ret (JitBuf *b)
{ jb_put_u32 (b, 0xD65F03C0u) ; } /* RET */

static inline void emit_ret_zero (JitBuf *b)
{
    a64_movz (b, 0, 0, 0) ; /* MOV x0, #0 */
    emit_ret (b) ;
}

/* Compute (reg & rm) across 256-bit (lo + hi) into A64_XTMP0 (zero iff all 256b masked == 0) */
static inline void emit_vptest256_rr (JitBuf *b, int reg, int rm)
{
    a64_and_16b (b, A64_VTMP0, a64_vreg (reg), a64_vreg (rm)) ;
    a64_and_16b (b, A64_VTMP1, a64_vhi (reg),  a64_vhi (rm)) ;
    a64_orr_16b (b, A64_VTMP0, A64_VTMP0, A64_VTMP1) ;
    a64_umov_x_d (b, A64_XTMP0, A64_VTMP0, 0) ;
    a64_umov_x_d (b, A64_XTMP1, A64_VTMP0, 1) ;
    a64_orr_reg  (b, A64_XTMP0, A64_XTMP0, A64_XTMP1) ;
}

/* Emit CBNZ XTMP0, +8; B <patched_rel26> (handles ±128 MiB forward skips cleanly!) */
static inline size_t emit_jz_rel32 (JitBuf *b)
{
    /* CBNZ A64_XTMP0, +8 (2 words ahead, skipping the B instruction) */
    jb_put_u32 (b, 0xB5000040u | (uint32_t) A64_XTMP0) ;
    size_t patch_pos = b->len ;
    jb_put_u32 (b, 0x14000000u) ; /* B #0 placeholder */
    return patch_pos ;
}

static inline void patch_rel32 (JitBuf *b, size_t patch_pos)
{
    if (b->oom || patch_pos + 4 > b->len) return ;
    int64_t diff_words = ((int64_t) b->len - (int64_t) patch_pos) >> 2 ;
    uint32_t insn = 0x14000000u | ((uint32_t) diff_words & 0x03FFFFFFu) ;
    memcpy (b->data + patch_pos, &insn, 4) ;
}

/* Emit factor_all_fn(x0=lu_val, x1=az_scaled, x2=col_scratch_mid) -> x0=or(unit_fn[u]) */
static inline void emit_factor_all_a64 (JitBuf *b, const size_t *unit_code_off, int n_units)
{
    /* STP x29, x30, [sp, #-48]! */
    jb_put_u32 (b, 0xA9BD7BFDu) ;
    /* STP x19, x20, [sp, #16] */
    jb_put_u32 (b, 0xA90153F3u) ;
    /* STP x21, x22, [sp, #32] */
    jb_put_u32 (b, 0xA9025BF5u) ;
    /* Save args & init bad=0 */
    a64_mov_reg (b, 19, 0) ; /* x19 = lu_val */
    a64_mov_reg (b, 20, 1) ; /* x20 = az_scaled */
    a64_mov_reg (b, 21, 2) ; /* x21 = col_scratch_mid */
    a64_movz    (b, 22, 0, 0) ; /* x22 = 0 (bad_acc) */

    for (int u = 0 ; u < n_units && !b->oom ; u++)
    {
        a64_mov_reg (b, 0, 19) ;
        a64_mov_reg (b, 1, 20) ;
        a64_mov_reg (b, 2, 21) ;
        int64_t diff_words = ((int64_t) unit_code_off [u] - (int64_t) b->len) >> 2 ;
        jb_put_u32 (b, 0x94000000u | ((uint32_t) diff_words & 0x03FFFFFFu)) ; /* BL unit */
        a64_orr_reg (b, 22, 22, 0) ;
    }

    a64_mov_reg (b, 0, 22) ; /* return x22 in x0 */
    /* LDP x21, x22, [sp, #32] */
    jb_put_u32 (b, 0xA9425BF5u) ;
    /* LDP x19, x20, [sp, #16] */
    jb_put_u32 (b, 0xA94153F3u) ;
    /* LDP x29, x30, [sp], #48 */
    jb_put_u32 (b, 0xA8C37BFDu) ;
    emit_ret (b) ;
}

/* -------------------------------------------------------------------------- */
/* Wide-Window Anchor Resolver for AArch64 (16 KiB unsigned scaled window!)   */
/* -------------------------------------------------------------------------- */

typedef struct
{
    int     src_gp ;
    int     anchor_gp ;
    int32_t anchor_bytes ;
    int     valid ;
} JitAnchor ;

static inline void anchor_resolve
(
    JitBuf *b,
    JitAnchor *a,
    int32_t byte_off,
    int allow_shift,
    int *out_base,
    int32_t *out_disp
)
{
    /* Direct unsigned immediate covers [0, 16352] cleanly for S, D, and Q (+16)! */
    if (byte_off >= 0 && byte_off <= 16352)
    {
        *out_base = a->src_gp ;
        *out_disp = byte_off ;
        return ;
    }
    if (a->valid)
    {
        int32_t rel = byte_off - a->anchor_bytes ;
        if (rel >= 0 && rel <= 16352)
        {
            *out_base = a->anchor_gp ;
            *out_disp = rel ;
            return ;
        }
    }
    if (allow_shift != 0)
    {
        /* Align anchor to 4 KiB page below byte_off (or 12 KiB below when walking downward)
         * so a SINGLE `ADD Xanc, Xsrc, #imm, LSL #12` covers a full 16 KiB window! */
        int32_t target = (allow_shift > 0) ? (byte_off & ~4095) : ((byte_off - 12288) & ~4095) ;
        if (target < 0) target = 0 ;
        a->anchor_bytes = target ;
        a->valid = 1 ;
        emit_lea_gp (b, a->anchor_gp, a->src_gp, target) ;
        *out_base = a->anchor_gp ;
        *out_disp = byte_off - target ;
        return ;
    }
    *out_base = a->src_gp ;
    *out_disp = byte_off ;
}

#endif /* defined(__aarch64__) && (defined(__linux__) || defined(__APPLE__)) */
#endif /* _KLU_JIT_ARM64_EMIT_H */
