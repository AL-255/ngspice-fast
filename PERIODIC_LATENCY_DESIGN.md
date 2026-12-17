# Periodic Latency & Synchronized Envelope-Transient Design (`opt/latency-periodic`)

> **Branch:** `opt/latency-periodic` (branched from `opt/latency` @ `be7437154`)  
> **Host:** 20-core ARM64 N1X Linux (Cortex-X925 + Cortex-A725, GCC 15.2.0)  
> **Target Benchmark Classes:** **ADC** (`sar12_probe_2cyc`, `sar12_hero_16cyc`, `ti12_full_300ns`, `sdm16_120cyc`), **PLL** (`pll_ring_150m_4us`), **RISC-V** (`riscv_picorv32_120ns`), **SLS** (`soc_tinycoral_io_sram_ecg_300ns`, `soc_tinycoral_ecg_1p18m_probe_50ns`).

---

## 1. Research & Patent Foundations

Classical FastSPICE DC-latency (`opt/latency`) exploits **scalar temporal locality**: a node/partition sleeps when $|v_u(t_n) - v_u(t_{n-1})| \le v_{\text{lat}}$, and wakes whenever any boundary input changes by $|v_j(t_n) - V_{\text{macro},j}| > v_{\text{wake}}$.  
In clocked mixed-signal, RF/PLL, digital CPU, and full-chip SoC simulations, **scalar DC-latency collapses on every clock edge**: clock trees, non-overlapping phase generators, bootstrap switch drivers, idle clocked flip-flops, SRAM clock periphery, and locked VCO/prescaler stages swing rail-to-rail every cycle even though their **cycle-to-cycle waveforms are identical** (or vary along a slow modulation envelope).

Our `opt/latency-periodic` engine generalizes latency from **constant DC states** to **periodic & quasi-periodic waveforms**, unifying three foundational techniques:

1. **FastSPICE Periodic Latency, Waveform Caching & Periodicity-Disturbance Wake-Up (Pillar A)**
   - **Definition:** A node $u$ (or strongly coupled partition $\mathcal{P}$) is **periodic-latent** with period $T$ if its complete intra-period waveform $W_u^{(m)}(\phi)$ over $\phi = (t - t_0) \bmod T \in [0, T)$ repeats across consecutive periods within tolerance:
     $$\max_{\phi \in [0, T)} \left| W_u^{(m)}(\phi) - W_u^{(m-1)}(\phi) \right| \le v_{\text{per\_tol}}.$$
   - **Waveform Replay & Reduced Active-Submatrix Solve (`COMPFAST-Periodic`):** Instead of holding frozen nodes constant at $V_{\text{macro}}$, periodic-latent nodes $P$ replay their live cached waveform $x_P(t) = W_P(\phi(t))$ with **zero BSIM4/device evaluation** and **zero linear-solve work inside $P$**, solving only the active aperiodic submatrix $A$:
     $$A_{AA}\, x_A(t) = b_A(t) - A_{AP}\, W_P(\phi(t)).$$
   - **Periodicity-Disturbance Wake-Up:** Wake checks on interface/halo nodes $j \in \partial A$ compare live voltages against the cached periodic reference rather than a scalar DC snapshot:
     $$\left| v_j(t) - W_j(\phi(t)) \right| > v_{\text{per\_wake}}.$$
     A clock edge toggling cleanly along $W_j(\phi)$ produces **zero disturbance** and never wakes periodic-latent partitions; any genuine data bit flip, comparator decision change, or phase perturbation immediately triggers localized wake-up and clean resynchronization.

2. **Kundert–White–Sangiovanni-Vincentelli Envelope Following (ICCAD 1988, IEEE JSSC 1989)**
   - Resolves the multiple time-scale dilemma where a fast carrier/clock ($T_{\text{period}}$) modulates a slow settling envelope ($T_{\text{env}} \gg T_{\text{period}}$).
   - Views transient integration over one carrier period as a discrete state map $x(t_{k+1}) = \Phi_T(x(t_k))$. When the cycle-to-cycle state increment $\Delta x_k = x(t_k + T_k) - x(t_k)$ varies smoothly ($\|\Delta^2 x_k\| \ll \|\Delta x_k\|$), the solver extrapolates the slow envelope across $M$ skipped cycles rather than stepping every interior carrier oscillation.

3. **US 8,326,591 B1 — *"Synchronized Envelope and Transient Simulation of Circuits"* (Jun Kong, Cadence Design Systems, filed Nov 16, 2007, granted Dec 4, 2012) (Pillar B)**
   - Synchronizes high-speed **envelope / cycle-skipping simulation** with full **fine-grained transient simulation** within a unified time-domain engine.
   - Operates in full transient mode during startup, nonlinear switching, and asynchronous digital transitions; transitions to synchronized multi-cycle skipping when both period drift $|\Delta T_k / T_k|$ and envelope curvature $\|\Delta^2 x_k\|$ are bounded and no external non-periodic breakpoints lie in the jump window; replays full intra-cycle waveforms to output; and validates post-jump state with a synchronized full-transient verification cycle (with automatic shrink/rollback on disturbance).

---

## 2. Two-Pillar Architecture

### Pillar A: Periodic Waveform Cache & `COMPFAST-Periodic` (`lat_periodic.c` + `klusmp.c` + `cktload.c` + `bsim4_*_glue.h`)

1. **Automatic Period Detection (`per_lat_detect_period`)**
   - **Priority 1 — Explicit override:** `NGSPICE_PER_PERIOD=<sec>` (and optional `NGSPICE_PER_T0`).
   - **Priority 2 — Periodic `VSRC`/`ISRC` scan:**
     - `PULSE`: extract `per = params[6]`, `td = params[2]`.
     - `SINE`: extract `T = 1 / freq` (`params[2]`) — **IMPORTANT**: distinguish slow analog test sines (`151.5 kHz` in `sar12`, `26.7 kHz` in `sdm16`, `13.7 MHz` in `ti12`) from fast digital clocks (`PULSE`/`PWL`), always preferring fast digital clock `PULSE`/`PWL` over analog `SIN`!
     - **CRITICAL — Repeating `PWL` detection:** Both `sar12_probe_2cyc` and `sar12_hero_16cyc` drive their master sampling clock `Vphis` via **`PWL`**, NOT `PULSE`! `per_lat_detect_period` MUST scan `PWL` breakpoint arrays for repeated rising mid-rail crossings (`v[k] < vmid <= v[k+1]`) and compute the mode/median inter-edge period $T$ (ignoring cycle-0 startup offset: e.g., `sar12` has `1.85 ns`, then `412.45 ns`, `824.95 ns`, `1237.45 ns`, ... giving exact $T = 412.5\text{ ns}$ and $t_0 = 412.4\text{ ns}$ or `1.8 ns` aligned to steady pulses!).
     - **Multi-clock / harmonic selection:** When multiple clocks exist, choose the primary fast clock period $T$ (or small LCM $\le 8 T_{\min}$ if harmonic).
   - **Priority 3 — Autonomous oscillation fallback:** Track rising mid-rail crossings of high-activity internal nodes (e.g., PLL VCO/prescaler) if no periodic source is present.

2. **Node Classification (`PerNodeClass`) & Memory-Safe Sparse Waveform Cache (`PerWaveCache`)**
   - Every equation $u \in [1..N]$ is classified into 4 states:
     - `PER_NODE_RAIL`: Grounded DC supply/ground rail or constant DC bias source.
     - `PER_NODE_DC_LATENT`: Flat across the entire period ($\max_\phi |v_u(\phi) - v_u(0)| \le v_{\text{lat}}$). **Stored as 1 scalar `double` — ZERO waveform sample allocation!**
     - `PER_NODE_PER_LATENT`: Swings $> v_{\text{lat}}$ during the period, AND repeats across periods within $v_{\text{per\_tol}}$ ($\max_\phi |W_u^{(m)}(\phi) - W_u^{(m-1)}(\phi)| \le v_{\text{per\_tol}}$).
     - `PER_NODE_ACTIVE`: Aperiodic / modulated / ASRC-coupled / wake-halo node; solved in $A_{AA}$.
   - **CRITICAL MEMORY SCALING FOR SLS ($N = 1.10\text{M}–1.35\text{M}$):**
     - Never allocate $K_{\text{bins}} \times N$ dense double arrays! ($512 \times 1.35\text{M} \times 8\text{ B} = 5.5\text{ GB}$ per buffer → OOM/cache-thrash!)
     - Use an **edge-preserving timestamped sample ring** of accepted `(phi_s, v_s)` samples (downsampling flat quiescent spans where $\max_u |\Delta v_u| < 1\text{ mV}$, preserving every sharp 50–200 ps clock edge with zero edge smearing!).
     - Only store waveform columns for **active-swinging nodes** (compact index `osc_nodes[0..n_osc-1]`) — DC-latent nodes (95%+ of the 65,536 6T SRAM bitcells in `soc_tinycoral_*`) consume **0 bytes** of waveform sample memory.
     - Use `double` for $N \le 100\text{k}$ (full SPICE accuracy on ADC/PLL/RISC-V) and `float` (or `NGSPICE_PER_MAX_MB` cap, default 256 MB) for $N > 100\text{k}$.
     - **Fast $O(1)$ cursor interpolation:** ONE shared phase lookup per micro-step finds `(s0, s1, alpha)` for $\phi(t) = (t - t_0) \bmod T$, then replays `CKTperReplayV[u] = (1-alpha)*W[s0][idx] + alpha*W[s1][idx]` in a contiguous SIMD/OpenMP loop!
   - **Fast 1-Period Qualification for Short-Cycle Decks (`riscv_picorv32_120ns`, 3 cycles):**
     - Default `per_streak = 1` (after 1 clean completed period $[t_0, t_0 + T]$ where end-state matches start-state $|v_u(t_0+T) - v_u(t_0)| \le v_{\text{per\_tol}}$ and no reset/non-periodic PWL fired inside $[t_0, t_0+T]$ for that partition, promote clock-tree / quiescent partitions on period 2, guarded continuously by periodicity-disturbance wake checks + periodic KCL health checks!). For multi-cycle decks (`sdm16`, `sar12_hero`, `ti12`, `soc_tinycoral_io_sram_ecg_300ns`), 2-period waveform comparison (`W^(m)` vs `W^(m-1)`) locks in exact repeatability.

3. **Reduced Active-Submatrix Solver (`klusmp.c`, `cktload.c`, `bsim4_*_glue.h`)**
   - Solve only active rows/cols $A$:
     $$A_{AA}\, x_A(t) = b_A(t) - A_{AP}\, W_P(\phi(t)).$$
   - **CRITICAL ACCURACY REQUIREMENT #1 — Boundary Capacitive Displacement Current:**
     - If a capacitor bridges an active node $a \in A$ and a periodic-replayed node $p \in P$, its Gear/Trap companion current depends on $v_p(t) - v_p(t_{n-1}) = W_p(\phi(t)) - W_p(\phi(t_{n-1}))$, NOT zero!
     - `CKTrhsOld[p]` must hold live $W_p(\phi(t))$, AND boundary capacitors touching $A$ must evaluate with live `v_prev[p] = W_p(\phi(t_{n-1}))` (do NOT reuse stale `Vmacro` in `KLUmatrixRhsCapCache` for oscillating $p \in P$!).
   - **CRITICAL ACCURACY REQUIREMENT #2 — `ASRC`-Safe Active Pinning:**
     - Both `ti12_full_300ns` (`aux_amos`) and `pll_ring_150m_4us` (`pll_amos`) contain 1 `ASRC` (`B` source) inside their PLL VCO.
     - Instead of disabling `COMPFAST` globally when `has_asrc != 0`, **pin all `ASRC`-connected nodes/partitions permanently into `PER_NODE_ACTIVE` ($A$)** so `ASRC` devices are always evaluated accurately while the rest of the circuit (`Xsar_0/1/2`, `Xdig`, decaps in `ti12`; idle `pll_dig_int` in `pll_ring`) sits in $P$ / DC-latent!
   - **BSIM4 SIMD Periodic-Block Skipping:**
     - In both `bsim4_apple_glue.h` (ARM64 primary host) and `bsim4_avx512_glue.h` (x86-64 parity), restrict evaluation during `CKTperLatActive` to `cfIsFastBlk[bi] == 1` (blocks touching $\ge 1$ node in $A$). Blocks whose terminals lie entirely in $P \cup \text{rails}$ execute **zero BSIM4 physics** even while swinging $0 \leftrightarrow V_{DD}$!
     - On wake-up or full sync, invalidate `last_time = -1.0` so woken blocks compute exact operating points at live `CKTrhsOld`.

---

### Pillar B: Synchronized Envelope-Following & Cycle-Jump Engine (`lat_envelope.c` + `dctran.c` — US 8,326,591 B1)

1. **Cycle Detection & Locking**
   - Supports **forced-clock cycles** (e.g., PLL `ref_clk` $T_{\text{ref}} = 26.19859\text{ ns}$ = exact $4 T_{\text{vco}}$ when locked) and **autonomous cycles** (interpolated rising mid-rail crossings of the highest-activity oscillating node, sub-ps precision).
   - **Key insight for `pll_ring_150m_4us`:** When a PLL has a forced reference clock `Vref` ($T_{\text{ref}}$) and an internal prescaler (`÷4`), locking the envelope cycle to **$T_{\text{cycle}} = T_{\text{ref}}$** guarantees that `ref_clk`, `fb`, PFD, charge pump, AND all 4 VCO cycles align in phase at every cycle boundary!

2. **All-Node Periodicity & Smooth-Envelope Safety Gate**
   - At each completed cycle boundary $t_k + T_k$, compute across **ALL $N$ circuit nodes**:
     - Cycle increment: $\Delta x_k = x(t_k + T_k) - x(t_k)$, and $\|\Delta x_k\|_\infty$.
     - Envelope curvature: $\Delta^2 x_k = \Delta x_k - \Delta x_{k-1}$, and $\|\Delta^2 x_k\|_\infty$.
     - Period stability: $|\Delta T_k / T_k| = |T_k - T_{k-1}| / T_k$.
     - **Non-periodic stimulus gate:** Reject jump if any non-periodic `PWL`/step/reset breakpoint or unaligned `SIN` source changes significantly across $[t_k + T_k, t_k + (M+1)T_k]$.
   - **AUTOMATIC PROTECTION OF DIGITAL COUNTERS & CHAOTIC BITSTREAMS:**
     - During `pll_ring_150m_4us` SAR AFC (`0.165–2.523 µs`), the 34-DFF AFC counter toggles on every `ref_clk`/`fb` edge $\implies \|\Delta x_k\|_\infty \approx 1.8\text{ V} \gg \epsilon \implies$ Pillar B stays safely OFF until `afc_done` goes HIGH at `2.523 µs`!
     - On `sdm16_120cyc` and `sar12_*`, comparator/DAC/bit outputs flip by `1.8 V` on non-repeating cycles $\implies \|\Delta x_k\|_\infty \approx 1.8\text{ V} \implies$ Pillar B NEVER corrupts bit-exact SAR codes or 115/115 PDM bits!

3. **Two Synchronized Jump Modes**
   - **Mode 1 — Exact Periodic Lock Replay** ($\|\Delta x_k\|_\infty \le \epsilon_{\text{lock}} \approx 5\times 10^{-4}\text{ V}$, $|\Delta T_k / T_k| \le 10^{-4}$):
     - Jump $M = 2 \to 4 \to 8 \to 16 \to 32$ cycles.
     - `CKTstates[0..3]` at $t_k + (M+1)T_k$ is invariant (identical to $t_k + T_k$) — zero Gear/Trap restart glitch!
   - **Mode 2 — Slow-Envelope Following (US 8,326,591 B1)** ($\|\Delta x_k\|_\infty \le \epsilon_{\text{env}} \approx 0.05\text{ V}$, $\|\Delta^2 x_k\|_\infty \le 0.35 \|\Delta x_k\|_\infty$, $|\Delta T_k / T_k| \le 10^{-2}$):
     - Extrapolate slow-moving nodes (e.g., PLL loop-filter `v(vc)`) across $M = 2..8$ cycles via damped linear/quadratic envelope map:
       $$x_{\text{pred}}(t_k + (j+1)T) = x(t_k + T_k) + j\,\Delta x_k + \tfrac{j(j-1)}{2}\,\Delta^2 x_k^{\text{(damped)}},$$
       with smoothly shifted intra-cycle replay $W_k(\phi) + (x_{\text{pred},j} - x(t_k+T_k))$.
     - **Monotonic Buffered `OUTpData` + Verification Cycle:** Buffer all skipped-cycle output samples `(t_replay, v_replay)` in memory (NEVER emit to `.raw` before verification!). Advance `CKTtime` to post-jump, reset Gear order to 1 (or re-anchor `CKTstates`), run **1 full transient verification cycle**, verify post-jump `||Δx_ver - Δx_pred||` and `|ΔT_ver / T|`:
       - **Pass:** Flush buffered monotonic samples to `OUTpData`, then emit the verification cycle, and allow $M$ to grow.
       - **Fail:** Discard buffered samples, restore pre-jump snapshot (`CKTtime`, `CKTrhsOld`, `CKTstates`), shrink $M$ / enter cooldown, and continue seamlessly in standard transient!

---

## 3. Deck-by-Deck Benchmark Analysis (All 4 Target Classes)

### Master Specification & Baseline Table (N1X Cortex-X925 1T / 5T KLU Baselines)

| Class | Deck | Eqns | Key Devices | `.tran` (`tstep` / `tstop`) | Periodic Source(s) & Period $T$ | Cycles | N1X KLU 1T / 5T | Primary Lever |
|---|---|---:|---|---|---|---:|---:|---|
| **ADC** | `sar12_probe_2cyc` | 1,559 | BSIM4, 1,232 C, 587 R, 0 ASRC | `150p / 825n` | `Vphis` **PWL** $T=412.5\text{ ns}$ (+ `SIN` 151.5 kHz) | 2 | `4.15s / 2.78s` | Pillar A (1T/cycle learn+replay) + DC-lat post-EOC |
| **ADC** | `sar12_hero_16cyc` | 1,559 | BSIM4, 1,232 C, 587 R, 0 ASRC | `150p / 6.6u` | `Vphis` **PWL** $T=412.5\text{ ns}$ (+ `SIN` 151.5 kHz) | **16** | `31.55s / 21.69s` | **Pillar A** (15 replay cycles: clock/boot/bias/post-EOC) |
| **ADC** | `ti12_full_300ns` | 7,221 | BSIM4, 899+ C, 818+ R, **1 ASRC** | `50p / 300n uic` | `VFREF` **PULSE** $T=20\text{ ns}$ (50 MHz; + `SIN` 13.7 MHz) | **15** | `12.65s / 14.48s` | **Pillar A w/ ASRC-pinned $A$** (3× SAR/cal/decaps in $P$/DC) |
| **ADC** | `sdm16_120cyc` | 5,345 | BSIM4, 828 C, 937 R, 0 ASRC | `15.625n / 37.5u` | `Vclk` **PULSE** $T=312.5\text{ ns}$ (3.2 MHz; + `SIN` 26.7 kHz) | **120** | `18.10s / 14.96s` | **Pillar A** (116 post-reset cycles: `phi1/phi2`/sw/bias/`sdm2bin`) |
| **PLL** | `pll_ring_150m_4us` | 1,015 | BSIM4 (161 stdcells + VCO), 8 C, **1 ASRC** | `150p / 4.0u uic` | `Vref` **PULSE** $T_{\text{ref}}=26.1986\text{ ns}$ (38.17 MHz); VCO ~152.7 MHz ($T_{\text{vco}}=6.55\text{ ns}$) | **153 ref / 557 VCO** | `14.29s / 8.99s` | **Pillar B** (post-AFC `3.1–4.0µs` envelope jump on $T_{\text{ref}}$) + **Pillar A w/ ASRC-pinned $A$** (0–3.1µs) |
| **RISCV** | `riscv_picorv32_120ns` | 51,670 | 58,320 BSIM4, 73,964 C, 21,955 R, 16 D, 0 ASRC | `200p / 120n uic` | `Vclk` **PULSE** $T=40\text{ ns}$ (25 MHz, `td=20n`); `Vrst` @ `30n` | **3** | `116.29s / 61.10s` | **Pillar A (`per_streak=1`)** (clk tree + idle DFFs on cycs 2–3) + DC-lat |
| **SLS** | `soc_tinycoral_io_sram_ecg_300ns` | **1.10M** | ~500k+ BSIM4 (8× 1024×8 6T SRAM + 72 IO + ECG), 61 D, 0 ASRC | `1n / 300n uic` | `Vclk` **PULSE** $T=40\text{ ns}$ (25 MHz, `td=20n`); `Vrst` @ `12n` | **7** | *(baseline by `@per-verifier`)* | **Pillar A (sparse cache!)** + DC-lat (>95% SRAM/IO/clktree in $P$/DC for 6/7 cycs) |
| **SLS** | `soc_tinycoral_ecg_1p18m_probe_50ns` | **1.35M** | **1,180,616 BSIM4** (79,303 stdcells + 8× SRAM + 72 IO + ECG), 0 ASRC | `1n / 50n uic` | `Vclk` **PULSE** $T=40\text{ ns}$ (25 MHz, `td=20n`); `Vrst` @ `12n` | **1.25** | *(baseline by `@per-verifier`)* | DC-lat `COMPFAST` + **zero-overhead sparse cache** (avoid RAM blowup; 1.25 cycs < 1 full replay) |

---

### Exact `compare_raw.py` Pass/Fail Accuracy Contracts (MUST NEVER BE VIOLATED!)

| Deck / Class | Exact Pass Criteria in `ngspice-bench/scripts/compare_raw.py` | Saved Signals & Special Checks | Design Guardrail |
|---|---|---|---|
| **`sar12_probe_2cyc`** / **`sar12_hero_16cyc`** | `t_cov < 1e-6` **AND** **100% bit-exact 15-bit redundant SAR codes** (`2/2` or `16/16` sampled at `(c+0.98)*412.5ns`) **AND** `eoc_max_dt_ps < 500 ps` **AND** post-5ns worst `rel_rms < 0.05` | `v(vip/vin/phi_s/comp_clk/eoc)`, `i(Vvdd)`, `v(bit_0..14)` | **NO Pillar B cycle jump.** Keep comparator (`sa_dt_lv`), CDAC, and `bit_0..14` in active set $A$ whenever switching. Detect `Vphis` **PWL** $T=412.5\text{ ns}$. |
| **`ti12_full_300ns`** | `t_cov < 1e-6` **AND** **`worst_rel_rms <= 1e-3`** (0.1% across ALL 19 saved signals!) | `v(vip/vin/fref/phi_s/vsh_p/cal_lock)`, `i(VVDD)`, `v(dout_0..11)` | **Strictest RMS deck (0.1%)!** Use tight `v_per_tol <= 1e-4 V` on analog/saved nodes; pin `ASRC` (`aux_amos`) + PLL VCO in $A$; keep `i(VVDD)` accurate via clean wake/boundary load. |
| **`sdm16_120cyc`** | `t_cov < 1e-6` **AND** **115/115 bit-exact PDM bits** (`v(xdut.dac_p)` at `(k+0.85)*312.5ns`, $k=5..119$) **AND** `sdm_pdm_max_dt_ps < 500 ps` **AND** analog nodes (`vout1/2_p/n`, `vin_p/n`) `rel_rms <= 0.01` **AND** ideal-DAC Sinc³ `corr >= 0.99` | `v(vin_p/n, clk, xdut.phi1/2, xdut.dac_p/n, xdut.vout1/2_p/n, xdut.pdm_bit, dout_0, dout_valid)`, `i(Vvdd)` | **NO Pillar B cycle jump.** `phi1/phi2` non-overlapping clock gen, switch drivers, bias OTAs, and quiescent `sdm2bin` blocks are strictly $312.5\text{ ns}$-periodic for 116 post-reset cycles! |
| **`pll_ring_150m_4us`** | `t_cov < 1e-6` **AND** `code_final == 31` **AND** `t_afc_diff_ns < 20 ns` (`t_afc ≈ 2.523 µs`) **AND** `pll_vc_err_mv < 10 mV` (`vc_final ≈ 0.955 V`) **AND** `pll_fout_rel_err < 0.002` (0.2% of `152.75 MHz`) **AND** `v(vc)` `rel_rms <= 0.02` | `v(vc, out, fb, ref_clk, vc_hold, afc_done, code_0..5)`, `i(Vvdd)` | **NEVER jump during AFC (`0–2.523 µs`)** — all-node `||Δx||_inf` gate blocks jumping while 34-DFF AFC counter toggles! Unlock Pillar B during post-AFC lock/settling (`3.1–4.0 µs`, $T_{\text{cycle}} = T_{\text{ref}} = 26.1986\text{ ns} = 4 T_{\text{vco}}$). Pin `ASRC` (`pll_amos`) in $A$ for Pillar A during `0–3.1 µs`! |
| **`riscv_picorv32_120ns`** | `t_cov < 1e-6` **AND** **3/3 exact cycles** (`30ns, 70ns, 110ns`) on `rst, valid, instr, addr[7:0], wstrb[3:0], wdata[7:0], gpio_we, gpio[7:0], trap` **AND** post-1ns `rms / 5.0 <= 0.01` (50 mV RMS) across all 34 voltage nodes | `v(clk, resetn, trap, mem_valid, mem_instr, gpio_we)`, `i(Vvdd)`, `mem_addr_lo[7:0]`, `gpio_out[7:0]`, `mem_wdata_lo[7:0]`, `mem_wstrb[3:0]` | Only 3 cycles (`20/60/100 ns`), `resetn` at `30 ns`! Must align $t_0 = 20\text{ ns}$ and allow `per_streak = 1` so clock tree + idle flops replay on cycles 2–3 (`60–120 ns`) without waking on the `60, 80, 100 ns` clock edges! |
| **`soc_tinycoral_io_sram_ecg_300ns`** & **`1p18m_probe_50ns`** | Compared against `build-base` `.raw` via `compare_raw.py` default: `t_cov < 1e-6` **AND** `worst_rel_rms <= 1e-3` across all saved signals | `v(vdd, clk_pad, rst_n_pad, analog_pad_5, bidir_pad_15)`, `i(Vvdd, Vvdd_afe, Vvdd_adc)` (+ `clk_root`, `rst_n` on 1.18M) | **Sparse cache mandatory!** `1.10M–1.35M` eqns → zero waveform allocation for DC-latent SRAM cells! On `300ns` (`Vrst` @ `12ns`, `Vclk` @ `20ns` $T=40\text{ ns}$, 7 cycles), 6 of 7 cycles replay >95% of chip! |

---

## 4. Deep-Dive Periodic Locality & Bottleneck Map

1. **ADC (`sar12_hero_16cyc`, `ti12_full_300ns`, `sdm16_120cyc`)**
   - **`sdm16_120cyc`** is the purest Pillar A ADC target: 120 identical $312.5\text{ ns}$ clock cycles (`116` post-reset). `phi1`/`phi2` non-overlapping clock gen, 32 CMOS switches + 2 bootstrap drivers, bias OTAs, MIM decaps, and quiescent MSB/clocked logic of `sdm2bin_16b_1v8` are strictly periodic or DC-latent; only the 2 SC integrators + comparator + active LSB counter are aperiodic.
   - **`ti12_full_300ns`**: `fref` toggles 15 times ($T = 20\text{ ns}$). Golden waveforms confirm `phi_s` has not yet risen and `cal_lock < 0.08 V` over `0–300 ns`, meaning the 3 SAR ADC channels (`Xsar_0/1/2`), `ti_cal_mux_m3`, trim DACs, and 94 decap blocks are massively DC-latent or $20\text{ ns}$-periodic while `Xpll` spins up. **Unlocking `COMPFAST-Periodic` with `ASRC` pinned in $A$** is the #1 key to speeding up `ti12_full_300ns`!
   - **`sar12_hero_16cyc`**: `Vphis` is a 16-cycle **PWL** ($T = 412.5\text{ ns}$). Each cycle finishes EOC around `277.8 ns`, leaving `134.7 ns` (33% of every cycle) completely quiescent, plus bootstrap/clock/bias blocks repeat across cycles 1..15.

2. **PLL (`pll_ring_150m_4us`)**
   - Golden trajectory breakdown (total `557` VCO cycles, `153` `ref_clk` cycles, `30,588` raw points):
     - **`0.00–0.165 µs`**: Startup/reset (`rst_n` rises `120–121 ns`).
     - **`0.165–2.523 µs` (63% of time, 6 SAR AFC steps @ 393 ns each):** `code: 0 → 32 → 16 → 24 → 28 → 30 → 31`, `vc` held ~0.79–0.82 V, VCO runs 112–147 MHz while 34-DFF AFC counter counts edges. **Lever:** Pillar A (`COMPFAST-Periodic` with `ASRC` `pll_amos` + VCO + prescaler in $A$, keeping idle `pll_dig_int` stdcells latent between `ref_clk`/`fb` edges).
     - **`2.523–3.10 µs` (14% of time):** `afc_done` rises (`2.523 µs`), `vc` slams down to `0.28 V` then overshoots to `1.09 V`. Full transient.
     - **`3.10–4.00 µs` (23% of time, 34 `ref_clk` cycles = 136 VCO cycles):** Locked to $T_{\text{ref}} = 26.1986\text{ ns} = 4 T_{\text{vco}}$ (`152.75 MHz`), `vc` settles smoothly `1.05 → 0.955 V` with `max|dT/T| < 6e-3`, all 161 stdcells either DC-constant or $T_{\text{ref}}$-periodic. **Lever:** **Pillar B (US 8,326,591 B1 synchronized envelope cycle-jumping on $T_{\text{cycle}} = T_{\text{ref}}$)** — skips ~20–28 `ref_clk` cycles (80–112 VCO cycles) in 4–6 verification cycles!

3. **RISC-V (`riscv_picorv32_120ns`)**
   - 51,670 eqns, 58,320 BSIM4 MOSFETs, `T = 40 ns` (`td = 20 ns`, 3 cycles: `20/60/100 ns`), `resetn` at `30 ns`.
   - Under DC-latency, all clock buffers and ~1,500+ DFF clock pins wake on every `20/40/60/80/100 ns` edge.
   - With Pillar A (`t0 = 20 ns`, `per_streak = 1`), the clock tree + non-switching DFFs & combinational cones replay cleanly across cycles 2–3 (`60–120 ns`), keeping $A_{AA}$ down to the small actively-switching instruction-fetch datapath (fetching `0x00: ADDI x1,x0,0x5A`) right through the `60, 80, 100 ns` clock edges!

4. **SLS (`soc_tinycoral_io_sram_ecg_300ns` & `soc_tinycoral_ecg_1p18m_probe_50ns`)**
   - **`soc_tinycoral_io_sram_ecg_300ns` (1.10M eqns, 7 clock cycles @ $T = 40\text{ ns}$):** `rst_n_pad` releases at `12–13 ns` *before* the first clock edge at `20 ns`! All 8× 1024×8 6T SRAM arrays (~400k MOSFETs) + 72 IO/filler pads are DC-latent, while the clock pad/buffers (`x_clk_pad`, `x_clk_rep_0`, `x_clk_root_buf`) and SRAM clock periphery are **100% periodic** across cycles 1..6 (`60–300 ns`, **80% of the simulation**). Combined DC-latent + Periodic-latent (`COMPFAST-Periodic` with sparse oscillating-node cache) shrinks the solved active set from 1.10M eqns to just the settling ECG analog macro (~few thousand eqns)!
   - **`soc_tinycoral_ecg_1p18m_probe_50ns` (1.35M eqns, 1.18M BSIM4, 1.25 clock cycles):** Stops at `50 ns < 20 + 40 ns`, so Pillar A cannot replay yet; sparse cache ensures `< 10 MB` overhead and zero regression while DC-latent `COMPFAST` accelerates the quiescent spans.

---

## 5. Actionable Engineering Checklist for Implementation Peers

- **`@per-arch` (`periodic_latency.h`, `opt_config.h`, `cktdefs.h`, `opt_runtime.*`):**
  - Include `PerNodeClass` (`RAIL`, `DC_LATENT`, `PER_LATENT`, `ACTIVE`), sparse oscillating-node waveform cache descriptor (zero sample memory for DC-latent nodes at $N > 100\text{k}$), `per_streak` default `1` (configurable), and `has_asrc` active-pinning support flag.
- **`@per-cache` (`lat_periodic.c`):**
  - Detect **repeating `PWL`** clocks (for `sar12_*` $T=412.5\text{ ns}$) in addition to `PULSE` (`ti12`, `sdm16`, `pll_ring`, `riscv`, `soc_tinycoral_*`) and prefer fast clock `PULSE`/`PWL` over slow analog `SIN`!
  - Use **sparse oscillating-node storage** on exact edge-preserving timestamped samples (never allocate $K \times 1.35\text{M}$ dense arrays!).
  - Pin `ASRC` nodes in `PER_NODE_ACTIVE` so `ti12_full_300ns` and `pll_ring_150m_4us` run Pillar A safely.
- **`@per-env` (`lat_envelope.c` + `dctran.c`):**
  - Gate cycle-jumping on **all-node** `||Δx||_inf` so PLL AFC digital counters (`0.165–2.523 µs`), SDM PDM bits, and SAR codes are 100% immune from premature jumps.
  - Anchor PLL envelope jumping to $T_{\text{cycle}} = T_{\text{ref}} = 26.1986\text{ ns}$ (4 VCO cycles) once `||Δx||_inf` drops after AFC lock (`~3.1 µs`), with buffered monotonic `OUTpData` flush ONLY after verification passes!
- **`@per-solver` (`klusmp.c`, `cktload.c`, `bsim4_*_glue.h`):**
  - Ensure boundary `CAP` displacement current uses live `W_p(\phi(t)) - W_p(\phi(t_{n-1}))` (no stale `Vmacro` in `KLUmatrixRhsCapCache` for oscillating $p \in P$!).
  - Allow `COMPFAST-Periodic` when `has_asrc != 0` by keeping `ASRC` nodes in active set `A` (`is_f[u] = 1`).
  - Skip BSIM4 blocks fully inside $P \cup \text{rails}$ in BOTH `bsim4_apple_glue.h` and `bsim4_avx512_glue.h`; reset `last_time = -1.0` on wake/sync.
- **`@per-verifier`:**
  - Validate ALL 4 classes (ADC, PLL, RISCV, SLS) against `compare_raw.py` contracts above (15-bit SAR exact, `ti12 <= 1e-3`, 115/115 SDM PDM exact, PLL `code=31` / `t_afc < 20ns` / `vc < 10mV` / `fout < 0.2%`, RISC-V 3/3 cycles + `<= 0.01`, SLS `<= 1e-3` vs `build-base`).

---

## 6. V2 Deep Periodicity & SLS-First Bottleneck Audit (Measured Data!)

### 6.1 Primary Target: SLS (`soc_tinycoral_io_sram_ecg_300ns`, 1.10M eqns, & `1p18m_probe_50ns`, 1.35M eqns)

#### Exact Architectural Breakdown of `soc_tinycoral_io_sram_ecg_300ns` (`1,101,905` eqns, `6.06M` orig NNZ, `7.90M` KLU NNZ)
- **8× 1024×8 6T SRAM (`sram1024x8m8wm1`)**: `8 × 57,176 = 457,408` BSIM4 MOSFETs (**>95% of the chip!**). In `chip_top_io_sram_ecg.spice`, `CEN/GWEN` are pulled HIGH (`R_slice_hi` to `VDD`) and `clknet_1_{0,1}_leaf_clk_root` are pulled LOW (`R_slice_lo` to `0`) — **ALL 8 SRAM macros (~1.08M eqns) are 100% DC-latent after UIC startup!**
- **72 IO/ESD/Filler Pads**: `~12,000` BSIM4 MOSFETs — `x_clk_pad` + `x_clk_rep_0` + `x_clk_root_buf` (~150 nodes) toggle **100% periodically at `T = 40 ns` (`td = 20 ns`, 7 cycles across `0–300 ns`)**; `x_rst_n_pad` settles permanently after `13 ns`; all remaining 70 pads are DC-latent!
- **ECG/SAR Analog Macro (`ccia_flip_3v3_holter_10b_mim`)**: ONLY **`2,874` BSIM4 MOSFETs** (**0.6% of total FETs!**), clocked by a pulled-low net, slowly settling its analog bias (`v(analog_pad_5)` `vcm` + `vout_p/n`).
- **Measured v5 Periodic Classification (`120ns` 5T):** `lat = 98.7%` (`per = 138`, `dc = 1,086,310`, `act = 13,948` = **1.27% active!**).
- **WHY v5 ONLY GOT 1.16× (`146.59s -> 126.37s`) WHEN 98.7% OF THE 1.10M CHIP IS LATENT — 7 EXACT $O(N)$ (`N = 1.10M`) BOTTLENECKS FOUND IN THE HOT PATH!**

| # | Exact File & Line | Hidden $O(N)$ / $O(n_{\text{Elig}})$ Work Executing on **EVERY** `1.10M` Micro-Step or Burst! | Measured / Estimated Cost @ `N=1.10M` | V2 Fix |
|---|---|---|---|---|
| **1** | `dctran.c:4722–4735` | `memcpy(CKTmrVprev2, CKTmrVprev1, 1.1M*8)` + `memcpy(CKTmrVprev1, CKTrhsOld, 1.1M*8)` + `for (u=1..1.1M) quiet_streak[u]` on **EVERY micro-step**! | **~27 MB DRAM R/W per micro-step!** | During `CKTmrSubActive`, update ONLY `fast_rhs[0..nF-1]` (and `osc_nodes[0..n_osc-1]` if periodic)! Skip full-array `memcpy` & `quiet_streak` scan! |
| **2** | `dctran.c:4068` (`ta_sol_save`) | `memcpy(CKTtaSol[0], CKTrhsOld, 1.1M*8)` on **EVERY accepted micro-step**! | **~18 MB DRAM R/W per micro-step!** | Only update `fast_rhs[0..nF-1]` in `CKTtaSol[0]` during micro-steps (copying frozen entries once at burst entry, or rotating + patching `nF` entries)! |
| **3** | `capload.c:360–415` (`CAPaccept`) & `capload.c:633–655` (`KLUmatrixRhsCapCache`) | **5 full `for (i=1..1.1M)` loops** + `2× memcpy(1.1M*8)` (`CAPmrQnode`) + `CAPmrVhist` `memcpy(1.1M*8)` + `rhs_c[1..1.1M]` rebuild on **EVERY accepted micro-step**! | **~70 MB DRAM R/W per micro-step!** | Add `CKTmrSubActive` fast path in `CAPaccept` & `KLUmatrixRhsCapCache`: loop ONLY over `fast_rhs[0..nF-1]` (+ oscillating boundary `P` nodes) — 100× less memory traffic! |
| **4** | `bsim4_apple_glue.h:2961` (`latentSync`) | `int sub_only = (cf_active && !cktPerLatActive(ckt) && ...)` — **disabled `sub_only` during `CKTperLatActive`!** Forces scanning ALL `1.10M` nodes on EVERY Newton iter! | **~500k–1.1M node checks per Newton iter!** | Keep `sub_only = 1` during `CKTperLatActive` and scan ONLY `fast_rhs[0..nF-1]` **PLUS** the tiny `osc_nodes[0..n_osc-1]` list (~138–8k nodes instead of `1.10M`)! |
| **5** | `bsim4_apple_glue.h:3285 & 3309` (`build_cf_list`) | `memset(cfIsFastInst, 0, nElig)` + `for (idx=0..nElig)` (`nElig ≈ 470k–1.18M` FETs) on every burst entry! | **O(nElig) scan every burst!** | Clear `cfIsFastInst` via previous `cfFastList` (`O(n_fast_inst)`), track `uninit_list` instead of scanning all `nElig`, AND keep bursts long! |
| **6** | `dctran.c:4754` & `lat_periodic.c:3004` (`verify_interval=16`, `eff_cf_M=32`) | Exits periodic burst every **16–32 steps** (`verify_interval=16` forces full `1.10M` step + `1.10M` `memcpy(CKTmrVmacro)` + `470k` `latentSync` wake pass + `1.10M` full KLU load/solve!). | **Throws away 50%+ of speedup on burst-exit churn!** | Increase `NGSPICE_PER_MAX_BURST = 256` (full cycles!) and `verify_interval = 128` (or once per period boundary!). |
| **7** | **Pillar B Cycle-Skipping on SLS (`lat_envelope.c`)** | On `soc_tinycoral_io_sram_ecg_300ns`, cycles `2..7` (`100–300 ns`, **67% of sim time**) have **IDENTICAL 40 ns clock waveform** + smoothly settling ECG analog macro (`v(analog_pad_5)` smoothly exponential, zero digital state flips!). | **Can skip 3–5 full 40 ns cycles!** | Enable Pillar B Mode 2 **Slow-Envelope Following** on SLS (`T = 40 ns`, sparse oscillating-node replay for `n_osc`, linear/exponential extrapolation for slow ECG analog nodes + 1-cycle verified transient check)! |

> **Full-Chip 1.35M SLS (`soc_tinycoral_ecg_1p18m_probe_50ns` & `boot_136us`):** Notice from `/tmp/n1x_sls_universal_nogpu.json` that on `1p18m_probe_50ns` (5T, `1704s` total), **KLU numeric factorization is 78% of runtime (`fac = 1329.86s`, `load = 235.64s`, `slv = 93.50s`)**! On `boot_136us` (`T = 100 ns`, 1,364 cycles; SPI burst `575 ns – 53.5 µs` @ `T_spi = 200 ns = 2T`), both **2T harmonic periodicity**, **Phase-Indexed Periodic LU/Chord Reuse** (`klusmp.c`), and **O(|A|) `COMPFAST-Periodic`** directly crush the `78%` KLU factorization wall!

---

### 6.2 Measured Wall-Time Breakdown & Periodicity Spectrum (Secondary Decks: ADC, PLL, RISC-V)

| Deck | N1X 1T Wall | `load` (%) | `fac` (%) | `solve` (%) | `trunc` (%) | `iters` (`rej`) | Exact V2 Root Cause & Lever |
|---|---:|---:|---:|---:|---:|---:|---|
| **`riscv_picorv32_120ns`** | `116.22s` | `21.8s` (19%) | **`78.0s` (67%)** | `12.9s` (11%) | `1.4s` | `4,996` (93) | **67% KLU refactor!** V1 woke 7,733 nodes & caused 78 KLU submatrix cache misses. **V2 Levers:** (1) **Phase-Indexed Periodic LU/Chord Reuse** across 40ns cycles (`L(phi)U(phi)` cuts 78s factor!), (2) stabilize `is_f` mask (no thrashing wakes), (3) `per_lat_predict_step` warm-start at 60/80/100ns edges. |
| **`sdm16_120cyc`** | `18.09s` | `8.97s` (50%) | `4.71s` (26%) | `3.39s` (19%) | `0.28s` | `69,106` (2,805) | **EXACT DISCOVERY (`PER_DEBUG`):** Golden PDM bits match **lag-1 only `29.8%`**, **lag-2 `52.2%`**, and **2-template (`0`/`1`) `76.1%`!** V1 (`1T` single-template) saw `per` oscillate `510 <-> 269` every flip, locking only `~10%` of nodes! **V2 Lever:** **2-State / K-Template Conditional Cache (`K=4`) + `2T` Harmonic Bank** unlocks the entire digital/switch/DAC-driver half of `sdm16`! Plus **Phase-Indexed Periodic LU Reuse** cuts `4.71s` factor + `2,805` rejections! |
| **`sar12_hero_16cyc`** (`probe_2cyc`) | `31.53s` (`4.14s`) | **`22.7s` (72%)** | `3.80s` (12%) | `2.52s` (8%) | `1.15s` | `198,083` (4,803) | **EXACT BUG FOUND (`PER_DEBUG`):** `per_detect_pwl_period()` measured `T = 410.6 ns` (the Cycle-0 startup diff `412.4 - 1.8 = 410.6 ns`) instead of the **TRUE steady period `T = 412.5 ns`** (`824.9 - 412.4 = 412.5 ns`, exact for all 15 subsequent cycles)! That **1.9 ns/cycle phase error** smeared every waveform and dropped `lat` to **1.4%**! **V2 Fix:** Use **mode/median** (or last-edges) in `per_detect_pwl_period()` -> exact `T = 412.5 ns, t0 = 412.4 ns` -> unlocks all 15 conversion cycles (`clock/boot/bias/post-EOC`) + `per_lat_predict_step` cuts `198k` iters! |
| **`ti12_full_300ns`** | `12.63s` | `7.21s` (57%) | `2.26s` (18%) | `0.99s` (8%) | `0.64s` | `17,361` (303) | **`lat = 77.6%` (`per=633, dc=4961`) ALREADY!** Lost speedup ONLY because 40 wakes demoted 4,182 nodes & caused `631/669` KLU submatrix cache misses (`replay=0.9%`). **V2 Fix:** Monotonic/stable active mask (`is_f` cache hit `>90%`), higher burst length `M_per=128`, non-permanent transient wake -> immediately turns `77.6%` latent into **1.5×–2× speedup**! |
| **`pll_ring_150m_4us`** | `14.28s` | **`11.26s` (79%)** | `1.23s` (9%) | `0.89s` (6%) | `0.29s` | `143,267` (2,556) | **Timeline:** AFC (`0.165–2.523 µs`, **62% of runtime**) holds `vc ≈ 0.80V` constant across 6 × 393ns bands (`code = 32, 16, 24, 28, 30, 31`); Pull-in (`2.52–3.15 µs`, 15%); Locked (`3.15–4.00 µs`, **23%**). **V2 Levers:** (1) Fix cycle-splice seam bug (`[0, T)` clean trim -> zero duplicate `v(out)` edges!), (2) `per_env_clamp_delta()` exact cycle alignment, (3) Lock Replay `M=4..16` (`3.15–4.00µs`) + tighter Pull-in Envelope Following (`2.70–3.15µs`), (4) **AFC VCO-periodic acceleration**: inside each 393ns AFC band, the 7-stage VCO (`~50%` of BSIM4 load) runs at constant frequency $T_{\text{vco}}$ while `vc` is held by `vc_hold=1.8V` — either skip VCO+prescaler blocks via autonomous $T_{\text{vco}}$ periodic replay while only the 34-DFF counter steps, or use Phase-Indexed Periodic LU + warm-start predictor! |

