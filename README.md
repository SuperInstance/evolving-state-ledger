# evolving-state-ledger

Constraint-native evolving state: a ledger for state that lives outside a
model's forward pass — an external field/scratch-paper (ExoJ-style), a cell
spreadsheet (quilt-style), agent memory, or the growing cache beside a
fixed-state hybrid model such as LiquidAI's LFM family.

## Why

Hybrid models like LFM already solved half the blow-up problem internally:
in LFM2.5-24B-A2B, 30 of 40 layers are gated short convolutions whose state
is a constant **368,640 bytes** no matter how long the conversation runs;
only the 10 GQA layers grow, at **20,480 bytes/token** of KV (2.68 GB at
128k context). The other half — the *external* evolving state an agent
accumulates turn after turn (field writes, cell updates, memory) — usually
has no law at all. In simulation (256-dim state, 100,000 turns, small biased
updates), unconstrained additive accumulation reached **||x|| = 200.17**
(bias alone accounts for 200: blow-up is linear in turns, not noise).

This crate is the law for that state, in the SuperInstance constraint
vocabulary: frame before generation, `gamma + H = C`, floor, deadband,
tells, refusal-by-construction.

## The frame

| Field | Meaning |
|---|---|
| `budget_c` | Total budget C. `gamma = ||x||^2` held in state, `H = C - gamma` headroom. |
| `floor_h` | Minimum headroom. Enforced by construction: writes project onto the ball of radius `sqrt(C - floor)`. A projection is a *counted refusal*, never silent. |
| `deadband` | Writes happen only when accumulated pending-delta norm crosses it. Sub-deadband deltas are **carried, not dropped**, and flush as one write. |
| `snap` | Invariant checks are snap-timed: due when accumulated motion crosses `snap`, bounding undetected motion by `snap`. |
| `decay` | Per-turn forgetting as a ledgered credit back to headroom. |

Plus `take_dirty()`: the set of coordinates a write actually changed, so an
incremental engine (quilt Phase A style — dirty-mark + topological
stabilization; measured 416x on a 1,000-cell chain edit in quilt) recomputes
only dirty cells instead of the whole field.

## Measured (Thor, CPU, numpy simulation, 100k turns, 256-dim)

Stream: per-turn delta norm ~0.0045 typical, 2% large events (0.05), constant
bias 0.002/turn. Budget C=1, floor 0.1.

| Policy | Writes | Checks | Final ||x|| | Direction cos vs unconstrained |
|---|---|---|---|---|
| Unconstrained additive | 100,000 | — | **200.17** | 1.0 (by def.) |
| Ledger, deadband 0 | 100,000 | 100,000 | 0.9487 | 0.991 |
| Drop sub-deadband (0.005) | 2,340 | 5,033 | 0.2560 | **0.431** |
| **Carry deadband 0.02** | **12,341 (12.3%)** | **5,033 (5.0%)** | 0.9473 | **0.991** |
| Carry deadband 0.1 | 2,323 (2.3%) | 5,033 | 0.9402 | 0.993 |

Floor violation at every snap check: <= 2.2e-15 (rounding). Deadband-with-carry
is the load-bearing detail: dropping small deltas saves the same writes and
destroys fidelity (cos 0.43); carrying them preserves it (cos 0.991).

Decay sizing is a tell, not a detail: at decay 0.9995, 98.9% of writes were
projected (state pinned at budget boundary — direction survives, magnitude
information does not); at decay 0.995, 0% projected, ||x|| = 0.416, cos 0.976.
A saturated ledger means budget/decay are mis-sized for the stream.

## Usage

```rust
use evolving_state_ledger::{Frame, LedgerState, Outcome};

let frame = Frame { budget_c: 1.0, floor_h: 0.1, deadband: 0.02, snap: 0.1, decay: 0.995 };
let mut state = LedgerState::new(256, frame).unwrap();
match state.propose(&delta).unwrap() {
    Outcome::Carried { .. } => {}                    // below deadband; accumulating
    Outcome::Written { projected } => {
        let dirty = state.take_dirty();              // recompute only these cells
        if projected { /* budget refused part of the write: a tell */ }
    }
}
if state.check_due() {
    let check = state.verify();                      // gamma, H, drift, floor_ok
    assert!(check.floor_ok);
}
```

LFM-style state accounting is included as pure arithmetic:
`accounting::conv_state_bytes(30, 2048, 3, 2) == 368_640`,
`accounting::kv_bytes_per_token(10, 8, 64, 2) == 20_480`.

## Honest limitations

- The budget is a Euclidean ball: it bounds total mass, not per-coordinate
  ranges, sparsity, or semantics. Inside budget != correct.
- Projection preserves direction, not magnitude. Saturation is a sizing tell.
- Carry delays small writes; call `flush()` when latency matters.
- Simulation numbers are from a synthetic stream, not a live LFM: no LFM
  weights were present on the Thor at measurement time (liquid-lab/models
  empty, Ollama has no LFM). The harness wraps any delta stream; wiring it
  to a live LFM + ExoJ field is the next step, not a claim made here.
- `gamma + H = C` holds to f64 rounding (~1e-15), reported as `drift`.

Zero dependencies. MIT.
