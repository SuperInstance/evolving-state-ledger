// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use evolving_state_ledger::{Frame, LedgerState};
    let frame = Frame {
        budget_c: 8.0,
        floor_h: 1.0,
        deadband: 0.01,
        snap: 0.5,
        decay: 1.0,
    };
    let mut s = LedgerState::new(2, frame).unwrap();
    println!("{:?}", s.propose(&[0.1, -0.1]).unwrap());
    println!("gamma {} headroom {}", s.gamma(), s.headroom());
}
