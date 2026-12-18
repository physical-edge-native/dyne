//! G1's condition P0 (issue #487; design record `docs/design/2026-12-18-g1-room-airflow.md`, section 1):
//! the order of accuracy of `dyne_native::flow3d` against fully developed square-duct flow. Prints the
//! relative L2 error of the axial velocity for ducts of 8, 16 and 32 cells (tau 0.8) and the observed
//! orders; P0 holds when every order lies in [1.8, 2.2].

use dyne_native::flow3d::duct_error;

fn main() {
    let sizes = [8usize, 16, 32];
    let e: Vec<f64> = sizes.iter().map(|&n| duct_error(n, 0.8)).collect();
    println!("G1 P0: square-duct flow, lattice Boltzmann D3Q19 BGK, tau 0.8, half-way bounce-back walls");
    for (n, err) in sizes.iter().zip(&e) {
        println!("duct {n:>2}x{n:<2} cells: relative L2 error {err:.6e}");
    }
    let orders: Vec<f64> = e.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
    for (i, o) in orders.iter().enumerate() {
        println!("order {}->{}: {o:.3}", sizes[i], sizes[i + 1]);
    }
    let ok = orders.iter().all(|o| (1.8..=2.2).contains(o));
    println!("P0 {}", if ok { "holds (every order in [1.8, 2.2])" } else { "FAILS" });
    if !ok {
        std::process::exit(1);
    }
}
