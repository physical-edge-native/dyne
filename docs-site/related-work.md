# Related work

The individual elements have prior work; Dyne studies their combination on real
devices, checked bit for bit. Where a closer comparison is useful, it
is in [docs/design/2026-11-17-state-of-the-field.md](https://github.com/physical-edge-native/dyne/blob/main/docs/design/2026-11-17-state-of-the-field.md).

- **Bit-for-bit tests across decompositions.** Climate models routinely check
  that a run split over a different number of processes gives bit-for-bit
  identical results (the PEM test, and the exact-restart test ERS, of the CIME
  test system used by E3SM and CESM;
  <https://esmci.github.io/cime/versions/master/users_guide/testing.html>).
  Dyne applies the same criterion to a solution split over devices that
  exchange messages over a lossy network and may join or leave while running.
  Split solutions that are reproducible regardless of the decomposition are
  also used in ocean and climate models (Hallberg and Adcroft, "An order-invariant real-to-integer conversion sum", *Parallel
  Computing* 40, 2014).
- **Deterministic simulation testing.** FoundationDB (Zhou et al., "FoundationDB:
  A Distributed Unbundled Transactional Key Value Store", *ACM SIGMOD* 2021) and
  TigerBeetle (VOPR, <https://docs.tigerbeetle.com/about/vopr>) run their
  production code in a simulator that controls time, network and faults from a
  seed. Their pass criteria are invariants of a database; Dyne's is equality
  with a numerical reference, and it also compares the simulator with hardware.
- **Multi-node deterministic emulation.** Renode (Antmicro,
  <https://renode.io>) emulates several embedded devices, including their
  radio, deterministically under one virtual clock. It emulates whole devices
  at instruction level and is therefore more faithful than Dyne's simulator,
  which runs only the solver.
- **Placing tasks by space.** DDFlow (Noor, Tseng, Garcia and Srivastava,
  "DDFlow: visualized declarative programming for heterogeneous IoT networks",
  *ACM/IEEE IoTDI* 2019) binds data-flow tasks to spatial regions and places
  them under network constraints. Dyne does not yet place regions
  automatically.
- **Coupling learned and classical subdomains.** Landajuela, "Robin-Neumann
  Coupling of PINN and FEM Solvers: A Steklov-Poincaré View, with Application to
  Fluid-Structure Interaction with Contact" (arXiv:2606.14181, 2026) analyses the
  convergence of coupling a physics-informed network with a finite-element
  subdomain. Dyne mixes such solvers in time-dependent runs, for which it has
  experimental stability maps but no theorem yet.
- Amorphous and aggregate computing program many locally communicating devices
  placed in space (Abelson et al., "Amorphous Computing", *Commun. ACM* 43(5),
  2000; Beal, Pianini and Viroli, "Aggregate Programming for the Internet of
  Things", *IEEE Computer* 48(9), 2015).
- Distributed estimation of fields governed by partial differential equations,
  where each node holds only a local subsystem (Khan and Moura, "Distributing the
  Kalman Filter for Large-Scale Systems", *IEEE Trans. Signal Processing* 56(10),
  2008; Battistelli et al., *IEEE Trans. Automatic Control* 62(7), 2017).
- Indoor airflow and temperature models fitted to sensor data (computational
  fluid dynamics combined with data assimilation) run on one computer that
  collects the data; Dyne keeps the fitted state on the devices.
