//! Shared constants of the solver ("actor") interface.
//!
//! A solver is a WebAssembly module whose exported functions the host calls. The host and
//! the solver both depend on this module, so configuration keys, face numbers and return
//! codes are written down once.
//!
//! - The top level holds the configuration keys of the flocking agent
//!   (`swarm-agent-actor`, run by `dyne-swarm-sim`), set with `dyne_cfg(key, value)`.
//! - [`field2d`]: face numbers, face kinds and return codes shared by the 2D field solvers
//!   (`heat2d-actor`, `wave2d-actor`, `sdf2d-grid-actor`, `imu-fusion-actor`) and their
//!   hosts (`dyne-sim2d`, the firmware).
//! - [`sdf2d`], [`wave2d`], [`imu`], [`vib`], [`split`]: configuration keys of individual solvers.
//!
//! The 1D solvers (`heat1d-actor`) use a smaller interface without mailboxes; it is
//! described in `docs/en/tutorial.md` and loaded by `dyne_core::actor`.
//!
//! ## The 2D interface, in the order a host calls it
//!
//! 1. `dyne_cfg(key, value)` for each configuration value (kept across re-initialisation);
//! 2. `dyne_set_face(face, kind, iface_or_bits)` for each of the four faces
//!    ([`field2d::FACE_W`] .. [`field2d::FACE_N`]; kind [`field2d::BC_DIRICHLET`],
//!    [`field2d::BC_INTERFACE`] with a border id, or [`field2d::BC_ZERO_GRAD`]);
//! 3. `dyne_init2d(nx, ny, ix0, iy0, h, alpha, dt)`: the block of `nx × ny` points whose
//!    first point has global indices `(ix0, iy0)`;
//!    optionally, right after it, `dyne_set_step(step) -> i32` (added 2026-11-28, issue #142;
//!    `heat2d-actor` and `wave2d-actor`): a device that rejoins a running computation as a new device starts
//!    at its neighbours' step instead of step 0 (0 = done, −1 = not initialised or a step was
//!    already computed). Faces may also be changed with `dyne_set_face` between steps, e.g. an
//!    `interface` face closed as `zero_grad` while the neighbour is away; the solver uses a
//!    face's kind from the next step on;
//! 4. every step: read the region's current border values from the outbox
//!    (`dyne_outbox_read`) and deliver them to the neighbours; write the messages received
//!    from the neighbours into the inbox (`dyne_inbox_write`, returns `INBOX_*`); call
//!    `dyne_step` (returns `STEP_*`). The host copies messages through the solver's work
//!    area (`dyne_msg_buf`, `dyne_msg_cap`); they use the wire format and mailbox framing
//!    of this crate, and the host routes them by border id and step without reading the
//!    values;
//! 5. read the state with `dyne_len` / `dyne_get`.

/// Flocking agent, configuration key: behaviour rule (value `MODE_*`).
pub const CFG_MODE: u32 = 0;
/// Flocking agent, configuration key: preferred temperature T_opt \[°C\].
pub const CFG_T_OPT: u32 = 1;
/// Flocking agent, configuration key: tolerance around T_opt (|T − T_opt| < tol).
pub const CFG_TOL: u32 = 2;
/// Flocking agent, configuration key: largest move per step.
pub const CFG_SPEED: u32 = 3;
/// Flocking agent, configuration key: standard deviation of the sensor noise.
pub const CFG_NOISE: u32 = 4;
/// Flocking agent, configuration key: communication radius (also the distance for separation).
pub const CFG_RADIUS: u32 = 5;
/// Flocking agent, configuration key: largest age of hearsay in steps (older news is discarded).
pub const CFG_GOSSIP_MAX_AGE: u32 = 6;
/// Flocking agent, configuration key: lower 32 bits of the agent's random seed (exact in an
/// f64). Set LO, then HI; writing HI seeds the agent's random generator.
pub const CFG_SEED_LO: u32 = 7;
/// Flocking agent, configuration key: upper 32 bits of the agent's random seed.
pub const CFG_SEED_HI: u32 = 8;

/// Behaviour rule: no communication (control group).
pub const MODE_SOLO: u32 = 0;
/// Behaviour rule: share temperature only and move towards the best neighbour.
pub const MODE_FOLLOW: u32 = 1;
/// Behaviour rule: share position and temperature and agree on the local gradient.
pub const MODE_CONSENSUS: u32 = 2;
/// Behaviour rule: consensus plus hearsay of the best place (default).
pub const MODE_GOSSIP: u32 = 3;

/// Constants of the 2D solver interface (heat2d-actor and others), shared by the hosts
/// (`dyne-sim2d`, the firmware) and the solvers.
pub mod field2d {
    /// Face: west (smaller x).
    pub const FACE_W: u32 = 0;
    /// Face: east (larger x).
    pub const FACE_E: u32 = 1;
    /// Face: south (smaller y).
    pub const FACE_S: u32 = 2;
    /// Face: north (larger y).
    pub const FACE_N: u32 = 3;

    /// Links of a solver without the export `dyne_max_links() -> u32`: its faces are 0 to 3, as above.
    pub const LINKS_DEFAULT: usize = 4;
    /// The most links a solver may state with `dyne_max_links` (issue #594; pena-meta, decision of 2027-01-01): eight
    /// neighbours and a global model. Faces 4 and up have no direction; each is one link.
    pub const LINKS_MAX: usize = 9;

    /// Face kind: fixed value (Dirichlet); the points on the face keep a fixed value.
    pub const BC_DIRICHLET: u32 = 0;
    /// Face kind: border shared with a neighbouring region (values exchanged as `IFACE_BAND`).
    pub const BC_INTERFACE: u32 = 1;
    /// Face kind: zero gradient (insulated); the ghost points mirror the inner points.
    pub const BC_ZERO_GRAD: u32 = 2;

    /// `dyne_inbox_write` result: everything accepted.
    pub const INBOX_OK: i32 = 0;
    /// `dyne_inbox_write` result: some messages were not accepted (border id, step or number
    /// of points did not match; they are counted).
    pub const INBOX_REJECTED: i32 = 1;
    /// `dyne_inbox_write` result: malformed framing or message (the rest is not read).
    pub const INBOX_MALFORMED: i32 = -1;

    /// `dyne_step` result: the values of every neighbouring border were present.
    pub const STEP_OK: i32 = 0;
    /// `dyne_step` result: a border's values were missing (the previous values were used).
    pub const STEP_MISSING_GHOST: i32 = 1;
}

/// Configuration keys of the room-shape reconstruction solver (`sdf2d-grid-actor`), set
/// before `dyne_init2d`. Angles in radians, lengths in metres.
pub mod sdf2d {
    /// Grid origin x: room coordinate of the point with global indices (0, 0).
    pub const CFG_ORIGIN_X: u32 = 0;
    /// Grid origin y.
    pub const CFG_ORIGIN_Y: u32 = 1;
    /// Truncation distance μ of the signed distance.
    pub const CFG_MU: u32 = 2;
    /// Largest integration weight.
    pub const CFG_W_MAX: u32 = 3;
    /// Integration delay L in steps: a ray acquired at step s is integrated by every region
    /// at step s + L.
    pub const CFG_DELAY: u32 = 4;
    /// Range definition: 0 = along the ray (radial), 1 = perpendicular to the sensor's face.
    pub const CFG_RANGE_DEF: u32 = 5;
    /// Whether zones without a target mark free space up to the maximum range (0/1, default 0).
    pub const CFG_CARVE_NO_TARGET: u32 = 6;
    /// Maximum range of the sensor.
    pub const CFG_MAX_RANGE: u32 = 7;
    /// Horizontal field of view of the sensor (full angle).
    pub const CFG_FOV: u32 = 8;
    /// Row of the range frame that is used (from 0).
    pub const CFG_ZONE_ROW: u32 = 9;
    /// Selects the sensor (attached to this device) that the following
    /// `CFG_SENSOR_X`/`Y`/`YAW` refer to.
    pub const CFG_SENSOR_SEL: u32 = 10;
    /// Sensor position x.
    pub const CFG_SENSOR_X: u32 = 11;
    /// Sensor position y.
    pub const CFG_SENSOR_Y: u32 = 12;
    /// Sensor heading, counter-clockwise from the x axis.
    pub const CFG_SENSOR_YAW: u32 = 13;
    /// Forgetting old observations (this and the following keys; with their defaults nothing
    /// changes, bit for bit). Weight decay λ per step, w ← λ·w (default 1 = no decay).
    pub const CFG_DECAY: u32 = 14;
    /// Points whose decayed weight falls below this become unobserved again (w = 0, d = 0);
    /// default 0 = never.
    pub const CFG_W_FORGET: u32 = 15;
    /// Disagreement threshold τ: if a new observation differs from the integrated value by
    /// more than τ, the integrated weight is lowered to `CFG_DISAGREE_W` first (default 0 = off).
    pub const CFG_DISAGREE: u32 = 16;
    /// Weight kept on disagreement (default 1).
    pub const CFG_DISAGREE_W: u32 = 17;
    /// Run the distance sweep only on steps that are multiples of n (default 1 = every step).
    /// Near surfaces the distance is the observation itself, so thinning only slows how the
    /// distance spreads to points far from surfaces.
    pub const CFG_SWEEP_EVERY: u32 = 18;
    /// Apply decay and forgetting only to points in view (0/1; default 0 = all points every
    /// step). With 1, only points crossed by rays integrated in that step decay, once, so that
    /// walls do not fade while a turning sensor looks elsewhere.
    pub const CFG_DECAY_IN_VIEW: u32 = 19;
    /// With `CFG_DECAY_IN_VIEW = 1`: decay per step for points out of view (default 1 = keep).
    /// Below 1, old surfaces that are no longer visible are eventually forgotten too.
    pub const CFG_DECAY_OUT: u32 = 20;

    /// `CFG_RANGE_DEF` value: distance along the ray.
    pub const RANGE_DEF_RADIAL: u32 = 0;
    /// `CFG_RANGE_DEF` value: distance perpendicular to the sensor's face.
    pub const RANGE_DEF_PERPENDICULAR: u32 = 1;

    /// Whether a zone status of the VL53L5CX range sensor marks a valid distance (5 and 9,
    /// as in the sensor's documentation).
    pub fn status_valid(st: u32) -> bool {
        st == 5 || st == 9
    }

    /// `dyne_get_aux` quantity: observed distance d.
    pub const AUX_D: u32 = 1;
    /// `dyne_get_aux` quantity: integration weight w.
    pub const AUX_W: u32 = 2;
}

/// Configuration keys of the 2D wave-equation solver (`wave2d-actor`), set before
/// `dyne_init2d` and kept across re-initialisation. The rest of the interface is that of
/// [`field2d`]; the `alpha` argument of `dyne_init2d` is the wave speed c.
pub mod wave2d {
    /// Initial condition (`IC_*`, default `IC_SIN_MODE`); the initial velocity is always 0.
    pub const CFG_IC: u32 = 0;
    /// Mode number m of the standing wave in x (default 1).
    pub const CFG_MODE_M: u32 = 1;
    /// Mode number n of the standing wave in y (default 1).
    pub const CFG_MODE_N: u32 = 2;
    /// Amplitude (default 1).
    pub const CFG_AMP: u32 = 3;
    /// Centre x of the Gaussian bump (default 0.5).
    pub const CFG_GX: u32 = 4;
    /// Centre y of the Gaussian bump (default 0.5).
    pub const CFG_GY: u32 = 5;
    /// Width σ of the Gaussian bump (default 0.05).
    pub const CFG_SIGMA: u32 = 6;
    /// Bit set of outer faces that absorb waves (bit f = face f; default 0 = none; ignored on
    /// borders with neighbours): first-order Engquist–Majda condition, discretised after Mur.
    pub const CFG_ABSORB: u32 = 7;

    /// Initial condition: sin(mπx)·sin(nπy) (standing wave with fixed zero faces).
    pub const IC_SIN_MODE: u32 = 0;
    /// Initial condition: Gaussian bump A·exp(−((x−gx)² + (y−gy)²)/(2σ²)).
    pub const IC_GAUSS: u32 = 1;
    /// Initial condition: cos(mπx)·cos(nπy) (standing wave with zero-gradient faces).
    pub const IC_COS_MODE: u32 = 2;
}

/// Constants of the solver that fuses inertial-sensor (IMU) readings by exchanging only with
/// neighbours (`imu-fusion-actor`). Its interface is that of [`field2d`] plus `dyne_imu_push`
/// (hand in a sample) and `dyne_imu_need_until_us` (how long to wait for samples).
/// Neighbours are faces of kind [`field2d::BC_INTERFACE`] (up to four per device: line,
/// ring or grid). Of the `dyne_init2d` arguments only `dt` (period of one agreement
/// iteration \[s\]) is used.
pub mod imu {
    /// Configuration key: steps per epoch M (an epoch is the window over which samples are
    /// averaged, M·dt long; default 10).
    pub const CFG_EPOCH_STEPS: u32 = 0;
    /// Configuration key: how samples are assigned to epochs (`TIME_*`, default `TIME_STAMP`).
    pub const CFG_TIME_MODE: u32 = 1;
    /// Configuration key: time t0 \[µs\] of step 0 (synchronised time; default 0).
    pub const CFG_T0_US: u32 = 2;
    /// Configuration key: offset \[µs\] added to sample time stamps (to skew a clock on
    /// purpose in experiments; default 0).
    pub const CFG_TS_OFFSET_US: u32 = 3;
    /// Configuration key: complementary-filter coefficient α (angle = α·(previous angle +
    /// rate·epoch) + (1−α)·angle from acceleration; default 0.9).
    pub const CFG_CF_ALPHA: u32 = 4;
    /// Configuration key: number of initial epochs used to calibrate the gyroscope's zero
    /// (keep the board still meanwhile; default 0 = no calibration).
    pub const CFG_GYRO_CAL_EPOCHS: u32 = 5;
    /// Configuration key: agreement method (`CONS_*`, default `CONS_DYNAMIC`).
    pub const CFG_CONSENSUS: u32 = 6;
    /// Configuration key (added 2026-11-27, issue #194): number of initial epochs over which each
    /// device estimates its own zero offset (keep the devices still meanwhile; default 0 = off).
    /// From the next epoch on, each device subtracts its offset before sharing: for the angular
    /// rate, its own static mean (the true rate is 0); for the acceleration, its own static mean
    /// minus the fused static mean (so that gravity stays). The fused tilt filter holds its
    /// angle at the acceleration angle during these epochs and does not subtract the angular-rate
    /// offset again (its `CFG_GYRO_CAL_EPOCHS` calibration uses only later, corrected epochs).
    /// The device's own outputs (`G_LOCAL*`) stay uncorrected.
    pub const CFG_OFFSET_EPOCHS: u32 = 7;
    /// Configuration key (added 2026-11-27, issue #194): number of devices N in the run, used
    /// only for `G_FUSED_DEVICES` (default 0 = unknown).
    pub const CFG_DEVICES: u32 = 8;

    /// Agreement: reset the state to the device's own sums every epoch (the average is
    /// approached within the M iterations of the epoch).
    pub const CONS_RESET: u32 = 0;
    /// Agreement: dynamic average consensus; add only (this epoch's sums − last epoch's sums)
    /// to the state. The total over devices always equals the total of this epoch's sums, and
    /// constant disagreements (zero offsets) keep mixing across epochs and vanish. An
    /// iteration whose neighbour values did not arrive leaves a lasting error in the total.
    pub const CONS_DYNAMIC: u32 = 1;

    /// Assignment by time stamp: epoch e is (t0 + e·E, t0 + (e+1)·E\], E = M·dt.
    pub const TIME_STAMP: u32 = 0;
    /// Assignment by arrival: a sample goes into the epoch open when it arrives.
    pub const TIME_ARRIVAL: u32 = 1;

    /// Quantities per point of the `IFACE_BAND` exchanged for the agreement (count = 1):
    /// degree (number of neighbours) and the state (weight, weight × mean of ax, ay, az, gx,
    /// gy, gz). The weight is 1 for a device that had samples in the epoch, else 0.
    pub const PER_POINT: u32 = 8;

    /// `dyne_imu_push` result: accepted.
    pub const PUSH_OK: i32 = 0;
    /// `dyne_imu_push` result: the sample's epoch is already closed (late; dropped and counted).
    pub const PUSH_LATE: i32 = 1;
    /// `dyne_imu_push` result: the sample is too far ahead (outside the buffer; dropped and counted).
    pub const PUSH_EARLY: i32 = 2;
    /// `dyne_imu_push` result: called before `dyne_init2d`.
    pub const PUSH_NOT_READY: i32 = -1;

    /// `dyne_get` index (`dyne_len` = `G_LEN`; angles in rad, acceleration in m/s², angular
    /// rate in rad/s): last fused epoch (−1 if none yet).
    pub const G_EPOCH: u32 = 0;
    /// `dyne_get` index: fraction of devices that had samples (tends to 1 if all had).
    pub const G_FUSED_N: u32 = 1;
    /// `dyne_get` index: fused ax, ay, az, gx, gy, gz (six values from here).
    pub const G_FUSED: u32 = 2;
    /// `dyne_get` index: fused roll.
    pub const G_FUSED_ROLL: u32 = 8;
    /// `dyne_get` index: fused pitch.
    pub const G_FUSED_PITCH: u32 = 9;
    /// `dyne_get` index: number of the device's own samples in the epoch (for comparison).
    pub const G_LOCAL_N: u32 = 10;
    /// `dyne_get` index: the device's own means (six values from here).
    pub const G_LOCAL: u32 = 11;
    /// `dyne_get` index: roll from the device's own samples.
    pub const G_LOCAL_ROLL: u32 = 17;
    /// `dyne_get` index: pitch from the device's own samples.
    pub const G_LOCAL_PITCH: u32 = 18;
    /// `dyne_get` index: count of late samples.
    pub const G_LATE: u32 = 19;
    /// `dyne_get` index: count of samples too far ahead.
    pub const G_EARLY: u32 = 20;
    /// `dyne_get` index: count of neighbour values that did not arrive.
    pub const G_MISSING: u32 = 21;
    /// `dyne_get` index (added 2026-11-27, issue #194): number of devices whose samples the last
    /// fused epoch used, `floor(G_FUSED_N · N + 0.5)` with N = `CFG_DEVICES` (0 if N is not set).
    /// A device without samples in an epoch shares weight 0 and is left out of the average.
    pub const G_FUSED_DEVICES: u32 = 22;
    /// Number of `dyne_get` values (22 before 2026-11-27; indices 0..21 are unchanged).
    pub const G_LEN: u32 = 23;
}

/// Constants of the vibration solver (`vib-actor`, issue #202; added 2026-12-05 as an addition to the
/// solver interface under pena-meta `decisions/2026-11-28-appending-to-the-solver-interface.md`).
/// Its interface is that of [`imu`]: [`field2d`] plus `dyne_imu_push` and `dyne_imu_need_until_us`.
/// Of the `dyne_init2d` arguments only `dt` (step \[s\]) is used. Samples are assigned to windows by
/// time stamp: window w is (t0 + w·W, t0 + (w+1)·W\], W = `CFG_WINDOW_STEPS`·dt. Design record:
/// `docs/design/2026-12-04-vibration-firmware.md`.
pub mod vib {
    /// Configuration key: steps per window (default 5).
    pub const CFG_WINDOW_STEPS: u32 = 0;
    /// Configuration key: time t0 \[µs\] of step 0 (synchronised time; default 0).
    pub const CFG_T0_US: u32 = 1;
    /// Configuration key: sample rate \[Hz\] the band filters are designed for (default 833).
    pub const CFG_FS_HZ: u32 = 2;
    /// Configuration key: onset threshold on the band-passed acceleration \[m/s²\] (default 0.05).
    pub const CFG_THRESHOLD: u32 = 3;
    /// Configuration key: accelerometer axis used (`AXIS_*`, default `AXIS_AUTO`).
    pub const CFG_AXIS: u32 = 4;
    /// Configuration key: the device's position x \[m\] (shared with the neighbours for the fit; default 0).
    pub const CFG_POS_X: u32 = 5;
    /// Configuration key: the device's position y \[m\] (default 0).
    pub const CFG_POS_Y: u32 = 6;
    /// Configuration key: coarse grid spacing of the fit \[m\] (default 0.2).
    pub const CFG_FIT_COARSE: u32 = 7;
    /// Configuration key: fine grid spacing of the fit \[m\] (default 0.05).
    pub const CFG_FIT_FINE: u32 = 8;
    /// Configuration key: smallest distance used in the fit \[m\] (default 0.025).
    pub const CFG_FIT_R_MIN: u32 = 9;
    /// Configuration key: decay exponent p of `E = A · r^(−p)` (default 1; a value ≤ 0 fits p too).
    pub const CFG_FIT_DECAY: u32 = 10;

    /// Values per record of the `IFACE_BAND` exchanged with the neighbours (`QTY_INERTIAL`): x, y,
    /// window, the three band energies, and 1 if the window had an onset (else 0). A message holds the
    /// sender's own last finished window first, then the records it last received directly from each of
    /// its neighbours (one hop of relay), so after two steps a device holds every device within two grid
    /// steps (its 3 × 3 neighbourhood and the devices two steps away in a straight line).
    pub const PER_RECORD: u32 = 7;

    /// Axis x, y or z (0, 1, 2).
    pub const AXIS_X: u32 = 0;
    /// Axis y.
    pub const AXIS_Y: u32 = 1;
    /// Axis z.
    pub const AXIS_Z: u32 = 2;
    /// The axis with the largest absolute mean acceleration (the one closest to gravity) over window 0.
    pub const AXIS_AUTO: u32 = 3;

    /// `dyne_imu_push` result: accepted.
    pub const PUSH_OK: i32 = 0;
    /// `dyne_imu_push` result: the sample's window is already finished (late; dropped and counted).
    pub const PUSH_LATE: i32 = 1;
    /// `dyne_imu_push` result: called before `dyne_init2d`.
    pub const PUSH_NOT_READY: i32 = -1;

    /// `dyne_get` index: last finished window with output (−1 if none yet). Window 0 is a warm-up in every
    /// mode and gives no output: the band filters settle after the step of gravity at the first sample, and
    /// `AXIS_AUTO` chooses its axis there.
    pub const G_WINDOW: u32 = 0;
    /// `dyne_get` index: band energies (mean square of the band-passed signal, \[(m/s²)²\]) of that
    /// window, three values from here (5–30, 30–100 and 100–350 Hz).
    pub const G_ENERGY: u32 = 1;
    /// `dyne_get` index: largest absolute band-passed sample of that window \[m/s²\].
    pub const G_PEAK: u32 = 4;
    /// `dyne_get` index: index in that window of the first sample over the threshold (−1 if none).
    pub const G_ONSET: u32 = 5;
    /// `dyne_get` index: time stamp \[µs\] of that sample (−1 if none).
    pub const G_ONSET_US: u32 = 6;
    /// `dyne_get` index: number of samples in that window.
    pub const G_SAMPLES: u32 = 7;
    /// `dyne_get` index: axis in use (0, 1, 2; −1 while `AXIS_AUTO` is still choosing).
    pub const G_AXIS: u32 = 8;
    /// `dyne_get` index: count of late samples.
    pub const G_LATE: u32 = 9;
    /// `dyne_get` index: window of the last fit (−1 if none). A device fits a window two steps after it
    /// ends, when its own window had an onset, its energy (sum of the bands) is the largest among the
    /// records it holds for that window (ties go to the smaller y, then the smaller x), and it holds at
    /// least 3 records. Two devices more than two grid steps apart do not see each other's records, so
    /// both can fit the same window.
    pub const G_FIT_WINDOW: u32 = 10;
    /// `dyne_get` index: located x \[m\] of the last fit.
    pub const G_FIT_X: u32 = 11;
    /// `dyne_get` index: located y \[m\].
    pub const G_FIT_Y: u32 = 12;
    /// `dyne_get` index: decay exponent of the last fit.
    pub const G_FIT_P: u32 = 13;
    /// `dyne_get` index: sum of squared residuals of `log E` of the last fit.
    pub const G_FIT_RESIDUAL: u32 = 14;
    /// `dyne_get` index: number of devices in the last fit.
    pub const G_FIT_DEVICES: u32 = 15;
    /// `dyne_get` index: number of records held for the device's last finished window (itself included).
    pub const G_HELD: u32 = 16;
    /// Number of `dyne_get` values.
    pub const G_LEN: u32 = 17;
}

/// Configuration keys of the split-plan solver (`split-actor`, issue #340): one device's share of a `dyne-split`
/// plan, set with `dyne_cfg` before `dyne_init2d`. Shared by the solver and the tool that writes each board's
/// configuration (`dyne-split-plan`).
pub mod split {
    /// Configuration key: the model ([`MODEL_HEAT_GRID`]).
    pub const CFG_MODEL: u32 = 0;
    /// Configuration key: global grid width.
    pub const CFG_NX: u32 = 1;
    /// Configuration key: global grid height.
    pub const CFG_NY: u32 = 2;
    /// Configuration key: `r = α·dt/h²` of the heat update.
    pub const CFG_R: u32 = 3;
    /// Configuration key: first column of the hot box.
    pub const CFG_HOT_I0: u32 = 4;
    /// Configuration key: end column (exclusive) of the hot box.
    pub const CFG_HOT_I1: u32 = 5;
    /// Configuration key: first row of the hot box.
    pub const CFG_HOT_J0: u32 = 6;
    /// Configuration key: end row (exclusive) of the hot box.
    pub const CFG_HOT_J1: u32 = 7;
    /// Configuration key: initial value inside the hot box.
    pub const CFG_T_HOT: u32 = 8;
    /// Configuration key: initial value elsewhere.
    pub const CFG_T_COLD: u32 = 9;
    /// Configuration key: `ν² = (c·dt/h)²` of the wave update ([`MODEL_WAVE_GRID`]).
    pub const CFG_NU2: u32 = 10;
    /// Configuration key: the grid spacing `h` (point `(i, j)` is at `(i·h, j·h)`), for the wave's initial bump.
    pub const CFG_H: u32 = 11;
    /// Configuration key: `x0` of the wave's initial Gaussian bump.
    pub const CFG_GAUSS_X0: u32 = 12;
    /// Configuration key: `y0` of the wave's initial Gaussian bump.
    pub const CFG_GAUSS_Y0: u32 = 13;
    /// Configuration key: `σ` of the wave's initial Gaussian bump.
    pub const CFG_GAUSS_SIGMA: u32 = 14;
    /// Configuration key: the amplitude of the wave's initial Gaussian bump.
    pub const CFG_GAUSS_AMP: u32 = 15;
    /// Configuration key: append a vertex this device runs.
    pub const CFG_OWN: u32 = 100;
    /// Configuration key base: `CFG_SEND + face` appends a vertex sent over that face's link.
    pub const CFG_SEND: u32 = 110;
    /// Configuration key base: `CFG_RECV + face` appends a vertex received over that face's link.
    pub const CFG_RECV: u32 = 120;
    /// Configuration key: append a run of own vertices; value `length · 2^24 + first`.
    pub const CFG_OWN_RUN: u32 = 101;
    /// Configuration key base: `CFG_SEND_RUN + face` appends a run of sent vertices (`length · 2^24 + first`).
    pub const CFG_SEND_RUN: u32 = 130;
    /// Configuration key base: `CFG_RECV_RUN + face` appends a run of received vertices (`length · 2^24 + first`).
    pub const CFG_RECV_RUN: u32 = 140;
    /// Run encoding: `value = length · RUN_SCALE + first`.
    pub const RUN_SCALE: u32 = 1 << 24;

    /// Configuration key: empty the vertex lists.
    pub const CFG_CLEAR: u32 = 199;

    /// The explicit heat equation on a grid.
    pub const MODEL_HEAT_GRID: u32 = 1;
    /// A multilayer perceptron (`mlp-core`'s `.dynm` model built into the solver, feature `mlp` of
    /// `split-actor`): vertices are the inputs, then each layer's rows (as `dyne_split::build::mlp`); an
    /// `L`-layer network's outputs are final after `L` steps.
    pub const MODEL_MLP: u32 = 2;
    /// The 2D wave equation on a grid with fixed edges (value 0), the operations of `dyne-native`'s `Wave2dPatch`
    /// and `wave2d-actor`: `lap = (W − 2u + E) + (S − 2u + N)`; the first step `u + (ν²/2)·lap`, then
    /// `2u − u_prev + ν²·lap`; the initial field `amp · exp(−((x−x0)² + (y−y0)²) / (2σ²))`, at rest.
    pub const MODEL_WAVE_GRID: u32 = 3;
    /// Taken: heat conduction as a linear update in fixed point, in development builds of December 2026 only. No
    /// solver computes it any more; [`MODEL_HEAT_FIXED`] took its place.
    pub const MODEL_HEAT_LINEAR: u32 = 4;
    /// The built-in explicit solvers of `dyne_split::builtin_run` in `f64` (heat, wave, vibration; issue #561), bit
    /// for bit: a face's flux is `r·(u_high − u_low)`, a unit adds per axis its lower face (negated) and its upper
    /// one, `low + high` on the first axis and `(acc + low) + high` on the others, and `u' = u + acc`; with
    /// [`CFG_LEAPFROG`] the first step takes half of `r`, and the later ones are `(2u − u_prev) + acc`. Grid,
    /// boundary, `r` and initial values given with the keys below; no fixed-point format.
    pub const MODEL_FLUX: u32 = 5;
    /// [`MODEL_FLUX`] in 32-bit floating point (issue #561): `r`, the initial values and what is received are rounded
    /// to the nearest `f32`, and every operation is one of `f32`. Values still travel as `f64`, which holds an
    /// `f32` exactly. A number of its own, so that a solver without it refuses the configuration.
    pub const MODEL_FLUX_SINGLE: u32 = 6;
    /// Explicit heat conduction with one flux per face, in fixed point or `f64` per device (issue #561): the step of
    /// `dyne_split::fixed_run::MixedDiffusion`. Grid, boundary, `r` and initial values as for [`MODEL_FLUX`]. The
    /// flux `r·(u_high − u_low)` of a face is computed in the coarser format of its two vertices (the larger
    /// [`CFG_INT_BITS`], the smaller [`CFG_FRAC_BITS`]; fixed point before `f64`): `r` and the two values are
    /// converted to it, to the nearest (an `r` of at most `1 / (2 × dimensions)`, the limit of a stable step, to one that is not above it either), and the
    /// product is rounded to the nearest. So a device and its neighbour
    /// compute the same flux from the same two values. The neighbours' formats are [`CFG_PEER_INT_BITS`] and
    /// [`CFG_PEER_FRAC_BITS`]. With [`CFG_FRAC_BITS`] above 0 a value is a whole number of units `2^-frac` below
    /// `2^int`, and a result outside a format ends the run with [`STEP_OUT_OF_RANGE`].
    pub const MODEL_HEAT_FIXED: u32 = 7;
    /// Transport by a constant flow, first-order upwind (issue #561), in `f64`: `u' = u − total`, where `total` starts at 0
    /// and per axis with a [`CFG_COURANT`] other than 0 gains `C·(u − upstream)`, in the order x, y, z. The upstream
    /// vertex is the lower neighbour, or the upper one with [`CFG_FLOW_NEGATIVE`]; at an insulated edge it is the
    /// vertex itself, at a fixed one the value 0. Grid, boundary and initial values as for [`MODEL_FLUX`]. The
    /// operations of `dyne_split::solvers::GridSolver`.
    pub const MODEL_UPWIND: u32 = 8;
    /// [`MODEL_UPWIND`] in `f32`, as [`MODEL_FLUX_SINGLE`] is of [`MODEL_FLUX`].
    pub const MODEL_UPWIND_SINGLE: u32 = 9;
    /// The lattice Boltzmann method on a 3D grid with nineteen populations per cell (issue #561), in `f64`: the
    /// operations of `dyne_split::builtin_run` for `lbm`. The solver is `lbm-actor`. Grid and boundary (0 or 2) as for
    /// [`MODEL_FLUX`], [`CFG_R`] is `omega = 1/tau`, [`CFG_INIT`] a cell's density at rest.
    pub const MODEL_LBM: u32 = 10;
    /// [`MODEL_LBM`] in `f32`, as [`MODEL_FLUX_SINGLE`] is of [`MODEL_FLUX`].
    pub const MODEL_LBM_SINGLE: u32 = 11;
    /// Configuration key ([`MODEL_LBM`]): calls of `dyne_step` per step of the method, the same on every device. Every
    /// call carries the next [`LBM_CELLS_PER_MESSAGE`] cells of every link's list, and the last one computes.
    pub const CFG_SUBSTEPS: u32 = 28;
    /// Cells in one message ([`MODEL_LBM`]): 152 values, within one datagram of `node-esp32`.
    pub const LBM_CELLS_PER_MESSAGE: usize = 8;
    /// [`MODEL_LBM`] on a 2D grid, nine values per cell (issue #680), in `f64`.
    pub const MODEL_LBM_PLANE: u32 = 22;
    /// [`MODEL_LBM_PLANE`] in `f32`.
    pub const MODEL_LBM_PLANE_SINGLE: u32 = 23;
    /// Cells in one message ([`MODEL_LBM_PLANE`]): 162 values.
    pub const LBM_PLANE_CELLS_PER_MESSAGE: usize = 18;
    /// Diffusion with a coefficient per axis (issue #575), in `f64`: `u' = u + total`, where `total` starts at 0 and per axis
    /// with a [`CFG_COURANT`] other than 0, here `alpha·dt/h²` of that axis, gains `r·((lower − u) + (upper − u))`, in the
    /// order x, y, z. At an insulated edge the value outside is the vertex's own, at a fixed one 0. Grid, boundary and
    /// initial values as for [`MODEL_FLUX`]. The operations of `dyne_split::solvers::GridSolver`, and not those of
    /// [`MODEL_FLUX`], whose sums run in another order. (12 and 13 are `small_model::MODEL_SMALL` and its `f32` form.)
    pub const MODEL_DIFFUSION: u32 = 14;
    /// [`MODEL_DIFFUSION`] in `f32`, as [`MODEL_FLUX_SINGLE`] is of [`MODEL_FLUX`].
    pub const MODEL_DIFFUSION_SINGLE: u32 = 15;
    /// The fourth-order equation (issue #575), in `f64`: `u' = u − K·((−4d·near + 2·diagonal) + far)` with `K` in [`CFG_R`] and
    /// `d` dimensions; `near` is the sum over the axes of `(lower − u) + (upper − u)`, `diagonal` and `far` sum `x − u` over
    /// the diagonal neighbours and those two steps away. Outside the grid as for [`MODEL_DIFFUSION`]. Grid, boundary and initial
    /// values as for [`MODEL_FLUX`]. The operations of `dyne_split::solvers::GridSolver`.
    pub const MODEL_FOURTH_ORDER: u32 = 16;
    /// [`MODEL_FOURTH_ORDER`] in `f32`, as [`MODEL_FLUX_SINGLE`] is of [`MODEL_FLUX`].
    pub const MODEL_FOURTH_ORDER_SINGLE: u32 = 17;
    /// A field that drives another one (issue #575), in `f64`. The vertices of the source come first, then those of the
    /// driven field, a grid each. The source changes in every step `s` with `(s + 1) % every == 0` ([`CFG_SOURCE_EVERY`]), by
    /// the step of [`MODEL_DIFFUSION`] with [`CFG_SOURCE_R`] on every axis. The driven field takes that step with [`CFG_R`],
    /// then adds [`CFG_DRIVE`] times the source's value at its place. Grid, boundary and initial values as for
    /// [`MODEL_FLUX`]. The operations of `dyne_split::solvers::GridSolver`.
    pub const MODEL_PAIR: u32 = 18;
    /// [`MODEL_PAIR`] in `f32`, as [`MODEL_FLUX_SINGLE`] is of [`MODEL_FLUX`].
    pub const MODEL_PAIR_SINGLE: u32 = 19;
    /// Configuration key ([`MODEL_PAIR`]): the source's `every · alpha · dt / h²`.
    pub const CFG_SOURCE_R: u32 = 29;
    /// Configuration key ([`MODEL_PAIR`]): the source changes every this many steps, at least 1.
    pub const CFG_SOURCE_EVERY: u32 = 30;
    /// Configuration key ([`MODEL_PAIR`]): `gamma · dt`.
    pub const CFG_DRIVE: u32 = 31;
    /// Model of `crates/face-actor` (issue #675): heat, wave or vibration given as a list of faces, in `f64`. It takes the units, the
    /// links, the initial values, [`CFG_NDIM`] and [`CFG_LEAPFROG`] like the others.
    pub const MODEL_FACES: u32 = 20;
    /// [`MODEL_FACES`] in `f32`.
    pub const MODEL_FACES_SINGLE: u32 = 21;
    /// Configuration key ([`MODEL_FACES`]): append a face coefficient.
    pub const CFG_COEFFICIENT: u32 = 170;
    /// Configuration key ([`MODEL_FACES`]): append a face, `to + FACE_SCALE * coefficient's number`. Every own unit has the lower and the
    /// upper face of each axis in turn. `to` is [`FACE_CLOSED`], [`FACE_EDGE`], or [`FACE_UNIT`] and more: the own units in their
    /// order, then the received units in theirs.
    pub const CFG_FACE: u32 = 171;
    /// Configuration key ([`MODEL_FACES`]): that many more units with the faces of the last one, each neighbour's number one
    /// higher from unit to unit. After [`CFG_NDIM`].
    pub const CFG_FACE_REPEAT: u32 = 172;
    /// Nothing comes through the face, or there is none.
    pub const FACE_CLOSED: u32 = 0;
    /// The face is on a fixed edge, where the value is 0.
    pub const FACE_EDGE: u32 = 1;
    /// The first own unit.
    pub const FACE_UNIT: u32 = 2;
    /// See [`CFG_FACE`].
    pub const FACE_SCALE: u64 = 1 << 16;
    /// Configuration key `CFG_COURANT + axis` ([`MODEL_UPWIND`]): `|velocity|·dt/h` along the axis (0, 1, 2); for
    /// [`MODEL_DIFFUSION`] the axis's `alpha·dt/h²`.
    pub const CFG_COURANT: u32 = 22;
    /// Configuration key `CFG_FLOW_NEGATIVE + axis` ([`MODEL_UPWIND`]): 1 when the flow runs towards lower indices.
    pub const CFG_FLOW_NEGATIVE: u32 = 25;
    /// Configuration key ([`MODEL_UPWIND`]): the velocity given last ([`CFG_COURANT`], [`CFG_FLOW_NEGATIVE`]) holds from this step on,
    /// until the next one given so. Steps increase, the first is 0, at most [`FLOWS_MAX`] of them. Without this key the velocity
    /// holds for the whole run.
    pub const CFG_FLOW_FROM: u32 = 32;
    /// See [`CFG_FLOW_FROM`].
    pub const FLOWS_MAX: usize = 32;
    /// Configuration key `CFG_PEER_INT_BITS + face` ([`MODEL_HEAT_FIXED`]): [`CFG_INT_BITS`] of the device at the other
    /// end of the link on `face`.
    pub const CFG_PEER_INT_BITS: u32 = 150;
    /// Configuration key `CFG_PEER_FRAC_BITS + face`: its [`CFG_FRAC_BITS`] (0: it computes in `f64`).
    pub const CFG_PEER_FRAC_BITS: u32 = 160;
    /// Configuration key ([`MODEL_FLUX`]): 0 one time level (heat), 1 two (wave, vibration; at rest at the start).
    pub const CFG_LEAPFROG: u32 = 21;
    /// Configuration key ([`MODEL_FLUX`], [`MODEL_HEAT_FIXED`]): global grid depth.
    pub const CFG_NZ: u32 = 16;
    /// Configuration key ([`MODEL_FLUX`], [`MODEL_HEAT_FIXED`]): the grid's number of dimensions, 1 to 3.
    pub const CFG_NDIM: u32 = 17;
    /// Configuration key ([`MODEL_FLUX`], [`MODEL_HEAT_FIXED`]): the grid's edge: 0 insulated (no face), 1 fixed (the value 0
    /// outside), 2 periodic.
    pub const CFG_BOUNDARY: u32 = 18;
    /// Configuration key ([`MODEL_FLUX`], [`MODEL_HEAT_FIXED`]): bits before the point.
    pub const CFG_INT_BITS: u32 = 19;
    /// Configuration key ([`MODEL_FLUX`], [`MODEL_HEAT_FIXED`]): bits after the point; 0: compute in `f64`. Together with
    /// [`CFG_INT_BITS`] at most 52, so that every value travels exactly as an `f64`.
    pub const CFG_FRAC_BITS: u32 = 20;
    /// Configuration key ([`MODEL_FLUX`], [`MODEL_HEAT_FIXED`]): append the initial value of the device's next vertex.
    pub const CFG_INIT: u32 = 102;
    /// Configuration key ([`MODEL_FLUX`], [`MODEL_HEAT_FIXED`]): append the last [`CFG_INIT`] value this many more times.
    pub const CFG_INIT_REPEAT: u32 = 103;
    /// `dyne_step` result: a value left the fixed-point format; the state stays that of the step before, and every
    /// further step returns this.
    pub const STEP_OUT_OF_RANGE: i32 = 2;
    /// Configuration key base: `CFG_INPUT + i` sets input `i` of the network (on the device that holds it).
    pub const CFG_INPUT: u32 = 1000;
    /// Most network inputs.
    pub const INPUT_MAX: usize = 256;
    /// Configuration key: the high 32 bits of the next exact value (see [`CFG_EXACT`]).
    pub const CFG_BITS_HI: u32 = 1999;
    /// Configuration key base for exact values: `[CFG_BITS_HI, hi]` then `[CFG_EXACT + k, lo]` sets key `k` to the
    /// `f64` whose bits are `hi · 2^32 + lo`. Both halves are integers below 2^32, which every JSON reader reads
    /// exactly, so no decimal parsing (`strtod`) is involved (keys `k` below 4096). The default of
    /// `dyne-split-plan`; decimal values stay possible for configurations written by hand.
    pub const CFG_EXACT: u32 = 4096;

    /// `dyne_init2d` result: the plan is malformed (lists not increasing, too long, a vertex outside the grid, a
    /// received vertex that is also owned, or a link list on a face that is not an interface).
    pub const INIT_BAD_PLAN: i32 = -3;
}

/// Keys of `dyne_cfg` for `crates/motion-actor`, constant-velocity prediction of one area of a room (issue #656). In a step the
/// neighbours exchange cells, and every board finds where its own patches go. Values are whole numbers.
///
/// Steps by the clock: after `dyne_init2d` the optional `dyne_by_clock()` (0 = yes) makes `dyne_inbox_write` take messages of any
/// step, and `dyne_step` compute with the newest there are; `dyne_set_step(call)` says which call is next.
pub mod motion {
    /// Width of the room in patches of 3 by 3 cells.
    pub const CFG_ROOM_W: u32 = 40;
    /// Its height in patches.
    pub const CFG_ROOM_H: u32 = 41;
    /// Steps between the two pictures that are compared.
    pub const CFG_BACK: u32 = 42;
    /// Length of a step (ms).
    pub const CFG_STEP_MS: u32 = 43;
    /// A neighbour's cells that are older than so many steps are not used.
    pub const CFG_OLDEST: u32 = 44;
    /// A shift that was found longer ago than so many steps is not used.
    pub const CFG_OLDEST_SHIFT: u32 = 45;
    /// Rows of cells compared per step at most; 0: no limit.
    pub const CFG_LIMIT: u32 = 46;
    /// 1: every shift of every patch in full, to measure what that costs.
    pub const CFG_FULL: u32 = 47;
    /// Not 0: the solver makes its own moving picture, to measure without sensors; the number selects it.
    pub const CFG_TEST_PICTURE: u32 = 48;
    /// Four values per area, in patches: first column, first row, width, height. The own area first, then that of every
    /// link in the order of the faces.
    pub const CFG_AREA: u32 = 49;
    /// Times ahead that are predicted (ms).
    pub const AHEAD_MS: [i32; 4] = [500, 1000, 1500, 2000];
    /// Numbers `dyne_get` gives per own patch: its nine present cells, 0 to 255, then how many cells to the right and down it will
    /// have gone at each of [`AHEAD_MS`]. `dyne_input` takes the nine cells of every own patch.
    pub const PER_PATCH: usize = 9 + 2 * AHEAD_MS.len();
    /// Bytes in one value of a message: the value is the whole number with these as its lowest bytes, the first byte lowest.
    pub const BYTES_PER_VALUE: usize = 6;
}

/// One small model of a converted model on a microcontroller (`crates/sn-actor`, issue #574): the keys of its
/// configuration besides [`split::CFG_MODEL`], [`split::CFG_SUBSTEPS`] and the exact values of [`split::CFG_EXACT`].
///
/// With [`FORM_ITERATION`](small_model::FORM_ITERATION) the same solver computes one part of a linear system that is solved
/// by iteration with a global component, as a Poisson problem is (issue #575): `u_i = c_i + sum_j w_ij u_j`, one value per
/// place. The lists then mean: [`LIST_INPUT`](small_model::LIST_INPUT) the values to start from,
/// [`LIST_OUTSIDE`](small_model::LIST_OUTSIDE) the constants `c_i`, [`LIST_WEIGHTS`](small_model::LIST_WEIGHTS) the different
/// weights, [`LIST_NEIGHBORS`](small_model::LIST_NEIGHBORS) the slot of every `u_j` and the number of its weight, and
/// [`LIST_PROJECTION`](small_model::LIST_PROJECTION) the one number that residuals are multiplied by before they are squared.
///
/// The configuration is a few lists. [`CFG_LIST`](small_model::CFG_LIST) begins one,
/// [`CFG_ITEM`](small_model::CFG_ITEM) appends to it; every list is given once.
pub mod small_model {
    /// `split::CFG_MODEL`: a small model that computes in `f64`.
    pub const MODEL_SMALL: u32 = 12;
    /// The same in `f32`.
    pub const MODEL_SMALL_SINGLE: u32 = 13;

    /// Configuration key: begin the list with this number.
    pub const CFG_LIST: u32 = 200;
    /// Configuration key: append a value to the list.
    pub const CFG_ITEM: u32 = 201;

    /// Whole numbers: [`SHAPE_LEN`] of them (`SHAPE_*`), then `inputs, outputs, activation` of every layer of `phi` and
    /// of `psi`.
    pub const LIST_SHAPE: u32 = 0;
    /// Whole numbers, three per own place: the end of its neighbours in [`LIST_NEIGHBORS`], its set of weights, and
    /// the flags [`PLACE_BOUNDARY`] and [`PLACE_CLASSICAL`].
    pub const LIST_PLACES: u32 = 1;
    /// Whole numbers, two per neighbour of a place, in the order they are added: the neighbour's slot (own places
    /// first, then what each link brings) and its relative position's or term's number.
    pub const LIST_NEIGHBORS: u32 = 2;
    /// `LIST_SEND + face`, whole numbers: the own places whose values go over that face's link.
    pub const LIST_SEND: u32 = 3;
    /// Numbers: the input values of the own places.
    pub const LIST_INPUT: u32 = 12;
    /// Numbers. Networks: the relative positions, three numbers each, then `phi` and `psi`, per layer the weights row
    /// by row and the biases. Linear: every set's matrix for the place itself, then per term the matrix for the place
    /// and the one for the neighbour.
    pub const LIST_WEIGHTS: u32 = 13;
    /// Numbers: what reaches every own place from outside the domain, one per output value.
    pub const LIST_OUTSIDE: u32 = 14;
    /// Numbers: the summary's projection (empty without a global model).
    pub const LIST_PROJECTION: u32 = 15;
    /// How many lists there are.
    pub const LISTS: usize = 16;

    /// Input values per place.
    pub const SHAPE_VALUES_IN: usize = 0;
    /// Output values per place.
    pub const SHAPE_VALUES_OUT: usize = 1;
    /// Rounds in one use of the model.
    pub const SHAPE_ROUNDS: usize = 2;
    /// [`FORM_LINEAR`], [`FORM_NETWORK`] or [`FORM_ITERATION`].
    pub const SHAPE_FORM: usize = 3;
    /// The face of the link to the global model; [`NO_GLOBAL`] for a part without one. Where the other parts have one,
    /// such a part makes the same number of calls as they do.
    pub const SHAPE_GLOBAL_FACE: usize = 4;
    /// The layers of `phi`.
    pub const SHAPE_PHI_LAYERS: usize = 5;
    /// The layers of `psi`.
    pub const SHAPE_PSI_LAYERS: usize = 6;
    /// Sets of linear weights.
    pub const SHAPE_SETS: usize = 7;
    /// Relative positions (networks) or terms (linear).
    pub const SHAPE_TERMS: usize = 8;
    /// `SHAPE_RECEIVED + face`: the places whose values arrive over that face's link.
    pub const SHAPE_RECEIVED: usize = 9;
    /// How many of them there are.
    pub const SHAPE_LEN: usize = 18;

    /// [`SHAPE_FORM`]: a small model with linear weights.
    pub const FORM_LINEAR: u32 = 0;
    /// [`SHAPE_FORM`]: a small model with the networks `phi` and `psi`.
    pub const FORM_NETWORK: u32 = 1;
    /// [`SHAPE_FORM`]: a linear system solved by iteration. One iteration is three calls of `dyne_step`: the border values
    /// go to the neighbours and the residuals are computed; their sum and the sum of their squares go to the global
    /// component; it answers with [`ORDER_STOP`], [`ORDER_SWEEP`] or [`ORDER_CORRECT`], the correction of this part, and
    /// that of the neighbour on every other face with a link, in the order of the faces.
    pub const FORM_ITERATION: u32 = 2;
    /// The calls of `dyne_step` in one iteration.
    pub const ITERATION_CALLS: u64 = 3;
    /// The solve has ended: the values stay as they are.
    pub const ORDER_STOP: f64 = 0.0;
    /// One sweep, without a correction before it (the first iteration).
    pub const ORDER_SWEEP: f64 = 1.0;
    /// The corrections, then one sweep.
    pub const ORDER_CORRECT: f64 = 2.0;

    /// [`SHAPE_GLOBAL_FACE`]: there is no global model.
    pub const NO_GLOBAL: u32 = super::field2d::LINKS_MAX as u32;
    /// The place is at the domain's boundary.
    pub const PLACE_BOUNDARY: u32 = 1;
    /// A classical solver's coefficients compute the place; the global model's correction is not applied.
    pub const PLACE_CLASSICAL: u32 = 2;

    /// `dyne_step` result: the model is to run again, but its output cannot be its next input, or `dyne_input` gave only some
    /// of the values.
    pub const STEP_NO_INPUT: i32 = 3;

    /// Result of the optional export `dyne_input(k: u32, value: f64) -> i32` (issue #608): input value `k` of the next use is
    /// taken. A solver with this export has `dyne_input_len() -> u32` too, the number of values of one use. All of them
    /// are given in order from 0, before the use's first message is read from the outbox.
    pub const INPUT_OK: i32 = 0;
    /// `dyne_input` result: not now (within a use) or not this value (out of order or too many); nothing changed.
    pub const INPUT_REFUSED: i32 = 1;
}
