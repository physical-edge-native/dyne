//! 模擬の部屋 (場面ファイル) と模擬のセンサ。**シミュレータ専用**。
//!
//! 設計書 docs/2026-10-10-shape-grid-actor-design.md §4。正解の形状はここにだけあり、
//! アクターには渡さない (アクターが受け取るのは測距フレーム=センサが返すのと同じ形のデータ)。
//!
//! 場面ファイルの書式 (1行1要素、単位メートル、`#` 以降は注釈):
//!   room x0 y0 x1 y1              外壁 (長方形。内側が部屋)
//!   roompoly x1 y1 x2 y2 ...      外壁 (多角形。内側が部屋)
//!   box x0 y0 x1 y1 [高さ]        遮蔽物 (長方形。高さは表示・書き出し用で、計算には使わない)
//!   poly x1 y1 x2 y2 ...          遮蔽物 (多角形)
//!   circle cx cy r                遮蔽物 (円)
//!   sensor id x y yaw_deg [高さ]  センサ (向きは x軸から反時計回りの度。高さは記録のみ)
//!
//! 動く箱 (2026-11-11、docs/2026-11-11-dynamic-shape.md。形の変化への追従の検証用):
//!   movebox 名前 x0 y0 x1 y1 [高さ]  動く箱の最初の位置 (長方形)
//!   move 名前 ステップ x0 y0 x1 y1    そのステップの測距から箱をこの位置に置く (瞬間移動)
//!   move 名前 ステップ off            そのステップから箱を測距の面から外す (持ち上げて運んでいる間)
//!   pan N D   サーボの首振りの模擬: センサ id は (id mod N) == (ステップ / D) mod N のステップだけ測る
//!             (2026-11-13、docs/2026-11-11-shape-speedup.md。無い場面ファイルの動作・出力は従来と同じ)
//!   ステップは測距フレームの番号 (= シミュレータのステップ)。正解の形状 (採点) も同じ時刻で切り替わる。
//!
//! Moving sensors (issue #369, for phot: sensors carried by a robot):
//!   movesensor id step x y yaw_deg   from that step on, sensor `id` (defined by a `sensor` line) has this pose.
//!   Steps increase per sensor. The frames of that step come from the new pose, and the shape solver's node that
//!   owns the new position receives it before that step's frames (see dyne-sim2d's main). A scene without
//!   `movesensor` behaves and prints as before.
//!   動く箱の無い場面ファイルの動作・出力は従来と同じ。

use dyne_core::rng::{derive_seed, Rng};

#[derive(Clone, Debug)]
pub struct Sensor {
    pub id: u32,
    pub x: f64,
    pub y: f64,
    pub yaw: f64,
    pub height: f64,
}

#[derive(Clone, Debug)]
pub struct Scene {
    /// 外壁の多角形 (頂点列。閉じている)
    pub room: Vec<(f64, f64)>,
    /// 遮蔽物の多角形
    pub polys: Vec<Vec<(f64, f64)>>,
    /// 遮蔽物の円 (cx, cy, r)
    pub circles: Vec<(f64, f64, f64)>,
    pub sensors: Vec<Sensor>,
    /// 動く箱 (無ければ静止した場面)
    pub movers: Vec<Mover>,
    /// サーボの首振りの模擬 (pan N D): センサ id は (id mod N) == (ステップ / D) mod N のステップだけ
    /// 測る (同じ位置の向き違いを別のセンサ id で書き、N 方向を D ステップずつ順に向く)。無ければ全センサが毎ステップ測る
    pub pan: Option<(u32, u64)>,
    /// Moving sensors (`movesensor`, issue #369): (sensor id, step, x, y, yaw in rad), in file order; each sensor's
    /// steps increase
    pub sensor_moves: Vec<(u32, u64, f64, f64, f64)>,
}

/// 動く箱: 名前と、(切り替えのステップ, 位置 (None = 測距の面に無い)) の列 (ステップの昇順)
#[derive(Clone, Debug)]
pub struct Mover {
    pub name: String,
    pub poses: Vec<(u64, Option<Vec<(f64, f64)>>)>,
}

impl Mover {
    /// ステップ step での位置
    pub fn pose_at(&self, step: u64) -> Option<&Vec<(f64, f64)>> {
        let mut cur = None;
        for (s, p) in &self.poses {
            if *s <= step {
                cur = p.as_ref();
            }
        }
        cur
    }
}

fn nums(toks: &[&str], line: usize) -> Vec<f64> {
    toks.iter()
        .map(|t| t.parse::<f64>().unwrap_or_else(|_| panic!("場面ファイル {line}行目: 数値でない '{t}'")))
        .collect()
}

fn rect(v: &[f64]) -> Vec<(f64, f64)> {
    let (x0, y0, x1, y1) = (v[0].min(v[2]), v[1].min(v[3]), v[0].max(v[2]), v[1].max(v[3]));
    vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
}

fn pairs(v: &[f64], line: usize) -> Vec<(f64, f64)> {
    assert!(v.len() >= 6 && v.len() % 2 == 0, "場面ファイル {line}行目: 多角形は3頂点以上の x y の組");
    v.chunks(2).map(|c| (c[0], c[1])).collect()
}

impl Scene {
    pub fn parse(text: &str) -> Scene {
        let mut sc = Scene {
            room: Vec::new(),
            polys: Vec::new(),
            circles: Vec::new(),
            sensors: Vec::new(),
            movers: Vec::new(),
            pan: None,
            sensor_moves: Vec::new(),
        };
        for (ln, raw) in text.lines().enumerate() {
            let line = ln + 1;
            let body = raw.split('#').next().unwrap().trim();
            if body.is_empty() {
                continue;
            }
            let toks: Vec<&str> = body.split_whitespace().collect();
            // 動く箱 (先頭の引数が名前なので数値の解釈より先に扱う)
            if toks[0] == "movebox" {
                assert!(toks.len() == 6 || toks.len() == 7, "場面ファイル {line}行目: movebox 名前 x0 y0 x1 y1 [高さ]");
                let name = toks[1].to_string();
                assert!(sc.movers.iter().all(|m| m.name != name), "場面ファイル {line}行目: 動く箱 '{name}' が重複");
                let v = nums(&toks[2..], line);
                sc.movers.push(Mover { name, poses: vec![(0, Some(rect(&v[..4])))] });
                continue;
            }
            if toks[0] == "move" {
                assert!(toks.len() == 4 || toks.len() == 7, "場面ファイル {line}行目: move 名前 ステップ (x0 y0 x1 y1 | off)");
                let step: u64 = toks[2].parse().unwrap_or_else(|_| panic!("場面ファイル {line}行目: ステップが整数でない"));
                let pose = if toks.len() == 4 {
                    assert_eq!(toks[3], "off", "場面ファイル {line}行目: move 名前 ステップ off");
                    None
                } else {
                    Some(rect(&nums(&toks[3..], line)))
                };
                let m = sc
                    .movers
                    .iter_mut()
                    .find(|m| m.name == toks[1])
                    .unwrap_or_else(|| panic!("場面ファイル {line}行目: 動く箱 '{}' が movebox で定義されていない", toks[1]));
                assert!(step > m.poses.last().unwrap().0, "場面ファイル {line}行目: move のステップは箱ごとに増加順");
                m.poses.push((step, pose));
                continue;
            }
            if toks[0] == "movesensor" {
                assert_eq!(toks.len(), 6, "scene line {line}: movesensor id step x y yaw_deg");
                let id: u32 = toks[1].parse().unwrap_or_else(|_| panic!("scene line {line}: the sensor id is not an integer"));
                let step: u64 = toks[2].parse().unwrap_or_else(|_| panic!("scene line {line}: the step is not an integer"));
                assert!(step >= 1, "scene line {line}: movesensor steps start at 1 (step 0 is the sensor line)");
                let v = nums(&toks[3..], line);
                let last = sc.sensor_moves.iter().filter(|m| m.0 == id).map(|m| m.1).max();
                assert!(last.is_none_or(|l| step > l), "scene line {line}: movesensor steps increase per sensor");
                sc.sensor_moves.push((id, step, v[0], v[1], v[2].to_radians()));
                continue;
            }
            let v = nums(&toks[1..], line);
            match toks[0] {
                "room" => {
                    assert_eq!(v.len(), 4, "場面ファイル {line}行目: room x0 y0 x1 y1");
                    sc.room = rect(&v);
                }
                "roompoly" => sc.room = pairs(&v, line),
                "box" => {
                    assert!(v.len() == 4 || v.len() == 5, "場面ファイル {line}行目: box x0 y0 x1 y1 [高さ]");
                    sc.polys.push(rect(&v[..4]));
                }
                "poly" => sc.polys.push(pairs(&v, line)),
                "circle" => {
                    assert_eq!(v.len(), 3, "場面ファイル {line}行目: circle cx cy r");
                    sc.circles.push((v[0], v[1], v[2]));
                }
                "sensor" => {
                    assert!(v.len() == 4 || v.len() == 5, "場面ファイル {line}行目: sensor id x y yaw_deg [高さ]");
                    sc.sensors.push(Sensor {
                        id: v[0] as u32,
                        x: v[1],
                        y: v[2],
                        yaw: v[3].to_radians(),
                        height: if v.len() == 5 { v[4] } else { 0.0 },
                    });
                }
                "pan" => {
                    assert!(v.len() == 2 && v[0] >= 1.0 && v[1] >= 1.0, "場面ファイル {line}行目: pan N D (N 方向・D ステップずつ)");
                    sc.pan = Some((v[0] as u32, v[1] as u64));
                }
                k => panic!("場面ファイル {line}行目: 未知の要素 '{k}'"),
            }
        }
        assert!(!sc.room.is_empty(), "場面ファイルに room / roompoly が無い");
        for m in &sc.sensor_moves {
            assert!(sc.sensors.iter().any(|s| s.id == m.0), "movesensor: sensor {} has no sensor line", m.0);
        }
        for &step in &sc.change_steps() {
            let now = sc.at_step(step);
            for s in &sc.sensors {
                assert!(s.id < 64, "センサIDは0〜63");
                assert!(now.signed_distance(s.x, s.y) > 0.0, "センサ{}が部屋の空きの外にある (ステップ{step})", s.id);
            }
        }
        sc
    }

    /// 形が切り替わるステップの一覧 (0 を含む昇順)
    pub fn change_steps(&self) -> Vec<u64> {
        let mut v: Vec<u64> = vec![0];
        for m in &self.movers {
            v.extend(m.poses.iter().map(|p| p.0));
        }
        v.extend(self.sensor_moves.iter().map(|m| m.1));
        v.sort_unstable();
        v.dedup();
        v
    }

    /// ステップ step の形 (動く箱をその時の位置に置いた静止した場面)。
    /// 動く箱は静止した遮蔽物の後ろに足す (動く箱の無い場面では自分と同じ内容)
    pub fn at_step(&self, step: u64) -> Scene {
        let mut sc = Scene {
            room: self.room.clone(),
            polys: self.polys.clone(),
            circles: self.circles.clone(),
            sensors: self.sensors.clone(),
            movers: Vec::new(),
            pan: self.pan,
            sensor_moves: Vec::new(),
        };
        // moving sensors: the last pose at or before this step
        for &(id, s, x, y, yaw) in &self.sensor_moves {
            if s <= step {
                if let Some(t) = sc.sensors.iter_mut().find(|t| t.id == id) {
                    (t.x, t.y, t.yaw) = (x, y, yaw);
                }
            }
        }
        for m in &self.movers {
            if let Some(p) = m.pose_at(step) {
                sc.polys.push(p.clone());
            }
        }
        sc
    }

    /// 外壁の外接長方形 (x0, y0, x1, y1)
    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        let mut b = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for &(x, y) in &self.room {
            b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y));
        }
        b
    }

    fn edges(&self) -> impl Iterator<Item = ((f64, f64), (f64, f64))> + '_ {
        let ring = |p: &Vec<(f64, f64)>| {
            let n = p.len();
            (0..n).map(move |i| (p[i], p[(i + 1) % n])).collect::<Vec<_>>()
        };
        ring(&self.room).into_iter().chain(self.polys.iter().flat_map(ring))
    }

    /// 光線 (原点, 単位ベクトル) が最初に当たる表面までの距離。当たらなければ None
    pub fn raycast(&self, ox: f64, oy: f64, vx: f64, vy: f64) -> Option<f64> {
        let mut best: Option<f64> = None;
        let mut take = |t: f64| {
            if t > 1e-9 && best.map_or(true, |b| t < b) {
                best = Some(t);
            }
        };
        for ((ax, ay), (bx, by)) in self.edges() {
            // o + t v = a + u (b − a)
            let (ex, ey) = (bx - ax, by - ay);
            let den = vx * ey - vy * ex;
            if den.abs() < 1e-15 {
                continue;
            }
            let (wx, wy) = (ax - ox, ay - oy);
            let t = (wx * ey - wy * ex) / den;
            let u = (wx * vy - wy * vx) / den;
            if (0.0..=1.0).contains(&u) {
                take(t);
            }
        }
        for &(cx, cy, r) in &self.circles {
            let (px, py) = (ox - cx, oy - cy);
            let b = px * vx + py * vy;
            let c = px * px + py * py - r * r;
            let disc = b * b - c;
            if disc >= 0.0 {
                let sq = libm::sqrt(disc);
                take(-b - sq);
                take(-b + sq);
            }
        }
        best
    }

    /// 正解の符号つき距離 (部屋の空きで正、遮蔽物の中・外壁の外で負)
    pub fn signed_distance(&self, x: f64, y: f64) -> f64 {
        let mut d = f64::MAX;
        for ((ax, ay), (bx, by)) in self.edges() {
            d = d.min(seg_dist(x, y, ax, ay, bx, by));
        }
        let mut inside_obstacle = false;
        for &(cx, cy, r) in &self.circles {
            let q = libm::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
            d = d.min((q - r).abs());
            if q < r {
                inside_obstacle = true;
            }
        }
        for p in &self.polys {
            if point_in_poly(x, y, p) {
                inside_obstacle = true;
            }
        }
        let free = point_in_poly(x, y, &self.room) && !inside_obstacle;
        if free { d } else { -d }
    }

    /// The same points as [`Scene::surface_samples`], in the same order, each with the unit normal pointing into the
    /// free space of the room (issue #200: the placement planner needs the angle at which a sensor sees the surface).
    /// Each normal points to the side with free space, checked per point with `signed_distance`.
    #[allow(dead_code)] // used by the dyne-place binary
    pub fn surface_samples_normals(&self, step: f64) -> Vec<((f64, f64), (f64, f64))> {
        let mut out = Vec::new();
        for ((ax, ay), (bx, by)) in self.edges() {
            let len = libm::sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay));
            let n = (len / step).ceil().max(1.0) as usize;
            let (nx, ny) = (-(by - ay) / len, (bx - ax) / len);
            for k in 0..n {
                let t = (k as f64 + 0.5) / n as f64;
                let (x, y) = (ax + t * (bx - ax), ay + t * (by - ay));
                // the side with free space (a surface with no free side, e.g. a box against a wall, keeps the first)
                let flip = self.signed_distance(x + 1e-4 * nx, y + 1e-4 * ny) <= 0.0
                    && self.signed_distance(x - 1e-4 * nx, y - 1e-4 * ny) > 0.0;
                out.push(((x, y), if flip { (-nx, -ny) } else { (nx, ny) }));
            }
        }
        for &(cx, cy, r) in &self.circles {
            let n = ((2.0 * std::f64::consts::PI * r) / step).ceil().max(4.0) as usize;
            for k in 0..n {
                let th = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
                let (c, s) = (libm::cos(th), libm::sin(th));
                out.push(((cx + r * c, cy + r * s), (c, s)));
            }
        }
        out
    }

    /// 表面上に間隔 step で点を取る (覆い率の採点用)
    pub fn surface_samples(&self, step: f64) -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        for ((ax, ay), (bx, by)) in self.edges() {
            let len = libm::sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay));
            let n = (len / step).ceil().max(1.0) as usize;
            for k in 0..n {
                let t = (k as f64 + 0.5) / n as f64;
                out.push((ax + t * (bx - ax), ay + t * (by - ay)));
            }
        }
        for &(cx, cy, r) in &self.circles {
            let n = ((2.0 * std::f64::consts::PI * r) / step).ceil().max(4.0) as usize;
            for k in 0..n {
                let th = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
                out.push((cx + r * libm::cos(th), cy + r * libm::sin(th)));
            }
        }
        out
    }
}

fn seg_dist(x: f64, y: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let (ex, ey) = (bx - ax, by - ay);
    let l2 = ex * ex + ey * ey;
    let t = if l2 > 0.0 { (((x - ax) * ex + (y - ay) * ey) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let (px, py) = (ax + t * ex - x, ay + t * ey - y);
    libm::sqrt(px * px + py * py)
}

fn point_in_poly(x: f64, y: f64, p: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let n = p.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = p[i];
        let (xj, yj) = p[j];
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// 模擬のセンサの設定
#[derive(Clone, Debug)]
pub struct SensorModel {
    pub cols: u32,
    pub fov: f64,
    pub max_range: f64,
    pub noise_m: f64,
    /// 0 = 斜めの距離、1 = 正面への垂直距離 (dyne_wire::abi::sdf2d::RANGE_DEF_*)
    pub range_def: u32,
    /// Angle errors (issue #153): (sensor id, error in rad). The simulated rays point at `yaw + error`, while the
    /// solver is still told `yaw`, as when a servo's angle is off. Empty = no error (the frames are unchanged).
    pub yaw_err: Vec<(u32, f64)>,
}

impl SensorModel {
    /// The angle error of a sensor id (None = no error).
    pub fn yaw_error(&self, id: u32) -> Option<f64> {
        self.yaw_err.iter().find(|(i, _)| *i == id).map(|&(_, e)| e)
    }
}

/// Angle errors for `--yaw-error-sigma-deg` (issue #153): one error per device, where a device is a distinct sensor
/// position (x, y), as the pan positions of one servo share its misalignment. Each error is drawn from N(0, sigma)
/// with its own random stream derive_seed(seed, 5000 + index of the position in order of first appearance), so the
/// errors do not depend on the network's or the noise's random numbers.
pub fn yaw_errors_per_device(sc: &Scene, sigma_rad: f64, seed: u64) -> Vec<(u32, f64)> {
    let mut positions: Vec<(f64, f64)> = Vec::new();
    let mut out = Vec::new();
    for s in &sc.sensors {
        let k = match positions.iter().position(|&(x, y)| x == s.x && y == s.y) {
            Some(k) => k,
            None => {
                positions.push((s.x, s.y));
                positions.len() - 1
            }
        };
        let mut r = Rng::new(derive_seed(seed, 5000 + k as u64));
        let u1 = r.uniform().max(1e-300);
        let u2 = r.uniform();
        let n01 = libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(2.0 * std::f64::consts::PI * u2);
        out.push((s.id, sigma_rad * n01));
    }
    out
}

/// The target as measured by hand (issue #153): every vertex of the room and the boxes, and every circle's centre,
/// moved by an independent N(0, sigma_m) error on each axis, from `seed`. The devices see the true target; the
/// calibration is given this one, so a tape-measure error biases the estimated offsets.
pub fn believed_target(target: &Scene, sigma_m: f64, seed: u64) -> Scene {
    let mut r = Rng::new(derive_seed(seed, 0xCA11C));
    let mut n01 = move || {
        let u1 = r.uniform().max(1e-300);
        let u2 = r.uniform();
        libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(2.0 * std::f64::consts::PI * u2)
    };
    let mut b = target.clone();
    for v in b.room.iter_mut().chain(b.polys.iter_mut().flatten()) {
        v.0 += sigma_m * n01();
        v.1 += sigma_m * n01();
    }
    for c in b.circles.iter_mut() {
        c.0 += sigma_m * n01();
        c.1 += sigma_m * n01();
    }
    b
}

/// Angle calibration (issue #153, step 2): estimate each device's angle offset from frames of a known target.
///
/// `target` is the known geometry (walls and boxes measured by hand); its sensors are the devices' nominal poses.
/// `frames` are distance frames taken while the devices look at that target (as from [`make_frames`]). For each
/// device (a distinct sensor position, whose pan positions share one offset), the offset `e` minimises
/// sum (mean measured distance - distance predicted at yaw + e)^2 over the zones that measured a valid distance in
/// every frame; a zone predicted to miss the target counts as a residual of `max_range` minus the measured distance.
/// The search is a grid over +-`range_rad` in steps of `grid_rad`, then a golden-section refinement of the best cell.
/// Returns (sensor id, estimated offset in rad) in the order of `target.sensors`. Deterministic.
pub fn calibrate_yaw(
    target: &Scene,
    model: &SensorModel,
    frames: &[Vec<Vec<(f64, u32)>>],
    range_rad: f64,
    grid_rad: f64,
) -> Vec<(u32, f64)> {
    // mean distance of each (sensor, zone) that was valid in every frame
    let ns = target.sensors.len();
    let mut mean: Vec<Vec<Option<f64>>> = vec![vec![Some(0.0); model.cols as usize]; ns];
    for f in frames {
        for si in 0..ns {
            for (c, &(d, st)) in f[si].iter().enumerate() {
                mean[si][c] = match (mean[si][c], st == STATUS_VALID) {
                    (Some(a), true) => Some(a + d),
                    _ => None,
                };
            }
        }
    }
    let nf = frames.len().max(1) as f64;
    // group the sensors by device position
    let mut devices: Vec<((f64, f64), Vec<usize>)> = Vec::new();
    for (si, s) in target.sensors.iter().enumerate() {
        match devices.iter_mut().find(|(p, _)| *p == (s.x, s.y)) {
            Some((_, v)) => v.push(si),
            None => devices.push(((s.x, s.y), vec![si])),
        }
    }
    let cost = |members: &[usize], e: f64| -> f64 {
        let mut sum = 0.0;
        for &si in members {
            let s = &target.sensors[si];
            for c in 0..model.cols {
                let Some(m) = mean[si][c as usize] else { continue };
                let m = m / nf;
                let off = dyne_wire::zone_angle_offset(c, model.cols, model.fov);
                let th = s.yaw + e + off;
                let pred = match target.raycast(s.x, s.y, libm::cos(th), libm::sin(th)) {
                    Some(t) if t <= model.max_range => {
                        if model.range_def == 1 {
                            t * libm::cos(off)
                        } else {
                            t
                        }
                    }
                    _ => model.max_range,
                };
                sum += (m - pred) * (m - pred);
            }
        }
        sum
    };
    let mut est = vec![0.0; ns];
    for (_, members) in &devices {
        let n = libm::round(range_rad / grid_rad) as i64;
        let (mut best, mut best_c) = (0.0, f64::INFINITY);
        for k in -n..=n {
            let e = k as f64 * grid_rad;
            let c = cost(members, e);
            if c < best_c {
                best = e;
                best_c = c;
            }
        }
        // golden-section search in [best - grid, best + grid]
        let g = 0.5 * (libm::sqrt(5.0) - 1.0);
        let (mut a, mut b) = (best - grid_rad, best + grid_rad);
        let mut x1 = b - g * (b - a);
        let mut x2 = a + g * (b - a);
        let (mut f1, mut f2) = (cost(members, x1), cost(members, x2));
        for _ in 0..40 {
            if f1 <= f2 {
                b = x2;
                x2 = x1;
                f2 = f1;
                x1 = b - g * (b - a);
                f1 = cost(members, x1);
            } else {
                a = x1;
                x1 = x2;
                f1 = f2;
                x2 = a + g * (b - a);
                f2 = cost(members, x2);
            }
        }
        let fine = 0.5 * (a + b);
        let e = if cost(members, fine) <= best_c { fine } else { best };
        for &si in members {
            est[si] = e;
        }
    }
    target.sensors.iter().zip(est).map(|(s, e)| (s.id, e)).collect()
}

/// 状態値: 有効 / 対象なし (VL53L5CX の値に合わせる)
pub const STATUS_VALID: u32 = 5;
pub const STATUS_NO_TARGET: u32 = 255;

/// 全ステップ×全センサの測距フレーム (区画ごとの (距離, 状態値)) を前もって作る。
/// 乱数はセンサごとに derive_seed(大域シード, 1000+センサID) で分離 (ネットワークの乱数とは独立)
pub fn make_frames(sc: &Scene, model: &SensorModel, steps: u64, seed: u64) -> Vec<Vec<Vec<(f64, u32)>>> {
    let mut rngs: Vec<Rng> = sc.sensors.iter().map(|s| Rng::new(derive_seed(seed, 1000 + s.id as u64))).collect();
    let mut frames = Vec::with_capacity(steps as usize);
    let changes = sc.change_steps();
    let mut now = sc.at_step(0);
    for step in 0..steps {
        if step > 0 && changes.binary_search(&step).is_ok() {
            now = sc.at_step(step);
        }
        let sc = &now;
        let mut per_sensor = Vec::with_capacity(sc.sensors.len());
        for (si, s) in sc.sensors.iter().enumerate() {
            let mut zones = Vec::with_capacity(model.cols as usize);
            for c in 0..model.cols {
                let off = dyne_wire::zone_angle_offset(c, model.cols, model.fov);
                let th = match model.yaw_error(s.id) {
                    Some(e) => s.yaw + e + off,
                    None => s.yaw + off,
                };
                let (vx, vy) = (libm::cos(th), libm::sin(th));
                // 雑音は区画ごとに必ず2本消費する (当たり外れで乱数の列がずれないように)
                let u1 = rngs[si].uniform().max(1e-300);
                let u2 = rngs[si].uniform();
                let n01 = libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(2.0 * std::f64::consts::PI * u2);
                match sc.raycast(s.x, s.y, vx, vy) {
                    Some(t) if t <= model.max_range => {
                        let mut dist = if model.range_def == 1 { t * libm::cos(off) } else { t };
                        dist += model.noise_m * n01;
                        zones.push((dist.max(1e-3), STATUS_VALID));
                    }
                    _ => zones.push((0.0, STATUS_NO_TARGET)),
                }
            }
            per_sensor.push(zones);
        }
        frames.push(per_sensor);
    }
    frames
}

#[cfg(test)]
mod tests {
    /// Issue #153: an angle error turns the rays by exactly that error, only for the chosen sensor, and the errors
    /// per device are shared by the pan positions of one device.
    #[test]
    fn yaw_error_turns_only_the_chosen_sensor() {
        let sc = Scene::parse("room 0 0 4 3\nsensor 0 1 1 0\nsensor 1 1 1 90\nsensor 2 3 2 180\n");
        let base = SensorModel { cols: 4, fov: 0.5, max_range: 10.0, noise_m: 0.0, range_def: 0, yaw_err: Vec::new() };
        let mut turned = base.clone();
        turned.yaw_err = vec![(1, 0.1)];
        let a = make_frames(&sc, &base, 1, 7);
        let b = make_frames(&sc, &turned, 1, 7);
        assert_eq!(a[0][0], b[0][0]);
        assert_eq!(a[0][2], b[0][2]);
        assert_ne!(a[0][1], b[0][1]);
        // the same frames as an unturned sensor whose scene yaw already includes the error
        let sc2 = Scene::parse("room 0 0 4 3\nsensor 0 1 1 0\nsensor 1 1 1 95.72957795130823\nsensor 2 3 2 180\n");
        let c = make_frames(&sc2, &base, 1, 7);
        for (x, y) in b[0][1].iter().zip(&c[0][1]) {
            assert!((x.0 - y.0).abs() < 1e-12, "{x:?} vs {y:?}");
        }
        let e = yaw_errors_per_device(&sc, 0.02, 42);
        assert_eq!(e.len(), 3);
        assert_eq!(e[0].1.to_bits(), e[1].1.to_bits(), "sensors 0 and 1 share a position");
        assert_ne!(e[0].1.to_bits(), e[2].1.to_bits());
        assert_eq!(e, yaw_errors_per_device(&sc, 0.02, 42));
    }

    use super::*;

    /// Issue #153, step 2: the calibration recovers injected per-device offsets from frames of a known room.
    #[test]
    fn calibration_recovers_injected_offsets() {
        use super::*;
        let sc = Scene::parse(
            "room 0 0 4 2.6\nsensor 0 0.7 0.35 22.5\nsensor 1 0.7 0.35 67.5\nsensor 2 2.0 0.35 112.5\nsensor 3 3.0 2.2 -60\n",
        );
        let mut model = SensorModel { cols: 4, fov: 0.5, max_range: 4.0, noise_m: 0.005, range_def: 0, yaw_err: Vec::new() };
        model.yaw_err = yaw_errors_per_device(&sc, 3f64.to_radians(), 7);
        let frames = make_frames(&sc, &model, 20, 7);
        let clean = SensorModel { yaw_err: Vec::new(), ..model.clone() };
        let est = calibrate_yaw(&sc, &clean, &frames, 10f64.to_radians(), 0.1f64.to_radians());
        for ((id, e), (id2, truth)) in est.iter().zip(&model.yaw_err) {
            assert_eq!(id, id2);
            assert!((e - truth).abs() < 0.2f64.to_radians(), "sensor {id}: estimated {e}, injected {truth}");
        }
        // the two pan positions of one device share one estimate
        assert_eq!(est[0].1, est[1].1);
    }

    /// Issue #153: a target measured by hand. Zero error gives the target itself, the error is deterministic, and a
    /// 10 mm error leaves the estimated offsets within 0.3 degrees on this small room (a bias, not a failure).
    #[test]
    fn believed_target_is_deterministic_and_bounded() {
        use super::*;
        let sc = Scene::parse(
            "room 0 0 4 2.6\nbox 1.5 1.0 2.0 1.4\ncircle 3.2 0.6 0.1\nsensor 0 0.7 0.35 22.5\nsensor 2 2.0 0.35 112.5\nsensor 3 3.0 2.2 -60\n",
        );
        let same = believed_target(&sc, 0.0, 3);
        assert_eq!((same.room.clone(), same.polys.clone(), same.circles.clone()), (sc.room.clone(), sc.polys.clone(), sc.circles.clone()));
        let (a, b) = (believed_target(&sc, 0.01, 3), believed_target(&sc, 0.01, 3));
        assert_eq!(a.room, b.room);
        assert_ne!(a.room, sc.room);
        assert!(a.room.iter().zip(&sc.room).all(|(p, q)| (p.0 - q.0).abs() < 0.06 && (p.1 - q.1).abs() < 0.06));
        let mut model = SensorModel { cols: 4, fov: 0.5, max_range: 4.0, noise_m: 0.005, range_def: 0, yaw_err: Vec::new() };
        model.yaw_err = yaw_errors_per_device(&sc, 3f64.to_radians(), 7);
        let frames = make_frames(&sc, &model, 20, 7);
        let clean = SensorModel { yaw_err: Vec::new(), ..model.clone() };
        let est = calibrate_yaw(&a, &clean, &frames, 10f64.to_radians(), 0.1f64.to_radians());
        for ((id, e), (_, truth)) in est.iter().zip(&model.yaw_err) {
            assert!((e - truth).abs() < 0.3f64.to_radians(), "sensor {id}: estimated {e}, injected {truth}");
        }
    }

    #[test]
    fn room_box_circle() {
        let sc = Scene::parse("room 0 0 4 4\nbox 1 1 2 2\ncircle 3 3 0.1\nsensor 0 0.5 0.5 0\n");
        // 空きの中心付近は正、箱の中は負、壁の外は負
        assert!(sc.signed_distance(3.0, 1.0) > 0.0);
        assert!(sc.signed_distance(1.5, 1.5) < 0.0);
        assert!(sc.signed_distance(4.5, 1.0) < 0.0);
        assert!((sc.signed_distance(0.5, 3.0) - 0.5).abs() < 1e-12);
        // x 方向の光線は x=4 の壁に 3.5 で当たる
        assert!((sc.raycast(0.5, 0.5, 1.0, 0.0).unwrap() - 3.5).abs() < 1e-12);
        // 箱に当たる (1,1)-(2,2) へ y=1.5 の光線
        assert!((sc.raycast(0.5, 1.5, 1.0, 0.0).unwrap() - 0.5).abs() < 1e-12);
        // 円に当たる
        assert!((sc.raycast(2.0, 3.0, 1.0, 0.0).unwrap() - 0.9).abs() < 1e-12);
    }

    #[test]
    fn moving_box() {
        let sc = Scene::parse(
            "room 0 0 4 4
movebox b 1 1 2 2
move b 10 off
move b 15 2.5 1 3.5 2
sensor 0 0.5 1.5 0
",
        );
        assert_eq!(sc.change_steps(), vec![0, 10, 15]);
        // ステップ9までは (1,1)-(2,2) に当たり、10〜14は奥の壁、15からは (2.5,1)-(3.5,2) に当たる
        assert!((sc.at_step(9).raycast(0.5, 1.5, 1.0, 0.0).unwrap() - 0.5).abs() < 1e-12);
        assert!((sc.at_step(10).raycast(0.5, 1.5, 1.0, 0.0).unwrap() - 3.5).abs() < 1e-12);
        assert!((sc.at_step(15).raycast(0.5, 1.5, 1.0, 0.0).unwrap() - 2.0).abs() < 1e-12);
        assert!(sc.at_step(20).signed_distance(1.5, 1.5) > 0.0);
        assert!(sc.at_step(0).signed_distance(1.5, 1.5) < 0.0);
    }
}

#[cfg(test)]
mod movesensor_tests {
    use super::*;

    /// After a `movesensor` (issue #369), the frames of that sensor are those of a fixed sensor at the new pose, from
    /// the move step on, bit for bit; before it, those of the old pose. The other sensors are unchanged.
    #[test]
    fn frames_after_a_move_come_from_the_new_pose() {
        let base = "room 0 0 3.6 2.7\nbox 0.0 0.0 1.1 0.55\nbox 2.6 0.0 3.6 1.95\nsensor 0 0.6 1.0 0\nsensor 3 3.5 2.6 205\n";
        let moved = Scene::parse(&format!("{base}movesensor 0 30 0.6 1.0 5\n"));
        let fixed_old = Scene::parse(base);
        let fixed_new = Scene::parse(&base.replace("sensor 0 0.6 1.0 0", "sensor 0 0.6 1.0 5"));
        let m = SensorModel { cols: 8, fov: 45f64.to_radians(), max_range: 4.0, noise_m: 0.01, range_def: 0, yaw_err: vec![] };
        let (a, old, new) = (make_frames(&moved, &m, 40, 1), make_frames(&fixed_old, &m, 40, 1), make_frames(&fixed_new, &m, 40, 1));
        let bits = |v: &Vec<(f64, u32)>| v.iter().map(|z| (z.0.to_bits(), z.1)).collect::<Vec<_>>();
        for s in 0..40 {
            let want = if s < 30 { &old[s][0] } else { &new[s][0] };
            assert_eq!(bits(&a[s][0]), bits(want), "step {s}");
            assert_eq!(bits(&a[s][1]), bits(&old[s][1]), "step {s}: sensor 3 does not move");
        }
        assert_eq!(moved.change_steps(), vec![0, 30]);
    }

    #[test]
    #[should_panic(expected = "has no sensor line")]
    fn a_move_of_an_unknown_sensor_is_refused() {
        Scene::parse("room 0 0 3 3\nsensor 0 1 1 0\nmovesensor 5 10 1 2 0\n");
    }
}
