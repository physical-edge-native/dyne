//! The figures on the pages about public models agree with one another.
//!
//! What was measured there cannot be measured again in a test: the models are large and not in this repository. But a page
//! also works figures out from others, sums, ratios, times from bytes, and those have to be right, and a share or a count
//! has to be possible. A figure that is mistyped or taken from another run shows in this way.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.

type Rows = Vec<Vec<String>>;

fn page(name: &str) -> String {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs").join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The rows of the table whose first line begins with `head`, without the emphasis.
fn table(page: &str, head: &str) -> Rows {
    let lines = page.lines().skip_while(|l| !l.starts_with(head)).skip(2).take_while(|l| l.starts_with('|'));
    let rows: Rows = lines.map(|l| l.trim_matches('|').split('|').map(|c| c.replace('*', "").trim().to_string()).collect()).collect();
    assert!(!rows.is_empty(), "no table {head}");
    rows
}

/// A figure as it is written, and half of its last digit.
#[derive(Clone, Copy, Debug)]
struct Figure {
    value: f64,
    half: f64,
}

fn figure(cell: &str) -> Option<Figure> {
    let digits: String = cell.trim_start_matches("at least ").chars().filter(|c| *c != ',').take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    let decimals = digits.split_once('.').map_or(0, |d| d.1.len());
    Some(Figure { value: digits.parse().ok()?, half: 0.5 * 10f64.powi(-(decimals as i32)) })
}

/// What does not agree.
#[derive(Default)]
struct Found(Vec<String>);

impl Found {
    fn figure(&mut self, cell: &str) -> Figure {
        figure(cell).unwrap_or_else(|| {
            self.0.push(format!("{cell:?} is no figure"));
            Figure { value: f64::NAN, half: 0.0 }
        })
    }

    /// `cell` is what comes out as `value`, which is itself worked out from rounded figures and so known to `slack`.
    fn is(&mut self, what: &str, cell: &str, value: f64, slack: f64) {
        let f = self.figure(cell);
        // (also fails for what is not a number)
        if !((f.value - value).abs() <= f.half * 1.001 + slack) {
            self.0.push(format!("{what}: {cell} on the page, {value} worked out"));
        }
    }

    fn holds(&mut self, what: &str, yes: bool) {
        if !yes {
            self.0.push(what.to_string());
        }
    }
}

/// A product's or a ratio's possible error from the rounding of its two figures.
fn slack(value: f64, a: Figure, b: Figure) -> f64 {
    value.abs() * (a.half / a.value + b.half / b.value) * 1.01
}

/// The time of one update of a model in parts: computing that was measured, and a network that was estimated.
fn roles(page: &str) -> Found {
    let mut f = Found::default();
    let computing = table(page, "| part | runs per update");
    let (parts, all) = computing.split_at(computing.len() - 1);
    let all = &all[0];
    for (one, per_update) in [(2, 3), (4, 5)] {
        let (mut sum, mut off) = (0.0, 0.0);
        // (one part's time is given together with the next one's)
        for row in parts.iter().filter(|r| !r[one].starts_with("in ")) {
            let (runs, time) = (f.figure(&row[1]).value, f.figure(&row[one]));
            f.is(&format!("{}: runs times one run", row[0]), &row[per_update], runs * time.value, runs * time.half);
            let t = f.figure(&row[per_update]);
            (sum, off) = (sum + t.value, off + t.half);
        }
        f.is("the sum of the times", &all[per_update], sum, off);
    }
    for (row, of) in parts.iter().filter(|r| !r[4].starts_with("in ")).map(|r| (r, (2, 4))).chain([(all, (3, 5))]) {
        let (a, b) = (f.figure(&row[of.0]), f.figure(&row[of.1]));
        f.is(&format!("{}: how many times as long", row[0]), &row[6], a.value / b.value, slack(a.value / b.value, a, b));
    }
    // bytes times 8 over the bandwidth, and 1 ms per message
    let network = table(page, "| message | bytes");
    let (messages, sum) = network.split_at(network.len() - 1);
    let mut bytes = 0.0;
    for row in messages {
        let b = f.figure(&row[1]).value;
        bytes += b;
        for (k, bps) in [1e8, 1e9, 1e10].into_iter().enumerate() {
            f.is(&format!("{}: time at {bps} bit/s", row[0]), &row[2 + k], b * 8.0 / bps + 0.001, 0.0);
        }
    }
    f.is("the sum of the bytes", &sum[0][1], bytes, 0.0);
    for (k, bps) in [1e8, 1e9, 1e10].into_iter().enumerate() {
        f.is("the sum of the messages' times", &sum[0][2 + k], bytes * 8.0 / bps + 0.001 * messages.len() as f64, 0.0);
    }
    // once a second: as many times faster as the part takes seconds
    let needed = table(page, "| part | with Dyne's operators");
    let row = |name: &str| needed.iter().find(|r| r[0].starts_with(name)).unwrap_or_else(|| panic!("{name}"));
    for (name, from, time) in [("image encoders, three", 0, (3, 5)), ("image encoders, one", 0, (2, 4)), ("global model", 2, (3, 5)), ("action", 3, (3, 5))] {
        for (k, column) in [(1, time.0), (2, time.1)] {
            let t = f.figure(&parts[from][column]);
            f.is(&format!("{name}: how many times faster"), &row(name)[k], t.value, t.half);
        }
    }
    for k in [1, 2] {
        f.is("how many times faster the network", &row("network of 100 Mbit/s")[k], bytes * 8.0 / 1e8 + 0.001 * messages.len() as f64, 0.0);
    }
    // what has a place in a device's memory
    for row in table(page, "| part | device | memory") {
        f.holds(&format!("{} fits", row[0]), figure(&row[2]).is_some_and(|m| m.value <= (0.9 * 8.0 * (1u64 << 30) as f64).floor()));
    }
    f
}

/// What a conversion of a model on a mesh sends when it exchanges less often, and its errors.
fn exchange(page: &str) -> Found {
    let mut f = Found::default();
    let every = |cell: &str| match cell { "every" => 1.0, "2nd" => 2.0, "4th" => 4.0, other => panic!("{other}") };
    let rows = table(page, "| neighbours, every … round | global model | bits | encoder");
    let first = rows[0].clone();
    for row in &rows {
        let what = format!("{} / {} / {}", row[0], row[1], row[2]);
        // the encoder and the decoder exchange once; the rest as often as the row says
        let half = f.figure(&row[2]).value / 32.0;
        for (column, share) in [(3, 1.0), (4, 1.0 / every(&row[0])), (5, 1.0), (6, 1.0 / every(&row[1])), (7, 1.0 / every(&row[1]))] {
            let whole = f.figure(&first[column]);
            f.is(&format!("{what}: column {column}"), &row[column], whole.value * share * half, whole.half * share * half);
        }
        let terms: Vec<Figure> = (3..8).map(|k| f.figure(&row[k])).collect();
        let sum: f64 = terms.iter().map(|t| t.value).sum();
        f.is(&format!("{what}: together"), &row[8], sum, terms.iter().map(|t| t.half).sum());
        let (a, b) = (f.figure(&row[8]), f.figure(&first[8]));
        f.is(&format!("{what}: share"), &row[9], 100.0 * a.value / b.value, slack(100.0 * a.value / b.value, a, b));
    }
    // the ratios are those of the errors
    let mut errors = table(&page[page.find("### Error against ERA5").expect("the section")..], "| neighbours, every … round | global model | bits | wind u 10 m");
    let original = errors.remove(0);
    let ratios = table(&page[page.find("The same as a ratio").expect("the section")..], "| neighbours, every … round | global model | bits | wind u 10 m");
    f.holds("a ratio for every row", ratios.len() == rows.len() && errors.len() >= rows.len());
    for (error, ratio) in errors.iter().zip(&ratios) {
        f.holds("the same rows in the same order", error[..3] == ratio[..3]);
        for k in 3..14 {
            let (a, b) = (f.figure(&error[k]), f.figure(&original[k]));
            f.is(&format!("{} / {} / {}, kind {}: ratio", ratio[0], ratio[1], ratio[2], k - 3), &ratio[k], a.value / b.value, slack(a.value / b.value, a, b));
        }
    }
    f
}

/// What the outputs of some models depend on.
fn dependence(page: &str) -> Found {
    let mut f = Found::default();
    let within = table(page, "| model | sample | within 0");
    for row in &within {
        let shares: Vec<f64> = (2..8).map(|k| f.figure(&row[k]).value).collect();
        f.holds(&format!("{} {}: a wider distance has no smaller share, and none is above 100 %: {shares:?}", row[0], row[1]), shares.windows(2).all(|w| w[0] <= w[1]) && shares[5] <= 100.0);
        let rest = f.figure(row[8].trim_start_matches('('));
        f.holds(&format!("{}: {} is a share", row[0], row[8]), rest.value <= 100.0);
    }
    // the finer table of one of them: within 1, 2 and 4 steps are in both
    let fine = table(page, "| within | 1 | 2 | 4");
    let coarse = within.iter().find(|r| r[0] == "GraphCast").expect("its row").clone();
    for (k, column) in [(1, 3), (2, 4), (3, 6)] {
        let x = f.figure(&fine[0][k]);
        f.is("the same share in two tables", &coarse[column], x.value, x.half);
    }
    let shares: Vec<f64> = (1..8).map(|k| f.figure(&fine[0][k]).value).collect();
    f.holds("a wider distance has no smaller share", shares.windows(2).all(|w| w[0] <= w[1]) && shares[6] <= 100.0);
    // as many rows as the model has parts, and counts that grow with the share they stand for
    let far = table(page, "| model | sample | columns | part");
    for row in &far {
        let counts: Vec<f64> = (6..9).map(|k| f.figure(&row[k]).value).collect();
        let most = figure(&row[2]).unwrap_or(f.figure(&row[4])).value;
        f.holds(&format!("{} {} part {}: {counts:?} of {most}", row[0], row[1], row[3]), 1.0 <= counts[0] && counts[0] <= counts[1] && counts[1] <= counts[2] && counts[2] <= most);
        let share = f.figure(&row[5]).value;
        f.holds(&format!("{} {} part {}: {share} %", row[0], row[1], row[3]), share <= 100.0);
    }
    for row in &within {
        let parts: Vec<String> = far.iter().filter(|r| r[..2] == row[..2]).map(|r| r[3].clone()).collect();
        let measured = table(page, "| model | original run by").into_iter().find(|r| r[0].starts_with(&row[0])).expect("the model is described");
        f.is(&format!("{} {}: the number of parts", row[0], row[1]), &measured[5], parts.len() as f64, 0.0);
        f.holds(&format!("{} {}: the parts in order", row[0], row[1]), parts.iter().enumerate().all(|(k, p)| *p == k.to_string()));
    }
    f
}

#[test]
fn what_the_pages_work_out_is_right() {
    for (name, check) in [
        ("2026-12-31-pi0-by-roles.md", roles as fn(&str) -> Found),
        ("2026-12-29-graphcast-exchange-and-accuracy.md", exchange),
        ("2026-12-29-diagnosis-of-public-models.md", dependence),
    ] {
        let text = page(name);
        let found = check(&text).0;
        assert!(found.is_empty(), "{name}:\n{}", found.join("\n"));
        // the check finds something: every figure of the page's tables replaced by sevens
        let sevens: String = text.lines().map(|l| if l.starts_with('|') && !l.contains("…") && !l.contains("within") && !l.contains("bytes | 100") { l.replace(|c: char| c.is_ascii_digit(), "7") + "\n" } else { l.to_string() + "\n" }).collect();
        let wrong = std::panic::catch_unwind(|| check(&sevens).0.len());
        assert!(wrong.is_err() || wrong.is_ok_and(|n| n > 5), "{name}: sevens everywhere are not noticed");
    }
}
