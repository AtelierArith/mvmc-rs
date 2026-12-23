//! A #1467 pivot and a #1515 tiny row in the same plane.
use num_complex::Complex64 as C;

pub struct Plane {
    pub n: usize,
    pub matrix: Vec<C>,
    pf: C,
    entries: Vec<(usize, usize, C)>,
}

impl Plane {
    pub fn check(&self, pf: C, inverse: impl Fn(usize, usize) -> C) {
        let tol = 16. * f64::EPSILON;
        assert!((pf - self.pf).norm() <= tol * self.pf.norm());
        for &(i, j, want) in &self.entries {
            for got in [inverse(i, j), -inverse(j, i)] {
                assert!(
                    (got - want).norm() <= tol * want.norm(),
                    "n={}, B[{i},{j}] = {got:?}, expected {want:?}",
                    self.n
                );
            }
        }
    }
}

// The second argument of visit is the unpaired separator row for
// the standalone solver on unpadded inputs. The sampler can still
// solve the matrix when all paired pivots are nonzero.
pub fn cases(min_n: usize, phase: C, mut visit: impl FnMut(Plane, Option<usize>)) {
    let h = 2_f64.powi(-275);
    let t = 2_f64.powi(-575);
    for exponent in [799, 800, 801] {
        let f = 2_f64.powi(exponent);
        // Attach the tiny row on the left, or a four-row chain
        // on the right with a missing, unit, or tiny bridge.
        for bridge in [None, Some(0.), Some(1.), Some(t)] {
            let start = if bridge.is_none() { 2 } else { 0 };
            let side = 10 - start;
            let mid = if start == 2 { C::ONE } else { phase };
            let mut edges = vec![
                (start, start + 1, C::ONE),
                (start + 2, start + 3, phase * h),
                (start + 3, start + 4, mid * (6. * h)),
                (start + 4, start + 5, f.into()),
                (start, start + 5, C::from(-0.5)),
            ];
            // The two extra chords cancel in Pf. Each selected
            // cofactor divided by Pf leaves (6h/2)/(h f) = 3/f.
            let want = if start == 2 { phase.conj() } else { C::ONE } * (3. / f);
            let mut targets = vec![(start + 1, start + 2, want)];
            let (pf, separator) = if let Some(x) = bridge {
                if x != 0. {
                    edges.extend([(1, 2, C::ONE), (2, 5, C::from(0.5)), (5, 6, x.into())]);
                }
                edges.extend([
                    (6, 7, t.into()),
                    (7, 8, t.into()),
                    (8, 9, 2_f64.powi(500).into()),
                ]);
                (phase * 2_f64.powi(exponent - 350), x == 0.)
            } else {
                edges.extend([(0, 1, t.into()), (0, 7, (t / 2.).into())]);
                targets.push((4, 1, want));
                (phase * 2_f64.powi(exponent - 850), true)
            };
            let planes = pair(min_n, side, &edges, pf, &targets);
            for (plane, row) in planes.into_iter().zip([side - 4, side - 2]) {
                visit(plane, separator.then_some(row));
            }
        }
    }

    // The two small edges can share one endpoint or flank f.
    // In both cases an unnecessary +320 shift on rows 1 and 4
    // loses B14 when u < 2^-434. Pf/phase is f or f + u t².
    let f = 2_f64.powi(800);
    for e in [-434, -435, -640, -950] {
        let u = 2_f64.powi(e);
        for i in [2, 3] {
            let edges = [
                (0, 1, phase),
                (1, 2, phase * h),
                (2, 3, f.into()),
                (i, 4, h.into()),
                (4, 5, C::ONE),
                (0, 5, u.into()),
            ];
            let target = [(1, 4, -phase.conj() * u)];
            for plane in pair(min_n, 6, &edges, phase * f, &target) {
                visit(plane, (i == 2).then_some(2));
            }
        }
    }

    // The tridiagonal input needs no rank-two update. In C mVMC 1.5.0
    // the otherwise unused f/t overflows at e=512 and 0*(f/t) pollutes
    // the upper triangle (tmisawa/Julia-mVMC#158). The unique matching
    // fixes Pf=t²f before the phase on row 2. Back substitution gives
    // the six nonzero upper entries, all normal even across the limit.
    let t = 2_f64.powi(-512);
    for e in [511, 512, 513] {
        let f = 2_f64.powi(e);
        let edges = [
            (0, 1, t.into()),
            (1, 2, phase * t),
            (2, 3, phase * f),
            (3, 4, t.into()),
            (4, 5, t.into()),
        ];
        let entries: Vec<_> = (0..6)
            .flat_map(|i| (i + 1..6).map(move |j| (i, j)))
            .map(|(i, j)| {
                let value = match (i, j) {
                    (0, 1) | (4, 5) => C::from(-1. / t),
                    (0, 3) | (0, 5) => C::from(-1. / f),
                    (2, 3) | (2, 5) => -phase.conj() / f,
                    _ => C::ZERO,
                };
                (i, j, value)
            })
            .collect();
        for plane in pair(min_n, 6, &edges, phase * (t * f * t), &entries) {
            visit(plane, None);
        }
    }
}

// The last row forces the pair (6,7). With the two chords cancelling,
// Pf = phase h f z and B12 = 3/f independently of x and t.
// Back substitution gives B07 = B27 = -6t/(f z), B17 = x/(2 f z).
pub fn tails(min_n: usize, phase: C, mut visit: impl FnMut([Plane; 2])) {
    let u = f64::from_bits(1);
    for (ef, eh, et, ez, b07) in [
        (799, -275, -275, 0, -6. * u),
        (800, -275, -275, 0, -3. * u),
        (801, -275, -275, 0, -2. * u), // -1.5 quanta rounds to -2.
        (800, -275, -575, -500, -6. * 2_f64.powi(-875)),
        (800, -240, -800, -960, -6. * 2_f64.powi(-640)),
        (640, -450, -625, 525, 0.),
        // x = t loses the multiplier x/f in the reverse order.
        // x = 1 rounds the update -6 h t to zero before INFO=2.
        (800, -400, -1000, -960, -6. * 2_f64.powi(-840)),
    ] {
        let [f, h, t, z] = [ef, eh, et, ez].map(|e| 2_f64.powi(e));
        for x in [0., 1., t] {
            let edges = [
                (0, 1, C::ONE),
                (1, 2, C::ONE),
                (2, 3, phase * h),
                (3, 4, phase * (6. * h)),
                (4, 5, f.into()),
                (5, 6, t.into()),
                (6, 7, z.into()),
                (0, 5, C::from(-0.5)),
                (2, 5, C::from(0.5)),
                (4, 6, x.into()),
            ];
            let targets = [
                (0, 4, C::ZERO),
                (1, 2, C::from(3. / f)),
                (0, 7, b07.into()),
                (2, 7, b07.into()),
                (1, 7, C::from((0.5 / f) * (x / z))),
            ];
            visit(pair(min_n, 8, &edges, phase * (h * f * z), &targets));
        }
    }
}

fn pair(
    min_n: usize,
    side: usize,
    edges: &[(usize, usize, C)],
    pf: C,
    targets: &[(usize, usize, C)],
) -> [Plane; 2] {
    let n = min_n.max(side);
    [false, true].map(|reversed| {
        let place = |(i, j, x): (usize, usize, C)| {
            if reversed {
                (n - 1 - j, n - 1 - i, x)
            } else {
                (i, j, x)
            }
        };
        let mut matrix = vec![C::ZERO; n * n];
        let pad = (side..n).step_by(2).map(|i| (i, i + 1, C::ONE));
        for (i, j, x) in edges.iter().copied().chain(pad).map(place) {
            matrix[i + n * j] = x;
            matrix[j + n * i] = -x;
        }
        let entries = targets.iter().copied().map(place).collect();
        Plane {
            n,
            matrix,
            pf,
            entries,
        }
    })
}
