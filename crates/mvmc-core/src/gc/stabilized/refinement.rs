//! Pure Rust counterpart of krylov_refinement.cpp. Keep binary64 inputs
//! exact, collect equal real exponents before evaluating, then enclose
//! exponentials at increasing precision without consuming another draw.
use super::{counts, Amplitude, Grand, C};
use num_complex::Complex;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::BTreeMap;

type Z = Complex<Q>;
type Expression = BTreeMap<Q, Z>;
const LIMIT: &str = "GC refinement resource limit exceeded";

fn rational(x: f64) -> Result<Q, String> {
    Q::from_float(x).ok_or_else(|| "nonfinite GC refinement input".into())
}

fn exact(x: C) -> Result<Z, String> {
    Ok(Z::new(rational(x.re)?, rational(x.im)?))
}

fn check(z: &Z) -> Result<(), String> {
    if [&z.re, &z.im]
        .iter()
        .any(|q| q.numer().bits() > 65536 || q.denom().bits() > 65536)
    {
        return Err(LIMIT.into());
    }
    Ok(())
}

fn pfaffian(mut a: Vec<Vec<Z>>) -> Result<Z, String> {
    let n = a.len();
    let mut pf = Z::one();
    for j in (0..n).step_by(2) {
        let Some(pivot) = (j + 1..n).find(|&k| !a[j][k].is_zero()) else {
            return Ok(Z::zero());
        };
        if pivot != j + 1 {
            a.swap(j + 1, pivot);
            for row in &mut a {
                row.swap(j + 1, pivot);
            }
            pf = -pf;
        }
        let d = a[j][j + 1].clone();
        pf *= &d;
        check(&pf)?;
        for k in j + 2..n {
            for l in k + 1..n {
                let delta = (&a[j][k] * &a[j + 1][l] - &a[j][l] * &a[j + 1][k]) / &d;
                a[k][l] -= delta;
                check(&a[k][l])?;
                a[l][k] = -&a[k][l];
            }
        }
    }
    Ok(pf)
}

fn accumulate(a: &mut Expression, b: &Expression, c: &Z) -> Result<(), String> {
    if c.is_zero() {
        return Ok(());
    }
    for (exponent, value) in b {
        let entry = a.entry(exponent.clone()).or_default();
        *entry += c * value;
        check(entry)?;
        if entry.is_zero() {
            a.remove(exponent);
        }
        if a.len() > 8192 {
            return Err(LIMIT.into());
        }
    }
    Ok(())
}

struct Engine<'a> {
    model: &'a Grand<'a>,
    cache: BTreeMap<(usize, Vec<usize>), Expression>,
    terms: usize,
    calls: usize,
}

impl Engine<'_> {
    fn base(&self, x: &[usize], cnt: &[i64]) -> Result<Expression, String> {
        if x.len() > 128 {
            return Err(LIMIT.into());
        }
        let mut result = Expression::new();
        if self.model.wave.forbidden(x) {
            return Ok(result);
        }
        let data = self.model.data;
        let mut exponent = Q::zero();
        for (p, &k) in data.projection_parameters().iter().zip(cnt) {
            exponent += rational(p.re)? * Q::from_integer(k.into());
        }
        let mut sum = Z::zero();
        for (qp, &w) in data
            .qp_weights
            .as_ref()
            .unwrap()
            .qp_full_weight
            .iter()
            .enumerate()
        {
            let mut a = vec![vec![Z::zero(); x.len()]; x.len()];
            // Column-major -Slater, transposed, equals Slater.
            let flat = self.model.wave.occupied(qp, x);
            for (i, row) in a.iter_mut().enumerate() {
                for (j, item) in row.iter_mut().enumerate() {
                    *item = exact(flat[i * x.len() + j])?;
                }
            }
            sum += exact(w)? * pfaffian(a)?;
            check(&sum)?;
        }
        if !sum.is_zero() {
            result.insert(exponent, sum);
        }
        Ok(result)
    }

    fn evaluate(&mut self, x: &[usize], k: usize) -> Result<Expression, String> {
        self.calls += 1;
        if self.calls > 2_000_000 {
            return Err(LIMIT.into());
        }
        let key = (k, x.to_vec());
        if let Some(v) = self.cache.get(&key) {
            return Ok(v.clone());
        }
        let data = self.model.data;
        let (num, cnt) = counts(data, x);
        let value = if k == 0 {
            self.base(x, &cnt)?
        } else {
            let mut out = Expression::new();
            // Keep each coefficient exact until cancellation. Grouping
            // Coulomb terms in binary64 here would change exact nodes.
            let n = self.model.chain.sites;
            let number = |i: usize| num[i] + num[i + n];
            let mut diag = Q::zero();
            for t in &data.coulomb_intra_terms {
                let i = t.site as usize;
                if number(i) == 2 {
                    diag += rational(t.value)?;
                }
            }
            for t in &data.coulomb_inter_terms {
                let k = number(t.site1 as usize) * number(t.site2 as usize);
                diag += rational(t.value)? * Q::from_integer(k.into());
            }
            for t in &data.hund_terms {
                let (i, j) = (t.site1 as usize, t.site2 as usize);
                let k = num[i] * num[j] + num[i + n] * num[j + n];
                diag -= rational(t.value)? * Q::from_integer(k.into());
            }
            if !diag.is_zero() {
                accumulate(&mut out, &self.evaluate(x, k - 1)?, &Z::from(diag))?;
            }
            let mut hops = Vec::new();
            self.model.transfers(x, &num, |y, h| hops.push((y, h)));
            for (y, h) in hops {
                if h != C::ZERO {
                    accumulate(&mut out, &self.evaluate(&y, k - 1)?, &exact(h)?)?;
                }
            }
            out
        };
        self.terms += value.len();
        if self.cache.len() >= 8192 || self.terms > 8192 {
            return Err(LIMIT.into());
        }
        self.cache.insert(key, value.clone());
        Ok(value)
    }

    fn combine(
        &mut self,
        x: &[usize],
        coeff: &[Amplitude],
        offset: usize,
    ) -> Result<Expression, String> {
        let mut out = Expression::new();
        for (k, &c) in coeff.iter().enumerate() {
            let (mantissa, scale) = c.parts();
            let mut expression = self.evaluate(x, k + offset)?;
            if scale != 0. {
                let shift = rational(scale)?;
                expression = expression
                    .into_iter()
                    .map(|(e, v)| (e + &shift, v))
                    .collect();
            }
            accumulate(&mut out, &expression, &exact(mantissa)?)?;
        }
        Ok(out)
    }
}

fn pow2(bits: usize) -> Q {
    Q::from_integer(Q::one().numer() << bits)
}

/// Enclose exp(-x) for x >= 0. Reduce x by halves, then use the alternating
/// series on [0,1]. Round outwards on a dyadic grid after every squaring.
fn decay(mut x: Q, bits: usize) -> (Q, Q) {
    if x.is_zero() {
        return (Q::one(), Q::one());
    }
    let unit = pow2(bits + 16);
    // exp(-x) < 2^(-x).
    if x > Q::from_integer((bits + 16).into()) {
        return (Q::zero(), unit.recip());
    }
    let mut squares = 0;
    while x > Q::one() {
        x /= Q::from_integer(2.into());
        squares += 1;
    }
    // Outward rounding after each term avoids growth of high powers
    // of binary64 denominators in a rational Taylor expansion.
    let mut lo = unit.clone();
    let mut hi = unit.clone();
    let mut tlo = unit.clone();
    let mut thi = unit.clone();
    for j in 1..=bits + 32 {
        let ratio = &x / Q::from_integer(j.into());
        tlo = (&tlo * &ratio).floor();
        thi = (&thi * &ratio).ceil();
        if j % 2 == 1 {
            lo -= &thi;
            if thi <= Q::one() {
                break;
            }
            hi -= &tlo;
        } else {
            hi += &thi;
            if thi <= Q::one() {
                break;
            }
            lo += &tlo;
        }
    }
    for _ in 0..squares {
        lo = (&lo * &lo / &unit).floor();
        hi = (&hi * &hi / &unit).ceil();
    }
    (lo / &unit, hi / &unit)
}

/// Complex disk containing an expression scaled by exp(-shift).
struct Disk {
    center: Z,
    radius: Q,
}
impl Disk {
    fn new(e: &Expression, shift: &Q, bits: usize) -> Self {
        let mut center = Z::zero();
        let mut radius = Q::zero();
        for (g, c) in e {
            let (lo, hi) = decay(shift - g, bits);
            radius += (hi - &lo) * (c.re.abs() + c.im.abs());
            center += c * lo;
        }
        Self { center, radius }
    }

    fn norm_bounds(&self) -> (Q, Q) {
        let norm = self.center.norm_sqr();
        let error = &self.radius
            * (Q::from_integer(2.into()) * (self.center.re.abs() + self.center.im.abs())
                + &self.radius);
        ((&norm - &error).max(Q::zero()), norm + error)
    }

    fn narrow(&self) -> bool {
        let (low, _) = self.norm_bounds();
        low > Q::zero() && &self.radius * &self.radius * pow2(168) < low
    }
}

fn export(z: &Z) -> Result<C, String> {
    let out = C::new(z.re.to_f64().ok_or(LIMIT)?, z.im.to_f64().ok_or(LIMIT)?);
    if !out.is_finite() || (out == C::ZERO && !z.is_zero()) {
        return Err(LIMIT.into());
    }
    Ok(out)
}

pub(super) fn decide(
    model: &Grand<'_>,
    current: &[usize],
    proposal: &[usize],
    coeff: &[Amplitude],
    u: f64,
) -> Result<(bool, super::Amplitude, C), String> {
    let mut e = Engine {
        model,
        cache: BTreeMap::new(),
        terms: 0,
        calls: 0,
    };
    let reject = (false, super::Amplitude::ZERO, C::ZERO);
    let y = e.combine(proposal, coeff, 0)?;
    if y.is_empty() {
        return Ok(reject);
    }
    let x = e.combine(current, coeff, 0)?;
    let shift = x
        .keys()
        .next_back()
        .ok_or("GC refinement found a zero current amplitude")?
        .max(y.keys().next_back().unwrap());
    let uniform = rational(u)?;
    for bits in [128, 256, 512, 1024, 2048, 4096] {
        let (xl, xh) = Disk::new(&x, shift, bits).norm_bounds();
        let (yl, yh) = Disk::new(&y, shift, bits).norm_bounds();
        if xl.is_zero() {
            continue;
        }
        if yh <= &uniform * xl {
            return Ok(reject);
        }
        if yl <= &uniform * xh {
            continue;
        }
        let h = e.combine(proposal, coeff, 1)?;
        let sy = h.keys().chain(y.keys()).max().unwrap();
        let b = Disk::new(&y, sy, bits);
        let numerator = Disk::new(&h, sy, bits);
        if !b.narrow() || (!h.is_empty() && !numerator.narrow()) {
            continue;
        }
        let amp = super::Amplitude::new(export(&b.center)?, sy.to_f64().ok_or(LIMIT)?);
        let energy = export(&(numerator.center / b.center))?;
        if !amp.is_finite() || amp.is_zero() {
            return Err(LIMIT.into());
        }
        return Ok((true, amp, energy));
    }
    Err(LIMIT.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refinement_stops_at_the_rational_bit_limit() {
        let mut z = Z::one();
        z.re = Q::from_integer(z.re.to_integer() << 65535usize);
        check(&z).unwrap();
        z.re *= Q::from_integer(2.into());
        assert_eq!(check(&z).unwrap_err(), LIMIT);
    }

    #[test]
    fn exponential_enclosures_straddle_exact_alternating_series_bounds() {
        let x = Q::from_integer(1.into());
        let (lo, hi) = decay(x, 128);
        let mut term = Q::one();
        let mut sum = Q::one();
        for n in 1..=80 {
            term = -term / Q::from_integer(n.into());
            sum += &term;
        }
        let lower = &sum - &term / Q::from_integer(81.into());
        assert!(lo <= lower && hi >= sum && hi - lo < pow2(128).recip());
    }

    #[test]
    fn exact_nonadjacent_pivot_preserves_pfaffian_sign() {
        let mut a = vec![vec![Z::zero(); 4]; 4];
        for (i, j, v) in [(0, 2, 2.), (1, 3, 3.)] {
            a[i][j] = exact(C::from(v)).unwrap();
            a[j][i] = -&a[i][j];
        }
        assert_eq!(pfaffian(a).unwrap(), exact(C::from(-6.)).unwrap());
    }
}
