use std::io;

#[derive(Clone, Debug, PartialEq)]
/// Site coordinates and extents used by Twist measurements.
pub struct LatticeDefinition {
    /// Extents in x, y, z, and the orbital coordinate.
    pub dimensions: [i32; 4],
    /// Coordinates in indexed site order.
    pub coordinates: Vec<[i32; 4]>,
}

#[derive(Clone, Debug, PartialEq)]
/// One site-spin row of a Twist operator.
pub struct TwistTerm {
    /// Site index into the lattice coordinate table.
    pub site: usize,
    /// Spin block in the occupation array (0 or 1).
    pub spin: usize,
    /// Phase weights for x, y, and z, measured in turns.
    pub phase: [f64; 3],
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub(crate) fn parse_lattice(text: &str, sites: usize) -> io::Result<LatticeDefinition> {
    let mut lines = text.lines();
    let header = lines
        .nth(1)
        .ok_or_else(|| invalid("missing Lattice header"))?;
    let mut fields = header.split_ascii_whitespace().skip(1);
    let mut dimensions = [0; 4];
    for dimension in &mut dimensions {
        *dimension = fields
            .next()
            .and_then(|word| word.parse().ok())
            .filter(|&number| number > 0)
            .ok_or_else(|| invalid("Lattice dimensions must be positive integers"))?;
    }
    let mut coordinates = vec![None; sites];
    for line in lines.skip(3) {
        let mut fields = line.split_ascii_whitespace();
        let site = fields
            .next()
            .and_then(|word| word.parse::<usize>().ok())
            .filter(|&index| index < sites)
            .ok_or_else(|| invalid("Lattice site index out of range"))?;
        let mut coordinate = [0; 4];
        for (value, limit) in coordinate.iter_mut().zip(dimensions) {
            *value = fields
                .next()
                .and_then(|word| word.parse().ok())
                .filter(|value| (0..limit).contains(value))
                .ok_or_else(|| invalid("Lattice coordinate out of range"))?;
        }
        if coordinates[site].replace(coordinate).is_some() {
            return Err(invalid(format!("duplicate Lattice site {site}")));
        }
    }
    let coordinates = coordinates
        .into_iter()
        .enumerate()
        .map(|(site, coordinate)| {
            coordinate.ok_or_else(|| invalid(format!("missing Lattice site {site}")))
        })
        .collect::<io::Result<_>>()?;
    Ok(LatticeDefinition {
        dimensions,
        coordinates,
    })
}

pub(crate) fn parse_twist(text: &str, sites: usize) -> io::Result<Vec<Vec<TwistTerm>>> {
    let mut lines = text.lines();
    let count = lines
        .nth(1)
        .and_then(|header| header.split_ascii_whitespace().nth(1))
        .and_then(|word| word.parse::<i32>().ok())
        .filter(|&count| count >= 0)
        .ok_or_else(|| invalid("NTwist must be non-negative"))? as usize;
    if count == 0 || sites == 0 {
        return Ok(Vec::new());
    }
    let slots = sites
        .checked_mul(2)
        .ok_or_else(|| invalid("Twist site count overflow"))?;
    let rows = slots
        .checked_mul(count)
        .ok_or_else(|| invalid("Twist count overflow"))?;
    let lines = lines.skip(3);
    if lines.clone().count() != rows {
        return Err(invalid(format!("Twist requires {rows} rows")));
    }
    let mut operators = vec![Vec::new(); count];
    let mut seen = vec![false; rows];
    for line in lines {
        let mut fields = line.split_ascii_whitespace();
        let mut index = |limit| {
            fields
                .next()
                .and_then(|word| word.parse::<usize>().ok())
                .filter(|&index| index < limit)
                .ok_or_else(|| invalid("Twist operator, site or spin index out of range"))
        };
        let operator = index(count)?;
        let site = index(sites)?;
        let spin = index(2)?;
        let mut phase = [0.0; 3];
        for value in &mut phase {
            *value = fields
                .next()
                .and_then(|word| word.parse().ok())
                .ok_or_else(|| invalid("invalid Twist phase"))?;
        }
        let occupation = site + spin * sites;
        if std::mem::replace(&mut seen[operator * slots + occupation], true) {
            return Err(invalid(format!(
                "duplicate Twist operator {operator}, site {site}, spin {spin}"
            )));
        }
        operators[operator].push(TwistTerm { site, spin, phase });
    }
    Ok(operators)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lattice_places_rows_by_site_and_checks_unique_complete_bounds() {
        let header = "===\nNLattice 3 1 1 1\n===\n===\n===\n";
        let rows = "1 2 0 0 0\n0 0 0 0 0\n";
        let result = parse_lattice(&format!("{header}{rows}"), 2).unwrap();
        assert_eq!(result.dimensions, [3, 1, 1, 1]);
        assert_eq!(result.coordinates, [[0, 0, 0, 0], [2, 0, 0, 0]]);
        for invalid in [
            "0 0 0 0 0\n0 0 0 0 0\n",
            "0 0 0 0 0\n",
            "0 0 0 0 0\n1 3 0 0 0\n",
            "0 0 0 0 0\n1 0 0 0 1\n",
        ] {
            assert!(parse_lattice(&format!("{header}{invalid}"), 2).is_err());
        }
    }

    #[test]
    fn twist_preserves_each_operators_file_order_and_checks_slots() {
        let header = "===\nNTwist 2\n===\n===\n===\n";
        let rows = "1 0 1 0 0.5 0\n0 0 0 0.25 0 0\n1 0 0 0 -0.5 0\n0 0 1 0.75 0 0\n";
        let result = parse_twist(&format!("{header}{rows}"), 1).unwrap();
        assert_eq!(result[0][0].phase, [0.25, 0.0, 0.0]);
        assert_eq!(result[0][1].spin, 1);
        assert_eq!(result[1][0].spin, 1);
        assert_eq!(result[1][1].spin, 0);
        for invalid in [
            rows.replacen("0 0 1 0.75", "0 0 0 0.75", 1),
            rows.replacen("0 0 1 0.75", "0 0 2 0.75", 1),
            rows.replacen("0 0 1 0.75", "0 1 1 0.75", 1),
            rows.replacen("0 0 1 0.75 0 0\n", "", 1),
        ] {
            assert!(parse_twist(&format!("{header}{invalid}"), 1).is_err());
        }
        assert!(parse_twist(&header.replace("NTwist 2", "NTwist -1"), 1).is_err());
        assert!(parse_twist(&header.replace("NTwist 2", "NTwist 0"), 1)
            .unwrap()
            .is_empty());
    }
}
