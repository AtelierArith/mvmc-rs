//! Shared host packing for resident_dh_index in device/src/resident/occupation.rs.
use mvmc_core::ExpertModeData;

pub(crate) fn tables(data: &ExpertModeData, ns: usize) -> Result<Vec<i32>, String> {
    let layout = data.projection_layout();
    let (n2, n4) = (layout.n_dh2, layout.n_dh4);
    let mut dh = Vec::with_capacity((2 * n2 + 4 * n4) * ns);
    let site = |r: i64| {
        i32::try_from(r)
            .ok()
            .filter(|&r| r >= 0 && (r as usize) < ns)
            .ok_or_else(|| "DH neighbor site out of bounds".to_string())
    };
    let rows2 = data
        .doublon_holon_2site_indices
        .get(..n2)
        .ok_or("DH2 tables missing")?;
    let rows4 = data
        .doublon_holon_4site_indices
        .get(..n4)
        .ok_or("DH4 tables missing")?;
    for table in rows2 {
        if table.neighbors.len() != ns {
            return Err("DH2 table must list every center site".into());
        }
        for &r in table.neighbors.iter().flatten() {
            dh.push(site(r)?);
        }
    }
    for table in rows4 {
        if table.neighbors.len() != ns {
            return Err("DH4 table must list every center site".into());
        }
        for &r in table.neighbors.iter().flatten() {
            dh.push(site(r)?);
        }
    }
    Ok(dh)
}
