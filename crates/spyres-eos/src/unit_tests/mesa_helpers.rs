//! Unit tests covering upstream-ported public helpers (`winding_number` and
//! `eosdt_relative_data_path`) retained for Phase B verification.

use crate::blend::winding_number;
use crate::tables_4d::spline::EosDtTableKind;
use crate::tables_4d::table_set::{eosdt_relative_data_path, DtXzInfo};

#[test]
fn test_winding_number_matches_mesa_eos_blend() {
    let ccw_square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    assert_eq!(winding_number(&ccw_square), 4);

    let cw_square = [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]];
    assert_eq!(winding_number(&cw_square), -4);

    let outside = [[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0]];
    assert_eq!(winding_number(&outside), 0);
}

#[test]
fn test_eosdt_relative_data_path_matches_mesa_filenames() {
    let opal_xz = DtXzInfo::opal_scvh();
    assert_eq!(
        eosdt_relative_data_path(EosDtTableKind::OpalScvh, &opal_xz, 4, 2),
        "eosDT_data/mesa-eosDT_02z60x.data"
    );

    let free_xz = DtXzInfo::free_eos();
    assert_eq!(
        eosdt_relative_data_path(EosDtTableKind::FreeEos, &free_xz, 1, 2),
        "eosFreeEOS_data/mesa-FreeEOS_02z00x.data"
    );
    assert_eq!(
        eosdt_relative_data_path(EosDtTableKind::FreeEos, &free_xz, 1, 13),
        "eosFreeEOS_data/mesa-FreeEOS_80z00x_CO.data"
    );
}
