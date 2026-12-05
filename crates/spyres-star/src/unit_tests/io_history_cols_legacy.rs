// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `io/history_cols_legacy.rs`.

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::io::history_cols_legacy::extract_history_row;
use crate::state::model::StarModel;

#[test]
fn test_extract_history_row_propagates_short_array_errors() {
    let mut model = StarModel::new(
        2,
        vec![2, 7],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.dq = vec![0.5, 0.5];
    assert!(extract_history_row(&model).is_ok());

    model.aux.eps_nuc_categories.truncate(1);
    let err = extract_history_row(&model)
        .expect_err("short eps_nuc_categories must fail extract_history_row");
    assert!(matches!(err, StarError::InvalidInput(_)));
}
