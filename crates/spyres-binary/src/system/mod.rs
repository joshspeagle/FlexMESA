// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled `BinarySystem` state container, initialization, RLOF, and
//! angular-momentum drivers.

pub mod init;
pub mod jdot;
pub mod rlof;
#[allow(clippy::module_inception)]
pub mod system;
