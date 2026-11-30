// SPDX-License-Identifier: GPL-3.0-or-later
//! Bicubic interpolator of the Mombarg OP mono opacity (`#286`, package P2).
//!
//! Ports `kap/private/cubic_interpolator.f90:20-185`. Sixteen points
//! $(\log T_p, \log\rho_p, f_p)$ define the $16 \times 16$ system
//! $\sum_{m,n=0}^{3} c_{mn} \log T_p^m \log\rho_p^n = f_p$, solved with LAPACK
//! `dgesv` (`cubic_interpolator.f90:94`), here [`dgetrf`] followed by
//! [`dgetrs`], which is what reference LAPACK's `dgesv` calls and which matches
//! the MESA SDK's `dgesv` bit for bit on these systems (`#286` quirk
//! measurements).
//!
//! # Integer powers
//! `logT**m` with the integer loop variable `m` is compiled by gfortran into a
//! call to libgcc's `__powidf2` (the symbol `cubic_interpolator.o` imports),
//! reproduced by [`flexmesa_math::powi_f90`]. For $m \le 3$ it gives
//! $1$, $x$, $x \cdot x$ and $x \cdot (x \cdot x)$.

use flexmesa_math::powi_f90;
use flexmesa_mtx::lapack::lu::{dgetrf, dgetrs};

use super::OpMonoError;

/// Points of the bicubic fit, `num_points` (`cubic_interpolator.f90:29`).
const NUM_POINTS: usize = 16;
/// Highest power in each variable, `max_order` (`cubic_interpolator.f90:30`).
const MAX_ORDER: i32 = 3;

/// `type interpolator` (`cubic_interpolator.f90:32-46`).
///
/// `matrix` is stored column-major, as Fortran stores
/// `matrix(num_points, num_points)`, so it can go to [`dgetrf`] unchanged.
#[derive(Debug, Clone)]
pub struct Interpolator {
    matrix: [f64; NUM_POINTS * NUM_POINTS],
    vector: [f64; NUM_POINTS],
    solution: [f64; NUM_POINTS],
    solved: bool,
    points_added: usize,
}

impl Default for Interpolator {
    fn default() -> Self {
        Self::new()
    }
}

impl Interpolator {
    /// A new interpolator after `initialize` (`cubic_interpolator.f90:50-54`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            matrix: [0.0; NUM_POINTS * NUM_POINTS],
            vector: [0.0; NUM_POINTS],
            solution: [0.0; NUM_POINTS],
            solved: false,
            points_added: 0,
        }
    }

    /// `add_point` (`cubic_interpolator.f90:56-74`): row
    /// `points_added + 1` gets `logT**m * logRho**n`, column `4m + n + 1`.
    ///
    /// # Errors
    /// [`OpMonoError::Unset`] for a 17th point, where upstream writes past the
    /// end of `matrix` and `vector`.
    pub fn add_point(
        &mut self,
        log_t: f64,
        log_rho: f64,
        val: f64,
    ) -> Result<(), OpMonoError> {
        let row = self.points_added;
        if row >= NUM_POINTS {
            return Err(OpMonoError::Unset(String::from(
                "cubic_interpolator add_point: a 17th point writes past the \
                 end of matrix(16,16) (kap/private/cubic_interpolator.f90:66)",
            )));
        }
        let mut column = 0;
        for m in 0..=MAX_ORDER {
            for n in 0..=MAX_ORDER {
                self.matrix[row + NUM_POINTS * column] =
                    powi_f90(log_t, m) * powi_f90(log_rho, n);
                column += 1;
            }
        }
        self.vector[row] = val;
        self.points_added += 1;
        Ok(())
    }

    /// `solve_matrix` (`cubic_interpolator.f90:76-102`).
    ///
    /// # Errors
    /// [`OpMonoError::Stop`] where upstream stops: fewer than 16 points, or
    /// `dgesv` returning `info /= 0`.
    fn solve_matrix(&mut self) -> Result<(), OpMonoError> {
        if self.points_added != NUM_POINTS {
            return Err(OpMonoError::Stop(String::from(
                "Need 16 points for cubic interpolation \
                 (kap/private/cubic_interpolator.f90:82-85)",
            )));
        }
        let mut matrix_copy = self.matrix;
        let mut vector_copy = self.vector;
        let mut ipiv = [0_usize; NUM_POINTS];
        // `dgesv` (`cubic_interpolator.f90:91`): `dgetrf`, then `dgetrs` only
        // when the factorisation succeeded (reference LAPACK `dgesv.f`).
        let info = dgetrf(
            NUM_POINTS,
            NUM_POINTS,
            &mut matrix_copy,
            NUM_POINTS,
            &mut ipiv,
        )
        .map_err(|e| OpMonoError::Stop(format!("dgesv (dgetrf): {e:?}")))?;
        if info != 0 {
            return Err(OpMonoError::Stop(format!(
                "Matrix solve failed in interpolator, info = {info} \
                 (kap/private/cubic_interpolator.f90:92-97)"
            )));
        }
        dgetrs(
            b'N',
            NUM_POINTS,
            1,
            &matrix_copy,
            NUM_POINTS,
            &ipiv,
            &mut vector_copy,
            NUM_POINTS,
        )
        .map_err(|e| OpMonoError::Stop(format!("dgesv (dgetrs): {e:?}")))?;
        self.solved = true;
        self.solution = vector_copy;
        Ok(())
    }

    /// `evaluate` (`cubic_interpolator.f90:104-126`):
    /// `sum = sum + solution(column)*logT**m*logRho**n`, left to right.
    ///
    /// # Errors
    /// [`OpMonoError::Stop`] where `solve_matrix` stops: fewer than 16
    /// points, or `dgesv` returning `info /= 0`.
    pub fn evaluate(
        &mut self,
        log_t: f64,
        log_rho: f64,
    ) -> Result<f64, OpMonoError> {
        if !self.solved {
            self.solve_matrix()?;
        }
        let mut sum = 0.0_f64;
        let mut column = 0;
        for m in 0..=MAX_ORDER {
            for n in 0..=MAX_ORDER {
                sum += self.solution[column]
                    * powi_f90(log_t, m)
                    * powi_f90(log_rho, n);
                column += 1;
            }
        }
        Ok(sum)
    }

    /// `evaluate_deriv` (`cubic_interpolator.f90:128-183`) with exactly one of
    /// `deriv_log_t` and `deriv_log_rho` set.
    ///
    /// # Errors
    /// [`OpMonoError::Stop`] where `solve_matrix` stops, and when both or
    /// neither derivative is chosen (`cubic_interpolator.f90:141-149`).
    pub fn evaluate_deriv(
        &mut self,
        log_t: f64,
        log_rho: f64,
        deriv_log_t: bool,
        deriv_log_rho: bool,
    ) -> Result<f64, OpMonoError> {
        if !self.solved {
            self.solve_matrix()?;
        }
        if deriv_log_t && deriv_log_rho {
            return Err(OpMonoError::Stop(String::from(
                "May choose only one derivative \
                 (kap/private/cubic_interpolator.f90:141-144)",
            )));
        }
        if !deriv_log_t && !deriv_log_rho {
            return Err(OpMonoError::Stop(String::from(
                "Must choose one derivative \
                 (kap/private/cubic_interpolator.f90:146-149)",
            )));
        }
        let mut result = 0.0_f64;
        let mut column = 0;
        for m in 0..=MAX_ORDER {
            for n in 0..=MAX_ORDER {
                let mut product = 1.0_f64;
                if deriv_log_t {
                    if m == 0 {
                        product = 0.0;
                    } else {
                        product = product
                            * f64::from(m)
                            * powi_f90(log_t, m - 1)
                            * powi_f90(log_rho, n);
                    }
                }
                if deriv_log_rho {
                    if n == 0 {
                        product = 0.0;
                    } else {
                        product = product
                            * f64::from(n)
                            * powi_f90(log_t, m)
                            * powi_f90(log_rho, n - 1);
                    }
                }
                product *= self.solution[column];
                result += product;
                column += 1;
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bicubic polynomial is reproduced by the 16-point fit.
    #[test]
    fn bicubic_polynomial_is_reproduced() {
        let f = |t: f64, r: f64| 1.0 + 0.5 * t - 0.25 * r + 0.125 * t * t * r;
        let mut it = Interpolator::new();
        for jj in 0..4 {
            for ii in 0..4 {
                let t = 4.0 + 0.05 * f64::from(ii);
                let r = -6.0 + 0.5 * f64::from(jj);
                it.add_point(t, r, f(t, r)).unwrap();
            }
        }
        let (t, r) = (4.07, -5.3);
        let v = it.evaluate(t, r).unwrap();
        assert!((v - f(t, r)).abs() < 1e-8, "{v} vs {}", f(t, r));
        let dt = it.evaluate_deriv(t, r, true, false).unwrap();
        assert!((dt - (0.5 + 0.25 * t * r)).abs() < 1e-6, "{dt}");
        let dr = it.evaluate_deriv(t, r, false, true).unwrap();
        assert!((dr - (-0.25 + 0.125 * t * t)).abs() < 1e-6, "{dr}");
    }

    #[test]
    fn fewer_than_sixteen_points_stop() {
        let mut it = Interpolator::new();
        it.add_point(1.0, 1.0, 1.0).unwrap();
        assert!(matches!(it.evaluate(1.0, 1.0), Err(OpMonoError::Stop(_))));
    }

    #[test]
    fn both_or_neither_derivative_stop() {
        let mut it = Interpolator::new();
        for p in 0..16_u32 {
            let t = f64::from(p % 4);
            let r = f64::from(p / 4);
            it.add_point(t, r, t + r).unwrap();
        }
        assert!(it.evaluate_deriv(0.5, 0.5, true, true).is_err());
        assert!(it.evaluate_deriv(0.5, 0.5, false, false).is_err());
    }
}
