// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests for `accurate_sum.rs`.

use crate::accurate_sum::*;
use spyres_math::Quad;

fn q(x: f64) -> Quad {
    Quad::from(x)
}

#[test]
fn test_neumaier_compensator_holds_terms_the_sum_drops() {
    // 1e40 needs 133 bits, so adding 1 to it in binary128 (113 bits)
    // changes nothing. The compensator keeps what the sum dropped.
    let mut acc = AccurateReal::ZERO;
    for t in [q(1.0e40), q(1.0), q(1.0)] {
        acc = acc + t;
    }
    assert_eq!(acc.sum, q(1.0e40));
    assert_eq!(acc.compensator, q(2.0));
    // The free function used by `mass_utils.f90` does the same.
    let (mut sum, mut comp) = (Quad::ZERO, Quad::ZERO);
    for t in [q(1.0e40), q(1.0), q(1.0)] {
        neumaier_sum_qp(&mut sum, &mut comp, t);
    }
    assert_eq!((sum, comp), (q(1.0e40), q(2.0)));
}

#[test]
fn test_neumaier_reproduces_upstream_evaluation_order() {
    // Upstream writes `compensator + (sum - provisional) + summand`,
    // which Fortran evaluates left to right. When the large terms cancel,
    // the compensator is first added to the large `sum - provisional` and
    // is lost, where Neumaier's own order `(sum - provisional) + summand`
    // would keep it. This port follows upstream, so 1e40 + 1 + 1 - 1e40
    // gives 0 here and not 2.
    let mut acc = AccurateReal::ZERO;
    for t in [q(1.0e40), q(1.0), q(1.0), q(-1.0e40)] {
        acc = acc + t;
    }
    assert_eq!(acc.value(), Quad::ZERO);
}

#[test]
fn test_neumaier_branch_on_magnitude_matches_upstream_formula() {
    // |sum| >= |summand|: compensator += (sum - provisional) + summand.
    let (mut s, mut c) = (q(1.0e40), q(0.5));
    neumaier_sum_qp(&mut s, &mut c, q(3.0));
    let prov = q(1.0e40) + q(3.0);
    assert_eq!(s.to_bits(), prov.to_bits());
    assert_eq!(
        c.to_bits(),
        (q(0.5) + (q(1.0e40) - prov) + q(3.0)).to_bits()
    );
    // |sum| < |summand|: compensator += (summand - provisional) + sum.
    let (mut s, mut c) = (q(3.0), q(0.5));
    neumaier_sum_qp(&mut s, &mut c, q(1.0e40));
    let prov = q(3.0) + q(1.0e40);
    assert_eq!(
        c.to_bits(),
        (q(0.5) + (q(1.0e40) - prov) + q(3.0)).to_bits()
    );
    assert_eq!(s.to_bits(), prov.to_bits());
}

#[test]
fn test_operators_follow_the_upstream_procedures() {
    let a = AccurateReal {
        sum: q(1.0e30),
        compensator: q(-7.0),
    };
    let b = AccurateReal {
        sum: q(3.0),
        compensator: q(1.0e-20),
    };
    let x = q(1.25);

    // Subtraction is addition of the negated parts, in the same order.
    let neg_b = AccurateReal {
        sum: -b.sum,
        compensator: -b.compensator,
    };
    let (d1, d2) = (a - b, a + neg_b);
    assert_eq!(d1.sum.to_bits(), d2.sum.to_bits());
    assert_eq!(d1.compensator.to_bits(), d2.compensator.to_bits());
    assert_eq!((a - x).value(), (a + (-x)).value());

    // `sub_accurate_real_num_rev`: sum = op1, compensator = -c, then
    // fold in -sum.
    let r = b.rsub(x);
    let (mut s, mut c) = (x, -b.compensator);
    neumaier_sum_qp(&mut s, &mut c, -b.sum);
    assert_eq!(r.sum.to_bits(), s.to_bits());
    assert_eq!(r.compensator.to_bits(), c.to_bits());

    // Scalar product and quotient act on both parts.
    let m = a * x;
    assert_eq!(m.sum.to_bits(), (a.sum * x).to_bits());
    assert_eq!(m.compensator.to_bits(), (a.compensator * x).to_bits());
    let d = a / x;
    assert_eq!(d.sum.to_bits(), (a.sum / x).to_bits());
    assert_eq!(d.compensator.to_bits(), (a.compensator / x).to_bits());

    // Quotients involving an `accurate_real` divisor drop the
    // compensator.
    let qq = a / b;
    assert_eq!(qq.sum.to_bits(), (a.value() / b.value()).to_bits());
    assert_eq!(qq.compensator, Quad::ZERO);
    let rq = b.rdiv(x);
    assert_eq!(rq.sum.to_bits(), (x / b.value()).to_bits());
    assert_eq!(rq.compensator, Quad::ZERO);

    // `mult_acc_acc` keeps all four partial products.
    let p = a * b;
    let (mut s, mut c) = (a.sum * b.sum, a.compensator * b.sum);
    neumaier_sum_qp(&mut s, &mut c, a.sum * b.compensator);
    neumaier_sum_qp(&mut s, &mut c, a.compensator * b.compensator);
    assert_eq!(p.sum.to_bits(), s.to_bits());
    assert_eq!(p.compensator.to_bits(), c.to_bits());

    // Comparisons use the value.
    assert!(b.gt(q(3.0)) && !b.lt(q(3.0)));
    assert!(AccurateReal::from(q(2.0)).lt(q(2.5)));
}
