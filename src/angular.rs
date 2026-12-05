//! Angular velocity: a frame-tagged rotation rate.
//!
//! [`Vector`] carries a length dimension (position, velocity, acceleration);
//! angular velocity is angle per time and does not belong to that family, so it
//! is its own type. The cross product [`AngularVelocity::cross`] with a
//! [`Vector<In, Time>`] reduces the time dimension by one: `ω × position` is a
//! velocity, `ω × velocity` an acceleration. Those are the transport-rate and
//! Coriolis terms of a rotating frame.

use core::marker::PhantomData;
use core::ops::{Add, Mul, Neg, Sub};

use typenum::{Integer, P1};

use crate::Vector3;
use crate::math::Rotation;
use crate::vectors::{LengthBasedComponents, Vector};

/// A rotation rate in the coordinate system `In`, radians per second, in `In`'s
/// convention axis order.
#[derive(Debug)]
pub struct AngularVelocity<In> {
    pub(crate) inner: Vector3,
    system: PhantomData<In>,
}

// Manual Clone/Copy/PartialEq to avoid requiring `In: Clone` and the like.
impl<In> Clone for AngularVelocity<In> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<In> Copy for AngularVelocity<In> {}
impl<In> PartialEq for AngularVelocity<In> {
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

impl<In> AngularVelocity<In> {
    pub(crate) fn from_nalgebra_vector(inner: Vector3) -> Self {
        Self {
            inner,
            system: PhantomData,
        }
    }

    /// From components in `In`'s convention axis order (for north-east-down:
    /// north, east, down), each in radians per second.
    #[must_use]
    pub fn from_radians_per_second(components: [f64; 3]) -> Self {
        Self::from_nalgebra_vector(Vector3::new(components[0], components[1], components[2]))
    }

    /// The components in `In`'s convention axis order, radians per second.
    #[must_use]
    pub fn to_radians_per_second(&self) -> [f64; 3] {
        [self.inner.x, self.inner.y, self.inner.z]
    }

    /// Scaled by a real factor.
    #[must_use]
    pub fn scale(&self, factor: f64) -> Self {
        Self::from_nalgebra_vector(self.inner * factor)
    }

    /// The cross product with a spatial vector in the same frame, reducing the
    /// time dimension by one: `ω × r` is a velocity, `ω × v` an acceleration.
    #[must_use]
    pub fn cross<Time>(&self, rhs: &Vector<In, Time>) -> Vector<In, <Time as Sub<P1>>::Output>
    where
        Time: Integer + Sub<P1>,
        <Time as Sub<P1>>::Output: Integer,
        Vector<In, <Time as Sub<P1>>::Output>: LengthBasedComponents<In, <Time as Sub<P1>>::Output>,
    {
        Vector::from_nalgebra_vector(self.inner.cross(&rhs.inner))
    }
}

impl<In> Add for AngularVelocity<In> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::from_nalgebra_vector(self.inner + rhs.inner)
    }
}

impl<In> Sub for AngularVelocity<In> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::from_nalgebra_vector(self.inner - rhs.inner)
    }
}

impl<In> Neg for AngularVelocity<In> {
    type Output = Self;
    fn neg(self) -> Self {
        Self::from_nalgebra_vector(-self.inner)
    }
}

// An angular velocity rotates between frames exactly as a spatial vector does:
// the rotation part only, mirroring `Rotation`'s `Vector` multiplications.
impl<From, To> Mul<AngularVelocity<To>> for Rotation<From, To> {
    type Output = AngularVelocity<From>;
    fn mul(self, rhs: AngularVelocity<To>) -> Self::Output {
        AngularVelocity::from_nalgebra_vector(self.inner.transform_vector(&rhs.inner))
    }
}

impl<From, To> Mul<Rotation<From, To>> for AngularVelocity<From> {
    type Output = AngularVelocity<To>;
    fn mul(self, rhs: Rotation<From, To>) -> Self::Output {
        AngularVelocity::from_nalgebra_vector(rhs.inner.inverse_transform_vector(&self.inner))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Coordinate;
    use crate::systems::{Ecef, NedComponents};
    use crate::vector::VelocityVector;
    use uom::si::f64::Length;
    use uom::si::length::meter;

    crate::system!(struct TestNed using NED);
    crate::system!(struct TestFrd using FRD);

    #[test]
    fn the_cross_product_reduces_the_time_dimension() {
        // ω about down, a position due north: ω × r points east.
        let omega = AngularVelocity::<TestNed>::from_radians_per_second([0.0, 0.0, 1.0]);
        let north = Coordinate::<TestNed>::build(NedComponents {
            north: Length::new::<meter>(2.0),
            east: Length::new::<meter>(0.0),
            down: Length::new::<meter>(0.0),
        });
        let velocity: VelocityVector<TestNed> = omega.cross(&Vector::from(north));
        let [n, e, d] = velocity.to_cartesian().map(|v| v.value);
        assert!((n - 0.0).abs() < 1e-12, "north {n}");
        assert!((e - 2.0).abs() < 1e-12, "east {e}");
        assert!((d - 0.0).abs() < 1e-12, "down {d}");
    }

    #[test]
    fn a_rotation_vector_round_trips() {
        use crate::math::Rotation;
        let v = [0.1, -0.2, 0.3];
        let back = Rotation::<TestNed, TestFrd>::from_rotation_vector(v).to_rotation_vector();
        for k in 0..3 {
            assert!((back[k] - v[k]).abs() < 1e-12, "{back:?}");
        }
    }

    #[test]
    fn a_tiny_rotation_is_not_discarded() {
        use crate::math::Rotation;
        // nalgebra's from_scaled_axis collapses this to the identity; the
        // exponential map here keeps it.
        let v = [1e-18, 0.0, 0.0];
        let back = Rotation::<TestNed, TestFrd>::from_rotation_vector(v).to_rotation_vector();
        assert!((back[0] - 1e-18).abs() < 1e-30, "tiny angle lost: {back:?}");
    }

    #[test]
    fn a_rotation_past_pi_wraps_to_the_short_arc() {
        use crate::math::Rotation;
        // A 1.5-turn rotation about x is the same as a half-turn the other way;
        // the log returns the shortest equivalent, magnitude in [0, pi].
        let three_half_pi = 3.0 * core::f64::consts::FRAC_PI_2;
        let back = Rotation::<TestNed, TestFrd>::from_rotation_vector([three_half_pi, 0.0, 0.0])
            .to_rotation_vector();
        let angle = (back[0] * back[0] + back[1] * back[1] + back[2] * back[2]).sqrt();
        assert!(
            angle <= core::f64::consts::PI + 1e-12,
            "angle {angle} exceeds pi"
        );
    }

    #[test]
    fn identity_carries_an_angular_velocity_unchanged() {
        use crate::math::Rotation;
        let w = AngularVelocity::<Ecef>::from_radians_per_second([1.0, 2.0, 3.0]);
        let out = Rotation::<Ecef, Ecef>::from_rotation_vector([0.0; 3]) * w;
        assert_eq!(out.to_radians_per_second(), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn rates_add_and_negate() {
        let a = AngularVelocity::<Ecef>::from_radians_per_second([1.0, 2.0, 3.0]);
        let b = AngularVelocity::<Ecef>::from_radians_per_second([0.5, 0.0, -1.0]);
        assert_eq!((a + b).to_radians_per_second(), [1.5, 2.0, 2.0]);
        assert_eq!((-a).to_radians_per_second(), [-1.0, -2.0, -3.0]);
        assert_eq!(a.scale(2.0).to_radians_per_second(), [2.0, 4.0, 6.0]);
    }
}
