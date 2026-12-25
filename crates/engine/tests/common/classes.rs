//! The value classes a sweep over adversarial operands must have reached.

/// What a sweep has seen: words that were finite, infinite and NaN on both sides.
#[derive(Default, Debug)]
pub struct Classes {
    pub finite: usize,
    pub infinite: usize,
    pub nan: usize,
}

impl Classes {
    pub fn count(&mut self, got: &[f32]) {
        self.finite += got.iter().filter(|v| v.is_finite()).count();
        self.infinite += got.iter().filter(|v| v.is_infinite()).count();
        self.nan += got.iter().filter(|v| v.is_nan()).count();
    }

    /// A sweep that never saw one of the three did not test it.
    pub fn assert_every_class(&self) {
        assert!(
            self.finite > 0 && self.infinite > 0 && self.nan > 0,
            "a class was never seen: {self:?}"
        );
    }
}
