use std::marker::PhantomData;

use crate::{Predictor, Token};

pub struct Repetition<T> {
    tokens: Vec<usize>,
    instances: Vec<Vec<usize>>,
    _phantom: PhantomData<T>,
}

impl<T: Token> Predictor<T> for Repetition<T> {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            instances: std::iter::repeat_with(|| Vec::new())
                .take(T::VARIANTS)
                .collect(),
            _phantom: PhantomData,
        }
    }
    fn push_token(&mut self, token_id: usize) {
        self.instances[token_id].push(self.tokens.len());
        self.tokens.push(token_id);
    }
    fn predict(&self) -> (Vec<usize>, usize) {
        let mut variant_probabilities = vec![1; T::VARIANTS];
        std::thread::scope(|scope| {
            let mut checks = Vec::new();
            for variant in 0..T::VARIANTS {
                for &instance in &self.instances[variant] {
                    checks.push((
                        variant,
                        scope.spawn(move || {
                            let mut probability = 1;
                            for offset in 1..=instance {
                                if self.tokens[instance.saturating_sub(offset)]
                                    == self.tokens[self.tokens.len().saturating_sub(offset)]
                                {
                                    probability += 1;
                                } else {
                                    break;
                                }
                            }
                            probability
                        }),
                    ));
                }
            }
            for (variant, check) in checks {
                variant_probabilities[variant] +=
                    check.join().expect("instance length check thread panicked");
            }
        });

        let mut probability = 0;
        let out = variant_probabilities
            .into_iter()
            .map(|variant_probability| {
                probability += variant_probability;
                probability
            })
            .collect();
        (out, probability)
    }
    fn tokens(&self) -> Vec<T> {
        self.tokens.iter().map(|i| T::from_id(*i)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TwoTokens;

    impl Token for TwoTokens {
        const VARIANTS: usize = 2;

        fn id(&self) -> usize {
            unreachable!()
        }

        fn from_id(_: usize) -> Self {
            Self
        }
    }

    #[test]
    fn predicts_cumulative_probabilities_after_parallel_instance_checks() {
        let mut predictor = Repetition::<TwoTokens>::new();
        for token_id in [0, 1, 0] {
            predictor.push_token(token_id);
        }

        assert_eq!(predictor.predict(), (vec![3, 6], 6));
    }
}
