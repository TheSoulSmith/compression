use std::collections::HashMap;
use std::marker::PhantomData;

use crate::{Predictor, Token};

pub struct Repetition<T: Token, const MAX_CONTEXT_LENGTH: usize> {
    tokens: Vec<usize>,
    // Keep each token's matching-context counts without rescanning all prior instances.
    contexts: HashMap<Vec<usize>, Vec<(usize, usize)>>,
    _phantom: PhantomData<T>,
}

impl<T: Token, const MAX_CONTEXT_LENGTH: usize> Predictor<T> for Repetition<T, MAX_CONTEXT_LENGTH> {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            contexts: HashMap::new(),
            _phantom: PhantomData,
        }
    }
    fn push_token(&mut self, token_id: usize) {
        for context_len in 0..=self.tokens.len().min(MAX_CONTEXT_LENGTH) {
            let context = self.tokens[self.tokens.len() - context_len..].to_vec();
            let counts = self.contexts.entry(context).or_default();
            if let Some((_, count)) = counts.iter_mut().find(|(id, _)| *id == token_id) {
                *count += 1;
            } else {
                counts.push((token_id, 1));
            }
        }
        self.tokens.push(token_id);
    }
    fn predict(&self) -> (Vec<usize>, usize) {
        let mut variant_probabilities = vec![1; T::VARIANTS];
        for context_len in 0..=self.tokens.len().min(MAX_CONTEXT_LENGTH) {
            let context = &self.tokens[self.tokens.len() - context_len..];
            if let Some(counts) = self.contexts.get(context) {
                for &(variant, count) in counts {
                    variant_probabilities[variant] += count;
                }
            }
        }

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

    fn reference_prediction(tokens: &[usize]) -> (Vec<usize>, usize) {
        let mut probabilities = vec![1; TwoTokens::VARIANTS];
        for (index, &token_id) in tokens.iter().enumerate() {
            let mut probability = 1;
            for offset in 1..=index {
                if tokens[index - offset] == tokens[tokens.len() - offset] {
                    probability += 1;
                } else {
                    break;
                }
            }
            probabilities[token_id] += probability;
        }

        let mut total = 0;
        let cumulative = probabilities
            .into_iter()
            .map(|probability| {
                total += probability;
                total
            })
            .collect();
        (cumulative, total)
    }

    #[test]
    fn predicts_cumulative_probabilities_from_matching_contexts() {
        let mut predictor = Repetition::<TwoTokens, 16>::new();
        for token_id in [0, 1, 0] {
            predictor.push_token(token_id);
        }

        assert_eq!(predictor.predict(), (vec![3, 6], 6));
    }

    #[test]
    fn matches_reference_scores_for_short_histories() {
        for sequence in 0..256 {
            let mut predictor = Repetition::<TwoTokens, 16>::new();
            let mut tokens = Vec::new();
            for index in 0..8 {
                assert_eq!(predictor.predict(), reference_prediction(&tokens));
                let token_id = (sequence >> index) & 1;
                predictor.push_token(token_id);
                tokens.push(token_id);
            }
            assert_eq!(predictor.predict(), reference_prediction(&tokens));
        }
    }
}
