use std::marker::PhantomData;
use std::{collections::HashMap, sync::RwLock};

use crate::{Predictor, Token};

pub struct Repetition<T: Token, const MAX_CONTEXT_LENGTH: usize> {
    tokens: Vec<usize>,
    // Keep each token's matching-context counts without rescanning all prior instances.
    contexts: RwLock<HashMap<Vec<usize>, RwLock<Vec<(usize, usize)>>>>,
    _phantom: PhantomData<T>,
}

impl<T: Token, const MAX_CONTEXT_LENGTH: usize> Predictor<T> for Repetition<T, MAX_CONTEXT_LENGTH> {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            contexts: RwLock::new(HashMap::new()),
            _phantom: PhantomData,
        }
    }
    fn push_token(&mut self, token_id: usize) {
        let len = self.tokens.len();
        self.tokens.push(token_id);
        for context_len in 0..=len.min(MAX_CONTEXT_LENGTH) {
            let context = self.tokens[len - context_len..len].to_vec();
            let mut contexts = self.contexts.write().unwrap();
            let mut counts = contexts.entry(context).or_default().write().unwrap();
            match counts.binary_search_by_key(&token_id, |(id, _)| *id) {
                Ok(i) => counts[i].1 += 1,
                Err(i) => counts.insert(i, (token_id, 1)),
            }
        }
    }
    fn predict(&self) -> (Vec<usize>, usize) {
        let mut variant_probabilities = vec![1; T::VARIANTS];
        for context_len in 0..=self.tokens.len().min(MAX_CONTEXT_LENGTH) {
            let context = &self.tokens[self.tokens.len() - context_len..];
            if let Some(counts) = self.contexts.read().unwrap().get(context) {
                for &(variant, count) in counts.read().unwrap().iter() {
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
    fn ingest(&mut self, data: &Vec<T>) {
        let s_len = self.tokens.len();
        let ids: Vec<usize> = data.iter().map(|tok| tok.id()).collect();
        self.tokens.extend_from_slice(&ids);
        std::thread::scope(|scope| {
            let mut thread_handles = Vec::with_capacity(self.tokens.len() - s_len);
            for tok_index in s_len..self.tokens.len() {
                let me = &self;
                let ids = &ids;
                thread_handles.push(scope.spawn(move || {
                    for context_len in 0..=tok_index.min(MAX_CONTEXT_LENGTH) {
                        let context = me.tokens[tok_index - context_len..tok_index].to_vec();
                        let mut contexts = me.contexts.write().unwrap();
                        let mut counts = contexts.entry(context).or_default().write().unwrap();
                        match counts.binary_search_by_key(&ids[tok_index], |(id, _)| *id) {
                            Ok(i) => counts[i].1 += 1,
                            Err(i) => counts.insert(i, (ids[tok_index], 1)),
                        }
                    }
                }));
            }
            for handle in thread_handles {
                handle.join().unwrap();
            }
        })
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
