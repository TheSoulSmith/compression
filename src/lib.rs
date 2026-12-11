use std::marker::PhantomData;

pub mod predictors;

pub trait Token: Send + Sync {
    const VARIANTS: usize;
    fn id(&self) -> usize;
    fn from_id(id: usize) -> Self;
}

pub trait Predictor<T: Token> {
    fn new() -> Self;
    fn push_token(&mut self, token_id: usize);
    fn predict(&self) -> (Vec<usize>, usize);
    fn tokens(&self) -> Vec<T>;
    fn ingest(&mut self, data: &Vec<T>) {
        for token in data {
            self.push_token(token.id());
        }
    }
}

const RANGE_TOP: u64 = 1 << 63;
const RANGE_HALF: u64 = RANGE_TOP / 2;
const RANGE_QUARTER: u64 = RANGE_TOP / 4;
const RANGE_THREE_QUARTERS: u64 = RANGE_QUARTER * 3;
const MAX_TOTAL: u128 = RANGE_QUARTER as u128 / 2;

fn scaled_range(range: u64, cumulative: usize, total: usize) -> u64 {
    ((range as u128 * cumulative as u128) / total as u128) as u64
}

struct BitStreamWrite {
    bytes: Vec<u8>,
    bits: [bool; 8],
    bit: usize,
}

impl BitStreamWrite {
    fn new(header: Vec<u8>) -> Self {
        Self {
            bytes: header,
            bits: [false; 8],
            bit: 0,
        }
    }

    fn push(&mut self, bit: bool) {
        self.bits[self.bit] = bit;
        self.bit += 1;
        if self.bit == 8 {
            self.bit = 0;
            self.bytes.push(
                self.bits
                    .iter()
                    .fold(0u8, |acc, &bit| (acc << 1) | (bit as u8)),
            );
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bit != 0 {
            // Leaves some random noise on the last few bits, but that is probably fine, since the only alternative is them all
            // being false which isn't much different functionality wise
            self.bytes.push(
                self.bits
                    .iter()
                    .fold(0u8, |acc, &bit| (acc << 1) | (bit as u8)),
            );
        }
        self.bytes
    }
}

struct BitStreamRead {
    bytes: Vec<u8>,
    byte: usize,
    bits: [bool; 8],
    bit: usize,
}

impl BitStreamRead {
    fn new(bytes: Vec<u8>, index: usize) -> Self {
        Self {
            bytes,
            byte: index,
            bits: [false; 8],
            bit: 7,
        }
    }

    fn next(&mut self) -> bool {
        self.bit += 1;
        if self.bit == 8 {
            self.bit = 0;
            match self.bytes.get(self.byte) {
                Some(byte) => {
                    self.bits = std::array::from_fn(|i| ((byte >> (7 - i)) & 1) == 1);
                    self.byte += 1;
                    self.bits[0]
                }
                None => false,
            }
        } else {
            self.bits[self.bit]
        }
    }
}

pub struct Compressor<T: Token, P: Predictor<T>> {
    bit_stream: BitStreamWrite,
    predictor: P,
    low: u64,
    high: u64,
    pending: u64,
    len: u32,
    _phantom: PhantomData<T>,
}

impl<T: Token, P: Predictor<T>> Compressor<T, P> {
    /// Create a new [`Compressor`], it can be used to compress things using the given predictor.
    pub fn new() -> Self {
        Self {
            bit_stream: BitStreamWrite::new(vec![0; 4]),
            predictor: P::new(),
            low: 0,
            high: RANGE_TOP - 1,
            pending: 0,
            len: 0,
            _phantom: PhantomData,
        }
    }

    /// Ingest data without compressing it, this can be used to provide standard knowledge that can increase the compressibility of specific kinds
    /// of things.
    pub fn ingest(&mut self, data: &Vec<T>) {
        self.predictor.ingest(data);
    }

    /// Push a token to the compressor, this will add that token to the compression stream.
    pub fn push(&mut self, token: T) {
        self.len += 1;
        let (probabilities, total) = self.predictor.predict();
        let token_id = token.id();
        assert!(total > 0 && (total as u128) <= MAX_TOTAL);
        assert!(token_id < probabilities.len());
        let lower = if token_id == 0 {
            0
        } else {
            probabilities[token_id - 1]
        };
        let upper = probabilities[token_id];
        assert!(lower < upper && upper <= total);

        let range = self.high - self.low + 1;
        let old_low = self.low;
        self.high = old_low + scaled_range(range, upper, total) - 1;
        self.low = old_low + scaled_range(range, lower, total);
        self.predictor.push_token(token_id);

        loop {
            if self.high < RANGE_HALF {
                self.emit_bit(false);
            } else if self.low >= RANGE_HALF {
                self.emit_bit(true);
                self.low -= RANGE_HALF;
                self.high -= RANGE_HALF;
            } else if self.low >= RANGE_QUARTER && self.high < RANGE_THREE_QUARTERS {
                self.pending += 1;
                self.low -= RANGE_QUARTER;
                self.high -= RANGE_QUARTER;
            } else {
                break;
            }

            self.low *= 2;
            self.high = self.high * 2 + 1;
        }
    }

    /// Finish compressing the last token and return the compressed data.
    pub fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        if self.low < RANGE_QUARTER {
            self.emit_bit(false);
        } else {
            self.emit_bit(true);
        }
        let mut out = self.bit_stream.finish();
        for (index, byte) in self.len.to_be_bytes().iter().enumerate() {
            out[index] = *byte
        }
        out
    }

    fn emit_bit(&mut self, bit: bool) {
        self.bit_stream.push(bit);
        for _ in 0..self.pending {
            self.bit_stream.push(!bit);
        }
        self.pending = 0;
    }
}

pub struct Decompressor<T: Token, P: Predictor<T>> {
    bitstream: BitStreamRead,
    predictor: P,
    len: u32,
    ingested_len: usize,
    _phantom: PhantomData<T>,
}

impl<T: Token, P: Predictor<T>> Decompressor<T, P> {
    /// Create a new [`Decompressor`].
    /// This can be used to decompress things compressed with a [`Compressor`].
    pub fn new(bytes: Vec<u8>) -> Self {
        let len = u32::from_be_bytes(bytes[0..4].try_into().unwrap());
        Self {
            bitstream: BitStreamRead::new(bytes, 4),
            predictor: P::new(),
            len,
            ingested_len: 0,
            _phantom: PhantomData,
        }
    }

    /// Ingest some data.
    /// The [`Decompressor`] should only ingest the exact same data that the corresponding [`Compressor`]
    /// ingested, or it may produce distorted data or even the dreaded panic.
    pub fn ingest(&mut self, data: &Vec<T>) {
        self.ingested_len += data.len();
        self.predictor.ingest(data);
    }

    /// Decompress the data and return the [`Token`]s
    pub fn decompress(mut self) -> Vec<T> {
        let mut low = 0;
        let mut high = RANGE_TOP - 1;
        let mut code = 0;
        for _ in 0..63 {
            code = code * 2 + self.bitstream.next() as u64;
        }

        for _ in 0..self.len {
            let (probabilities, total) = self.predictor.predict();
            assert!(total > 0 && (total as u128) <= MAX_TOTAL);
            let range = high - low + 1;
            let scaled = (((code - low + 1) as u128 * total as u128 - 1) / range as u128) as usize;
            let token_id = probabilities
                .iter()
                .position(|&upper| scaled < upper)
                .expect("predictor probabilities must cover the total");
            let lower = if token_id == 0 {
                0
            } else {
                probabilities[token_id - 1]
            };
            let upper = probabilities[token_id];

            let old_low = low;
            high = old_low + scaled_range(range, upper, total) - 1;
            low = old_low + scaled_range(range, lower, total);
            self.predictor.push_token(token_id);

            loop {
                let offset = if high < RANGE_HALF {
                    0
                } else if low >= RANGE_HALF {
                    RANGE_HALF
                } else if low >= RANGE_QUARTER && high < RANGE_THREE_QUARTERS {
                    RANGE_QUARTER
                } else {
                    break;
                };

                code -= offset;
                low -= offset;
                high -= offset;
                low *= 2;
                high = high * 2 + 1;
                code = code * 2 + self.bitstream.next() as u64;
            }
        }

        let mut out = self.predictor.tokens();
        out.drain(0..self.ingested_len);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    enum TestToken {
        Rare,
        Common,
    }

    impl Token for TestToken {
        const VARIANTS: usize = 2;

        fn id(&self) -> usize {
            match self {
                Self::Rare => 0,
                Self::Common => 1,
            }
        }

        fn from_id(id: usize) -> Self {
            match id {
                0 => Self::Rare,
                1 => Self::Common,
                _ => panic!("invalid token id"),
            }
        }
    }

    struct FixedPredictor(Vec<usize>);

    impl Predictor<TestToken> for FixedPredictor {
        fn new() -> Self {
            Self(Vec::new())
        }

        fn push_token(&mut self, token_id: usize) {
            self.0.push(token_id);
        }

        fn predict(&self) -> (Vec<usize>, usize) {
            let probabilities = if self.0.last() == Some(&0) {
                vec![1_000_000, 1_000_001]
            } else {
                vec![1, 1_000_001]
            };
            (probabilities, 1_000_001)
        }

        fn tokens(&self) -> Vec<TestToken> {
            self.0.iter().map(|&id| TestToken::from_id(id)).collect()
        }
    }

    #[test]
    fn round_trips_skewed_context_dependent_probabilities() {
        let tokens = vec![
            TestToken::Rare,
            TestToken::Rare,
            TestToken::Rare,
            TestToken::Common,
            TestToken::Rare,
            TestToken::Common,
            TestToken::Common,
            TestToken::Rare,
        ];
        let mut compressor = Compressor::<TestToken, FixedPredictor>::new();
        for token in &tokens {
            compressor.push(match token {
                TestToken::Rare => TestToken::Rare,
                TestToken::Common => TestToken::Common,
            });
        }

        let encoded = compressor.finish();
        let decoded = Decompressor::<TestToken, FixedPredictor>::new(encoded).decompress();

        assert_eq!(decoded, tokens);
    }
}
