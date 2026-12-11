use std::io::{Read, Write};
use std::time::Duration;

use compression::predictors::Repetition;
use compression::{Compressor, Decompressor, Token};
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;

const PROSE: &str = "A useful tool should make its tradeoffs visible. When a document is \
read aloud, familiar words and ordinary punctuation provide a natural rhythm, but the \
exact sequence still changes from one sentence to the next. Good compression takes \
advantage of those patterns without assuming the entire input is a repeated phrase. \
The same principle applies to source code: names, indentation, and syntax recur, while \
the details of each function carry new information.";

const SOURCE: &str = r#"
fn summarize(records: &[Record]) -> Summary {
    let mut counts = HashMap::new();
    let mut total_bytes = 0;

    for record in records {
        *counts.entry(record.category()).or_insert(0) += 1;
        total_bytes += record.payload().len();
    }

    Summary {
        record_count: records.len(),
        category_counts: counts,
        total_bytes,
    }
}

fn load_records(path: &Path) -> Result<Vec<Record>, Error> {
    let input = std::fs::read(path)?;
    input
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(Record::parse)
        .collect()
}
"#;

#[derive(Clone, Copy)]
struct ByteToken(u8);

impl Token for ByteToken {
    const VARIANTS: usize = 256;

    fn id(&self) -> usize {
        self.0 as usize
    }

    fn from_id(id: usize) -> Self {
        Self(id as u8)
    }
}

type Encode = fn(&[u8]) -> Vec<u8>;
type Decode = fn(&[u8]) -> Vec<u8>;

fn repetition_short_encode(input: &[u8]) -> Vec<u8> {
    let mut compressor = Compressor::<ByteToken, Repetition<ByteToken, 16>>::new();
    for &byte in input {
        compressor.push(ByteToken(byte));
    }
    compressor.finish()
}

fn repetition_short_decode(input: &[u8]) -> Vec<u8> {
    Decompressor::<ByteToken, Repetition<ByteToken, 16>>::new(input.to_vec())
        .decompress()
        .into_iter()
        .map(|token| token.0)
        .collect()
}

fn repetition_long_encode(input: &[u8]) -> Vec<u8> {
    let mut compressor = Compressor::<ByteToken, Repetition<ByteToken, 64>>::new();
    for &byte in input {
        compressor.push(ByteToken(byte));
    }
    compressor.finish()
}

fn repetition_long_decode(input: &[u8]) -> Vec<u8> {
    Decompressor::<ByteToken, Repetition<ByteToken, 64>>::new(input.to_vec())
        .decompress()
        .into_iter()
        .map(|token| token.0)
        .collect()
}

const KNOWLEDGE: &str = include_str!("../plain_text.txt");

fn repetition_knowledgable_encode(input: &[u8]) -> Vec<u8> {
    let mut compressor = Compressor::<ByteToken, Repetition<ByteToken, 64>>::new();
    compressor.ingest(
        KNOWLEDGE
            .as_bytes()
            .iter()
            .map(|b| ByteToken::from_id(*b as usize))
            .collect(),
    );
    for &byte in input {
        compressor.push(ByteToken(byte));
    }
    compressor.finish()
}

fn repetition_knowledgable_decode(input: &[u8]) -> Vec<u8> {
    let mut decompressor =
        Decompressor::<ByteToken, Repetition<ByteToken, 64>>::new(input.to_vec());
    decompressor.ingest(
        KNOWLEDGE
            .as_bytes()
            .iter()
            .map(|b| ByteToken::from_id(*b as usize))
            .collect(),
    );
    decompressor
        .decompress()
        .into_iter()
        .map(|token| token.0)
        .collect()
}

fn gzip_encode(input: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(input).expect("gzip compression failed");
    encoder.finish().expect("gzip finalization failed")
}

fn gzip_decode(input: &[u8]) -> Vec<u8> {
    let mut decoder = GzDecoder::new(input);
    let mut output = Vec::new();
    decoder
        .read_to_end(&mut output)
        .expect("gzip decompression failed");
    output
}

fn zstd_encode(input: &[u8]) -> Vec<u8> {
    zstd::encode_all(input, 3).expect("zstd compression failed")
}

fn zstd_decode(input: &[u8]) -> Vec<u8> {
    zstd::decode_all(input).expect("zstd decompression failed")
}

fn lz4_encode(input: &[u8]) -> Vec<u8> {
    lz4_flex::compress_prepend_size(input)
}

fn lz4_decode(input: &[u8]) -> Vec<u8> {
    lz4_flex::decompress_size_prepended(input).expect("lz4 decompression failed")
}

fn compression_benchmarks(c: &mut Criterion) {
    let codecs: [(&str, Encode, Decode); 6] = [
        (
            "repetition_short",
            repetition_short_encode,
            repetition_short_decode,
        ),
        (
            "repetition_long",
            repetition_long_encode,
            repetition_long_decode,
        ),
        (
            "repetition_knowledgable",
            repetition_knowledgable_encode,
            repetition_knowledgable_decode,
        ),
        ("gzip", gzip_encode, gzip_decode),
        ("zstd-3", zstd_encode, zstd_decode),
        ("lz4", lz4_encode, lz4_decode),
    ];
    let mut cases = Vec::new();

    println!("Compressed sizes (input bytes -> output bytes):");
    for (dataset, corpus) in [("prose", PROSE.as_bytes()), ("code", SOURCE.as_bytes())] {
        for size in [64, 128, 256, corpus.len()] {
            let input = corpus[..size].to_vec();
            for &(codec, encode, decode) in &codecs {
                let compressed = encode(&input);
                assert_eq!(decode(&compressed), input, "{codec} failed round-trip");
                println!(
                    "  {dataset:5} {size:3} B  {codec:10} {} B",
                    compressed.len()
                );
                let label = format!("{dataset}/{size}B/{codec}/{}B", compressed.len());
                cases.push((label, input.clone(), compressed, encode, decode));
            }
        }
    }

    let mut compression = c.benchmark_group("compress");
    for (label, input, _, encode, _) in &cases {
        compression.throughput(Throughput::Bytes(input.len() as u64));
        compression.bench_function(BenchmarkId::new(label, "sample"), |b| {
            b.iter(|| encode(black_box(input)));
        });
    }
    compression.finish();

    let mut decompression = c.benchmark_group("decompress");
    for (label, input, compressed, _, decode) in &cases {
        decompression.throughput(Throughput::Bytes(input.len() as u64));
        decompression.bench_function(BenchmarkId::new(label, "sample"), |b| {
            b.iter(|| decode(black_box(compressed)));
        });
    }
    decompression.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(100))
        .measurement_time(Duration::from_secs(1));
    targets = compression_benchmarks
}
criterion_main!(benches);
