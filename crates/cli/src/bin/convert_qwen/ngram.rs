//! The n-gram step: the hash-buffer confrontation and the ordered row-range shard copy.

use super::{NgramJob, TOOL, TensorCount};
use anyhow::{Result, ensure};
use rivoli_artifact::format::{Dtype, SafeWriter, Safetensors, TensorData};

/// Verify an existing `ngram.{s:03}.safetensors` holds the exact expected `ngram.rows.{row}`
/// F8_E4M3 tensor and shape before allowing resume reuse.
pub(super) fn reusable_ngram_shard(path: &str, row: u64, want_shape: &[usize]) -> bool {
    let Ok(existing) = Safetensors::open_file(path) else {
        return false;
    };
    if existing.names().len() != 1 {
        return false;
    }
    existing
        .typed(&format!("ngram.rows.{row}"), Dtype::F8E4M3)
        .is_ok_and(|(_, sh)| sh == want_shape)
}

/// Step 2: the n-gram table, as the 128 **ordered row ranges** it is on disk.
///
/// Not a matrix and not reassembled: a decode gathers `ngram_heads` rows of `ngram_head_dim` fp8
/// bytes per token, so what the artifact needs is contiguous rows and a shard index it can
/// divide into. Each shard is copied verbatim and its rows are asserted to tile
/// `[0, padded_rows)` exactly — which is the check that turns a shape census into a claim about
/// a row SPACE. `split_ngram_parts` is a checkpoint-side convention with no counterpart in the
/// reference module (OPEN-2 in `qwen-architecture.md`), so the tiling is the only thing that
/// says the convention was read correctly.
fn write_ngram_shards(src: &Safetensors, job: &NgramJob<'_>) -> Result<TensorCount> {
    let (hash, host, parts, head_dim) = (&job.hash, job.host, job.parts, job.head_dim);
    let (out_dir, can_reuse) = (job.out_dir, job.may_reuse(job.host));
    let mut row = 0u64;
    let mut held = TensorCount::default();
    for s in 0..parts {
        let name = format!(
            "model.language_model.layers.{host}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
        );
        let (bytes, shape) = src.typed(&name, Dtype::F8E4M3)?;
        confront_shard_shape(&name, shape, job)?;
        let path = format!("{out_dir}/ngram.{s:03}.safetensors");
        if !(can_reuse && reusable_ngram_shard(&path, row, shape)) {
            let mut w = SafeWriter::new();
            // Named by its GLOBAL first row rather than by its shard number, because the row is
            // what a gather divides by and the shard number is an artefact of how the publisher
            // split the upload. `crates/cli/tests/qwen_convert.rs` pins the shard-index ==
            // row-order gather contract against the first-party PLE embedding output.
            w.add(
                format!("ngram.rows.{row}"),
                Dtype::F8E4M3,
                TensorData::new(shape.to_vec(), bytes),
            );
            w.write(&path)?;
        }
        held += TensorCount::held_in(&path)?;
        row += hash.rows_per_shard;
    }
    ensure!(
        row == hash.padded_rows,
        "the {} shards cover {row} rows, not the {} the derived head vocabularies imply — the \
         shards are ordered row RANGES and a gap or an overlap silently reads the wrong \
         embedding row",
        parts,
        hash.padded_rows
    );
    eprintln!(
        "{TOOL}: wrote {} n-gram shards — {} rows x {head_dim} fp8 bytes, tiled exactly",
        parts, hash.padded_rows
    );
    Ok(held)
}

/// One shard's recorded shape, confronted against what the derivation implies, before a byte of
/// it is copied. Split out because the loop's other job is the copy and this is the check -- and
/// the message IS the argument, so it moves whole rather than being re-summarised.
fn confront_shard_shape(name: &str, shape: &[usize], job: &NgramJob<'_>) -> Result<()> {
    let (hash, head_dim, parts) = (&job.hash, job.head_dim, job.parts);
    ensure!(
        shape
            == [
                usize::try_from(hash.rows_per_shard).unwrap_or(usize::MAX),
                head_dim
            ],
        "{name} is {shape:?}, but {} rows per shard x {head_dim} dims is what \
         split_ngram_parts {parts} and the derived {} padded rows imply",
        hash.rows_per_shard,
        hash.padded_rows
    );
    Ok(())
}

/// **The three I64 hash buffers, byte-compared against the re-derivation rather than trusted.**
///
/// They are the only tensor VALUES this converter checks, and the reason is that nothing else
/// can: a wrong seed, a wrong `ple_layer_index` or a wrong `global_head_idx` produces 16
/// plausible primes and 3 plausible odd multipliers that hash every token to different rows,
/// with every shape, count and byte total unchanged. `ngram_hash`'s own doc carries the near-miss
/// that makes the ORDER load-bearing: the wrong SplitMix64 form yields a sequence containing two
/// of the three correct multipliers in the wrong slots.
fn confront_hash_buffers(src: &Safetensors, job: &NgramJob<'_>) -> Result<()> {
    let (hash, host) = (&job.hash, job.host);
    let stem = format!("model.language_model.layers.{host}.ple.ple_embedding");
    for (suffix, want) in [
        ("ngram_heads_vocab_sizes", &hash.vocab_sizes),
        ("ngram_heads_offsets", &hash.offsets),
        ("layer_multipliers", &hash.multipliers),
    ] {
        let name = format!("{stem}.{suffix}");
        let (bytes, shape) = src.typed(&name, Dtype::I64)?;
        let got: Vec<u64> = bytes
            .chunks_exact(8)
            .filter_map(|c| <[u8; 8]>::try_from(c).ok())
            .map(u64::from_le_bytes)
            .collect();
        ensure!(
            shape == [want.len()] && &got == want,
            "{name} is {shape:?} {got:?}, but the derivation from seed and ple_layer_index gives \
             {want:?}. This checkpoint's hash parameters are re-derivable \
             (`qwen-architecture.md` §5) and a mismatch means the seed, the PLE layer index or \
             the head-vocabulary walk is not the one the weights were trained with — which \
             changes no shape and every gathered row"
        );
    }
    Ok(())
}

/// The n-gram table, or the reason it is absent. Writing nothing is a LOUD branch: a range that
/// excludes the PLE host produces an artifact with no n-gram shards, and the manifest records the
/// range so the omission stays attributable afterwards. Returns the tensors the written shard
/// files hold, read back from their headers.
pub(super) fn write_ngram_tables(src: &Safetensors, job: &NgramJob<'_>) -> Result<TensorCount> {
    let (host, range) = (job.host, &job.range);
    if range.contains(&host) {
        confront_hash_buffers(src, job)?;
        write_ngram_shards(src, job)
    } else {
        eprintln!(
            "{TOOL}: PLE host layer {host} is outside [{}, {}) — no n-gram shards \
             written, and the manifest's qwen_source records the range",
            range.start, range.end
        );
        Ok(TensorCount::default())
    }
}
