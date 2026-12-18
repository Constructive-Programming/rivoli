//! The two Engram tables as row-addressed side files, streamed from the 101 GB shards.
//!
//! **189 GiB cannot be resident, pinned, cached or repacked into `.f4`** — the two tables are
//! 39.7% of the checkpoint and about twice the residency budget (`v41-port.md` §3.2). The
//! engine needs O(1) addressing per hash id, so each layer becomes one flat file of
//! `rows × 264` bytes: 256 F8_E4M3 weight bytes then that row's 8 F8_E8M0 block scales, in
//! row order, no header, no padding. A hash id is then a multiply and a `pread`/io_uring
//! read of 264 bytes; the alternative — two parallel arrays — is the same bytes with two
//! offsets to keep in step.
//!
//! **Bounded chunks, never the whole tensor.** The source arrays are mmap'd, so a row's
//! weight and scale live 101 GB apart in the shard; the writer packs [`CHUNK_ROWS`] rows into
//! one buffer and appends it, and the verifier reads the file back one chunk at a time and
//! compares byte-for-byte. That is the same one-window discipline `RoutedRepack`'s verifier
//! carries, for the same reason: this box's LPDDR5 is shared with the GPU.
//!
//! **Resume is by presence, and only by an EXACT length.** A killed run leaves no file (the
//! writer renames a `.part` sibling), so an existing file of the right length is a finished
//! one; a short file is refused rather than trusted, because reusing it would publish a
//! table whose tail silently hashes to row 0.

use std::io::Write;

use anyhow::{Context, Result, bail, ensure};
// The 264-byte row stride comes from the format crate, where the engine's reader also takes
// it, so the writer and `rivoli_engine::v41::engram` cannot disagree about it.
use rivoli_artifact::engram::{HEAD_DIM, ROW_BYTES, SCALE_BYTES};
use rivoli_artifact::format::{Dtype, Safetensors};

use super::census::EngramTable;
/// Rows packed per write/compare window — 4,096 × 264 B ≈ 1.1 MB.
const CHUNK_ROWS: usize = 4_096;
/// Chunks between progress lines, so a 101 GB file reports roughly every 280 MB.
const REPORT_EVERY: usize = 2_048;

/// What the run asks of the side files. Bundled rather than three `bool`s beside a path.
#[derive(Clone, Copy)]
pub struct Flags {
    /// False on `--verify-only`, which must not create anything.
    pub write: bool,
    pub verify: bool,
    /// `--skip-engram`: leave both files exactly as they are.
    pub skip: bool,
}

/// Write, reuse or verify both tables according to `flags`.
pub fn run(src: &Safetensors, out_dir: &str, tables: &[EngramTable], flags: Flags) -> Result<()> {
    for table in tables {
        run_one(src, out_dir, table, flags)?;
    }
    Ok(())
}

fn run_one(src: &Safetensors, out_dir: &str, table: &EngramTable, flags: Flags) -> Result<()> {
    let path = format!("{out_dir}/L{:02}.engram", table.layer);
    if flags.skip {
        eprintln!("convert_v41: {path}: --skip-engram, left alone");
        return Ok(());
    }
    ensure_or_write(src, table, &path, flags.write)?;
    if flags.verify {
        verify_rows(src, table, &path)?;
    }
    Ok(())
}

fn ensure_or_write(src: &Safetensors, table: &EngramTable, path: &str, write: bool) -> Result<()> {
    let want = byte_len(table.rows)?;
    let present = std::fs::metadata(path).ok().map(|m| m.len());
    if !write {
        ensure!(
            present == Some(want),
            "{path}: absent or wrong length ({present:?} bytes, expected {want}). \
             --verify-only is read-only by contract and will not create it"
        );
        return Ok(());
    }
    match present {
        Some(len) if len == want => {
            eprintln!("convert_v41: {path} exists ({} rows), reusing", table.rows);
            Ok(())
        }
        Some(len) => bail!(
            "{path}: {len} bytes on disk, expected {want} — a partial write, not a \
             finished table; delete it and re-run"
        ),
        None => write_rows(src, table, path),
    }
}

fn byte_len(rows: u64) -> Result<u64> {
    rows.checked_mul(ROW_BYTES as u64)
        .context("Engram byte length overflows u64")
}

/// The two source arrays of one layer, as row-addressed slices.
pub struct Table<'a> {
    weights: &'a [u8],
    scales: &'a [u8],
    rows: usize,
}

impl<'a> Table<'a> {
    pub fn open(src: &'a Safetensors, table: &EngramTable) -> Result<Self> {
        let base = format!("layers.{}.engram.embed", table.layer);
        let (weights, wshape) = src.typed(&format!("{base}.weight"), Dtype::F8E4M3)?;
        let (scales, sshape) = src.typed(&format!("{base}.scale"), Dtype::F8E8M0)?;
        let rows = usize::try_from(table.rows).context("Engram row count does not fit usize")?;
        ensure!(
            wshape == [rows, HEAD_DIM],
            "{base}.weight: shape {wshape:?}, expected [{rows}, {HEAD_DIM}]"
        );
        ensure!(
            sshape == [rows, SCALE_BYTES],
            "{base}.scale: shape {sshape:?}, expected [{rows}, {SCALE_BYTES}]"
        );
        Ok(Self {
            weights,
            scales,
            rows,
        })
    }

    /// Pack `n` rows starting at `first` into interleaved `ROW_BYTES` rows.
    pub fn pack(&self, first: usize, n: usize, buf: &mut [u8]) {
        for (i, dst) in buf.chunks_exact_mut(ROW_BYTES).take(n).enumerate() {
            let row = first + i;
            dst[..HEAD_DIM].copy_from_slice(&self.weights[row * HEAD_DIM..(row + 1) * HEAD_DIM]);
            dst[HEAD_DIM..]
                .copy_from_slice(&self.scales[row * SCALE_BYTES..(row + 1) * SCALE_BYTES]);
        }
    }
}

fn write_rows(src: &Safetensors, table: &EngramTable, path: &str) -> Result<()> {
    let table = Table::open(src, table)?;
    let part = format!("{path}.{}.part", std::process::id());
    let file = std::fs::File::create(&part).with_context(|| format!("create {part}"))?;
    let mut writer = std::io::BufWriter::new(file);
    let mut buf = vec![0u8; CHUNK_ROWS * ROW_BYTES];
    let mut first = 0usize;
    let mut chunks = 0usize;
    while first < table.rows {
        let n = (table.rows - first).min(CHUNK_ROWS);
        table.pack(first, n, &mut buf);
        writer
            .write_all(&buf[..n * ROW_BYTES])
            .with_context(|| format!("write {part}"))?;
        first += n;
        chunks += 1;
        if chunks.is_multiple_of(REPORT_EVERY) {
            eprintln!("convert_v41: {path}: {first}/{} rows", table.rows);
        }
    }
    writer.flush().with_context(|| format!("flush {part}"))?;
    drop(writer);
    std::fs::rename(&part, path).with_context(|| format!("rename {part} -> {path}"))?;
    eprintln!(
        "convert_v41: wrote {path} ({} rows, {} bytes)",
        table.rows,
        table.rows * ROW_BYTES
    );
    Ok(())
}

fn verify_rows(src: &Safetensors, table: &EngramTable, path: &str) -> Result<()> {
    let table = Table::open(src, table)?;
    let file = std::fs::File::open(path).with_context(|| format!("re-read {path}"))?;
    let len = file.metadata()?.len();
    let want = byte_len(table.rows as u64)?;
    ensure!(len == want, "{path}: {len} bytes on disk, expected {want}");
    let mut disk = vec![0u8; CHUNK_ROWS * ROW_BYTES];
    let mut expect = vec![0u8; CHUNK_ROWS * ROW_BYTES];
    let mut first = 0usize;
    let mut differing = 0usize;
    while first < table.rows {
        let n = (table.rows - first).min(CHUNK_ROWS);
        let bytes = n * ROW_BYTES;
        let offset = (first * ROW_BYTES) as u64;
        std::os::unix::fs::FileExt::read_exact_at(&file, &mut disk[..bytes], offset)
            .with_context(|| format!("{path}: rows {first}..{}", first + n))?;
        table.pack(first, n, &mut expect);
        differing += disk[..bytes]
            .iter()
            .zip(&expect[..bytes])
            .filter(|(a, b)| a != b)
            .count();
        first += n;
    }
    ensure!(
        differing == 0,
        "{path}: {differing} bytes differ from the source — the side file is supposed to be a COPY"
    );
    eprintln!(
        "convert_v41: verified {path} — {} rows, 0 bytes differ",
        table.rows
    );
    Ok(())
}
