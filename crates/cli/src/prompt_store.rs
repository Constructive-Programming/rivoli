//! `--prompt-store`: served prompts' engine states in Postgres, so a restarted server (an
//! llama-swap eviction, an install) resumes a conversation instead of prefilling it again.
//! The engine decides what a state is ([`rivoli_engine::prompt_store`]); this file decides
//! where it lives and how a prompt finds it.
//!
//! **One table, shared by every model.** A row is the state after exactly `n_tokens` tokens
//! whose sha256 is `prefix_hash`, under `model_key`. The key hashes everything that decides
//! the state's bits: this binary (kernels change bits between builds, and P4 forbids a stored
//! state from changing text), the model's and the drafter's weights identity
//! ([`weights_identity`]), and the layout version. So two models, or two builds of one, never
//! read each other's rows.
//! Eviction is least-recently-used per `model_name` (the artifact directory's name), which
//! also clears an old build's rows once its successor has stored `keep` of its own.
//!
//! **Finding a prompt's longest stored prefix** takes two queries: the candidate lengths and
//! hashes for this model (an index range on the primary key, at most `keep` rows, no state
//! bytes read), then the one matching row's state. The prompt's prefix hashes at the
//! candidate lengths come from one incremental pass over its tokens.
//!
//! **Failure never fails a request.** A lookup error is a miss and a write error drops that
//! state, both logged; the connection is reopened on the next use. Writes run on their own
//! thread with a one-slot queue, so a large upload never delays a reply, and a state offered
//! while the previous one is still uploading is dropped rather than queued without bound.
//!
//! `postgres` (sync, over `tokio-postgres`) is the dependency: the engine thread blocks on
//! its lookup by design, since the alternative to waiting for it is a prefill measured in
//! minutes. `NoTls`: the server is cluster-internal, reached over the LAN.

use anyhow::{Context, Result};
use postgres::{Client, NoTls};
use rivoli_engine::prompt_store::{PromptStore, VERSION};
use sha2::{Digest, Sha256};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS prompt_state (
    model_key   bytea       NOT NULL,
    n_tokens    integer     NOT NULL,
    prefix_hash bytea       NOT NULL,
    model_name  text        NOT NULL,
    state       bytea       NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    used_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (model_key, n_tokens, prefix_hash)
);
-- f32 rows do not compress; skip pglz and store the state out of line as is.
ALTER TABLE prompt_state ALTER COLUMN state SET STORAGE EXTERNAL;
CREATE INDEX IF NOT EXISTS prompt_state_lru ON prompt_state (model_name, used_at);
";

/// Which rows are this run's, and how many of them to keep.
#[derive(Clone)]
pub struct Model {
    key: Vec<u8>,
    name: String,
    keep: i64,
}

impl Model {
    /// The model `model_dir` with the drafter `drafter_dir`, served by this binary.
    pub fn new(model_dir: &str, drafter_dir: Option<&str>, keep: i64) -> Result<Self> {
        let mut h = Sha256::new();
        h.update(format!("rivoli prompt state v{VERSION}\0"));
        let exe = std::env::current_exe().context("locating this binary")?;
        h.update(std::fs::read(&exe).with_context(|| format!("reading {}", exe.display()))?);
        for dir in std::iter::once(model_dir).chain(drafter_dir) {
            h.update(weights_identity(dir)?);
        }
        let name = std::path::Path::new(model_dir)
            .file_name()
            .map_or_else(|| model_dir.into(), |n| n.to_string_lossy().into_owned());
        Ok(Self {
            key: h.finalize().to_vec(),
            name,
            keep,
        })
    }
}

/// What names a directory's weights: a converted artifact's `manifest.json`, or an upstream
/// snapshot's `REVISION` (the commit it was downloaded at). Not the snapshot's `config.json`:
/// 1017's and 1214's are byte-identical, and so are their indexes' names and sizes, so a key
/// built from either would hand one revision's stored states to the other. Only a MISSING
/// file falls through to the next; any other read error is refused, not skipped.
fn weights_identity(dir: &str) -> Result<Vec<u8>> {
    let dir = std::path::Path::new(dir);
    for name in ["manifest.json", "REVISION"] {
        let path = dir.join(name);
        match std::fs::read(&path) {
            Ok(bytes) => return Ok(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }
    anyhow::bail!(
        "{}: neither manifest.json nor REVISION names these weights, and the prompt store keys \
         stored states by them",
        dir.display()
    )
}

/// The Postgres-backed store.
pub struct PgStore {
    url: String,
    client: Option<Client>,
    model: Model,
    writer: SyncSender<Put>,
}

/// One state on its way to the table.
struct Put {
    n: i32,
    hash: Vec<u8>,
    state: Vec<u8>,
}

impl PgStore {
    /// Open the store whose URL `url_file` holds (a file, so the password is in neither the
    /// command line nor the environment). An unreachable server is logged and retried on
    /// first use; an unreadable file is a startup error, because it is a configuration one.
    pub fn open(url_file: &str, model: Model) -> Result<Self> {
        let url = std::fs::read_to_string(url_file)
            .with_context(|| format!("reading the prompt store URL from {url_file}"))?
            .trim()
            .to_owned();
        let client = connect(&url)
            .inspect_err(|e| tracing::warn!("prompt store: {e:#}; retrying on first use"))
            .ok();
        let (writer, rx) = sync_channel(1);
        let (w_url, w_model) = (url.clone(), model.clone());
        std::thread::Builder::new()
            .name("prompt-store".into())
            .spawn(move || write_loop(&w_url, &w_model, rx))
            .context("starting the prompt store's writer")?;
        tracing::info!("prompt store: model {} keeps {}", model.name, model.keep);
        Ok(Self {
            url,
            client,
            model,
            writer,
        })
    }

    fn try_fetch(&mut self, prompt: &[u32], min: usize) -> Result<Option<(usize, Vec<u8>)>> {
        let client = live(&mut self.client, &self.url)?;
        let key = &self.model.key;
        let (lo, hi) = (i32::try_from(min)?, i32::try_from(prompt.len())?);
        let rows = client.query(
            "SELECT n_tokens, prefix_hash FROM prompt_state \
             WHERE model_key = $1 AND n_tokens > $2 AND n_tokens <= $3",
            &[key, &lo, &hi],
        )?;
        let cands = rows
            .iter()
            .map(|r| Ok((usize::try_from(r.get::<_, i32>(0))?, r.get(1))))
            .collect::<Result<Vec<(usize, Vec<u8>)>>>()?;
        let Some(n) = longest_stored(prompt, &cands) else {
            return Ok(None);
        };
        let row = client.query_opt(
            "UPDATE prompt_state SET used_at = now() \
             WHERE model_key = $1 AND n_tokens = $2 AND prefix_hash = $3 RETURNING state",
            &[key, &i32::try_from(n)?, &prefix_hash(&prompt[..n])],
        )?;
        Ok(row.map(|r| (n, r.get(0))))
    }
}

impl PromptStore for PgStore {
    fn fetch(&mut self, prompt: &[u32], min: usize) -> Option<(usize, Vec<u8>)> {
        self.try_fetch(prompt, min)
            .inspect_err(|e| {
                tracing::warn!("prompt store: lookup failed, prefilling: {e:#}");
                self.client = None;
            })
            .ok()
            .flatten()
    }

    fn put(&mut self, ids: &[u32], state: Vec<u8>) {
        let Ok(n) = i32::try_from(ids.len()) else {
            return;
        };
        let put = Put {
            n,
            hash: prefix_hash(ids),
            state,
        };
        match self.writer.try_send(put) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                tracing::warn!("prompt store: still writing the last state; dropped {n} tokens")
            }
            Err(TrySendError::Disconnected(_)) => {
                tracing::warn!("prompt store: the writer has stopped; dropped {n} tokens")
            }
        }
    }
}

fn connect(url: &str) -> Result<Client> {
    let mut c = Client::connect(url, NoTls).context("connecting to the prompt store")?;
    c.batch_execute(SCHEMA)
        .context("creating the prompt store table")?;
    Ok(c)
}

/// The open connection, reopened if the last use dropped it.
fn live<'a>(client: &'a mut Option<Client>, url: &str) -> Result<&'a mut Client> {
    if client.is_none() {
        *client = Some(connect(url)?);
    }
    client
        .as_mut()
        .context("the prompt store connection vanished")
}

fn write_loop(url: &str, model: &Model, rx: Receiver<Put>) {
    let mut client = None;
    for put in rx {
        let wall = std::time::Instant::now();
        match write(&mut client, url, model, &put) {
            Ok(()) => tracing::info!(
                "prompt store: kept {} tokens ({:.1} MB) in {:.1} s",
                put.n,
                put.state.len() as f64 / 1e6,
                wall.elapsed().as_secs_f64()
            ),
            Err(e) => {
                tracing::warn!("prompt store: dropped {} tokens: {e:#}", put.n);
                client = None;
            }
        }
    }
}

/// Insert `put` (or only refresh its recency when an identical state is already stored),
/// then trim this model's rows to the newest `keep`.
fn write(client: &mut Option<Client>, url: &str, model: &Model, put: &Put) -> Result<()> {
    let c = live(client, url)?;
    let pk: [&(dyn postgres::types::ToSql + Sync); 3] = [&model.key, &put.n, &put.hash];
    let fresh = c.execute(
        "UPDATE prompt_state SET used_at = now() \
         WHERE model_key = $1 AND n_tokens = $2 AND prefix_hash = $3",
        &pk,
    )? == 0;
    if fresh {
        c.execute(
            "INSERT INTO prompt_state (model_key, n_tokens, prefix_hash, model_name, state) \
             VALUES ($1, $2, $3, $4, $5) ON CONFLICT DO NOTHING",
            &[&model.key, &put.n, &put.hash, &model.name, &put.state],
        )?;
    }
    c.execute(
        "DELETE FROM prompt_state WHERE model_name = $1 \
         AND (model_key, n_tokens, prefix_hash) NOT IN ( \
             SELECT model_key, n_tokens, prefix_hash FROM prompt_state \
             WHERE model_name = $1 ORDER BY used_at DESC LIMIT $2)",
        &[&model.name, &model.keep],
    )?;
    Ok(())
}

/// sha256 of the tokens' little-endian bytes.
fn prefix_hash(ids: &[u32]) -> Vec<u8> {
    let mut h = Sha256::new();
    for id in ids {
        h.update(id.to_le_bytes());
    }
    h.finalize().to_vec()
}

/// The longest candidate `(length, hash)` that is a prefix of `prompt`, by one incremental
/// pass: the running hash is cloned and finished at each candidate length.
fn longest_stored(prompt: &[u32], cands: &[(usize, Vec<u8>)]) -> Option<usize> {
    let mut lens: Vec<usize> = cands.iter().map(|c| c.0).collect();
    lens.sort_unstable();
    lens.dedup();
    let mut h = Sha256::new();
    let mut fed = 0;
    let mut best = None;
    for n in lens.into_iter().filter(|&n| n <= prompt.len()) {
        for id in &prompt[fed..n] {
            h.update(id.to_le_bytes());
        }
        fed = n;
        let at = h.clone().finalize();
        if cands.iter().any(|c| c.0 == n && c.1[..] == at[..]) {
            best = Some(n);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom
    use super::{longest_stored, prefix_hash, weights_identity};

    /// A manifest names an artifact, a REVISION a snapshot, neither is refused — and a
    /// manifest that exists but cannot be read is refused rather than skipped to REVISION.
    #[test]
    fn weights_are_named_by_manifest_else_revision_else_refused() {
        let d = std::env::temp_dir().join(format!("rivoli-ws-id-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let at = d.to_str().unwrap();
        assert!(weights_identity(at).is_err(), "an unnamed directory passed");
        std::fs::write(d.join("REVISION"), "1589ebaa").unwrap();
        assert_eq!(weights_identity(at).unwrap(), b"1589ebaa");
        std::fs::create_dir(d.join("manifest.json")).unwrap();
        assert!(
            weights_identity(at).is_err(),
            "an unreadable manifest fell through"
        );
        std::fs::remove_dir(d.join("manifest.json")).unwrap();
        std::fs::write(d.join("manifest.json"), "{}").unwrap();
        assert_eq!(weights_identity(at).unwrap(), b"{}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_longest_matching_prefix_wins() {
        let p = [5, 6, 7, 8, 9];
        let cands = vec![
            (2, prefix_hash(&[5, 6])),
            (4, prefix_hash(&[5, 6, 7, 8])),
            (3, prefix_hash(&[5, 6, 1])),
            (5, prefix_hash(&[5, 6, 7, 8, 0])),
        ];
        assert_eq!(longest_stored(&p, &cands), Some(4));
    }

    #[test]
    fn the_whole_prompt_can_match() {
        assert_eq!(
            longest_stored(&[1, 2], &[(2, prefix_hash(&[1, 2]))]),
            Some(2)
        );
    }

    #[test]
    fn no_match_and_too_long_are_misses() {
        assert_eq!(longest_stored(&[1, 2], &[(1, prefix_hash(&[9]))]), None);
        assert_eq!(
            longest_stored(&[1, 2], &[(3, prefix_hash(&[1, 2, 3]))]),
            None
        );
        assert_eq!(longest_stored(&[1, 2], &[]), None);
    }
}
