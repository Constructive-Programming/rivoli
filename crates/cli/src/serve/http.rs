//! HTTP/1.1 on the wire: read one request, write one length-delimited response or one SSE
//! stream. No routing and no JSON vocabulary — those are [`super`] and [`super::oai`].
//!
//! Everything here is generic over `BufRead`/`Write` rather than taking a `TcpStream`,
//! which is what lets the request reader be tested against a byte slice with no socket and
//! no device. That is the whole reason this half is a separate file.

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::io::{BufRead, Read, Write};

/// The most bytes one request may take, headers included. A prompt that fills a 1M-token context
/// is about 5 MB of text, so this refuses only a broken or hostile client.
const MAX_REQUEST: u64 = 64 << 20;

#[derive(Debug, PartialEq)]
pub struct Req {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

/// Read one HTTP/1.1 request. `Ok(None)` is a clean EOF — a proxy probing the port.
///
/// Content-Length or chunked. Chunked is not optional: ollama-router re-sends bodies
/// chunked and llama-swap forwards that framing, so a length-only reader saw an empty
/// body and answered every routed request 400 (measured 2026-12-09). Either framing
/// fails on a short read rather than serving a truncated prompt.
pub fn read_req<R: BufRead>(r: &mut R) -> Result<Option<Req>> {
    // Past the cap the stream reads as ended, so no header line or run of chunks can grow memory
    // without limit; `read_n` names the cap for the one case that declares its size.
    let r = &mut r.take(MAX_REQUEST);
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    // Strip any query string: `/v1/models?limit=1` is the same route.
    let path = parts
        .next()
        .unwrap_or_default()
        .split('?')
        .next()
        .unwrap_or_default()
        .to_string();
    ensure!(
        !method.is_empty() && !path.is_empty(),
        "malformed request line {line:?}"
    );
    let body = match framing(r)? {
        Framing::Length(len) => read_n(r, len)?,
        Framing::Chunked => read_chunked(r)?,
    };
    Ok(Some(Req { method, path, body }))
}

enum Framing {
    Length(usize),
    Chunked,
}

fn read_n<R: BufRead>(r: &mut R, n: usize) -> Result<Vec<u8>> {
    // Before the allocation: the client chose `n`.
    ensure!(
        n as u64 <= MAX_REQUEST,
        "request body of {n} bytes is over the {MAX_REQUEST}-byte limit"
    );
    let mut body = vec![0u8; n];
    r.read_exact(&mut body).context("short request body")?;
    Ok(body)
}

/// RFC 9112 §7.1: hex size lines (extensions after `;` ignored), each chunk followed by
/// CRLF, a zero-size chunk, then trailer lines up to a blank one (discarded).
fn read_chunked<R: BufRead>(r: &mut R) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    loop {
        let mut line = String::new();
        ensure!(r.read_line(&mut line)? > 0, "chunked body ended early");
        let size = line.split(';').next().unwrap_or_default().trim();
        let size = usize::from_str_radix(size, 16).context("bad chunk size")?;
        if size == 0 {
            while !next_line(r)?.is_empty() {}
            return Ok(body);
        }
        body.extend(read_n(r, size)?);
        ensure!(next_line(r)?.is_empty(), "chunk not followed by CRLF");
    }
}

/// One header-block line with its line ending stripped; EOF is an error here because
/// every caller is inside a block that must end with a blank line.
fn next_line<R: BufRead>(r: &mut R) -> Result<String> {
    let mut h = String::new();
    ensure!(
        r.read_line(&mut h)? > 0,
        "request ended inside a header block"
    );
    Ok(h.trim_end().to_string())
}

/// Drain the header block and return how the body is framed (empty when neither header).
///
/// Split out from [`read_req`] so the loop's one interesting decision — which header
/// matters and how it is spelled — is not buried between the request line and the body
/// read. Header names are case-insensitive and clients disagree about the spelling.
/// Chunked wins over a Content-Length, as RFC 9112 §6.3 requires.
fn framing<R: BufRead>(r: &mut R) -> Result<Framing> {
    let (mut len, mut chunked) = (0usize, false);
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 {
            break;
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        let Some((name, v)) = h.split_once(':') else {
            continue;
        };
        if name.eq_ignore_ascii_case("content-length") {
            len = v.trim().parse().context("Content-Length is not a number")?;
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            chunked = v.to_ascii_lowercase().contains("chunked");
        }
    }
    Ok(if chunked {
        Framing::Chunked
    } else {
        Framing::Length(len)
    })
}

/// One whole JSON response: status line, `Content-Length`, `Connection: close`, body.
/// Length-delimited rather than chunked, which is what makes the keep-alive state
/// machine unnecessary (see the module header in [`super`]).
pub fn send_json(w: &mut impl Write, status: u16, body: &Value) -> Result<()> {
    let body = serde_json::to_vec(body)?;
    write!(
        w,
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n",
        reason_phrase(status),
        body.len(),
    )?;
    write_flush(w, &body)
}

/// Write and flush in one step. Everything this server emits is flushed at the point it
/// is produced — one request per connection, so there is no later write to piggyback on,
/// and an unflushed SSE frame is a token that did not stream.
fn write_flush(w: &mut impl Write, bytes: &[u8]) -> Result<()> {
    w.write_all(bytes)?;
    Ok(w.flush()?)
}

/// The SSE preamble — 200 + `text/event-stream`, flushed before the first chunk so the
/// client can start rendering while the first token is still ~a second away.
pub fn sse_head(w: &mut impl Write) -> Result<()> {
    write_flush(
        w,
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
          Connection: close\r\n\r\n",
    )
}

/// One `data:` event. Returns the write error rather than logging it — the caller
/// reads a failure here as the client having hung up and stops the decode.
pub fn sse(w: &mut impl Write, v: &Value) -> Result<()> {
    write!(w, "data: {}\n\n", serde_json::to_string(v)?)?;
    w.flush()?; // per event: an unflushed token is a token that did not stream
    Ok(())
}

/// The terminator every SSE consumer waits for before it stops reading.
pub fn sse_done(w: &mut impl Write) -> Result<()> {
    write_flush(w, b"data: [DONE]\n\n")
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // a test harness that cannot parse its own fixture should panic
mod tests {
    use super::*;
    use std::io::BufReader;

    fn req(bytes: &str) -> Option<Req> {
        read_req(&mut BufReader::new(bytes.as_bytes())).unwrap()
    }

    #[test]
    fn reads_a_post_with_a_body() {
        let r = req(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 7\r\n\r\n{\"a\":1}",
        )
        .unwrap();
        assert_eq!(r.method, "POST");
        assert_eq!(r.path, "/v1/chat/completions");
        assert_eq!(r.body, b"{\"a\":1}");
    }

    #[test]
    fn header_case_and_query_string_do_not_change_the_route() {
        let r = req("GET /v1/models?limit=1 HTTP/1.1\r\ncontent-length: 0\r\n\r\n").unwrap();
        assert_eq!(r.path, "/v1/models");
        assert!(r.body.is_empty());
    }

    /// ollama-router forwards a chunked body and llama-swap passes the framing through
    /// (measured 2026-12-09: the same body 200s with Content-Length and 400s chunked).
    /// Two chunks, a chunk extension, and a trailer: the parts a lazy reader gets wrong.
    #[test]
    fn reads_a_chunked_body() {
        let r = req(
            "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\
             3;x=y\r\n{\"a\r\n4\r\n\":1}\r\n0\r\nX-T: 1\r\n\r\n",
        )
        .unwrap();
        assert_eq!(r.body, b"{\"a\":1}");
    }

    #[test]
    fn a_truncated_chunk_fails_rather_than_serving_a_truncated_prompt() {
        let r = read_req(&mut BufReader::new(
            "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n9\r\n{\"a\":1}".as_bytes(),
        ));
        assert!(r.is_err());
    }

    #[test]
    fn clean_eof_is_not_an_error() {
        assert_eq!(req(""), None);
    }

    #[test]
    fn a_short_body_fails_rather_than_serving_a_truncated_prompt() {
        // Content-Length lies: 99 promised, 7 delivered. Reading what arrived would
        // silently answer a conversation the client did not send.
        assert!(
            read_req(&mut BufReader::new(
                "POST /x HTTP/1.1\r\nContent-Length: 99\r\n\r\n{\"a\":1}".as_bytes()
            ))
            .is_err()
        );
    }

    /// A declared size is only a claim. `usize::MAX` used to panic the server and 1 TiB could
    /// abort it, in either framing, before a single body byte had arrived.
    #[test]
    fn an_oversized_declared_length_is_refused_before_it_is_allocated() {
        for size in [u64::MAX, 1 << 40, MAX_REQUEST + 1] {
            for framing in [
                format!("Content-Length: {size}\r\n\r\n"),
                format!("Transfer-Encoding: chunked\r\n\r\n{size:x}\r\n"),
            ] {
                let raw = format!("POST /x HTTP/1.1\r\n{framing}{{}}");
                let e = read_req(&mut raw.as_bytes()).unwrap_err().to_string();
                assert!(e.contains("over the"), "{framing:?} gave {e:?}");
            }
        }
    }

    /// Chunks that are each small enough still add up, so the cap is on the whole request.
    #[test]
    fn a_request_that_never_ends_stops_at_the_cap() {
        let head = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        let chunk = [b"100000\r\n".as_slice(), &vec![b'a'; 1 << 20], b"\r\n"].concat();
        let chunks = (MAX_REQUEST >> 20) as usize + 1;
        let raw = [head.as_slice(), &chunk.repeat(chunks), b"0\r\n\r\n"].concat();
        assert!(read_req(&mut raw.as_slice()).is_err());
    }

    /// The deviceless smoke of the response half: a client parses the framing, so the
    /// framing is part of the contract, not an implementation detail. A `Content-Length`
    /// that disagreed with the body is the one failure here a client reports as a hang.
    #[test]
    fn a_json_response_is_length_delimited_and_closes_the_connection() {
        let mut out: Vec<u8> = Vec::new();
        send_json(&mut out, 400, &serde_json::json!({"a": 1})).unwrap();
        let text = String::from_utf8(out).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{head}");
        assert!(head.contains("Connection: close"), "{head}");
        assert!(
            head.contains(&format!("Content-Length: {}", body.len())),
            "declared length disagrees with the {} body bytes:\n{head}",
            body.len()
        );
        assert_eq!(body, "{\"a\":1}");
    }

    /// SSE frames are `data: <json>\n\n` and nothing else — a client splits on the blank
    /// line, so a stray `\r` or a missing terminator strands the last token.
    #[test]
    fn sse_frames_are_blank_line_terminated_and_end_with_done() {
        let mut out: Vec<u8> = Vec::new();
        sse(&mut out, &serde_json::json!({"delta": "hi"})).unwrap();
        sse_done(&mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "data: {\"delta\":\"hi\"}\n\ndata: [DONE]\n\n"
        );
    }
}
