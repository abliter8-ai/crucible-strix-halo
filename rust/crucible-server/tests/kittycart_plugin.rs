//! Integration & parity tests for Crucible's native kittyCart plugin (`src/kittycart.rs`).
use crucible_chat::{pyjson, qwen4, Dict, Value};
use crucible_server::cli::argparse::Arg;
use crucible_server::cli::options::parser;
use crucible_server::cli::zero_config::scan_serve_argv;
use crucible_server::conn::{Conn, Headers};
use crucible_server::dict;
use crucible_server::error::Res;
use crucible_server::handler::{Handler, Incoming};
use crucible_server::kittycart::{
    derive_tenant_hex, extract_request_opts, inject_context_into_request, parse_fetch_directive, CONSOLE_HTML,
};
use crucible_server::request::Request;
use crucible_server::sched::backend::{build_job, validate_ready_base, EngineConfig, Shared, SubmitOptions};
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, Job, JobRef, StreamState, Tokenizer};
use crucible_server::wire::Wire;
use std::collections::VecDeque;
use std::fs;
#[cfg(feature = "kittycart")]
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("crucible_kc_test_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct Trace {
    status: Vec<u16>,
    headers: Vec<(String, String)>,
    writes: Vec<String>,
    logs: Vec<String>,
    submissions: Vec<(Vec<i64>, String, Value)>,
}

#[derive(Default)]
struct Recorder(Mutex<Trace>);

impl Log for Recorder {
    fn emit(&self, line: &str) {
        self.0.lock().unwrap().logs.push(line.into());
    }
    fn stderr(&self, line: &str) {
        self.emit(line);
    }
}

struct MemoryConn {
    record: Arc<Recorder>,
    body: Vec<u8>,
}

impl Conn for MemoryConn {
    fn send_response(&mut self, code: u16) {
        self.record.0.lock().unwrap().status.push(code);
    }
    fn send_header(&mut self, name: &str, value: &str) {
        self.record.0.lock().unwrap().headers.push((name.to_string(), value.to_string()));
    }
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        self.record.0.lock().unwrap().writes.push(std::str::from_utf8(bytes).unwrap().into());
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
    }
    fn read_body(&mut self, n: usize) -> Res<Vec<u8>> {
        assert_eq!(n, self.body.len());
        Ok(std::mem::take(&mut self.body))
    }
    fn client_address(&self) -> Option<String> {
        None
    }
    fn log(&self, text: &str) {
        self.record.emit(text);
    }
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

struct Events(Mutex<VecDeque<Value>>);

impl Job for Events {
    fn next_event(&self, _timeout: f64) -> Res<Option<Value>> {
        Ok(self.0.lock().unwrap().pop_front().and_then(|v| (!v.is_null()).then_some(v)))
    }
    fn cancel(&self) {}
}

struct FakeScript {
    record: Arc<Recorder>,
    pieces: Vec<String>,
    ablate: bool,
}

impl Tokenizer for FakeScript {
    fn has(&self, _name: &str) -> bool {
        false
    }
    fn flag(&self, name: &str) -> bool {
        name == "qwen4"
    }
    fn encode(&self, req: &Request) -> Res<Vec<i64>> {
        if !req.is_chat() {
            return Ok(vec![1]);
        }
        Ok(self.render_chat(req)?.bytes().map(i64::from).collect())
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, req: &Request) -> Res<String> {
        let tools = req.render_tools.as_ref().unwrap_or(&req.tools);
        let (messages, tools) =
            qwen4::prepare_chat_inputs(&req.messages, &Value::List(tools.clone()), &req.tool_choice).unwrap();
        Ok(qwen4::Qwen4ChatEncoder::default().render_string(&messages, &tools, &Default::default()).unwrap())
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        Ok(self.pieces[token as usize].clone())
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&i| self.pieces[i as usize].as_str()).collect())
    }
}

impl Backend for FakeScript {
    fn ablate_request(&self) -> bool {
        self.ablate
    }
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let mut config = EngineConfig::default();
        let ready = pyjson::loads(r#"{"event":"ready","context":32768}"#).unwrap();
        validate_ready_base(&mut config, &ready).unwrap();
        config.ablate_request = self.ablate;
        let shared = Shared::new(
            config,
            Arc::new(crucible_server::sched::clock::SystemClock),
            Arc::new(crucible_server::sched::lines::CaptureSink::default()),
        );
        let job = build_job(&shared, ids, request, &SubmitOptions::from_dict(options)).unwrap();
        let payload = Value::Dict((*job.payload).clone());
        let rec = Value::Dict(dict! {"request" => request.to_value(), "options" => options.clone()});
        self.record.0.lock().unwrap().submissions.push((ids.to_vec(), pyjson::dumps(&rec), payload));
        let mut events: VecDeque<Value> = (0..self.pieces.len())
            .map(|i| Value::Dict(dict! {"event" => "token", "id" => i}))
            .collect();
        events.push_back(Value::Dict(dict! {
            "event" => "done",
            "finish_reason" => "stop",
            "prompt_tokens" => ids.len(),
            "completion_tokens" => self.pieces.len(),
            "cached_tokens" => 0i64,
        }));
        Ok(Arc::new(Events(Mutex::new(events))))
    }
}

fn send_http(service: &Service, engine_rec: &Arc<Recorder>, method: &str, path: &str, body_json: Option<&str>) -> Trace {
    let raw = body_json.map(|s| s.as_bytes().to_vec()).unwrap_or_default();
    let headers = if body_json.is_some() {
        vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), raw.len().to_string()),
        ]
    } else {
        vec![]
    };
    let incoming = Incoming {
        command: method.into(),
        path: path.into(),
        headers: Some(Headers::new(headers)),
    };
    let wire = Wire {
        conn: Box::new(MemoryConn { record: engine_rec.clone(), body: raw }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: engine_rec.clone(),
        canary: false,
        extra_headers: vec![],
    };
    Handler::new(service, wire, incoming).dispatch_raising().unwrap();
    let mut guard = engine_rec.0.lock().unwrap();
    std::mem::take(&mut *guard)
}

#[test]
fn cli_parser_and_zero_config_accept_kittycart_flags() {
    let p = parser("crucible-server", "0.50.0", 80);
    let args = p
        .parse_args(&[
            "/ckpt".into(),
            "--kittycart-dir".into(),
            "/tmp/carts".into(),
            "--kittycart-overlay".into(),
            "project:alpha=/tmp/a.ekcart".into(),
            "--kittycart-overlay".into(),
            "user:dev=/tmp/u.ekcart".into(),
            "--kittycart-feel".into(),
            "/tmp/feel.ekcart".into(),
            "--kittycart-mode".into(),
            "hybrid-map+t3".into(),
            "--kittycart-receipt-jsonl".into(),
            "/tmp/rcpt.jsonl".into(),
        ])
        .expect("parse kittycart flags");
    assert_eq!(args.get("kittycart_dir").and_then(Arg::str), Some("/tmp/carts"));
    assert_eq!(args.get("kittycart_mode").and_then(Arg::str), Some("hybrid-map+t3"));
    assert!(matches!(args.get("kittycart_overlay"), Some(Arg::List(v)) if v.len() == 2));

    let argv: Vec<String> = [
        "crucible",
        "--kittycart-dir",
        "/tmp/carts",
        "--kittycart-mode",
        "hybrid-map",
        "/models/nemochonk",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let (filtered, ckpt_idx, _) = scan_serve_argv(&argv);
    assert_eq!(ckpt_idx, Some(5));
    assert_eq!(filtered[5], "/models/nemochonk");
}

#[test]
fn tenant_hex_and_message_injection_helpers() {
    assert_eq!(derive_tenant_hex(""), None);
    assert_eq!(derive_tenant_hex("public"), None);
    let alpha_hex = derive_tenant_hex("scope:project:alpha").expect("hex");
    let beta_hex = derive_tenant_hex("scope:project:beta").expect("hex");
    assert_eq!(alpha_hex.len(), 64);
    assert!(alpha_hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    assert_ne!(alpha_hex, beta_hex);

    let mut raw = pyjson::loads(
        r#"{"messages":[{"role":"system","content":"Keep brief."},{"role":"user","content":"Hi"}],
            "kittycart_scope":"project:alpha","kittycart_mode":"hybrid-map","kittycart_strict":true,"feel_intensity":0.5}"#,
    )
    .unwrap();
    let opts = extract_request_opts(&mut raw, &Headers::default());
    assert_eq!(opts.scope.as_deref(), Some("project:alpha"));
    assert_eq!(opts.mode.as_deref(), Some("hybrid-map"));
    assert!(opts.strict);
    assert_eq!(opts.feel_intensity, Some(0.5));
    assert!(raw.as_dict().unwrap().get("kittycart_scope").is_none());

    let mut req = Request::new("chat", "crucible", 32, 0);
    req.messages = vec![
        Value::Dict(dict! {"role" => "system", "content" => "Caller system prompt."}),
        Value::Dict(dict! {"role" => "user", "content" => "Question"}),
    ];
    inject_context_into_request(&mut req, "<kittycart_verified_reference>\nref\n</kittycart_verified_reference>");
    let sys_content = req.messages[0].get("content").and_then(Value::as_str).unwrap();
    let user_content = req.messages[1].get("content").and_then(Value::as_str).unwrap();
    assert_eq!(sys_content, "Caller system prompt.");
    assert!(user_content.starts_with("<kittycart_verified_reference>"));
    assert!(user_content.ends_with("Question"));

    // Stateless request without leading system still injects a system block at index 0.
    let mut stateless = Request::new("chat", "crucible", 32, 0);
    stateless.messages = vec![Value::Dict(dict! {"role" => "user", "content" => "Standalone question"})];
    inject_context_into_request(&mut stateless, "<kittycart_verified_reference>\nstateless\n</kittycart_verified_reference>");
    assert_eq!(stateless.messages[0].get("role").and_then(Value::as_str), Some("system"));
    assert_eq!(stateless.messages[1].get("content").and_then(Value::as_str), Some("Standalone question"));

    // Two consecutive requests sharing a pinned system message produce identical leading system tokens
    // even when dynamic Type-1 context blocks differ.
    let mut req_a = Request::new("chat", "crucible", 32, 0);
    req_a.messages = vec![
        Value::Dict(dict! {"role" => "system", "content" => "Pinned personal card prefix."}),
        Value::Dict(dict! {"role" => "user", "content" => "First turn question"}),
    ];
    inject_context_into_request(&mut req_a, "<kittycart_verified_reference>\ncard-A\n</kittycart_verified_reference>");
    let mut req_b = Request::new("chat", "crucible", 32, 0);
    req_b.messages = vec![
        Value::Dict(dict! {"role" => "system", "content" => "Pinned personal card prefix."}),
        Value::Dict(dict! {"role" => "user", "content" => "Second turn question"}),
    ];
    inject_context_into_request(&mut req_b, "<kittycart_verified_reference>\ncard-B\n</kittycart_verified_reference>");
    assert_eq!(
        req_a.messages[0].get("content").and_then(Value::as_str),
        req_b.messages[0].get("content").and_then(Value::as_str),
    );
    assert!(req_b.messages[1].get("content").and_then(Value::as_str).unwrap().contains("card-B"));

    assert_eq!(parse_fetch_directive("FETCH: CARD-01, CARD-02"), vec!["CARD-01", "CARD-02"]);
    assert!(CONSOLE_HTML.contains("kittyCart"));
}

#[test]
fn disabled_kittycart_emits_zero_headers_and_no_tenant_payload() {
    let rec = Arc::new(Recorder::default());
    let engine = Arc::new(FakeScript { record: rec.clone(), pieces: vec!["OK".into()], ablate: true });
    let svc = Service::new(engine.clone(), engine, ServiceOptions::default(), None, None, rec.clone());

    let trace = send_http(
        &svc,
        &rec,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"Hello"}],"max_tokens":8,"temperature":0}"#),
    );
    assert_eq!(trace.status, vec![200]);
    assert!(
        !trace.headers.iter().any(|(k, _)| k.to_ascii_lowercase().starts_with("x-kittycart")),
        "unexpected headers: {:?}",
        trace.headers
    );
    let payload = &trace.submissions[0].2;
    assert!(payload.get("tenant").is_none(), "unexpected tenant on disabled stack");

    let caps = send_http(&svc, &rec, "GET", "/v1/kittycart/capabilities", None);
    assert_eq!(caps.status, vec![200]);
    let caps_v = pyjson::loads(&caps.writes[0]).unwrap();
    assert!(matches!(caps_v.get("enabled"), Some(Value::Bool(false))));
}

#[cfg(feature = "kittycart")]
mod ffi_tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use sha2::{Digest, Sha256};
    use std::ffi::{CStr, CString};
    use std::io::Write as _;
    use std::os::raw::c_char;

    extern "C" {
        fn kc_tokenize_lexical_json(text_utf8: *const c_char) -> *mut c_char;
        fn kc_string_free(ptr: *mut c_char);
    }

    fn tokenize_lexical(text: &str) -> Vec<u32> {
        let c = CString::new(text).unwrap();
        let ptr = unsafe { kc_tokenize_lexical_json(c.as_ptr()) };
        let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
        unsafe { kc_string_free(ptr) };
        let Value::List(list) = pyjson::loads(&s).unwrap() else { panic!("expected list") };
        list.iter().filter_map(|v| match v { Value::Int(i) => Some(*i as u32), _ => None }).collect()
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn pack_key(order: u32, t0: u32, t1: u32, t2: u32, t3: u32) -> (u32, u64) {
        let bpt = 23u32;
        let (a, b, c, d) = match order {
            1 => (u128::from(t0), 0, 0, 0),
            2 => (u128::from(t0), u128::from(t1), 0, 0),
            _ => (u128::from(t0), u128::from(t1), u128::from(t2), u128::from(t3)),
        };
        let packed = a | (b << bpt) | (c << (2 * bpt)) | (d << (3 * bpt)) | (u128::from(order & 0xF) << (4 * bpt));
        ((packed >> 64) as u32, packed as u64)
    }

    struct TestRec<'a> {
        id: &'a str,
        title: &'a str,
        doc: &'a str,
        anchors: &'a [&'a str],
        scope: &'a str,
        subsystem_id: Option<&'a str>,
    }

    fn write_test_ekcart(
        out: &Path,
        knowledge_id: &str,
        slug: &str,
        records: &[TestRec<'_>],
        map: Option<(&str, &str, &[&str])>,
    ) {
        const SECTOR: usize = 4096;
        let mut postings: Vec<(u32, u64, u16, u16, u32)> = Vec::new();
        let mut anchor_vocab = Vec::new();
        let mut rec_meta = Vec::new();
        let mut rag_chunks: Vec<u8> = Vec::new();
        let mut cur_sec = 0u64;

        for (r_idx, rec) in records.iter().enumerate() {
            for &anchor in rec.anchors {
                anchor_vocab.push(Value::str(anchor));
                let toks = tokenize_lexical(anchor);
                if !toks.is_empty() && toks.len() <= 3 {
                    let (t0, t1, t2) = (toks[0], *toks.get(1).unwrap_or(&0), *toks.get(2).unwrap_or(&0));
                    let (hi, lo) = pack_key(toks.len() as u32, t0, t1, t2, 0);
                    postings.push((hi, lo, r_idx as u16, 1280, 0x01 | 0x08));
                }
            }
            let body = format!("[{} — {}]\n{}", rec.id, rec.title, rec.doc);
            let raw = body.as_bytes();
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(raw).unwrap();
            let comp = enc.finish().unwrap();
            let mut entry = Vec::new();
            entry.extend_from_slice(b"EKRAG001");
            entry.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            entry.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            entry.extend_from_slice(&crc32(raw).to_le_bytes());
            entry.extend_from_slice(&comp);
            let n_sec = entry.len().div_ceil(SECTOR);
            entry.resize(n_sec * SECTOR, 0);
            rag_chunks.extend_from_slice(&entry);

            let mut facets = dict! {"scope" => rec.scope};
            if let Some(sub) = rec.subsystem_id {
                facets.insert("subsystem_id".into(), Value::str(sub));
            }
            rec_meta.push(Value::Dict(dict! {
                "record_index" => r_idx as i64,
                "id" => rec.id,
                "title" => rec.title,
                "sector_offset" => cur_sec as i64,
                "sector_count" => n_sec as i64,
                "raw_bytes" => raw.len() as i64,
                "compressed" => true,
                "facets" => Value::Dict(facets),
            }));
            cur_sec += n_sec as u64;
        }
        postings.sort_by_key(|p| (p.0, p.1, p.2));
        let mut index_bytes = Vec::with_capacity(postings.len() * 24);
        for (hi, lo, rid, idf, flags) in &postings {
            index_bytes.extend_from_slice(&hi.to_le_bytes());
            index_bytes.extend_from_slice(&lo.to_le_bytes());
            index_bytes.extend_from_slice(&rid.to_le_bytes());
            index_bytes.extend_from_slice(&idf.to_le_bytes());
            index_bytes.extend_from_slice(&flags.to_le_bytes());
            index_bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        }
        let sha_hex = |b: &[u8]| -> String {
            use std::fmt::Write as _;
            let mut s = String::new();
            for byte in Sha256::digest(b) {
                let _ = write!(s, "{byte:02x}");
            }
            s
        };
        let idx_aligned_len = index_bytes.len().div_ceil(SECTOR).max(1) * SECTOR;
        let rag_aligned_len = rag_chunks.len().div_ceil(SECTOR).max(1) * SECTOR;
        let mut idx_padded = index_bytes.clone();
        idx_padded.resize(idx_aligned_len, 0);
        let mut rag_padded = rag_chunks.clone();
        rag_padded.resize(rag_aligned_len, 0);

        let sub_maps = match map {
            Some((mid, mtext, cids)) => vec![Value::Dict(dict! {
                "map_id" => mid,
                "cartridge_slug" => slug,
                "title" => mid,
                "map_text" => mtext,
                "card_ids" => Value::List(cids.iter().map(|s| Value::str(*s)).collect()),
                "anti_gist_clean" => true,
                "est_tokens" => 64i64,
            })],
            None => vec![],
        };

        let make_manifest = |m_secs: usize| -> Vec<u8> {
            let idx_off = (SECTOR * (1 + m_secs)) as i64;
            let rag_off = idx_off + idx_aligned_len as i64;
            let manifest = dict! {
                "container_format" => "EKCART02",
                "container_version" => 2i64,
                "sector_size" => SECTOR as i64,
                "created_at_utc" => "2026-12-23T00:00:00Z",
                "knowledge" => dict! {
                    "knowledge_id" => knowledge_id,
                    "slug" => slug,
                    "revision" => "1.0.0",
                    "revision_seq" => 1i64,
                    "validity" => dict! {"valid_from" => "2026-12-23"}
                },
                "subsystem_maps" => Value::List(sub_maps.clone()),
                "targets" => Value::List(vec![Value::Dict(dict! {
                    "target_id" => "facts-rag-canonical",
                    "cartridge_type" => "facts-rag",
                    "payload_profile" => "exact_text_rag_v1",
                    "tokenizer" => dict! {"family" => "canonical_lexical_v1", "vocab_size" => 8388608i64, "bits_per_token" => 23i64},
                    "router_config" => dict! {
                        "tau_activate" => 3.2f64,
                        "max_router_window_tokens" => 256i64,
                        "postings_count" => postings.len() as i64,
                        "has_specialist_flag" => true,
                        "anchor_vocab" => Value::List(anchor_vocab.clone()),
                    },
                    "sections" => dict! {
                        "index" => dict! {"byte_offset" => idx_off, "raw_bytes" => index_bytes.len() as i64, "aligned_bytes" => idx_aligned_len as i64, "sha256" => sha_hex(&index_bytes)},
                        "rag_records" => dict! {"byte_offset" => rag_off, "raw_bytes" => rag_chunks.len() as i64, "aligned_bytes" => rag_aligned_len as i64, "sha256" => sha_hex(&rag_chunks)},
                    },
                    "records_meta" => Value::List(rec_meta.clone()),
                })]),
            };
            pyjson::dumps(&Value::Dict(manifest)).into_bytes()
        };

        let m1 = make_manifest(1);
        let m_secs = m1.len().div_ceil(SECTOR).max(1);
        let m_bytes = if m_secs == 1 { m1 } else { make_manifest(m_secs) };
        let m_aligned_len = m_secs * SECTOR;
        let mut m_padded = m_bytes.clone();
        m_padded.resize(m_aligned_len, 0);

        let total = (SECTOR + m_aligned_len + idx_aligned_len + rag_aligned_len) as u64;
        let mut sb = vec![0u8; SECTOR];
        sb[0..8].copy_from_slice(b"EKCART02");
        sb[8..12].copy_from_slice(&2u32.to_le_bytes());
        sb[12..16].copy_from_slice(&(SECTOR as u32).to_le_bytes());
        sb[16..24].copy_from_slice(&(SECTOR as u64).to_le_bytes());
        sb[24..32].copy_from_slice(&(m_bytes.len() as u64).to_le_bytes());
        sb[32..36].copy_from_slice(&crc32(&m_bytes).to_le_bytes());
        sb[36..44].copy_from_slice(&total.to_le_bytes());

        let mut file_bytes = Vec::with_capacity(total as usize);
        file_bytes.extend_from_slice(&sb);
        file_bytes.extend_from_slice(&m_padded);
        file_bytes.extend_from_slice(&idx_padded);
        file_bytes.extend_from_slice(&rag_padded);
        fs::write(out, file_bytes).unwrap();
    }

    fn hdr_value<'a>(headers: &'a [(String, String)], key: &str) -> Option<&'a str> {
        headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| v.as_str())
    }

    #[test]
    fn enabled_crucible_plugin_isolates_scopes_gates_ablate_and_serves_console() {
        let s = Scratch::new("ffi");
        let carts_dir = s.0.join("carts");
        fs::create_dir_all(&carts_dir).unwrap();
        let pub_cart = carts_dir.join("engineKitty.ekcart");
        write_test_ekcart(
            &pub_cart,
            "kittycart.engine",
            "engineKitty",
            &[TestRec {
                id: "ENG-01",
                title: "Halogen prewarm policy",
                doc: "Set HALOGEN_NGRAM_PREWARM=0 on 128G UMA when paired with an eGPU.",
                anchors: &["HALOGEN_NGRAM_PREWARM", "halogen prewarm"],
                scope: "public",
                subsystem_id: Some("sub-halogen"),
            }],
            Some(("map-eng-halogen", "Halogen map -> ENG-01 HALOGEN_NGRAM_PREWARM", &["ENG-01"])),
        );

        let alpha_ov = s.0.join("alpha.ekcart");
        write_test_ekcart(
            &alpha_ov,
            "overlay.alpha",
            "alpha",
            &[TestRec {
                id: "ALPHA-01",
                title: "Alpha internal port",
                doc: "ALPHA_CANARY_TOKEN_8921 runs strictly on port 19401.",
                anchors: &["ALPHA-01", "ALPHA_CANARY_TOKEN"],
                scope: "project:alpha",
                subsystem_id: None,
            }],
            None,
        );

        let beta_ov = s.0.join("beta.ekcart");
        write_test_ekcart(
            &beta_ov,
            "overlay.beta",
            "beta",
            &[TestRec {
                id: "BETA-01",
                title: "Beta internal port",
                doc: "BETA_CANARY_TOKEN_4419 runs strictly on port 19402.",
                anchors: &["BETA-01", "ALPHA_CANARY_TOKEN"],
                scope: "project:beta",
                subsystem_id: None,
            }],
            None,
        );

        let feel_cart = s.0.join("architectKitty.ekcart");
        write_test_ekcart(
            &feel_cart,
            "kittycart.architect",
            "architectKitty",
            &[TestRec {
                id: "ARC-01",
                title: "State impact first",
                doc: "Preferred: quote exact measured metrics. Rejected: vague guessing.",
                anchors: &[],
                scope: "public",
                subsystem_id: None,
            }],
            None,
        );

        let rec = Arc::new(Recorder::default());
        let engine = Arc::new(FakeScript { record: rec.clone(), pieces: vec!["Done".into()], ablate: true });
        let mut opt = ServiceOptions::default();
        opt.kittycart.dir = Some(carts_dir.to_string_lossy().into_owned());
        opt.kittycart.overlays = vec![
            format!("project:alpha={}", alpha_ov.display()),
            format!("project:beta={}", beta_ov.display()),
        ];
        opt.kittycart.feel = Some(feel_cart.to_string_lossy().into_owned());
        opt.kittycart.mode = "hybrid-map+t3".into();

        let svc = Service::try_new(engine.clone(), engine, opt, None, None, rec.clone()).expect("open stack");

        // 1. Capabilities + console endpoints
        let caps_tr = send_http(&svc, &rec, "GET", "/v1/kittycart/capabilities", None);
        assert_eq!(caps_tr.status, vec![200]);
        let caps_v = pyjson::loads(&caps_tr.writes[0]).unwrap();
        assert!(matches!(caps_v.get("enabled"), Some(Value::Bool(true))));
        let cap_obj = caps_v.get("capabilities").unwrap();
        assert_eq!(cap_obj.get("engine_id").and_then(Value::as_str), Some("crucible"));
        assert_eq!(cap_obj.get("position_mode").and_then(Value::as_str), Some("nope"));

        let con_tr = send_http(&svc, &rec, "GET", "/console", None);
        assert_eq!(con_tr.status, vec![200]);
        assert!(con_tr.writes[0].contains("kittyCart"));

        // 2. In-domain query: public tenant omitted + caller system prompt preserved + ablate enabled
        let t_dom = send_http(
            &svc,
            &rec,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"system","content":"Keep concise."},{"role":"user","content":"What should HALOGEN_NGRAM_PREWARM be set to?"}],"max_tokens":16}"#),
        );
        assert_eq!(t_dom.status, vec![200]);
        assert_eq!(hdr_value(&t_dom.headers, "X-KittyCart-Feel-Active"), Some("true"));
        assert_eq!(hdr_value(&t_dom.headers, "X-KittyCart-Map-Id"), Some("map-eng-halogen"));
        let rcpt_dom = hdr_value(&t_dom.headers, "X-KittyCart-Receipt-Id").unwrap().to_string();
        let sub_dom = &t_dom.submissions[0];
        let prompt_str: String = sub_dom.0.iter().map(|&b| b as u8 as char).collect();
        let sys_toks: Vec<i64> = "Keep concise.".bytes().map(i64::from).collect();
        assert!(sub_dom.0.windows(sys_toks.len()).any(|w| w == sys_toks.as_slice()));
        assert!(prompt_str.contains("Keep concise."));
        assert!(prompt_str.contains("HALOGEN_NGRAM_PREWARM=0"));
        assert!(sub_dom.0.starts_with(&sub_dom.0[..sys_toks.len().min(sub_dom.0.len())]));
        assert!(sub_dom.2.get("tenant").is_none(), "public request must omit tenant");
        assert!(matches!(sub_dom.2.get("ablate"), Some(Value::Int(1))));

        // 3. OFF-01 off-domain gates ablate OFF cleanly
        let t_off = send_http(
            &svc,
            &rec,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"What is the capital of Portugal?"}],"max_tokens":16}"#),
        );
        assert_eq!(t_off.status, vec![200]);
        assert_eq!(hdr_value(&t_off.headers, "X-KittyCart-Feel-Active"), Some("false"));
        assert_eq!(hdr_value(&t_off.headers, "X-KittyCart-Feel-Gated-Off"), Some("true"));
        assert!(t_off.submissions[0].2.get("ablate").is_none());

        // 4. Strict scope isolation (`project:alpha` vs `project:beta` StateTenant)
        let t_a = send_http(
            &svc,
            &rec,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"kittycart_scope":"project:alpha","messages":[{"role":"user","content":"Check ALPHA_CANARY_TOKEN"}],"max_tokens":16}"#),
        );
        assert_eq!(hdr_value(&t_a.headers, "X-KittyCart-Scope"), Some("project:alpha"));
        let ten_a = t_a.submissions[0].2.get("tenant").and_then(Value::as_str).unwrap().to_string();
        assert_eq!(ten_a.len(), 64);
        let prompt_a: String = t_a.submissions[0].0.iter().map(|&b| b as u8 as char).collect();
        assert!(prompt_a.contains("ALPHA_CANARY_TOKEN_8921"));
        assert!(!prompt_a.contains("BETA_CANARY_TOKEN_4419"));

        let t_b = send_http(
            &svc,
            &rec,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"kittycart_scope":"project:beta","messages":[{"role":"user","content":"Check ALPHA_CANARY_TOKEN"}],"max_tokens":16}"#),
        );
        let ten_b = t_b.submissions[0].2.get("tenant").and_then(Value::as_str).unwrap().to_string();
        assert_eq!(ten_b.len(), 64);
        assert_ne!(ten_a, ten_b);
        let prompt_b: String = t_b.submissions[0].0.iter().map(|&b| b as u8 as char).collect();
        assert!(prompt_b.contains("BETA_CANARY_TOKEN_4419"));
        assert!(!prompt_b.contains("ALPHA_CANARY_TOKEN_8921"));
        assert_ne!(hdr_value(&t_b.headers, "X-KittyCart-Scope-Filtered"), Some("0"));

        // 5. Receipts + export-regression endpoints
        let rcpts = send_http(&svc, &rec, "GET", "/v1/kittycart/receipts?scope=project:alpha", None);
        assert_eq!(rcpts.status, vec![200]);
        let arr = pyjson::loads(&rcpts.writes[0]).unwrap();
        let list = arr.as_list().unwrap();
        assert!(!list.is_empty());
        assert!(list
            .iter()
            .all(|r| matches!(r.get("scope").and_then(Value::as_str), Some("public" | "project:alpha"))));
        assert!(list
            .iter()
            .any(|r| r.get("scope").and_then(Value::as_str) == Some("project:alpha")));

        let exp = send_http(&svc, &rec, "POST", &format!("/v1/kittycart/export-regression/{rcpt_dom}"), Some("{}"));
        assert_eq!(exp.status, vec![200]);
        let exp_v = pyjson::loads(&exp.writes[0]).unwrap();
        assert_eq!(exp_v.get("schema").and_then(Value::as_str), Some("kittycart-regression-v1"));
        assert_eq!(exp_v.get("origin").and_then(Value::as_str), Some("delivery_receipt_unverified"));
        assert!(matches!(exp_v.get("verified_for_learning"), Some(Value::Bool(false))));
        assert_eq!(exp_v.get("expected_map").and_then(Value::as_str), Some("map-eng-halogen"));

        let hist = send_http(&svc, &rec, "GET", "/v1/kittycart/history?scope=project:alpha", None);
        assert_eq!(hist.status, vec![200]);
        let hist_v = pyjson::loads(&hist.writes[0]).unwrap();
        assert_eq!(hist_v.get("scope").and_then(Value::as_str), Some("project:alpha"));

        let ldg = send_http(&svc, &rec, "GET", "/v1/kittycart/ledger?scope=project:alpha", None);
        assert_eq!(ldg.status, vec![200]);
        let ldg_v = pyjson::loads(&ldg.writes[0]).unwrap();
        assert_eq!(ldg_v.get("scope").and_then(Value::as_str), Some("project:alpha"));
        assert!(!ldg_v.get("events").and_then(Value::as_list).unwrap().is_empty());

        let mr = send_http(&svc, &rec, "GET", "/v1/kittycart/morning-review?scope=project:alpha", None);
        assert_eq!(mr.status, vec![200]);
        let mr_v = pyjson::loads(&mr.writes[0]).unwrap();
        assert_eq!(mr_v.get("schema").and_then(Value::as_str), Some("kittycart-morning-review-v1"));
        assert_eq!(mr_v.get("scope").and_then(Value::as_str), Some("project:alpha"));
        assert!(matches!(mr_v.get("read_only"), Some(Value::Bool(true))));
        assert!(matches!(mr_v.get("zero_promotions_valid"), Some(Value::Bool(true))));
    }
}
