//! Native Crucible (`crucible-server`) plugin for kittyCart v2 (`libkittycart_ffi.a`).
//!
//! When `--kittycart-dir` / `--kittycart-overlay` is omitted, `Service::kittycart()` stays `None`
//! with zero runtime overhead, zero `X-KittyCart-*` response headers, and no `tenant` payload field.
#[cfg(feature = "kittycart")]
use crate::pyval::{as_int, dumps_ascii};
use crate::pyval::{as_f64, get_str};
use crate::request::Request;
use crate::{dict, Dict, Value};
#[cfg(feature = "kittycart")]
use crucible_chat::pyjson;
use sha2::{Digest, Sha256};
#[cfg(feature = "kittycart")]
use std::collections::BTreeSet;
#[cfg(feature = "kittycart")]
use std::path::PathBuf;
#[cfg(feature = "kittycart")]
use std::time::{SystemTime, UNIX_EPOCH};

pub const CONSOLE_HTML: &str = include_str!("../assets/kittyCart-Console.html");
pub const DEFAULT_MODE: &str = "hybrid-map";
pub const FETCH_PREFIX: &str = "FETCH:";
pub const BODY_OPTION_KEYS: [&str; 6] = [
    "kittycart_scope",
    "kittycart_mode",
    "kittycart_strict",
    "feel_intensity",
    "kittycart_task_id",
    "kittycart_session_id",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KittyCartConfig {
    pub dir: Option<String>,
    pub overlays: Vec<String>,
    pub feel: Option<String>,
    pub mode: String,
    pub receipt_jsonl: Option<String>,
    pub lock_scope: Option<String>,
    pub overlay_state_dir: Option<String>,
    pub ledger_dir: Option<String>,
}

impl Default for KittyCartConfig {
    fn default() -> Self {
        Self {
            dir: None,
            overlays: Vec::new(),
            feel: None,
            mode: DEFAULT_MODE.to_owned(),
            receipt_jsonl: None,
            lock_scope: None,
            overlay_state_dir: None,
            ledger_dir: None,
        }
    }
}

impl KittyCartConfig {
    pub fn is_enabled(&self) -> bool {
        self.dir.as_deref().is_some_and(|s| !s.trim().is_empty()) || !self.overlays.is_empty()
    }
}

#[derive(Clone, Debug, Default)]
pub struct KittyCartRequestOpts {
    pub scope: Option<String>,
    pub mode: Option<String>,
    pub strict: bool,
    pub feel_intensity: Option<f32>,
    pub explicit_ablate: bool,
    pub task_id: Option<String>,
    pub session_id: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RouteOutcome {
    pub raw: Dict,
    pub receipt_id: String,
    pub triggered: bool,
    pub mode: String,
    pub effective_mode: String,
    pub route_mode: String,
    pub scope: String,
    pub tenant_key: String,
    pub tenant_hex: Option<String>,
    pub overlay_generation: i64,
    pub revocation_epoch: i64,
    pub revision: String,
    pub map_id: Option<String>,
    pub needs_guided_lookup: bool,
    pub hit_ids: Vec<String>,
    pub primary_slug: Option<String>,
    pub card_versions: Vec<(String, String)>,
    pub cartridges: Vec<String>,
    pub private_overlay_hits: i64,
    pub scope_filtered_count: i64,
    pub feel_active: bool,
    pub feel_gated_off: bool,
    pub feel_tier: String,
    pub system_prefix_block: String,
    pub turn_context_block: String,
    pub context_block: String,
    pub router_us: f64,
    pub io_us: f64,
}

impl RouteOutcome {
    pub fn headers(&self) -> Vec<(String, String)> {
        let mut h = vec![
            ("X-KittyCart-Receipt-Id".to_owned(), self.receipt_id.clone()),
            ("X-KittyCart-Mode".to_owned(), self.mode.clone()),
            ("X-KittyCart-Effective-Mode".to_owned(), self.effective_mode.clone()),
            ("X-KittyCart-Scope".to_owned(), self.scope.clone()),
            ("X-KittyCart-Tenant-Key".to_owned(), self.tenant_key.clone()),
            ("X-KittyCart-Overlay-Gen".to_owned(), self.overlay_generation.to_string()),
            ("X-KittyCart-Revocation-Epoch".to_owned(), self.revocation_epoch.to_string()),
            (
                "X-KittyCart-Feel-Active".to_owned(),
                if self.feel_active { "true" } else { "false" }.to_owned(),
            ),
            (
                "X-KittyCart-Feel-Gated-Off".to_owned(),
                if self.feel_gated_off { "true" } else { "false" }.to_owned(),
            ),
            ("X-KittyCart-Scope-Filtered".to_owned(), self.scope_filtered_count.to_string()),
        ];
        if let Some(mid) = &self.map_id {
            h.push(("X-KittyCart-Map-Id".to_owned(), mid.clone()));
            h.push(("X-KittyCart-Map".to_owned(), mid.clone()));
            h.push(("X-KittyCart-Maps".to_owned(), mid.clone()));
        }
        if !self.hit_ids.is_empty() {
            h.push(("X-KittyCart-Hits".to_owned(), self.hit_ids.join(",")));
        }
        if !self.cartridges.is_empty() {
            h.push(("X-KittyCart-Cartridges".to_owned(), self.cartridges.join(",")));
        }
        h
    }
}

/// Derive a 64-char lowercase SHA-256 hex `tenant` key for Crucible's `StateTenant` / PrefixCache
/// when `tenant_key` identifies a private tenant scope (`scope:...`). Public traffic returns `None`
/// so stock `payload_tests` invariants and shared public prefix reuse stay untouched.
pub fn derive_tenant_hex(tenant_key: &str) -> Option<String> {
    let trimmed = tenant_key.trim();
    if trimmed.is_empty() || trimmed == "public" {
        return None;
    }
    let digest = Sha256::digest(trimmed.as_bytes());
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    Some(hex)
}

/// Strip kittyCart-specific extension fields from an incoming JSON body before strict OpenAI/Anthropic/
/// Responses validators reject unknown fields, returning extracted options plus explicit-ablation tracking.
pub fn extract_request_opts(body: &mut Value, headers: &crate::conn::Headers) -> KittyCartRequestOpts {
    let mut opts = KittyCartRequestOpts::default();
    if let Value::Dict(d) = body {
        if let Some(v) = d.shift_remove("kittycart_scope") {
            if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                opts.scope = Some(s.to_owned());
            }
        }
        if let Some(v) = d.shift_remove("kittycart_mode") {
            if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                opts.mode = Some(s.to_owned());
            }
        }
        if let Some(v) = d.shift_remove("kittycart_strict") {
            opts.strict = v.truthy();
        }
        if let Some(v) = d.shift_remove("feel_intensity") {
            if let Some(f) = as_f64(Some(&v)) {
                if f.is_finite() {
                    opts.feel_intensity = Some(f as f32);
                }
            }
        }
        if let Some(v) = d.shift_remove("kittycart_task_id") {
            if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                opts.task_id = Some(s.to_owned());
            }
        }
        if let Some(v) = d.shift_remove("kittycart_session_id") {
            if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                opts.session_id = Some(s.to_owned());
            }
        }
        let ablate_explicit = d.get(crate::ablation::REQUEST_FIELD).is_some_and(|v| !v.is_null());
        let extra_ablate = d
            .get("extra_body")
            .and_then(Value::as_dict)
            .and_then(|eb| eb.get(crate::ablation::REQUEST_FIELD))
            .is_some_and(|v| !v.is_null());
        let ablated_model = d
            .get("model")
            .and_then(Value::as_str)
            .is_some_and(|m| m.ends_with(crate::ablation::ABLATED_SUFFIX) || m.ends_with("-ablit"));
        opts.explicit_ablate = ablate_explicit || extra_ablate || ablated_model;
    }
    if opts.scope.is_none() {
        opts.scope = headers
            .get("X-KittyCart-Scope")
            .or_else(|| headers.get("X-Tenant-Scope"))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }
    if opts.mode.is_none() {
        opts.mode = headers
            .get("X-KittyCart-Mode")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }
    if opts.task_id.is_none() {
        opts.task_id = headers
            .get("X-KittyCart-Task-Id")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }
    if opts.session_id.is_none() {
        opts.session_id = headers
            .get("X-KittyCart-Session-Id")
            .or_else(|| headers.get("X-Session-Id"))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }
    opts
}

pub fn extract_user_prompt_text(messages: &[Value]) -> String {
    for msg in messages.iter().rev() {
        let Some(d) = msg.as_dict() else { continue };
        if d.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        match d.get("content") {
            Some(Value::Str(s)) => return s.clone(),
            Some(Value::List(parts)) => {
                let mut texts = Vec::new();
                for p in parts {
                    if let Some(pd) = p.as_dict() {
                        let kind = pd.get("type").and_then(Value::as_str);
                        if matches!(kind, None | Some("text") | Some("input_text")) {
                            if let Some(t) = pd.get("text").and_then(Value::as_str) {
                                texts.push(t);
                            }
                        }
                    }
                }
                if !texts.is_empty() {
                    return texts.join(" ");
                }
            }
            _ => {}
        }
    }
    String::new()
}

pub fn is_strict_chat_request(request: &Request, api_body: &Value) -> bool {
    if request.constraint.is_some() {
        return true;
    }
    if let Value::Dict(tc) = &request.tool_choice {
        if !tc.is_empty() {
            return true;
        }
    } else if request.tool_choice.as_str() == Some("required") {
        return true;
    }
    if let Some(d) = api_body.as_dict() {
        if let Some(rf) = d.get("response_format").and_then(Value::as_dict) {
            if matches!(rf.get("type").and_then(Value::as_str), Some("json_object" | "json_schema")) {
                return true;
            }
        }
    }
    false
}

fn strip_prior_turn_tags(text: &str) -> String {
    if !text.contains("<kittycart_") {
        return text.to_owned();
    }
    let mut cleaned = text.to_owned();
    for tag in [
        "kittycart_verified_reference",
        "kittycart_private_overlay",
        "kittycart_active_feel",
        "kittycart_fetched_cards",
        "kittycart_guided_lookup",
    ] {
        let open_pat = format!("<{tag}");
        let close_pat = format!("</{tag}>");
        loop {
            let lower = cleaned.to_ascii_lowercase();
            let Some(start) = lower.find(&open_pat) else {
                break;
            };
            let Some(end_rel) = lower[start..].find(&close_pat) else {
                break;
            };
            let mut end = start + end_rel + close_pat.len();
            if tag == "kittycart_verified_reference" {
                let tail = cleaned[end..].trim_start_matches(['\r', '\n', ' ']);
                if let Some(rest) = tail.strip_prefix(
                    "The top matching Type-1 records from any subsystem map above are already attached inside <kittycart_verified_reference>",
                ) {
                    if let Some(dot_end) = rest.find("explicitly provided in the request.") {
                        end += cleaned[end..].len() - rest.len()
                            + dot_end
                            + "explicitly provided in the request.".len();
                    }
                }
            }
            cleaned.replace_range(start..end, "");
        }
    }
    cleaned.trim_start_matches(['\r', '\n']).to_owned()
}

/// Engine-agnostic split-turn injector for Crucible:
/// - Appends immutable `system_prefix_block` (Type-2 Map / Personal prefix) AFTER caller's system prompt
///   so `[Caller System + Map]` KV blocks survive across different questions in the same domain.
/// - Prepends volatile `turn_context_block` (Type-1 cards / Type-3 feel / private overlay) onto the active
///   `user` turn and strips echoed volatile tags from prior turns.
pub fn inject_split_context_into_request(
    request: &mut Request,
    system_prefix_block: &str,
    turn_context_block: &str,
    legacy_context_block: &str,
) {
    let sys_blk = system_prefix_block.trim();
    let turn_blk = turn_context_block.trim();
    if sys_blk.is_empty() && turn_blk.is_empty() {
        inject_context_into_request(request, legacy_context_block);
        return;
    }
    if request.kind == "completion" {
        let combined = match (sys_blk.is_empty(), turn_blk.is_empty()) {
            (false, false) => format!("{sys_blk}\n\n{turn_blk}"),
            (false, true) => sys_blk.to_owned(),
            (true, false) => turn_blk.to_owned(),
            (true, true) => return,
        };
        if let Value::Str(existing) = &request.prompt {
            request.prompt = Value::Str(format!("{combined}\n\n{existing}"));
        }
        return;
    }
    let last_user_idx = request.messages.iter().rposition(|msg| {
        matches!(msg, Value::Dict(d) if d.get("role").and_then(Value::as_str) == Some("user"))
    });
    if let Some(lu) = last_user_idx {
        for msg in request.messages.iter_mut().take(lu) {
            if let Value::Dict(d) = msg {
                if d.get("role").and_then(Value::as_str) == Some("user") {
                    if let Some(Value::Str(s)) = d.get_mut("content") {
                        if s.contains("<kittycart_") {
                            *s = strip_prior_turn_tags(s);
                        }
                    }
                }
            }
        }
    }
    if !sys_blk.is_empty() {
        let first_is_system = matches!(
            request.messages.first(),
            Some(Value::Dict(first)) if first.get("role").and_then(Value::as_str) == Some("system")
        );
        if first_is_system {
            if let Some(Value::Dict(first)) = request.messages.first_mut() {
                match first.get_mut("content") {
                    Some(Value::Str(s)) => {
                        if !s.contains(sys_blk) {
                            if s.trim().is_empty() {
                                *s = sys_blk.to_owned();
                            } else {
                                let sep = if s.ends_with('\n') { "" } else { "\n\n" };
                                s.push_str(sep);
                                s.push_str(sys_blk);
                            }
                        }
                    }
                    Some(Value::List(parts)) => {
                        parts.push(Value::Dict(dict! {
                            "type" => "text",
                            "text" => format!("\n\n{sys_blk}"),
                        }));
                    }
                    _ => {
                        first.insert("content".into(), Value::str(sys_blk));
                    }
                }
            }
        } else {
            request.messages.insert(
                0,
                Value::Dict(dict! {
                    "role" => "system",
                    "content" => sys_blk,
                }),
            );
        }
    }
    if !turn_blk.is_empty() {
        if let Some(last_user) = request.messages.iter_mut().rev().find_map(|msg| match msg {
            Value::Dict(d) if d.get("role").and_then(Value::as_str) == Some("user") => Some(d),
            _ => None,
        }) {
            match last_user.get_mut("content") {
                Some(Value::Str(s)) => {
                    let clean = strip_prior_turn_tags(s);
                    *s = if clean.is_empty() {
                        turn_blk.to_owned()
                    } else {
                        format!("{turn_blk}\n\n{clean}")
                    };
                }
                Some(Value::List(parts)) => {
                    parts.insert(
                        0,
                        Value::Dict(dict! {
                            "type" => "text",
                            "text" => format!("{turn_blk}\n\n"),
                        }),
                    );
                }
                _ => {
                    last_user.insert("content".into(), Value::str(turn_blk));
                }
            }
        } else {
            inject_context_into_request(request, turn_blk);
        }
    }
}

/// Inject `[Type 2 Map] + [Public Type 1] + [<kittycart_private_overlay>]` without mutating any
/// caller-provided leading `system` prompt so shared leading system/tool KV prefix checkpoints survive.
pub fn inject_context_into_request(request: &mut Request, context_block: &str) {
    if context_block.trim().is_empty() {
        return;
    }
    if request.kind == "completion" {
        if let Value::Str(existing) = &request.prompt {
            request.prompt = Value::Str(format!("{context_block}\n\n{existing}"));
        }
        return;
    }
    let has_leading_system = matches!(
        request.messages.first(),
        Some(Value::Dict(first)) if first.get("role").and_then(Value::as_str) == Some("system")
    );
    if has_leading_system {
        if let Some(last_user) = request.messages.iter_mut().rev().find_map(|msg| match msg {
            Value::Dict(d) if d.get("role").and_then(Value::as_str) == Some("user") => Some(d),
            _ => None,
        }) {
            match last_user.get_mut("content") {
                Some(Value::Str(s)) => {
                    if s.is_empty() {
                        *s = context_block.to_owned();
                    } else {
                        *s = format!("{context_block}\n\n{s}");
                    }
                }
                Some(Value::List(parts)) => {
                    parts.insert(
                        0,
                        Value::Dict(dict! {
                            "type" => "text",
                            "text" => format!("{context_block}\n\n"),
                        }),
                    );
                }
                _ => {
                    last_user.insert("content".into(), Value::str(context_block));
                }
            }
            return;
        }
        if let Some(Value::Dict(first)) = request.messages.first_mut() {
            match first.get_mut("content") {
                Some(Value::Str(s)) if !s.is_empty() => {
                    let sep = if s.ends_with('\n') { "" } else { "\n\n" };
                    s.push_str(sep);
                    s.push_str(context_block);
                }
                Some(Value::List(parts)) => {
                    parts.push(Value::Dict(dict! {
                        "type" => "text",
                        "text" => format!("\n\n{context_block}"),
                    }));
                }
                _ => {
                    first.insert("content".into(), Value::str(context_block));
                }
            }
            return;
        }
    }
    request.messages.insert(
        0,
        Value::Dict(dict! {
            "role" => "system",
            "content" => context_block,
        }),
    );
}

/// Parse Beat-1 `FETCH: ID1, ID2` guided lookup directives emitted by the model.
pub fn parse_fetch_directive(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    for line in trimmed.lines().take(3) {
        let l = line.trim();
        let Some(rest) = l.strip_prefix(FETCH_PREFIX) else {
            continue;
        };
        let mut ids = Vec::new();
        for tok in rest.split([',', ' ', '\t']) {
            let clean = tok.trim().trim_matches(|c: char| matches!(c, '[' | ']' | '"' | '\''));
            if !clean.is_empty() && clean.len() <= 64 {
                ids.push(clean.to_owned());
                if ids.len() == 2 {
                    break;
                }
            }
        }
        if !ids.is_empty() {
            return ids;
        }
    }
    Vec::new()
}

pub fn format_fetched_cards_block(cards: &[Value]) -> String {
    if cards.is_empty() {
        return String::new();
    }
    let mut parts = Vec::with_capacity(cards.len());
    for card in cards {
        let id = card.get("record_id").and_then(Value::as_str).unwrap_or("card");
        let date = card.get("snapshot_date").and_then(Value::as_str).unwrap_or("");
        let text = card.get("text").and_then(Value::as_str).unwrap_or("");
        let tag = if !date.is_empty() { format!("[verified: {date}] ") } else { String::new() };
        parts.push(format!("### {id}\n{tag}{text}"));
    }
    format!(
        "<kittycart_fetched_cards>\n{}\n</kittycart_fetched_cards>\nNow answer directly using the fetched cards above.",
        parts.join("\n---\n")
    )
}

pub fn expand_overlay_args(overlays: &[String]) -> String {
    overlays
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(feature = "kittycart")]
fn expand_dir_spec(spec: &str) -> String {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let p = PathBuf::from(trimmed);
        if p.is_dir() {
            if let Ok(rd) = std::fs::read_dir(&p) {
                let mut files: Vec<PathBuf> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|ep| {
                        ep.extension().and_then(|e| e.to_str()) == Some("ekcart")
                            && !ep
                                .file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with("architectKitty"))
                    })
                    .collect();
                files.sort();
                for f in files {
                    out.push(f.to_string_lossy().into_owned());
                }
            }
        } else {
            out.push(trimmed.to_owned());
        }
    }
    out.join(",")
}

#[cfg(feature = "kittycart")]
fn parse_outcome(val: Value) -> Result<RouteOutcome, String> {
    let Value::Dict(raw) = val else {
        return Err("kittyCart route JSON was not an object".into());
    };
    let d_val = Value::Dict(raw.clone());
    let receipt_id = get_str(&d_val, "receipt_id").unwrap_or_default().to_owned();
    let triggered = d_val.get("triggered").is_some_and(Value::truthy);
    let mode = get_str(&d_val, "mode").unwrap_or(DEFAULT_MODE).to_owned();
    let effective_mode = get_str(&d_val, "effective_mode").unwrap_or(&mode).to_owned();
    let route_mode = get_str(&d_val, "route_mode").unwrap_or("none").to_owned();
    let scope = get_str(&d_val, "scope").unwrap_or("public").to_owned();
    let tenant_key = get_str(&d_val, "tenant_key").unwrap_or("public").to_owned();
    let tenant_hex = derive_tenant_hex(&tenant_key);
    let overlay_generation = as_int(d_val.get("overlay_generation")).unwrap_or(0);
    let revocation_epoch = as_int(d_val.get("revocation_epoch")).unwrap_or(0);
    let revision = get_str(&d_val, "revision").unwrap_or_default().to_owned();
    let map_id = get_str(&d_val, "map_id").map(str::to_owned);
    let needs_guided_lookup = d_val.get("needs_guided_lookup").is_some_and(Value::truthy);
    let mut hit_ids = Vec::new();
    let mut primary_slug: Option<String> = None;
    let mut card_versions = Vec::new();
    let mut cart_set = BTreeSet::new();
    if let Some(Value::List(hits)) = d_val.get("hits") {
        for h in hits {
            if primary_slug.is_none() {
                primary_slug = h.get("slug").and_then(Value::as_str).map(str::to_owned);
            }
            if let Some(id) = h.get("record_id").and_then(Value::as_str) {
                hit_ids.push(id.to_owned());
                if let Some(ver) = h.get("fact_version").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    card_versions.push((id.to_owned(), ver.to_owned()));
                }
            }
            if let Some(c) = h.get("cartridge").and_then(Value::as_str) {
                cart_set.insert(c.to_owned());
            }
        }
    }
    let private_overlay_hits = as_int(d_val.get("private_overlay_hits")).unwrap_or(0);
    let scope_filtered_count = as_int(d_val.get("scope_filtered_count")).unwrap_or(0);
    let feel_active = d_val.get("feel_active").is_some_and(Value::truthy);
    let feel_gated_off = d_val.get("feel_gated_off").is_some_and(Value::truthy);
    let feel_tier = get_str(&d_val, "feel_tier").unwrap_or("off").to_owned();
    let system_prefix_block = get_str(&d_val, "system_prefix_block").unwrap_or_default().to_owned();
    let turn_context_block = get_str(&d_val, "turn_context_block").unwrap_or_default().to_owned();
    let context_block = get_str(&d_val, "context_block").unwrap_or_default().to_owned();
    let router_us = as_f64(d_val.get("router_microseconds")).unwrap_or(0.0);
    let io_us = as_f64(d_val.get("io_microseconds")).unwrap_or(0.0);
    Ok(RouteOutcome {
        raw,
        receipt_id,
        triggered,
        mode,
        effective_mode,
        route_mode,
        scope,
        tenant_key,
        tenant_hex,
        overlay_generation,
        revocation_epoch,
        revision,
        map_id,
        needs_guided_lookup,
        hit_ids,
        primary_slug,
        card_versions,
        cartridges: cart_set.into_iter().collect(),
        private_overlay_hits,
        scope_filtered_count,
        feel_active,
        feel_gated_off,
        feel_tier,
        system_prefix_block,
        turn_context_block,
        context_block,
        router_us,
        io_us,
    })
}

#[cfg(feature = "kittycart")]
fn unix_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}

#[cfg(feature = "kittycart")]
mod imp {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_float, c_int};
    use std::ptr;

    mod ffi {
        use super::*;
        pub enum KcStackHandle {}
        extern "C" {
            pub fn kc_stack_open_v3(
                cartridges_dir_or_csv: *const c_char,
                overlays_csv: *const c_char,
                feel_path: *const c_char,
                feel_intensity: c_float,
                ekkv_path: *const c_char,
                default_mode: *const c_char,
                top_m_total: u32,
                engine_id: *const c_char,
                receipt_jsonl: *const c_char,
                lock_scope: *const c_char,
                overlay_state_dir: *const c_char,
                ledger_dir: *const c_char,
            ) -> *mut KcStackHandle;
            pub fn kc_stack_close(handle: *mut KcStackHandle);
            pub fn kc_stack_route_json(
                handle: *mut KcStackHandle,
                prompt_utf8: *const c_char,
                mode_override: *const c_char,
                scope_override: *const c_char,
                oracle_cards_csv: *const c_char,
                top_m_override: u32,
                strict_request: c_int,
                feel_intensity_override: c_float,
            ) -> *mut c_char;
            pub fn kc_stack_fetch_cards_json(
                handle: *mut KcStackHandle,
                card_ids_csv: *const c_char,
                scope_override: *const c_char,
            ) -> *mut c_char;
            pub fn kc_stack_fetch_cards_preferred_json(
                handle: *mut KcStackHandle,
                card_ids_csv: *const c_char,
                scope_override: *const c_char,
                preferred_slug: *const c_char,
            ) -> *mut c_char;
            pub fn kc_stack_record_receipt_json(
                handle: *mut KcStackHandle,
                receipt_json_utf8: *const c_char,
            ) -> c_int;
            pub fn kc_stack_get_receipt_scoped_json(
                handle: *const KcStackHandle,
                receipt_id: *const c_char,
                scope_override: *const c_char,
            ) -> *mut c_char;
            pub fn kc_stack_info_json(handle: *mut KcStackHandle) -> *mut c_char;
            pub fn kc_stack_capabilities_json(handle: *mut KcStackHandle) -> *mut c_char;
            pub fn kc_stack_recent_receipts_json(
                handle: *mut KcStackHandle,
                limit: u32,
                scope_filter: *const c_char,
            ) -> *mut c_char;
            pub fn kc_stack_maps_json(handle: *mut KcStackHandle) -> *mut c_char;
            pub fn kc_stack_history_json(
                handle: *const KcStackHandle,
                scope_override: *const c_char,
                record_id: *const c_char,
            ) -> *mut c_char;
            pub fn kc_stack_ledger_json(
                handle: *const KcStackHandle,
                scope_override: *const c_char,
                limit: u32,
            ) -> *mut c_char;
            pub fn kc_stack_morning_review_json(
                handle: *const KcStackHandle,
                scope_override: *const c_char,
            ) -> *mut c_char;
            pub fn kc_string_free(ptr: *mut c_char);
        }
    }

    pub struct KittyCartHandle {
        raw: *mut ffi::KcStackHandle,
        pub config: KittyCartConfig,
    }

    // CartridgeStack in kittycart-core only holds immutable Arc readers/maps and Mutex-guarded ReceiptStore.
    unsafe impl Send for KittyCartHandle {}
    unsafe impl Sync for KittyCartHandle {}

    impl Drop for KittyCartHandle {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { ffi::kc_stack_close(self.raw) };
                self.raw = ptr::null_mut();
            }
        }
    }

    unsafe fn take_c_json(ptr: *mut c_char) -> Result<Option<Value>, String> {
        if ptr.is_null() {
            return Ok(None);
        }
        let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        ffi::kc_string_free(ptr);
        if s.trim().is_empty() {
            return Ok(None);
        }
        pyjson::loads(&s).map(Some).map_err(|e| format!("kittyCart FFI JSON parse error: {e}"))
    }

    fn opt_cstr(s: Option<&str>) -> Result<Option<CString>, String> {
        match s.map(str::trim).filter(|x| !x.is_empty()) {
            Some(v) => CString::new(v).map(Some).map_err(|_| "embedded NUL in kittyCart string".into()),
            None => Ok(None),
        }
    }

    impl KittyCartHandle {
        pub fn open(config: &KittyCartConfig) -> Result<Self, String> {
            let carts_spec = config
                .dir
                .as_deref()
                .map(expand_dir_spec)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| expand_overlay_args(&config.overlays));
            let carts_c = CString::new(carts_spec.as_str()).map_err(|_| "invalid kittycart-dir".to_owned())?;
            let overlays_joined = expand_overlay_args(&config.overlays);
            let overlays_c = opt_cstr(Some(&overlays_joined))?;
            let feel_c = opt_cstr(config.feel.as_deref())?;
            let mode_s = if config.mode.trim().is_empty() { DEFAULT_MODE } else { config.mode.trim() };
            let mode_c = CString::new(mode_s).map_err(|_| "invalid kittycart-mode".to_owned())?;
            let eid_c = CString::new("crucible").unwrap();
            let rcpt_c = opt_cstr(config.receipt_jsonl.as_deref())?;
            let env_lock = std::env::var("KITTYCART_LOCK_SCOPE").ok();
            let lock_c = opt_cstr(config.lock_scope.as_deref().or(env_lock.as_deref()))?;
            let env_ov = std::env::var("KITTYCART_OVERLAY_STATE_DIR").ok();
            let ov_c = opt_cstr(config.overlay_state_dir.as_deref().or(env_ov.as_deref()))?;
            let env_led = std::env::var("KITTYCART_LEDGER_DIR").ok();
            let led_c = opt_cstr(config.ledger_dir.as_deref().or(env_led.as_deref()))?;

            let handle = unsafe {
                ffi::kc_stack_open_v3(
                    carts_c.as_ptr(),
                    overlays_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                    feel_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                    1.0,
                    ptr::null(),
                    mode_c.as_ptr(),
                    0,
                    eid_c.as_ptr(),
                    rcpt_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                    lock_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                    ov_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                    led_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                )
            };
            if handle.is_null() {
                return Err(format!(
                    "Failed to open kittyCart stack (dir={:?}, overlays={:?}, feel={:?})",
                    config.dir, config.overlays, config.feel
                ));
            }
            Ok(Self { raw: handle, config: config.clone() })
        }

        pub fn route(
            &self,
            prompt: &str,
            mode_override: Option<&str>,
            scope_override: Option<&str>,
            strict_request: bool,
            feel_intensity: Option<f32>,
        ) -> Result<RouteOutcome, String> {
            let prompt_c = CString::new(prompt.replace('\0', " ")).unwrap_or_default();
            let mode_c = opt_cstr(mode_override)?;
            let scope_c = opt_cstr(scope_override.or(Some("public")))?;
            let ptr = unsafe {
                ffi::kc_stack_route_json(
                    self.raw,
                    prompt_c.as_ptr(),
                    mode_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                    scope_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                    ptr::null(),
                    0,
                    i32::from(strict_request),
                    feel_intensity.unwrap_or(-1.0),
                )
            };
            let val = unsafe { take_c_json(ptr)? }.ok_or_else(|| "kc_stack_route_json returned null".to_owned())?;
            parse_outcome(val)
        }

        pub fn fetch_cards(&self, ids: &[String], scope: &str) -> Result<Vec<Value>, String> {
            self.fetch_cards_preferred(ids, scope, None)
        }

        pub fn fetch_cards_preferred(
            &self,
            ids: &[String],
            scope: &str,
            preferred_slug: Option<&str>,
        ) -> Result<Vec<Value>, String> {
            if ids.is_empty() {
                return Ok(Vec::new());
            }
            let csv = CString::new(ids.join(",")).unwrap_or_default();
            let sc = CString::new(if scope.trim().is_empty() { "public" } else { scope.trim() }).unwrap_or_default();
            let pref_c = opt_cstr(preferred_slug)?;
            let ptr = unsafe {
                ffi::kc_stack_fetch_cards_preferred_json(
                    self.raw,
                    csv.as_ptr(),
                    sc.as_ptr(),
                    pref_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                )
            };
            Ok(match unsafe { take_c_json(ptr)? } {
                Some(Value::List(v)) => v,
                _ => Vec::new(),
            })
        }

        pub fn record_completion(
            &self,
            dec: &RouteOutcome,
            prefill_tokens: i64,
            cached_tokens: i64,
            completion_tokens: i64,
            total_ms: f64,
            guided_lookup_ids: &[String],
            task_id: Option<&str>,
            session_id: Option<&str>,
        ) -> Result<(), String> {
            let d = Value::Dict(dec.raw.clone());
            let mut cv = Dict::new();
            for (cid, ver) in &dec.card_versions {
                cv.insert(cid.clone(), Value::Str(ver.clone()));
            }
            let elapsed_ms = (total_ms * 100.0).round() / 100.0;
            let rcpt = dict! {
                "receipt_id" => dec.receipt_id.clone(),
                "timestamp_unix_ms" => unix_ms(),
                "revision" => dec.revision.clone(),
                "scope" => dec.scope.clone(),
                "tenant_key" => dec.tenant_key.clone(),
                "task_id" => task_id.map(Value::str).unwrap_or(Value::Null),
                "session_id" => session_id.map(Value::str).unwrap_or(Value::Null),
                "engine_id" => "crucible",
                "weights_sha256" => "",
                "capabilities_mode" => "nope",
                "mode" => dec.mode.clone(),
                "effective_mode" => dec.effective_mode.clone(),
                "route_mode" => dec.route_mode.clone(),
                "map_id" => dec.map_id.clone(),
                "delivered_cards" => Value::List(dec.hit_ids.iter().cloned().map(Value::Str).collect()),
                "card_versions" => Value::Dict(cv),
                "overlay_generation" => dec.overlay_generation,
                "revocation_epoch" => dec.revocation_epoch,
                "rejected_alternatives" => d.get("rejected_alternatives").cloned().unwrap_or_else(|| Value::List(vec![])),
                "filter_reasons" => d.get("filter_reasons").cloned().unwrap_or_else(|| Value::List(vec![])),
                "private_overlay_hits" => dec.private_overlay_hits,
                "scope_filtered_count" => dec.scope_filtered_count,
                "fuzzy_snaps" => d.get("fuzzy_snaps").cloned().unwrap_or_else(|| Value::List(vec![])),
                "feel_active" => dec.feel_active,
                "feel_gated_off" => dec.feel_gated_off,
                "feel_tier" => dec.feel_tier.clone(),
                "router_us" => dec.router_us,
                "nvme_read_us" => dec.io_us,
                "prefill_tokens" => prefill_tokens.max(0),
                "prefix_cached_tokens" => cached_tokens.max(0),
                "completion_tokens" => completion_tokens.max(0),
                "first_server_tok_ms" => 0.0f64,
                "first_visible_tok_ms" => 0.0f64,
                "measured_prefill_ms" => Value::Null,
                "ttft_ms" => Value::Null,
                "completion_ms" => elapsed_ms,
                "metric_availability" => Value::Dict(dict! {
                    "prefill_ms" => false,
                    "ttft_ms" => false,
                    "completion_ms" => true,
                    "cached_tokens" => cached_tokens >= 0,
                }),
                "total_ms" => elapsed_ms,
                "guided_lookup_used" => !guided_lookup_ids.is_empty(),
                "guided_lookup_ids" => Value::List(guided_lookup_ids.iter().cloned().map(Value::Str).collect()),
            };
            let encoded = dumps_ascii(&Value::Dict(rcpt));
            let cstr = CString::new(encoded).map_err(|_| "NUL in receipt JSON".to_owned())?;
            let rc = unsafe { ffi::kc_stack_record_receipt_json(self.raw, cstr.as_ptr()) };
            if rc != 0 {
                return Err(format!("kc_stack_record_receipt_json failed ({rc})"));
            }
            Ok(())
        }

        pub fn capabilities_json(&self) -> Value {
            let ptr = unsafe { ffi::kc_stack_capabilities_json(self.raw) };
            match unsafe { take_c_json(ptr) } {
                Ok(Some(Value::Dict(mut d))) => {
                    d.insert("enabled".into(), Value::Bool(true));
                    Value::Dict(d)
                }
                _ => Value::Dict(dict! {"enabled" => true, "engine_id" => "crucible"}),
            }
        }

        pub fn info_json(&self) -> Value {
            let ptr = unsafe { ffi::kc_stack_info_json(self.raw) };
            unsafe { take_c_json(ptr) }.ok().flatten().unwrap_or_else(|| Value::Dict(Dict::new()))
        }

        pub fn maps_json(&self) -> Value {
            let ptr = unsafe { ffi::kc_stack_maps_json(self.raw) };
            unsafe { take_c_json(ptr) }
                .ok()
                .flatten()
                .unwrap_or_else(|| Value::Dict(dict! {"count" => 0i64, "maps" => Value::List(vec![])}))
        }

        pub fn recent_receipts(&self, limit: u32, scope: Option<&str>) -> Value {
            let sc = opt_cstr(scope).ok().flatten();
            let ptr = unsafe {
                ffi::kc_stack_recent_receipts_json(self.raw, limit.clamp(1, 500), sc.as_ref().map_or(ptr::null(), |c| c.as_ptr()))
            };
            unsafe { take_c_json(ptr) }.ok().flatten().unwrap_or_else(|| Value::List(vec![]))
        }

        pub fn get_receipt(&self, receipt_id: &str, scope: Option<&str>) -> Option<Value> {
            let id_c = CString::new(receipt_id).ok()?;
            let sc_c = opt_cstr(scope).ok().flatten();
            let ptr = unsafe {
                ffi::kc_stack_get_receipt_scoped_json(
                    self.raw,
                    id_c.as_ptr(),
                    sc_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                )
            };
            unsafe { take_c_json(ptr) }.ok().flatten()
        }

        pub fn history_json(&self, scope: Option<&str>, record_id: Option<&str>) -> Value {
            let sc_c = opt_cstr(scope).ok().flatten();
            let rid_c = opt_cstr(record_id).ok().flatten();
            let ptr = unsafe {
                ffi::kc_stack_history_json(
                    self.raw,
                    sc_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                    rid_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                )
            };
            unsafe { take_c_json(ptr) }
                .ok()
                .flatten()
                .unwrap_or_else(|| Value::Dict(dict! {"scope" => "public", "records" => Value::List(vec![])}))
        }

        pub fn ledger_json(&self, scope: Option<&str>, limit: u32) -> Value {
            let sc_c = opt_cstr(scope).ok().flatten();
            let ptr = unsafe {
                ffi::kc_stack_ledger_json(
                    self.raw,
                    sc_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                    limit.clamp(1, 500),
                )
            };
            unsafe { take_c_json(ptr) }
                .ok()
                .flatten()
                .unwrap_or_else(|| Value::Dict(dict! {"scope" => "public", "events" => Value::List(vec![])}))
        }

        pub fn morning_review_json(&self, scope: Option<&str>) -> Value {
            let sc_c = opt_cstr(scope).ok().flatten();
            let ptr = unsafe {
                ffi::kc_stack_morning_review_json(
                    self.raw,
                    sc_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                )
            };
            unsafe { take_c_json(ptr) }
                .ok()
                .flatten()
                .unwrap_or_else(|| Value::Dict(dict! {"schema" => "kittycart-morning-review-v1", "scope" => "public", "read_only" => true}))
        }

        pub fn export_regression(&self, receipt_id: &str, question: Option<&str>, scope: Option<&str>) -> Option<Value> {
            let rcpt = self.get_receipt(receipt_id, scope)?;
            let rcpt_scope = get_str(&rcpt, "scope").unwrap_or("public");
            let mode = get_str(&rcpt, "effective_mode")
                .or_else(|| get_str(&rcpt, "mode"))
                .unwrap_or(DEFAULT_MODE);
            let map_id = rcpt.get("map_id").cloned().unwrap_or(Value::Null);
            let cards = rcpt.get("delivered_cards").cloned().unwrap_or_else(|| Value::List(vec![]));
            let task_id = rcpt.get("task_id").cloned().unwrap_or(Value::Null);
            let q = question
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Regression prompt imported from Crucible kittyCart runtime receipt.");
            Some(Value::Dict(dict! {
                "schema" => "kittycart-regression-v1",
                "origin" => "delivery_receipt_unverified",
                "verified_for_learning" => false,
                "id" => format!("REG-{receipt_id}"),
                "receipt_id" => receipt_id,
                "task_id" => task_id,
                "bucket" => "console_export",
                "scope" => rcpt_scope,
                "mode" => mode,
                "expected_map" => map_id,
                "expected_cards" => cards,
                "forbidden_bleed" => Value::List(vec![]),
                "question" => q,
            }))
        }
    }
}

#[cfg(not(feature = "kittycart"))]
mod imp {
    use super::*;

    pub struct KittyCartHandle;

    impl KittyCartHandle {
        pub fn open(_config: &KittyCartConfig) -> Result<Self, String> {
            Err("kittyCart flags were passed, but this crucible binary was built without --features kittycart".into())
        }
        pub fn route(
            &self,
            _prompt: &str,
            _mode_override: Option<&str>,
            _scope_override: Option<&str>,
            _strict_request: bool,
            _feel_intensity: Option<f32>,
        ) -> Result<RouteOutcome, String> {
            Err("kittyCart feature disabled".into())
        }
        pub fn fetch_cards(&self, _ids: &[String], _scope: &str) -> Result<Vec<Value>, String> {
            Ok(Vec::new())
        }
        pub fn fetch_cards_preferred(
            &self,
            _ids: &[String],
            _scope: &str,
            _preferred_slug: Option<&str>,
        ) -> Result<Vec<Value>, String> {
            Ok(Vec::new())
        }
        pub fn record_completion(
            &self,
            _dec: &RouteOutcome,
            _prefill_tokens: i64,
            _cached_tokens: i64,
            _completion_tokens: i64,
            _total_ms: f64,
            _guided_lookup_ids: &[String],
            _task_id: Option<&str>,
            _session_id: Option<&str>,
        ) -> Result<(), String> {
            Ok(())
        }
        pub fn capabilities_json(&self) -> Value {
            Value::Dict(dict! {"enabled" => false, "engine_id" => "crucible"})
        }
        pub fn info_json(&self) -> Value {
            Value::Dict(Dict::new())
        }
        pub fn maps_json(&self) -> Value {
            Value::Dict(dict! {"count" => 0i64, "maps" => Value::List(vec![])})
        }
        pub fn recent_receipts(&self, _limit: u32, _scope: Option<&str>) -> Value {
            Value::List(vec![])
        }
        pub fn get_receipt(&self, _receipt_id: &str, _scope: Option<&str>) -> Option<Value> {
            None
        }
        pub fn history_json(&self, _scope: Option<&str>, _record_id: Option<&str>) -> Value {
            Value::Dict(dict! {"scope" => "public", "records" => Value::List(vec![])})
        }
        pub fn ledger_json(&self, _scope: Option<&str>, _limit: u32) -> Value {
            Value::Dict(dict! {"scope" => "public", "events" => Value::List(vec![])})
        }
        pub fn morning_review_json(&self, _scope: Option<&str>) -> Value {
            Value::Dict(dict! {"schema" => "kittycart-morning-review-v1", "scope" => "public", "read_only" => true})
        }
        pub fn export_regression(&self, _receipt_id: &str, _question: Option<&str>, _scope: Option<&str>) -> Option<Value> {
            None
        }
    }
}

pub use imp::KittyCartHandle;
