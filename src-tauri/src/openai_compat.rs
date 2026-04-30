use anyhow::{Context, Result};
use futures_util::StreamExt;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::thread;
use std::time::Duration;

use crate::db;

pub const DEFAULT_API_BASE: &str = "https://openrouter.ai/api/v1";
pub const DEFAULT_CHAT_MODEL: &str = "meta-llama/llama-3.3-70b-instruct:free";
pub const DEFAULT_EMBED_MODEL: &str = "openai/text-embedding-3-small";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct InferenceConfig {
    pub api_base: String,
    pub api_key: String,
    pub http_referer: String,
    pub x_title: String,
}

fn normalize_base(base: &str) -> String {
    base.trim_end_matches('/').to_string()
}

pub fn load_inference_config(conn: &Connection) -> Result<InferenceConfig> {
    let api_base = db::get_setting(conn, "api_base")?
        .map(|s| normalize_base(&s))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_API_BASE.to_string());

    let api_key = std::env::var("OPENROUTER_API_KEY")
        .ok()
        .or_else(|| db::get_setting(conn, "api_key").ok().flatten())
        .filter(|s| !s.trim().is_empty())
        .context("Missing API key: set OPENROUTER_API_KEY or save key in Models tab")?;

    let http_referer = std::env::var("OPENROUTER_HTTP_REFERER").ok().or_else(|| {
        db::get_setting(conn, "http_referer")
            .ok()
            .flatten()
            .filter(|s| !s.is_empty())
    }).unwrap_or_else(|| "https://github.com/offline-notes-chat".to_string());

    let x_title = std::env::var("OPENROUTER_APP_TITLE")
        .ok()
        .or_else(|| {
            db::get_setting(conn, "app_title")
                .ok()
                .flatten()
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "Notes Chat".to_string());

    Ok(InferenceConfig {
        api_base,
        api_key,
        http_referer,
        x_title,
    })
}

fn client_async() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .connect_timeout(Duration::from_secs(30))
        .build()?)
}

fn client_blocking() -> Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(300))
        .connect_timeout(Duration::from_secs(30))
        .build()?)
}

fn auth_headers(cfg: &InferenceConfig) -> reqwest::header::HeaderMap {
    use reqwest::header::{HeaderMap, HeaderValue};
    let mut m = HeaderMap::new();
    if let Ok(v) = HeaderValue::from_str(&format!("Bearer {}", cfg.api_key)) {
        let _ = m.insert(reqwest::header::AUTHORIZATION, v);
    }
    if let Ok(v) = HeaderValue::from_str(&cfg.http_referer) {
        let _ = m.insert(
            reqwest::header::HeaderName::from_static("referer"),
            v,
        );
    }
    if let Ok(v) = HeaderValue::from_str(&cfg.x_title) {
        let _ = m.insert(
            reqwest::header::HeaderName::from_static("x-title"),
            v,
        );
    }
    m
}

/// Single-text embedding (RAG query).
pub fn embed(cfg: &InferenceConfig, model: &str, text: &str) -> Result<Vec<f32>> {
    let v = embed_batch(cfg, model, &[text])?;
    v.into_iter()
        .next()
        .context("empty embed batch")
}

/// Batch embeddings; returns one vector per input string, same order.
pub fn embed_batch(cfg: &InferenceConfig, model: &str, inputs: &[&str]) -> Result<Vec<Vec<f32>>> {
    if inputs.is_empty() {
        return Ok(vec![]);
    }
    let url = format!("{}/embeddings", cfg.api_base);
    let client = client_blocking()?;

    let mut attempt = 0u32;
    loop {
        attempt += 1;
        let body = json!({ "model": model, "input": inputs });
        let r = client
            .post(&url)
            .headers(auth_headers(cfg))
            .json(&body)
            .send()
            .context("POST embeddings")?;

        let status = r.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS && attempt < 8 {
            let wait = Duration::from_millis(400 * (1 << attempt.min(6)));
            thread::sleep(wait);
            continue;
        }
        if !status.is_success() {
            let txt = r.text().unwrap_or_default();
            anyhow::bail!("embeddings HTTP {}: {}", status, txt);
        }

        let v: serde_json::Value = r.json().context("parse embeddings")?;
        let data = v
            .get("data")
            .and_then(|d| d.as_array())
            .context("embeddings data array")?;

        let mut rows: Vec<(usize, Vec<f32>)> = Vec::new();
        for (i, item) in data.iter().enumerate() {
            let idx = item
                .get("index")
                .and_then(|x| x.as_u64())
                .unwrap_or(i as u64) as usize;
            let emb = item
                .get("embedding")
                .and_then(|e| e.as_array())
                .context("embedding vec")?;
            let floats: Vec<f32> = emb
                .iter()
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect();
            rows.push((idx, floats));
        }
        rows.sort_by_key(|r| r.0);
        let out: Vec<Vec<f32>> = rows.into_iter().map(|(_, v)| v).collect();
        if out.len() != inputs.len() {
            anyhow::bail!(
                "embedding count mismatch: got {} expected {}",
                out.len(),
                inputs.len()
            );
        }
        return Ok(out);
    }
}

#[derive(Debug, Deserialize)]
struct ModelsResp {
    data: Vec<ModelId>,
}

#[derive(Debug, Deserialize)]
struct ModelId {
    id: String,
}

pub fn list_models(cfg: &InferenceConfig) -> Result<Vec<String>> {
    let client = client_blocking()?;
    let url = format!("{}/models", cfg.api_base);
    let r = client
        .get(&url)
        .headers(auth_headers(cfg))
        .send()
        .context("GET models")?;
    if !r.status().is_success() {
        anyhow::bail!("models HTTP {}", r.status());
    }
    let m: ModelsResp = r.json().context("parse models")?;
    Ok(m.data.into_iter().map(|x| x.id).collect())
}

pub fn ping(cfg: &InferenceConfig) -> serde_json::Value {
    match list_models(cfg) {
        Ok(ids) => serde_json::json!({
            "ok": true,
            "error": serde_json::Value::Null,
            "model_count": ids.len(),
        }),
        Err(e) => serde_json::json!({
            "ok": false,
            "error": e.to_string(),
            "model_count": 0,
        }),
    }
}

/// Stream chat completion; calls `on_delta` for each content token chunk.
pub async fn chat_stream<F>(
    cfg: &InferenceConfig,
    model: &str,
    messages: &[ChatMessage],
    mut on_delta: F,
) -> Result<()>
where
    F: FnMut(&str),
{
    let client = client_async()?;
    let url = format!("{}/chat/completions", cfg.api_base);
    let body = json!({
        "model": model,
        "messages": messages,
        "stream": true,
    });

    let mut attempt = 0u32;
    let res = loop {
        attempt += 1;
        let r = client
            .post(&url)
            .headers(auth_headers(cfg))
            .json(&body)
            .send()
            .await
            .context("POST chat completions")?;

        let status = r.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS && attempt < 8 {
            tokio::time::sleep(Duration::from_millis(400 * (1 << attempt.min(6)))).await;
            continue;
        }
        if !status.is_success() {
            let txt = r.text().await.unwrap_or_default();
            anyhow::bail!("chat HTTP {}: {}", status, txt);
        }
        break r;
    };

    let mut stream = res.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("stream chunk")?;
        buf.extend_from_slice(&chunk);

        loop {
            let delim = buf
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|i| (i, 4usize))
                .or_else(|| {
                    buf.windows(2)
                        .position(|w| w == b"\n\n")
                        .map(|i| (i, 2usize))
                });
            let Some((pos, len)) = delim else {
                break;
            };
            let raw: Vec<u8> = buf.drain(..pos + len).collect();
            let block = String::from_utf8_lossy(&raw);
            for line in block.lines() {
                let line = line.trim_end_matches('\r').trim();
                if line.is_empty() {
                    continue;
                }
                if line == "data: [DONE]" {
                    return Ok(());
                }
                let Some(rest) = line.strip_prefix("data: ") else {
                    continue;
                };
                let v: serde_json::Value = match serde_json::from_str(rest) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if let Some(err) = v
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                {
                    anyhow::bail!("{}", err);
                }
                let content = v["choices"][0]["delta"]["content"].as_str().unwrap_or("");
                if !content.is_empty() {
                    on_delta(content);
                }
            }
        }
    }

    Ok(())
}
