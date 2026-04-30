use anyhow::Result;
use rusqlite::Connection;

use crate::db;
use crate::openai_compat::{self, ChatMessage, InferenceConfig};

fn blob_to_vec(blob: &[u8], dim: i32) -> Vec<f32> {
    let d = dim as usize;
    let mut v = Vec::with_capacity(d);
    for i in 0..d {
        let off = i * 4;
        if off + 4 > blob.len() {
            break;
        }
        let b: [u8; 4] = blob[off..off + 4].try_into().unwrap();
        v.push(f32::from_le_bytes(b));
    }
    v
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na * nb)
}

fn fts_query_from_user(q: &str) -> String {
    q.split_whitespace()
        .filter(|t| !t.is_empty())
        .map(|t| {
            let s = t.replace('"', "");
            format!("\"{}\"", s)
        })
        .collect::<Vec<_>>()
        .join(" OR ")
}

#[derive(Debug, serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct RagSource {
    pub path: String,
    pub line: i64,
    pub snippet: String,
    pub score: f32,
}

/// Build chat messages and source metadata for RAG (assistant text comes from streaming).
pub fn prepare_rag_messages(
    conn: &Connection,
    cfg: &InferenceConfig,
    embed_model: &str,
    user_message: &str,
    top_k: usize,
    min_score: f32,
) -> Result<(Vec<ChatMessage>, Vec<RagSource>, f32)> {
    let query_vec = openai_compat::embed(cfg, embed_model, user_message)?;
    let rows = db::load_all_vectors(conn)?;

    let mut scored: Vec<(f32, i64, String, String, i64)> = Vec::new();
    for r in rows {
        let v = blob_to_vec(&r.vec_blob, r.dim);
        if v.len() != query_vec.len() {
            continue;
        }
        let s = cosine_sim(&query_vec, &v);
        scored.push((s, r.chunk_id, r.text, r.abs_path, r.line_start));
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let top_sim = scored.first().map(|s| s.0).unwrap_or(0.0);

    let mut picked: Vec<(f32, i64, String, String, i64)> = Vec::new();
    for (s, cid, text, path, line) in scored.iter() {
        if picked.len() >= top_k {
            break;
        }
        if *s < min_score {
            continue;
        }
        picked.push((*s, *cid, text.clone(), path.clone(), *line));
    }

    let fts_q = fts_query_from_user(user_message);
    if !fts_q.is_empty() {
        if let Ok(fts_ids) = db::fts_chunk_ids(conn, &fts_q) {
            let existing: std::collections::HashSet<i64> = picked.iter().map(|p| p.1).collect();
            for id in fts_ids {
                if existing.contains(&id) {
                    continue;
                }
                if picked.len() >= top_k + 8 {
                    break;
                }
                if let Ok(rows) = db::chunk_rows_by_ids(conn, &[id]) {
                    if let Some((_, text, path)) = rows.first() {
                        picked.push((0.35, id, text.clone(), path.clone(), 0));
                    }
                }
            }
        }
    }

    let mut context = String::new();
    let mut sources = Vec::new();
    for (s, _cid, text, path, line) in picked.iter().take(top_k + 4) {
        context.push_str(&format!(
            "\n---\nFILE: {}\nLINE: {}\nTEXT:\n{}\n",
            path, line, text
        ));
        sources.push(RagSource {
            path: path.clone(),
            line: *line,
            snippet: text.chars().take(160).collect::<String>(),
            score: *s,
        });
    }

    let system = if context.trim().is_empty() {
        "You are a helpful assistant. The user's indexed notes did not yield strong matches for this question. Answer briefly: explain that nothing relevant was found in the indexed folders, and suggest adding folders or re-indexing. Do not invent note contents.".to_string()
    } else {
        format!(
            "You answer using ONLY the context below from the user's local notes. If the answer is not in the context, say you could not find it in their notes. Cite filenames when helpful.\n\nCONTEXT:{}",
            context
        )
    };

    let messages = vec![
        ChatMessage {
            role: "system".into(),
            content: system,
        },
        ChatMessage {
            role: "user".into(),
            content: user_message.into(),
        },
    ];

    Ok((messages, sources, top_sim))
}

pub fn prepare_plain_messages(user_message: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: user_message.into(),
    }]
}
