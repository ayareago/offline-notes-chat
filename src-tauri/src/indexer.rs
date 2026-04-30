use anyhow::Result;
use rusqlite::Connection;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

use crate::db;
use crate::openai_compat::{self, InferenceConfig};

const CHUNK_SIZE: usize = 1000;
const CHUNK_OVERLAP: usize = 160;
const EMBED_BATCH: usize = 16;

fn hash_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex::encode(h.finalize())
}

fn is_note_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "md" | "txt" | "markdown" | "mdx"
            )
        })
        .unwrap_or(false)
}

fn line_for_offset(s: &str, byte_off: usize) -> i64 {
    s[..byte_off.min(s.len())]
        .bytes()
        .filter(|&b| b == b'\n')
        .count() as i64
        + 1
}

fn chunk_string(s: &str) -> Vec<(i64, String)> {
    let mut out = Vec::new();
    if s.is_empty() {
        return out;
    }
    let mut start = 0usize;
    while start < s.len() {
        let end = (start + CHUNK_SIZE).min(s.len());
        let chunk = s[start..end].to_string();
        let line = line_for_offset(s, start);
        out.push((line, chunk));
        if end == s.len() {
            break;
        }
        start = end.saturating_sub(CHUNK_OVERLAP);
        if start >= s.len() {
            break;
        }
    }
    out
}

pub struct IndexStats {
    pub files_scanned: usize,
    pub files_indexed: usize,
    pub chunks_written: usize,
}

pub fn reindex_all(
    conn: &mut Connection,
    cfg: &InferenceConfig,
    embed_model: &str,
) -> Result<IndexStats> {
    let folders = db::folder_paths(conn)?;
    let mut files_scanned = 0usize;
    let mut files_indexed = 0usize;
    let mut chunks_written = 0usize;

    for (folder_id, root) in folders {
        for entry in walkdir::WalkDir::new(&root)
            .follow_links(false)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            let path = entry.path();
            if !entry.file_type().is_file() || !is_note_file(path) {
                continue;
            }
            files_scanned += 1;
            let rel = path
                .strip_prefix(&root)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| path.to_string_lossy().to_string());
            let meta = match fs::metadata(path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            let mtime_ms = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            let size = meta.len() as i64;
            let bytes = match fs::read(path) {
                Ok(b) => b,
                Err(_) => continue,
            };
            let hash = hash_bytes(&bytes);
            if let Some((_fid, old_hash, old_mt)) = db::get_file_meta_hash(conn, folder_id, &rel)? {
                if old_hash == hash && old_mt == mtime_ms {
                    continue;
                }
            }

            if let Some((fid, _, _)) = db::get_file_meta_hash(conn, folder_id, &rel)? {
                db::delete_chunks_for_file(conn, fid)?;
            }

            let text = String::from_utf8_lossy(&bytes).to_string();
            files_indexed += 1;
            let file_id = db::upsert_file_meta(
                conn,
                folder_id,
                &rel,
                path,
                mtime_ms,
                size,
                &hash,
            )?;

            let chunks = chunk_string(&text);
            let mut chunk_idx: i64 = 0;
            let mut i = 0usize;
            while i < chunks.len() {
                let end = (i + EMBED_BATCH).min(chunks.len());
                let slice = &chunks[i..end];
                let refs: Vec<&str> = slice.iter().map(|(_, t)| t.as_str()).collect();
                let vecs = openai_compat::embed_batch(cfg, embed_model, &refs)?;
                for (j, vec) in vecs.into_iter().enumerate() {
                    let (line_start, chunk_text) = &slice[j];
                    let dim = vec.len() as i32;
                    let mut blob = Vec::with_capacity(vec.len() * 4);
                    for f in &vec {
                        blob.extend_from_slice(&f.to_le_bytes());
                    }
                    db::insert_chunk_with_vector(
                        conn,
                        file_id,
                        chunk_idx,
                        chunk_text,
                        *line_start,
                        dim,
                        &blob,
                    )?;
                    chunk_idx += 1;
                    chunks_written += 1;
                }
                i = end;
            }
        }
    }

    Ok(IndexStats {
        files_scanned,
        files_indexed,
        chunks_written,
    })
}
