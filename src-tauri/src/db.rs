use anyhow::Result;
use rusqlite::{params, Connection, OptionalExtension};
use std::path::{Path, PathBuf};

pub fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        r"
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS settings (
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS folders (
          id INTEGER PRIMARY KEY,
          path TEXT NOT NULL UNIQUE,
          created_at INTEGER NOT NULL DEFAULT (strftime('%s','now'))
        );

        CREATE TABLE IF NOT EXISTS file_meta (
          id INTEGER PRIMARY KEY,
          folder_id INTEGER NOT NULL,
          rel_path TEXT NOT NULL,
          abs_path TEXT NOT NULL,
          mtime_ms INTEGER NOT NULL,
          size INTEGER NOT NULL,
          content_hash TEXT NOT NULL,
          UNIQUE(folder_id, rel_path),
          FOREIGN KEY(folder_id) REFERENCES folders(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS chunks (
          id INTEGER PRIMARY KEY,
          file_id INTEGER NOT NULL,
          chunk_index INTEGER NOT NULL,
          text TEXT NOT NULL,
          line_start INTEGER NOT NULL DEFAULT 0,
          UNIQUE(file_id, chunk_index),
          FOREIGN KEY(file_id) REFERENCES file_meta(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS chunk_vectors (
          chunk_id INTEGER PRIMARY KEY,
          dim INTEGER NOT NULL,
          vec BLOB NOT NULL,
          FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
          chunk_id UNINDEXED,
          body,
          tokenize = 'porter unicode61'
        );

        CREATE INDEX IF NOT EXISTS idx_file_meta_folder ON file_meta(folder_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id);

        CREATE TRIGGER IF NOT EXISTS trg_chunks_ad AFTER DELETE ON chunks BEGIN
          DELETE FROM chunks_fts WHERE rowid = OLD.id;
        END;
        ",
    )?;
    Ok(())
}

pub fn get_setting(conn: &Connection, key: &str) -> Result<Option<String>> {
    let v = conn
        .query_row("SELECT value FROM settings WHERE key = ?1", [key], |r| {
            r.get(0)
        })
        .optional()?;
    Ok(v)
}

pub fn set_setting(conn: &Connection, key: &str, value: &str) -> Result<()> {
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![key, value],
    )?;
    Ok(())
}

pub fn list_folders(conn: &Connection) -> Result<Vec<FolderRow>> {
    let mut stmt = conn.prepare("SELECT id, path, created_at FROM folders ORDER BY id")?;
    let rows = stmt
        .query_map([], |r| {
            Ok(FolderRow {
                id: r.get(0)?,
                path: r.get(1)?,
                created_at: r.get(2)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

#[derive(Debug, serde::Serialize)]
pub struct FolderRow {
    pub id: i64,
    pub path: String,
    pub created_at: i64,
}

pub fn add_folder(conn: &Connection, path: &str) -> Result<i64> {
    conn.execute("INSERT OR IGNORE INTO folders (path) VALUES (?1)", [path])?;
    let id: i64 = conn.query_row(
        "SELECT id FROM folders WHERE path = ?1",
        [path],
        |r| r.get(0),
    )?;
    Ok(id)
}

pub fn remove_folder(conn: &Connection, id: i64) -> Result<()> {
    conn.execute("DELETE FROM folders WHERE id = ?1", [id])?;
    Ok(())
}

pub fn folder_paths(conn: &Connection) -> Result<Vec<(i64, PathBuf)>> {
    let mut stmt = conn.prepare("SELECT id, path FROM folders")?;
    let rows = stmt
        .query_map([], |r| {
            let id: i64 = r.get(0)?;
            let p: String = r.get(1)?;
            Ok((id, PathBuf::from(p)))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

pub fn delete_chunks_for_file(conn: &Connection, file_id: i64) -> Result<()> {
    let mut stmt = conn.prepare("SELECT id FROM chunks WHERE file_id = ?1")?;
    let ids: Vec<i64> = stmt
        .query_map([file_id], |r| r.get(0))?
        .collect::<Result<Vec<_>, _>>()?;
    for cid in ids {
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?1", [cid])?;
        conn.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?1", [cid])?;
        conn.execute("DELETE FROM chunks WHERE id = ?1", [cid])?;
    }
    Ok(())
}

pub fn upsert_file_meta(
    conn: &Connection,
    folder_id: i64,
    rel_path: &str,
    abs_path: &Path,
    mtime_ms: i64,
    size: i64,
    content_hash: &str,
) -> Result<i64> {
    conn.execute(
        "INSERT INTO file_meta (folder_id, rel_path, abs_path, mtime_ms, size, content_hash)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(folder_id, rel_path) DO UPDATE SET
           abs_path = excluded.abs_path,
           mtime_ms = excluded.mtime_ms,
           size = excluded.size,
           content_hash = excluded.content_hash",
        params![
            folder_id,
            rel_path,
            abs_path.to_string_lossy(),
            mtime_ms,
            size,
            content_hash
        ],
    )?;
    let id: i64 = conn.query_row(
        "SELECT id FROM file_meta WHERE folder_id = ?1 AND rel_path = ?2",
        params![folder_id, rel_path],
        |r| r.get(0),
    )?;
    Ok(id)
}

pub fn get_file_meta_hash(
    conn: &Connection,
    folder_id: i64,
    rel_path: &str,
) -> Result<Option<(i64, String, i64)>> {
    conn.query_row(
        "SELECT id, content_hash, mtime_ms FROM file_meta WHERE folder_id = ?1 AND rel_path = ?2",
        params![folder_id, rel_path],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )
    .optional()
    .map_err(Into::into)
}

pub fn insert_chunk_with_vector(
    conn: &Connection,
    file_id: i64,
    chunk_index: i64,
    text: &str,
    line_start: i64,
    dim: i32,
    vec_bytes: &[u8],
) -> Result<i64> {
    conn.execute(
        "INSERT INTO chunks (file_id, chunk_index, text, line_start) VALUES (?1, ?2, ?3, ?4)",
        params![file_id, chunk_index, text, line_start],
    )?;
    let chunk_id: i64 = conn.last_insert_rowid();
    conn.execute(
        "INSERT INTO chunk_vectors (chunk_id, dim, vec) VALUES (?1, ?2, ?3)",
        params![chunk_id, dim, vec_bytes],
    )?;
    conn.execute(
        "INSERT INTO chunks_fts (rowid, chunk_id, body) VALUES (?1, ?1, ?2)",
        params![chunk_id, text],
    )?;
    Ok(chunk_id)
}

pub fn load_all_vectors(conn: &Connection) -> Result<Vec<VectorRow>> {
    let mut stmt = conn.prepare(
        r"SELECT cv.chunk_id, cv.dim, cv.vec, c.text, fm.abs_path, c.line_start
           FROM chunk_vectors cv
           JOIN chunks c ON c.id = cv.chunk_id
           JOIN file_meta fm ON fm.id = c.file_id",
    )?;
    let rows = stmt
        .query_map([], |r| {
            Ok(VectorRow {
                chunk_id: r.get(0)?,
                dim: r.get(1)?,
                vec_blob: r.get(2)?,
                text: r.get(3)?,
                abs_path: r.get(4)?,
                line_start: r.get(5)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

#[derive(Debug)]
pub struct VectorRow {
    pub chunk_id: i64,
    pub dim: i32,
    pub vec_blob: Vec<u8>,
    pub text: String,
    pub abs_path: String,
    pub line_start: i64,
}

/// Keyword search over chunk bodies (FTS5). `match_expr` uses FTS5 syntax (e.g. token OR token).
pub fn fts_chunk_ids(conn: &Connection, match_expr: &str) -> Result<Vec<i64>> {
    let q = match_expr.trim();
    if q.is_empty() {
        return Ok(vec![]);
    }
    let mut stmt = conn.prepare("SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ?1 LIMIT 40")?;
    let rows = stmt.query_map([q], |r| r.get::<_, i64>(0));
    let mut out = Vec::new();
    match rows {
        Ok(iter) => {
            for row in iter {
                out.push(row?);
            }
        }
        Err(_) => {}
    }
    Ok(out)
}

pub fn chunk_rows_by_ids(conn: &Connection, ids: &[i64]) -> Result<Vec<(i64, String, String)>> {
    if ids.is_empty() {
        return Ok(vec![]);
    }
    let mut out = Vec::new();
    for id in ids {
        let row = conn.query_row(
            "SELECT c.id, c.text, fm.abs_path FROM chunks c JOIN file_meta fm ON fm.id = c.file_id WHERE c.id = ?1",
            [id],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)),
        );
        if let Ok(t) = row {
            out.push(t);
        }
    }
    Ok(out)
}
