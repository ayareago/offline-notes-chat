mod db;
mod indexer;
mod openai_compat;
mod rag;

use std::path::PathBuf;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use notify::{Config, RecommendedWatcher, RecursiveMode, Watcher};
use rusqlite::Connection;
use serde::Serialize;
use tauri::Emitter;
use tauri::Manager;
use tauri::State;

pub struct AppState {
    pub db_path: PathBuf,
}

fn open_db(state: &State<AppState>) -> Result<Connection, String> {
    let conn = Connection::open(&state.db_path).map_err(|e| e.to_string())?;
    db::init_schema(&conn).map_err(|e| e.to_string())?;
    Ok(conn)
}

#[derive(Serialize)]
struct IndexResult {
    files_scanned: usize,
    files_indexed: usize,
    chunks_written: usize,
}

#[derive(Clone, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase", rename_all_fields = "camelCase")]
enum RagChatStreamEvent {
    Delta { text: String },
    Done {
        sources: Vec<rag::RagSource>,
        top_similarity: f32,
    },
    Error {
        message: String,
    },
}

#[tauri::command]
fn ping_inference(state: State<AppState>) -> serde_json::Value {
    let conn = match open_db(&state) {
        Ok(c) => c,
        Err(e) => {
            return serde_json::json!({
                "ok": false,
                "error": e,
                "model_count": 0,
            });
        }
    };
    let cfg = match openai_compat::load_inference_config(&conn) {
        Ok(c) => c,
        Err(e) => {
            return serde_json::json!({
                "ok": false,
                "error": e.to_string(),
                "model_count": 0,
            });
        }
    };
    openai_compat::ping(&cfg)
}

#[tauri::command]
fn list_remote_models(state: State<AppState>) -> Result<Vec<String>, String> {
    let conn = open_db(&state)?;
    let cfg = openai_compat::load_inference_config(&conn).map_err(|e| e.to_string())?;
    openai_compat::list_models(&cfg).map_err(|e| e.to_string())
}

#[tauri::command]
fn get_settings(state: State<AppState>) -> Result<serde_json::Value, String> {
    let conn = open_db(&state)?;
    let chat = db::get_setting(&conn, "chat_model")
        .map_err(|e| e.to_string())?
        .unwrap_or_else(|| openai_compat::DEFAULT_CHAT_MODEL.to_string());
    let embed = db::get_setting(&conn, "embed_model")
        .map_err(|e| e.to_string())?
        .unwrap_or_else(|| openai_compat::DEFAULT_EMBED_MODEL.to_string());
    let api_base = db::get_setting(&conn, "api_base")
        .map_err(|e| e.to_string())?
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| openai_compat::DEFAULT_API_BASE.to_string());
    let has_api_key = std::env::var("OPENROUTER_API_KEY").map(|s| !s.is_empty()).unwrap_or(false)
        || db::get_setting(&conn, "api_key")
            .map_err(|e| e.to_string())?
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
    Ok(serde_json::json!({
        "api_base": api_base,
        "chat_model": chat,
        "embed_model": embed,
        "has_api_key": has_api_key,
    }))
}

#[tauri::command]
fn set_settings(
    state: State<AppState>,
    api_base: Option<String>,
    chat_model: String,
    embed_model: String,
    api_key: Option<String>,
) -> Result<(), String> {
    let conn = open_db(&state)?;
    if let Some(b) = api_base {
        let t = b.trim().to_string();
        if !t.is_empty() {
            db::set_setting(&conn, "api_base", &t).map_err(|e| e.to_string())?;
        }
    }
    db::set_setting(&conn, "chat_model", &chat_model).map_err(|e| e.to_string())?;
    db::set_setting(&conn, "embed_model", &embed_model).map_err(|e| e.to_string())?;
    if let Some(k) = api_key {
        let t = k.trim().to_string();
        if !t.is_empty() {
            db::set_setting(&conn, "api_key", &t).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[tauri::command]
fn list_folders(state: State<AppState>) -> Result<Vec<db::FolderRow>, String> {
    let conn = open_db(&state)?;
    db::list_folders(&conn).map_err(|e| e.to_string())
}

#[tauri::command]
fn add_folder(state: State<AppState>, path: String) -> Result<i64, String> {
    let conn = open_db(&state)?;
    let id = db::add_folder(&conn, &path).map_err(|e| e.to_string())?;
    let db_path = state.db_path.clone();
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(500));
        if let Ok(mut c) = Connection::open(&db_path) {
            let _ = db::init_schema(&c);
            let Ok(cfg) = openai_compat::load_inference_config(&c) else {
                eprintln!("add_folder reindex: missing API config");
                return;
            };
            let embed = db::get_setting(&c, "embed_model")
                .ok()
                .flatten()
                .unwrap_or_else(|| openai_compat::DEFAULT_EMBED_MODEL.to_string());
            let _ = indexer::reindex_all(&mut c, &cfg, &embed);
        }
    });
    Ok(id)
}

#[tauri::command]
fn remove_folder(state: State<AppState>, id: i64) -> Result<(), String> {
    let conn = open_db(&state)?;
    db::remove_folder(&conn, id).map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn reindex(state: State<AppState>) -> Result<IndexResult, String> {
    let mut conn = open_db(&state)?;
    let cfg = openai_compat::load_inference_config(&conn).map_err(|e| e.to_string())?;
    let embed = db::get_setting(&conn, "embed_model")
        .map_err(|e| e.to_string())?
        .unwrap_or_else(|| openai_compat::DEFAULT_EMBED_MODEL.to_string());
    let s = indexer::reindex_all(&mut conn, &cfg, &embed).map_err(|e| e.to_string())?;
    Ok(IndexResult {
        files_scanned: s.files_scanned,
        files_indexed: s.files_indexed,
        chunks_written: s.chunks_written,
    })
}

async fn run_chat_stream(
    app: tauri::AppHandle,
    db_path: PathBuf,
    message: String,
    use_rag: bool,
) -> Result<(), String> {
    let (messages, sources, top_sim, chat_model, cfg) =
        tokio::task::spawn_blocking(move || -> Result<_, String> {
            let conn = Connection::open(&db_path).map_err(|e| e.to_string())?;
            db::init_schema(&conn).map_err(|e| e.to_string())?;
            let cfg = openai_compat::load_inference_config(&conn).map_err(|e| e.to_string())?;
            let chat_model = db::get_setting(&conn, "chat_model")
                .map_err(|e| e.to_string())?
                .unwrap_or_else(|| openai_compat::DEFAULT_CHAT_MODEL.to_string());
            let embed_model = db::get_setting(&conn, "embed_model")
                .map_err(|e| e.to_string())?
                .unwrap_or_else(|| openai_compat::DEFAULT_EMBED_MODEL.to_string());

            if use_rag {
                let (m, s, t) = rag::prepare_rag_messages(&conn, &cfg, &embed_model, &message, 6, 0.22)
                    .map_err(|e| e.to_string())?;
                Ok((m, s, t, chat_model, cfg))
            } else {
                let m = rag::prepare_plain_messages(&message);
                Ok((m, vec![], 0.0f32, chat_model, cfg))
            }
        })
        .await
        .map_err(|e| e.to_string())??;

    openai_compat::chat_stream(&cfg, &chat_model, &messages, |d| {
        let _ = app.emit(
            "rag-chat",
            RagChatStreamEvent::Delta {
                text: d.to_string(),
            },
        );
    })
    .await
    .map_err(|e| e.to_string())?;

    let _ = app.emit(
        "rag-chat",
        RagChatStreamEvent::Done {
            sources,
            top_similarity: top_sim,
        },
    );
    Ok(())
}

#[tauri::command]
async fn rag_chat_stream(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    message: String,
    use_rag: bool,
) -> Result<(), String> {
    let db_path = state.db_path.clone();
    let app_c = app.clone();
    tauri::async_runtime::spawn(async move {
        if let Err(e) = run_chat_stream(app_c.clone(), db_path, message, use_rag).await {
            let _ = app_c.emit(
                "rag-chat",
                RagChatStreamEvent::Error { message: e },
            );
        }
    });
    Ok(())
}

fn spawn_folder_watcher(db_path: PathBuf) {
    thread::spawn(move || {
        let (tx, rx) = mpsc::channel::<()>();
        let tx_cb = tx.clone();
        let mut watcher: RecommendedWatcher = match RecommendedWatcher::new(
            move |res: notify::Result<notify::Event>| {
                if res.is_ok() {
                    let _ = tx_cb.send(());
                }
            },
            Config::default(),
        ) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("folder watcher: {}", e);
                return;
            }
        };

        let refresh_watches = |w: &mut RecommendedWatcher| {
            if let Ok(conn) = Connection::open(&db_path) {
                let _ = db::init_schema(&conn);
                if let Ok(paths) = db::folder_paths(&conn) {
                    for (_, p) in paths {
                        let _ = w.watch(&p, RecursiveMode::Recursive);
                    }
                }
            }
        };

        refresh_watches(&mut watcher);

        loop {
            match rx.recv_timeout(Duration::from_secs(25)) {
                Ok(()) => {
                    while rx.recv_timeout(Duration::from_millis(400)).is_ok() {}
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    refresh_watches(&mut watcher);
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
            if let Ok(mut conn) = Connection::open(&db_path) {
                let _ = db::init_schema(&conn);
                let Ok(cfg) = openai_compat::load_inference_config(&conn) else {
                    continue;
                };
                let embed = db::get_setting(&conn, "embed_model")
                    .ok()
                    .flatten()
                    .unwrap_or_else(|| openai_compat::DEFAULT_EMBED_MODEL.to_string());
                let _ = indexer::reindex_all(&mut conn, &cfg, &embed);
            }
        }
    });
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let resolver = app.path();
            let app_data = resolver
                .app_data_dir()
                .map_err(|e| format!("app_data_dir: {}", e))?;
            std::fs::create_dir_all(&app_data).map_err(|e| format!("mkdir: {}", e))?;
            let db_path = app_data.join("notes_chat.sqlite3");
            {
                let conn = Connection::open(&db_path).map_err(|e| format!("db: {}", e))?;
                db::init_schema(&conn).map_err(|e| format!("schema: {}", e))?;
            }
            app.manage(AppState {
                db_path: db_path.clone(),
            });
            spawn_folder_watcher(db_path);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            ping_inference,
            list_remote_models,
            get_settings,
            set_settings,
            list_folders,
            add_folder,
            remove_folder,
            reindex,
            rag_chat_stream,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
