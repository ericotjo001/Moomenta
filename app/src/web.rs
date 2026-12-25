//! Tiny local web server (std only): serves the UI and a JSON API on 127.0.0.1.
//! Only this computer can reach it; requests must carry the right Host, and API calls a
//! custom header (so other web pages cannot drive it).
use crate::api::App;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

const INDEX: &str = include_str!("ui/index.html");
const CSS: &str = include_str!("ui/style.css");
const JS: &str = include_str!("ui/app.js");

pub struct Req {
    pub method: String,
    pub path: String,
    pub query: String,
    pub body: Vec<u8>,
}

fn respond(s: &mut TcpStream, code: &str, ctype: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        code, ctype, body.len()
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body);
}

fn read_req(s: &TcpStream, port: u16) -> Option<Req> {
    let mut r = BufReader::new(s.try_clone().ok()?);
    let mut line = String::new();
    r.read_line(&mut line).ok()?;
    let mut parts = line.split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next()?.to_string();
    let (mut len, mut host_ok, mut api_ok) = (0usize, false, false);
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).ok()? == 0 || h.trim().is_empty() {
            break;
        }
        let (k, v) = h.split_once(':')?;
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        match k.as_str() {
            "content-length" => len = v.parse().ok()?,
            "host" => host_ok = v == format!("127.0.0.1:{}", port) || v == format!("localhost:{}", port),
            "x-moomenta" => api_ok = v == "1",
            _ => {}
        }
    }
    if !host_ok || len > 1 << 20 {
        return None;
    }
    let (path, query) = target.split_once('?').map(|(a, b)| (a.to_string(), b.to_string())).unwrap_or((target, String::new()));
    if path.starts_with("/api/") && !api_ok {
        return None;
    }
    let mut body = vec![0; len];
    r.read_exact(&mut body).ok()?;
    Some(Req { method, path, query, body })
}

fn handle(mut s: TcpStream, app: Arc<Mutex<App>>, port: u16) {
    let Some(req) = read_req(&s, port) else {
        respond(&mut s, "403 Forbidden", "text/plain", b"forbidden");
        return;
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => respond(&mut s, "200 OK", "text/html; charset=utf-8", INDEX.as_bytes()),
        ("GET", "/style.css") => respond(&mut s, "200 OK", "text/css; charset=utf-8", CSS.as_bytes()),
        ("GET", "/app.js") => respond(&mut s, "200 OK", "text/javascript; charset=utf-8", JS.as_bytes()),
        (_, p) if p.starts_with("/api/") => {
            let (code, v) = crate::api::route(&app, &req);
            respond(&mut s, code, "application/json", v.to_string().as_bytes());
        }
        _ => respond(&mut s, "404 Not Found", "text/plain", b"not found"),
    }
}

/// Bind a free port (8737…8799), open the browser, serve forever.
pub fn serve(app: App) {
    let (listener, port) = (8737..8800)
        .find_map(|p| TcpListener::bind(("127.0.0.1", p)).ok().map(|l| (l, p)))
        .unwrap_or_else(|| {
            eprintln!("no free port between 8737 and 8799");
            std::process::exit(1)
        });
    let url = format!("http://127.0.0.1:{}/", port);
    println!("Moomenta is running at {}  (your browser should open; if not, open that address)", url);
    println!("Close this window to quit Moomenta.");
    open_browser(&url);
    let app = Arc::new(Mutex::new(app));
    crate::api::autoload(&app);
    for s in listener.incoming().flatten() {
        let a = app.clone();
        std::thread::spawn(move || handle(s, a, port));
    }
}

pub fn open_browser(url: &str) {
    use std::process::Command;
    let _ = match std::env::consts::OS {
        "windows" => Command::new("cmd").args(["/C", "start", "", url]).spawn(),
        "macos" => Command::new("open").arg(url).spawn(),
        _ => Command::new("xdg-open").arg(url).spawn(),
    };
}

/// Show a folder in the system file manager.
pub fn open_folder(p: &std::path::Path) {
    use std::process::Command;
    let _ = std::fs::create_dir_all(p);
    let _ = match std::env::consts::OS {
        "windows" => Command::new("explorer").arg(p).spawn(),
        "macos" => Command::new("open").arg(p).spawn(),
        _ => Command::new("xdg-open").arg(p).spawn(),
    };
}
