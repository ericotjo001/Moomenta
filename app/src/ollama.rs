//! Minimal Ollama client over plain HTTP (std TcpStream, no async runtime).
//! Uses POST /api/generate (stream=false) and GET /api/tags.
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

pub struct Ollama {
    host: String, // "127.0.0.1:11434"
    pub model: String,
}

fn err(m: impl Into<String>) -> std::io::Error {
    std::io::Error::other(m.into())
}

impl Ollama {
    pub fn new(url: &str, model: &str) -> Self {
        let host = url.trim().trim_start_matches("http://").trim_end_matches('/').to_string();
        let host = if host.contains(':') { host } else { format!("{}:11434", host) };
        Ollama { host, model: model.to_string() }
    }

    fn request(&self, method: &str, path: &str, body: Option<&str>) -> std::io::Result<Value> {
        let mut s = TcpStream::connect(&self.host).map_err(|e| err(format!("cannot reach Ollama at {} ({}). Is `ollama serve` running?", self.host, e)))?;
        s.set_read_timeout(Some(Duration::from_secs(900)))?;
        let body = body.unwrap_or("");
        let req = format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            method, path, self.host, body.len(), body
        );
        s.write_all(req.as_bytes())?;
        let mut raw = Vec::new();
        s.read_to_end(&mut raw)?;
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or_else(|| err("bad HTTP reply from Ollama"))?;
        let head = String::from_utf8_lossy(&raw[..split]).to_ascii_lowercase();
        let mut payload = raw[split + 4..].to_vec();
        if head.contains("transfer-encoding: chunked") {
            payload = dechunk(&payload);
        }
        let status = head.split_whitespace().nth(1).unwrap_or("0").to_string();
        let v: Value = serde_json::from_slice(&payload).map_err(|e| err(format!("Ollama reply is not JSON ({}): {}", e, String::from_utf8_lossy(&payload).chars().take(200).collect::<String>())))?;
        if !status.starts_with('2') {
            return Err(err(format!("Ollama error {}: {}", status, v.get("error").and_then(|e| e.as_str()).unwrap_or("?"))));
        }
        Ok(v)
    }

    /// Installed model names.
    pub fn models(&self) -> std::io::Result<Vec<String>> {
        let v = self.request("GET", "/api/tags", None)?;
        Ok(v["models"].as_array().map(|a| a.iter().filter_map(|m| m["name"].as_str().map(String::from)).collect()).unwrap_or_default())
    }

    /// Check the server is up and the model is installed.
    pub fn check(&self) -> Result<(), String> {
        let names = self.models().map_err(|e| e.to_string())?;
        let want = if self.model.contains(':') { self.model.clone() } else { format!("{}:latest", self.model) };
        if names.iter().any(|n| *n == want || *n == self.model) {
            Ok(())
        } else {
            Err(format!("model '{}' is not installed in Ollama (have: {}). Run:  ollama pull {}", self.model, names.join(", "), self.model))
        }
    }

    /// One completion. `json_mode` asks Ollama to return valid JSON.
    pub fn generate(&self, prompt: &str, temperature: f32, json_mode: bool) -> std::io::Result<String> {
        let mut body = json!({ "model": self.model, "prompt": prompt, "stream": false, "think": false,
                               "options": { "temperature": temperature } });
        if json_mode {
            body["format"] = json!("json");
        }
        let v = self.request("POST", "/api/generate", Some(&body.to_string()))?;
        v["response"].as_str().map(String::from).ok_or_else(|| err("Ollama reply has no 'response'"))
    }
}

fn dechunk(mut b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(nl) = b.windows(2).position(|w| w == b"\r\n") {
        let size = usize::from_str_radix(String::from_utf8_lossy(&b[..nl]).split(';').next().unwrap_or("0").trim(), 16).unwrap_or(0);
        if size == 0 || b.len() < nl + 2 + size {
            break;
        }
        out.extend_from_slice(&b[nl + 2..nl + 2 + size]);
        b = &b[(nl + 4 + size).min(b.len())..];
    }
    out
}
