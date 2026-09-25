//! TypeSafe System One client (Jev).
//!
//! Unlike the chat providers, System One models do not generate text. A request
//! carries a `state` (text or JSON) plus a map of typed `questions`; the response
//! carries one typed answer per question id under `answers`. The reranker only
//! uses the `noul` primitive (probability in [0, 1] that a statement holds), so
//! this client exposes the raw call plus a lenient `noul` extractor.
//!
//! API: `POST https://api.typesafe.ai/v1/systemone` with
//! `Authorization: Bearer <key>` and body `{"state", "model", "questions"}`.

use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde_json::Value;
use std::collections::HashMap;

const DEFAULT_ENDPOINT: &str = "https://api.typesafe.ai/v1/systemone";

/// Model used when `rerank_model` is left blank.
pub const DEFAULT_MODEL: &str = "jev-latest";

/// Endpoint override for tests / proxies (`CONTEXT_ENGINE_TYPESAFE_URL`).
fn endpoint() -> String {
    std::env::var("CONTEXT_ENGINE_TYPESAFE_URL")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_ENDPOINT.to_owned())
}

/// Build the request body for one System One call.
pub fn request_body(model: &str, state: &Value, questions: &Value) -> Value {
    let model = if model.trim().is_empty() {
        DEFAULT_MODEL
    } else {
        model.trim()
    };
    serde_json::json!({
        "state": state,
        "model": model,
        "questions": questions,
    })
}

/// Send one System One request and return the raw response body.
pub async fn system_one(http: &Client, api_key: &str, body: &Value) -> Result<String> {
    let resp = http
        .post(endpoint())
        .bearer_auth(api_key)
        .json(body)
        .send()
        .await
        .context("TypeSafe HTTP request failed")?;

    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("failed to read TypeSafe response body")?;

    if !status.is_success() {
        bail!("TypeSafe API returned HTTP {status}: {text}");
    }
    Ok(text)
}

/// Extract `noul` probabilities keyed by question id from a response body.
///
/// Accepts `answers.<id>.noul` (the documented shape) and a bare number at
/// `answers.<id>`. Ids whose answer carries no usable number are omitted, so the
/// caller can tell "judged irrelevant" (low probability) from "not judged".
pub fn parse_nouls(body: &str) -> Result<HashMap<String, f64>> {
    let parsed: Value =
        serde_json::from_str(body.trim()).context("failed to parse TypeSafe response JSON")?;
    let Some(answers) = parsed.get("answers").and_then(Value::as_object) else {
        bail!("TypeSafe response missing `answers` object");
    };
    Ok(answers
        .iter()
        .filter_map(|(id, answer)| {
            let p = match answer {
                Value::Object(map) => map.get("noul").and_then(Value::as_f64),
                other => other.as_f64(),
            }?;
            p.is_finite().then(|| (id.clone(), p.clamp(0.0, 1.0)))
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_body_defaults_blank_model() {
        let body = request_body("  ", &Value::String("s".into()), &serde_json::json!({}));
        assert_eq!(body["model"], DEFAULT_MODEL);
        let body = request_body(
            "jev-1.13",
            &Value::String("s".into()),
            &serde_json::json!({}),
        );
        assert_eq!(body["model"], "jev-1.13");
    }

    #[test]
    fn parse_nouls_reads_documented_shape() {
        let body = r#"{"answers":{"c0":{"noul":0.91},"c1":{"noul":0.02},"c2":{"choice":"x"}}}"#;
        let got = parse_nouls(body).unwrap();
        assert_eq!(got.len(), 2);
        assert!((got["c0"] - 0.91).abs() < 1e-9);
        assert!((got["c1"] - 0.02).abs() < 1e-9);
        assert!(!got.contains_key("c2"));
    }

    #[test]
    fn parse_nouls_accepts_bare_numbers_and_clamps() {
        let got = parse_nouls(r#"{"answers":{"a":1.5,"b":0.3}}"#).unwrap();
        assert_eq!(got["a"], 1.0);
        assert!((got["b"] - 0.3).abs() < 1e-9);
    }

    #[test]
    fn parse_nouls_rejects_missing_answers() {
        assert!(parse_nouls(r#"{"error":"bad"}"#).is_err());
        assert!(parse_nouls("not json").is_err());
    }
}
