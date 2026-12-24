// Minimal SonicForge HTTP client. Run `sonicforge serve --port 8080` first.
// cargo add reqwest --features blocking,json
// cargo add serde_json
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = reqwest::blocking::Client::new();
    let body = serde_json::json!({
        "name": "impact",
        "duration": 1.0,
        "seed": 42
    });
    let value: serde_json::Value = client
        .post("http://127.0.0.1:8080/v1/sfx?meta=1")
        .json(&body)
        .send()?
        .json()?;
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}
