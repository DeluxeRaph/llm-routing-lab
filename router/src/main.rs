use ir3de_router::Router;
use serde::{Deserialize, Serialize};
use std::io;
use std::time::Instant;

#[derive(Deserialize)]
struct Request {
    training: Vec<(String, Vec<String>)>,
    ridge: f64,
    prompts: Vec<String>,
    #[serde(default)]
    ranked: bool,
}

#[derive(Serialize)]
struct Decision<'a> {
    route: &'a str,
    routing_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    ranking: Option<Vec<&'a str>>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let request: Request = serde_json::from_reader(io::stdin().lock())?;
    let router = Router::fit(request.training, request.ridge)?;
    let decisions: Vec<_> = request
        .prompts
        .iter()
        .map(|prompt| {
            let started = Instant::now();
            let ranking = request.ranked.then(|| router.ranked(prompt));
            let route = ranking
                .as_ref()
                .map_or_else(|| router.predict(prompt), |r| r[0]);
            Decision {
                route,
                ranking,
                routing_ms: started.elapsed().as_secs_f64() * 1000.0,
            }
        })
        .collect();
    serde_json::to_writer(io::stdout().lock(), &decisions)?;
    Ok(())
}
